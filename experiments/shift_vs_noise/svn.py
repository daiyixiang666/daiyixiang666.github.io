"""Shift c vs noise xc, as a 2x2 of (network input) x (loss weight). Same x, noise and sigma in every arm.

base:   sigma ~ logit-normal(0.8, 0.8), sigma = 1 is pure noise
noise input:  z  = (1-sigma) x + c sigma eps,              time = sigma
shift input:  z' = (1-sigma') x + sigma' eps = z / k,      time = sigma',  k = 1 - sigma + c sigma, sigma' = c sigma / k
The network predicts x. Weight on the x error: 1/sigma^2 (moves with the noise) or 1/sigma'^2 (what plain shift does).

arm S  = shift input, 1/sigma'^2   plain shift
arm N  = noise input, 1/sigma^2    SenseNova / JiT
arm SW = shift input, 1/sigma^2    shift plus the missing weight
arm NW = noise input, 1/sigma'^2   noise input without the weight change

python svn.py test                       checks (seconds)
python svn.py cls                        train the quadrant classifier used for evaluation
python svn.py run --arms S,N --c 8 --seeds 0 --lrs 3e-4 --steps 15000
python svn.py collect
"""
import argparse, copy, json, math, os, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(__file__).resolve().parent / "out"
M, S_, EPS, R, B = 0.8, 0.8, 0.05, 64, 8           # logit mean/std, clamp, image side, block side
COL = torch.tensor([[1, .1, .1], [.1, 1, .1], [.2, .4, 1], [1, 1, .1], [1, .1, 1], [.1, 1, 1]])
ARMS = {"S": ("shift", "shift"), "N": ("noise", "noise"), "SW": ("shift", "noise"), "NW": ("noise", "shift")}


# ---------- data: 2x2 canvas of coloured digits, diagonal quadrants share a colour ----------
def load_mnist(split):
    from torchvision.datasets import MNIST
    root = os.environ.get("EXP_DATA", "data")
    d = MNIST(root, train=split == "train", download=False)
    return (d.data.float() / 255).to(DEV), d.targets.to(DEV)

def canvas(digs, n, g):
    x, y = digs
    i = torch.randint(len(x), (n, 4), generator=g, device=DEV)
    q = torch.zeros(n * 4, 32, 32, device=DEV)
    o = torch.randint(0, 5, (n * 4, 2), generator=g, device=DEV)
    r = torch.arange(28, device=DEV)
    a = torch.arange(n * 4, device=DEV)[:, None, None]
    q[a, o[:, :1, None] + r[None, :, None], o[:, 1:, None] + r[None, None, :]] = x[i.flatten()]
    c2 = torch.randint(6, (n, 2), generator=g, device=DEV)
    ci = torch.stack([c2[:, 0], c2[:, 1], c2[:, 1], c2[:, 0]], 1).flatten()
    q = q[:, None] * COL.to(DEV)[ci][:, :, None, None]
    img = q.view(n, 2, 2, 3, 32, 32).permute(0, 3, 1, 4, 2, 5).reshape(n, 3, R, R) * 2 - 1
    return img, y[i], ci.view(n, 4)

def quads(img):                                     # n,3,64,64 -> 4n,3,32,32
    n = len(img)
    return img.view(n, 3, 2, 32, 2, 32).permute(0, 2, 4, 1, 3, 5).reshape(n * 4, 3, 32, 32)

def coarse(x):
    return F.avg_pool2d(x, B)


# ---------- noise levels ----------
def geom(sig, c):
    k = 1 - sig + c * sig
    return k, c * sig / k

def weight(kind, sig, c):
    s = sig if kind == "noise" else geom(sig, c)[1]
    return s.clamp_min(EPS) ** -2

def mean_weight(kind, c):                           # E[w], so every arm has mean weight 1
    u = torch.linspace(-6, 6, 20001, dtype=torch.float64)
    p = torch.exp(-u ** 2 / 2)
    return ((p * weight(kind, torch.sigmoid(M + S_ * u), c)).sum() / p.sum()).item()

def net_x(net, inp, z, sig, c):                     # z in noise coordinates
    k, sp = geom(sig, c)
    return net(z, sig) if inp == "noise" else net(z / k.view(-1, 1, 1, 1), sp)


# ---------- model: plain DiT on pixels, predicts x ----------
def temb(t, d=256):
    f = torch.exp(-math.log(1e4) * torch.arange(d // 2, device=t.device) / (d // 2))
    a = 1000 * t[:, None] * f
    return torch.cat([a.cos(), a.sin()], 1)

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h
        s.n1, s.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        s.ad = nn.Linear(d, 6 * d)
        nn.init.zeros_(s.ad.weight); nn.init.zeros_(s.ad.bias)
    def forward(s, x, e):
        a, b, g, a2, b2, g2 = s.ad(F.silu(e))[:, None].chunk(6, -1)
        n, l, d = x.shape
        q, k, v = s.qkv(s.n1(x) * (1 + a) + b).view(n, l, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        x = x + g * s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, l, d))
        return x + g2 * s.mlp(s.n2(x) * (1 + a2) + b2)

class DiT(nn.Module):
    def __init__(s, d=256, depth=6, h=4, p=8):
        super().__init__()
        s.p = p
        s.inp = nn.Conv2d(3, d, p, p)
        s.pos = nn.Parameter(torch.randn(1, (R // p) ** 2, d) * 0.02)
        s.t = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        s.bl = nn.ModuleList(Block(d, h) for _ in range(depth))
        s.nf, s.ad = nn.LayerNorm(d, elementwise_affine=False), nn.Linear(d, 2 * d)
        s.out = nn.Linear(d, 3 * p * p)
        for l in (s.ad, s.out): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
    def forward(s, z, t):
        e = s.t(temb(t))
        x = s.inp(z).flatten(2).transpose(1, 2) + s.pos
        for b in s.bl: x = b(x, e)
        a, b = s.ad(F.silu(e))[:, None].chunk(2, -1)
        x = s.out(s.nf(x) * (1 + a) + b)
        g = R // s.p
        return x.view(-1, g, g, 3, s.p, s.p).permute(0, 3, 1, 4, 2, 5).reshape(-1, 3, R, R)


# ---------- evaluation ----------
class Cls(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(2048, 64), nn.ReLU())
        s.d, s.c = nn.Linear(64, 10), nn.Linear(64, 6)
    def forward(s, x):
        h = s.f(x)
        return h, s.d(h), s.c(h)

def frechet(a, b):
    if not (a.isfinite().all() and b.isfinite().all()): return 1e9          # a diverged run counts as worst, not as a crash
    a, b = a.double(), b.double()
    d = a.mean(0) - b.mean(0)
    ca, cb = torch.cov(a.T), torch.cov(b.T)
    w, v = torch.linalg.eigh(ca)
    r = v @ torch.diag(w.clamp_min(0).sqrt()) @ v.T
    return (d @ d + ca.trace() + cb.trace() - 2 * torch.linalg.eigvalsh(r @ cb @ r).clamp_min(0).sqrt().sum()).item()

@torch.no_grad()
def features(cls, img):
    h, d, c = zip(*(cls(q) for q in quads(img).split(4096)))
    h, d, c = torch.cat(h), torch.cat(d).softmax(-1), torch.cat(c).argmax(-1).view(-1, 4)
    return {"h": h, "conf": d.max(-1).values, "dig": d.argmax(-1), "col": c, "co": coarse(img).flatten(1)}

def compare(f, ref):
    hist = lambda z: torch.bincount(z, minlength=10).double() / len(z)
    diag = ((f["col"][:, 0] == f["col"][:, 3]) & (f["col"][:, 1] == f["col"][:, 2])).float().mean().item()
    return {"fd_detail": frechet(f["h"], ref["h"]), "fd_coarse": frechet(f["co"], ref["co"]),
            "legible": (f["conf"] > 0.9).float().mean().item(), "diag_rule": diag,
            "digit_tv": 0.5 * (hist(f["dig"]) - hist(ref["dig"])).abs().sum().item()}

@torch.no_grad()
def sample(net, inp, c, n, steps, seed=123, stop=0.):
    # Euler in noise coordinates; same grid and start noise for all arms. The last step returns the network's x prediction at
    # the last nonzero level. stop > 0 drops the grid points with sigma_e < stop, so that prediction is made at sigma_e ~ stop.
    g = torch.Generator(DEV).manual_seed(seed)
    out, ts = [], torch.linspace(1, 0, steps + 1, device=DEV)
    if stop > 0: ts = torch.cat([ts[ts >= stop / (c + stop) - 1e-6], ts.new_zeros(1)])
    for i in range(0, n, 500):
        z = c * torch.randn(min(500, n - i), 3, R, R, generator=g, device=DEV)
        for s, s2 in zip(ts[:-1], ts[1:]):
            with torch.autocast(DEV, torch.bfloat16):
                x = net_x(net, inp, z, s.expand(len(z)), c).float()
            z = z + (s2 - s) * (z - x) / s
        out.append(z)
    return torch.cat(out).clamp(-1, 1)

@torch.no_grad()
def errors(net, inp, c, test):                      # x error on fixed noise levels, split into coarse and detail
    g = torch.Generator(DEV).manual_seed(77)
    x = canvas(test, 2048, g)[0]
    e = torch.randn(x.shape, generator=g, device=DEV)
    rows = []
    qs = {"5%": -1.6449, "25%": -.6745, "50%": 0., "75%": .6745, "95%": 1.6449}
    lv = {k: torch.sigmoid(torch.tensor(M + S_ * v)).item() for k, v in qs.items()}
    lv.update({"se=0.3": .3 / (c + .3), "se=1": 1 / (c + 1), "se=3": 3 / (c + 3)})
    for name, s in lv.items():
        z = (1 - s) * x + c * s * e
        with torch.autocast(DEV, torch.bfloat16):
            p = torch.cat([net_x(net, inp, zz, torch.full((len(zz),), s, device=DEV), c) for zz in z.split(512)])
        d = p.float() - x
        co = coarse(d).pow(2).mean().item()
        rows.append({"level": name, "sigma": s, "sigma_e": c * s / (1 - s), "coarse": co, "detail": d.pow(2).mean().item() - co})
    return rows

def get_cls():
    m = Cls().to(DEV)
    m.load_state_dict(torch.load(OUT / "cls.pt", map_location=DEV, weights_only=True))
    return m.eval()

def train_cls():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    tr, te, g = load_mnist("train"), load_mnist("test"), torch.Generator(DEV).manual_seed(0)
    m, n = Cls().to(DEV), 4000
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for i in range(n):
        for gr in opt.param_groups: gr["lr"] = 1e-3 * (1 - i / n)
        x, y, col = canvas(tr, 128, g)
        _, d, c = m(quads(x))
        loss = F.cross_entropy(d, y.flatten()) + F.cross_entropy(c, col.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        x, y, col = canvas(te, 2500, g)
        _, d, c = m(quads(x))
        r = {"digit_acc": (d.argmax(-1) == y.flatten()).float().mean().item(), "colour_acc": (c.argmax(-1) == col.flatten()).float().mean().item()}
    torch.save(m.state_dict(), OUT / "cls.pt")
    # floor: fresh real images from the training digits against the test-digit reference
    f = lambda d, s: features(m, canvas(d, 10000, torch.Generator(DEV).manual_seed(s))[0])
    r["floor"] = compare(f(tr, 1), f(te, 2))
    json.dump(r, open(OUT / "cls.json", "w"), indent=1); print(r)


# ---------- training ----------
def run(arm, c, seed, lr, steps, tag, nsample, bs=256):
    name = f"{tag}_{arm}_c{c:g}_s{seed}_lr{lr:g}"
    if (OUT / f"{name}.json").exists(): return print("skip", name)
    inp, wk = ARMS[arm]
    tr, te, cls = load_mnist("train"), load_mnist("test"), get_cls()
    torch.manual_seed(seed)                         # same init and same data/noise stream in every arm
    net = DiT().to(DEV)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr, betas=(.9, .95), fused=DEV == "cuda")
    g, mw = torch.Generator(DEV).manual_seed(1000 + seed), mean_weight(wk, c)
    ref = features(cls, canvas(te, 10000, torch.Generator(DEV).manual_seed(2))[0])
    log, t0, acc = [], time.time(), 0.
    for i in range(1, steps + 1):
        x = canvas(tr, bs, g)[0]
        sig = torch.sigmoid(M + S_ * torch.randn(bs, generator=g, device=DEV))
        e = torch.randn(x.shape, generator=g, device=DEV)
        s4 = sig.view(-1, 1, 1, 1)
        for gr in opt.param_groups: gr["lr"] = lr * min(1, i / 500)
        with torch.autocast(DEV, torch.bfloat16):
            p = net_x(net, inp, (1 - s4) * x + c * s4 * e, sig, c)
        loss = (weight(wk, sig, c) / mw * (p.float() - x).pow(2).mean((1, 2, 3))).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        acc += loss.detach()
        with torch.no_grad():
            d = min(.9995, (1 + i) / (10 + i))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - d)
        if i % max(1, steps // 5) == 0 or i == steps:
            r = {"step": i, "loss": float(acc) / max(1, steps // 5), "errors": errors(ema, inp, c, te), "min": (time.time() - t0) / 60}
            acc = 0.
            if not math.isfinite(r["loss"]): log.append(r); break
            for ns in ((50, 200) if i == steps else (50,)):
                r[f"gen{ns}"] = compare(features(cls, sample(ema, inp, c, nsample if i == steps else 2500, ns)), ref)
                if i == steps:
                    for st in (1, 3): r[f"gen{ns}_stop{st}"] = compare(features(cls, sample(ema, inp, c, nsample, ns, stop=st)), ref)
            log.append(r); print(name, json.dumps({k: v for k, v in r.items() if k != "errors"}), flush=True)
    torch.save(ema.state_dict(), OUT / f"{name}.pt")
    from torchvision.utils import save_image
    save_image(sample(ema, inp, c, 36, 50) / 2 + .5, OUT / f"{name}.png", nrow=6)
    json.dump({"arm": arm, "c": c, "seed": seed, "lr": lr, "steps": steps, "bs": bs, "tag": tag, "log": log}, open(OUT / f"{name}.json", "w"), indent=1)


def test():
    c, s = 8., torch.tensor([.02, .2, .5, .7, .95])
    k, sp = geom(s, c)
    assert torch.allclose(torch.logit(sp), torch.logit(s) + math.log(c), atol=1e-4)          # shift c
    assert torch.allclose((1 - sp) * k, 1 - s, atol=1e-5) and torch.allclose(sp * k, c * s, atol=1e-5)
    hi = s >= EPS                                                                            # the missing weight, away from the clamp
    assert torch.allclose((weight("noise", s, c) / weight("shift", s, c))[hi], ((c * (1 - sp) + sp) ** 2)[hi], rtol=1e-4)
    torch.manual_seed(0)
    x, e = torch.randn(4, 3, R, R), torch.randn(20000, 1, B, B)
    assert abs((8 * e).mean((1, 2, 3)).std().item() - 1) < .03                               # block mean undoes the noise factor
    seen = {}
    probe = lambda n: (lambda z, t: seen.setdefault(n, (z, t))[0])
    sg = torch.tensor([.1, .4, .7, .9])
    z = (1 - sg.view(-1, 1, 1, 1)) * x + 8 * sg.view(-1, 1, 1, 1) * torch.randn_like(x)
    net_x(probe("n"), "noise", z, sg, c); net_x(probe("s"), "shift", z, sg, c)
    assert torch.allclose(seen["s"][0] * geom(sg, c)[0].view(-1, 1, 1, 1), seen["n"][0], atol=1e-4)
    # a perfect x prediction must sample back to x exactly, in both inputs
    xx = torch.randn(4, 3, R, R, device=DEV)
    for inp in ("noise", "shift"):
        for st in (0, 1, 3):
            seen_t = []
            assert torch.allclose(sample(lambda z, t: (seen_t.append(t[0].item()), xx)[1], inp, c, 4, 50, stop=st), xx.clamp(-1, 1), atol=1e-3)
            sg_last = seen_t[-1] if inp == "noise" else seen_t[-1] / (c - (c - 1) * seen_t[-1])
            assert abs(sg_last - {0: .02, 1: .12, 3: .28}[st]) < 1e-3, (inp, st, sg_last)
    d = load_mnist("test"); im, y, col = canvas(d, 8, torch.Generator(DEV).manual_seed(0))
    assert im.shape == (8, 3, R, R) and torch.equal(col[:, 0], col[:, 3]) and im.min() >= -1 and im.max() <= 1
    print("ok", {a: round(mean_weight(w, 8.), 3) for a, (_, w) in ARMS.items()}, "data std", canvas(d, 2000, torch.Generator(DEV).manual_seed(0))[0].std().item())


def pilot_scores(arm):                              # lr -> fd_detail at 50 steps, seed 0, 5000 steps
    p = {}
    for f in OUT.glob(f"pilot_{arm}_c8_s0_lr*.json"):
        d = json.load(open(f)); p[d["lr"]] = d["log"][-1].get("gen50", {}).get("fd_detail", float("inf"))
    return p

def auto(steps, nsample):                           # the rule in PREDICTIONS.md: extend while the best lr is the largest tried, then main
    best = {}
    for arm in ARMS:
        for lr in (5e-3, 8e-3, 1.2e-2):
            p = pilot_scores(arm)
            if min(p, key=p.get) < max(p): break
            run(arm, 8., 0, lr, 5000, "pilot", 5000)
        p = pilot_scores(arm); best[arm] = min(p, key=p.get)
        print("lr", arm, best[arm], "of", dict(sorted(p.items())), "EDGE" if best[arm] == max(p) else "", flush=True)
    json.dump(best, open(OUT / "lrs.json", "w"))
    for s in (0, 1, 2):                             # seed first, so a partial result is still a paired comparison
        for arm in ARMS: run(arm, 8., s, best[arm], steps, "main", nsample)


def collect():
    rows = []
    for f in sorted(OUT.glob("*_c*_s*.json")):
        d = json.load(open(f)); l = d["log"][-1]
        rows.append({k: d[k] for k in ("tag", "arm", "c", "seed", "lr", "steps")} | {"loss": l["loss"], "gen50": l.get("gen50"), "gen200": l.get("gen200"), **{k: v for k, v in l.items() if "_stop" in k}, "errors": l["errors"], "curve": [(r["step"], r.get("gen50", {}).get("fd_detail"), r.get("gen50", {}).get("fd_coarse")) for r in d["log"]]})
    json.dump({"cls": json.load(open(OUT / "cls.json")), "runs": rows}, open(OUT / "results.json", "w"), indent=1)
    for r in rows: print(r["tag"], r["arm"], r["c"], r["seed"], r["lr"], {k: round(v, 4) for k, v in (r["gen50"] or {}).items()})
    print("--- fd_detail / fd_coarse per sampler; x error (coarse, detail) per level; curve (step, fd_detail, fd_coarse)")
    for r in rows:
        print(r["tag"], r["arm"], r["seed"], r["lr"], {k: (round(v["fd_detail"], 1), round(v["fd_coarse"], 3)) for k, v in r.items() if k.startswith("gen") and v})
        print("   err", {e["level"]: (float(f"{e['coarse']:.3g}"), float(f"{e['detail']:.3g}")) for e in r["errors"]})
        print("   curve", [(a, b and round(b), d and round(d, 2)) for a, b, d in r["curve"]])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd"); a.add_argument("--arms", default="S,N,SW,NW"); a.add_argument("--c", default="8")
    a.add_argument("--seeds", default="0"); a.add_argument("--lrs", default="3e-4"); a.add_argument("--steps", type=int, default=15000)
    a.add_argument("--tag", default="main"); a.add_argument("--nsample", type=int, default=10000)
    a = a.parse_args()
    torch.set_float32_matmul_precision("high")
    if a.cmd == "run":
        for s in a.seeds.split(","):                # seed first, so a partial run is still a paired comparison
            for c in a.c.split(","):
                for lr in a.lrs.split(","):
                    for m in a.arms.split(","): run(m, float(c), int(s), float(lr), a.steps, a.tag, a.nsample)
    elif a.cmd == "auto": auto(a.steps, a.nsample)
    else: {"test": test, "cls": train_cls, "collect": collect}[a.cmd]()
