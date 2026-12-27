"""Post-hoc, after seeing the main results: where below sigma_e = 1 do the runs break? Uses the saved EMA weights, no training."""
import json
import torch
from svn import ARMS, DEV, DiT, OUT, canvas, coarse, compare, features, get_cls, load_mnist, net_x, sample

LEVELS = (.02, .04, .08, .16, .3, .5, 1., 3.)

@torch.no_grad()
def main(c=8.):
    te, cls, best = load_mnist("test"), get_cls(), json.load(open(OUT / "lrs.json"))
    ref = features(cls, canvas(te, 10000, torch.Generator(DEV).manual_seed(2))[0])
    g = torch.Generator(DEV).manual_seed(77)
    x = canvas(te, 2048, g)[0]
    e = torch.randn(x.shape, generator=g, device=DEV)
    res = []
    for seed in (0, 1, 2):
        for arm, (inp, _) in ARMS.items():
            net = DiT().to(DEV).eval()
            net.load_state_dict(torch.load(OUT / f"main_{arm}_c8_s{seed}_lr{best[arm]:g}.pt", map_location=DEV, weights_only=True))
            err = {}
            for se in LEVELS:
                s = se / (c + se)
                z = (1 - s) * x + c * s * e
                with torch.autocast(DEV, torch.bfloat16):
                    p = torch.cat([net_x(net, inp, zz, torch.full((len(zz),), s, device=DEV), c) for zz in z.split(512)])
                d = p.float() - x
                co = coarse(d).pow(2).mean().item()
                err[se] = (float(f"{co:.3g}"), float(f"{d.pow(2).mean().item() - co:.3g}"))
            gen = {f"gen{n}_stop0.3": compare(features(cls, sample(net, inp, c, 10000, n, stop=.3)), ref) for n in (50, 200)}
            res.append({"arm": arm, "seed": seed, "err": err, **gen})
            print(arm, seed, "err(coarse,detail)", err, {k: (round(v["fd_detail"], 1), round(v["fd_coarse"], 3)) for k, v in gen.items()}, flush=True)
    json.dump(res, open(OUT / "diag.json", "w"), indent=1)

if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()
