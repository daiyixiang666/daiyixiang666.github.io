# Phase-by-phase speed relative to a clean judge (GRPO theory at G=16 vs. logged runs). Run from the repo root.
import json
from math import comb,sqrt
R=json.load(open('experiments/reward_noise_mnist/results_summary.json'))['runs']
G=16
def push(p,FP,FN):  # E[mean A over correct - over wrong]-type push: E[A*(c-p)]/(p(1-p)) , exact finite group
    m=p*(1-FN)+(1-p)*FP; a=p*(1-FN)/m if m else 0; b=p*FN/(1-m) if m<1 else 0
    t=0
    for k in range(1,G):
        w=comb(G,k)*m**k*(1-m)**(G-k); q=k/G; t+=w*sqrt(q*(1-q))*(a-b)
    return t/(p*(1-p))      # coefficient of grad p
def T(lo,hi,FP,FN,n=4000):
    h=(hi-lo)/n; return sum(h/(push(p,FP,FN)*(p*(1-p))**2) for p in(lo+h*(i+.5) for i in range(n)))
print(push(.9,0,.3)/push(.9,0,0),push(.1,.3,0)/push(.1,0,0))
ph=[(.15,.5),(.5,.8),(.8,.95),(.15,.95)]
print('theory',[[round(T(l,h,0,0)/T(l,h,*n),2) for l,h in ph] for n in((.3,0),(0,.3),(.3,.3))])
def cross(k,t):
    L=R[k]['log'];pp=None
    for x in L:
        if x['oracle_acc']>=t: return x['it'] if pp is None else pp[0]+(x['it']-pp[0])*(t-pp[1])/(x['oracle_acc']-pp[1])
        pp=(x['it'],x['oracle_acc'])
for a in('flowgrpo','nft'):
  for n in('clean','sym-0.3_0','sym-0_0.3'):
    for s in(0,1):
      c=[0]+[cross(f'{a}_kl0_{n}_s{s}',t) for t in(.5,.8,.95)]
      print(a,n,s,[None if c[i+1] is None else round(c[i+1]-c[i]) for i in range(3)],c[3])
