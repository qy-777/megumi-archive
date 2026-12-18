from dataclasses import replace
import numpy as np
if __package__:
    from .simulator import Config, matrix
else:
    from simulator import Config, matrix
if __package__:
    from .experiments import batch, save, SEEDS, OUT
else:
    from experiments import batch, save, SEEDS, OUT

METRIC = "A_slot"


def contrast(c,m=None,**kwargs):
    fixed = batch(replace(c,policy_type="fixed"),m,**kwargs)
    adaptive = batch(c,m,**kwargs)
    return {k:np.array([a[k].mean()-f[k].mean() for a,f in zip(adaptive,fixed)])
            for k in fixed[0]}


def main():
    rows = []
    for p in np.linspace(.1,1,19):
        for z in np.linspace(.2,.95,16):
            for k,d in contrast(Config(z=z,p=p)).items():
                rows.append(dict(p=p,z=z,metric=k,delta=d.mean(),se=d.std(ddof=1)/np.sqrt(len(d))))
    save("grid.csv",rows)
    seeds = range(81001,81009)
    check = contrast(Config(p=1,z=.95),seeds=seeds,n=10000)
    save("confirm.csv",[dict(seed=s,metric=k,delta=v) for k,d in check.items()
                        for s,v in zip(seeds,d)])
    rng = np.random.default_rng(8844)
    m = matrix(Config())
    matrices = [m]+[np.array([rng.dirichlet(40*r) for r in m]) for _ in range(80)]
    np.save(OUT/"matrices.npy",matrices)
    save("ensemble.csv",[dict(sample=i,metric=k,delta=d.mean(),se=d.std(ddof=1)/np.sqrt(len(d)))
                         for i,m in enumerate(matrices) for k,d in contrast(Config(),m).items()])


if __name__=="__main__":
    main()
