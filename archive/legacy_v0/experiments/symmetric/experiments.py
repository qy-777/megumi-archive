from dataclasses import replace, asdict
from itertools import product, combinations
from pathlib import Path
import csv
import numpy as np
if __package__:
    from .simulator import Config, simulate
else:
    from simulator import Config, simulate

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
OUT.mkdir(exist_ok=True)
SEEDS = tuple(range(31001,31009))
N = 300
LEVELS = dict(visibility_mode=("all","random"),broadcast_corr=("independent","shared"),
              noise_layer=("in","out"),matrix_structure=("symmetric","biased"),
              history_depth=("static","full"),perturbation=(False,True),
              resource_constraint=("ample","tight"),info_access=("omniscient","private"),
              policy_type=("fixed","adaptive"))
PAIRS = [(1,2),(1,3),(4,5)]
# GF(2)^4. Keep requested pairs out of main columns.
COLS = [8,9,10,11,12,13,14,15,4]
# 11 xor 12 = 7
X = np.array([[((r & j).bit_count()%2) for j in COLS] for r in range(16)])
assert np.array_equal((2*X-1).T@(2*X-1),16*np.eye(9))


def design():
    for i,row in enumerate(X):
        yield f"L{i+1:02}",Config(**{k:v[b] for (k,v),b in zip(LEVELS.items(),row)})
    for i,row in enumerate(1-X):
        yield f"R{i+1:02}",Config(**{k:v[b] for (k,v),b in zip(LEVELS.items(),row)})
    for a,b in PAIRS:
        for i,j in product(range(2),repeat=2):
            yield f"F{a}x{b}_{i}{j}",replace(Config(),**{
                k:LEVELS[k][v] for k,v in [(list(LEVELS)[a-1],i),(list(LEVELS)[b-1],j)]})
    yield "window",replace(Config(),history_depth="window")


def save(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def batch(c,kernel=None,seeds=SEEDS,n=N):
    return [simulate(c,s,n,kernel) for s in seeds]


def main():
    save("design.csv",[dict(cell=id,**asdict(c)) for id,c in design()])
    rows = []
    for id,c in design():
        for seed,path in zip(SEEDS,batch(c)):
            rows.extend(dict(cell=id,seed=seed,metric=k,mean=v.mean(),sd=v.std(ddof=1))
                        for k,v in path.items())
    save("runs.csv",rows)


if __name__=="__main__":
    main()
