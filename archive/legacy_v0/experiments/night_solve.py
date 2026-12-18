"""Shared fitting, paired replay and empirical gates for overnight studies."""
import numpy as np
import torch
from core.cuda_graph import TIMINGS
from experiments.night_state import SEED, LIMIT
from experiments.templates.audit_stats import cvar
from solvers.graph_cfr import GraphCFR


def matrices(q,alpha,n=8):
    z=((4*q-1)/3)**np.asarray(alpha)
    a=z[:,None,None]*np.eye(4)+(1-z[:,None,None])/4
    return np.broadcast_to(a,(n*(n-1),3,4,4)).copy()


def fidelity(m):
    a=(m[:,0]@m[:,1]@m[:,2]).mean(0)
    return float(a.trace()/4),float((np.tril(a,-1).sum()-np.triu(a,1).sum())/(4-a.trace()))


def ensemble(row,count,seed):
    base=matrices(row["Q"],row["alpha"])
    rng=np.random.default_rng(seed)
    x=rng.gamma(45*base,size=(count,*base.shape))
    return x/x.sum(-1,keepdims=True)


def check(ok,why):
    if not ok: raise ValueError(str(why))


class Study:
    # Legacy studies keep their archived batch budgets.
    paths_per_config = None

    def training_paths(self, configs):
        return self.train if self.paths_per_config is None else self.paths_per_config * configs

    def __init__(self,spec,fast=False):
        self.spec=spec
        self.fast=fast
        org=spec.horizon==16
        self.train=16384 if org else 8192
        self.steps=180 if org else 120
        self.anchor_steps=240 if org else 160
        self.eval=65536
        self.reps=10
        self.traces=[]
        self.metrics=spec.metrics
        self.names=list(self.metrics)+["cvar_"+k for k in self.metrics[:4]]

    def fit(self,rows,mats,anchor=False,initial=None,seed=SEED):
        g=GraphCFR(self.spec,rows,mats,seed)
        total=self.training_paths(len(rows))
        track=self.paths_per_config is not None
        pi,tr=g.fit(total,self.anchor_steps if anchor else self.steps,initial,track_configs=track)
        drop=1-tr[-1]/tr[0]
        self.traces.append(dict(seed=seed,initial=initial,drop=drop,configs=len(rows),trace=tr))
        if track:
            self.traces[-1].update(paths_per_config=self.paths_per_config, paths_per_iteration=total,
                                   config_drop=g.config_drop)
        return pi

    def evaluate(self,rows,mats,policies,seed=SEED+999,n=None):
        n=n or self.eval
        result=[]
        dist=[]
        for start in range(0,len(rows),8):
            chunk=rows[start:start+8]
            c=len(chunk)
            graph=GraphCFR(self.spec,chunk,mats[start:start+c],seed)
            raw,_=graph.simulate(policies[start:start+c].contiguous(),n*c,seed)
            y=raw.view(len(self.metrics),n,c).permute(2,1,0).cpu().numpy()
            for values in y:
                dist.append(values[:,2])
                avg=values.mean(0,dtype=float)
                se=float(values[:,:4].std(0,dtype=float,ddof=1).max()/np.sqrt(n))
                row=dict(zip(self.names,[*avg,*cvar(values[:,:4])]))
                check(np.isfinite(avg).all(), "nonfinite output")
                result.append(dict(row,mc_se=se))
        self.quantile=float(np.quantile(np.concatenate(dist),.3))
        return result

    def solve(self,configs,anchor=False,initial=None,paired=False,offset=0):
        rows=[]; mats=[]
        for i,row in enumerate(configs):
            rows.extend([row]*self.reps)
            mats.extend(ensemble(row,self.reps,SEED+7+(0 if paired else (offset+i)*1013)))
        pi=self.fit(rows,mats,anchor,initial)
        records=self.evaluate(rows,mats,pi)
        drop=self.traces[-1]["drop"]
        drops=self.traces[-1].get("config_drop",[drop]*len(records))
        for r,value in zip(records,drops,strict=True):
            r["nr_drop"]=value
        return records,pi

    def numerical(self,records):
        check(max(r["mc_se"] for r in records)<.002, "MC-SE >= .002")
        check(min(r["nr_drop"] for r in records)>=.90, "normalized regret drop < .90")
        check(torch.cuda.max_memory_allocated()<LIMIT,"VRAM limit")


def mean(records):
    return {k:float(np.mean([r[k] for r in records])) for k in records[0]}
