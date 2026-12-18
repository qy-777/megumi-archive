"""Sampled discounted positive regret matching on a finite bounded encoding."""
import torch
import numpy as np
from core.cuda_graph import TIMINGS
from core.trajectory_engine import fused_engine


class GraphCFR:
    def __init__(self,spec,rows,matrices,seed):
        self.spec=spec
        self.seed=seed
        self.launch=fused_engine(spec,rows,matrices,seed)
        self.c=len(rows)
        self.keys=24*spec.horizon*len(spec.groups)
        self.params=torch.tensor([[TIMINGS.index(r[k]) if k=="timing" else float(r[k])
                                  for k in spec.parameters] for r in rows],device="cuda",dtype=torch.float32)
        if any(abs(r["skew_dir"])>.8 for r in rows):
            raise ValueError("invalid skew")
        m=np.asarray(matrices)
        if m.shape!=(self.c,len(spec.edges),3,4,4) or (m<0).any() or not np.allclose(m.sum(-1),1):
            raise ValueError("invalid channel tensor")
        self.cdf=torch.as_tensor(m.cumsum(-1),device="cuda",dtype=torch.float32).contiguous()

    def simulate(self,pi,n,seed,train=False):
        size=6 if train else len(self.spec.metrics)
        scores=torch.empty(size,n,device="cuda")
        keys=torch.empty(n,device="cuda",dtype=torch.int32)
        if not pi.is_contiguous() or pi.dtype!=torch.float32 or pi.numel()!=self.c*self.keys*5:
            raise ValueError("policy layout")
        self.launch(n*(6 if train else 1),self.params,self.cdf,pi,scores,keys,n,self.c,seed,int(train))
        return scores,keys

    def fit(self,n,steps,initial=None,*,track_configs=False):
        shape=(self.c*self.keys,5)
        reg=torch.zeros(shape,device="cuda")
        avg=torch.zeros_like(reg)
        prior=torch.full_like(reg,.2)
        if initial is not None:
            rng=torch.Generator(device="cuda").manual_seed(initial)
            prior=-torch.rand(shape,device="cuda",generator=rng).clamp_min(1e-12).log()
            prior/=prior.sum(1,keepdim=True)
        pi=prior
        endpoints=[]
        if track_configs and n % self.c:
            raise ValueError("unequal configuration sampling")
        trace=[]
        for it in range(1,steps+1):
            score,idx=self.simulate(pi,n,self.seed+it*100003,True)
            idx=idx.long()
            advantage=(score[1:]-score[:1]).T
            sums=torch.zeros_like(reg).index_add_(0,idx,advantage)
            cnt=torch.zeros_like(reg[:,:1]).index_add_(0,idx,torch.ones_like(advantage[:,:1]))
            reg=(reg*.90+sums/cnt.clamp_min(1)).clamp_min_(0)
            mass=reg.sum(1,keepdim=True)
            pi=torch.where(mass>0,reg/mass.clamp_min(1e-30),prior)
            avg.add_(pi*cnt,alpha=it)
            if track_configs and it in (1,steps):
                endpoints.append(reg.view(self.c,-1).sum(1,dtype=torch.float64)/((n//self.c)*it*5))
            trace.append(reg.sum(dtype=torch.float64)/(n*it*5))
        den=avg.sum(1,keepdim=True)
        pi=torch.where(den>0,avg/den.clamp_min(1e-30),prior)
        tr=torch.stack(trace).cpu().tolist()
        if not np.isfinite(tr).all() or tr[0]<=0: raise ValueError("invalid regret trace")
        if track_configs:
            first,last=endpoints[0],endpoints[-1]
            if not (first>0).all():
                raise ValueError("undefined initial configuration regret")
            self.config_drop=(1-last/first).cpu().tolist()
        return pi.view(self.c,self.keys,5),tr

