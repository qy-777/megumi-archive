"""Factorial audit on independent matrix replicates, grouped by design row."""
import numpy as np


def bh(ps):
    order=np.argsort(ps)
    result=np.empty(len(ps))
    result[order]=np.minimum.accumulate((np.asarray(ps)[order]*len(ps)/np.arange(1,len(ps)+1))[::-1])[::-1].clip(0,1)
    return result


def distances(a,b):
    p,q=[(np.asarray(x,dtype=float)+.5) for x in (a,b)]
    p,q=p/p.sum(),q/q.sum()
    return dict(kl=float(p@np.log(p/q)),tvd=float(.5*np.abs(p-q).sum()))


def cvar(x):
    y=np.sort(x,axis=0)
    mass=.1*len(x)
    k=int(mass)
    return (y[:k].sum(0)+(mass-k)*y[k])/mass


def design(n):
    if n==5:
        cols=[1,2,4,8,15]
    elif n in (12,17):
        cols=[32+i for i in (0,1,2,4,8,16,3,5,9,17,6,10,18,12,20,24,31)[:n]]
    elif n==4:
        cols=[1,2,4,8]
    else:
        raise ValueError(n)
    m=64 if n>5 else 16
    h=np.array([[1-2*((r&j).bit_count()%2) for j in range(m)] for r in range(m)])
    x=h[:,cols]
    from itertools import combinations
    for k in range(1,5 if n==5 else 4):
        for subset in combinations(range(n),k):
            if x[:,subset].prod(1).sum()!=0: raise ValueError("alias")
    return x,h


def analyze(names,metrics,data,centers=None,matrix=None):
    from scipy.stats import f,t
    if matrix is None:
        x,h=design(len(names))
    else:
        x=np.asarray(matrix)
        # Complete Walsh contrasts by products for regular fractions.
        basis=[np.ones(len(x))]
        for col in x.T:
            for current in tuple(basis):
                candidate=col*current
                if not np.any(np.asarray(basis)@candidate):
                    basis.append(candidate)
        h=np.array(basis).T
    # [design, independent ensembles, outcomes]
    m,r,d=data.shape
    if len(x)!=m or r<2 or not np.isfinite(data).all(): raise ValueError("invalid design")
    y=data.mean(1)
    df=m*(r-1)
    rss=((data-y[:,None])**2).sum((0,1))
    total=((data-data.mean((0,1)))**2).sum((0,1))
    effect=2*x.T@y/m
    pool=abs(2*h[:,1:].T@y/m)
    report=[]
    curve={}
    if centers is not None:
        yc=centers.mean(1)
        rc=((centers-yc[:,None])**2).sum((0,1))
        cdf=df+len(centers)*(r-1)
    for j,metric in enumerate(metrics):
        noise=pool[:,j]
        trimmed=noise[noise<=3.75*np.median(noise)]
        pse=1.5*np.median(trimmed) if len(trimmed) else 0.
        if centers is not None:
            diff=yc[:,j].mean()-y[:,j].mean()
            ms=(rss[j]+rc[j])/cdf
            F=diff**2/(ms*(1/(m*r)+1/centers[:,:,j].size)) if ms>1e-15 else None
            curve[metric]=dict(delta=diff,F=F,p=f.sf(F,1,cdf) if F is not None else None)
        for i,name in enumerate(names):
            e=effect[i,j]
            state=("DEGENERATE" if total[j]<1e-6 else "NEGLIGIBLE" if abs(e)<1e-4 else
                   "NO_RESIDUAL" if rss[j]<1e-14*total[j] else "OK")
            F=e**2*m*r*df/(4*rss[j]) if state=="OK" else None
            p=f.sf(F,1,df) if F is not None else None
            lp=2*t.sf(abs(e)/pse,(m-1)/3) if pse>1e-14 and p is not None else None
            sd=y[:,j].std()
            report.append(dict(metric=metric,factor=name,effect=e,F=F,p=p,pse=pse,lenth_p=lp,
                               elasticity=e/(2*sd) if sd>1e-12 else None,status=state))
    for rec,q in zip(report,bh([entry["p"] if entry["p"] is not None else 1. for entry in report])):
        rec["q"]=q if rec["p"] is not None else None
        if rec["lenth_p"] is not None and rec["lenth_p"]<.01 and q<.01 and rec["p"]<.01:
            rec["status"]="Tier-1"
    return dict(effects=report,curvature=curve,df=df)


def markdown(report):
    cols=list(report["effects"][0])
    def fmt(x):
        if x is None: return "—"
        return x if isinstance(x,str) else f"{x:.6g}"
    lines=["|"+'|'.join(cols)+"|","|"+"---|"*len(cols)]
    lines+=["|"+"|".join(fmt(item[k]) for k in cols)+"|" for item in report["effects"]]
    if report["curvature"]:
        lines+=["","## 中心点曲率","","|指标|差|F|p|","|---|---|---|---|"]
        for key,item in report["curvature"].items():
            lines.append("|"+key+"|"+"|".join(map(fmt,item.values()))+"|")
    return "\n".join(lines)+"\n"

