"""Common block designs. Each matrix is one replicate, never one trajectory."""
from itertools import product
from time import perf_counter
import numpy as np
import json
import torch

from core.cuda_graph import TIMINGS
from experiments.night_state import SEED,atomic,read,sha
from experiments.night_solve import check,GraphCFR,mean,matrices,ensemble
from experiments.night_reports import csvfile,table,numerical
from experiments.templates.audit_stats import analyze,design,markdown,distances

PREFERENCES=("reference","aggressive","stable","conflict")


def midpoint(levels,replicate,name):
    if name in ("R_kernel","M_kernel"):
        # Four center rows balance the two qualitative backgrounds.
        return (replicate>>int(name=="M_kernel"))&1
    return np.mean(levels,axis=0).tolist()


def factorial(base,factors,centers=0):
    x,_=design(len(factors))
    rows=[{**base,**{k:factors[k][int(sign>0)] for k,sign in zip(factors,line)}} for line in x]
    rows.extend({**base,**{k:midpoint(v,i,k) for k,v in factors.items()}} for i in range(centers))
    return rows


def blocks(study,folder,label,configs,paired=False):
    records=[]
    for start in range(0,len(configs),8):
        chunk=configs[start:start+8]
        sub=folder/(label+f"_{start:03}.json")
        if sub.exists():
            payload=read(sub)
            check(payload["configs"]==json.loads(json.dumps(chunk)),"mismatched restart configuration")
            rows=payload["rows"]
            study.traces.append(payload["trace"])
        else:
            rows,_=study.solve(chunk,paired=paired,offset=start)
            for j,r in enumerate(rows):
                r.update(design=start+j//study.reps,rep=j%study.reps)
            atomic(sub,dict(configs=chunk,rows=rows,trace=study.traces[-1]))
        records.extend(rows)
    csvfile(folder/(label+".csv"),[dict(**r,**configs[r["design"]]) for r in records])
    numerical(study,records,folder)
    return records


def screen(study,base,folder,factors,centers=0):
    configs=factorial(base,factors,centers)
    rows=blocks(study,folder,"results",configs)
    n=len(configs)-centers
    top=[]
    for label,names in (("mean",study.metrics),("cvar10",study.names[-4:])):
        y=np.array([[r[k] for k in names] for r in rows]).reshape(len(configs),study.reps,-1)
        report=analyze(list(factors),names,y[:n],y[n:] if centers else None)
        atomic(folder/(label+".json"),report)
        atomic(folder/(label+"_anova.md"),markdown(report))
        top.extend([r for r in report["effects"] if r["status"]=="Tier-1"])
    return dict(count=len(rows),tier1=top,rate=float(np.mean([r["fuse_trigger_rate"] for r in rows])))


def surface(study,base,folder,x,y,xrange,yrange):
    grid=list(product(np.linspace(*xrange,5),np.linspace(*yrange,5)))
    configs=[{**base,x:a,y:b} for a,b in grid]
    runs=blocks(study,folder,"grid",configs)
    values=[]
    for idx,(a,b) in enumerate(grid):
        m=mean([r for r in runs if r["design"]==idx])
        v=m["honest_rate"]-m["u_conceal"] if "u_conceal" in m else m["fuse_trigger_rate"]-.5
        values.append({x:a,y:b,"contrast":v,"trigger":m["fuse_trigger_rate"]})
    roots=[]
    for j in range(5):
        stripe=values[5*j:5*j+5]
        for lo,hi in zip(stripe,stripe[1:]):
            d,e=lo["contrast"],hi["contrast"]
            if d==0 or d*e<0:
                roots.append({x:lo[x],y:lo[y] if d==0 else lo[y]+d/(d-e)*(hi[y]-lo[y])})
    csvfile(folder/"surface.csv",values)
    atomic(folder/"surface.md",table(values)+"\n"+(table(roots) if roots else "未检测到符号翻转。"))
    return roots


def contrasts(study,p,folder,timing_only=False,with_timing=False):
    results={}
    sets={}
    if not timing_only:
        sets["horizon"]=[dict(gamma=g,flow=w,absorbing_exit=e)
            for (g,w),e in product(((1.,0.),(.85,.40)),(0,1))]
        sets["preferences"]=[dict(preference=i) for i in range(4)]
    if timing_only or with_timing:
        sets["timing"]=[dict(timing=v) for v in TIMINGS]
        if timing_only:
            sets["crowded"]=[dict(timing=v,peer_crowd_coef=.6,mid_retaliation=.7,
                budget_scale=.50) for v in TIMINGS]
    for label,changes in sets.items():
        raw=blocks(study,folder,label,[{**p,**d} for d in changes],True)
        means=[mean([r for r in raw if r["design"]==idx]) for idx in range(len(changes))]
        comparison=[]
        for idx,values in enumerate(means):
            comparison.append({**changes[idx],**{k:values[k] for k in study.metrics},
                **{"delta_"+k:values[k]-means[0][k] for k in study.metrics[:4]}})
        atomic(folder/(label+".md"),table(comparison))
        results[label]=comparison
    if timing_only:
        atomic(folder/"suite_h_t_timing_analysis.md",
               "# 分量协调成本（序贯或错峰减同时）\n\n"+"\n".join(
                   "## "+k+"\n\n"+table(v) for k,v in results.items()))
    return results


def extension(study,p,key,folder,G,H):
    if key=="suite_g":
        result=screen(study,p,folder,G,4)
        check(any(r["metric"]=="u_win" for r in result["tier1"]),"no Tier-1 win effect")
        return result
    if key=="suite_h":
        result=screen(study,p,folder,H)
        result["transition"]=surface(study,p,folder,"fuse_threshold","asym_hyst_ratio",(.60,.74),(1,5))
        check(.15<=result["rate"]<=.50,"inactive fuse")
        return result
    if key=="suite_i":return contrasts(study,p,folder,with_timing=True)
    raise KeyError(key)


def multiplicity(study,p,folder):
    data=[]
    for i in range(5):
        rows,_=study.solve([p],True,SEED+i+1)
        study.numerical(rows)
        data.append(dict(initial=SEED+i+1,**mean(rows)))
    csvfile(folder/"multiplicity.csv",data)
    sd={k:float(np.std([x[k] for x in data],ddof=1)) for k in study.metrics[:5]}
    out=dict(samples=data,sd=sd,possible_branch=max(sd.values())>.02,
             interpretation="SD > 0.02 is a descriptive alarm, not a uniqueness certificate")
    atomic(folder/"equilibrium_multiplicity_check.json",out)
    atomic(folder/"multiplicity.md",table(data)+"\n"+table([sd]))
    return out


def bias(study,p,folder):
    factors=["missing_denominator","layer_error","independent_shock","small_sample"]
    x,_=design(4)
    rows=[]
    for start in (0,8):
        truth=[];est=[];models=[]
        for j,level in enumerate(x[start:start+8]):
            row={**p}
            if level[0]>0:row["p_am"]=min(1.,1.35*p["p_am"])
            if level[1]>0:row.update(alpha=(.7,.15,.15),skew_dir=.25)
            if level[2]>0:row["shock_amp_persist"]=0.
            actual=ensemble(p,study.reps,SEED+(start+j)*1013)
            assumed=ensemble(row,study.reps,SEED+(start+j)*1013)
            if level[3]>0:
                rng=np.random.default_rng(SEED+j+start)
                noisy=rng.gamma(12*assumed)
                assumed=noisy/noisy.sum(-1,keepdims=True)
            truth.extend(actual);est.extend(assumed);models.extend([row]*study.reps)
        actual=[p]*len(models)
        best=study.fit(actual,truth)
        approx=study.fit(models,est)
        oracle=study.evaluate(actual,truth,best)
        perturbed=study.evaluate(actual,truth,approx)
        for j,(a,b) in enumerate(zip(oracle,perturbed)):
            row=dict(design=start+j//study.reps,rep=j%study.reps,
                     nr_drop=min(t["drop"] for t in study.traces[-2:]),
                     mc_se=max(a["mc_se"],b["mc_se"]))
            row.update({k:a[k]-b[k] for k in study.names})
            rows.append(row)
    csvfile(folder/"loss.csv",rows)
    numerical(study,rows,folder)
    report=analyze(factors,study.names,np.array([[r[k] for k in study.names] for r in rows]).reshape(16,study.reps,-1))
    atomic(folder/"mean.json",report)
    atomic(folder/"loss_anova.md",markdown(report))
    return dict(count=len(rows),tier1=[r for r in report["effects"] if r["status"]=="Tier-1"])


def reduction(study,p,pi,folder,fast=False):
    from scenarios.bureaucracy import Bureaucracy
    result=[]
    for n,t in ([(8,16)] if fast else product((8,16,32),(16,24))):
        spec=Bureaucracy(n,t)
        # Extend policy by repeating the final-period key for the extra horizon.
        policy=pi.reshape(4,16,24,5)[:,np.minimum(np.arange(t),15)].contiguous()
        for variant in ("full","drop_audit","collapse_middle","compress_Z"):
            config=p if variant=="full" else dict(p,**{variant:1})
            m=matrices(p["Q"],p["alpha"],n)
            if variant=="collapse_middle":
                def index(a,b):return a*(n-1)+b-int(b>a)
                for offset in range(0,n,8):
                    for j in range(2):
                        mid=offset+j+2
                        e1,e2=index(offset+j,mid),index(mid,offset+4)
                        kernel=np.linalg.multi_dot([*m[e1],*m[e2]])
                        m[e1]=[kernel,np.eye(4),np.eye(4)]
                        m[e2]=np.eye(4)
            env=GraphCFR(spec,[config],[m],SEED)
            env.simulate(policy,16384,SEED)
            torch.cuda.synchronize()
            times=[]
            for _ in range(3):
                start=perf_counter()
                event,_=env.simulate(policy,16384,SEED)
                torch.cuda.synchronize()
                times.append(perf_counter()-start)
            elapsed=float(np.median(times))
            y=event[:4].T.cpu().numpy()
            freq=np.histogramdd(y,bins=4,range=[(0,1)]*4)[0].flatten()
            if variant=="full":
                reference=y.mean(0);baseline=elapsed;dist=freq
            result.append(dict(n=n,t=t,variant=variant,seconds=elapsed,speedup=baseline/elapsed,
                **distances(dist,freq),**dict(zip(study.metrics[:4],y.mean(0)-reference))))
    csvfile(folder/"reduction.csv",result)
    atomic(folder/"reduction.md",table(result))
    return result


def organization(study,p,pi,key,folder,A,B,C,D,I):
    if key=="multiplicity":return multiplicity(study,p,folder)
    if key=="h_a":return screen(study,p,folder,A,4)
    if key=="h_i":
        out=screen(study,p,folder,I)
        out["transition"]=surface(study,p,folder,"fuse_penalty","bypass_meta_vis",(.15,1.2),(.15,.9))
        return out
    if key=="h_t":return contrasts(study,p,folder,timing_only=True)
    if key=="h_b":
        out=screen(study,p,folder,B)
        extra=[dict(p,prior_stickiness=v,vis_asymmetry=w) for v,w in product((.1,.75),(-.3,.3))]
        blocks(study,folder,"sensitivity",extra,True)
        return out
    if key=="h_c":return screen(study,p,folder,C)
    if key=="h_d":
        from fractions import Fraction
        a,b=Fraction(str(p["p_am"])),Fraction(str(p["audit_vis"]))
        laws=[]
        for joint in [min(a,b),max(0,a+b-1)]:
            mass=[joint,a-joint,b-joint,1-a-b+joint]
            err=max(abs(mass[0]+mass[1]-a),abs(mass[0]+mass[2]-b))
            check(err==0 and min(mass)>=0,"marginal drift")
            laws.append(dict(joint=list(map(float,mass)),analytic_marginal_error=float(err)))
        atomic(folder/"copula.json",dict(laws=laws,p=float(a),q=float(b)))
        return screen(study,p,folder,D)
    if key=="h_x":return contrasts(study,p,folder)
    if key=="h_e":return reduction(study,p,pi,folder)
    if key=="h_f":return bias(study,p,folder)
    raise KeyError(key)
