"""Compare the anchor and re-trained policies under matched training randomness."""
import numpy as np
import torch
from experiments.templates.safeguards import oracle_equivalence, sensitivity_gate
from scipy.special import gammainc, gammaincinv
from experiments.night_state import SEED,atomic
from experiments.night_solve import ensemble,matrices,fidelity,check,GraphCFR
from experiments._suite_common import dirichlet_shift_ensemble


def retrain(study,p,center):
    base=matrices(p["Q"],p["alpha"])
    if np.array_equal(center,base):
        sample=ensemble(p,study.reps,SEED+7)
    else:
        # Recover the uniforms of the original gamma draws. Transport each
        # quantile to its shifted shape, then renormalize the same rows.
        raw=np.random.default_rng(SEED+7).gamma(45*base,size=(study.reps,*base.shape))
        uniforms=gammainc(45*base,raw)
        raw=gammaincinv(45*center,np.clip(uniforms,1e-15,1-1e-15))
        sample=raw/raw.sum(-1,keepdims=True)
    pi=study.fit([dict(p) for _ in range(study.reps)],sample,anchor=True,seed=SEED)
    check(study.traces[-1]["drop"]>=.90,"oracle NR")
    return pi.mean(0)


def evaluate(study,p,m,policy,seed):
    g=GraphCFR(study.spec,[p],[m],seed)
    y,_=g.simulate(policy.contiguous(),study.eval,seed)
    return y[:4].double()


def sem(y):
    return y.std(1)/np.sqrt(y.shape[1])


def zero_probe(study,p,policy):
    m=matrices(p["Q"],p["alpha"])
    ref=evaluate(study,p,m,policy,SEED+999)
    retrained=retrain(study,p,m)
    obs=evaluate(study,p,m,retrained,SEED+999)
    delta=(obs.mean(1)-ref.mean(1)).abs()
    se=torch.maximum(sem(ref),sem(obs))
    check(float(se.max())<.002,"zero SE")
    oracle_equivalence(ref.mean(1).cpu().numpy(), obs.mean(1).cpu().numpy())
    return dict(status="PASS",parameters=p,seed=SEED,matrix_seed=SEED+7,
                discount=.90,iterations=study.anchor_steps,train=study.train,
                evaluation=study.eval,ensemble_size=study.reps,policy_max_diff=float((policy-retrained).abs().max()),
                metrics=study.metrics[:4],anchor=ref.mean(1).tolist(),oracle=obs.mean(1).tolist(),
                absolute_error=delta.tolist(),mc_se=se.tolist())


def unilateral(study,p,policy,total):
    # Linear edge index follows the sender-major directed layout.
    org=study.spec.horizon==16
    paths=[(0,2),(2,4),(0,5),(5,4)] if org else [(0,1)]
    indices=[i*7+j-int(j>i) for i,j in paths]
    base=matrices(p["Q"],p["alpha"])
    out=[]
    for i,shift in enumerate(np.random.default_rng(SEED+900001).uniform(-.08,-.03,total)):
        m=base.copy()
        m[indices]=matrices(p["Q"]+shift,p["alpha"])[indices]
        dq=fidelity(m[indices])[0]-fidelity(base[indices])[0]
        check(-.08<=dq<=-.03,"unilateral fidelity")
        rest=np.delete(np.arange(len(m)),indices)
        check(np.array_equal(base[rest],m[rest]),"opponent drift")
        seed=SEED+900001+i*100003
        a=evaluate(study,p,base,policy,seed)
        b=evaluate(study,p,m,policy,seed)
        check(max(float(sem(a).max()),float(sem(b).max()))<.002,"unilateral SE")
        out.append(dict(rep=i,dQ_A=dq,metric=study.metrics[0],edges=str(paths),
                    base=float(a[0].mean()),fixed=float(b[0].mean()),
                    delta=float((b-a)[0].mean()),paired_se=float(sem(b-a)[0]),
                    elasticity=abs(float((b-a)[0].mean())/dq)))
    return out


def oos(study,p,policy,folder,fast):
    from experiments.night_reports import csvfile,table
    check(p["pure_channel_mediation"]==1,"channel-only settlement required")
    zero=zero_probe(study,p,policy)
    atomic(folder/"oracle_zero.json",zero)
    total=4 if fast else 50
    out={"zero":zero}
    records=[]
    dims=study.metrics[:4]
    display=[]
    for tier,band,conc,off in [("local",(.005,.02),45,700001),("stress",(.03,.08),12,800001)]:
        base=matrices(p["Q"],p["alpha"])
        seed=SEED+off
        envs,dq,da=dirichlet_shift_ensemble(base,fidelity,band,total,seed,conc,tier=="local")
        check((abs(dq)>=band[0]).all() and (abs(dq)<=band[1]).all(),tier)
        if tier=="local":check((abs(da)<=.02).all(),"secondary drift")
        np.save(folder/(tier+".npy"),envs)
        deltas=[];errors=[]
        for i,m in enumerate(envs):
            trial=seed+i*100003
            row=dict(tier=tier,rep=i,dQ=dq[i],secondary=da[i],eval_seed=trial)
            a=evaluate(study,p,base,policy,trial)
            b=evaluate(study,p,m,policy,trial)
            oracle=retrain(study,p,m)
            c=evaluate(study,p,m,oracle,trial)
            row["oracle_nr_drop"]=study.traces[-1]["drop"]
            for label,y in zip(("base","fixed","oracle"),(a,b,c)):
                row.update({label+"_"+k:v for k,v in zip(dims,y.mean(1).tolist())})
                row[label+"_mc_se"]=float(sem(y).max())
                check(row[label+"_mc_se"]<.002,"OOS standard error")
            diff=b-a
            deltas.append(diff.mean(1).tolist())
            errors.append(sem(diff).tolist())
            for j,k in enumerate(dims):
                row["delta_"+k]=deltas[-1][j]
                row["paired_se_"+k]=errors[-1][j]
                for name,ref in (("retention","base"),("vs_oracle","oracle")):
                    den=row[ref+"_"+k]
                    row[name+"_"+k]=row["fixed_"+k]/den if den else None
            records.append(row)
            csvfile(folder/"oos.csv",records)
        y=np.asarray(deltas)
        slopes=np.abs(y).mean(0)/np.abs(dq).mean()
        summary={}
        for j,k in enumerate(dims):
            r=float(np.corrcoef(dq,y[:,j])[0,1]) if np.ptp(y[:,j]) else None
            summary[k]=dict(slope=slopes[j],signed_slope=float(dq@y[:,j]/(dq@dq)),r=r,
                            response=float(abs(y[:,j]).mean()),
                            paired_mc_se=float(np.linalg.norm(np.asarray(errors)[:,j])/total),
                            mean_single_se=float(np.mean(np.asarray(errors)[:,j])))
            display.append(dict(tier=tier,metric=k,**summary[k]))
        out[tier]=dict(sensitivity=float(slopes.mean()),per_dimension=summary,
                       min_dq=float(min(abs(dq))),max_dq=float(max(abs(dq))))
        print(tier,slopes,flush=True)
    probe=unilateral(study,p,policy,4 if fast else 10)
    csvfile(folder/"oos_unilateral.csv",probe)
    out["unilateral"]=float(np.mean([r["elasticity"] for r in probe]))
    stress=out["stress"]["per_dimension"]
    local=out["local"]["per_dimension"]
    best=max(stress,key=lambda k:stress[k]["response"])
    out["gate"]=sensitivity_gate(records,best)
    passed=out["gate"]["status"]=="PASS"
    atomic(folder/"oos.json",out)
    atomic(folder/"oos_report.md","# 双口径 OOS\n\n零偏移逐维绝对差 "+str(zero["absolute_error"])+
        "。锚点与 Oracle 同参数、同训练规模、同种子、逐环境均用十组矩阵均策。\n\n"+
        table(display)+"\n全局四维平均绝对斜率 local %.6f，stress %.6f。"%(out["local"]["sensitivity"],out["stress"]["sensitivity"])+
        "r 是 Pearson 相关。方向按过原点斜率的符号比较，最大响应维度为 "+best+
        "。配对均值 MC-SE 为独立环境配对标准误平方和的平方根除以环境数，未包含跨环境分布误差。[保持率和相对 Oracle](oos.csv)。"+
        "\n\n## 单边退化\n\n仅改主角指定有向边。科层按路径各边平均正确率变化作分母。平均绝对弹性 %.6f。\n\n"%out["unilateral"]+table(probe))
    check(passed, f"stress detectability/direction failed: {out['gate']}")
    return out
