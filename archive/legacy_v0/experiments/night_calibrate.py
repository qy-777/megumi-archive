"""Use only the declared grid and retain all evaluated candidates."""
import torch
from experiments.templates.safeguards import propose
from experiments.night_state import read,atomic
from experiments.night_solve import Study,mean,check


def calibrate(study,base,folder,grid):
    path=folder/"calibration.json"
    history=read(path) if path.exists() else []
    if history and history[-1]["status"]=="PASS":
        return history[-1]["parameters"],torch.load(folder/"policy.pt",weights_only=True)
    for idx in range(len(history),6):
        p=base.copy() if idx==0 else grid(history,idx)
        check(not any(r["parameters"]==p for r in history),"repeated calibration point")
        rows,pi=study.solve([p],True)
        m=mean(rows)
        bad=study.spec.health(m)
        check_se=max(r["mc_se"] for r in rows)
        if check_se>=.002:bad["max_se"]=check_se
        if m["nr_drop"]<.9:bad["nr_drop"]=m["nr_drop"]
        print("anchor",idx,{k:round(v,5) for k,v in m.items()},bad,flush=True)
        history.append(dict(round=idx,trust_quantile=study.quantile,parameters=p,observed=m,failed=bad,replicates=rows,
            status="FAILED" if bad else "PASS",training=study.traces[-1]))
        if not bad:
            torch.save(pi.mean(0),folder/"policy.pt")
        atomic(path,history)
        if not bad:return p,pi.mean(0)
    raise ValueError(f"bounded calibration exhausted: {history[-1]['failed']}")


