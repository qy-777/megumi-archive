import csv
import io
import itertools
import time
from pathlib import Path
import numpy as np
import torch
from experiments.night_state import atomic,read,files,sha,SEED,LIMIT,ROOT
from experiments.night_solve import mean,check,matrices,fidelity,GraphCFR
from experiments._suite_common import dirichlet_shift_ensemble
from experiments.templates.audit_stats import analyze,design,markdown


def csvfile(path,records):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(records[0]))
    w.writeheader(); w.writerows(records)
    atomic(path,buf.getvalue())


def table(rows,cols=None):
    cols=cols or list(rows[0])
    def cell(v):
        return f"{v:.6g}" if isinstance(v,(float,np.floating)) else str(v)
    return "\n".join(["|"+"|".join(cols)+"|","|"+"---|"*len(cols)]+
                    ["|"+"|".join(cell(r[k]) for k in cols)+"|" for r in rows])+"\n"


def numerical(study,records,folder):
    atomic(folder/"numerics.json",dict(max_mc_se=max(r["mc_se"] for r in records),
        min_regret_drop=min(r["nr_drop"] for r in records)))
    study.numerical(records)


def execute(study,folder,func):
    folder.mkdir(parents=True,exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    payload=dict(status="FAILED",seed=SEED,train=study.train,evaluation=study.eval,
                 iterations=study.steps,anchor_iterations=study.anchor_steps,
                 fast=study.fast,runs_per_solve=8,replicates=study.reps)
    try:
        payload["summary"]=func()
        for path in folder.glob("*.json"):
            if path.name in ("mean.json","cvar10.json"):
                payload[path.stem]=read(path)
        check(torch.cuda.max_memory_allocated()<LIMIT,"GPU memory")
        payload["status"]="PASS"
    except BaseException as exc:
        payload["error"]=str(exc)
        raise
    finally:
        if study.traces:atomic(folder/"training.json",study.traces)
        if (folder/"calibration.json").exists():
            payload["calibration"]=read(folder/"calibration.json")
            steps=payload["calibration"]
            csvfile(folder/"calibration.csv",[dict(round=q["round"],status=q["status"],**q["observed"]) for q in steps])
        payload["peak_bytes"]=torch.cuda.max_memory_allocated()
        payload["seconds"]=time.monotonic()-start
        payload["sha256"]={k:v for k,v in files(folder).items() if not k.endswith(".log") and k!="manifest.json"}
        atomic(folder/"manifest.json",payload)
        torch.cuda.empty_cache()


def wiring(study,base,factors,contexts,folder,policy,filename="factor_wiring_check.json"):
    rows=[];mats=[]
    for k,levels in factors.items():
        for v in levels:
            p={**base,**contexts.get(k,{}),k:v}
            rows.append(p)
            mats.append(matrices(p["Q"],p["alpha"]))
    report={}
    for start in range(0,len(rows),8):
        subset=rows[start:start+8]
        g=GraphCFR(study.spec,subset,mats[start:start+8],SEED)
        pi=policy.expand(len(subset),-1,-1).contiguous()
        # One pair at a time to match counter random numbers exactly.
        for j in range(0,len(subset),2):
            name=list(factors)[(start+j)//2]
            changed=not (torch.equal(g.params[j],g.params[j+1]) and
                         torch.equal(g.cdf[j],g.cdf[j+1]))
            probes=[]
            for index in (start+j,start+j+1):
                env=GraphCFR(study.spec,[rows[index]],[mats[index]],SEED)
                raw,_=env.simulate(pi[:1],4096,SEED+555)
                pay,keys=env.simulate(pi[:1],4096,SEED+555,True)
                probes.append((raw,pay,keys))
            deltas=[float((a-b).abs().max()) for a,b in zip(*probes)]
            report[name]=dict(levels=factors[name],context=contexts.get(name,{}),
                changed=changed,delta=deltas,wired=changed and max(deltas)>0)
    atomic(folder/filename,report)
    bad=[k for k,v in report.items() if not v["wired"]]
    check(not bad, f"inactive {bad}")
    return len(report)


from experiments.night_oos import oos
