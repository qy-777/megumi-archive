"""Unattended staged execution. Only the controller writes the checkpoint."""
import argparse
import os
import subprocess
import sys
import time
from experiments.night_state import (CP,ROOT,PLAN,EXT,ORG,SEED,LIMIT,RESULTS,
    atomic,files,history,read,sha,start,verify)


RETRY=False

def budget(state,phase):
    group=["CP-2A","CP-2B"] if phase.startswith("CP-2") else [phase]
    used=sum(state[s]["seconds"] for s in group)
    total=max(time.time()-state["started"],sum(state[s]["seconds"] for s in PLAN))
    return min(7200-used,21600-total)


def run_node(state,phase,key,cmd,folder,smoke=False):
    info=state[phase]
    node=info["smoke"] if smoke else info["nodes"][key]
    if node["status"]=="PASS":
        if not verify(folder,node["sha256"]):
            raise ValueError(f"checkpoint hash mismatch: {folder}")
        return True
    if node["status"]=="FAILED" and not RETRY: return False
    folder.mkdir(parents=True,exist_ok=True)
    log=folder/(key+".log")
    t=time.time()
    if node["status"]=="RUNNING":
        interrupted=t-node["started"]
        node["seconds"]+=interrupted
        info["seconds"]+=interrupted
    if node["status"]!="PENDING":
        node.setdefault("attempts",[]).append({k:v for k,v in node.items() if k!="attempts"})
    node.update(status="RUNNING",started=t)
    info["status"]="RUNNING"
    atomic(CP,state)
    print(phase,key,"--fast" if smoke else "full",flush=True)
    env=dict(os.environ,OMP_NUM_THREADS="2",PYTHONUTF8="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    ok=False
    try:
        with log.open("w",encoding="utf8") as f:
            result=subprocess.run([sys.executable,"-u","-m",*cmd],stdout=f,
                stderr=subprocess.STDOUT,timeout=max(0,budget(state,phase)),env=env,cwd=ROOT)
        ok=result.returncode==0
    except subprocess.TimeoutExpired:
        node["reason"]="timeout"
    elapsed=time.time()-t
    node["seconds"]+=elapsed
    info["seconds"]+=elapsed
    peak=0
    if cmd[0]=="pytest":
        import re
        peaks=re.findall(r"GPU allocated peak (\d+)",log.read_text(encoding="utf8"))
        if peaks: peak=max(map(int,peaks))
        if not smoke: ok=ok and bool(peaks) and "skipped" not in log.read_text(encoding="utf8")
    else:
        report=folder/"manifest.json"
        if report.exists():
            data=read(report)
            peak=data["peak_bytes"]
            ok=ok and data["status"]=="PASS" and verify(folder,data["sha256"])
        else: ok=False
    ok=ok and peak<LIMIT
    node.update(status="PASS" if ok else "FAILED",peak_bytes=max(peak,node["peak_bytes"]),sha256=files(folder))
    info["peak_bytes"]=max(info["peak_bytes"],peak)
    if not ok:
        node["diagnostic"]=log.read_text(encoding="utf8",errors="replace")[-1400:]
        info["status"]="FAILED"
    else:
        node.pop("diagnostic",None)
        node.pop("scope",None)
    if not smoke: info["sha256"][key]=sha(folder/"manifest.json" if (folder/"manifest.json").exists() else log)
    atomic(CP,state)
    print(phase,key,node["status"],round(elapsed,2),flush=True)
    return ok


def regression(state,phase):
    folder=EXT/"regression"/phase
    key=PLAN[phase][0]
    for fast in (True,False):
        cmd=["pytest","-s","-q"]+(["tests/test_overnight.py","tests/test_boundaries.py"] if fast else [])
        if not run_node(state,phase,key,cmd,folder/"_fast_smoke" if fast else folder/"full",fast):
            return False
    state[phase]["status"]="PASS"
    atomic(CP,state)
    return True


def main(stop):
    state=start()
    if state.get("finished") and not RETRY and stop=="CP-3":
        if history()!=state["history"]:raise ValueError("archive drift")
        for root in (EXT,ORG):
            if sha(root/"audit_manifest.json")!=state["CP-3"]["sha256"][root.name] or files(root)!=read(root/"audit_manifest.json")["sha256"]:
                raise ValueError(f"drift in {root}")
        if (RESULTS/"MORNING_AUDIT_SUMMARY.md").exists():return
    if not regression(state,"CP-0"):
        if stop=="CP-3":
            from experiments.night_audit import finish
            state["CP-3"]["status"]="FAILED"
            finish(state)
        return
    if stop=="CP-0":return
    from experiments.night_audit import execute
    execute(state,stop,run_node,regression)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--through",choices=list(PLAN),default="CP-3")
    parser.add_argument("--retry-failed",action="store_true")
    args=parser.parse_args()
    RETRY=args.retry_failed
    main(args.through)
