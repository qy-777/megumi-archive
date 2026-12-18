import time
from experiments.night_state import (CP,PLAN,EXT,ORG,ROOT,RESULTS,SEED,LIMIT,
    read,atomic,files,history,verify,sha)


def manifest(directory,state):
    reports={}
    for p in sorted(directory.rglob("manifest.json")):
        rec=read(p)
        reports[p.parent.relative_to(directory).as_posix()]={
            k:v for k,v in rec.items() if k!="sha256"}
    for p in sorted(directory.rglob("calibration.json")):
        reports[p.relative_to(directory).as_posix()]=read(p)
    stages=["CP-1"] if directory==EXT else ["CP-2A","CP-2B"]
    status="PASS" if all(state[k]["status"]=="PASS" for k in stages) else "FAILED"
    atomic(directory/"audit_manifest.json",dict(status=status,seed=SEED,records=reports,
        checkpoint={k:state[k] for k in stages},
        source_sha256={f.relative_to(ROOT).as_posix():sha(f)
        for d in ["core","experiments","scenarios","solvers"]
        for f in (ROOT/d).rglob("*") if f.suffix in (".py",".cuh")},
        sha256=files(directory)))


def phase(state,k,run_node):
    ext=k=="CP-1"
    root=EXT if ext else ORG
    cli=["experiments.run_megumi_n8_t8_ext"] if ext else [
        "experiments.run_bureaucracy_n8_t16","--stage","1" if k=="CP-2A" else "2"]
    smoke=root/"_fast_smoke"
    if not ext: smoke=smoke/k
    if state[k]["smoke"]["status"]=="FAILED" and not verify(smoke,state[k]["smoke"]["sha256"]):
        raise ValueError(f"changed smoke evidence in {smoke}")
    try:
        if not run_node(state,k,"smoke",cli+["--fast"],smoke,True):
            state[k]["status"]="FAILED"
            for key in PLAN[k]:
                state[k]["nodes"][key]["blocked_by"]="smoke"
            # Smoke failures identify the actual failing gate, not a completed full suite.
            problem="oos" if ext or k=="CP-2B" else "anchor"
            info=state[k]["nodes"][problem]
            info.update(status="FAILED",scope="smoke only",diagnostic=state[k]["smoke"].get("diagnostic",""),
                        sha256=state[k]["smoke"]["sha256"],peak_bytes=state[k]["smoke"]["peak_bytes"],
                        seconds=state[k]["smoke"]["seconds"])
            return False
        for key in PLAN[k]:
            state[k]["nodes"][key].pop("blocked_by",None)
            if not run_node(state,k,key,cli+["--node",key],root/key):
                state[k]["status"]="FAILED"
                return False
        state[k]["status"]="PASS"
        return True
    finally:
        atomic(CP,state)
        manifest(root,state)


def execute(state,stop,run_node,regression):
    # Both first-stage smoke gates precede the first full experiment.
    gates=[]
    for k,script,folder in [("CP-1",["experiments.run_megumi_n8_t8_ext"],EXT/"_fast_smoke"),
                            ("CP-2A",["experiments.run_bureaucracy_n8_t16","--stage","1"],ORG/"_fast_smoke/CP-2A")]:
        gates.append(run_node(state,k,"smoke",script+["--fast"],folder,True))
    if all(gates):
        for key in ("CP-1","CP-2A","CP-2B"):
            if not phase(state,key,run_node) or stop==key:
                if stop==key:return
                break
    for root in (EXT,ORG):manifest(root,state)
    state["preflight_hashes"]={root.name:verify(root,read(root/"audit_manifest.json")["sha256"])
                               for root in (ORG,EXT)}
    state["preflight_hashes"]["history"]=history()==state["history"]
    atomic(CP,state)
    regression(state,"CP-3")
    finish(state)


def finish(state):
    """Verify frozen run records, then seal the final log and generate the one-page report."""
    import re
    checks=dict(state.get("preflight_hashes",{}))
    checks["timestamps_and_hashes"]=history()==state["history"]
    records={}
    for root in (EXT,ORG):
        root.mkdir(parents=True,exist_ok=True)
        if (root/"audit_manifest.json").exists():
            checks[root.name+"_before_seal"]=verify(root,read(root/"audit_manifest.json")["sha256"])
        for sub in root.rglob("manifest.json"):
            checks[sub.parent.relative_to(ROOT).as_posix()]=verify(sub.parent,read(sub)["sha256"])
        if not all(checks.values()):continue
        manifest(root,state)
        audit=read(root/"audit_manifest.json")
        checks[root.name+"_complete"]=files(root)==audit["sha256"]
        checks[root.name+"_source"]=verify(ROOT,audit["source_sha256"])
        records[root.name]=sha(root/"audit_manifest.json")
    audit=state["CP-3"]
    audit["checks"]=checks
    audit["sha256"].update(records)
    if not all(checks.values()):audit["status"]="FAILED"
    success=all(state[k]["status"]=="PASS" for k in PLAN)
    state["status"]="PASS" if success else "FAILED"
    state["elapsed_s"]=time.time()-state["started"]
    log=EXT/"regression/CP-3/full/audit.log"
    output=log.read_text(encoding="utf8") if log.exists() else ""
    matches=re.findall(r"(\d+ passed[^\n]*)",output)
    lines=["# 晨起总审计 · "+state["status"],"",
           "主种子 20261215。阶段耗时为受控子进程累计，峰值为 PyTorch 已分配显存。全流程墙钟 %.1f 秒。"%state["elapsed_s"],
           "","|检查点|状态|秒|峰值 MiB|范围|","|---|---|---:|---:|---|"]
    labels=["引擎与历史回归","基准扩展","科层锚点与主设计","科层扩展","文件完整性与回归"]
    for k,label in zip(PLAN,labels):
        item=state[k]
        lines.append(f'|{k}|{item["status"]}|{item["seconds"]:.1f}|{item["peak_bytes"]/2**20:.1f}|{label}|')
    lines+=["","## 统计证据与边界",""]
    from experiments.night_summary import report
    lines.extend(report(state))
    lines+=["","## 完整性","",
            f'历史 {len(state["history"])} 个文件的 SHA-256 与时间戳核验 {checks["timestamps_and_hashes"]}。清单及分套核验 {all(checks.values())}。pytest '+(matches[-1] if matches else "未通过或未运行")+"。",
            "","[检查点](overnight_checkpoint.json) · [基准清单](megumi_n8_t8_ext/audit_manifest.json) · [科层清单](bureaucracy_n8_t16/audit_manifest.json) · [回归日志](megumi_n8_t8_ext/regression/CP-3/full/audit.log)"]
    for stage in PLAN:
        item=state[stage]
        item["sha256"]["smoke"]=item["smoke"]["sha256"]
    state["finished"]=time.time()
    atomic(CP,state)
    atomic(RESULTS/"MORNING_AUDIT_SUMMARY.md","\n".join(lines)+"\n")
