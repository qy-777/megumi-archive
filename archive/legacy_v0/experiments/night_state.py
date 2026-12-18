"""Atomic run ledger. All file references are relative to the repository."""
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Published checkpoints contain machine-local timestamps and completed nodes.
# A fresh checkout must never resume them or overwrite their evidence.
ARCHIVE = ROOT/"results"
RESULTS = ROOT/"reruns"/"overnight"
CP = RESULTS/"overnight_checkpoint.json"
EXT = RESULTS/"megumi_n8_t8_ext"
ORG = RESULTS/"bureaucracy_n8_t16"
PLAN = {"CP-0":["engine"], "CP-1":["anchor","suite_g","suite_h","suite_i","oos"],
        "CP-2A":["anchor","multiplicity","h_a","h_i","h_t"],
        "CP-2B":["h_b","h_c","h_d","h_x","h_e","h_f","oos"], "CP-3":["audit"]}
SEED = 20261215
LIMIT = 14*10**9


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    if not isinstance(data,str):
        data = json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist())
    with tmp.open("w",encoding="utf8",newline="") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(10):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt==9:raise
            time.sleep(min(1.,.025*2**attempt))


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def history():
    return {p.relative_to(ROOT).as_posix(): [sha(p),p.stat().st_mtime_ns]
            for d in ("megumi_n4_t4","megumi_n8_t8")
            for p in (ARCHIVE/d).rglob("*") if p.is_file()}


def pending():
    return dict(status="PENDING",seconds=0,peak_bytes=0,sha256={})


def start():
    if CP.exists():
        return read(CP)
    h=history()
    if {k:v[0] for k,v in h.items()}!=read(ROOT/"tests/archive_sha256.json"):
        raise ValueError("Historical hashes differ before execution")
    state=dict(started=time.time(),seed=SEED,history=h)
    for stage,keys in PLAN.items():
        state[stage]=dict(pending(),nodes={k:pending() for k in keys},smoke=pending())
    atomic(CP,state)
    return state


def files(folder):
    return {p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix!=".tmp" and p!=folder/"audit_manifest.json"}


def verify(folder, hashes):
    return all((folder/k).is_file() and sha(folder/k)==v for k,v in hashes.items())


if __name__=="__main__":
    print(len(start()["history"]))
