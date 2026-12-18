"""Topology-independent calibration and paired OOS diagnostics."""
import csv
import json
from pathlib import Path

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def propose(history,bands,rules):
    """Interpolate across the tightest observed bracket; never extrapolate from it."""
    last=history[-1]
    p=dict(last["parameters"])
    for metric,(param,gain,cap,lo,hi) in rules.items():
        if metric not in last["failed"]:continue
        target=sum(bands[metric])/2
        old=float(p[param])
        samples=[(float(r["parameters"][param]),float(r["observed"][metric])) for r in history]
        brackets=[(x,y,z,w) for x,y in samples for z,w in samples
                  if x<z and (y-target)*(w-target)<0]
        lower,upper=max(lo,old-cap),min(hi,old+cap)
        if brackets:
            x,y,z,w=min(brackets,key=lambda pair:pair[2]-pair[0])
            lower=max(lower,x)
            upper=min(upper,z)
            estimate=x+(target-y)*(z-x)/(w-y)
            if not x+1e-8 < estimate < z-1e-8:
                estimate=(x+z)/2
        else:
            estimate=old+gain*(target-last["observed"][metric])
        check(upper>lower,"empty search interval")
        estimate=min(upper,max(lower,estimate))
        def tried(v):return any(abs(u-v)<1e-8 for u,_ in samples)
        if tried(estimate):
            points=sorted({lower,upper,*[v for v,_ in samples if lower<v<upper]})
            intervals=list(zip(points,points[1:]))
            left,right=max(intervals,key=lambda pair:pair[1]-pair[0])
            estimate=(left+right)/2
        check(not tried(estimate),"parameter resolution exhausted")
        p[param]=estimate
    return p

def oracle_equivalence(anchor, oracle):
    """Compare paired utility means in the original floating-point precision."""
    a, b = np.asarray(anchor), np.asarray(oracle)
    check(a.ndim == 1 and a.size and a.shape == b.shape, "utility dimensions")
    check(a.dtype == b.dtype and np.isfinite([a, b]).all(), "precision or finite values")
    diff = np.abs(a.astype(float) - b.astype(float))
    tol = np.finfo(a.dtype).eps if a.dtype.kind == "f" else 0
    check(np.all(diff <= tol), f"zero shift mismatch {diff.tolist()}")
    return diff.tolist()


def sensitivity_gate(rows, metric):
    """Independent environments, paired paths. Require a signed signal in both tiers."""
    stats = {}
    for tier, lo, hi in (("local", .005, .02), ("stress", .03, .08)):
        group = [r for r in rows if r["tier"] == tier]
        check(len(group) >= 2, "missing paired environments")
        q, y, se = np.array([[r["dQ"], r["delta_"+metric], r["paired_se_"+metric]]
                             for r in group], dtype=float).T
        check(np.isfinite([q,y,se]).all() and (se >= 0).all() and
              ((abs(q) >= lo) & (abs(q) <= hi)).all(), "invalid paired measurements")
        slope = (q @ y) / (q @ q)
        error = np.linalg.norm(q * se) / (q @ q)
        corr = float(np.corrcoef(q,y)[0,1]) if np.ptp(q) and np.ptp(y) else None
        stats[tier] = dict(signed_slope=float(slope), slope=float(abs(y).sum()/abs(q).sum()),
                           r=corr, slope_se=float(error), response=float(abs(y).mean()),
                           paired_mc_se=float(np.linalg.norm(se)/len(q)))
    a, b = stats.values()
    direction = a["signed_slope"] * b["signed_slope"] > 0
    detectable = all(abs(v["signed_slope"]) > 2*v["slope_se"] and
                     v["response"] > 2*v["paired_mc_se"] for v in stats.values())
    return dict(metric=metric, consistent=direction, mean_abs_delta=b["response"],
                twice_mc_se=2*b["paired_mc_se"], **stats,
                status="PASS" if direction and detectable else "FAILED")


def dual_oos_report(folder, records, probe, zero, metric):
    """Write paired observations and compare elasticities for the same outcome."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    check(zero["status"] == "PASS" and len(zero["absolute_error"]) > 0 and
          np.all(np.asarray(zero["absolute_error"]) <= zero.get("epsilon", 0)), "zero probe")
    gate = sensitivity_gate(records, metric)
    check(probe and all(r["metric"] == metric and -.08 <= r["dQ_A"] <= -.03
                        for r in probe), "unilateral probe")
    for row in probe:
        row["elasticity"] = abs(row["delta"]/row["dQ_A"])
    elasticity = float(np.mean([r["elasticity"] for r in probe]))
    check(np.isfinite(elasticity), "invalid elasticity")
    for filename, rows in (("oos.csv", records), ("oos_unilateral.csv", probe)):
        with (folder/filename).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# 双口径 OOS · "+gate["status"], "", "零扰动误差 "+str(zero["absolute_error"]),
             "", "|档位|维度|绝对斜率|有符号斜率|r|平均绝对响应|配对 MC_SE|",
             "|---|---|---:|---:|---:|---:|---:|"]
    for key in records[0]:
        if key.startswith("delta_"):
            name = key[6:]
            result = sensitivity_gate(records, name)
            for tier in ("local","stress"):
                v = result[tier]
                lines.append(f"|{tier}|{name}|{v['slope']:.6g}|{v['signed_slope']:.6g}|"
                             f"{v['r']}|{v['response']:.6g}|{v['paired_mc_se']:.6g}|")
    lines += ["", f"{metric} 单边平均绝对弹性 {elasticity:.6g}，全局压力档斜率 {gate['stress']['slope']:.6g}。",
              "", "[全局观测](oos.csv) · [单边观测](oos_unilateral.csv)"]
    (folder/"oos_report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    (folder/"oos_gate.json").write_text(json.dumps(gate, allow_nan=False), encoding="utf8")
    check(gate["status"] == "PASS", "OOS detectability or direction")
    return gate


def run_dual_oos(folder, plan, policy, train, paths, environments, zero):
    """Use the same training closure and independent paired evaluation paths."""
    from experiments._suite_common import dirichlet_shift_ensemble
    base = plan.matrices
    edges = list(plan.target_edges)
    check(edges and len(set(edges)) == len(edges) and min(edges) >= 0 and
          max(edges) < len(base) and plan.probe_count > 0, "target edges or count")
    j = plan.target_index
    metric = f"u{j}"
    rows, probe = [], []
    for tier, seed, m, q in environments:
        a = paths(policy, base, seed)
        b = paths(policy, m, seed)
        c = paths(train(m), m, seed)
        check(len(a) > 1 and 0 <= j < a.shape[1] and np.isfinite([a,b,c]).all(),
              "invalid evaluation")
        diff = b-a
        row = dict(tier=tier, eval_seed=seed, dQ=q)
        for k,(x,y,z) in enumerate(zip(a.mean(0),b.mean(0),c.mean(0))):
            for label,value in dict(base=x, fixed=y, oracle=z, delta=diff[:,k].mean(),
                    paired_se=diff[:,k].std(ddof=1)/np.sqrt(len(a)),
                    retention=y/x if x else None, vs_oracle=y/z if z else None).items():
                row[f"{label}_u{k}"] = value
        rows.append(row)
    # Measure fidelity on the selected subgraph only.
    selected = base[edges]
    for attempt in range(20*plan.probe_count):
        seed = plan.seed+900001+attempt
        sample, _, _ = dirichlet_shift_ensemble(selected, plan.fidelity, (.03,.08), 1, seed, 12)
        q = plan.fidelity(sample[0])[0] - plan.fidelity(selected)[0]
        if not -.08 <= q <= -.03:
            continue
        m = base.copy()
        m[edges] = sample[0]
        d = (paths(policy,m,seed)-paths(policy,base,seed))[:,j]
        probe.append(dict(metric=metric, edges=str(edges), eval_seed=seed, dQ_A=q,
                          delta=d.mean(), paired_se=d.std(ddof=1)/np.sqrt(len(d))))
        if len(probe) == plan.probe_count:
            break
    check(len(probe) == plan.probe_count, "unilateral sample budget exhausted")
    return dual_oos_report(folder, rows, probe, zero, metric)

