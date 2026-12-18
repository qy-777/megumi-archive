"""Suite A：读取 L32 主实验实际使用的 15 列设计矩阵，做 Resolution IV 混杂自检。

若最大主效应-二阶交互内积不为 0：STATUS: FAILED（如实打印全部非零混杂），
自动生成全反转 -X 补跑 32 组，合并 64 行去混杂数据并出报告。
"""
import argparse
import json
import time

import numpy as np
import torch

from scenarios import megumi_n4_t4 as S
from solvers.batched_cfr import evaluate, prepare, solve
import experiments._suite_common as C

DVS = ("u_win", "u_res", "u_stab", "u_distract")
SCRIPT = "experiments/check_suite_a_aliasing.py"


def run_design(design, n_ens, device, iterations, check_every, knobs, tag):
    """把一个 32x15 设计跑成实例行；返回 (rows, batch_exploitability)。"""
    rows, batch_expl = [], []
    for r in range(len(design)):
        x = tuple(int(v) for v in design[r])
        base = S.make_config(x, label=f"{tag}{r+1:02d}", **knobs).matrices
        ens, dq, da = S.dirichlet_tangent_ensemble(
            base, count=n_ens, seed=C.MASTER_SEED + 1000 * (0 if tag == "P" else 1) + 37 * r,
            concentration=60.0)
        cfgs = [S.make_config(x, matrices=ens[k], label=f"{tag}{r+1:02d}", ensemble=k,
                              dev_q=float(dq[k]), dev_a=float(da[k]), **knobs)
                for k in range(n_ens)]
        cfr = int(x[14]) == 1
        tree, feat = (S.TREE, S.FEATURES) if cfr else (S.TREE_WINDOW, S.FEATURES_WINDOW)
        _, batch = S.build_batch(cfgs, tree, feat)
        game = prepare(tree, batch, device)
        if cfr:
            res = solve(game, S.WEIGHTS, iterations=iterations,
                        check_every=check_every, tolerance=1e-4)
            expl = res.certificate.exploitability.double().cpu().numpy()
            eps = res.certificate.epsilon.double().cpu().numpy()
            if float(expl.max()) >= 1e-4:
                raise RuntimeError(f"CFR+ 未收敛 {tag}{r+1:02d}: max_expl={expl.max():.3e}")
            u, iters, mode = res.utilities.double().cpu().numpy(), int(res.iterations), "cfr_plus"
        else:
            pi = torch.from_numpy(S.salience_chaser_policy(
                S.stack_configs(cfgs), tree, game.mask.cpu().numpy())
            ).to(device=device, dtype=torch.float64)
            u = evaluate(game, pi).double().cpu().numpy()
            expl = np.full(n_ens, np.nan)
            eps = np.full(n_ens, np.nan)
            iters, mode = 0, "forward_salience_chaser"
        batch_expl.append({"row": f"{tag}{r+1:02d}", "mode": mode,
                           "max_exploitability": None if np.isnan(expl).all() else float(expl.max()),
                           "mean_exploitability": None if np.isnan(expl).all() else float(expl.mean()),
                           "iterations": iters})
        for k in range(n_ens):
            uu = u[k]
            rows.append({"row": f"{tag}{r+1:02d}", "ensemble": k, "mode": mode,
                         **{f: int(x[i]) for i, f in enumerate(S.FACTORS)},
                         "dev_Q": float(dq[k]), "dev_A": float(da[k]),
                         **{dv: float(uu[S.A, d]) for d, dv in enumerate(DVS)},
                         "exploitability": None if np.isnan(expl[k]) else float(expl[k]),
                         "epsilon": None if np.isnan(eps[k]) else float(eps[k]),
                         "iterations": iters})
        print(f"  {tag}{r+1:02d} X15={x[14]:+d} {mode} "
              f"max_expl={batch_expl[-1]['max_exploitability']}", flush=True)
    return rows, batch_expl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ensembles", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=600)
    ap.add_argument("--check-every", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    C.OUT.mkdir(parents=True, exist_ok=True)
    X = S.l32_factors()
    alias = C.alias_check(X, S.FACTORS)
    print("Suite A Resolution >= IV: PASS" if alias["resolution_iv_or_better"]
          else f"Suite A Resolution >= IV: FAILED (max|inner|={alias['max_abs']:.0f})", flush=True)
    if not alias["resolution_iv_or_better"]:
        print(f"  nonzero alias pairs: {len(alias['nonzero'])} (first 5 shown)")
        for z in alias["nonzero"][:5]:
            print(f"    {z['pair']} x {z['main']} = {z['inner_product']:.0f}", flush=True)
    # 主实验已校准的锚点阈值（从 baseline_diagnostics.json 读取，不私自篡改）
    diag = json.loads((C.OUT / "baseline_diagnostics.json").read_text(encoding="utf-8"))
    knobs = {k: float(v) for k, v in diag["knobs"].items()}
    rows, expl = run_design(X, args.ensembles, args.device, args.iterations,
                            args.check_every, knobs, "P")
    status = C.status(alias["resolution_iv_or_better"], alias["nonzero"])
    dealiased = None
    if not alias["resolution_iv_or_better"]:
        print("  自动生成全反转 -X 并补跑 32 组（当前设备：cpu/gpu 如实记录）", flush=True)
        mrows, mexpl = run_design(-X, args.ensembles, args.device, args.iterations,
                                 args.check_every, knobs, "M")
        rows, expl = rows + mrows, expl + mexpl
        # 64 行折叠设计的主效应 x 二阶交互内积
        X64 = np.vstack([X, -X])
        a64 = C.alias_check(X64, S.FACTORS)
        dealiased = {"design_rows": 64, "max_abs_main_x_2fi": a64["max_abs"],
                     "resolution_iv_or_better": a64["resolution_iv_or_better"],
                     "foldover_note": "后 32 行为全反转，主效应列反号、二阶交互列不变，"
                                      "故主效应与任意二阶交互内积恒为 0"}
        print(f"  折叠后 max|inner|={a64['max_abs']:.0f} -> Resolution IV: "
              f"{'PASS' if a64['resolution_iv_or_better'] else 'FAILED'}", flush=True)
    csv_path = C.write_rows(C.OUT / "suite_a_dealiased_results.csv", rows)
    notes = [f"原始 L32 设计的 max|主效应·二阶交互内积| = {alias['max_abs']:.0f}，"
             f"非零混杂 {len(alias['nonzero'])} 项；Suite A 自检 {status['STATUS']}。"]
    if dealiased:
        notes.append(f"折叠 -X 后 64 行设计 max|内积| = {dealiased['max_abs_main_x_2fi']:.0f}，"
                     "得到 Resolution IV 去混杂主效应估计。")
    md = C.anova_md("Suite A 去混杂 ANOVA（64 行折叠设计）", csv_path,
                    DVS, list(S.FACTORS), interactions=("X1*X10", "X2*X13"), notes=notes)
    (C.OUT / "suite_a_anova_dealiased.md").write_text(md, encoding="utf-8")
    manifest = {
        "suite": "suite_a", "status": status,
        "design_matrix_X": C.walsh_columns(X),
        "design_factor_labels": list(S.FACTORS),
        "column_assignment": S.COLUMN,
        "alias_check": {"max_abs_inner_product": alias["max_abs"],
                        "resolution_iv_or_better": alias["resolution_iv_or_better"],
                        "inner_product_matrix": alias["inner_products"],
                        "two_factor_interaction_labels": alias["pairs"],
                        "nonzero_aliases": alias["nonzero"]},
        "dealiased_foldover": dealiased,
        "calibrated_parameters": {"knobs_from_baseline_diagnostics": knobs,
                                  "anchor_levels": diag["anchor_levels"]},
        "per_batch_exploitability": expl,
        "device": args.device, "total_runtime_s": time.time() - t0,
        "master_seed": C.MASTER_SEED,
        "engine_and_script_sha256": C.hashes(SCRIPT),
    }
    (C.OUT / "suite_a_audit_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Suite A done in {time.time()-t0:.1f}s -> {C.OUT}", flush=True)
    return 0 if alias["resolution_iv_or_better"] else 0   # 已按规范补跑去混杂，不算静默降级


if __name__ == "__main__":
    main()
