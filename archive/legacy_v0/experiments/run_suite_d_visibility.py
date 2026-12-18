"""Suite D：联合可见度 Fréchet–Hoeffding Copula 与沉默归因正交。

4 因子 2^4 全因子（零混杂）x 10 组 Dirichlet = 160 实例。
边缘可见度锁死，联合律严格按准则 2 构造，并做边缘守恒单元测试。
"""
import argparse
import json
import time

import numpy as np

from scenarios import megumi_n4_t4 as S
from solvers.batched_cfr import prepare, solve
import experiments._suite_common as C

SCRIPT = "experiments/run_suite_d_visibility.py"
DVS = ("u_win", "u_res", "u_stab", "u_distract")
LABELS = ("D1", "D2", "D3", "D4")


def copula_law(st, spec, p1, p2):
    """按 Fréchet 联合发现律 + 三态观测合成 P(o|a_t,H_t)。"""
    F = S.FEATURES
    a, op, t = F.ctx_a, F.ctx_op, F.ctx_t
    shape = a.shape
    C_ = st.B
    pi_m, pi_r, pi_d = S.behavior(st, a, op, t)
    q = {}
    for j, acts in ((S.M, pi_m), (S.R, pi_r), (S.D, pi_d)):
        q[j] = np.einsum("...n,nk->...k", acts, np.eye(S.K)[S.V_TO_A[j].astype(int)])
    emit = {}
    for j in (S.M, S.R, S.D):
        k = S.PAIR_INDEX[(j, S.A)]
        emit[j] = np.einsum("bcv,bvo->bco", q[j], st.comp[:, k])  # [B,C,3]
    # 三态观测：完整观测内容 / 仅发现接触(无内容元数据, 中性) / 未发现(沉默或中性缺失)
    neutral = np.array([0., 1., 0.])
    silence = np.array([1., 0., 0.]) if (spec["D2"] == 1 or spec["D3"] == 1) else neutral
    if spec["D3"] == 1:                 # 脑补冷暴力：定向解码为负向信号 0
        silence = np.array([1., 0., 0.])
    J = C.frechet_joint(p1, p2, "lower" if spec["D1"] == -1 else "upper")
    # D4：R 与 M 发现 a1 的元数据耦合（Fréchet 上界 vs 独立）
    pR = 0.20
    JR = C.frechet_joint(p1, pR, "upper" if spec["D4"] == 1 else "independent")
    wR = JR[1, 1] / max(p1 * pR, 1e-9) * 0.20
    wM, wD = p1, p2
    law = np.zeros((C_,) + shape + (3,))
    for dM in (0, 1):
        for dD in (0, 1):
            mass = J[dM, dD]
            comp = (wM * (emit[S.M] if dM else silence) +
                    wD * (emit[S.D] if dD else silence) +
                    wR * emit[S.R])
            comp = comp / np.maximum(comp.sum(-1, keepdims=True), 1e-12)
            law += mass * comp
    return law / law.sum(-1, keepdims=True), {"J": J.tolist(),
                                             "J_R": JR.tolist(),
                                             "marginal_M": C.marginal_check(J, p1, p2),
                                             "wR": float(wR)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ensembles", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=600)
    ap.add_argument("--check-every", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    C.OUT.mkdir(parents=True, exist_ok=True)
    X = C.l16_full_factorial(4)
    alias = C.alias_check(X, LABELS)
    print(f"Suite D full-factorial aliasing: max|inner|={alias['max_abs']:.0f}", flush=True)
    if not alias["resolution_iv_or_better"]:
        print("STATUS: FAILED", json.dumps(alias["nonzero"][:20]), flush=True)
        raise SystemExit("全因子设计不应存在混杂")
    diag = json.loads((C.OUT / "baseline_diagnostics.json").read_text(encoding="utf-8"))
    knobs = {k: float(v) for k, v in diag["knobs"].items()}
    p1, p2 = float(diag["anchor_levels"]["X1"]), float(diag["anchor_levels"]["X2"])
    anchor, _ = S.anchor_config(**knobs)
    # 准则 2 单元测试：三种联合律的还原边缘与 (p1,p2) 误差 < 1e-8
    unit = {m: C.marginal_check(C.frechet_joint(p1, p2, m), p1, p2)
            for m in ("lower", "independent", "upper")}
    for m, v in unit.items():
        if not v["passed"]:
            print("STATUS: FAILED 边缘守恒", m, v, flush=True)
            raise SystemExit("Fréchet 联合律边缘还原失败")
    print(f"criterion2 marginals locked p1={p1:.3f} p2={p2:.3f} -> PASS", flush=True)

    rows, batches, lawchecks = [], [], []
    for r in range(16):
        spec = dict(zip(LABELS, [int(v) for v in X[r]]))
        ens, dq, da = S.dirichlet_tangent_ensemble(
            anchor.matrices, count=args.ensembles,
            seed=C.MASTER_SEED + 4000 + 47 * r, concentration=60.0)
        cfgs = [S.make_config(anchor.x, matrices=ens[k], label=f"D{r+1:02d}", ensemble=k,
                              dev_q=float(dq[k]), dev_a=float(da[k]),
                              v_override=anchor.v_override, **knobs)
                for k in range(args.ensembles)]
        st = S.stack_configs(cfgs)
        if spec["D3"] == 1:       # 脑补冷暴力触发历史锁死（按边缘 p1 推导的放大）
            st = st._replace(lam_H=st.lam_H * (1.0 + p1))
        law, lc = copula_law(st, spec, p1, p2)
        lawchecks.append({"row": f"D{r+1:02d}", **spec, **lc})
        md = S.decision_mask(st, S.FEATURES)
        _, bb = S.build_batch(cfgs, S.TREE, S.FEATURES)
        util = bb.terminal_utilities.numpy().copy()
        batch = C.repack(S.TREE, S.FEATURES, law, md, util)
        game = prepare(S.TREE, batch, args.device)
        res = solve(game, S.WEIGHTS, iterations=args.iterations,
                    check_every=args.check_every, tolerance=1e-4)
        expl = res.certificate.exploitability.double().cpu().numpy()
        if float(expl.max()) >= 1e-4:
            print("STATUS: FAILED", f"D{r+1:02d} max_expl={expl.max():.3e}", flush=True)
            raise SystemExit("CFR+ 未收敛")
        u = res.utilities.double().cpu().numpy()
        batches.append({"row": f"D{r+1:02d}", "max_exploitability": float(expl.max()),
                        "mean_exploitability": float(expl.mean()),
                        "iterations": int(res.iterations),
                        "marginal_conservation": lc["marginal_M"]["passed"]})
        for k in range(args.ensembles):
            rows.append({"row": f"D{r+1:02d}", "ensemble": k, **spec,
                         "p1": p1, "p2": p2,
                         "p11": lc["J"][1][1],
                         "dev_Q": float(dq[k]), "dev_A": float(da[k]),
                         **{dv: float(u[k, S.A, d]) for d, dv in enumerate(DVS)},
                         "exploitability": float(expl[k]),
                         "iterations": int(res.iterations)})
        print(f"  D{r+1:02d} {spec} p11={lc['J'][1][1]:.4f} expl={expl.max():.2e}", flush=True)
    csvp = C.write_rows(C.OUT / "suite_d_results.csv", rows)
    (C.OUT / "suite_d_anova.md").write_text(
        C.anova_md("Suite D 联合可见度 Copula 与沉默归因 ANOVA", csvp, DVS, list(LABELS),
                   interactions=("D2*D3", "D1*D4"),
                   notes=[f"准则 2：锚点边缘 p1={p1:.3f}, p2={p2:.3f} 锁死；"
                          f"负相关下界 p11={C.frechet_joint(p1,p2,'lower')[1,1]:.4f}，"
                          f"独立 p11={p1*p2:.4f}，正相关上界 p11="
                          f"{C.frechet_joint(p1,p2,'upper')[1,1]:.4f}；"
                          "三种联合律边缘还原误差均 < 1e-8。",
                          "D2 观察窗口可确认性 / D3 沉默解码偏见 的交互 D2*D3 为重点输出。"]),
        encoding="utf-8")
    C.write_manifest("suite_d", {
        "status": C.status(True),
        "design_matrix_X": C.walsh_columns(X), "factor_labels": list(LABELS),
        "alias_check": {"max_abs_inner_product": alias["max_abs"],
                        "resolution_iv_or_better": alias["resolution_iv_or_better"],
                        "inner_product_matrix": alias["inner_products"]},
        "calibrated_parameters": {"criterion2_unit_test": unit,
                                  "p1": p1, "p2": p2,
                                  "frechet_lower": C.frechet_joint(p1, p2, "lower").tolist(),
                                  "frechet_independent": C.frechet_joint(p1, p2, "independent").tolist(),
                                  "frechet_upper": C.frechet_joint(p1, p2, "upper").tolist(),
                                  "knobs": knobs},
        "marginal_conservation_log": lawchecks,
        "per_batch_exploitability": batches,
        "device": args.device, "total_runtime_s": time.time() - t0,
        "master_seed": C.MASTER_SEED, "n_instances": len(rows),
        "engine_and_script_sha256": C.hashes(SCRIPT)},
        path=C.OUT / "suite_d_audit_manifest.json", scripts=(SCRIPT,))
    print(f"Suite D done: {len(rows)} instances in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
