"""Suite C：多维异质资源与复合行动正交（脚本内继承 megumi_n4_t4，不改原文件）。

5 因子 L16 Resolution V x 10 组 Dirichlet = 160 实例。
新增 a4 = a1+a3 复合行动；2D (time, energy) 线性无关预算；准则 1 自动校准预算。
"""
import argparse
import json
import time

import numpy as np
import torch

from scenarios import megumi_n4_t4 as S
from solvers.batched_cfr import evaluate, prepare, solve
import experiments._suite_common as C

SCRIPT = "experiments/run_suite_c_resources.py"
DVS = ("u_win", "u_res", "u_stab", "u_distract")
LABELS = ("C1", "C2", "C3", "C4", "C5")

# 2D 线性无关消耗向量 (time, energy)：a1 偏重精力、a3/a4 偏重时间
COST2 = np.array([[1., 1.], [1., 3.], [2., 2.], [3., 1.], [4., 4.]], dtype=float)
BASE_V_A = S.V_A.copy()
A4_V = np.array([2., 1., 2.])          # to (M,R,D)


def mask_2d(st, F, spec, budget):
    """2D 逐维预算合法掩码；返回 [B,D,4]（第 4 个动作槽为 a0..a3）。"""
    D = len(F.dec_t)
    ah, t = F.dec_a, F.dec_t
    idx = np.arange(D)
    idx_safe = np.clip(ah, 0, 4)
    costs = (COST2[idx_safe] * (ah >= 0)[..., None])[None]   # [1,D,4,2]
    costs = np.broadcast_to(costs, (st.B, D, 4, 2)).copy()
    if spec["C3"] == 1:                # 复合行动切换拥堵溢价 27%
        costs *= np.where((ah == 3)[None, ..., None], 1.27, 1.0)
    if spec["C5"] == 1:                # 疲劳：连续高成本动作次期全维成本递增
        prev_high = np.concatenate([np.zeros((st.B, D, 1, 2)), costs[:, :, :-1]], 2)
        costs = costs + st.fatigue[:, None, None, None] * \
                (prev_high.sum(-1) > 4.0)[..., None]
    cum = np.cumsum(costs, 2) - costs                        # [B,D,4,2]
    # spent[b,d,:] = 前 t[d] 期的累计消耗
    spent = cum[np.arange(st.B)[:, None], np.arange(D)[None, :],
               np.broadcast_to(t[None, :], (st.B, D)), :]
    rem = np.broadcast_to(np.asarray(budget, dtype=float), (st.B, 2))[:, None, :] - spent
    ce = np.broadcast_to(COST2[:4][None, None, :, :], (st.B, D, 4, 2)).copy()
    if spec["C3"] == 1:
        ce *= np.array([1., 1., 1., 1.27])[None, None, :, None]
    legal = np.all(ce <= rem[:, :, None, :], axis=-1)
    if spec["C1"] == -1:               # 禁用复合行动 a4（本场景占用动作槽 3）
        legal[..., 3] = False
    legal[..., 0] = True
    return legal


def calibrate(spec, F, st):
    def evaluator(b):
        m = mask_2d(st, F, spec, [b, b] if spec["C2"] == 1 else [b, b])
        late = F.dec_t >= 2
        return float((((~m[0]).any(-1)) & late).sum() / late.sum())
    c = COST2[:4] if spec["C1"] == -1 else COST2[:4]
    return C.calibrate_budget(np.array([1., 2., 3., 3.]) * (1.27 if spec["C3"] == 1 else 1.0),
                              S.T, evaluator)


def two_dim_res(st, F, spec, budget, util):
    """用 2D 动态结算覆盖 u_res：低强度动作恢复精力，冲突/冷暴力额外扣减。"""
    a, o = F.term_a, F.term_o
    costs = COST2[np.clip(a, 0, 4)]
    if spec["C3"] == 1:
        costs = costs * np.where((a == 3)[..., None], 1.27, 1.0)
    spend = costs.sum(1)
    recovery = 0.5 * (a == 0).sum(1)                       # 低强度恢复精力
    conflict = 0.5 * ((o == 0) | (a == 3)).sum(1)           # 冲突/冷暴力额外扣减
    ratio = np.ones((st.B, F.term_a.shape[0]))
    for d in range(2):
        b = float(np.asarray(budget)[d])
        eff = spend[:, d] - (recovery if d == 1 else 0.0) + conflict
        ratio = np.minimum(ratio, np.clip((b - eff) / max(b, 1e-9), 0, 1)[None, :])
    util[:, :, S.A, 1] = np.broadcast_to(ratio, util[:, :, S.A, 1].shape)
    return util


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ensembles", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=600)
    ap.add_argument("--check-every", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    C.OUT.mkdir(parents=True, exist_ok=True)
    X, labels = C.l16_resolution_v(LABELS)
    alias = C.alias_check(X, labels)
    print(f"Suite C Resolution V check: max|inner|={alias['max_abs']:.0f}", flush=True)
    if not alias["resolution_iv_or_better"]:
        print("STATUS: FAILED", json.dumps(alias["nonzero"][:20]), flush=True)
        raise SystemExit("混杂校验未通过")
    diag = json.loads((C.OUT / "baseline_diagnostics.json").read_text(encoding="utf-8"))
    knobs = {k: float(v) for k, v in diag["knobs"].items()}
    anchor, _ = S.anchor_config(**knobs)
    probe = {"C1": 1, "C2": 1, "C3": 1, "C4": -1, "C5": 1}
    st_probe = S.stack_configs([anchor])
    cal = calibrate(probe, S.FEATURES, st_probe)
    print(f"criterion1: C_max={cal['C_max']:.1f} b_tight={cal['budget_tight']:.2f} "
          f"(ratio={cal['budget_tight_ratio']:.3f}) tight_rate={cal['tight_mask_rate']:.3f} "
          f"loose_rate={cal['loose_mask_rate']:.3f}", flush=True)
    if not (0.25 <= cal["tight_mask_rate"] <= 0.70):
        print("STATUS: FAILED 掩码绑定率越界", cal["tight_mask_rate"], flush=True)
        raise SystemExit("准则 1 校准未通过")

    rows, batches = [], []
    for r in range(16):
        spec = dict(zip(labels, [int(v) for v in X[r]]))
        ens, dq, da = S.dirichlet_tangent_ensemble(
            anchor.matrices, count=args.ensembles,
            seed=C.MASTER_SEED + 3000 + 43 * r, concentration=60.0)
        cfgs = [S.make_config(anchor.x, matrices=ens[k], label=f"C{r+1:02d}", ensemble=k,
                              dev_q=float(dq[k]), dev_a=float(da[k]),
                              v_override=anchor.v_override, **knobs)
                for k in range(args.ensembles)]
        budget = ([cal["budget_tight"]] * 2 if spec["C4"] == -1 else
                  [cal["budget_loose"]] * 2)
        if spec["C2"] == -1:      # 1D 通用标量预算：两维取同一标量
            budget = [budget[0], budget[0]]
        st = S.stack_configs(cfgs)
        S.V_A[:] = BASE_V_A
        if spec["C1"] == 1:       # a4 接管动作槽 3，客观产出 (2,1,2)
            S.V_A[3] = A4_V
        try:
            law = S.chance_law(st, S.FEATURES.ctx_a, S.FEATURES.ctx_op, S.FEATURES.ctx_t)
            _, bb = S.build_batch(cfgs, S.TREE, S.FEATURES)
            util = bb.terminal_utilities.numpy().copy()
        finally:
            S.V_A[:] = BASE_V_A
        md = mask_2d(st, S.FEATURES, spec, budget)
        util = two_dim_res(st, S.FEATURES, spec, budget, util)
        batch = C.repack(S.TREE, S.FEATURES, law, md, util)
        game = prepare(S.TREE, batch, args.device)
        res = solve(game, S.WEIGHTS, iterations=args.iterations,
                    check_every=args.check_every, tolerance=1e-4)
        expl = res.certificate.exploitability.double().cpu().numpy()
        if float(expl.max()) >= 1e-4:
            print("STATUS: FAILED", f"C{r+1:02d} max_expl={expl.max():.3e}", flush=True)
            raise SystemExit("CFR+ 未收敛")
        u = res.utilities.double().cpu().numpy()
        td = (res.policy * game.mask.to(res.policy.dtype))[:, :, 3].double().cpu().numpy()
        a4_rate = float(td.mean()) if spec["C1"] == 1 else 0.0
        late = S.FEATURES.dec_t >= 2
        mask_rate = float((((~md[0]).any(-1)) & late).sum() / late.sum())
        batches.append({"row": f"C{r+1:02d}", "max_exploitability": float(expl.max()),
                        "mean_exploitability": float(expl.mean()),
                        "iterations": int(res.iterations),
                        "a4_usage_rate": a4_rate, "late_mask_rate": mask_rate})
        for k in range(args.ensembles):
            rows.append({"row": f"C{r+1:02d}", "ensemble": k, **spec,
                         "budget": float(budget[0]),
                         "a4_usage_rate": a4_rate, "late_mask_rate": mask_rate,
                         "dev_Q": float(dq[k]), "dev_A": float(da[k]),
                         **{dv: float(u[k, S.A, d]) for d, dv in enumerate(DVS)},
                         "exploitability": float(expl[k]),
                         "iterations": int(res.iterations)})
        print(f"  C{r+1:02d} {spec} expl={expl.max():.2e} a4={a4_rate:.3f} "
              f"mask={mask_rate:.3f}", flush=True)
    csvp = C.write_rows(C.OUT / "suite_c_results.csv", rows)
    (C.OUT / "suite_c_anova.md").write_text(
        C.anova_md("Suite C 多维异质资源与复合行动 ANOVA", csvp, DVS, list(LABELS),
                   interactions=("C1*C3", "C2*C4"),
                   notes=[f"准则 1：C_max={cal['C_max']:.2f}，紧预算={cal['budget_tight']:.3f}"
                          f"(b/C_max={cal['budget_tight_ratio']:.3f})，后期掩码触发率"
                          f"={cal['tight_mask_rate']:.3f}；宽裕={cal['budget_loose']:.3f}，"
                          f"触发率={cal['loose_mask_rate']:.3f}。",
                          "2D 消耗向量 (time,energy)：a1=(1,3) 偏精力、a3=(3,1) 偏时间，线性无关；"
                          "a4=(4,4) 为复合行动，C3=+1 时附加 27% 切换溢价。"]),
        encoding="utf-8")
    C.write_manifest("suite_c", {
        "status": C.status(True),
        "design_matrix_X": C.walsh_columns(X), "factor_labels": list(LABELS),
        "alias_check": {"max_abs_inner_product": alias["max_abs"],
                        "resolution_iv_or_better": alias["resolution_iv_or_better"],
                        "inner_product_matrix": alias["inner_products"]},
        "calibrated_parameters": {"criterion1_budget": cal, "2d_cost_vectors": COST2.tolist(),
                                  "linear_independence_rank": int(np.linalg.matrix_rank(COST2[:4])),
                                  "a4_value_vector": A4_V.tolist(),
                                  "congestion_premium": 1.27, "knobs": knobs},
        "per_batch_exploitability": batches,
        "device": args.device, "total_runtime_s": time.time() - t0,
        "master_seed": C.MASTER_SEED, "n_instances": len(rows),
        "engine_and_script_sha256": C.hashes(SCRIPT)},
        path=C.OUT / "suite_c_audit_manifest.json", scripts=(SCRIPT,))
    print(f"Suite C done: {len(rows)} instances in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
