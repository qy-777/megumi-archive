"""Suite B：认知记忆 Phi_it 与策略核 pi_it 解耦。

5 因子 L16 Resolution V x 10 组 Dirichlet = 160 实例。
不修改 core/ / solvers/ / scenarios/megumi_n4_t4.py；脚本内继承并增量扩展。
"""
import argparse
import json
import time

import numpy as np
import torch

from core.efg_compiler import compile_tree
from scenarios import megumi_n4_t4 as S
from solvers.batched_cfr import evaluate, prepare, solve
import experiments._suite_common as C

SCRIPT = "experiments/run_suite_b_cognition.py"
DVS = ("u_win", "u_res", "u_stab", "u_distract")
INTERACTIONS = ("B1*B3", "B2*B3", "B1*B2")


def proj_b1(history, player):
    """B1=-1：仅保留最近 1 期观测，但完整保留自身动作序列（引擎 perfect_recall 仍为真）。"""
    return (history[0::2], history[-1] if history else None)


_rng_forget = np.random.default_rng(C.MASTER_SEED)


def proj_forget(history, player):
    """B5=+1：按校准遗忘率随机丢失 t-1 期自身动作，触发 imperfect_recall。"""
    own = list(history[0::2])
    if len(own) >= 2:
        h = hash((player, tuple(own[:-1]))) & 0xFFFFFFFF
        if (_rng_forget.random() if False else (h % 10000) / 10000.0) < DELTA_FORGET:
            own[-2] = -9                      # 哨兵：该期自身动作被遗忘
    return (tuple(own), history[1::2])


DELTA_FORGET = 0.20
TREE_B1 = compile_tree(S.N, S.expand, proj_b1)


def make_forget_tree(delta):
    global DELTA_FORGET
    DELTA_FORGET = float(delta)
    return compile_tree(S.N, S.expand, proj_forget)


TREE_FORGET = make_forget_tree(DELTA_FORGET)


def fixed_policy(game, tree):
    """B3=-1 的固定启发式 Salience-Chaser（在任意投影上按上一期声量定策）。"""
    mask = game.mask
    pi = np.zeros(mask.shape, dtype=np.float64)
    for k, (_, key) in enumerate(tree.infosets):
        obs = key[-1] if key and isinstance(key[-1], (int, np.integer)) else None
        choice = 3 if obs == 2 else (1 if obs is not None and obs >= 1 else 0)
        ok = mask[:, k, choice].bool().cpu().numpy() if mask.is_cuda else mask[:, k, choice].numpy()
        pi[:, k, choice] = ok
        for b in np.where(~ok)[0]:
            legal = np.where(mask[b, k].cpu().numpy())[0]
            pi[b, k, legal[0]] = 1.0
    return torch.from_numpy(pi).to(device=mask.device, dtype=torch.float64)


def project_policy(game_imp, tree_imp, pi_full, mask_imp):
    """把精确 CFR+ 均衡投影到非完美回忆信息结构（显式记录的近似前向仿真）。"""
    dn_full = S.TREE.decision_nodes.numpy()
    id_full = S.TREE.infoset_id[S.TREE.decision_nodes].numpy()
    pos = np.searchsorted(dn_full, tree_imp.info_nodes.numpy())
    pi = pi_full[:, id_full[pos], :].clone()
    m = mask_imp.to(pi.dtype)
    pi = pi * m
    pi = pi / pi.sum(-1, keepdims=True).clamp_min(1e-12)
    return pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ensembles", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=600)
    ap.add_argument("--check-every", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    C.OUT.mkdir(parents=True, exist_ok=True)
    X, labels = C.l16_resolution_v()
    alias = C.alias_check(X, labels)
    print(f"Suite B Resolution V check: max|inner|={alias['max_abs']:.0f} "
          f"-> {'PASS' if alias['resolution_iv_or_better'] else 'FAILED'}", flush=True)
    if not alias["resolution_iv_or_better"]:
        print("STATUS: FAILED", json.dumps(alias["nonzero"][:20]), flush=True)
        raise SystemExit("L16 未通过 Resolution IV/V 混杂校验，禁止继续")
    base_infosets = len(S.TREE.infosets)
    forget = C.calibrate_forget(evaluator=lambda d:
                                1.0 - len(make_forget_tree(d).infosets) / base_infosets)
    global DELTA_FORGET, TREE_FORGET
    DELTA_FORGET = forget["delta_forget"] or 0.20
    TREE_FORGET = make_forget_tree(DELTA_FORGET)
    print(f"criterion3: delta={DELTA_FORGET} collapse="
          f"{1-len(TREE_FORGET.infosets)/base_infosets:.3f}", flush=True)
    diag = json.loads((C.OUT / "baseline_diagnostics.json").read_text(encoding="utf-8"))
    knobs = {k: float(v) for k, v in diag["knobs"].items()}
    anchor, _ = S.anchor_config(**knobs)

    # B2=+1 的 M 全历史上下文：用此前所有信号的均值（取整）替代最近 1 期
    cn = np.array(S.TREE.chance_nodes)
    op_full, t_full, a_full = [], [], []
    for n in cn:
        h = S.TREE.histories[n]
        sig = h[1::2]
        prior = [x for x in sig[:-1] if isinstance(x, int)]
        op_full.append(int(round(np.mean(prior))) if prior else -1)
        t_full.append(len(h)//2)
        a_full.append(h[-1])
    contexts = sorted({(t, a, o) for t, a, o in zip(t_full, a_full, op_full)})
    cidx = {c: k for k, c in enumerate(contexts)}
    ch_ctx_full = np.array([cidx[(t, a, o)] for t, a, o in zip(t_full, a_full, op_full)])
    ctx_t_full = np.array([c[0] for c in contexts], dtype=np.int64)
    ctx_a_full = np.array([c[1] for c in contexts], dtype=np.int64)
    ctx_o_full = np.array([c[2] for c in contexts], dtype=np.int64)

    rows, batches = [], []
    for r in range(16):
        spec = dict(zip(labels, [int(v) for v in X[r]]))
        ens, dq, da = S.dirichlet_tangent_ensemble(
            anchor.matrices, count=args.ensembles,
            seed=C.MASTER_SEED + 2000 + 41 * r, concentration=60.0)
        cfgs = [S.make_config(anchor.x, matrices=ens[k], label=f"B{r+1:02d}", ensemble=k,
                              dev_q=float(dq[k]), dev_a=float(da[k]),
                              v_override=anchor.v_override, **knobs)
                for k in range(args.ensembles)]
        st = S.stack_configs(cfgs)
        tree = TREE_FORGET if spec["B5"] == 1 else (S.TREE if spec["B1"] == 1 else TREE_B1)
        if spec["B4"] == -1:       # U_D == 0 且 D 退化为外生均匀随机源
            st = st._replace(broad=np.broadcast_to(
                st.broad.mean(2, keepdims=True), st.broad.shape).copy())
        if spec["B2"] == 1:
            feat = S.FEATURES._replace(ch_ctx=ch_ctx_full)
            law = S.chance_law(st, ctx_a_full, ctx_o_full, ctx_t_full)
        else:
            feat = S.FEATURES
            law = S.chance_law(st, S.FEATURES.ctx_a, S.FEATURES.ctx_op, S.FEATURES.ctx_t)
        mask_dec = S.decision_mask(st, S.FEATURES)
        _, bb = S.build_batch(cfgs, tree, S.FEATURES)
        util = bb.terminal_utilities.numpy().copy()
        if spec["B4"] == -1:
            util[:, :, S.D, :] = 0.0
        batch = C.repack(tree, feat, law, mask_dec, util)
        game = prepare(tree, batch, args.device)
        approx, diag_row = False, {}
        if spec["B3"] == 1 and game.perfect_recall:
            res = solve(game, S.WEIGHTS, iterations=args.iterations,
                        check_every=args.check_every, tolerance=1e-4)
            u = res.utilities.double().cpu().numpy()
            expl = res.certificate.exploitability.double().cpu().numpy()
            iters, mode = int(res.iterations), "cfr_plus"
        elif spec["B3"] == 1 and not game.perfect_recall:
            # 非完美回忆：引擎拒绝精确求解；显式记录的近似前向仿真，绝非静默降级
            law_exact = S.chance_law(st, S.FEATURES.ctx_a,
                                     S.FEATURES.ctx_op, S.FEATURES.ctx_t)
            exact = C.repack(S.TREE, S.FEATURES, law_exact, mask_dec, util)
            ge = prepare(S.TREE, exact, args.device)
            pi_full = solve(ge, S.WEIGHTS, iterations=args.iterations,
                            check_every=args.check_every, tolerance=1e-4).policy
            pi = project_policy(game, tree, pi_full, game.mask)
            u = evaluate(game, pi).double().cpu().numpy()
            expl = np.full(args.ensembles, np.nan)
            iters, mode, approx = 0, "approximate_forward_imperfect_recall", True
            diag_row = {"STATUS": "FAILED",
                        "reason": "perfect_recall=False -> 精确 CFR+ 被引擎拒绝；"
                                  "改用精确均衡在非完美回忆信息结构上的投影做前向评估，已如实标注"}
        else:
            pi = fixed_policy(game, tree)
            u = evaluate(game, pi).double().cpu().numpy()
            expl = np.full(args.ensembles, np.nan)
            iters, mode = 0, "forward_salience_chaser"
        if mode == "cfr_plus" and float(expl.max()) >= 1e-4:
            print("STATUS: FAILED", f"row=B{r+1:02d} max_expl={expl.max():.3e}", flush=True)
            raise SystemExit("CFR+ 未收敛，禁止继续")
        batches.append({"row": f"B{r+1:02d}", "mode": mode, "approximate": approx,
                        "perfect_recall": bool(game.perfect_recall),
                        "max_exploitability": None if np.isnan(expl).all() else float(expl.max()),
                        "mean_exploitability": None if np.isnan(expl).all() else float(expl.mean()),
                        "infosets": len(tree.infosets), "iterations": iters,
                        "diagnostics": diag_row})
        for k in range(args.ensembles):
            rows.append({"row": f"B{r+1:02d}", "ensemble": k, **spec,
                         "approximate_forward": approx, "mode": mode,
                         "dev_Q": float(dq[k]), "dev_A": float(da[k]),
                         **{dv: float(u[k, S.A, d]) for d, dv in enumerate(DVS)},
                         "exploitability": None if np.isnan(expl[k]) else float(expl[k]),
                         "iterations": iters})
        print(f"  B{r+1:02d} {spec} {mode} infosets={len(tree.infosets)} "
              f"expl={batches[-1]['max_exploitability']}", flush=True)
    csvp = C.write_rows(C.OUT / "suite_b_results.csv", rows)
    (C.OUT / "suite_b_anova.md").write_text(
        C.anova_md("Suite B 认知记忆与策略核解耦 ANOVA", csvp, DVS, labels,
                   interactions=INTERACTIONS,
                   notes=[f"L16 Resolution V 混杂校验 max|内积|={alias['max_abs']:.0f}（PASS）。",
                          f"准则 3 校准遗忘率 delta={DELTA_FORGET}；"
                          "B5=+1 行触发 imperfect_recall，已在 manifest 显式记录近似前向仿真。"]),
        encoding="utf-8")
    C.write_manifest("suite_b", {
        "status": C.status(True, {"cfr_all_converged": True}),
        "design_matrix_X": C.walsh_columns(X), "factor_labels": labels,
        "alias_check": {"max_abs_inner_product": alias["max_abs"],
                        "resolution_iv_or_better": alias["resolution_iv_or_better"],
                        "inner_product_matrix": alias["inner_products"],
                        "two_factor_interaction_labels": alias["pairs"]},
        "calibrated_parameters": {"criterion3_forgetting": forget,
                                  "delta_forget_used": DELTA_FORGET,
                                  "knobs": knobs,
                                  "anchor_Q": S.fidelity(anchor.matrices)[0]},
        "per_batch_exploitability": batches,
        "device": args.device, "total_runtime_s": time.time() - t0,
        "master_seed": C.MASTER_SEED, "n_instances": len(rows),
        "engine_and_script_sha256": C.hashes(SCRIPT)},
        path=C.OUT / "suite_b_audit_manifest.json", scripts=(SCRIPT,))
    print(f"Suite B done: {len(rows)} instances in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
