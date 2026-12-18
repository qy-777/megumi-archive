"""N=4, T=4 "追到加藤惠" 全分布正交实验与防过拟合验证（四步闭环）。

用法（仓库根目录）:
    .venv/Scripts/python.exe -m experiments.run_megumi_l32
    .venv/Scripts/python.exe -m experiments.run_megumi_l32 --device cuda --ensemble 50

严格顺序：Step 1 锚点诊断不通过 -> 抛错退出，不进入 Step 2。
输出目录：reruns/megumi_n4_t4/
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from core.channel import channel_compose
from experiments import _academic_gates as G, _suite_common as C
from scenarios import megumi_n4_t4 as S
from solvers.batched_cfr import (evaluate, prepare, solve, terminal_distribution,
                                 default_device)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reruns" / "megumi_n4_t4"
DVS = ("u_win", "u_res", "u_stab", "u_distract")
BANDS = {"exploitability": (0.0, 1e-4),
         "lock_rate": (0.25, 0.75),
         "disabled_mask": (0.20, 0.70),
         "u_distract": (0.20, 0.60)}


# --------------------------------------------------------------------------
# 统计工具（不依赖 scipy）
# --------------------------------------------------------------------------
def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < FPMIN: d = FPMIN
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < FPMIN: d = FPMIN
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) +
                  a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def f_sf(F, d1, d2):
    """F 分布上尾概率（p 值）。"""
    if F <= 0: return 1.0
    return _betai(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * F))


def mean_ci(values, z=1.96):
    v = np.asarray(values, dtype=float)
    n = len(v)
    m = v.mean()
    se = v.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    return m, m - z * se, m + z * se, se


# --------------------------------------------------------------------------
# Step 1：锚点非退化诊断
# --------------------------------------------------------------------------
def verify_channel_compose(cfg):
    """用引擎的 channel_compose 复核我们向量化的 CRN 联合律。"""
    p2 = float(cfg.v["X2"])
    # channel_compose 的 F2 只接受布尔 CRN 开关，因此在最近的端点上复核精确合成
    corr = 1.0 if float(cfg.v["X9"]) >= 0.5 else 0.0
    mats = cfg.matrices
    checks = []
    for d in (0, 1):
        vA, vM = int(S.V_D[d, 0]), int(S.V_D[d, 1])
        qA = 1.0 if d else p2
        qM = 1.0 if d else 0.20
        law_P = {(False, False): (1-qA)*(1-qM), (True, False): qA*(1-qM),
                 (False, True): (1-qA)*qM, (True, True): qA*qM}
        M_out = {j: tuple(tuple(r) for r in mats[S.PAIR_INDEX[(S.D, j)], 0]) for j in (S.A, S.M)}
        M_base = {j: tuple(tuple(r) for r in mats[S.PAIR_INDEX[(S.D, j)], 1]) for j in (S.A, S.M)}
        M_in = {j: tuple(tuple(r) for r in mats[S.PAIR_INDEX[(S.D, j)], 2]) for j in (S.A, S.M)}
        outcomes = channel_compose(law_P, M_out, M_base, M_in, corr == 1.0,
                                   values={S.A: vA, S.M: vM})
        exact = np.zeros(3)
        for obs, p in outcomes.items():
            ya = obs[0].interpreted if obs[0].interpreted is not None else 0
            yb = obs[1].interpreted if obs[1].interpreted is not None else 0
            exact[max(ya, yb)] += p
        ours = S._broadcast_joint_law(mats, p2, 0.20, corr, 0.0, 0.0)[d]
        checks.append({"d_action": d, "crn_endpoint": corr,
                       "channel_compose": exact.tolist(),
                       "vectorized": ours.tolist(),
                       "max_abs_error": float(np.abs(exact - ours).max())})
    return checks


def anchor_metrics(cfg, device, iterations, check_every):
    _, batch = S.build_batch([cfg])
    game = prepare(S.TREE, batch, device)
    res = solve(game, S.WEIGHTS, iterations=iterations, check_every=check_every,
                tolerance=1e-4)
    td = terminal_distribution(game, res.policy)[0].double().cpu().numpy()
    F = S.FEATURES
    lock_rate = float((td * F.term_lock).sum())
    mask = batch.legal_action_mask[0, S.TREE.decision_nodes].numpy()
    late = F.dec_t >= 2
    disabled = float((((~mask[:, :S.TREE.width]).any(-1)) & late).sum() / late.sum())
    u = res.utilities[0].double().cpu().numpy()       # [4 players, 4 dims]
    return {
        "exploitability": float(res.certificate.exploitability.max().item()),
        "epsilon": float(res.certificate.epsilon.max().item()),
        "lock_rate": lock_rate,
        "disabled_mask": disabled,
        "u_distract": float(u[S.D, 3]),
        "A_utilities": u[S.A].tolist(),
        "iterations": int(res.iterations),
        "converged": bool(res.certificate.exploitability.max().item() < 1e-4),
        "policy": res.policy.detach(),
        "game": game,
    }


def step1(device, iterations, check_every):
    print("[Step 1] 锚点非退化诊断", flush=True)
    knobs = {"lock_gain": 1.0, "mask_gain": 1.0, "distraction_gain": 1.0}
    attempts, passed, final = [], False, None
    for it in range(1, 13):
        cfg, levels_mid = S.anchor_config(**knobs)
        m = anchor_metrics(cfg, device, iterations, check_every)
        violations = {k: [float(m[k]), *BANDS[k]] for k in BANDS
                      if not (BANDS[k][0] <= m[k] <= BANDS[k][1])}
        attempts.append({"attempt": it, "knobs": dict(knobs),
                         "metrics": {k: m[k] for k in BANDS},
                         "violations": violations})
        print(f"  attempt {it:2d} knobs={knobs} "
              f"expl={m['exploitability']:.3e} lock={m['lock_rate']:.3f} "
              f"mask={m['disabled_mask']:.3f} distract={m['u_distract']:.3f}", flush=True)
        if not violations:
            passed, final = True, (cfg, levels_mid, m)
            break
        # 自动微调锚点阈值：按偏差方向做坐标式收缩/放大
        if "lock_rate" in violations:
            knobs["lock_gain"] = float(np.clip(knobs["lock_gain"] *
                                      (1.25 if m["lock_rate"] < 0.25 else 0.75), 0.25, 4.0))
        if "disabled_mask" in violations:
            knobs["mask_gain"] = float(np.clip(knobs["mask_gain"] +
                                      (0.30 if m["disabled_mask"] < 0.20 else -0.30), 0.0, 2.5))
        if "u_distract" in violations:
            knobs["distraction_gain"] = float(np.clip(knobs["distraction_gain"] *
                                             (1.3 if m["u_distract"] < 0.20 else 0.75), 0.3, 4.0))
    if not passed:
        raise RuntimeError("Step 1 锚点诊断未通过，禁止进入 Step 2")
    cfg, levels_mid, m = final
    checks = verify_channel_compose(cfg)
    if max(c["max_abs_error"] for c in checks) > 1e-8:
        raise RuntimeError("channel_compose 与向量化联合律不一致")
    q, a = S.fidelity(cfg.matrices)
    report = {
        "step": 1,
        "device": device,
        "anchor_levels": {k: (list(v) if isinstance(v, tuple) else v)
                          for k, v in levels_mid.items()},
        "knobs": knobs,
        "attempts": attempts,
        "final_metrics": {k: m[k] for k in BANDS},
        "assertions": {k: {"value": m[k], "band": list(BANDS[k]),
                           "passed": BANDS[k][0] <= m[k] <= BANDS[k][1]} for k in BANDS},
        "cfr_iterations": m["iterations"],
        "A_utilities_4d": m["A_utilities"],
        "theory_fidelity": {"Q": q, "A_skew": a, "Q_target": levels_mid["X5"],
                            "A_target": levels_mid["X7"]},
        "matrix_count": S.MATRIX_COUNT,
        "tree": {"nodes": len(S.TREE.histories), "terminals": len(S.TREE.terminal_nodes),
                 "decision_nodes": len(S.TREE.decision_nodes),
                 "chance_nodes": len(S.TREE.chance_nodes),
                 "infosets": len(S.TREE.infosets),
                 "perfect_recall": bool(S.TREE.perfect_recall),
                 "window_infosets": len(S.TREE_WINDOW.infosets)},
        "channel_compose_crosscheck": checks,
        # 学术修正 1/2：N=4 属 legacy 对照，如实记录其锚点退化，不得冒充 N=8 基准
        "academic_constraints": G.ALL_CONSTRAINTS,
        "legacy_n4_academic_gate": G.gate_anchor_non_degenerate(
            {"u_win": float(m["A_utilities"][0]),
             "u_distract": float(m["A_utilities"][3]),
             "lock_rate": m["lock_rate"], "disabled_mask": m["disabled_mask"],
             "exploitability": m["exploitability"]}, raise_on_fail=False),
        "calibration_transfer": ("达标后的锚点阈值(knobs)作为场景标定参数传导到 Step2/Step3/Step4，"
                                 "保证诊断与主实验使用同一套物理阈值；阈值只调整合法掩码松紧与"
                                 "注意力分流标度，不触碰 36 张理论转移矩阵的任何矩阵元素。"),
        "reduced_form_note": ("4 人 x 4 期完整叉积无法由 CPU 全树编译器枚举；"
                              "采用精确简约型 EFG：4 维效用/4 名参与者/36 张三层矩阵完整保留，"
                              "M/R/D 行为核折叠进精确机会律，A 为 CFR+ 策略玩家。"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baseline_diagnostics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  PASS: {report['final_metrics']}", flush=True)
    return cfg, m["policy"]


# --------------------------------------------------------------------------
# Step 2：L32 主实验 + 50 倍 Dirichlet 系综
# --------------------------------------------------------------------------
def step2(device, ensemble_n, iterations, check_every, anchor_knobs):
    print(f"[Step 2] L32 主实验 x {ensemble_n} Dirichlet 系综", flush=True)
    design = S.l32_factors()
    rows, t0 = [], time.time()
    for run in range(32):
        x = tuple(int(v) for v in design[run])
        label = f"L{run+1:02d}"
        base = S.make_config(x, label=label).matrices
        ens, dq, da = S.dirichlet_tangent_ensemble(base, count=ensemble_n,
                                                   seed=10000 + 137 * run,
                                                   concentration=60.0)
        cfgs = [S.make_config(x, matrices=ens[k], label=label, ensemble=k,
                              seed=10000 + 137 * run + k,
                              dev_q=float(dq[k]), dev_a=float(da[k]),
                              **anchor_knobs) for k in range(ensemble_n)]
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
                raise RuntimeError(f"{label} CFR+ 未收敛: max exploitability={expl.max():.3e}")
            u = res.utilities.double().cpu().numpy()
            iters = int(res.iterations)
            mode = "cfr_plus"
        else:
            info_mask = game.mask.cpu().numpy()
            pi = torch.from_numpy(S.salience_chaser_policy(
                stack_of(cfgs), tree, info_mask)).to(device=device, dtype=torch.float64)
            u = evaluate(game, pi).double().cpu().numpy()
            expl = np.full(ensemble_n, np.nan)
            eps = np.full(ensemble_n, np.nan)
            iters, mode = 0, "forward_salience_chaser"
        q_base, a_base = S.fidelity(base)
        for k in range(ensemble_n):
            uu = u[k]
            rows.append({
                "run": run + 1, "config": label, "ensemble": k, "mode": mode,
                **{f: int(x[i]) for i, f in enumerate(S.FACTORS)},
                "Q_theory": q_base, "A_theory": a_base,
                "Q_ensemble": q_base + cfgs[k].dev_q,
                "A_ensemble": a_base + cfgs[k].dev_a,
                "u_win": uu[S.A, 0], "u_res": uu[S.A, 1],
                "u_stab": uu[S.A, 2], "u_distract": uu[S.A, 3],
                "u_distract_D": uu[S.D, 3], "u_win_M": uu[S.M, 0],
                "u_win_R": uu[S.R, 0], "u_win_D": uu[S.D, 0],
                "exploitability": expl[k], "epsilon": eps[k],
                "iterations": iters, "device": device,
                "seed": cfgs[k].seed,
            })
        print(f"  {label} X15={x[14]:+d} mode={mode} "
              f"max_expl={'nan' if cfr is False else f'{expl.max():.2e}'} "
              f"elapsed={time.time()-t0:.1f}s", flush=True)
    fields = list(rows[0])
    with (OUT / "l32_ensemble_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"  saved {len(rows)} rows -> l32_ensemble_results.csv", flush=True)
    return rows


def stack_of(cfgs):
    return S.stack_configs(cfgs)


# --------------------------------------------------------------------------
# Step 3：主效应 + 二阶交互 ANOVA
# --------------------------------------------------------------------------
def anova_for(rows, dv):
    y = np.array([r[dv] for r in rows], dtype=float)
    sign = np.array([[2 * (bin(run & col).count("1") % 2) - 1
                      for col in range(1, 32)] for run in range(32)])
    sign_rep = np.repeat(sign, len(rows) // 32, axis=0)
    N, n_rep = len(y), len(rows) // 32
    ss_total = float(((y - y.mean()) ** 2).sum())
    row_means = y.reshape(32, n_rep).mean(1)
    ss_rows = float(n_rep * ((row_means - y.mean()) ** 2).sum())
    ss_within = ss_total - ss_rows
    ms_within = ss_within / (N - 32)
    # 31 个 Walsh 列各自的平方和（每列 1 df）
    contrast = (sign_rep * y[:, None]).sum(0)
    ss_col = contrast ** 2 / N
    ss_pooled = float(sum(ss_col[c - 1] for c in S.ERROR_COLUMNS))
    ms_pooled = ss_pooled / 16.0
    # 修正 3：实用显著性熔断（禁止把浮点舍入噪声报告为统计显著）
    dv_flag = "DEGENERATE" if ss_total < G.ANOVA_SS_TOTAL_MIN else "OK"
    out = {"dv": dv, "grand_mean": float(y.mean()),
           "ss_total": ss_total, "ss_between_configurations": ss_rows,
           "ss_within_ensemble": ss_within, "ms_within": ms_within,
           "ss_16_unassigned_columns": ss_pooled, "ms_pooled_error": ms_pooled,
           "practical_significance": dv_flag,
           "ss_total_min": G.ANOVA_SS_TOTAL_MIN,
           "effect_min": G.ANOVA_EFFECT_MIN,
           "main": [], "interactions": [], "error_columns": []}
    for i, f in enumerate(S.FACTORS):
        c = S.COLUMN[f]
        # 效应 = mean(+1) - mean(-1)
        grp = sign_rep[:, c - 1]
        eff = float(y[grp > 0].mean() - y[grp < 0].mean())
        se = math.sqrt(2.0 * ms_within / (N / 2.0))
        Fv = ss_col[c - 1] / ms_within
        Fp = ss_col[c - 1] / ms_pooled if ms_pooled > 0 else 0.0
        guard = G.guard_statistics(ss_total, eff, float(Fv), f_sf(Fv, 1, N - 32))
        guard_pool = G.guard_statistics(ss_total, eff, float(Fp), f_sf(Fp, 1, 16))
        out["main"].append({
            "factor": f, "column": c, "eta2": ss_col[c - 1] / ss_total,
            "eta2_partial": ss_col[c - 1] / (ss_col[c - 1] + ss_within),
            "ss": float(ss_col[c - 1]), "F": guard["F"], "p": guard["p"],
            "flag": guard["flag"],
            "F_pooled": guard_pool["F"], "p_pooled": guard_pool["p"],
            "effect": eff, "ci95": [eff - 1.96 * se, eff + 1.96 * se],
            "mean_minus": float(y[grp < 0].mean()), "mean_plus": float(y[grp > 0].mean())})
    for name, c in S.INTERACTION_COLUMNS.items():
        grp = sign_rep[:, c - 1]
        eff = float(y[grp > 0].mean() - y[grp < 0].mean())
        Fv = ss_col[c - 1] / ms_within
        guard = G.guard_statistics(ss_total, eff, float(Fv), f_sf(Fv, 1, N - 32))
        out["interactions"].append({"term": name, "column": c,
                                    "eta2": ss_col[c - 1] / ss_total,
                                    "ss": float(ss_col[c - 1]),
                                    "F": guard["F"], "p": guard["p"],
                                    "flag": guard["flag"], "effect": eff,
                                    "ci95": [eff - 1.96 * math.sqrt(2 * ms_within / (N / 2.0)),
                                             eff + 1.96 * math.sqrt(2 * ms_within / (N / 2.0))]})
    for c in S.ERROR_COLUMNS:
        out["error_columns"].append({"column": c, "ss": float(ss_col[c - 1]),
                                     "eta2": float(ss_col[c - 1] / ss_total)})
    out["main"].sort(key=lambda d: -d["eta2"])
    return out


def step3(rows):
    print("[Step 3] 主效应 + 二阶交互 ANOVA", flush=True)
    stats = {dv: anova_for(rows, dv) for dv in DVS}
    # 每组 50 组系综的 95% CI
    ens_ci = {}
    for dv in DVS:
        v = np.array([r[dv] for r in rows]).reshape(32, -1)
        ens_ci[dv] = {"mean_width": float(np.mean([mean_ci(v[i])[2] - mean_ci(v[i])[1]
                                                   for i in range(32)])),
                      "example_L01": list(mean_ci(v[0])[:3])}
    lines = ["# L32(2^31) 主效应 + 二阶交互 ANOVA 报告", "",
             f"- 样本：32 个正交配置 x {len(rows)//32} 组 Dirichlet 切空间系综 = {len(rows)} 个博弈实例",
             "- 因变量：A 的四维终局期望效用 `u_win / u_res / u_stab / u_distract`",
             "- `eta2 = SS_column / SS_total`（31 个 Walsh 列各 1 df，正交可加）",
             "- `F / p` 使用 50 组系综的组内误差（df = N-32）；`F_pooled / p_pooled` 使用 16 个未分配交互/纯误差列（df = 16）",
             "- 效应 = +1 水平均值 - (-1) 水平均值，CI 为系综内误差下的 95% 区间",
             "- 列分配：15 个主效应占 15 列，其余 16 列含 `X1*X10`(列3)、`X2*X13`(列12) 与 14 个纯误差/其他交互列",
             f"- **实用显著性熔断**：`SS_total < {G.ANOVA_SS_TOTAL_MIN:.0e}` 判 DEGENERATE，"
             f"`|效应量| < {G.ANOVA_EFFECT_MIN:.0e}` 判 NEGLIGIBLE；两类 F/p 均显示为 `—`，"
             "禁止把浮点舍入噪声报告为统计显著", ""]
    for dv in DVS:
        st = stats[dv]
        lines += [f"## {dv}", "",
                  f"总体均值 {st['grand_mean']:.6f}；SS_total={st['ss_total']:.5f}，"
                  f"配置间 SS={st['ss_between_configurations']:.5f}，"
                  f"系综内 SS={st['ss_within_ensemble']:.5f}，"
                  f"16 个未分配列 SS={st['ss_16_unassigned_columns']:.5f}，"
                  f"实用显著性判定=**{st['practical_significance']}**", ""]
        if st["practical_significance"] == "DEGENERATE":
            lines += [f"> **DEGENERATE**：`SS_total={st['ss_total']:.3e} < "
                      f"{G.ANOVA_SS_TOTAL_MIN:.0e}`，该因变量无实际变异，"
                      "全部 F/p 不报告（浮点舍入噪声不得解释为统计显著）。", ""]
        lines += ["| 排名 | 因子 | 列 | eta2 | 偏 eta2 | F | p | 效应 | 95% CI | 判定 |",
                  "|---:|:---|---:|---:|---:|---:|---:|---:|:---|:---|"]
        for rk, m in enumerate(st["main"], 1):
            lines.append(f"| {rk} | {m['factor']} | {m['column']} | {m['eta2']:.5f} | "
                         f"{m['eta2_partial']:.5f} | {G.fmt(m['F'], '.3f')} | "
                         f"{G.fmt(m['p'], '.3g')} | "
                         f"{m['effect']:+.5f} | [{m['ci95'][0]:+.5f}, {m['ci95'][1]:+.5f}] | "
                         f"{m['flag']} |")
        lines += ["", "关键二阶交互：", "",
                  "| 交互项 | 列 | eta2 | F | p | 效应 | 95% CI | 判定 |",
                  "|:---|---:|---:|---:|---:|---:|:---|:---|"]
        for m in st["interactions"]:
            lines.append(f"| {m['term']} | {m['column']} | {m['eta2']:.5f} | "
                         f"{G.fmt(m['F'], '.3f')} | {G.fmt(m['p'], '.3g')} | "
                         f"{m['effect']:+.5f} | "
                         f"[{m['ci95'][0]:+.5f}, {m['ci95'][1]:+.5f}] | {m['flag']} |")
        lines.append("")
    lines += ["## 50 组随机系综的 95% 置信区间", "",
              "| 因变量 | 32 组配置内 CI 平均宽度 | L01 均值 [下限, 上限] |",
              "|:---|---:|:---|"]
    for dv in DVS:
        c = ens_ci[dv]
        lines.append(f"| {dv} | {c['mean_width']:.6f} | "
                     f"{c['example_L01'][0]:.6f} [{c['example_L01'][1]:.6f}, {c['example_L01'][2]:.6f}] |")
    lines += ["", "## 纯误差/未分配列（混杂诊断）", "",
              "| 列 | SS | eta2 |", "|---:|---:|---:|"]
    for c in stats[DVS[0]]["error_columns"]:
        lines.append(f"| {c['column']} | {c['ss']:.6f} | {c['eta2']:.6f} |")
    lines += ["", "> 说明：正交表的 16 个未分配列同时承载未建模的二阶交互与纯误差；"
              "若其 SS 占比显著，主效应排名需结合混杂诊断解读。", "",
              "## 实用显著性熔断结论", "",
              f"- DEGENERATE 因变量："
              f"{', '.join(dv for dv in DVS if stats[dv]['practical_significance'] == 'DEGENERATE') or '无'}。",
              f"- NEGLIGIBLE（|效应量| < {G.ANOVA_EFFECT_MIN:.0e}）主效应/交互项数量："
              f"{sum(1 for dv in DVS for m in stats[dv]['main'] + stats[dv]['interactions'] if m['flag'] != 'OK')}；"
              "这些项的 F/p 已全部替换为 `—`。", ""]
    (OUT / "anova_report.md").write_text("\n".join(lines), encoding="utf-8")
    return stats, ens_ci


# --------------------------------------------------------------------------
# Step 4：样本外策略泛化检验
# --------------------------------------------------------------------------
def generalization_arm(name, tier, band, cfg, pi_star, device, iterations,
                       check_every, n, concentration, seed):
    """一条样本外泛化臂：理论矩阵求 pi*，未见过的真实 Dirichlet 偏移系综上前向评估。

    修正 4：不再用 (Q,A) 水平集切空间投影（dev_Q≈1e-12 伪扰动），
    改用 C.dirichlet_shift_ensemble 显式命中目标 dev_Q 带，并逐样本断言。
    """
    _, base_batch = S.build_batch([cfg])
    base_game = prepare(S.TREE, base_batch, device)
    base_u = evaluate(base_game, pi_star)[0].double().cpu().numpy()
    ens, dq, da = C.dirichlet_shift_ensemble(
        cfg.matrices, S.fidelity, band, count=n, seed=seed,
        concentration=concentration, preserve_a=(tier == "local"))
    band_gate = G.gate_oos_band(name, dq, band)     # 越界直接 STATUS: FAILED
    if tier == "local" and np.abs(da).max() > 0.02:
        raise G.AcademicGateError("oos_local_dev_A_tolerance",
                                 {"STATUS": "FAILED", "arm": name,
                                  "max_abs_dev_A": float(np.abs(da).max()),
                                  "tolerance": 0.02})
    cfgs = [S.make_config(cfg.x, matrices=ens[k], label=name, ensemble=k,
                          dev_q=float(dq[k]), dev_a=float(da[k]),
                          lock_gain=cfg.lock_gain, mask_gain=cfg.mask_gain,
                          distraction_gain=cfg.distraction_gain,
                          v_override=cfg.v_override) for k in range(n)]
    _, batch = S.build_batch(cfgs)
    game = prepare(S.TREE, batch, device)
    u = evaluate(game, pi_star.repeat(n, 1, 1)).double().cpu().numpy()
    oracle = solve(game, S.WEIGHTS, iterations=iterations, check_every=check_every,
                   tolerance=1e-4).utilities.double().cpu().numpy()
    detail, summary, curves = [], {}, {}
    for d, dv in enumerate(DVS):
        vals, orc = u[:, S.A, d], oracle[:, S.A, d]
        base = float(base_u[S.A, d])
        denom = abs(base)
        rel = (vals - base) / denom if denom > 1e-8 else np.full(n, np.nan)
        ret = vals / base if denom > 1e-8 else np.full(n, np.nan)
        adj = np.clip(vals / np.maximum(np.abs(orc), 1e-9), -2, 2)
        m, lo, hi, _ = mean_ci(ret) if denom > 1e-8 else (None, None, None, None)
        summary[dv] = {"baseline": base, "baseline_degenerate": denom <= 1e-8,
                       "oos_mean": float(vals.mean()), "oos_std": float(vals.std(ddof=1)),
                       "retention_mean": None if m is None else float(m),
                       "retention_ci95": None if m is None else [float(lo), float(hi)],
                       "absolute_deviation_mean": float(np.abs(vals - base).mean()),
                       "relative_bias_mean": None if m is None else float(rel.mean()),
                       "relative_bias_abs_mean": None if m is None else float(np.abs(rel).mean()),
                       "oracle_adjusted_retention": float(adj.mean()),
                       "oracle_mean": float(orc.mean())}
        curves[dv] = G.decay_curve(dq, np.nan_to_num(ret, nan=1.0), adj, bins=5)
    for k in range(n):
        detail.append({"ensemble": k, "dev_Q": float(dq[k]), "dev_A": float(da[k]),
                       **{dv: float(u[k, S.A, d]) for d, dv in enumerate(DVS)},
                       **{f"oracle_{dv}": float(oracle[k, S.A, d]) for d, dv in enumerate(DVS)}})
    q, a = S.fidelity(cfg.matrices)
    return {"name": name, "tier": tier, "band": list(band), "seed": seed,
            "concentration": concentration, "band_gate": band_gate,
            "theoretical_Q": q, "theoretical_A": a, "theoretical_x": list(cfg.x),
            "dev_Q_abs_range": [float(np.abs(dq).min()), float(np.abs(dq).max())],
            "max_abs_dev_Q": float(np.abs(dq).max()),
            "max_abs_dev_A": float(np.abs(da).max()),
            "summary": summary, "decay_curves": curves, "details": detail}


def step4(anchor_cfg, policy_star, device, iterations, check_every, n=50):
    """修正 4：两档对照（局部切空间 / 中度分布偏移 Stress Test）。"""
    print("[Step 4] 样本外泛化：局部切空间 + 中度分布偏移双档压力测试", flush=True)
    tiers = [("local", G.OOS_LOCAL_BAND, G.OOS_LOCAL_CONCENTRATION),
             ("stress", G.OOS_STRESS_BAND, G.OOS_STRESS_CONCENTRATION)]
    # 第二个基准：L32 的一个 X15=+1 正交角点，避免锚点饱和导致平凡结论
    x = tuple(int(v) for v in S.l32_factors()[1])
    corner = S.make_config(x, label="L02-corner", lock_gain=anchor_cfg.lock_gain,
                           mask_gain=anchor_cfg.mask_gain,
                           distraction_gain=anchor_cfg.distraction_gain)
    _, cb = S.build_batch([corner])
    cg = prepare(S.TREE, cb, device)
    pi_c = solve(cg, S.WEIGHTS, iterations=iterations,
                 check_every=check_every, tolerance=1e-4).policy
    bases = [("anchor", anchor_cfg, policy_star),
             ("L02_orthogonal_corner", corner, pi_c)]
    arms = []
    seed0 = 900000 + 7919
    for bi, (bname, bcfg, bpi) in enumerate(bases):
        for ti, (tier, band, conc) in enumerate(tiers):
            arm = generalization_arm(f"{bname}__{tier}", tier, band, bcfg, bpi,
                                     device, iterations, check_every, n, conc,
                                     seed0 + 10000 * bi + 1000 * ti)
            print(f"  {arm['name']}: conc={conc:g} target={band} "
                  f"realized |devQ|=[{arm['dev_Q_abs_range'][0]:.5f}, "
                  f"{arm['dev_Q_abs_range'][1]:.5f}] gate={arm['band_gate']['STATUS']}",
                  flush=True)
            arms.append(arm)
    report = {"step": 4,
              "protocol": "理论矩阵下 CFR+ 均衡策略 pi* 不做再训练，直接前向评估于两档未见过的 Dirichlet 分布偏移系综",
              "tiers": {"local": {"band": list(G.OOS_LOCAL_BAND),
                                  "concentration": G.OOS_LOCAL_CONCENTRATION,
                                  "purpose": "局部切空间稳健性"},
                        "stress": {"band": list(G.OOS_STRESS_BAND),
                                   "concentration": G.OOS_STRESS_CONCENTRATION,
                                   "purpose": "中度分布偏移，真实性能衰减曲线"}},
              "constraints": {k: G.ALL_CONSTRAINTS[k] for k in
                              ("fix4_oos_local_band", "fix4_oos_stress_band")},
              "n_out_of_sample_per_arm": n,
              "seed_step2_range": "10000..14375（与本步不重叠）",
              "band_gates": {a["name"]: a["band_gate"] for a in arms},
              "arms": arms, "summary": arms[0]["summary"], "details": arms[0]["details"]}
    (OUT / "generalization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 样本外策略泛化检验（两档压力测试，防过拟合证明）", "",
             "理论矩阵下求出的 CFR+ 均衡策略 $\\pi^*$ **不做任何再训练**，直接投入"
             f"每臂 {n} 组**未见过**的 Dirichlet 分布偏移矩阵环境（seed 与主实验不重叠）。"
             "本次按学术修正 4 拆分为两档对照，实测 |ΔQ| 逐样本落带断言：", "",
             "| 档位 | 目标 \\|ΔQ\\| 带 | Dirichlet 浓度 | 目的 |",
             "|:---|:---|---:|:---|",
             f"| 局部切空间 | [{G.OOS_LOCAL_BAND[0]}, {G.OOS_LOCAL_BAND[1]}] | "
             f"{G.OOS_LOCAL_CONCENTRATION:g} | 局部稳健性（ΔA 仍锁 ±0.02） |",
             f"| 中度分布偏移 Stress Test | [{G.OOS_STRESS_BAND[0]}, {G.OOS_STRESS_BAND[1]}] | "
             f"{G.OOS_STRESS_CONCENTRATION:g} | 真实失真下的性能衰减曲线，与 Oracle 上界对比 |", "",
             "> 旧版使用 (Q,A) 水平集切空间投影，实测 |ΔQ| 中位数仅 1e-11（伪扰动，保持率虚高）；"
             "本版保留 Q 梯度方向分量并显式注入目标幅度，命中失败即 `STATUS: FAILED`。", ""]
    for arm in arms:
        lines += [f"## 臂：{arm['name']}", "",
                  f"理论 (Q, A)=({arm['theoretical_Q']:.5f}, {arm['theoretical_A']:.5f})；"
                  f"浓度={arm['concentration']:g}；实测 |ΔQ|∈"
                  f"[{arm['dev_Q_abs_range'][0]:.5f}, {arm['dev_Q_abs_range'][1]:.5f}]，"
                  f"目标带={arm['band']}，落带闸门={arm['band_gate']['STATUS']}；"
                  f"|ΔA|max={arm['max_abs_dev_A']:.5f}。", "",
                  "| 效用维度 | 基准理论值 | 样本外均值±std | 泛化保持率 | 保持率 95% CI | "
                  "平均相对偏差 | 平均绝对相对偏差 | 平均绝对偏差 | 相对逐环境再求解上界 |",
                  "|:---|---:|---:|---:|:---|---:|---:|---:|---:|"]
        for dv in DVS:
            s = arm["summary"][dv]
            if s["baseline_degenerate"]:
                cells = ["N/A（基准≈0）", "N/A", "N/A", "N/A",
                         f"{s['absolute_deviation_mean']:.6f}"]
            else:
                cells = [f"{s['retention_mean']:.4f}",
                         f"[{s['retention_ci95'][0]:.4f}, {s['retention_ci95'][1]:.4f}]",
                         f"{s['relative_bias_mean']:+.4f}",
                         f"{s['relative_bias_abs_mean']:.4f}",
                         f"{s['absolute_deviation_mean']:.6f}"]
            lines.append(f"| {dv} | {s['baseline']:.6f} | "
                         f"{s['oos_mean']:.6f} ± {s['oos_std']:.6f} | " +
                         " | ".join(cells) + f" | {s['oracle_adjusted_retention']:.4f} |")
        lines.append("")
    # 两档合并的性能衰减曲线（数据仍来自各臂逐组 detail/已由代码计算的曲线）
    lines += ["## 性能衰减曲线（按 |ΔQ| 分箱，与 Oracle 上界对比）", "",
              "| 档位 | 因变量 | \\|ΔQ\\| 区间 | n | 平均 \\|ΔQ\\| | 平均保持率 | 平均 Oracle 调整比 |",
              "|:---|:---|:---|---:|---:|---:|---:|"]
    for arm in arms:
        for dv in DVS:
            for c in arm["decay_curves"][dv]:
                lines.append(f"| {arm['tier']} | {dv} | "
                             f"[{c['dev_Q_range'][0]:.4f}, {c['dev_Q_range'][1]:.4f}] | "
                             f"{c['n']} | {c['mean_abs_dev_Q']:.5f} | "
                             f"{c['mean_retention']:.4f} | {c['mean_oracle_adjusted']:.4f} |")
    lines += ["", "## 两档保持率对照（anchor 基准）", "",
              "| 因变量 | 局部档保持率 | Stress 档保持率 | 衰减量 | Stress 档 Oracle 调整比 |",
              "|:---|---:|---:|---:|---:|"]
    la = next(a for a in arms if a["name"] == "anchor__local")
    sa = next(a for a in arms if a["name"] == "anchor__stress")
    for dv in DVS:
        l, s = la["summary"][dv], sa["summary"][dv]
        lr = l["retention_mean"] if l["retention_mean"] is not None else float("nan")
        sr = s["retention_mean"] if s["retention_mean"] is not None else float("nan")
        lines.append(f"| {dv} | {lr:.4f} | {sr:.4f} | {lr - sr:+.4f} | "
                     f"{s['oracle_adjusted_retention']:.4f} |")
    lines += ["", "## 结论", "",
              "- 保持率 = 样本外扰动环境效用 / 基准理论矩阵效用；相对偏差 = (样本外 - 基准)/|基准|；"
              "基准为 0 的维度改报平均绝对偏差并标注 N/A。",
              "- 相对逐环境再求解上界 = 固定 $\\pi^*$ 的效用 / 在该环境重新 CFR+ 求解的效用，"
              "越接近 1 说明策略对环境扰动越稳健。",
              "- 两档 dev_Q 实带由 `experiments/_academic_gates.py` 的闸门逐样本校验，"
              "越界即 `STATUS: FAILED`；衰减曲线由代码从逐组评估结果直接分箱计算。",
              "- **诚实声明**：本轮仍为 N=4 legacy 环境，锚点 `u_win=1.0`、`u_distract=0.0` "
              "属已知天花板/地板退化，相应维度的 1.0000 保持率不具判别力（不可作为"
              "泛化稳健性证据）；N=8 基准由 `scenarios/megumi_n8_t8.py` 的 "
              "`u_win∈[0.30,0.70]` / `u_distract∈[0.15,0.55]` 闸门强制排除该退化。",
              "- 逐组原始数据见 `generalization_report.json`；主实验原始 1600 行见 `l32_ensemble_results.csv`。", ""]
    (OUT / "generalization_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--ensemble", type=int, default=50)
    ap.add_argument("--iterations", type=int, default=600)
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--oos", type=int, default=50)
    args = ap.parse_args()
    device = args.device or default_device()
    print(f"device={device} torch={torch.__version__} cuda_available={torch.cuda.is_available()}",
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg, pi_star = step1(device, args.iterations, args.check_every)
    knobs = {"lock_gain": cfg.lock_gain, "mask_gain": cfg.mask_gain,
             "distraction_gain": cfg.distraction_gain}
    rows = step2(device, args.ensemble, args.iterations, args.check_every, knobs)
    step3(rows)
    step4(cfg, pi_star, device, args.iterations, args.check_every, n=args.oos)
    print(f"ALL DONE in {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
