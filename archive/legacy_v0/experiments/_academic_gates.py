"""学术严谨性硬约束（4 项修正）的集中闸门模块。

背景：N=4 结果审计暴露 4 项会导致审稿拒稿的退化/统计问题：
  1. u_win 顶死 1.0（竞争退化）        -> U_WIN_BAND
  2. u_distract 恒为 0（严格劣策略）    -> U_DISTRACT_BAND
  3. 浮点舍入噪声被报成 F=1660/p=6e-81 -> ANOVA 实用显著性熔断
  4. 样本外 dev_Q≈1e-12（伪扰动）      -> 双档 dev_Q 实带断言

设计原则（零造假红线）：
  * 任何闸门未通过 -> 显式 STATUS: FAILED + 完整诊断，抛出 AcademicGateError，
    绝不静默改阈值、不放宽区间、不降级到启发式策略。
  * 所有阈值在此文件单点定义，供 scenarios/megumi_n8_t8.py 与全部
    ANOVA / 泛化审计脚本共同 import，避免各脚本各自拍常数。
"""
import json
import math

import numpy as np

# 与 _suite_common 保持同一全局种子，保证比特级复现
MASTER_SEED = 20261215

# --- 修正 1 / 2：锚点均衡非退化闸门 ---------------------------------------
U_WIN_BAND = (0.30, 0.70)          # A 与 R_k 势均力敌，禁止天花板/地板
U_DISTRACT_BAND = (0.15, 0.55)     # a3/D 响应必须与深耕 M 构成真实帕累托权衡

# --- 第二阶段审计修复：稳定性软天花板 + MCCFR 欠收敛 ----------------------
U_STAB_BAND = (0.55, 0.85)         # 锚点 u_stab 健康区间，禁止顶死 0.99+
NORMALIZED_REGRET_DROP_MIN = 0.85  # 归一化平均正遗憾相对第 1 轮下降 >= 85%
MIN_SOLVE_ITERATIONS = 120
MIN_ANCHOR_ITERATIONS = 160

# --- 修正 3：ANOVA 实用显著性熔断 -----------------------------------------
ANOVA_SS_TOTAL_MIN = 1e-6          # 低于此值的因变量整表判 DEGENERATE
ANOVA_EFFECT_MIN = 1e-4            # |效应量| 低于此值的因子判 NEGLIGIBLE
F_P_SUPPRESSED = "—"               # 熔断后 F/p 一律不输出数值

# --- 修正 4：双档样本外泛化压力测试 ---------------------------------------
OOS_LOCAL_BAND = (0.005, 0.02)     # 局部切空间扰动
OOS_STRESS_BAND = (0.03, 0.08)     # 中度分布偏移（Stress Test）
OOS_LOCAL_CONCENTRATION = 45.0
OOS_STRESS_CONCENTRATION = 12.0

# --- 前序规格中的其它硬闸门（不放宽） -------------------------------------
MASK_BAND = (0.25, 0.70)           # 后期 legal_action_mask 绑定率
LOCK_BAND = (0.25, 0.75)           # 历史锁死触发率
EXPLOITABILITY_MAX = 1e-4
MC_STANDARD_ERROR_MAX = 0.002
CROSSCHECK_MAX_ERROR = 1e-3        # (N=3,T=3,K=3) 新 MCCFR vs tabular CFR+
MIN_TRAJECTORIES = 65536


class AcademicGateError(RuntimeError):
    """闸门失败；携带完整诊断，供上层写入 audit_manifest.json。"""

    def __init__(self, gate, diagnostics):
        self.gate = gate
        self.diagnostics = diagnostics
        super().__init__(f"STATUS: FAILED [{gate}] " +
                        json.dumps(diagnostics, ensure_ascii=False, default=str))


def band_check(name, value, band):
    v = float(value)
    lo, hi = band
    return {"name": name, "value": v, "band": [float(lo), float(hi)],
            "passed": bool(lo <= v <= hi),
            "distance_to_band": float(max(lo - v, 0.0, v - hi))}


def gate_anchor_non_degenerate(metrics, raise_on_fail=True):
    """修正 1/2：锚点 CFR+ 均衡下 u_win / u_distract 必须落在非退化区间。

    metrics 需含 'u_win' 与 'u_distract'（A 的四维终局期望效用），
    可选含 'lock_rate'、'disabled_mask'、'exploitability' 以一并复核前序闸门。
    """
    checks = [band_check("u_win", metrics["u_win"], U_WIN_BAND),
              band_check("u_distract", metrics["u_distract"], U_DISTRACT_BAND)]
    optional = (("lock_rate", LOCK_BAND, None, None),
                ("disabled_mask", MASK_BAND, None, None),
                ("exploitability", None, None, EXPLOITABILITY_MAX))
    for key, band, _, up in optional:
        if key in metrics:
            if up is not None:
                v = float(metrics[key])
                checks.append({"name": key, "value": v, "band": [None, up],
                               "passed": bool(v <= up),
                               "distance_to_band": float(max(v - up, 0.0))})
            else:
                checks.append(band_check(key, metrics[key], band))
    failed = [c for c in checks if not c["passed"]]
    verdict = {"STATUS": "PASS" if not failed else "FAILED",
               "gate": "anchor_non_degenerate",
               "checks": checks,
               "diagnostics": {"failed_checks": failed,
                               "hint": ("u_win 越界：排查 A 与 R_k 在预算/成本/信号产出/平局结算上的"
                                        "优势不对称；u_distract 越界：排查 D 响应是否仍为严格劣策略，"
                                        "需给 D 真实经济激励（资源回血/保底收益/无视惩罚）")}}
    if failed and raise_on_fail:
        raise AcademicGateError("anchor_non_degenerate", verdict)
    return verdict


def gate_anchor_health(metrics, normalized_regret_drop=None, iterations=None,
                       raise_on_fail=True):
    """第二阶段：u_stab 健康区间 + 归一化遗憾收敛 + 迭代轮数下限。"""
    checks = [band_check("u_stab", metrics["u_stab"], U_STAB_BAND)]
    if iterations is not None:
        checks.append({"name": "iterations", "value": float(iterations),
                       "band": [float(MIN_ANCHOR_ITERATIONS), None],
                       "passed": bool(iterations >= MIN_ANCHOR_ITERATIONS),
                       "distance_to_band": float(max(MIN_ANCHOR_ITERATIONS - iterations, 0))})
    if normalized_regret_drop is not None:
        checks.append({"name": "normalized_regret_drop",
                       "value": float(normalized_regret_drop),
                       "band": [float(NORMALIZED_REGRET_DROP_MIN), None],
                       "passed": bool(normalized_regret_drop >= NORMALIZED_REGRET_DROP_MIN),
                       "distance_to_band": float(max(NORMALIZED_REGRET_DROP_MIN -
                                                     normalized_regret_drop, 0))})
    failed = [c for c in checks if not c["passed"]]
    verdict = {"STATUS": "PASS" if not failed else "FAILED",
               "gate": "anchor_stability_and_convergence", "checks": checks,
               "diagnostics": {"failed_checks": failed,
                               "hint": ("u_stab 顶死 0.99+ 说明保底激励被重复叠加到稳定度通道；"
                                        "NR 下降不足说明 MCCFR 迭代欠收敛（提高 ITER 或"
                                        "在单步内回放全部反事实动作）")}}
    if failed and raise_on_fail:
        raise AcademicGateError("anchor_stability_and_convergence", verdict)
    return verdict


def practical_significance(ss_total, effect):
    """修正 3：返回 DEGENERATE / NEGLIGIBLE / OK 三级实用显著性判定。

    DEGENERATE：因变量 SS_total < 1e-6（整表浮点噪声），禁止任何 F/p。
    NEGLIGIBLE：|效应量| < 1e-4，该因子 F/p 必须显示为 '—'。
    """
    if float(ss_total) < ANOVA_SS_TOTAL_MIN:
        return "DEGENERATE"
    if abs(float(effect)) < ANOVA_EFFECT_MIN:
        return "NEGLIGIBLE"
    return "OK"


def guard_statistics(ss_total, effect, F, p):
    """熔断 F/p 输出：非 OK 时返回 ('—','—')，绝不输出虚假极端统计量。"""
    tag = practical_significance(ss_total, effect)
    return {"flag": tag,
            "F": F if tag == "OK" else F_P_SUPPRESSED,
            "p": p if tag == "OK" else F_P_SUPPRESSED}


def gate_oos_band(arm_name, dev_q, band, raise_on_fail=True):
    """修正 4：样本外扰动必须是真实扰动，实测 |dev_Q| 全部落在指定档位带内。"""
    d = np.abs(np.asarray(dev_q, dtype=float))
    lo, hi = band
    inside = (d >= lo) & (d <= hi)
    verdict = {"STATUS": "PASS" if bool(inside.all()) else "FAILED",
               "gate": "oos_real_perturbation_band", "arm": arm_name,
               "target_band": [lo, hi], "n": int(d.size),
               "fraction_in_band": float(inside.mean()),
               "min_abs_dev_Q": float(d.min()), "median_abs_dev_Q": float(np.median(d)),
               "max_abs_dev_Q": float(d.max()),
               "n_below": int((d < lo).sum()), "n_above": int((d > hi).sum()),
               "max_abs_dev_Q_original_n4": 3.78e-4,
               "diagnostics": {"out_of_band_indices": np.where(~inside)[0].tolist(),
                               "hint": ("禁止把 (Q,A) 水平集切空间投影产生的 dev_Q≈0 "
                                        "当作样本外扰动；需沿 Q 梯度方向显式注入目标幅度的失真")}}
    if not inside.all() and raise_on_fail:
        raise AcademicGateError("oos_real_perturbation_band", verdict)
    return verdict


def gate_alias(alias_result, raise_on_fail=True):
    ok = bool(alias_result.get("resolution_iv_or_better")) and \
         float(alias_result.get("max_abs", 1)) == 0.0
    verdict = {"STATUS": "PASS" if ok else "FAILED", "gate": "resolution_iv_v",
               "max_abs_inner_product": float(alias_result.get("max_abs", -1)),
               "diagnostics": {"nonzero": alias_result.get("nonzero", [])}}
    if not ok and raise_on_fail:
        raise AcademicGateError("resolution_iv_v", verdict)
    return verdict


def gate_mc_standard_error(se, raise_on_fail=True):
    v = float(se)
    verdict = {"STATUS": "PASS" if v < MC_STANDARD_ERROR_MAX else "FAILED",
               "gate": "mc_standard_error", "value": v,
               "max": MC_STANDARD_ERROR_MAX, "min_trajectories": MIN_TRAJECTORIES,
               "diagnostics": {"hint": "轨迹数不足或显存不足时应显式 FAILED，不得静默降维"}}
    if v >= MC_STANDARD_ERROR_MAX and raise_on_fail:
        raise AcademicGateError("mc_standard_error", verdict)
    return verdict


def gate_crosscheck(max_policy_error, max_utility_error, raise_on_fail=True):
    """(N=3,T=3,K=3) 新向量化 MCCFR 与旧 tabular CFR+ 前置对拍。"""
    e = max(float(max_policy_error), float(max_utility_error))
    verdict = {"STATUS": "PASS" if e < CROSSCHECK_MAX_ERROR else "FAILED",
               "gate": "mccfr_vs_tabular_crosscheck", "max_abs_error": e,
               "max_policy_error": float(max_policy_error),
               "max_utility_error": float(max_utility_error),
               "tolerance": CROSSCHECK_MAX_ERROR,
               "diagnostics": {"hint": "未通过则禁止放行 N=8,T=8,K=4 大规模实验"}}
    if e >= CROSSCHECK_MAX_ERROR and raise_on_fail:
        raise AcademicGateError("mccfr_vs_tabular_crosscheck", verdict)
    return verdict


def decay_curve(dev_q, retention, oracle_adjusted, bins=5):
    """性能衰减曲线：按 |dev_Q| 分箱，报告保持率与 Oracle 上界比值。"""
    d = np.abs(np.asarray(dev_q, dtype=float))
    r = np.asarray(retention, dtype=float)
    o = np.asarray(oracle_adjusted, dtype=float)
    edges = np.linspace(d.min(), d.max(), bins + 1)
    out = []
    for i in range(bins):
        sel = (d >= edges[i]) & (d <= edges[i + 1] if i == bins - 1 else d < edges[i + 1])
        if not sel.any():
            continue
        out.append({"bin": i, "dev_Q_range": [float(edges[i]), float(edges[i + 1])],
                    "n": int(sel.sum()), "mean_abs_dev_Q": float(d[sel].mean()),
                    "mean_retention": float(np.nanmean(r[sel])),
                    "mean_oracle_adjusted": float(np.nanmean(o[sel]))})
    return out


def fmt(value, spec=".3f"):
    """Markdown 单元格格式化，兼容 '—' 与 None。"""
    if value is None or isinstance(value, str):
        return value if value is not None else "N/A"
    return format(float(value), spec)


ALL_CONSTRAINTS = {
    "fix1_u_win_band": list(U_WIN_BAND),
    "fix2_u_distract_band": list(U_DISTRACT_BAND),
    "phase2_u_stab_band": list(U_STAB_BAND),
    "phase2_normalized_regret_drop_min": NORMALIZED_REGRET_DROP_MIN,
    "phase2_min_solve_iterations": MIN_SOLVE_ITERATIONS,
    "phase2_min_anchor_iterations": MIN_ANCHOR_ITERATIONS,
    "fix3_ss_total_min": ANOVA_SS_TOTAL_MIN,
    "fix3_effect_min": ANOVA_EFFECT_MIN,
    "fix4_oos_local_band": list(OOS_LOCAL_BAND),
    "fix4_oos_stress_band": list(OOS_STRESS_BAND),
    "mask_band": list(MASK_BAND), "lock_band": list(LOCK_BAND),
    "exploitability_max": EXPLOITABILITY_MAX,
    "mc_standard_error_max": MC_STANDARD_ERROR_MAX,
    "crosscheck_max_error": CROSSCHECK_MAX_ERROR,
    "min_trajectories": MIN_TRAJECTORIES, "master_seed": MASTER_SEED,
}
