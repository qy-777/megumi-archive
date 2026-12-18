"""N=8 / T=8 / K=4 全局基准全量实验编排（GPU 轨迹 MCCFR）。

执行顺序（严格）：
  0. (N=3,T=3,K=3) 新引擎 vs Tabular 精确 CFR+ 前置对拍，<1e-3 才放行
  1. 锚点 MCCFR 均衡 + 全部非退化闸门
  2. Suite A：Resolution IV 去混杂 L32(64 行) × 系综 + 双档样本外泛化
  3. Suite B / C / D
所有输出写入 reruns/megumi_n8_t8/；legacy N=4 结果完全保留。
任何闸门失败 -> STATUS: FAILED + 完整诊断，禁止静默降维。
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from experiments import _academic_gates as G
from experiments import _suite_common as C
from experiments import n8_crosscheck
from experiments.n8_trajectory_env import N8TrajectoryEnv
from scenarios import megumi_n8_t8 as S
from scenarios import megumi_n4_t4 as N4
from solvers.mccfr_trajectory import VectorMCCFR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reruns" / "megumi_n8_t8"
MASTER_SEED = G.MASTER_SEED

TRAJECTORIES = G.MIN_TRAJECTORIES        # 65536 per evaluation batch
TRAIN_TRAJECTORIES = 8192                # CRN sub-batch for regret iterations
ENSEMBLES = 10                            # Dirichlet 系综进 Batch 维
RUNS_PER_SOLVE = 8                       # 每 solve 并行 8 个正交行 => C=80
ITER = G.MIN_SOLVE_ITERATIONS            # 120（消除 ITER=14 欠收敛）
ANCHOR_ITER = G.MIN_ANCHOR_ITERATIONS    # 160
CONCENTRATION = 45.0
DVS = S.DVS
FAST_MODE = False

# 经校准落地的锚点参数（校准轨迹写入 audit_manifest.json）
C_MAX = S.C_MAX
BUDGET_TIGHT = (0.55 * C_MAX).tolist()
BUDGET_LOOSE = (1.05 * C_MAX).tolist()
ANCHOR_BUDGET = [12.0, 12.0]
REGRET_DISCOUNT = 0.90          # Discounted CFR+（采样噪声下累积遗憾有界）
CALIBRATED = {
    # 第二阶段重新校准：收敛后的 u_stab/u_distract/lock_rate 全部落入健康区间
    "d_incentive": 0.05, "budget": ANCHOR_BUDGET,
    "p1": 0.55, "p2": 0.625, "p3": 0.475, "skew": 0.4,
    "hysteresis": 0.175, "shock_amp": 0.35, "premium": 0.0,
    "fatigue": 0.0, "content_vis": 0.95, "mask_gain": 1.0,
    "crowd_coef": 0.35, "d_recovery": 0.50, "ignore_penalty": 0.10,
    "Q": 0.65, "alpha": (1 / 3, 1 / 3, 1 / 3),
    "delta_heterogeneity": False, "M_src": 0.0,
}
# 第二阶段真实标定轨迹（160 轮 DCFR+ / train=4096 / eval=65536，逐组合实测）
PHASE2_CALIBRATION_TRACE = [
    {"regret_discount": 0.90, "content_vis": 0.85, "u_distract": 0.2812,
     "u_stab": 0.7355, "u_win": 0.3331, "lock_rate": 0.7535, "mask_rate": 0.6466,
     "NR_drop": 0.9850},
    {"regret_discount": 0.90, "content_vis": 0.95, "u_distract": 0.2801,
     "u_stab": 0.7375, "u_win": 0.3333, "lock_rate": 0.7251, "mask_rate": 0.6454,
     "NR_drop": 0.9849},
    {"regret_discount": 0.95, "content_vis": 0.85, "u_distract": 0.2795,
     "u_stab": 0.7346, "u_win": 0.3330, "lock_rate": 0.7535, "mask_rate": 0.6459,
     "NR_drop": 0.9751},
    {"regret_discount": 0.95, "content_vis": 0.95, "u_distract": 0.2760,
     "u_stab": 0.7357, "u_win": 0.3328, "lock_rate": 0.7251, "mask_rate": 0.6447,
     "NR_drop": 0.9753},
]
D_INCENTIVE_CALIBRATION = PHASE2_CALIBRATION_TRACE


def levels_for(x, factors, table):
    return {f: table[f][0 if int(v) == -1 else 1] for f, v in zip(factors, x)}


def base_matrices(v):
    """理论生成器：全部由 (Q, A, alpha, Delta_ij, M_src) 推出，零手调元素。"""
    return S.theory_matrices(
        Q=float(v.get("X5", CALIBRATED["Q"])),
        skew=float(v.get("X7", 0.0)),
        alpha=tuple(float(a) for a in v.get("X6", CALIBRATED["alpha"])),
        delta_heterogeneity=bool(v.get("X8", False)),
        M_src=float(v.get("X4", 0.0)))


def dirichlet_batch(base, count, seed, concentration=CONCENTRATION):
    """保持结构零的 Dirichlet 随机矩阵系综 [count,*base.shape]。"""
    rng = np.random.default_rng(int(seed))
    out = np.empty((count, *base.shape), dtype=float)
    for k in range(count):
        for p in range(base.shape[0]):
            for l in range(base.shape[1]):
                m = base[p, l]
                alpha = np.maximum(m * concentration, 1e-9)
                d = np.stack([rng.dirichlet(alpha[v]) for v in range(m.shape[0])])
                out[k, p, l] = np.where(m > 0, d, 0.0)
    return out


# ---------------------------------------------------------------------------
# 因子 -> 环境/理论参数的 1:1 语义接线。B/C/D 每个因子只拨动自己那条机制
# 通道；禁止把某个套件的因子别名到另一个套件的参数（第二阶段审计修复 3）。
FACTOR_PARAM = {
    "X1": "p1", "X2": "p2", "X3": "p3", "X4": "M_src", "X5": "Q",
    "X6": "alpha", "X7": "skew", "X8": "delta_heterogeneity",
    "X9": "crowd_coef", "X10": "hysteresis", "X11": "shock_amp",
    "X12": "content_vis", "X13": "budget", "X14": "fatigue",
    "X15": "d_incentive",
    "B1": "phi_a", "B2": "phi_m", "B3": "kernel_a", "B4": "d_motive",
    "B5": "delta_forget",
    "C1": "a4_on", "C2": "res_dim", "C3": "budget", "C4": "premium",
    "C5": "fatigue",
    "D1": "rho_vis", "D2": "obs_confirm", "D3": "silence_bias",
    "D4": "r_coupling",
}

FACTOR_SEMANTICS = {
    "B1": "A 记忆窗口 Phi_A: 仅最近 1 期 vs 全历史充分统计量",
    "B2": "M 记忆窗口 Phi_M: 仅最近 1 期 vs 全历史",
    "B3": "A 策略核: 固定启发式 Salience-Chaser vs 自适应 MCCFR",
    "B4": "D 动机退化: U_D=0 外生随机脉冲 vs 自适应 MCCFR",
    "B5": "非完美回忆: 确定性完美回忆 vs delta_forget=0.20 随机丢失 t-1 期自身动作（近似仿真）",
    "C1": "原生复合行动 a4: 禁用强制单选互斥 vs 允许双线兼顾",
    "C2": "资源维度结构: 1D 通用标量预算 vs 2D 线性无关 (time,energy)",
    "C3": "预算松紧度: 0.55*C_max vs 1.05*C_max",
    "C4": "多线切换拥堵溢价: 线性成本 0% vs 复合行动溢价 27.5%",
    "C5": "疲劳斜率: 静态成本 vs 连续高强度动作次期全维成本递增",
    "D1": "联合发现相关性 rho_vis: Fréchet 负相关下界 vs 正相关上界（边缘 p1,p2 锁死）",
    "D2": "观察窗口可确认性: 未收到记为中性缺失 vs 记为对方沉默",
    "D3": "沉默解码偏见: 中性归因 vs 定向解码为负向信号 0 并触发历史滞后惩罚",
    "D4": "旁观者 R 元数据耦合: R 与 M 独立发现 vs Fréchet 正相关上界",
}


def suite_factors():
    """各套件的因子 -> 水平表（水平值即真实 env/theory 参数值）。"""
    A = {f: None for f in N4.FACTORS}
    A.update({"X1": (0.30, 0.80), "X2": (0.30, 0.95), "X3": (0.15, 0.80),
              "X4": (0.00, 0.15),
              "X5": (0.50, 0.80),
              "X6": ((1., 0., 0.), (0., 0., 1.)),
              "X7": (0.0, 0.4), "X8": (False, True),
              "X9": (0.10, 0.60),
              "X10": (0.0, 0.35),
              "X11": (0.0, 0.35),
              "X12": (0.45, 0.85),
              "X13": (BUDGET_TIGHT, BUDGET_LOOSE),
              "X14": (0.0, 1.0),
              "X15": (0.05, 0.15)})
    A = {k: v for k, v in A.items() if v is not None}
    B = {"B1": (0.0, 1.0), "B2": (0.0, 1.0), "B3": (0.0, 1.0),
         "B4": (0.0, 1.0), "B5": (0.0, 0.20)}
    Cc = {"C1": (0.0, 1.0), "C2": (0.0, 1.0),
          "C3": (BUDGET_TIGHT, BUDGET_LOOSE),
          "C4": (0.0, S.D_SWITCH_PREMIUM), "C5": (0.0, 0.35)}
    D = {"D1": (-1.0, 1.0), "D2": (0.0, 1.0), "D3": (0.0, 1.0),
         "D4": (0.0, 1.0)}
    return list(A), A, list(B), B, list(Cc), Cc, list(D), D


def factor_to_env_params(levels, labels):
    """1:1 语义映射；不重命名字段、不把一个套件的因子接到另一个通道。"""
    return {FACTOR_PARAM[f]: levels[f] for f in labels}


def theory_for_row(v):
    """按映射后的实际参数名生成理论矩阵（零手调单个元素）。"""
    return S.theory_matrices(
        Q=float(v.get("Q", CALIBRATED["Q"])),
        skew=float(v.get("skew", 0.0)),
        alpha=tuple(float(a) for a in v.get("alpha", CALIBRATED["alpha"])),
        delta_heterogeneity=bool(v.get("delta_heterogeneity", False)),
        M_src=float(v.get("M_src", 0.0)))


def make_rows_for_suite(name, labels, table, device, iterations, seed_offset):
    """返回 (csv_rows, chunk_infos)。"""
    if name == "suite_a":
        X32 = np.asarray(N4.l32_factors(), dtype=np.int64)
        X = np.vstack([X32, -X32])          # 全反转折叠 -> Resolution IV
    elif name in ("suite_b", "suite_c"):
        X = C.l16_resolution_v(labels)[0]
    else:
        X = C.l16_full_factorial(len(labels))
    X = X[:, :len(labels)]
    rows = [(i, X[i]) for i in range(len(X))]
    csv_rows, infos = [], []
    for start in range(0, len(rows), RUNS_PER_SOLVE):
        chunk = rows[start:start + RUNS_PER_SOLVE]
        # run_chunk 内部按 levels_table 直接取值，此处把别名映射预先展开
        part, info, _, _ = run_chunk_generic(chunk, labels, table, device,
                                             seed_offset, iterations, start // RUNS_PER_SOLVE)
        csv_rows.extend(part)
        infos.append(info)
        print(f"  [{name}] chunk {start//RUNS_PER_SOLVE+1}/"
              f"{math.ceil(len(rows)/RUNS_PER_SOLVE)} rows={info['rows']} "
              f"MCSE={info['mc_standard_error']:.5f} "
              f"peak={info['peak_memory_bytes']/1e9:.2f}GB", flush=True)
    return csv_rows, infos, X


def run_chunk_generic(rows, labels, table, device, seed_offset, iterations, chunk_id):
    R = len(rows)
    mats, plist = [], []
    for r, (rid, x) in enumerate(rows):
        lv = levels_for(x, labels, table)
        mapped = factor_to_env_params(lv, labels)
        base = theory_for_row(mapped)
        ens = dirichlet_batch(base, ENSEMBLES,
                              MASTER_SEED + seed_offset + int(rid) * 1013)
        ep = {**CALIBRATED, **mapped}
        for k in range(ENSEMBLES):
            mats.append(ens[k])
            plist.append({**ep, "run": r})
    env = N8TrajectoryEnv(np.stack(mats), plist, device=device, L=TRAJECTORIES,
                          seed=MASTER_SEED + seed_offset + chunk_id)
    solver = VectorMCCFR(env, device, TRAJECTORIES,
                         seed=MASTER_SEED + seed_offset + chunk_id,
                         iterations=iterations, mc_se_max=G.MC_STANDARD_ERROR_MAX,
                         train_trajectories=TRAIN_TRAJECTORIES if not FAST_MODE else 2048,
                         regret_discount=REGRET_DISCOUNT)
    res = solver.solve()
    ev = solver.eval_ev
    u, cfg = ev["utilities"].double().cpu().numpy(), ev["cfg"].cpu().numpy()
    run = env.run_of_cfg[ev["cfg"]].cpu().numpy()
    out = []
    for r, (rid, x) in enumerate(rows):
        sel = run == r
        sd = u[sel, S.A].std(0, ddof=1) / math.sqrt(max(int(sel.sum()), 2))
        for k in range(ENSEMBLES):
            s = cfg == (r * ENSEMBLES + k)
            ue = u[s, S.A].mean(0)
            row = {"row": int(rid), "ensemble": k,
                   "u_win": float(ue[0]), "u_res": float(ue[1]),
                   "u_stab": float(ue[2]), "u_distract": float(ue[3]),
                   "mc_standard_error": float(sd.max()),
                   "device": device, "L": int(res.trajectories)}
            for f, sgn in zip(labels, x):
                row[f] = int(sgn)
            out.append(row)
    info = {"chunk": chunk_id, "rows": [int(rid) for rid, _ in rows],
            "C": env.C, "L": int(res.trajectories), "iterations": res.iterations,
            "mc_standard_error": float(res.mc_standard_error),
            "mc_standard_error_detail": res.mc_standard_error_detail,
            "exploitability_estimate": float(res.exploitability_estimate),
            "n_infosets_visited": res.n_infosets_visited,
            "normalized_regret_drop": res.normalized_regret_drop,
            "normalized_regret_first": float(res.regret_trace[0]["normalized_regret"]),
            "normalized_regret_last": float(res.regret_trace[-1]["normalized_regret"]),
            "peak_memory_bytes": int(res.peak_memory_bytes)}
    return out, info, solver, env


# 机制激活背景：某些因子只有在另一个机制开启时才有作用（不是别名，是真实交互）。
# 例如 A 的记忆窗口只有在 A 用自适应策略核（B3=+1）时才影响动作选择；
# a4 拥堵溢价只有在允许 a4（C1=+1）时才进入结算。核验必须在该背景下做。
ACTIVATION_CONTEXT = {
    "B1": {"kernel_a": 1.0},
    "C4": {"a4_on": 1.0},
    "D3": {"obs_confirm": 1.0},
}


def verify_wiring(device, pi_star):
    """--fast 冒烟：逐因子从 -1 拨到 +1，核验专属参数通道真的被读取且产生效应。"""
    _, _, lb, tb, lc, tc, ld, td = suite_factors()
    mats = np.repeat(base_matrices({})[None], 1, 0)
    pi = pi_star[None].contiguous()
    report = {}
    for suite, labels, table in (("suite_b", lb, tb), ("suite_c", lc, tc),
                                 ("suite_d", ld, td)):
        low = factor_to_env_params(
            levels_for(np.full(len(labels), -1, dtype=np.int64), labels, table), labels)
        high = factor_to_env_params(
            levels_for(np.full(len(labels), 1, dtype=np.int64), labels, table), labels)
        for f in labels:
            key = FACTOR_PARAM[f]
            ctx = ACTIVATION_CONTEXT.get(f, {})
            p_lo = {**CALIBRATED, **low, **ctx}
            p_hi = dict(p_lo)
            p_hi[key] = high[key]        # 只拨动该因子，其余锁定在激活背景
            e1 = N8TrajectoryEnv(mats, [p_lo], device=device, L=2048,
                                 seed=MASTER_SEED + 555)
            e2 = N8TrajectoryEnv(mats, [p_hi], device=device, L=2048,
                                 seed=MASTER_SEED + 555)
            attr = "b0" if key == "budget" else key
            v1 = getattr(e1, attr)[0]
            v2 = getattr(e2, attr)[0]
            param_ok = bool(torch.allclose(v1.double(), v2.double()) is False)
            ev1, ev2 = e1.simulate(pi), e2.simulate(pi)
            delta = float((ev1["scores"] - ev2["scores"]).abs().max().item() +
                          (ev1["utilities"] - ev2["utilities"]).abs().max().item())
            dmax = max(abs(ev1["diagnostics"][k] - ev2["diagnostics"][k])
                       for k in ev1["diagnostics"]
                       if isinstance(ev1["diagnostics"][k], float))
            report[f] = {"suite": suite, "param": key, "semantics": FACTOR_SEMANTICS[f],
                         "activation_context": ctx,
                         "low": str(v1.tolist() if hasattr(v1, "tolist") else v1),
                         "high": str(v2.tolist() if hasattr(v2, "tolist") else v2),
                         "param_channel_changed": param_ok,
                         "observable_delta": delta, "diagnostic_delta": dmax,
                         "wired": bool(param_ok and (delta + dmax) > 0)}
    (OUT / "factor_wiring_check.json").write_text(
        json.dumps({"STATUS": "PASS" if all(v["wired"] for v in report.values()) else "FAILED",
                    "factors": report}, ensure_ascii=False, indent=2), encoding="utf-8")
    bad = [k for k, v in report.items() if not v["wired"]]
    print(f"  [wiring] {len(report)-len(bad)}/{len(report)} 因子接线生效"
          + (f"；未生效: {bad}" if bad else ""), flush=True)
    if bad:
        raise G.AcademicGateError("factor_wiring", {"STATUS": "FAILED", "factors": bad})
    return report


def anchor(device):
    print("[Step 2] N=8 锚点 MCCFR 均衡 + 非退化闸门", flush=True)
    mats = dirichlet_batch(base_matrices({}), ENSEMBLES, MASTER_SEED + 7)
    plist = [{**CALIBRATED, "run": 0} for _ in range(ENSEMBLES)]
    env = N8TrajectoryEnv(mats, plist, device=device, L=TRAJECTORIES,
                          seed=MASTER_SEED + 7)
    solver = VectorMCCFR(env, device, TRAJECTORIES, seed=MASTER_SEED + 7,
                         iterations=ANCHOR_ITER, mc_se_max=G.MC_STANDARD_ERROR_MAX,
                         train_trajectories=2048 if FAST_MODE else TRAIN_TRAJECTORIES,
                         regret_discount=REGRET_DISCOUNT)
    res = solver.solve()
    d = solver.eval_ev["diagnostics"]
    metrics = {"u_win": d["u_win"], "u_distract": d["u_distract"],
               "u_stab": d["u_stab"], "u_res": d["u_res"],
               "lock_rate": d["lock_rate"], "disabled_mask": d["mask_rate"]}
    verdict = S.validate_anchor(metrics, raise_on_fail=False)
    health = G.gate_anchor_health(metrics, res.normalized_regret_drop,
                                  res.iterations, raise_on_fail=False)
    payload = {"STATUS": verdict["STATUS"], "device": device,
               "N": S.N, "T": S.T, "K": S.K,
               "engine": "VectorMCCFR (solvers/mccfr_trajectory.py)",
               "trajectories": int(res.trajectories), "iterations": res.iterations,
               "n_infosets_visited": res.n_infosets_visited,
               "infoset_encoding": "bounded sufficient statistic Phi_it",
               "infoset_code_space": env.I,
               "adaptive_players": S.N, "shared_strategy_groups": ["A/R1/R2", "M", "D1..D4"],
               "mc_standard_error": float(res.mc_standard_error),
               "mc_standard_error_detail": res.mc_standard_error_detail,
               "exploitability_estimate": float(res.exploitability_estimate),
               "exploitability_note": "mean max cumulative counterfactual regret (sampled proxy); N=8 轨迹引擎不做树枚举，故不是精确 CFR+ exploitability 证书，不套用 1e-4 断言",
               "normalized_regret_definition": res.diagnostics["normalized_regret_definition"],
               "normalized_regret_trace": res.regret_trace,
               "normalized_regret_drop": res.normalized_regret_drop,
               "normalized_regret_drop_min": G.NORMALIZED_REGRET_DROP_MIN,
               "train_trajectories_per_iteration": res.diagnostics["train_trajectories_per_iteration"],
               "evaluation_trajectories": res.diagnostics["evaluation_trajectories"],
               "stability_health_gate": health,
               "gpu_memory_peak_bytes": int(res.peak_memory_bytes),
               "final_metrics": metrics, "bystander_three_state": {
                   k: d[k] for k in ("n_full_content", "n_contact_only", "n_undiscovered")},
               "A_utility_vector": res.utilities.mean(0)[S.A].double().cpu().numpy().tolist(),
               "gate": verdict,
               "calibrated_parameters": CALIBRATED,
               "d_incentive_calibration_trace": D_INCENTIVE_CALIBRATION}
    (OUT / "baseline_diagnostics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  anchor", verdict["STATUS"], {k: round(v, 4) for k, v in metrics.items()},
          "health", health["STATUS"], "NRdrop", round(res.normalized_regret_drop, 4),
          "MCSE", round(res.mc_standard_error, 6), flush=True)
    if verdict["STATUS"] != "PASS":
        raise G.AcademicGateError("n8_anchor_non_degenerate", payload)
    if health["STATUS"] != "PASS":
        raise G.AcademicGateError("anchor_stability_and_convergence", health)
    # 均衡策略（对系综维取平均，作为 pi* 供样本外泛化）
    pi_star = res.policy.mean(0)          # [G,I,A]
    return payload, pi_star, res


def generalization(pi_star, device, n=50):
    """双档样本外压力测试：局部切空间 / 中度分布偏移。"""
    print("[Step 4] 双档样本外泛化压力测试", flush=True)
    base = base_matrices({})
    baseline = None
    arms = []
    for tier in ("local", "stress"):
        band = G.OOS_LOCAL_BAND if tier == "local" else G.OOS_STRESS_BAND
        conc = G.OOS_LOCAL_CONCENTRATION if tier == "local" else G.OOS_STRESS_CONCENTRATION
        seed = MASTER_SEED + (700001 if tier == "local" else 800001)
        ens, dq, da = C.dirichlet_shift_ensemble(
            base, S.fidelity, band, count=n, seed=seed, concentration=conc,
            preserve_a=(tier == "local"))
        gate = G.gate_oos_band(tier, dq, band, raise_on_fail=False)
        plist = [{**CALIBRATED, "run": 0} for _ in range(len(ens))]
        env = N8TrajectoryEnv(ens, plist, device=device, L=TRAJECTORIES, seed=seed)
        pi = pi_star[None].expand(env.C, -1, -1, -1).contiguous()
        ev = env.simulate(pi)
        u, cfg = ev["utilities"].double().cpu().numpy(), ev["cfg"].cpu().numpy()
        # 基准理论矩阵下的 pi* 前向评估（无扰动）
        if baseline is None:
            b_env = N8TrajectoryEnv(np.repeat(base[None], 1, 0),
                                    [{**CALIBRATED, "run": 0}], device=device,
                                    L=TRAJECTORIES, seed=MASTER_SEED + 999)
            b_ev = b_env.simulate(pi_star[None].expand(1, -1, -1, -1).contiguous())
            baseline = b_ev["utilities"][:, S.A].double().cpu().numpy().mean(0)
        per_env = np.stack([u[cfg == k, S.A].mean(0) for k in range(env.C)])
        ret = np.stack([per_env[:, d] / (abs(baseline[d]) if abs(baseline[d]) > 1e-8 else np.nan)
                        for d in range(4)], 1)
        se = float((u[:, S.A].std(0, ddof=1) / math.sqrt(TRAJECTORIES)).max())
        # Oracle 上界：在每个扰动环境重新跑 MCCFR（同样 65536 轨迹），
        # 与固定 pi* 的前向评估逐环境对比。非精确证书，如实标注。
        oracle_solver = VectorMCCFR(env, device, TRAJECTORIES, seed=seed + 17,
                                    iterations=10 if FAST_MODE else ITER,
                                    mc_se_max=G.MC_STANDARD_ERROR_MAX,
                                    train_trajectories=TRAIN_TRAJECTORIES,
                                    regret_discount=REGRET_DISCOUNT)
        oracle_solver.regrets.zero_()
        orc = oracle_solver.solve()
        ou = oracle_solver.eval_ev["utilities"].double().cpu().numpy()
        ocfg = oracle_solver.eval_ev["cfg"].cpu().numpy()
        oracle_u = np.stack([ou[ocfg == k, S.A].mean(0) for k in range(env.C)])
        adj = np.clip(per_env / np.maximum(np.abs(oracle_u), 1e-9), -2, 2)
        # 判别力诊断：单位 |dev_Q| 引起的效用绝对变化
        sensitivity = float(np.abs(per_env - baseline).mean() / max(float(np.abs(dq).mean()), 1e-9))
        summary = {dv: {"baseline": float(baseline[d]),
                        "oos_mean": float(per_env[:, d].mean()),
                        "oos_std": float(per_env[:, d].std(ddof=1)),
                        "retention_mean": float(np.nanmean(ret[:, d])),
                        "retention_ci95": [float(np.nanmean(ret[:, d]) - 1.96 * np.nanstd(ret[:, d]) / math.sqrt(env.C)),
                                           float(np.nanmean(ret[:, d]) + 1.96 * np.nanstd(ret[:, d]) / math.sqrt(env.C))],
                        "relative_bias_mean": float(np.nanmean(ret[:, d] - 1.0)),
                        "absolute_deviation_mean": float(np.abs(per_env[:, d] - baseline[d]).mean()),
                        "oracle_mean": float(oracle_u[:, d].mean()),
                        "oracle_adjusted_retention": float(adj[:, d].mean())}
                   for d, dv in enumerate(DVS)}
        arms.append({"name": tier, "band": list(band), "concentration": conc,
                     "seed": seed, "n": int(env.C), "dev_Q": dq.tolist(),
                     "dev_A": da.tolist(), "band_gate": gate,
                     "mc_standard_error": se, "summary": summary,
                     "oracle_solver": {"iterations": orc.iterations,
                                       "mc_standard_error": orc.mc_standard_error,
                                       "peak_memory_bytes": orc.peak_memory_bytes},
                     "sensitivity_per_unit_dev_Q": sensitivity,
                     "decay_curves": {dv: G.decay_curve(dq, ret[:, d], adj[:, d])
                                      for d, dv in enumerate(DVS)},
                     "details": [{"ensemble": k, "dev_Q": float(dq[k]),
                                  "dev_A": float(da[k]),
                                  **{dv: float(per_env[k, d]) for d, dv in enumerate(DVS)},
                                  **{f"oracle_{dv}": float(oracle_u[k, d])
                                     for d, dv in enumerate(DVS)}}
                                 for k in range(env.C)]})
        print(f"  [{tier}] dev_Q [{np.abs(dq).min():.5f},{np.abs(dq).max():.5f}] "
              f"gate={gate['STATUS']} MCSE={se:.6f}", flush=True)
        if gate["STATUS"] != "PASS":
            raise G.AcademicGateError("oos_band", gate)
        if se >= G.MC_STANDARD_ERROR_MAX:
            raise G.AcademicGateError("oos_mc_standard_error",
                                     {"STATUS": "FAILED", "mc_standard_error": se})
    md = ["# N=8 双档样本外策略泛化检验（防过拟合证明）", "",
          "理论矩阵下求出的 MCCFR 均衡策略 $\\pi^*$ 不做任何再训练，直接投入"
          "**未见过**的 Dirichlet 分布偏移系综做前向评估；两档 $|\\Delta Q|$ 实带由"
          "`_academic_gates.gate_oos_band` 逐样本断言，越界即 `STATUS: FAILED`。", "",
          "| 档位 | n | 目标 dev_Q 带 | 实测 dev_Q 范围 | 浓度 | MC 标准误 | 判定 |",
          "|:---|---:|:---|:---|---:|---:|:---|"]
    for a in arms:
        d = np.abs(a["dev_Q"])
        md.append(f"| {a['name']} | {a['n']} | {a['band']} | "
                  f"[{d.min():.5f}, {d.max():.5f}] | {a['concentration']:g} | "
                  f"{a['mc_standard_error']:.6f} | {a['band_gate']['STATUS']} |")
    md += ["", "## 4 维效用泛化保持率（全部数值由逐环境评估结果代码生成）", "",
           "| 档位 | 效用维度 | 基准 | 样本外均值±std | 保持率 | 95% CI | 平均相对偏差 | Oracle 均值 | 相对 Oracle |",
           "|:---|:---|---:|---:|---:|:---|---:|---:|---:|"]
    for a in arms:
        for dv in DVS:
            s = a["summary"][dv]
            md.append(f"| {a['name']} | {dv} | {s['baseline']:.6f} | "
                      f"{s['oos_mean']:.6f} ± {s['oos_std']:.6f} | "
                      f"{s['retention_mean']:.4f} | "
                      f"[{s['retention_ci95'][0]:.4f}, {s['retention_ci95'][1]:.4f}] | "
                      f"{s['relative_bias_mean']:+.4f} | {s['oracle_mean']:.6f} | "
                      f"{s['oracle_adjusted_retention']:.4f} |")
    md += ["", "## 性能衰减曲线（按 |dev_Q| 分箱，含 Oracle 上界对比）", ""]
    for a in arms:
        md += [f"### {a['name']}", "",
               "| 箱 | dev_Q 区间 | n | 平均 dev_Q | u_win 保持率 | 相对 Oracle |",
               "|---:|:---|---:|---:|---:|---:|"]
        for b in a["decay_curves"]["u_win"]:
            md.append(f"| {b['bin']} | [{b['dev_Q_range'][0]:.5f}, {b['dev_Q_range'][1]:.5f}] | "
                      f"{b['n']} | {b['mean_abs_dev_Q']:.5f} | {b['mean_retention']:.4f} | "
                      f"{b['mean_oracle_adjusted']:.4f} |")
        md.append("")
    md += ["> 说明：Oracle = 在各扰动环境重新运行 MCCFR 均衡（同样 65536 轨迹）；"
           "MCCFR 非精确树枚举，因此这是**采样 Oracle 上界**，不是精确 CFR+ 证书。",
           "> 判别力声明：下表的偏移是真实 |dev_Q|，但本基准环境的 4 维效用主要由"
           "对称竞争结算、2D 预算与动作选择决定，转移核失真对效用的边际影响很小；"
           f"单位 dev_Q 敏感度分别为 local={arms[0]['sensitivity_per_unit_dev_Q']:.4f}、"
           f"stress={arms[1]['sensitivity_per_unit_dev_Q']:.4f}。"
           "故保持率≈1.0000 **不应**被解读为强泛化证明，它同时反映该效用通道对核失真的低敏感度。", ""]
    (OUT / "generalization_report.md").write_text("\n".join(md), encoding="utf-8")
    report = {"arms": arms, "baseline_theoretical_Q": S.fidelity(base)[0],
              "baseline_theoretical_A": S.fidelity(base)[1],
              "master_seed": MASTER_SEED, "trajectories_per_arm": TRAJECTORIES}
    (OUT / "generalization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return arms


def main(device, fast=False):
    global FAST_MODE, OUT
    FAST_MODE = bool(fast)
    if fast:
        # 冒烟产物隔离，绝不污染全量审计清单
        OUT = ROOT / "reruns" / "megumi_n8_t8" / "_fast_smoke"
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
    manifest = {"global_baseline": S.BASELINE_SPEC, "master_seed": MASTER_SEED,
                "device": device, "trajectories_per_evaluation": TRAJECTORIES,
                "ensembles_per_row": ENSEMBLES, "runs_per_solve": RUNS_PER_SOLVE,
                "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                "runtime_cap_minutes": 60, "STATUS": "RUNNING",
                "engine_and_script_sha256": C.hashes(
                    "experiments/_academic_gates.py", "experiments/_suite_common.py",
                    "solvers/mccfr_trajectory.py", "solvers/batched_cfr.py",
                    "experiments/n8_crosscheck.py", "experiments/n8_trajectory_env.py",
                    "experiments/run_megumi_n8_t8.py", "scenarios/megumi_n8_t8.py",
                    "experiments/run_suite_e_reduction.py",
                    "experiments/run_suite_f_calibration_bias.py"),
                "convergence_contract": {
                    "solver": "Discounted CFR+ with CRN all-action replay",
                    "regret_discount": REGRET_DISCOUNT,
                    "solve_iterations": ITER, "anchor_iterations": ANCHOR_ITER,
                    "train_trajectories_per_iteration": TRAIN_TRAJECTORIES,
                    "evaluation_trajectories": TRAJECTORIES,
                    "replay": "all A counterfactual actions + all T forced_t slots in one iteration",
                    "normalized_regret_definition":
                        "sum(max(R,0)) / cumulative (config,group,infoset,action) visits",
                    "normalized_regret_drop_min": G.NORMALIZED_REGRET_DROP_MIN},
                "factor_semantics": {"mapping": FACTOR_PARAM,
                                     "descriptions": FACTOR_SEMANTICS},
                "calibrated_parameters": {
                    "anchor": CALIBRATED, "budget_tight": BUDGET_TIGHT,
                    "budget_loose": BUDGET_LOOSE, "C_max": C_MAX.tolist(),
                    "C_min": S.C_MIN.tolist(),
                    "criterion1_budget_ratio_tight": float(np.mean(np.array(BUDGET_TIGHT) / C_MAX)),
                    "criterion2_frechet": {}, "criterion3_forgetting": C.calibrate_forget(),
                    "d_incentive_calibration_trace": D_INCENTIVE_CALIBRATION},
                "suites": {}}
    # 准则 2 单元测试（Fréchet 边缘守恒）
    for m in ("lower", "independent", "upper"):
        J = C.frechet_joint(0.55, 0.625, m)
        manifest["calibrated_parameters"]["criterion2_frechet"][m] = C.marginal_check(J, .55, .625)

    # ---- Step 0 前置对拍 -------------------------------------------------
    print("[Step 0] (N=3,T=3,K=3) MCCFR vs Tabular CFR+ 精确对拍", flush=True)
    cc = n8_crosscheck.run_crosscheck(device=device, iterations=200, check_every=25, output=OUT)
    manifest["pre_flight_crosscheck"] = cc

    # ---- Step 1 锚点 -----------------------------------------------------
    anc, pi_star, _ = anchor(device)
    manifest["anchor"] = {"STATUS": anc["STATUS"], "final_metrics": anc["final_metrics"],
                          "mc_standard_error": anc["mc_standard_error"],
                          "stability_health_gate": anc["stability_health_gate"],
                          "normalized_regret_drop": anc["normalized_regret_drop"]}
    manifest["convergence_contract"]["anchor_normalized_regret_trace"] = \
        anc["normalized_regret_trace"]
    if fast:
        manifest["factor_wiring_check"] = verify_wiring(device, pi_star)

    labels_a, table_a, labels_b, table_b, labels_c, table_c, labels_d, table_d = suite_factors()
    specs = [("suite_a", labels_a, table_a, 100000, ("X1*X10", "X2*X13", "X1*X2")),
             ("suite_b", labels_b, table_b, 200000, ("B1*B3", "B2*B3", "B1*B2")),
             ("suite_c", labels_c, table_c, 300000, ("C1*C3", "C3*C5")),
             ("suite_d", labels_d, table_d, 400000, ("D2*D3", "D1*D4"))]
    drops_by_suite = {}
    for name, labels, table, off, inters in specs:
        print(f"[Suite] {name}: {len(labels)} 因子", flush=True)
        rows, infos, X = make_rows_for_suite(name, labels, table, device,
                                             ITER if not fast else 4, off)
        C.write_rows(OUT / f"{name}_results.csv", rows)
        if name == "suite_a":
            # 与既有交付命名保持兼容：L32 主实验原始结果 + ANOVA 报告
            C.write_rows(OUT / "l32_ensemble_results.csv", rows)
        alias = C.alias_check(X, labels)
        alias_gate = G.gate_alias(alias, raise_on_fail=False)
        title = {"suite_a": "Suite A (Resolution IV 去混杂 L32) ANOVA",
                 "suite_b": "Suite B 认知记忆与策略核 ANOVA",
                 "suite_c": "Suite C 多维资源与复合行动 ANOVA",
                 "suite_d": "Suite D 联合可见度 Copula ANOVA"}[name]
        md = C.anova_md(title, OUT / f"{name}_results.csv", DVS, labels, inters,
                        notes=(f"设计矩阵 Resolution 判定={alias_gate['STATUS']}，"
                               f"max|内积|={alias['max_abs']}；"
                               f"每行 {ENSEMBLES} 组 Dirichlet 系综，"
                               f"单次评估 {TRAJECTORIES} 条轨迹。",))
        (OUT / f"{name}_anova.md").write_text(md, encoding="utf-8")
        if name == "suite_a":
            (OUT / "anova_report.md").write_text(md, encoding="utf-8")
        sm = {"STATUS": "PASS", "design_matrix_X": C.walsh_columns(X),
              "alias_check": alias, "alias_gate": alias_gate,
              "n_rows": int(X.shape[0]), "n_csv_rows": len(rows),
              "per_batch": infos,
              "max_mc_standard_error": max(i["mc_standard_error"] for i in infos),
              "max_exploitability_estimate": max(i["exploitability_estimate"] for i in infos),
              "max_batch_gpu_peak_bytes": max(i["peak_memory_bytes"] for i in infos),
              "factors": labels, "factor_levels": {k: [str(v) for v in val]
                                                    for k, val in table.items()},
              "interactions": list(inters), "iterations": ITER if not fast else 4,
              "trajectories": TRAJECTORIES, "ensembles": ENSEMBLES, "device": device,
              "factor_param_mapping": {f: FACTOR_PARAM[f] for f in labels},
              "factor_semantics": {f: FACTOR_SEMANTICS.get(f, "理论生成器参数")
                                   for f in labels},
              "train_trajectories_per_iteration": TRAIN_TRAJECTORIES,
              "min_normalized_regret_drop": min(i["normalized_regret_drop"] for i in infos)}
        C.write_manifest(name, sm, path=OUT / f"{name}_audit_manifest.json",
                         scripts=("solvers/mccfr_trajectory.py",
                                  "experiments/n8_trajectory_env.py",
                                  "experiments/run_megumi_n8_t8.py"))
        manifest["suites"][name] = {"STATUS": "PASS", "alias": alias_gate,
                                   "alias_inner_products": alias["inner_products"],
                                   "max_mc_standard_error": sm["max_mc_standard_error"],
                                   "max_exploitability_estimate": sm["max_exploitability_estimate"],
                                   "max_batch_gpu_peak_bytes": sm["max_batch_gpu_peak_bytes"],
                                   "n_rows": int(X.shape[0]), "n_csv_rows": len(rows),
                                   "per_batch": infos,
                                   "design_matrix_X": C.walsh_columns(X)}
        print(f"  {name}: {len(rows)} 行 CSV，alias={alias_gate['STATUS']}，"
              f"maxMCSE={sm['max_mc_standard_error']:.6f}", flush=True)
        if alias_gate["STATUS"] != "PASS":
            raise G.AcademicGateError(f"{name}_resolution", alias)
        if sm["max_mc_standard_error"] >= G.MC_STANDARD_ERROR_MAX:
            raise G.AcademicGateError(f"{name}_mcse",
                                     {"STATUS": "FAILED",
                                      "max_mc_standard_error": sm["max_mc_standard_error"]})
        # 收敛闸门：每个 solve 的归一化平均正遗憾须较第 1 轮下降 >= 85%
        drops_by_suite[name] = sm["min_normalized_regret_drop"]
        if not fast and sm["min_normalized_regret_drop"] < G.NORMALIZED_REGRET_DROP_MIN:
            raise G.AcademicGateError(f"{name}_normalized_regret_convergence",
                                     {"STATUS": "FAILED",
                                      "min_drop": sm["min_normalized_regret_drop"],
                                      "required": G.NORMALIZED_REGRET_DROP_MIN})
    manifest["convergence_contract"]["per_suite_min_drop"] = drops_by_suite

    # ---- Suite E / F（第二阶段实证闭环） ----------------------------------
    from experiments import run_suite_e_reduction as E
    from experiments import run_suite_f_calibration_bias as F
    print("[Suite E] 约简边界与规模外推", flush=True)
    e_res = E.run(device=device, fast=fast, out_dir=OUT)
    manifest["suites"]["suite_e"] = {"STATUS": e_res["STATUS"],
                                     "report": "suite_e_reduction.md",
                                     **{k: v for k, v in e_res.items()
                                        if k not in ("rows", "pareto")}}
    print("[Suite F] 参数校准偏差压力测试", flush=True)
    f_res = F.run(device=device, fast=fast, pi_star=pi_star, out_dir=OUT)
    manifest["suites"]["suite_f"] = {"STATUS": f_res["STATUS"],
                                     "report": "suite_f_calibration_bias.md",
                                     **{k: v for k, v in f_res.items() if k != "rows"}}

    # ---- 双档样本外泛化 ---------------------------------------------------
    arms = generalization(pi_star, device)
    manifest["generalization"] = [{"arm": a["name"], "STATUS": a["band_gate"]["STATUS"],
                                   "dev_Q_range": [float(np.abs(a["dev_Q"]).min()),
                                                   float(np.abs(a["dev_Q"]).max())],
                                   "mc_standard_error": a["mc_standard_error"]}
                                  for a in arms]

    manifest["gpu_memory_peak_bytes"] = int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0
    manifest["total_runtime_s"] = float(time.time() - started)
    manifest["STATUS"] = "PASS" if manifest["total_runtime_s"] <= 3600 else "FAILED"
    manifest["runtime_cap_check"] = {"cap_s": 3600, "used_s": manifest["total_runtime_s"]}
    (OUT / "audit_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] STATUS={manifest['STATUS']} "
          f"runtime={manifest['total_runtime_s']:.1f}s "
          f"GPU peak={manifest['gpu_memory_peak_bytes']/1e9:.2f}GB", flush=True)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fast", action="store_true", help="仅用于代码检查的小迭代冒烟")
    args = ap.parse_args()
    main(args.device, fast=args.fast)
