"""Suite F：论文第 3.3 节「参数校准/识别偏差」压力测试。

固定 N=8,T=8,K=4 **真实环境**，用 2^4 全因子正交扰动建模者的四类观测缺陷：
  F1 遗漏未发现分母 -> 高估可见度 p_hat
  F2 缺失中间层标注 -> 误归因（层级正确率错配 + 定向偏斜）
  F3 忽略 xi_t 相关性 -> 用独立乘积期望替代联合期望
  F4 有限样本噪声     -> 低浓度 Dirichlet 有限样本估计矩阵

每个正交行在**有偏模型**下求 MCCFR 均衡策略 pi_hat（全员自适应、同类共享），
再把 pi_hat 直接投入**真实环境**评估，测算相对真实均衡 pi* 的期望效用损失。
所有报告数值由 CSV / 评估结果代码生成。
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
from experiments.n8_trajectory_env import N8TrajectoryEnv
from scenarios import megumi_n8_t8 as S
from solvers.mccfr_trajectory import VectorMCCFR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reruns" / "megumi_n8_t8"
FACTORS = ("F1", "F2", "F3", "F4")
DVS = S.DVS
F_ITER = 60
TRAIN_L = 2048

FACTOR_SEMANTICS = {
    "F1": "遗漏未发现分母 -> p_hat 高估 35%（可见度分母偏倚）",
    "F2": "缺失中间层标注 -> 三层正确率错配 alpha=(0.6,0.2,0.2) + 定向偏斜 0.4 + D 通道误归因",
    "F3": "忽略 xi_t 相关性 -> 关闭马尔可夫持续性并令 rho_vis=0，用乘积期望替代联合期望",
    "F4": "有限样本噪声 -> 浓度 6.0 的 Dirichlet 有限样本矩阵估计（真实 45.0）",
}


def biased_config(x, row_id):
    """返回一个正交行的有偏建模参数与有偏理论矩阵。"""
    from experiments import run_megumi_n8_t8 as R
    lv = dict(zip(FACTORS, [int(v) for v in x]))
    p = dict(R.CALIBRATED)
    p["run"] = 0
    alpha = tuple(R.CALIBRATED["alpha"])
    skew, hetero = 0.0, False
    if lv["F1"] > 0:
        for k in ("p1", "p2", "p3"):
            p[k] = min(0.95, p[k] * 1.35)
    if lv["F2"] > 0:
        alpha, skew, hetero = (0.6, 0.2, 0.2), 0.4, True
        p["skew"] = 0.4
    if lv["F3"] > 0:
        p["shock_persist"] = 0.0
        p["rho_vis"] = 0.0
    mats = S.theory_matrices(Q=float(R.CALIBRATED["Q"]), skew=skew, alpha=alpha,
                             delta_heterogeneity=hetero, M_src=0.0)
    if lv["F4"] > 0:
        # 有限样本噪声：低浓度 Dirichlet 抽 1 个样本，保持结构零与行和
        mats = R.dirichlet_batch(mats, 1, G.MASTER_SEED + 913001 + 1013 * row_id,
                                 concentration=6.0)[0]
    return p, mats


def run(device="cuda", fast=False, pi_star=None, out_dir=None):
    global OUT
    if out_dir:
        OUT = Path(out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    from experiments import run_megumi_n8_t8 as R
    t0 = time.time()
    X = C.l16_full_factorial(len(FACTORS))
    n = len(X)
    ps, mats = [], []
    for r, x in enumerate(X):
        p, m = biased_config(x, r)
        ps.append(p); mats.append(m)
    mats = np.stack(mats)
    biased_env = N8TrajectoryEnv(mats, ps, device=device, L=G.MIN_TRAJECTORIES,
                                 seed=G.MASTER_SEED + 913001)
    solver = VectorMCCFR(biased_env, device, G.MIN_TRAJECTORIES,
                         seed=G.MASTER_SEED + 913001,
                         iterations=6 if fast else F_ITER,
                         train_trajectories=TRAIN_L,
                         mc_se_max=G.MC_STANDARD_ERROR_MAX,
                         regret_discount=0.90)
    res = solver.solve()
    pi_hat = res.policy                        # [n,G,I,A]
    # --- 真实环境（同一理论矩阵、同一锚点参数） -----------------------------
    base = R.base_matrices({})
    true_mats = np.repeat(base[None], n, 0)
    true_env = N8TrajectoryEnv(true_mats, [{**R.CALIBRATED, "run": 0} for _ in range(n)],
                               device=device, L=G.MIN_TRAJECTORIES,
                               seed=G.MASTER_SEED + 913002)
    if pi_star is None:
        pi_star = pi_hat.mean(0)
    pi_true = pi_star[None].expand(n, -1, -1, -1).contiguous()
    ev_h = true_env.simulate(pi_hat)
    ev_s = true_env.simulate(pi_true)
    cfg = ev_h["cfg"].cpu().numpy()
    sh = ev_h["scores"][:, S.A].double().cpu().numpy()
    ss = ev_s["scores"][:, S.A].double().cpu().numpy()
    uh = ev_h["utilities"][:, S.A].double().cpu().numpy()
    us = ev_s["utilities"][:, S.A].double().cpu().numpy()
    rows = []
    for k in range(n):
        sel = cfg == k
        loss = float(ss[sel].mean() - sh[sel].mean())
        se = float(sh[sel].std(ddof=1) / math.sqrt(max(int(sel.sum()), 2)))
        row = {"row": k, "utility_loss": loss, "mc_standard_error": se,
               "score_hat": float(sh[sel].mean()), "score_star": float(ss[sel].mean())}
        for d, dv in enumerate(DVS):
            row[f"{dv}_hat"] = float(uh[sel, d].mean())
            row[f"{dv}_star"] = float(us[sel, d].mean())
            row[f"delta_{dv}"] = float(uh[sel, d].mean() - us[sel, d].mean())
        for f, v in zip(FACTORS, X[k]):
            row[f] = int(v)
        rows.append(row)
    C.write_rows(OUT / "suite_f_results.csv", rows)
    stat = C.anova_from_csv(OUT / "suite_f_results.csv", "utility_loss", FACTORS)
    effects = {f: float(np.mean([r["utility_loss"] for r in rows if r[f] > 0]) -
                        np.mean([r["utility_loss"] for r in rows if r[f] < 0]))
               for f in FACTORS}
    worst = max(rows, key=lambda r: r["utility_loss"])
    best = min(rows, key=lambda r: r["utility_loss"])
    se_max = max(r["mc_standard_error"] for r in rows)
    md = ["# Suite F 第 3.3 节参数校准偏差压力测试", "",
          f"数据源：`suite_f_results.csv`（{n} 个正交行 = $2^4$ 全因子；全部数值由代码从该 CSV / "
          "真实环境评估结果直接计算）。", "",
          "## 实验设置", "",
          "- 真实环境固定 $N=8,T=8,K=4$，六项机制默认开启，全员自适应策略（同类共享策略表）。",
          f"- 有偏模型下用 MCCFR 求 $\\hat\\pi$（{solver.iterations} 轮，训练 CRN 子批 "
          f"{TRAIN_L} 条），不做任何再训练直接投入真实环境；"
          f"真实环境评估 {int(G.MIN_TRAJECTORIES)} 条轨迹。",
          "- 损失定义：$\\mathcal{L}=\\bar u_{\\text{scalar}}(\\pi^*)-\\bar u_{\\text{scalar}}(\\hat\\pi)$，"
          "即真实环境标量化期望效用之差；4 维效用偏差逐维同表报告。", "",
          "| 因子 | 建模缺陷（+1 水平） |",
          "|:---|:---|"]
    for f in FACTORS:
        md.append(f"| {f} | {FACTOR_SEMANTICS[f]} |")
    md += ["", "## 主效应（高估/误设水平的额外效用损失）", "",
           "| 因子 | 主效应 ΔL | eta² | F | p | 判定 |",
           "|:---|---:|---:|---:|---:|:---|"]
    mm = {m["factor"]: m for m in stat["main"]}
    for f in FACTORS:
        m = mm[f]
        md.append(f"| {f} | {effects[f]:+.6f} | {m['eta2']:.5f} | "
                  f"{G.fmt(m['F'], '.3f')} | {G.fmt(m['p'], '.3g')} | {m['flag']} |")
    md += ["", f"整体均值损失={float(np.mean([r['utility_loss'] for r in rows])):.6f}，"
           f"最大损失行={worst['row']}（{worst['utility_loss']:+.6f}，"
           f"F={[worst[f] for f in FACTORS]}），"
           f"最小损失行={best['row']}（{best['utility_loss']:+.6f}）。",
           f"评估 MC 标准误最大={se_max:.6f}（闸门上限 {G.MC_STANDARD_ERROR_MAX}）。", "",
           "## 16 行明细（真实环境 4 维效用偏差）", "",
           "| 行 | F1 | F2 | F3 | F4 | L | Δu_win | Δu_res | Δu_stab | Δu_distract |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['row']} | " + " | ".join(str(r[f]) for f in FACTORS) +
                  f" | {r['utility_loss']:+.6f} | " +
                  " | ".join(f"{r['delta_' + dv]:+.5f}" for dv in DVS) + " |")
    md += ["", "## 诚实性声明", "",
           "> 本表测的是**建模者观测缺陷 -> 策略投入真实环境的期望效用损失**，"
           "不是参数估计量的偏差/MSE，也不是识别性证明；论文第 3.3 节关于"
           "「仅有终局记录无法唯一分解三层矩阵」的识别限制依然成立，"
           "有限样本中结果接近不能替代分布等价或唯一识别的证明。",
           "> 有偏模型的 MCCFR 是采样求解，$\\pi^*$ 亦为采样均衡代理，"
           "因此损失包含 Monte-Carlo 噪声；MC 标准误已逐行报告。", ""]
    (OUT / "suite_f_calibration_bias.md").write_text("\n".join(md), encoding="utf-8")
    payload = {"STATUS": "PASS" if se_max < G.MC_STANDARD_ERROR_MAX else "FAILED",
               "suite": "suite_f_calibration_bias", "device": device,
               "design": "2^4 full factorial", "n_rows": n,
               "iterations": solver.iterations, "trajectories": int(G.MIN_TRAJECTORIES),
               "train_trajectories": TRAIN_L, "master_seed": G.MASTER_SEED,
               "factors": list(FACTORS), "factor_semantics": FACTOR_SEMANTICS,
               "main_effects": effects,
               "mean_utility_loss": float(np.mean([r["utility_loss"] for r in rows])),
               "max_utility_loss": float(worst["utility_loss"]),
               "worst_row": int(worst["row"]),
               "max_mc_standard_error": se_max,
               "anova": stat, "runtime_s": float(time.time() - t0),
               "gpu_peak_bytes": int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0}
    C.write_manifest("suite_f", payload, path=OUT / "suite_f_audit_manifest.json",
                     scripts=("solvers/mccfr_trajectory.py",
                              "experiments/n8_trajectory_env.py",
                              "experiments/run_suite_f_calibration_bias.py"))
    (OUT / "suite_f_details.json").write_text(
        json.dumps({"rows": rows, "anova": stat, "semantics": FACTOR_SEMANTICS},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [suite_f] STATUS={payload['STATUS']} mean_loss={payload['mean_utility_loss']:.6f} "
          f"maxSE={se_max:.6f} t={payload['runtime_s']:.1f}s", flush=True)
    return {"STATUS": payload["STATUS"], "n_rows": n, "iterations": solver.iterations,
            "mean_utility_loss": payload["mean_utility_loss"],
            "max_utility_loss": payload["max_utility_loss"],
            "max_mc_standard_error": se_max, "main_effects": effects,
            "runtime_s": payload["runtime_s"], "rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    run(a.device, fast=a.fast)
