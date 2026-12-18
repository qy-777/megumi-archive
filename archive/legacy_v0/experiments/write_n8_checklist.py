"""由代码常量与验证结果生成 N=8 改造与校准清单（数值不人工抄录）。"""
import json

import experiments._suite_common as C
from experiments import _academic_gates as G
from scenarios import megumi_n8_t8 as S8


def main():
    v = json.loads((C.OUT / "academic_fixes_verification.json").read_text(encoding="utf-8"))
    a = G.ALL_CONSTRAINTS
    spec = S8.BASELINE_SPEC
    lines = [
        "# N=8 / T=8 / K=4 升级：改造与校准清单（含 4 项学术严谨性修正）", "",
        "> 本文件由 `experiments/write_n8_checklist.py` 从 `experiments/_academic_gates.py` 常量、"
        "`scenarios/megumi_n8_t8.py` 规格与 `academic_fixes_verification.json` 直接生成。", "",
        "## 0. 当前状态", "",
        "- N=4 legacy 四步闭环 + Suite A–D 已在 GPU 完成；"
        "本轮 4 项修正已落地并对 N=4 审计脚本重跑验证，验证结果见 "
        "`academic_fixes_verification.json`。",
        "- **尚未启动 N=8 大规模实验**：按「确认后随前置对拍一起执行」要求停在确认闸门。", "",
        "## 1. 规模与求解底座差距", "",
        f"- 目标规模：N={spec['N']}，T={spec['T']}，K={spec['K']}；"
        f"有序对 {spec['ordered_pairs']}，三层转移矩阵 {spec['n_transition_matrices']} 张"
        f"（legacy 为 N=4,T=4,K=3 / 36 张）。",
        "- 现有 `compile_tree` 全树枚举 + tabular 精确 CFR+ 无法承载该叉积；"
        "需新增向量化轨迹引擎与同类角色策略共享 MCCFR（全员自适应，禁止固定木桩）。",
        f"- 单 Batch 轨迹数 ≥ {a['min_trajectories']}，MC 标准误 < {a['mc_standard_error_max']}；"
        "显存不足须显式 `STATUS: FAILED`，不得降维或降策略。",
        f"- 前置对拍闸门：在 (N=3,T=3,K=3) 对拍新 MCCFR 与旧 tabular CFR+，"
        f"均衡策略与多维效用最大绝对误差 < {a['crosscheck_max_error']}，"
        "写入 `audit_manifest.json` 后方可放行。", "",
        "## 2. 四项学术修正（须在 N=8 启动前生效）", "",
        "| # | 硬约束 | 落地位置 | 数值 | 验证 |",
        "|:--|:---|:---|:---|:---|",
        f"| 1 | 竞争均衡非退化 | `megumi_n8_t8.py` 对称表 + `G.gate_anchor_non_degenerate` | "
        f"u_win∈{a['fix1_u_win_band']} | 天花板检查 "
        f"{v['n8_self_check']['gate_rejects_u_win_ceiling']}（正确拒绝） |",
        f"| 2 | 消除严格劣策略 | `megumi_n8_t8.py` D 回血/保底/无视惩罚 + 同一闸门 | "
        f"u_distract∈{a['fix2_u_distract_band']} | 地板检查 "
        f"{v['n8_self_check']['gate_rejects_u_distract_floor']}；"
        f"非劣性 {v['n8_self_check']['d_response_non_dominated']} |",
        f"| 3 | ANOVA 实用显著性熔断 | `_suite_common.anova_md` / `run_megumi_l32.step3` | "
        f"SS_total<{a['fix3_ss_total_min']:.0e}；\\|效应\\|<{a['fix3_effect_min']:.0e} | "
        + ", ".join(f"{s['suite']}: 抑制 {s['suppressed_F_p']} 项"
                    for s in v['suite_anova_fuse']) + " |",
        f"| 4 | 双档样本外压力测试 | `_suite_common.dirichlet_shift_ensemble` + `step4` | "
        f"局部 {a['fix4_oos_local_band']}；Stress {a['fix4_oos_stress_band']} | "
        + ", ".join(f"{x['name']} {x['gate']}" for x in
                    v['generalization_two_tier']['arms']) + " |",
        "", "## 3. 六项机制默认开启", "",
        ", ".join(f"{k}={val}" for k, val in spec["mechanisms_enabled"].items()), "",
        "## 4. 校准闸门（不达标即 `STATUS: FAILED`，不改阈值、不降维）", "",
        f"- 掩码绑定率 {a['mask_band']}；历史锁死触发率 {a['lock_band']}；"
        f"Exploitability < {a['exploitability_max']:.0e}。",
        f"- MC 标准误 < {a['mc_standard_error_max']}；对拍误差 < {a['crosscheck_max_error']:.0e}；"
        "设计矩阵 Resolution IV/V 内积=0。",
        f"- 全局种子 {a['master_seed']}；代码 SHA-256、设计矩阵、内积矩阵、落地参数、"
        "逐批 Exploitability、GPU 显存峰值与耗时全部入 `audit_manifest.json`。", "",
        "## 5. 待确认的三项决策（沿用上一轮清单）", "",
        "1. 引擎边界：是否允许**新增** `solvers/mccfr_trajectory.py`（不改动任何 core/、solvers/ 现有文件）。",
        "2. 旧 N=4 结果是否保留为 legacy 对照（当前 `baseline_diagnostics.json` 已如实标注 "
        "`legacy_n4_academic_gate=FAILED`）。",
        "3. 轨迹数/批次数与允许的总算力预算。", "",
        "## 6. 执行顺序（确认后）", "",
        "代码与闸门复核 → (N=3,T=3,K=3) 前置对拍写入 manifest → 锚点非退化闸门 "
        "(u_win/u_distract/mask/lock) → 六机制默认基准校准 → N=8 大规模 Batch 实验 "
        "→ ANOVA/泛化报告由 CSV 代码生成。", "",
    ]
    out = C.OUT / "n8_upgrade_checklist.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
