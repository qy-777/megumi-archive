# N=8 / T=8 / K=4 升级：改造与校准清单（含 4 项学术严谨性修正）

> 本文件由 `experiments/write_n8_checklist.py` 从 `experiments/_academic_gates.py` 常量、`scenarios/megumi_n8_t8.py` 规格与 `academic_fixes_verification.json` 直接生成。

## 0. 当前状态

- N=4 legacy 四步闭环 + Suite A–D 已在 GPU 完成；本轮 4 项修正已落地并对 N=4 审计脚本重跑验证，验证结果见 `academic_fixes_verification.json`。
- **尚未启动 N=8 大规模实验**：按「确认后随前置对拍一起执行」要求停在确认闸门。

## 1. 规模与求解底座差距

- 目标规模：N=8，T=8，K=4；有序对 56，三层转移矩阵 168 张（legacy 为 N=4,T=4,K=3 / 36 张）。
- 现有 `compile_tree` 全树枚举 + tabular 精确 CFR+ 无法承载该叉积；需新增向量化轨迹引擎与同类角色策略共享 MCCFR（全员自适应，禁止固定木桩）。
- 单 Batch 轨迹数 ≥ 65536，MC 标准误 < 0.002；显存不足须显式 `STATUS: FAILED`，不得降维或降策略。
- 前置对拍闸门：在 (N=3,T=3,K=3) 对拍新 MCCFR 与旧 tabular CFR+，均衡策略与多维效用最大绝对误差 < 0.001，写入 `audit_manifest.json` 后方可放行。

## 2. 四项学术修正（须在 N=8 启动前生效）

| # | 硬约束 | 落地位置 | 数值 | 验证 |
|:--|:---|:---|:---|:---|
| 1 | 竞争均衡非退化 | `megumi_n8_t8.py` 对称表 + `G.gate_anchor_non_degenerate` | u_win∈[0.3, 0.7] | 天花板检查 FAILED（正确拒绝） |
| 2 | 消除严格劣策略 | `megumi_n8_t8.py` D 回血/保底/无视惩罚 + 同一闸门 | u_distract∈[0.15, 0.55] | 地板检查 FAILED；非劣性 True |
| 3 | ANOVA 实用显著性熔断 | `_suite_common.anova_md` / `run_megumi_l32.step3` | SS_total<1e-06；\|效应\|<1e-04 | suite_a_anova_dealiased.md: 抑制 1 项, suite_b_anova.md: 抑制 2 项, suite_c_anova.md: 抑制 22 项, suite_d_anova.md: 抑制 16 项 |
| 4 | 双档样本外压力测试 | `_suite_common.dirichlet_shift_ensemble` + `step4` | 局部 [0.005, 0.02]；Stress [0.03, 0.08] | anchor__local PASS, anchor__stress PASS, L02_orthogonal_corner__local PASS, L02_orthogonal_corner__stress PASS |

## 3. 六项机制默认开启

M1_joint_interference=True, M2_dynamic_2d_budget=True, M3_heavy_tail_markov=True, M4_hysteresis=True, M5_three_state_metadata=True, M6_nonlinear_fuse=True

## 4. 校准闸门（不达标即 `STATUS: FAILED`，不改阈值、不降维）

- 掩码绑定率 [0.25, 0.7]；历史锁死触发率 [0.25, 0.75]；Exploitability < 1e-04。
- MC 标准误 < 0.002；对拍误差 < 1e-03；设计矩阵 Resolution IV/V 内积=0。
- 全局种子 20261215；代码 SHA-256、设计矩阵、内积矩阵、落地参数、逐批 Exploitability、GPU 显存峰值与耗时全部入 `audit_manifest.json`。

## 5. 待确认的三项决策（沿用上一轮清单）

1. 引擎边界：是否允许**新增** `solvers/mccfr_trajectory.py`（不改动任何 core/、solvers/ 现有文件）。
2. 旧 N=4 结果是否保留为 legacy 对照（当前 `baseline_diagnostics.json` 已如实标注 `legacy_n4_academic_gate=FAILED`）。
3. 轨迹数/批次数与允许的总算力预算。

## 6. 执行顺序（确认后）

代码与闸门复核 → (N=3,T=3,K=3) 前置对拍写入 manifest → 锚点非退化闸门 (u_win/u_distract/mask/lock) → 六机制默认基准校准 → N=8 大规模 Batch 实验 → ANOVA/泛化报告由 CSV 代码生成。
