"""MEGUMI 全局默认基准场景：N=8, T=8, K=4（学术严谨性修正版）。

本插件定义场景参数、动作、行为、终局规则与健康闸门。

四项学术硬约束（与 experiments/_academic_gates.py 单点定义严格一致）
------------------------------------------------------------------
1. 竞争均衡非退化：A 与 R_1/R_2 在预算、成本、信号产出、平局结算上严格对称；
   锚点均衡 u_win ∈ [0.30, 0.70]，越界 STATUS: FAILED。
2. 消除严格劣策略：响应 D 有确定性资源回血 + 保底收益，完全无视 D 触发
   群体情绪惩罚；锚点均衡 u_distract ∈ [0.15, 0.55]（不再靠启发式凑数）。
3. ANOVA 实用显著性熔断：SS_total<1e-6 / |效应|<1e-4 => DEGENERATE/NEGLIGIBLE，
   F/p 不输出数值（由 _suite_common.anova_md / run_megumi_l32.step3 统一执行）。
4. 双档样本外压力测试：局部 |dev_Q|∈[0.005,0.02]（ΔA 锁 ±0.02），
   Stress |dev_Q|∈[0.03,0.08]；由 _suite_common.dirichlet_shift_ensemble
   + G.gate_oos_band 逐样本断言（由 run_megumi_l32.step4 执行）。

六项核心机制（默认全开，不做消融式临时开启）
-------------------------------------------
M1 联合行动即时干扰   M2 2D 动态资源结算（含原生 a4）
M3 三档重尾 + 马尔可夫持续扰动                 M4 非对称滞后（影响 p 与 A）
M5 三态旁观元数据观测                         M6 非线性效用熔断
"""
from dataclasses import dataclass, field

import numpy as np

import torch
from core.scenario_spec import AgentGroup, DirectedEdge, ResourceSpec
from core.trajectory_engine import (
    VisibilityCopula, hysteresis, interference, shock_transition, fuse_penalty,
)

from experiments import _academic_gates as G

# --------------------------------------------------------------------------
# 0. 规模、角色、行动
# --------------------------------------------------------------------------
N, T, K = 8, 8, 4
A, M = 0, 1
R = (2, 3)                    # 2 名同类竞争者
D = (4, 5, 6, 7)             # 4 名同类混淆/旁观者
SUITORS = (A,) + R            # 3 名同类求偶者，策略共享、严格对称
BYSTANDERS = D
PAIRS = [(i, j) for i in range(N) for j in range(N) if i != j]   # 56 ordered pairs
N_MATRICES = len(PAIRS) * 3                                       # 168 张三层矩阵

# 5 个行动：a0 维持 / a1 深耕 M / a2 广播 / a3 响应 D / a4 复合双线(a1+a3)
ACTION_LABELS = ("a0", "a1", "a2", "a3", "a4")
N_ACTIONS = len(ACTION_LABELS)
A_IDX_RESPOND_D, A_IDX_COMPOSITE = 3, 4

# 2D 异质不可替代资源 (time, energy)：列线性无关（a1 偏精力，a3 偏时间，a4 兼顾）
COST2 = np.array([[1.0, 1.0],     # a0
                  [1.0, 2.0],     # a1 偏精力
                  [2.0, 2.0],     # a2 广播
                  [2.0, 0.5],     # a3 偏时间
                  [2.4, 3.0]],    # a4 复合（未含 C3 拥堵溢价）
                  dtype=float)
C_MAX = COST2.max(0) * T          # 逐维最高总消耗
C_MIN = COST2.min(0) * T

# 修正 1：A 与 R_k 共享同一张成本表、产出表、预算表与平局结算律（严格对称）
SUITOR_COST = {r: COST2.copy() for r in SUITORS}
SUITOR_OUTPUT_TO_M = np.array([1.0, 2.0, 2.0, 0.0, 2.0])   # V_{i,M}(a)
SUITOR_OUTPUT_TO_R = np.array([0.0, 1.0, 2.0, 0.0, 1.0])
SUITOR_OUTPUT_TO_D = np.array([0.0, 0.0, 2.0, 2.0, 2.0])
BUDGET0_2D = np.array([14.0, 14.0])                        # 全员相同（含 R_k）
TIE_SETTLEMENT = "equal_share_no_protagonist_bonus"        # 平局按参与者等分，无 A 偏向
M_INCLINATION_PRIOR = np.ones(len(SUITORS)) / len(SUITORS) # 无先验优势

# 修正 2：D 的真实博弈经济激励（使响应 D 与深耕 M 构成帕累托权衡）
D_RESPONSE_RECOVERY = np.array([0.0, 1.2])   # 确定性精力回血
D_RESPONSE_FLOOR = 0.35                      # 确定性短期保底收益（进入 u_res/u_stab 通道）
IGNORE_D_PENALTY = np.array([0.0, 0.9])      # 全期无视 D 的群体情绪惩罚（额外精力扣减）
D_SWITCH_PREMIUM = 0.275                     # a4 多线切换拥堵溢价 27.5%（C3 +1 水平）
FUSE_STABILITY_THRESHOLD = 0.45              # M6：稳定度熔断阈值
FUSE_PENALTY = 0.6                           # M6：非线性惩罚强度

# CFR+ 标量化权重（4 维效用向量保留完整输出）
WEIGHTS = np.array([1.0, 0.3, 0.2, -0.1])
DVS = ("u_win", "u_res", "u_stab", "u_distract")


# --------------------------------------------------------------------------
# 1. 六项核心机制（默认开启，纯配置层函数，不触碰引擎）
# --------------------------------------------------------------------------
def m1_joint_interference(p_am, actions, shock=0.0):
    """M1：当期多方同时高声量（a2）即时压低 p_AM 并抬高传播层噪声。"""
    n_broadcast = sum(1 for r in SUITORS if int(actions[r]) == 2)
    crowd = min(n_broadcast / max(len(SUITORS) - 1, 1), 1.0)
    p_eff = float(np.clip(p_am * (1.0 - 0.35 * crowd) - 0.05 * shock, 0.0, 1.0))
    base_noise = float(0.10 * crowd + 0.03 * abs(shock))
    return {"p_am_effective": p_eff, "M_base_noise_inflation": base_noise,
            "n_broadcast": n_broadcast, "enabled": True}


def m2_settle_budget(b, action, *, respond_d=False, full_ignore_d=False,
                     conflict=False, low_intensity=False, premium=0.0):
    """M2：2D 逐维动态结算；低强度恢复精力、冲突/冷暴力/无视 D 额外扣减。"""
    cost = COST2[int(action)].copy()
    if int(action) == A_IDX_COMPOSITE:
        cost *= (1.0 + premium)
    gain = np.zeros(2)
    if respond_d:
        gain += D_RESPONSE_RECOVERY          # 确定性回血 -> a3/a4 非严格劣
    if low_intensity:
        gain += np.array([0.0, 0.4])
    loss = np.zeros(2)
    if full_ignore_d:
        loss += IGNORE_D_PENALTY
    if conflict:
        loss += np.array([0.5, 0.5])
    return np.clip(np.asarray(b, float) - cost + gain - loss, 0.0, None)


def m3_heavy_tail_shock(rng, state=0, persist=0.45):
    """M3：三档重尾（平稳 .70 / 中度 .20 / 极端 .10）+ 马尔可夫跨期持续。"""
    trans = np.array([[0.80, 0.15, 0.05],
                      [0.60, 0.25, 0.15],
                      [0.30, 0.25, 0.45]])
    nxt = int(rng.choice(3, p=trans[state])) if state == 2 and rng.random() < persist \
        else int(rng.choice(3, p=np.array([0.70, 0.20, 0.10])))
    magnitude = {0: 0.0, 1: 0.15, 2: 0.40}[nxt]
    return {"state": nxt, "magnitude": magnitude, "stationary": [0.70, 0.20, 0.10],
            "persistence": persist, "enabled": True}


def m4_hysteresis(trust, event, *, repair=False):
    """M4：信任建立慢(+0.04)、崩塌快(-0.20)，同时影响 p 与解码偏斜 A；含高成本修复通道。"""
    delta = 0.20 if repair else (0.04 if event > 0 else -0.20 * abs(event))
    t = float(np.clip(trust + delta, 0.0, 1.0))
    return {"trust": t, "p_gain": 0.25 * t, "A_skew": 0.8 * (1.0 - t),
            "repair_cost": np.array([2.0, 2.0]) if repair else np.zeros(2),
            "asymmetric": "build_slow_collapse_fast", "enabled": True}


BYSTANDER_STATES = ("UNDISCOVERED", "CONTACT_ONLY", "FULL_CONTENT")  # M5 三态


def m5_bystander_metadata(symbol, k=4):
    return BYSTANDER_STATES[0 if symbol == k + 1 else 1 if symbol == k else 2]


def m6_nonlinear_fuse(u4, weights=WEIGHTS):
    """M6：关系稳定度跌破阈值的非线性惩罚，禁止纯线性无限替代。"""
    u4 = np.asarray(u4, float)
    stab = u4[2]
    penalty = FUSE_PENALTY * (FUSE_STABILITY_THRESHOLD - stab) ** 2 \
        if stab < FUSE_STABILITY_THRESHOLD else 0.0
    return {"scalar": float(weights @ u4 - penalty), "utility_vector": u4.copy(),
            "fuse_triggered": bool(stab < FUSE_STABILITY_THRESHOLD),
            "fuse_penalty": float(penalty), "enabled": True}


# --------------------------------------------------------------------------
# 2. 理论矩阵生成器（K=4 推广，零手调单个元素）
# --------------------------------------------------------------------------
def iso_kernel(z, k=K):
    return z * np.eye(k) + (1.0 - z) * np.ones((k, k)) / k


def skew_kernel(z, skew, k=K):
    """保持每行对角元 d 不变，把非对角误差压向低档或高档信号。"""
    Mx = iso_kernel(z, k)
    out = np.zeros_like(Mx)
    for i in range(k):
        d = Mx[i, i]
        e = 1.0 - d
        low = 0.5 * (1.0 + skew) * e
        high = 0.5 * (1.0 - skew) * e
        others = [j for j in range(k) if j != i]
        lows = [j for j in others if j < i]
        highs = [j for j in others if j > i]
        if lows:
            for j in lows: out[i, j] = low / len(lows)
        if highs:
            for j in highs: out[i, j] = high / len(highs)
        if not lows and highs:
            for j in highs: out[i, j] += low / len(highs)
        if not highs and lows:
            for j in lows: out[i, j] += high / len(lows)
        out[i, i] = d
    return out


def theory_matrices(Q=0.65, skew=0.0, alpha=(1 / 3, 1 / 3, 1 / 3),
                    delta_heterogeneity=False, M_src=0.0):
    """由标称 Q 反解 z 并按层级分配；返回 (56,3,K,K)。

    对称核下乘积保真度恒为 Q；定向偏斜会保持每行对角元但重分配非对角误差，
    故实际端到端 Q 允许有微小偏离，必须由 fidelity() 实测后写入审计清单，
    不得把标称值当作实测值（零造假红线）。
    """
    z_total = ((K * Q - 1.0) / (K - 1.0)) ** (1.0 / 3.0)
    zs = [z_total ** (3.0 * a) for a in alpha]
    mats = np.empty((len(PAIRS), 3, K, K))
    for p, (i, j) in enumerate(PAIRS):
        s = skew
        if delta_heterogeneity and j in D:          # D 放大偏斜
            s = min(1.0, skew + 0.4)
        if delta_heterogeneity and j == M:          # M 防御偏斜
            s = max(-1.0, -skew)
        for l in range(3):
            mats[p, l] = skew_kernel(zs[l], s)
        if M_src > 0 and j == M:                    # 来源混淆：锁定 Q 仅混合发送者身份
            mats[p, 0] = (1 - M_src) * mats[p, 0] + M_src * iso_kernel(zs[0])
    return mats


def fidelity(mats):
    """(Q, A)：群体平均合成核的端到端正确率与定向偏斜。"""
    comp = np.einsum("pij,pjk,pkl->pil", mats[:, 0], mats[:, 1], mats[:, 2]).mean(0)
    q = float(sum(comp[i, i] for i in range(K)) / K)
    off = comp.sum() - np.trace(comp)
    num = sum(comp[u, w] for u in range(K) for w in range(u)) - \
          sum(comp[u, w] for u in range(K) for w in range(u + 1, K))
    return q, float(num / max(off, 1e-12))


# --------------------------------------------------------------------------
# 3. 终局结算（对称 + 非严格劣 + 非线性熔断）
# --------------------------------------------------------------------------
def win_share(inclination):
    """修正 1：按 M 终期倾向做严格对称结算，平局等分，无 A 偏向。"""
    inc = np.asarray(inclination, float)
    w = np.exp(3.0 * (inc - inc.max()))
    w /= w.sum()
    return (w + M_INCLINATION_PRIOR * 0.02) / (1.0 + 0.02)


def terminal_utility(*, inclination, budget, budget0, stability, distract_share,
                     respond_d_share, floor_accrued):
    """4 维效用向量 [u_win, u_res, u_stab, u_distract]。

    修正 2：u_distract 不再是纯负项——响应 D 的回血与保底收益进入 u_res/u_stab，
    完全无视 D 触发情绪惩罚，故 a3/a4 与 a1 构成真实帕累托权衡。
    """
    w = win_share(inclination)
    u_res = float(np.mean(np.clip(np.asarray(budget) / np.asarray(budget0), 0, 1)))
    u_stab = float(np.clip(stability + D_RESPONSE_FLOOR * floor_accrued, 0, 1))
    u_distract = float(np.clip(distract_share + 0.25 * respond_d_share, 0, 1))
    return np.array([float(w[0]), u_res, u_stab, u_distract])


# --------------------------------------------------------------------------
# 4. 学术闸门接线（四条硬约束在此显式落地）
# --------------------------------------------------------------------------
ACADEMIC_CONSTRAINTS = dict(G.ALL_CONSTRAINTS)


def validate_anchor(metrics, raise_on_fail=True):
    """修正 1/2：锚点 CFR+ 均衡非退化闸门（含前序 mask/lock/expl 闸门）。"""
    return G.gate_anchor_non_degenerate(metrics, raise_on_fail=raise_on_fail)


def validate_design(alias_result, raise_on_fail=True):
    return G.gate_alias(alias_result, raise_on_fail=raise_on_fail)


def validate_frontend_crosscheck(max_policy_error, max_utility_error, raise_on_fail=True):
    """(N=3,T=3,K=3) 新向量化 MCCFR 与旧 tabular CFR+ 对拍放行闸门。"""
    return G.gate_crosscheck(max_policy_error, max_utility_error,
                             raise_on_fail=raise_on_fail)


def validate_trajectory_engine(mc_standard_error, raise_on_fail=True):
    return G.gate_mc_standard_error(mc_standard_error, raise_on_fail=raise_on_fail)


def validate_oos(tier, dev_q, raise_on_fail=True):
    """修正 4：双档 dev_Q 实带断言；越界 STATUS: FAILED。"""
    band = G.OOS_LOCAL_BAND if tier == "local" else G.OOS_STRESS_BAND
    return G.gate_oos_band(tier, dev_q, band, raise_on_fail=raise_on_fail)


BASELINE_SPEC = {
    "N": N, "T": T, "K": K, "roles": {"A": A, "M": M, "R": list(R), "D": list(D)},
    "ordered_pairs": len(PAIRS), "n_transition_matrices": N_MATRICES,
    "shared_strategy_groups": {"suitors": list(SUITORS), "bystanders": list(D)},
    "suitor_symmetry": {"cost": "identical COST2", "output_to_M": "identical vector",
                        "budget": BUDGET0_2D.tolist(), "tie": TIE_SETTLEMENT,
                        "inclination_prior": M_INCLINATION_PRIOR.tolist()},
    "d_incentives": {"recovery": D_RESPONSE_RECOVERY.tolist(),
                     "short_term_floor": D_RESPONSE_FLOOR,
                     "ignore_penalty": IGNORE_D_PENALTY.tolist(),
                     "composite_switch_premium": D_SWITCH_PREMIUM},
    "resources": {"dimensions": ["time", "energy"], "cost_matrix": COST2.tolist(),
                  "C_max": C_MAX.tolist(), "C_min": C_MIN.tolist(),
                  "linear_independence_rank": int(np.linalg.matrix_rank(COST2)),
                  "native_composite_action": "a4"},
    "mechanisms_enabled": {"M1_joint_interference": True, "M2_dynamic_2d_budget": True,
                           "M3_heavy_tail_markov": True, "M4_hysteresis": True,
                           "M5_three_state_metadata": True, "M6_nonlinear_fuse": True},
    "academic_constraints": ACADEMIC_CONSTRAINTS,
    "min_trajectories": G.MIN_TRAJECTORIES, "mc_standard_error_max": G.MC_STANDARD_ERROR_MAX,
    "master_seed": G.MASTER_SEED,
}

AUDIT_MANIFEST_FIELDS = ("master_seed", "engine_and_script_sha256", "design_matrix_X",
                         "alias_inner_products", "calibrated_parameters",
                         "per_batch_max_mean_exploitability", "mc_standard_error",
                         "gpu_memory_peak_bytes", "device", "total_runtime_s", "status")


# --------------------------------------------------------------------------
# 5. 自检（CPU 秒级，验证四项约束的接线与对称性，不代替 GPU 全量实验）
# --------------------------------------------------------------------------
def self_check():
    out = {}
    out["cost_rank"] = int(np.linalg.matrix_rank(COST2))
    out["suitor_tables_identical"] = all(
        np.array_equal(SUITOR_COST[r], COST2) for r in SUITORS)
    out["tie_symmetric"] = np.allclose(win_share(np.ones(len(SUITORS))), 1 / 3, atol=0.01)
    # 修正 2：响应 D 的确定性回血 + 完全无视 D 的惩罚
    b_resp = m2_settle_budget(BUDGET0_2D, A_IDX_RESPOND_D, respond_d=True)
    b_deep = m2_settle_budget(BUDGET0_2D, 1, full_ignore_d=True)
    out["d_response_non_dominated"] = bool(b_resp[1] > b_deep[1])
    out["fix1_u_win_band"] = list(G.U_WIN_BAND)
    out["fix2_u_distract_band"] = list(G.U_DISTRACT_BAND)
    out["fix3_anova_fuse"] = [G.ANOVA_SS_TOTAL_MIN, G.ANOVA_EFFECT_MIN]
    out["fix4_oos_bands"] = [list(G.OOS_LOCAL_BAND), list(G.OOS_STRESS_BAND)]
    # 退化值必须触发 FAILED
    out["gate_rejects_u_win_ceiling"] = G.gate_anchor_non_degenerate(
        {"u_win": 1.0, "u_distract": 0.30}, raise_on_fail=False)["STATUS"]
    out["gate_rejects_u_distract_floor"] = G.gate_anchor_non_degenerate(
        {"u_win": 0.50, "u_distract": 0.0}, raise_on_fail=False)["STATUS"]
    out["gate_accepts_balanced"] = G.gate_anchor_non_degenerate(
        {"u_win": 0.50, "u_distract": 0.30}, raise_on_fail=False)["STATUS"]
    out["anova_degenerate"] = G.practical_significance(4e-20, 0.0)
    out["anova_negligible"] = G.practical_significance(1.0, 1e-9)
    out["anova_ok"] = G.practical_significance(1.0, 0.1)
    out["oos_local_pass"] = G.gate_oos_band(
        "local", np.array([0.006, 0.019]), G.OOS_LOCAL_BAND,
        raise_on_fail=False)["STATUS"]
    out["oos_pseudo_reject"] = G.gate_oos_band(
        "pseudo", np.full(5, 1e-12), G.OOS_LOCAL_BAND,
        raise_on_fail=False)["STATUS"]
    out["stress_pass"] = G.gate_oos_band(
        "stress", np.array([0.031, 0.078]), G.OOS_STRESS_BAND,
        raise_on_fail=False)["STATUS"]
    out["bystander_states"] = [m5_bystander_metadata(5),
                               m5_bystander_metadata(4),
                               m5_bystander_metadata(0)]
    out["fuse_triggered"] = m6_nonlinear_fuse([0.5, 0.5, 0.2, 0.3])["fuse_triggered"]
    out["theory_Q"] = fidelity(theory_matrices(Q=0.65))[0]
    return out



GROUPS = ("suitors", "M", "bystanders")
GROUP_OF_PLAYER = torch.tensor([0, 1, 0, 0, 2, 2, 2, 2], dtype=torch.long)
N_ACTIONS_GROUP = (5, 3, 2)
GROUP_COST = torch.tensor(
    [COST2.tolist(),
     [[1., 1.], [1., 1.], [1., 1.], [0., 0.], [0., 0.]],
     [[1., .5], [1., .5], [0., 0.], [0., 0.], [0., 0.]]], dtype=torch.float64)
# objective signal V_{j->i}(a) in 0..K-1, per ordered pair, padded to 5 actions
OUT = torch.zeros((N, N, 5), dtype=torch.long)
for j in range(N):
    for i in range(N):
        if i == j:
            continue
        if j in SUITORS:
            v = (SUITOR_OUTPUT_TO_M if i == M else
                 SUITOR_OUTPUT_TO_R if i in SUITORS else
                 SUITOR_OUTPUT_TO_D if i in D else
                 SUITOR_OUTPUT_TO_M)
        elif j == M:
            v = (0., 1., 2.) if i in SUITORS else (0., 0.5, 1.)
        else:
            v = (1., 2.) if i in SUITORS else ((0., 1.5) if i == M else (0., 1.))
        for a, x in enumerate(v):
            OUT[j, i, a] = min(K - 1, int(round(x)))
# visibility channel type per (sender,receiver): 0=p1 core / 1=p2 confound / 2=p3 rival / 3=default
PTYPE = torch.zeros((N, N), dtype=torch.long)
for j in range(N):
    for i in range(N):
        if (j == M and i in SUITORS) or (j in SUITORS and i == M):
            PTYPE[j, i] = 0
        elif (j in D and i in SUITORS) or (j in SUITORS and i in D):
            PTYPE[j, i] = 1
        elif (j in R and i == A) or (j == A and i in R) or \
             (j in R and i in R):
            PTYPE[j, i] = 2
        else:
            PTYPE[j, i] = 3

# per-player scalarisation weights: suitors use the paper weights; M seeks a
# true high investor + stability; D seeks interaction share (M6 fuse applied to all)
WPLAYER = torch.zeros((N, 4), dtype=torch.float64)
for _p in SUITORS:
    WPLAYER[_p] = torch.as_tensor(WEIGHTS, dtype=torch.float64)
WPLAYER[M] = torch.tensor([0.3, 0.1, 1.0, -0.1], dtype=torch.float64)
for _p in D:
    WPLAYER[_p] = torch.tensor([0.0, 0.1, 0.2, 1.0], dtype=torch.float64)

# 稳定性保底叠加系数（审计修复 1）：D_RESPONSE_FLOOR 的短期保底已经通过
# D_RESPONSE_RECOVERY 进入 u_res 通道、通过 bonus 进入标量化效用；此处只保留
# 一个远小于原始 0.35 的叠加系数，防止 u_stab 顶死在 0.99+。
STAB_FLOOR_COEF = 0.08
# 有效稳定互动的边际折扣（M 每期都在行动 != 稳定度 1.0）
STAB_SLOPE = 0.72
# 遗忘率（审计修复 / Suite B5）：显式标记非完美回忆的近似前向仿真
FORGET_DELTA = 0.20


class CompetitionScenario:
    groups = tuple(AgentGroup(name, count, "d_motive" if i == 2 else None)
                   for i, (name, count) in enumerate(zip(GROUPS, N_ACTIONS_GROUP)))
    sharing = GROUP_OF_PLAYER
    edges = tuple(DirectedEdge(*pair) for pair in PAIRS)
    resources = ResourceSpec(torch.as_tensor(BUDGET0_2D), GROUP_COST)
    output = OUT
    horizon, alphabet, dimensions = T, K, 4

    def health(self, metrics):
        metrics = dict(metrics, disabled_mask=metrics["mask_rate"])
        verdict = validate_anchor(metrics, raise_on_fail=False)
        if not G.U_STAB_BAND[0] <= metrics["u_stab"] <= G.U_STAB_BAND[1]:
            verdict.update(STATUS="FAILED", reason="stability outside calibrated range")
        return verdict

    def configure(self, env, get):
        env.skew = get("skew", .4)
        env.content_vis = get("content_vis", .60)
        env.p1, env.p2, env.p3 = get("p1", .55), get("p2", .625), get("p3", .475)
        env.hysteresis = get("hysteresis", .175)
        env.shock_amp = get("shock_amp", .35)
        env.shock_persist = get("shock_persist", 1.0)
        env.premium, env.fatigue = get("premium", 0.), get("fatigue", 0.)
        env.crowd_coef = get("crowd_coef", .35)
        env.d_incentive = get("d_incentive", 1.0)
        env.d_recovery = get("d_recovery", 1.0)
        env.ignore_penalty = get("ignore_penalty", 0.20)
        env.phi_a = get("phi_a", 1.0)          # B1: A 记忆窗口 0=最近1期 1=全历史
        env.phi_m = get("phi_m", 1.0)          # B2: M 记忆窗口
        env.kernel_a = get("kernel_a", 1.0)    # B3: A 策略核 0=Salience-Chaser 1=MCCFR
        env.d_motive = get("d_motive", 1.0)
        env.a4_on = get("a4_on", 1.0)          # C1: 原生复合行动 a4 开关
        env.rho_vis = get("rho_vis", 0.0)      # D1: -1 Fréchet 下界 +1 上界 0 独立
        env.r_coupling = get("r_coupling", 0.0)     # D4: 0 独立 1 Fréchet 上界
        env.ptype = PTYPE.to(env.device)
        env.wplayer = WPLAYER.to(dtype=env.dtype, device=env.device)

    def legal_mask(self, env, group, ok):
        ok[:, :, A_IDX_COMPOSITE] &= (env.a4_on.cpu()[:, None] > 0.5)

    def memory(self, env, g):
        return torch.where(g == 0, env.phi_a[env.cfg],
                          torch.where(g == 1, env.phi_m[env.cfg],
                                      torch.ones_like(env.phi_a[env.cfg])))

    def initialize(self, env):
        return {name: torch.zeros(shape, dtype=env.dtype, device=env.device)
                for name, shape in [("incl", (env.L, len(SUITORS)))] +
                [(key, env.L) for key in ("stab","distract","respond","floor_acc","lock_ev")]}

    def shock(self, env, shock, u):
        cfg = env.cfg
        stationary = torch.tensor([.70, .20, .10], dtype=env.dtype, device=env.device)
        trans = torch.tensor([[.80, .15, .05], [.60, .25, .15], [.30, .25, .45]],
                             dtype=env.dtype, device=env.device)
        persist = (env.shock_persist[cfg] > 0.5)
        shock = shock_transition(shock, u, stationary, trans, persist, .45)
        mag = torch.tensor([0., .15, .40], dtype=env.dtype, device=env.device)[shock] \
            * env.shock_amp[cfg]
        return shock, mag

    def override(self, env, p, g, last_obs, legal, a):
        lin, cfg = env.lin, env.cfg
        if g == 0:
            chase = last_obs[:, p].clamp(0, K - 1) >= 2
            heur = torch.where(chase, torch.full_like(a, 2),
                               torch.full_like(a, 1))
            heur = torch.where(legal[lin, heur], heur, torch.zeros_like(heur))
            a = torch.where(env.kernel_a[cfg] < 0.5, heur, a)
        return a

    def pressure(self, env, a_t):
        return (a_t[:, list(SUITORS)] == 2).to(env.dtype).mean(-1)

    def visibility(self, env, i, send, a_t, crowd, mag, trust, t):
        cfg = env.cfg
        ty = env.ptype[send, i][None, :]
        p1c, p2c, p3c = env.p1[cfg][:, None], env.p2[cfg][:, None], env.p3[cfg][:, None]
        pj = torch.where(ty == 0, p1c, torch.where(ty == 1, p2c,
                  torch.where(ty == 2, p3c, 0.20))).clone()
        # X3 rival旁观 scales with the sender's action
        rival = env.ptype[send, i] == 2
        scale = torch.where((a_t[:, send] == 0), 0.10,
                    torch.where((a_t[:, send] == 1), .5 * p3c, p3c))
        pj = torch.where(rival[None, :], scale, pj)
        # M2/X2: D choosing d1 pulls visibility to the top
        if i in SUITORS:
            dsel = (send[None, :] >= D[0]) & (a_t[:, send] == 1)
            pj = torch.where(dsel, p2c.expand_as(pj), pj)
        # M4 hysteresis gain + M1/M3 instantaneous interference
        pj = pj + .25 * trust[:, i][:, None] * env.hysteresis[cfg][:, None] * 4.0
        pj = interference(pj, env.crowd_coef[cfg], crowd, mag)
        pj = pj.clamp(0.01, 0.995)
        if i == M:
            pj = pj * (1.0 - env.crowd_coef[cfg][:, None] * crowd[:, None])
        e1, e2, er = VisibilityCopula.sample(
            env.p1[cfg], env.p2[cfg], env.p3[cfg], env.rho_vis[cfg],
            env.r_coupling[cfg], env.u_joint[:, t], env.u_extra[:, t])
        core, conf, riv = (ty[0] == 0), (ty[0] == 1), (ty[0] == 2)
        gate = torch.ones_like(pj)
        gate = torch.where(core[None, :], e1[:, None].to(env.dtype), gate)
        gate = torch.where(conf[None, :], e2[:, None].to(env.dtype), gate)
        gate = torch.where(riv[None, :], er[:, None].to(env.dtype), gate)
        pj = (pj * gate).clamp_min(0.01)
        return pj, e1, e2

    def observe(self, env, state, i, send, vs, w, o, observed):
        # Compatibility: latent draws also enter the terminal attribution rule.
        if i == M:
            # M inclination: attribute strong observed signal to suitors
            su = torch.tensor(list(SUITORS), dtype=torch.long, device=env.device)
            pos = (send[None, :] == su[:, None]).to(env.dtype)  # [3,7]
            contrib = ((o >= 2).to(env.dtype)[:, None] * w * (vs + 1).to(env.dtype) / 4.0) \
                @ pos.T
            state["incl"] += contrib

    def settlement(self, env, p, g, t, acts, forgot_all, cost):
        cfg, a_t = env.cfg, acts[:, t]
        if g == 0:
            cost = cost * torch.where((a_t[:, p] == A_IDX_COMPOSITE)[:, None],
                                      1.0 + env.premium[cfg][:, None], 1.0)
        if g == 0 and t > 0:
            # B5: with imperfect recall the previous-period own action
            # is dropped with calibrated probability delta_forget=0.20.
            prev_hi = (acts[:, t - 1, p] >= 2) & ~forgot_all[:, t, p]
            cost = cost + env.fatigue[cfg][:, None] * prev_hi[:, None]
        gain = torch.zeros_like(cost)
        if g == 0:
            resp = (a_t[:, p] == A_IDX_RESPOND_D) | (a_t[:, p] == A_IDX_COMPOSITE)
            gain += resp[:, None].to(env.dtype) * \
                (torch.as_tensor(D_RESPONSE_RECOVERY, dtype=env.dtype,
                                 device=env.device)[None, :] *
                 env.d_recovery[cfg][:, None])
            gain += (a_t[:, p] == 0)[:, None].to(env.dtype) * \
                torch.tensor([0., .4], dtype=env.dtype, device=env.device)[None, :]
        return cost, gain

    def update(self, env, state, t, a_t, obs_t, trust):
        last_obs = obs_t
        aA, aM = a_t[:, A], a_t[:, M]
        is_resp = (aA == A_IDX_RESPOND_D) | (aA == A_IDX_COMPOSITE)
        state["stab"] += (aM != 0).to(env.dtype)
        state["distract"] += is_resp.to(env.dtype) + (aA == 2).to(env.dtype) * .25
        state["respond"] += is_resp.to(env.dtype)
        state["floor_acc"] += (is_resp.to(env.dtype) * D_RESPONSE_FLOOR)
        if t > 0:
            state["lock_ev"] += ((last_obs[:, A] == 0) | (last_obs[:, A] == K)).to(env.dtype)
        # M4 asymmetric hysteresis: trust builds slowly, collapses fast
        ev = torch.where(obs_t[:, M] >= 2, 1.0,
                         torch.where(obs_t[:, M] == 0, -1.0, 0.0))
        trust[:, M] = hysteresis(trust[:, M], ev, .04, .20)

    def terminal(self, env, state, budget):
        cfg, L = env.cfg, env.L
        incl, stab, distract = state["incl"], state["stab"], state["distract"]
        respond, floor_acc, lock_ev = state["respond"], state["floor_acc"], state["lock_ev"]
        inc = incl / (incl.sum(-1, keepdim=True).clamp_min(1e-9) + 1e-3)
        w = torch.softmax(3.0 * inc, -1)                      # strictly symmetric win share
        stab = stab / T
        resp_share = respond / T
        u = torch.zeros((L, N, env.D), dtype=env.dtype, device=env.device)
        for k, p in enumerate(SUITORS):
            u[:, p, 0] = w[:, k]
            u[:, p, 3] = (distract / T + .25 * resp_share).clamp(0, 1)
        attention = resp_share.clamp(0, 1)
        u[:, M, 0] = w.amax(-1)
        u[:, M, 3] = 0.
        for p in D:
            u[:, p, 0] = attention * .5
            u[:, p, 3] = attention
        # 修正 2：完全无视 D 触发群体情绪惩罚（额外精力扣减）
        ignore = (respond == 0).to(env.dtype)
        budget[:, list(SUITORS), 1] -= (ignore[:, None] *
            torch.as_tensor(IGNORE_D_PENALTY, dtype=env.dtype,
                            device=env.device)[1])
        budget = budget.clamp_min(0.)
        res = (budget / env.b0[cfg][:, None, :]).mean(-1).clamp(0, 1)
        # 审计修复 1：D_RESPONSE_FLOOR 的短期保底激励已通过 u_res 的
        # D_RESPONSE_RECOVERY 回血通道与标量化 bonus 生效；u_stab 只保留一个
        # 下调后的叠加系数 STAB_FLOOR_COEF，避免软天花板顶死在 0.99+。
        u[:, :, 1] = (res + 0.02 * floor_acc[:, None]).clamp(0, 1)
        st = (STAB_SLOPE * stab[:, None] +
              STAB_FLOOR_COEF * floor_acc[:, None]).clamp(0, 1)
        u[:, :, 2] = st.expand(L, N).clone()
        # M6 non-linear fuse
        fuse = fuse_penalty(st, FUSE_STABILITY_THRESHOLD, FUSE_PENALTY)
        scores = (u * env.wplayer[None]).sum(-1) - fuse.expand(L, N)
        # 修正 2：确定性短期保底收益 + 无视 D 的情绪惩罚，使响应 D 与深耕 M
        # 构成真实帕累托权衡（不再有严格劣策略）
        # 保底收益饱和化：D_RESPONSE_FLOOR 是「确定性保底」而非无限线性补贴，
        # 边际收益递减才能让均衡出现响应 D 与深耕 M 的真实混合。
        sat = 1.0 - torch.exp(-floor_acc / 0.7)
        bonus = env.d_incentive[cfg] * D_RESPONSE_FLOOR * sat - \
            env.ignore_penalty[cfg] * ignore
        for _p in SUITORS:
            scores[:, _p] = scores[:, _p] + bonus
        return u, scores, {
            "lock_rate": float((lock_ev / (T - 1)).mean()),
            "u_distract": float(u[:, A, 3].mean()),
            "u_win": float(u[:, A, 0].mean()),
            "u_stab": float(u[:, A, 2].mean()),
            "u_res": float(u[:, A, 1].mean()),
        }


SCENARIO = CompetitionScenario()


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), ensure_ascii=False, indent=2))
