"""MEGUMI "追到加藤惠" N=4, T=4, K=3 场景配置与理论生成器。

只调用现有引擎接口，不修改引擎底座：
    core.channel            symmetric / accuracy / calibrate_iso_fidelity /
                            channel_compose / noise_kernels
    core.efg_compiler       CHANCE / TERMINAL / compile_tree / Batch
    experiments.orthogonal  dirichlet_ensemble
    solvers.batched_cfr     prepare / solve / evaluate / terminal_distribution

有限树抽象（必须在报告中一并说明）
--------------------------------
四名参与者、四个决策期、K=3 信号字母表、12 个有序对 x 3 层 = 36 张转移矩阵
全部保留。由于 4 人 x 4 期的完整行动叉积为 (4*3*3*2)^4，现有 CPU 全树编译器
无法枚举，本场景采用**精确简约型扩展式（exact reduced-form EFG）**：

* 每期一个 A 的决策节点（4 个动作，带预算/疲劳/历史锁死合法掩码），
* 每期一个机会节点，取值 o_t in {0,1,2}，其分布由 36 张三层矩阵经过
  channel_compose 的精确合成、可见度联合律、外生扰动与 CRN 广播共振给出，
* M / R / D 的行为由各自目标导出的**声明式行为核**折叠进机会律与终局结算，
  四人的四维效用向量与各自标量化权重完整保留，A 是 CFR+ 的策略玩家。

这不是抽样近似：机会律与终局效用都是给定历史与配置下的精确期望，
evaluate / solve / exploitability 证书完全由现有引擎计算。
"""

from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np
import torch

from core.channel import (accuracy, calibrate_iso_fidelity, channel_compose,
                          noise_kernels, symmetric)
from core.efg_compiler import CHANCE, TERMINAL, Batch, compile_tree
from experiments.orthogonal import dirichlet_ensemble

# --------------------------------------------------------------------------
# 0. 维度、角色、行动与客观信号产出
# --------------------------------------------------------------------------
N, T, K = 4, 4, 3
A, M, R, D = 0, 1, 2, 3
ROLES = ("A", "M", "R", "D")
PAIRS = tuple((i, j) for i in range(N) for j in range(N) if i != j)   # 12 ordered pairs
PAIR_INDEX = {p: k for k, p in enumerate(PAIRS)}
MATRIX_COUNT = len(PAIRS) * 3                                         # 36 transfer matrices
LAYERS = ("out", "base", "in")

A_COST = np.array([1, 2, 3, 2], dtype=float)     # a0..a3
R_COST = np.array([1, 2, 3], dtype=float)        # r0..r2
M_COST = np.array([1, 1, 1], dtype=float)
D_COST = np.array([1, 1], dtype=float)
N_ACTIONS = (4, 3, 3, 2)

# V[sender][action][receiver] : 客观信号产出 V_ij(a_it)
V_A = np.array([[1, 0, 0], [2, 1, 0], [2, 2, 2], [0, 0, 2]], dtype=float)   # cols (M,R,D)
V_R = np.array([[1, 0, 0], [2, 1, 0], [2, 2, 1]], dtype=float)               # cols (M,A,D)
V_M = np.array([[0, 0, 0], [1, 1, 0], [2, 2, 0]], dtype=float)               # cols (A,R,D)
V_D = np.array([[1, 0, 0], [2, 0, 1]], dtype=float)                          # cols (A,M,R)
V_TO_A = {M: V_M[:, 0], R: V_R[:, 1], D: V_D[:, 0]}     # sender -> value to A by action
PAIR_VALUE = {
    A: {M: V_A[:, 0], R: V_A[:, 1], D: V_A[:, 2]},
    R: {M: V_R[:, 0], A: V_R[:, 1], D: V_R[:, 2]},
    M: {A: V_M[:, 0], R: V_M[:, 1], D: V_M[:, 2]},
    D: {A: V_D[:, 0], M: V_D[:, 1], R: V_D[:, 2]},
}

# --------------------------------------------------------------------------
# 1. L32(2^31) 因子水平与列分配
# --------------------------------------------------------------------------
FACTORS = tuple(f"X{i}" for i in range(1, 16))
LEVELS = {
    "X1": (0.30, 0.80),          # p_AM, p_MA
    "X2": (0.30, 0.95),          # p_DA, p_AD (d1 拉满)
    "X3": (0.15, 0.80),          # p_AR, p_RA 基准
    "X4": (0.00, 0.15),          # M_src
    "X5": (0.50, 0.80),          # Q
    "X6": ((1., 0., 0.), (0., 0., 1.)),   # alpha 层级分配
    "X7": (0.0, 0.8),            # 定向偏斜度 A
    "X8": (False, True),         # 成对异质性 Delta_ij
    "X9": (False, True),         # 广播相关性 rho_broad
    "X10": (0.0, 0.35),          # 历史锁死斜率 lambda_H
    "X11": (0.0, 1.0),           # 外生扰动幅度 (sigma_xi^2 的开关)
    "X12": (False, True),        # 扰动跨信道耦合 rho_xi
    "X13": (6, 12),              # b_A0, b_R0
    "X14": (0, 1),               # 疲劳成本斜率 Delta c
    "X15": (-1, 1),              # 记忆/策略核
}
# 15 个主效应占 15 列；3 = X1 xor X10 = X1*X10，12 = X2 xor X13 = X2*X13，
# 二者与其余 14 列共 16 列留给二阶交互项与纯误差。
COLUMN = {"X1": 1, "X2": 4, "X3": 5, "X4": 6, "X5": 7, "X6": 9, "X7": 10,
          "X8": 11, "X9": 13, "X10": 2, "X11": 14, "X12": 15, "X13": 8,
          "X14": 16, "X15": 17}
MAIN_COLUMNS = set(COLUMN.values())
INTERACTION_COLUMNS = {"X1*X10": COLUMN["X1"] ^ COLUMN["X10"],
                       "X2*X13": COLUMN["X2"] ^ COLUMN["X13"]}
ERROR_COLUMNS = tuple(c for c in range(1, 32) if c not in MAIN_COLUMNS)
assert len(MAIN_COLUMNS) == 15 and len(ERROR_COLUMNS) == 16
assert INTERACTION_COLUMNS["X1*X10"] in ERROR_COLUMNS
assert INTERACTION_COLUMNS["X2*X13"] in ERROR_COLUMNS


def l32():
    """标准 L32(2^31)：第 r 行第 c 列 = parity(r & c)，0/1。"""
    return np.array([[bin(r & c).count("1") % 2 for c in range(1, 32)]
                     for r in range(32)], dtype=np.int64)


def l32_factors():
    """32 x 15 的 -1/+1 因子矩阵。"""
    table = l32()
    return np.array([[2 * table[r, COLUMN[f] - 1] - 1 for f in FACTORS]
                     for r in range(32)], dtype=np.int64)


def levels(x):
    if isinstance(x, np.ndarray):
        x = tuple(int(v) for v in x)
    return {f: LEVELS[f][0 if x[k] == -1 else 1] for k, f in enumerate(FACTORS)}


# --------------------------------------------------------------------------
# 2. 理论矩阵生成器（零手调）
# --------------------------------------------------------------------------
U = np.full((K, K), 1.0 / K)
I = np.eye(K)
U0 = np.array([1., 0., 0.])       # 未发现 -> 低/负向信号


def z_from_Q(Q):
    """z = ((3Q-1)/2)^(1/3)：三层对称核的恒等混合权重基准。"""
    return ((3.0 * Q - 1.0) / 2.0) ** (1.0 / 3.0)


def skew_kernel(z_layer, skew):
    """保持每行对角元 d，把 e=1-d 按 (1+A)/2 压向低档、(1-A)/2 压向高档。"""
    base = np.asarray(symmetric(K, z_layer), dtype=float)
    out = np.zeros_like(base)
    for u in range(K):
        d = base[u, u]
        e = 1.0 - d
        low = [v for v in range(K) if v < u]
        high = [v for v in range(K) if v > u]
        lo_mass, hi_mass = 0.5 * (1.0 + skew) * e, 0.5 * (1.0 - skew) * e
        if not low:
            high = high + low
            hi_mass += lo_mass
            lo_mass, low = 0.0, []
        if not high:
            low = low + high
            lo_mass += hi_mass
            hi_mass, high = 0.0, []
        out[u, u] = d
        if low:
            for v in low:
                out[u, v] += lo_mass / len(low)
        if high:
            for v in high:
                out[u, v] += hi_mass / len(high)
    return out


def _as_array(kernel):
    return np.asarray(kernel, dtype=float)


def _renormalize(m):
    m = np.clip(m, 0.0, None)
    return m / m.sum(-1, keepdims=True)


def theory_matrices(v):
    """返回 (12, 3, 3, 3)：12 个有序对 x 3 层 = 36 张理论转移矩阵。"""
    Q, skew, alpha = v["X5"], v["X7"], v["X6"]
    z = z_from_Q(Q)
    z_layers = [z ** (3.0 * a) for a in alpha]       # 乘积恒等权重 = z^3 = (3Q-1)/2
    group = [skew_kernel(zl, skew) for zl in z_layers]
    # F3 定标：严格锁死总正确率 Q（X6 / X7 的不变量）
    calibrated = calibrate_iso_fidelity(*[_as_array(g) for g in group], target_Q=Q)
    group = [_as_array(m) for m in calibrated]

    if v["X8"]:
        decode = []
        for (_, j) in PAIRS:
            s = -skew if j == M else (+skew if j == D else skew)
            decode.append(skew_kernel(z_layers[2], s))
        decode = np.stack(decode)
        # 锁死群体平均解码核
        decode = _renormalize(decode - decode.mean(0)[None] + group[2][None])
    else:
        decode = np.broadcast_to(group[2], (len(PAIRS), K, K)).copy()

    mats = np.empty((len(PAIRS), 3, K, K))
    for p in range(len(PAIRS)):
        triple = calibrate_iso_fidelity(group[0], group[1], decode[p], target_Q=Q)
        for l in range(3):
            mats[p, l] = _as_array(triple[l])
    return mats


def composite(mats):
    """三层精确合成 out @ base @ in。"""
    return np.einsum("pij,pjk,pkl->pil", mats[:, 0], mats[:, 1], mats[:, 2])


def fidelity(mats):
    """(Q, A)：群体平均合成核的端到端正确率与定向偏斜统计。"""
    C = composite(mats).mean(0)
    q = float(accuracy(*[_as_array(m) for m in mats.mean(0)]))
    off = C.sum() - np.trace(C)
    num = sum(C[u, w] for u in range(K) for w in range(u)) - \
          sum(C[u, w] for u in range(K) for w in range(u + 1, K))
    return q, float(num / max(off, 1e-12))


def tangent_gradients(mats):
    """Q 与 A 对 36 张矩阵每个元素的解析梯度（切空间投影用）。"""
    group = mats.mean(0)                       # (3,3,3)
    out, base, dec = group
    bd = base @ dec
    ob = out @ base
    # dQ/dM, Q = sum_{i,x,r} out[i,x] base[x,r] dec[r,i] / K
    gQ = np.zeros((3, K, K))
    gQ[0] = (base @ dec).T / K
    gQ[1] = (out.T @ dec.T).T / K           # dQ/dbase[x,r] = sum_i out[i,x] dec[r,i]
    gQ[1] = np.einsum("ix,ri->xr", out, dec) / K
    gQ[2] = np.einsum("ix,xr->ri", out, base) / K
    # dA/dC
    C = composite(mats).mean(0)
    off = C.sum() - np.trace(C)
    a_stat = (sum(C[u, w] for u in range(K) for w in range(u)) -
              sum(C[u, w] for u in range(K) for w in range(u + 1, K))) / max(off, 1e-12)
    W = np.zeros((K, K))
    for u in range(K):
        for w in range(K):
            if w == u:
                continue
            W[u, w] = ((1.0 if w < u else -1.0) - a_stat) / max(off, 1e-12)
    gA = np.zeros((3, K, K))
    gA[0] = np.einsum("iy,xy->ix", W, bd)
    gA[1] = np.einsum("iy,ix,ry->xr", W, out, dec)
    gA[2] = np.einsum("iy,ix,xr->ry", W, out, base)
    # 展开到 12 对：群体平均核 => 每对权重 1/12
    full = np.stack([np.broadcast_to(g, (len(PAIRS), 3, K, K)).copy() / len(PAIRS)
                     for g in (gQ, gA)], axis=0)   # (2,12,3,3,3)
    return full


def dirichlet_tangent_ensemble(base, count=50, seed=0, concentration=60.0, tol=0.02):
    """保持 (Q, A) 局部邻域（容差 tol）的 Dirichlet 切空间随机系综。

    raw 行扰动由现有接口 dirichlet_ensemble 生成（保留结构零、按行单纯形），
    再解析投影到 (Q,A) 水平集的切空间，最后检查容差并按需要收缩步长。
    """
    draws = np.empty((count, *base.shape))
    for p in range(base.shape[0]):
        for l in range(3):
            s = dirichlet_ensemble(base[p, l], concentration, count,
                                   seed=seed + 97 * p + 31 * l)
            draws[:, p, l] = s.numpy()
    delta = (draws - base[None]).reshape(count, -1)
    center = base.reshape(-1)
    G = tangent_gradients(base).reshape(2, -1)
    # 行和为零的子空间：把梯度每行投影到零和切空间
    Gp = G.reshape(2, -1, K)
    Gp = Gp - Gp.mean(-1, keepdims=True)
    Gp = Gp.reshape(2, -1)
    gram = Gp @ Gp.T
    lam = np.linalg.solve(gram + 1e-14 * np.eye(2), (delta @ Gp.T).T).T   # (count,2)
    delta = delta - lam @ Gp
    delta = delta.reshape(count, *base.shape)
    # 逐样本收缩步长，保证满秩随机转移矩阵合法且 (Q,A) 在容差内
    q0, a0 = fidelity(base)
    out = np.empty_like(draws)
    dev_q, dev_a = [], []
    for k in range(count):
        step = 1.0
        for _ in range(24):
            cand = center + step * delta[k].reshape(-1)
            cand = cand.reshape(base.shape)
            if (cand >= 0).all() and np.allclose(cand.sum(-1), 1, atol=1e-9):
                q, a = fidelity(cand)
                if abs(q - q0) <= tol and abs(a - a0) <= tol:
                    break
            step *= 0.7
        out[k] = cand
        q, a = fidelity(cand)
        dev_q.append(q - q0)
        dev_a.append(a - a0)
    return out, np.array(dev_q), np.array(dev_a)


# --------------------------------------------------------------------------
# 3. 配置对象与物理参数堆叠
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    x: tuple
    matrices: np.ndarray
    label: str = ""
    ensemble: int = -1
    lock_gain: float = 1.0
    mask_gain: float = 1.0
    distraction_gain: float = 1.0
    seed: int = 0
    dev_q: float = 0.0
    dev_a: float = 0.0
    v_override: object = None

    @property
    def v(self):
        return self.v_override if self.v_override is not None else levels(self.x)


def make_config(x, *, matrices=None, label="", ensemble=-1, seed=0, **knobs):
    v = levels(x)
    if matrices is None:
        matrices = theory_matrices(v)
    return Config(tuple(int(i) for i in x), matrices, label, ensemble,
                  knobs.get("lock_gain", 1.0), knobs.get("mask_gain", 1.0),
                  knobs.get("distraction_gain", 1.0), seed,
                  knobs.get("dev_q", 0.0), knobs.get("dev_a", 0.0),
                  knobs.get("v_override"))


def anchor_config(**knobs):
    """中间锚点：连续参数取 -1/+1 中值，预算 b0=8，X15=+1（精确 CFR+）。"""
    v = {}
    for f in FACTORS:
        lo, hi = LEVELS[f]
        if f == "X13":                 # 预算锚点按任务锁定为 b0 = 8
            mid = 8.0
        elif isinstance(lo, (bool, np.bool_)):
            mid = 0.5
        elif isinstance(lo, tuple):
            mid = tuple((a + b) / 2 for a, b in zip(lo, hi))
        else:
            mid = (lo + hi) / 2
        v[f] = mid
    v["X15"] = 1
    mats_theory = _anchor_matrices(v)
    return Config(tuple([-1] * 15), mats_theory, "ANCHOR", -1,
                  knobs.get("lock_gain", 1.0), knobs.get("mask_gain", 1.0),
                  knobs.get("distraction_gain", 1.0), 0, 0.0, 0.0, v), v


def _anchor_matrices(v):
    """连续中间锚点的理论生成器（仍然零手调）。"""
    Q, skew, alpha = v["X5"], v["X7"], v["X6"]
    z = z_from_Q(Q)
    z_layers = [z ** (3.0 * a) for a in alpha]
    group = [skew_kernel(zl, skew) for zl in z_layers]
    group = [_as_array(m) for m in calibrate_iso_fidelity(*group, target_Q=Q)]
    decode = []
    for (_, j) in PAIRS:
        # X8=0.5 代表异质性半开：M 解码核取 -A 的一半，D 取 +A 的一半
        s = (-0.5 * skew if j == M else (0.5 * skew if j == D else skew)) if v["X8"] else skew
        decode.append(skew_kernel(z_layers[2], s))
    decode = np.stack(decode)
    decode = _renormalize(decode - decode.mean(0)[None] + group[2][None])
    out = np.empty((len(PAIRS), 3, K, K))
    for p in range(len(PAIRS)):
        triple = calibrate_iso_fidelity(group[0], group[1], decode[p], target_Q=Q)
        for l in range(3):
            out[p, l] = _as_array(triple[l])
    return out


class Stack(NamedTuple):
    B: int
    mat: np.ndarray
    comp: np.ndarray
    q: np.ndarray
    skew: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    p3: np.ndarray
    src: np.ndarray
    lam_H: np.ndarray
    shock: np.ndarray
    coupling: np.ndarray
    b0: np.ndarray
    fatigue: np.ndarray
    corr: np.ndarray
    lock_gain: np.ndarray
    mask_gain: np.ndarray
    distraction_gain: np.ndarray
    broad: np.ndarray          # (B,2 shock,2 d-action,3) CRN 联合律


def _broadcast_joint_law(mats, p_da, p_dm, correlation, shock_sign, coupling):
    """D 向 (A,M) 广播时 max(y_A,y_M) 的精确联合律。

    与 channel_compose 的 F2 共享分位数实现一致；单人边缘分布不随
    correlation 改变，只改变联合共振 => 满足 X9 "锁死单人边缘分布"。
    """
    law = np.zeros((2, 3))
    pa = PAIR_INDEX[(D, A)]
    pm = PAIR_INDEX[(D, M)]
    outA, baseA, decA = mats[pa]
    outM, baseM, decM = mats[pm]
    if coupling:
        decA = np.clip(decA + 0.15 * shock_sign * (decA - U), 0, None)
        decA /= decA.sum(-1, keepdims=True)
        decM = np.clip(decM + 0.15 * shock_sign * (decM - U), 0, None)
        decM /= decM.sum(-1, keepdims=True)
    TA, TM = baseA @ decA, baseM @ decM
    pA = float(np.clip(p_da + 0.2 * shock_sign, 0, 1))
    pM = float(np.clip(p_dm + 0.2 * shock_sign, 0, 1))
    for d in range(2):
        vA, vM = int(V_D[d, 0]), int(V_D[d, 1])
        qA = 1.0 if (d == 1) else pA        # d1 拉满
        qM = 1.0 if (d == 1) else pM
        rowA, rowM = outA[vA], outM[vM]
        for dA, dM, mass in ((False, False, (1-qA)*(1-qM)),
                             (True, False, qA*(1-qM)),
                             (False, True, (1-qA)*qM),
                             (True, True, qA*qM)):
            if mass <= 0:
                continue
            ra = rowA if dA else np.array([1., 0., 0.])
            rm = rowM if dM else np.array([1., 0., 0.])
            if dA and dM and correlation > 0:
                ca, cm = np.cumsum(np.r_[0, ra]), np.cumsum(np.r_[0, rm])
                shared = np.maximum(0., np.minimum(ca[1:, None], cm[None, 1:]) -
                                    np.maximum(ca[:-1, None], cm[None, :-1]))
                E = (1.0 - correlation) * np.outer(ra, rm) + correlation * shared
            else:
                E = np.outer(ra, rm)
            ga = TA if dA else np.tile(U0[None, :], (K, 1))    # 未发现 -> y=0
            gm = TM if dM else np.tile(U0[None, :], (K, 1))
            J = E[:, :, None, None] * ga[:, None, :, None] * gm[None, :, None, :]
            for ya in range(K):
                for yb in range(K):
                    law[d, max(ya, yb)] += mass * J[:, :, ya, yb].sum()
        law[d] /= law[d].sum()
    return law


def stack_configs(configs):
    B = len(configs)
    vs = [c.v for c in configs]
    f = lambda i: np.array([float(vs[b][FACTORS[i]]) for b in range(B)], dtype=float)
    mat = np.stack([c.matrices for c in configs])
    comp = np.stack([composite(c.matrices) for c in configs])
    q = np.array([fidelity(c.matrices)[0] for c in configs])
    sk = np.array([fidelity(c.matrices)[1] for c in configs])
    broad = np.empty((B, 2, 2, 3))
    for b, c in enumerate(configs):
        p2 = float(vs[b]["X2"])
        for s, sign in enumerate((-1.0, 1.0)):
            broad[b, s] = _broadcast_joint_law(c.matrices, p2, 0.20,
                                               float(vs[b]["X9"]),
                                               sign * float(vs[b]["X11"]),
                                               float(vs[b]["X12"]))
    return Stack(B, mat, comp, q, sk, f(0), f(1), f(2), f(3), f(9), f(10),
                 np.array([float(v["X12"]) for v in vs]),
                 np.array([v["X13"] for v in vs], dtype=float),
                 np.array([v["X14"] for v in vs], dtype=float),
                 np.array([float(v["X9"]) for v in vs]),
                 np.array([c.lock_gain for c in configs]),
                 np.array([c.mask_gain for c in configs]),
                 np.array([c.distraction_gain for c in configs]),
                 broad)


def br(S, x, shape):
    """把 [B] 标量广播成 [B, *shape]。"""
    return np.asarray(x, dtype=float).reshape((S.B,) + (1,) * len(shape))


# --------------------------------------------------------------------------
# 4. 可见度矩阵、折叠行为核、机会律
# --------------------------------------------------------------------------
def visibility(S, a, op, t):
    """p_{ij,t} : [B, *a.shape, 12]，按有序对顺序。"""
    shape = a.shape
    p = np.zeros((S.B,) + shape + (len(PAIRS),))
    p1, p2, p3 = br(S, S.p1, shape), br(S, S.p2, shape), br(S, S.p3, shape)
    for k, (i, j) in enumerate(PAIRS):
        if (i, j) in ((A, M), (M, A)):
            p[..., k] = p1
        elif (i, j) in ((D, A), (A, D)):
            p[..., k] = p2
        elif (i, j) == (A, R):
            p[..., k] = np.where(a == 0, 0.10, np.where(a == 1, 0.5 * p3,
                                 np.where(a == 2, p3, 0.10)))
        elif (i, j) == (R, A):
            p[..., k] = 0.5 * p3       # R 动作分布下的期望标定，见 behavior()
        else:
            p[..., k] = 0.20
    return p


def behavior(S, a, op, t):
    """M / R / D 的声明式行为核，全部由各自目标与可见度理论导出。"""
    shape = a.shape
    b = lambda x: np.asarray(x, dtype=float).reshape((S.B,) + (1,) * len(shape))
    op_eff = np.where(op < 0, 1.0, op).astype(float)
    p1 = b(S.p1)
    b0 = b(S.b0)
    # R：预算内偏好高产出，随上期声量加码
    logits_r = 1.2 * (V_R[:, 0] / 2.0 -
                      (R_COST / np.maximum(b0, 1.0))[..., None, :])
    logits_r = logits_r + 0.30 * (op_eff - 1.0)[..., None] * np.array([0., 0.5, 1.0])
    e = np.exp(logits_r - logits_r.max(-1, keepdims=True))
    pi_r = e / e.sum(-1, keepdims=True)
    e_v_rm = (pi_r * V_R[:, 0]).sum(-1)
    # M：追求选出真实高投入方 + 高稳定度
    score = p1 * (V_A[a, 0] / 2.0) - 0.20 * (e_v_rm / 2.0) + 0.25 * (op_eff - 1.0)
    lm = 1.6 * score[..., None] * (np.arange(3) - 1.0)
    em = np.exp(lm - lm.max(-1, keepdims=True))
    pi_m = em / em.sum(-1, keepdims=True)
    # D：追求高互动占比，a3 / 高可见度时制造高声量
    p2 = b(S.p2)
    logit_d = 1.5 * (p2 + 0.6 * (a == 3) + 0.2 * (op_eff - 1.0) - 0.9)
    pi_d = np.stack([1.0 / (1.0 + np.exp(logit_d)),
                     1.0 / (1.0 + np.exp(-logit_d))], -1)
    return pi_m, pi_r, pi_d


def chance_law(S, a, op, t):
    """P(o_t | a_t, H_t, cfg) -> [B, *a.shape, 3]，精确解析合成。"""
    shape = a.shape
    pi_m, pi_r, pi_d = behavior(S, a, op, t)
    p = visibility(S, a, op, t)                       # [B,...,12]
    src = br(S, S.src, shape)
    lam = br(S, S.lam_H, shape) * br(S, S.lock_gain, shape)
    shock = br(S, S.shock, shape)
    coupling = br(S, S.coupling, shape)
    # 各发送者 -> A 的客观信号产出分布（含 X4 来源混淆，不触碰 Q）
    qdist = {}
    for j, acts in ((M, pi_m), (R, pi_r), (D, pi_d)):
        v = V_TO_A[j]
        onehot = np.eye(K)[v.astype(int)]              # [n_act,K]
        qdist[j] = np.einsum("...n,nk->...k", acts, onehot)
    mean_src = sum(qdist.values()) / 3.0
    for j in qdist:
        qdist[j] = (1.0 - src[..., None]) * qdist[j] + src[..., None] * mean_src

    signs = np.array([-1.0, 1.0])                     # 外生扰动等概 +/-1，E[xi]=0
    cpl = np.broadcast_to(coupling, (S.B,) + shape)
    sgn_p = signs[None, None, :] * np.broadcast_to(shock, (S.B,) + shape)[..., None]
    sgn_d = sgn_p * cpl[..., None]                        # [B,C,2]
    # X11 冲击 p；X12=+1 时同一扰动同时冲击解码层 M_in
    out, base, dec = S.mat[:, :, 0], S.mat[:, :, 1], S.mat[:, :, 2]   # [B,12,3,3]
    dec_s = dec[:, None, None] + \
            (0.15 * sgn_d)[..., None, None, None] * (dec - U)[:, None, None]
    dec_s = _renormalize(dec_s)                       # [B,C,2,12,3,3]
    base_s = np.broadcast_to(base[:, None, None], dec_s.shape)
    comp_s = np.einsum("bpij,bcspjk,bcspkl->bcspil", out, base_s, dec_s)
    # X10 历史锁死：冷落/漏看 -> z <- 0.65 z
    lock = ((op == 0) & (t > 0)).astype(float)
    lam_eff = lam * lock[None]                        # [B,C]
    lam_eff = lam_eff[:, :, None, None, None, None]
    comp_s = (1.0 - lam_eff) * comp_s + lam_eff * (0.65 * comp_s + 0.35 * U)
    p_s = np.clip(p[:, :, None, :] + 0.2 * sgn_p[:, :, :, None], 0.0, 1.0)  # p +/- 0.2

    # 核心：三通道按可见度加权的精确边缘复合
    weighted, wsum = 0.0, 0.0
    for j in (M, R, D):
        k = PAIR_INDEX[(j, A)]
        pj = p_s[:, :, :, k]                          # [B,C,2]
        emit = pj[..., None] * np.einsum("bcv,bcsvo->bcso", qdist[j],
                                         comp_s[:, :, :, k]) + \
               (1.0 - pj)[..., None] * U0
        weighted = weighted + pj[..., None] * emit
        wsum = wsum + pj
    core = weighted / np.maximum(wsum[..., None], 1e-12)
    core = 0.5 * core.sum(-2)                         # 对两个等概扰动取平均 [B,C,3]

    # X9 广播相关性：CRN 联合共振律，单人边缘分布不变
    broad = np.einsum("bsdq,bcd->bcsq", S.broad, pi_d)
    broad = 0.5 * broad.sum(-2)
    gamma = 0.5 * (pi_d[..., 0] * br(S, S.p2, shape) + pi_d[..., 1] * 1.0)
    gamma = np.clip(gamma, 0.0, 1.0)
    law = (1.0 - gamma[..., None]) * core + gamma[..., None] * broad
    return law / law.sum(-1, keepdims=True)


# --------------------------------------------------------------------------
# 5. 扩展式树、信息集投影与节点特征
# --------------------------------------------------------------------------
def expand(history):
    if len(history) >= 2 * T:
        return TERMINAL, ()
    return (A, (0, 1, 2, 3)) if len(history) % 2 == 0 else (CHANCE, (0, 1, 2))


def projection_full(history, player):
    return history


def projection_window(history, player):
    """X15=-1：截断 1 期窗口，只看上一期声量。"""
    return (history[-1],) if history else ()


TREE = compile_tree(N, expand, projection_full)
TREE_WINDOW = compile_tree(N, expand, projection_window)


class Features(NamedTuple):
    dec_t: np.ndarray
    dec_a: np.ndarray
    dec_o: np.ndarray
    ch_t: np.ndarray
    ch_a: np.ndarray
    ch_op: np.ndarray
    ch_ctx: np.ndarray
    ctx_a: np.ndarray
    ctx_op: np.ndarray
    ctx_t: np.ndarray
    term_a: np.ndarray
    term_o: np.ndarray
    term_lock: np.ndarray


def _pad_hist(a_hist, o_hist):
    aa = np.full(4, -1, dtype=np.int64)
    oo = np.full(4, -1, dtype=np.int64)
    aa[:len(a_hist)] = a_hist
    oo[:len(o_hist)] = o_hist
    return aa, oo


def build_features(tree):
    dn = tree.decision_nodes.numpy()
    dec_t = np.array([len(tree.histories[n]) // 2 for n in dn])
    dec_a = np.array([_pad_hist(tree.histories[n][0::2], tree.histories[n][1::2])[0] for n in dn])
    dec_o = np.array([_pad_hist(tree.histories[n][0::2], tree.histories[n][1::2])[1] for n in dn])
    cn = np.array(tree.chance_nodes)
    ch_t = np.array([len(tree.histories[n]) // 2 for n in cn])
    ch_a = np.array([tree.histories[n][-1] for n in cn])
    ch_op = np.array([tree.histories[n][-2] if len(tree.histories[n]) >= 3 else -1 for n in cn])
    contexts = sorted({(int(t), int(a), int(o)) for t, a, o in zip(ch_t, ch_a, ch_op)})
    cidx = {c: k for k, c in enumerate(contexts)}
    ch_ctx = np.array([cidx[(int(t), int(a), int(o))] for t, a, o in zip(ch_t, ch_a, ch_op)])
    ctx_t = np.array([c[0] for c in contexts], dtype=np.int64)
    ctx_a = np.array([c[1] for c in contexts], dtype=np.int64)
    ctx_op = np.array([c[2] for c in contexts], dtype=np.int64)
    tn = tree.terminal_nodes.numpy()
    term_a = np.array([tree.histories[n][0::2] for n in tn], dtype=np.int64)
    term_o = np.array([tree.histories[n][1::2] for n in tn], dtype=np.int64)
    term_lock = (term_o[:, :3] == 0).mean(-1)     # 前 3 期锁死轨迹占比
    return Features(dec_t, dec_a, dec_o, ch_t, ch_a, ch_op, ch_ctx,
                    ctx_a, ctx_op, ctx_t, term_a, term_o, term_lock)


FEATURES = build_features(TREE)
FEATURES_WINDOW = build_features(TREE_WINDOW)


# --------------------------------------------------------------------------
# 6. 合法掩码与四维终局效用
# --------------------------------------------------------------------------
def decision_mask(S, F):
    """[B, n_decision, 4]；预算/疲劳/相干性阈值，a0 恒合法。"""
    D = len(F.dec_t)
    ah, oh, t = F.dec_a, F.dec_o, F.dec_t                 # (D,4),(D,4),(D,)
    idx = np.arange(D)
    cost = A_COST[ah]                                     # (D,4)
    strong = np.isin(ah, (1, 2))
    prev_strong = np.concatenate([np.zeros_like(strong[:, :1]), strong[:, :-1]], 1)
    total = cost[None] + S.fatigue[:, None, None] * (strong & prev_strong)[None]
    spent = np.cumsum(total, -1) - total                  # (B,D,4) 逐位前缀和
    rem = np.take_along_axis(S.b0[:, None, None] - spent,
                             np.broadcast_to(t[None, :, None], (S.B, D, 1)), 2)
    prior = np.where(t > 0, ah[idx, np.maximum(t - 1, 0)], -1)
    act = np.arange(4)
    c_eff = A_COST[None, None, :] + S.fatigue[:, None, None] * \
            (np.isin(act, (1, 2))[None, None, :] & np.isin(prior, (1, 2))[None, :, None])
    tight = 10.0 * (S.mask_gain[:, None, None] - 1.0) * (t >= 2)[None, :, None]
    legal = (c_eff + tight) <= rem
    # 上期低声量 => 禁止高调/被分流（相干性约束）
    op_prev = np.where(t > 0, oh[idx, np.maximum(t - 1, 0)], 1)
    lock = ((op_prev == 0) & (t >= 2))[:, None]
    legal = legal & ~(lock & (act >= 2)[None, :])
    legal[..., 0] = True
    return legal


def _window_info_mask(S, tree):
    keys = tree.infosets                    # tuple of (player, key)
    out = np.zeros((S.B, len(keys), tree.width), dtype=bool)
    for k, (_, key) in enumerate(keys):
        op = key[0] if key else 1
        out[:, k, 0] = True
        out[:, k, 1] = op != 2
        out[:, k, 3] = op == 2
    return out


def salience_chaser_policy(S, tree, info_mask):
    """X15=-1 的非自适应对照：上一期 D 强信号则 a3，否则按预算 a1/a0。"""
    pi = np.zeros_like(info_mask, dtype=float)
    for k, (_, key) in enumerate(tree.infosets):
        op = key[0] if key else 1
        choice = 3 if op == 2 else (1 if op >= 1 else 0)
        pi[:, k, choice] = 1.0
    return pi


WEIGHTS = np.array([[1.0, 0.3, 0.2, -0.1],     # A
                    [1.0, 0.0, 0.3, 0.0],      # M：选出真实高投入方 + 稳定度
                    [1.0, 0.3, 0.2, -0.1],     # R
                    [0.0, 0.0, 0.0, 1.0]],     # D：高互动占比
                   dtype=float)


def terminal_utility(S, F):
    """[B, n_terminals, 4 players, 4 dims]。"""
    a, o = F.term_a, F.term_o                         # [Tc,4]
    B, Tc = S.B, F.term_a.shape[0]
    op = np.concatenate([np.full((Tc, 1), 1, dtype=np.int64), o[:, :-1]], -1)
    t = np.broadcast_to(np.arange(T), (Tc, T))
    pi_m, pi_r, pi_d = behavior(S, a, op, t)
    # 预算 / 剩余资源
    strong = np.isin(a, (1, 2))
    prev_strong = np.concatenate([np.zeros_like(strong[..., :1]), strong[..., :-1]], -1)
    cost = A_COST[a] + br(S, S.fatigue, (Tc, T)) * (strong & prev_strong)
    spend = cost.sum(-1)
    r_cost = (pi_r * R_COST).sum(-1).sum(-1)
    u_res = np.stack([np.clip(br(S, S.b0, (Tc,)) - spend, 0, None) /
                      np.maximum(br(S, S.b0, (Tc,)), 1),
                      np.ones((B, Tc)),
                      np.clip(br(S, S.b0, (Tc,)) - r_cost, 0, None) /
                      np.maximum(br(S, S.b0, (Tc,)), 1),
                      np.ones((B, Tc))], 0)            # [4,B,Tc]
    # 稳定度：M 未触发 m0 的期数占比（精确条件期望）
    u_stab = 1.0 - pi_m[..., 0].mean(-1)               # [B,Tc]
    # 注意力分流
    distract_A = (cost * (a == 3)).sum(-1) / np.maximum(spend, 1.0)
    distract_A = np.clip(distract_A * br(S, S.distraction_gain, (Tc,)), 0, 1)
    attention_D = np.broadcast_to(((a == 3) | (o >= 2)).mean(-1), (B, Tc))
    u_distract = np.stack([distract_A, np.zeros((B, Tc)), np.zeros((B, Tc)),
                           np.clip(br(S, S.distraction_gain, (Tc,)) *
                                   (0.5 * distract_A + 0.5 * attention_D), 0.0, 1.0)], 0)
    # 胜负：M 终期倾向 + 4 期累积有效正向信号
    p1, p2 = br(S, S.p1, (Tc, T)), br(S, S.p2, (Tc, T))
    src = br(S, S.src, (Tc, T))
    v_am = V_A[a, 0] * (1.0 - src) + src * (V_A[a, 0] + V_D[0, 0] + V_R[0, 0]) / 3.0
    s_A = (p1 * v_am * (1.0 + 0.25 * (o - 1.0))).sum(-1)
    v_rm = (pi_r * V_R[:, 0]).sum(-1)
    s_R = (0.20 * v_rm * (1.0 + 0.125 * (o - 1.0))).sum(-1)
    tau = 1.0 / (1.0 + np.exp(-0.5 * (s_A - s_R)))
    win_A = np.where(tau > 0.6, 1.0, np.where(tau < 0.4, 0.0, 0.5))
    true_A = V_A[a, 0].sum(-1)
    true_R = 1.0 * T
    win_M = (np.sign(tau - 0.5) == np.sign(true_A - true_R)).astype(float)
    u_win = np.stack([win_A, win_M, 1.0 - win_A, attention_D], 0)
    dims = np.stack([u_win, u_res, np.broadcast_to(u_stab, (4, B, Tc)),
                     u_distract], -1)                  # [4,B,Tc,4]
    return np.transpose(dims, (1, 2, 0, 3))            # [B,Tc,4,4]


# --------------------------------------------------------------------------
# 7. 批打包（与 pack_batch 同一 Batch 契约，但向量化，供 1600 实例使用）
# --------------------------------------------------------------------------
def build_batch(configs, tree=TREE, features=FEATURES):
    S = stack_configs(configs)
    B = S.B
    law_ctx = chance_law(S, features.ctx_a, features.ctx_op, features.ctx_t)
    chance = law_ctx[:, features.ch_ctx]                       # [B,n_chance,3]
    chance = torch.from_numpy(chance.reshape(B, -1)).to(torch.float64)
    mask = torch.zeros((B, len(tree.histories), tree.width), dtype=torch.bool)
    if tree is TREE_WINDOW:
        info = torch.from_numpy(_window_info_mask(S, tree))
        dn = tree.decision_nodes
        mask[:, dn] = info[:, tree.infoset_id[dn]]
    else:
        mask[:, tree.decision_nodes] = torch.from_numpy(decision_mask(S, features))
    u = torch.from_numpy(terminal_utility(S, features).astype(np.float64))
    return S, Batch(chance, mask, u)


def policy_from_array(policy, tree=TREE):
    """把 [B, n_infosets, width] 转成求解器策略张量。"""
    return torch.from_numpy(np.asarray(policy, dtype=np.float64))


__all__ = [name for name in dir() if not name.startswith("_")]
