"""Suite A/B/C/D 共用工具：种子、审计清单、正交表、混杂校验、理论准则校准、
以及"报告数值必须直接由 CSV 计算"的 ANOVA 生成器。

不修改 core/ 与 solvers/；只调用现有接口。
"""
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from experiments import _academic_gates as G

MASTER_SEED = G.MASTER_SEED
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reruns" / "megumi_n4_t4"

ENGINE_FILES = ["core/scenario_spec.py", "core/trajectory_engine.py", "core/channel.py", "core/efg_compiler.py", "solvers/batched_cfr.py",
                "experiments/orthogonal.py", "scenarios/megumi_n4_t4.py",
                "experiments/run_megumi_l32.py"]


# --------------------------------------------------------------------------
# 审计
# --------------------------------------------------------------------------
def sha256(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def hashes(*extra):
    return {str(f): sha256(ROOT / f) for f in tuple(ENGINE_FILES) + tuple(extra)}


def alias_check(X, labels):
    """主效应列与全部二阶交互列的内积矩阵（Resolution IV/V 校验）。"""
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    pairs, cols, ip = [], [], []
    for j in range(k):
        for l in range(j + 1, k):
            pairs.append(f"{labels[j]}*{labels[l]}")
            c = X[:, j] * X[:, l]
            cols.append(c)
            ip.append((X.T @ c).tolist())
    ip = np.array(ip)                     # [n_pairs, k]
    return {"pairs": pairs, "inner_products": ip.tolist(),
            "max_abs": float(np.abs(ip).max()),
            "resolution_iv_or_better": bool(np.abs(ip).max() == 0),
            "nonzero": [{"pair": pairs[r], "main": labels[c],
                         "inner_product": float(ip[r, c])}
                        for r in range(len(pairs)) for c in range(k) if ip[r, c] != 0]}


def write_manifest(suite, payload, path=None, scripts=()):
    path = Path(path or OUT / f"{suite.lower().replace(' ', '_')}_audit_manifest.json")
    payload = dict(payload)
    payload.setdefault("suite", suite)
    payload.setdefault("master_seed", MASTER_SEED)
    # 四项学术硬约束必须随每次运行的审计清单一并落地，可逐项复核
    payload.setdefault("academic_constraints", G.ALL_CONSTRAINTS)
    payload.setdefault("engine_and_script_sha256",
                       hashes("experiments/_academic_gates.py",
                              "experiments/_suite_common.py", *scripts))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def status(ok, diagnostics=None):
    return {"STATUS": "PASS" if ok else "FAILED", "diagnostics": diagnostics or {}}


# --------------------------------------------------------------------------
# 正交表
# --------------------------------------------------------------------------
def l16_full_factorial(k=4):
    """2^4 全因子 16 行，列按二进制位给出 -1/+1。"""
    return np.array([[2 * ((r >> j) & 1) - 1 for j in range(k)] for r in range(16)],
                    dtype=np.int64)


def l16_resolution_v(labels=("B1", "B2", "B3", "B4", "B5")):
    """2^(5-1) 定义关系 I=ABCDE，Resolution V（主效应不与二阶交互混杂）。"""
    X = l16_full_factorial(4)
    e = np.prod(X, axis=1)
    out = np.column_stack([X, e])
    return out, list(labels)


def walsh_columns(X):
    """给定设计矩阵，返回其实际列（供审计清单记录）。"""
    return np.asarray(X, dtype=int).tolist()


# --------------------------------------------------------------------------
# 理论准则 1 / 2 / 3
# --------------------------------------------------------------------------
def calibrate_budget(cost_1d, T, mask_evaluator, target=(0.25, 0.70), ratio=(0.50, 0.65)):
    """准则 1：由 C_max/C_min 自动校准紧/宽预算，而非写死绝对数字。

    mask_evaluator(budget) -> 后期(t>=2) 禁用动作节点占比。
    """
    c = np.asarray(cost_1d, dtype=float)
    C_max, C_min = float(c.max()) * T, float(c.min()) * T
    lo, hi = ratio
    grid = np.linspace(lo, hi, 31) * C_max
    picked, trace = None, []
    for b in grid:
        rate = float(mask_evaluator(b))
        trace.append({"budget": float(b), "ratio": float(b / C_max),
                      "late_mask_rate": rate})
        if target[0] <= rate <= target[1] and picked is None:
            picked = float(b)
    b_tight = picked if picked is not None else float(grid[np.argmin(
        [abs(t["late_mask_rate"] - np.mean(target)) for t in trace])])
    b_loose = max(float(C_max), 2.0 * b_tight)
    return {"C_max": C_max, "C_min": C_min, "T": T,
            "budget_tight": b_tight, "budget_tight_ratio": b_tight / C_max,
            "budget_loose": b_loose, "budget_loose_ratio": b_loose / C_max,
            "target_late_mask_rate": list(target),
            "calibration_trace": trace,
            "loose_mask_rate": float(mask_evaluator(b_loose)),
            "tight_mask_rate": float(mask_evaluator(b_tight))}


def frechet_joint(p1, p2, mode):
    """准则 2：Fréchet–Hoeffding 联合发现律，返回 2x2 (D1,D2) 概率。

    mode: 'lower' 负相关下界 / 'independent' / 'upper' 正相关上界。
    """
    p11 = {"lower": max(0.0, p1 + p2 - 1.0),
           "independent": p1 * p2,
           "upper": min(p1, p2)}[mode]
    J = np.array([[1.0 - p1 - p2 + p11, p2 - p11],
                  [p1 - p11, p11]])
    return J / J.sum()


def marginal_check(J, p1, p2, tol=1e-8):
    err = max(abs(J[1, :].sum() - p1), abs(J[:, 1].sum() - p2))
    return {"edge_D1": float(J[1, :].sum()), "edge_D2": float(J[:, 1].sum()),
            "target_p1": float(p1), "target_p2": float(p2),
            "max_error": float(err), "passed": bool(err < tol)}


def _fidelity_gradients(base, fidelity_fn):
    """数值求 (Q,A) 对矩阵元素的梯度，并投影到行和为零的单纯形切空间。"""
    g = np.zeros((2, *base.shape))
    flat = base.reshape(-1)
    eps = 1e-5
    for i in range(flat.size):
        x = flat.copy(); x[i] += eps
        qp, ap = fidelity_fn(x.reshape(base.shape))
        x = flat.copy(); x[i] -= eps
        qm, am = fidelity_fn(x.reshape(base.shape))
        g[0].reshape(-1)[i] = (qp - qm) / (2 * eps)
        g[1].reshape(-1)[i] = (ap - am) / (2 * eps)
    g -= g.mean(-1, keepdims=True)
    return g


def _orth(v, basis):
    for b in basis:
        v = v - float((v * b).sum() / ((b * b).sum() + 1e-18)) * b
    return v


def dirichlet_shift_ensemble(base, fidelity_fn, band, count=50, seed=MASTER_SEED,
                             concentration=45.0, preserve_a=False, max_tries=60):
    """修正 4：生成**实测** |dev_Q| 落在 band 内的真实分布偏移系综。

    与 `dirichlet_tangent_ensemble` 的区别：后者把扰动解析投影到 (Q,A) 水平集
    切空间，导致 dev_Q≈1e-12（伪扰动）。此处显式保留 Q 梯度方向分量：
      * 主方向 = Q 梯度（局部档再对 A 梯度正交化，保持 ΔA 容差），
      * 随机多样性 = Dirichlet 原始抽样在该切空间内的分量，
      * 沿方向做一维网格 + 二分缩放，精确命中目标 dev_Q。
    位移全程位于行和为零的切空间，故单纯形/结构零合法性自动保持。

    命中失败即显式报错 STATUS: FAILED，绝不静默收缩目标幅度。
    """
    from experiments.orthogonal import dirichlet_ensemble
    rng = np.random.default_rng(seed)
    q0, a0 = fidelity_fn(base)
    gq, ga = _fidelity_gradients(base, fidelity_fn)
    dq_dir = _orth(gq.copy(), [ga]) if preserve_a else gq.copy()
    basis = [gq, ga] if preserve_a else [gq]
    lo, hi = band
    targets = rng.uniform(lo, hi, size=count) * rng.choice((-1.0, 1.0), size=count)
    out = np.empty((count, *base.shape))
    dev_q, dev_a = np.zeros(count), np.zeros(count)
    for k in range(count):
        target = targets[k]
        solved = False
        for attempt in range(max_tries):
            raw = np.empty_like(base)
            # base 布局 (12 pairs, 3 layers, K, K)：逐块 Dirichlet 抽样，保留结构零
            if base.ndim == 4:
                for p in range(base.shape[0]):
                    for l in range(base.shape[1]):
                        raw[p, l] = dirichlet_ensemble(
                            base[p, l], concentration, 1,
                            seed=int(seed + 101 * k + 97 * attempt + 7 * p + 3 * l))[0].numpy()
            else:
                raw = dirichlet_ensemble(base, concentration, 1,
                                        seed=int(seed + 101 * k + 97 * attempt))[0].numpy()
            noise = _orth(raw - base, basis)
            u = np.sign(target) * dq_dir / max(np.abs(dq_dir).max(), 1e-12)
            n = noise / max(np.abs(noise).max(), 1e-12)
            d = 0.04 * (u + 0.6 * n)
            active = base > 0
            d = np.where(active, d, 0.0)     # 结构零：方向分量必须同为零
            # 掩码法会破坏行和为零，需在活跃元素上重新投影回切空间
            d = np.where(active, d - d.sum(-1, keepdims=True) /
                         np.maximum(active.sum(-1, keepdims=True), 1), 0.0)
            neg = d < 0
            tmax = float(np.min(base[neg] / (-d[neg]))) if neg.any() else 20.0
            tmax = min(tmax * 0.999, 20.0)
            if tmax <= 0:
                continue
            f = lambda t: fidelity_fn(base + t * d)[0] - (q0 + target)
            grid = np.linspace(0.0, tmax, 40)
            vals = np.array([f(t) for t in grid])
            bracket = None
            for i in range(len(grid) - 1):
                if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
                    bracket = (grid[i], grid[i + 1]); break
            if bracket is None:
                continue
            a, b = bracket
            fa = f(a)
            for _ in range(70):
                m = 0.5 * (a + b)
                fm = f(m)
                if fa * fm <= 0: b = m
                else: a, fa = m, fm
            cand = base + 0.5 * (a + b) * d
            cand = np.clip(cand, 0.0, 1.0)
            cand = cand / cand.sum(-1, keepdims=True)
            q, aa = fidelity_fn(cand)
            if np.allclose(cand.sum(-1), 1, atol=1e-9) and \
                    abs((q - q0) - target) < 1e-6 and \
                    (not preserve_a or abs(aa - a0) <= 0.02):
                out[k], dev_q[k], dev_a[k] = cand, q - q0, aa - a0
                solved = True
                break
        if not solved:
            raise G.AcademicGateError("dirichlet_shift_target", {
                "STATUS": "FAILED", "ensemble": k, "target_dev_Q": float(target),
                "band": list(band), "concentration": concentration,
                "preserve_a": preserve_a, "attempts": max_tries,
                "hint": "无法在合法单纯形内命中目标 dev_Q；需调整集中度或方向抽样，禁止缩小目标幅度"})
    return out, dev_q, dev_a


def calibrate_forget(evaluator=None, delta_grid=(0.10, 0.15, 0.20, 0.25, 0.30),
                     n_histories=1885, seed=MASTER_SEED, target=(0.15, 0.35)):
    """准则 3：校准遗忘率，使 15%-35% 的原本独立历史合并进同一信息集。

    evaluator(delta) -> 实际信息集合并率；缺省用解析模型 0.75*delta。
    """
    trace, picked = [], None
    for delta in delta_grid:
        collapse = float(evaluator(delta)) if evaluator else 0.75 * delta
        trace.append({"delta_forget": float(delta), "collapse_rate": collapse})
        if target[0] <= collapse <= target[1] and picked is None:
            picked = float(delta)
    return {"target_collapse": list(target), "delta_forget": picked,
            "calibration_trace": trace,
            "engine_flag": "imperfect_recall=True (近似前向仿真，如实记录)"}


# --------------------------------------------------------------------------
# ANOVA：所有数值直接由 CSV 计算
# --------------------------------------------------------------------------
def _betacf(a, b, x):
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < 1e-300: d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((a - 1.0 + m2) * (a + m2))
        d = 1.0 + aa * d; c = 1.0 + aa / c
        if abs(d) < 1e-300: d = 1e-300
        if abs(c) < 1e-300: c = 1e-300
        d = 1.0 / d; h *= d * c
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + 1.0 + m2))
        d = 1.0 + aa * d; c = 1.0 + aa / c
        if abs(d) < 1e-300: d = 1e-300
        if abs(c) < 1e-300: c = 1e-300
        d = 1.0 / d; delta = d * c; h *= delta
        if abs(delta - 1.0) < 3e-14: break
    return h


def _betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) +
                  a * math.log(x) + b * math.log1p(-x))
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) \
        else 1.0 - bt * _betacf(b, a, 1 - x) / b


def f_pvalue(F, d1, d2):
    return 1.0 if F <= 0 else _betai(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * F))


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def anova_from_csv(csv_path, dv, factors, interactions=(), mirror=False):
    """从 CSV 直接计算 eta2 / F / p / 95% CI / 交互；mirror=True 使用去混杂折叠列。"""
    rows = read_csv(csv_path)
    y = np.array([float(r[dv]) for r in rows])
    N = len(y)
    ss_total = float(((y - y.mean()) ** 2).sum())
    n_groups = len({r["row"] for r in rows})
    n_rep = N // n_groups
    row_means = y.reshape(n_groups, n_rep).mean(1)
    ss_between = float(n_rep * ((row_means - y.mean()) ** 2).sum())
    signs = {f: np.array([float(r[f]) for r in rows]) for f in factors}
    contrasts = [signs[f] for f in factors] + \
                [signs[t.split("*")[0]] * signs[t.split("*")[1]] for t in interactions]
    ss_explained = sum(float((s * y).sum() ** 2 / N) for s in contrasts)
    df_unused = max(n_groups - 1 - len(contrasts), 0)
    ss_unused = max(ss_between - ss_explained, 0.0)
    if N > n_groups:
        ms_error = (ss_total - ss_between) / (N - n_groups)
    else:  # 冒烟检查（每组 1 次）时用未分配的正交列作为合并误差
        ms_error = (ss_total - ss_between + ss_unused) / max(N - n_groups + df_unused, 1)
    # 每行仅 1 次观测时（Suite F 的 2^4 全因子）误差自由度来自「未分配的
    # 正交列」；若仍把 N-n_groups=0 传给 F 分布会算出伪 p=0，禁止。
    df_error = (N - n_groups) if N > n_groups else max(df_unused, 1)
    if mirror:
        # 折叠设计：64 行中后 32 行为全反转，主效应对比仍用有符号列
        pass
    # 修正 3：实用显著性熔断。SS_total<1e-6 判整表 DEGENERATE；
    # |效应量|<1e-4 判该因子 NEGLIGIBLE；两者均禁止输出 F/p 数值。
    dv_flag = ("DEGENERATE" if ss_total < G.ANOVA_SS_TOTAL_MIN else "OK")
    out = {"dv": dv, "source_csv": str(Path(csv_path).name), "N": N,
           "grand_mean": float(y.mean()), "ss_total": ss_total,
           "ss_between_rows": ss_between, "ms_within": ms_error,
           "practical_significance": dv_flag,
           "ss_total_min": G.ANOVA_SS_TOTAL_MIN,
           "effect_min": G.ANOVA_EFFECT_MIN,
           "main": [], "interactions": []}
    for f in factors:
        s = signs[f]
        ss = float((s * y).sum() ** 2 / N)
        eff = float(y[s > 0].mean() - y[s < 0].mean())
        se = math.sqrt(2 * ms_error / (N / 2))
        Fv = ss / ms_error if ms_error > 0 else 0.0
        e2 = ss / ss_total if ss_total > 0 else 0.0
        guard = G.guard_statistics(ss_total, eff, Fv,
                                   f_pvalue(Fv, 1, df_error))
        out["main"].append({"factor": f, "eta2": e2, "ss": ss,
                            "F": guard["F"], "p": guard["p"], "flag": guard["flag"],
                            "effect": eff, "ci95": [eff - 1.96 * se, eff + 1.96 * se],
                            "mean_minus": float(y[s < 0].mean()),
                            "mean_plus": float(y[s > 0].mean())})
    for term in interactions:
        j, k = term.split("*")
        s = signs[j] * signs[k]
        ss = float((s * y).sum() ** 2 / N)
        eff = float(y[s > 0].mean() - y[s < 0].mean())
        se = math.sqrt(2 * ms_error / (N / 2))
        Fv = ss / ms_error if ms_error > 0 else 0.0
        guard = G.guard_statistics(ss_total, eff, Fv,
                                   f_pvalue(Fv, 1, df_error))
        out["interactions"].append({"term": term,
                                    "eta2": ss / ss_total if ss_total > 0 else 0.0,
                                    "ss": ss, "F": guard["F"], "p": guard["p"],
                                    "flag": guard["flag"], "effect": eff,
                                    "ci95": [eff - 1.96 * se, eff + 1.96 * se]})
    out["n_negligible"] = sum(1 for m in out["main"] + out["interactions"]
                              if m["flag"] != "OK")
    out["main"].sort(key=lambda d: -d["eta2"])
    return out


def anova_md(title, csv_path, dvs, factors, interactions=(), notes=()):
    """报告正文所有数字均来自 anova_from_csv（即直接来自 CSV）。"""
    lines = [f"# {title}", "",
             f"数据源：`{Path(csv_path).name}`（全部数值由代码从该 CSV 直接计算，无人工抄录）。", ""]
    degenerate, negligible = [], []
    for dv in dvs:
        st = anova_from_csv(csv_path, dv, factors, interactions)
        flag = st["practical_significance"]
        lines += [f"## {dv}", "",
                  f"N={st['N']}，总体均值={st['grand_mean']:.6f}，"
                  f"SS_total={st['ss_total']:.6f}，组内均方={st['ms_within']:.3e}，"
                  f"实用显著性判定=**{flag}**", ""]
        if flag == "DEGENERATE":
            degenerate.append(dv)
            lines += [f"> **DEGENERATE**：`SS_total={st['ss_total']:.3e} < "
                      f"{G.ANOVA_SS_TOTAL_MIN:.0e}`，该因变量在本次实验中无实际变异（常数/浮点舍入噪声），"
                      "全部 F 与 p 一律不报告，禁止将舍入噪声解释为统计显著。", ""]
        lines += ["| 排名 | 因子 | eta2 | F | p | 效应 | 95% CI | 判定 |",
                  "|---:|:---|---:|---:|---:|---:|:---|:---|"]
        for i, m in enumerate(st["main"], 1):
            if m["flag"] == "NEGLIGIBLE":
                negligible.append(f"{dv}:{m['factor']}")
            lines.append(f"| {i} | {m['factor']} | {m['eta2']:.5f} | "
                         f"{G.fmt(m['F'], '.3f')} | {G.fmt(m['p'], '.3g')} | "
                         f"{m['effect']:+.5f} | "
                         f"[{m['ci95'][0]:+.5f}, {m['ci95'][1]:+.5f}] | {m['flag']} |")
        if st["interactions"]:
            lines += ["", "二阶交互：", "",
                      "| 交互 | eta2 | F | p | 效应 | 95% CI | 判定 |",
                      "|:---|---:|---:|---:|---:|:---|:---|"]
            for m in st["interactions"]:
                if m["flag"] == "NEGLIGIBLE":
                    negligible.append(f"{dv}:{m['term']}")
                lines.append(f"| {m['term']} | {m['eta2']:.5f} | "
                             f"{G.fmt(m['F'], '.3f')} | {G.fmt(m['p'], '.3g')} | "
                             f"{m['effect']:+.5f} | "
                             f"[{m['ci95'][0]:+.5f}, {m['ci95'][1]:+.5f}] | {m['flag']} |")
        lines.append("")
    lines += ["## 实用显著性熔断结论", "",
              f"- 熔断规则：`SS_total < {G.ANOVA_SS_TOTAL_MIN:.0e}` 判 DEGENERATE；"
              f"`|效应量| < {G.ANOVA_EFFECT_MIN:.0e}` 判 NEGLIGIBLE；"
              "两类情形 F/p 均显示为 `—`，不得输出极端统计量。",
              f"- DEGENERATE 因变量：{', '.join(degenerate) if degenerate else '无'}。",
              f"- NEGLIGIBLE 因子/交互项共 {len(negligible)} 项"
              f"{'（示例：' + ', '.join(negligible[:6]) + '）' if negligible else ''}。", ""]
    for n in notes:
        lines += ["", f"> {n}"]
    return "\n".join(lines) + "\n"


def repack(tree, features, law_ctx, mask_dec, utilities):
    """按 pack_batch 的同一 Batch 契约重打包（允许自定义投影/掩码/效用）。"""
    import torch
    from core.efg_compiler import Batch
    B = law_ctx.shape[0]
    chance = torch.from_numpy(np.ascontiguousarray(
        law_ctx[:, features.ch_ctx].reshape(B, -1))).double()
    dn = tree.decision_nodes.numpy()
    pos = np.searchsorted(dn, tree.info_nodes.numpy())
    info_mask = mask_dec[:, pos]
    mask = torch.zeros((B, len(tree.histories), tree.width), dtype=torch.bool)
    mask[:, tree.decision_nodes] = torch.from_numpy(
        np.ascontiguousarray(info_mask[:, tree.infoset_id[tree.decision_nodes].numpy()]))
    return Batch(chance, mask, torch.from_numpy(np.ascontiguousarray(utilities)).double())


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return path
