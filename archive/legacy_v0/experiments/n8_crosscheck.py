"""(N=3, T=3, K=3) 前置精确度对拍闸门：新向量化 MCCFR vs 旧 Tabular 精确 CFR+。

完整历史键值（compile_tree 默认 get_infoset_id = H_t），零方差全支撑枚举，
保证新引擎与 tabular 的行为策略、4 维效用可直接逐元素比较。
达标 (<1e-3) 后写入 reruns/megumi_n8_t8/audit_manifest.json 才放行 N=8。
"""
import json
from pathlib import Path

import numpy as np
import torch

from core.efg_compiler import CHANCE, TERMINAL, compile_tree, pack_batch
from solvers.batched_cfr import prepare, solve, evaluate
from solvers.mccfr_trajectory import build_exact_trajectories, exact_trajectory_cfr
from experiments import _academic_gates as G

OUT = Path(__file__).resolve().parents[1] / "reruns" / "megumi_n8_t8"
NP, TP, KP, DP = 3, 3, 3, 4
WEIGHTS = torch.tensor([[1.0, 0.3, 0.2, -0.1]] * NP, dtype=torch.float64)


class Setting:
    def __init__(self, fidelity=0.65, tight=False):
        self.fidelity = fidelity
        self.tight = tight


def _kernel(cfg):
    z = ((KP * cfg.fidelity - 1.0) / (KP - 1.0)) ** (1.0 / 3.0)
    return z * np.eye(KP) + (1.0 - z) * np.ones((KP, KP)) / KP


def chance(history, cfg):
    a = history[-1] if len(history) else 0
    row = _kernel(cfg)[int(a) % KP]
    return {(k,): float(row[k]) for k in range(KP)}


def expand(history):
    L = len(history)
    if L >= 2 * TP:
        return TERMINAL, ()
    if L % 2 == 0:
        return L // 2, (0, 1, 2)
    return CHANCE, tuple(chance(history, Setting()).keys())


def legal(history, cfg):
    # 决策期 2（最后一个玩家）在紧约束配置下禁用最高成本动作
    if len(history) == 4 and cfg.tight:
        return (True, True, False)
    return (True, True, True)


def utility(history, cfg):
    acts = [int(history[2 * t]) for t in range(TP)]
    sigs = [int(history[2 * t + 1][0]) for t in range(TP)]
    # 4 维效用：胜负 / 剩余资源 / 稳定度 / 分流占比
    u = np.zeros((NP, DP))
    for p in range(NP):
        win = (1.0 if acts[p] == max(acts) else 0.0) / max(1, acts.count(max(acts)))
        u[p] = [win, 1.0 - 0.1 * acts[p], float(sigs[p] == acts[p]),
                0.25 * float(acts[p] == 2)]
    return u.tolist()


def exact_fixture():
    tree = compile_tree(NP, expand)
    cfgs = [Setting(0.65), Setting(0.80, tight=True)]
    batch = pack_batch(tree, cfgs, chance, legal, utility)
    return tree, batch, WEIGHTS


def run_crosscheck(device="cuda", iterations=600, check_every=25, verbose=True, output=None):
    destination = Path(output) if output is not None else OUT
    destination.mkdir(parents=True, exist_ok=True)
    tree, batch, _ = exact_fixture()
    g = prepare(tree, batch, device)
    # tolerance=0 -> full fixed iteration count for BOTH solvers (no early stop),
    # so the comparison is iteration-for-iteration, not tuned to a certificate.
    tab = solve(g, WEIGHTS, iterations=iterations, check_every=check_every,
                tolerance=0.0)
    ex = build_exact_trajectories(tree, batch, WEIGHTS, device=device)
    traj = exact_trajectory_cfr(ex, iterations=iterations, check_every=check_every)

    pi_t = tab.policy.double().cpu()
    pi_x = traj["policy"].double().cpu()
    u_t = tab.utilities.double().cpu()
    u_x = traj["utilities"].double().cpu()
    max_pi = float((pi_t - pi_x).abs().max().item())
    max_u = float((u_t - u_x).abs().max().item())
    verdict = G.gate_crosscheck(max_pi, max_u, raise_on_fail=False)
    payload = {
        "gate": "pre_flight_mccfr_vs_tabular_crosscheck",
        "STATUS": verdict["STATUS"], "N": NP, "T": TP, "K": KP,
        "D_utility_dims": DP,
        "infoset_key": "full_history_H_t (compile_tree default)",
        "trajectory_mode": "zero_variance_full_support_enumeration",
        "n_trajectories": traj["trajectory_count"],
        "n_terminal_nodes": len(tree.terminal_nodes),
        "n_infosets": traj["infosets"], "perfect_recall": tree.perfect_recall,
        "tree_nodes": len(tree.histories), "batch_configs": len(batch.chance_probs),
        "iterations": iterations, "check_every": check_every,
        "tabular_exploitability_max": float(tab.certificate.exploitability.max().item()),
        "tabular_epsilon_max": float(tab.certificate.epsilon.max().item()),
        "max_policy_abs_error": max_pi, "max_utility_abs_error": max_u,
        "tolerance": G.CROSSCHECK_MAX_ERROR,
        "device": device, "weights": WEIGHTS.tolist(),
        "verdict": verdict,
        "sha256": {},
    }
    (destination / "crosscheck_details.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps({k: payload[k] for k in
                          ("STATUS", "n_trajectories", "n_infosets", "max_policy_abs_error",
                           "max_utility_abs_error", "tabular_exploitability_max")},
                         ensure_ascii=False, indent=2))
    if verdict["STATUS"] != "PASS":
        raise G.AcademicGateError("pre_flight_crosscheck", payload)
    return payload


if __name__ == "__main__":
    run_crosscheck()
