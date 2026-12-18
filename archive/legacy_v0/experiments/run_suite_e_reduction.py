"""Suite E：命题 1 约简边界与规模外推（论文 3.3/3.4 节实证闭环）。

规模网格 N∈{8,16,24} × T∈{8,16,24}，**全员自适应策略共享、禁止木桩**：
每个主体都从同类共享的 MCCFR 策略表采样动作。在同源随机种子下，把
「完整模型」与论文第 3.4 节三类约简操作逐一对比：

  R1 drop_D       删除旁观者 D 的广播/接收路径
  R2 merge_stats  合并同类主体统计量（逐人信号 -> 组内充分统计量）
  R3 compress_Z   有限维状态压缩 Z_t（更少 bucket 的充分统计量编码）
  R4 all          三类同时开启

报告：终局分布 KL 散度、4 维效用偏差、GPU 加速比，以及帕累托边界。
所有数值由代码从评估结果计算；有限样本接近**不**被表述为分布等价证明。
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
from scenarios import megumi_n8_t8 as S
from solvers.mccfr_trajectory import InfosetCodec, VectorMCCFR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reruns" / "megumi_n8_t8"
GRID_N, GRID_T = (8, 16, 24), (8, 16, 24)
REDUCTIONS = ("none", "drop_D", "merge_stats", "compress_Z", "all")
REDUCTION_SEMANTICS = {
    "none": "完整模型（对照）",
    "drop_D": "约简①：删除旁观者 D 的广播/接收路径",
    "merge_stats": "约简②：合并同类主体统计量（逐人信号 -> 组均值）",
    "compress_Z": "约简③：有限维状态压缩 Z_t（B/H/S/M = 2/2/1/2）",
    "all": "约简①②③同时开启",
}
EVAL_L = 4096
TRAIN_L = 1024
E_ITER = 60
K = 4


class ScalingEnv:
    """Vectorised N/T-scalable trajectory environment with reduction switches.

    Interface-compatible with ``VectorMCCFR`` (C=1, G=3 shared strategy groups,
    bounded sufficient-statistic infosets, CRN replay view).
    """

    def __init__(self, N, T, reduction="none", *, device="cuda", L=EVAL_L,
                 seed=G.MASTER_SEED, dtype=torch.float64):
        self.N, self.T, self.K, self.reduction = N, T, K, reduction
        self.device, self.dtype = torch.device(device), dtype
        self.P, self.D, self.G, self.A, self.C = N, 4, 3, 5, 1
        self.seed = int(seed)
        compress = reduction in ("compress_Z", "all")
        self.codec = InfosetCodec(3, T, K,
                                  n_budget_buckets=2 if compress else 4,
                                  n_trust_buckets=2 if compress else 4,
                                  n_shock_buckets=1 if compress else 3,
                                  n_meta=2 if compress else 3)
        self.I = self.codec.size
        gp = torch.zeros(N, dtype=torch.long)
        gp[0], gp[1] = 0, 1
        gp[2:4] = 0                      # R1,R2 与 A 同类（suitors）
        gp[4:] = 2                       # bystanders
        self.group_of_player = gp.to(self.device)
        self.b0 = torch.tensor([12.0, 12.0], dtype=dtype, device=self.device)
        self.cost = torch.zeros((3, 5, 2), dtype=dtype, device=self.device)
        self.cost[0] = torch.as_tensor(S.COST2, dtype=dtype, device=self.device)
        self.cost[1] = torch.tensor([[1., 1.], [1., 1.], [1., 1.], [0., 0.], [0., 0.]],
                                    dtype=dtype, device=self.device)
        self.cost[2] = torch.tensor([[1., .5], [1., .5], [0., 0.], [0., 0.], [0., 0.]],
                                    dtype=dtype, device=self.device)
        # visibility by (sender group, receiver group)
        self.pvis = torch.tensor([[.475, .55, .35], [.55, .30, .45],
                                  [.625, .45, .30]], dtype=dtype, device=self.device)
        z = ((K * 0.65 - 1.0) / (K - 1.0)) ** (1.0 / 3.0)
        self.comp = torch.as_tensor(S.iso_kernel(z, K), dtype=dtype, device=self.device)
        self.out_signal = torch.zeros((3, 3, 5), dtype=torch.long)
        for gj in range(3):
            for gi in range(3):
                base = 1 if gi == 1 else (2 if gi == 2 else 1)
                for a in range(5):
                    self.out_signal[gj, gi, a] = min(K - 1, (base + a) % K)
        self.out_signal = self.out_signal.to(self.device)
        self.wplayer = torch.zeros((N, 4), dtype=dtype, device=self.device)
        for p in range(N):
            g = int(gp[p])
            self.wplayer[p] = torch.tensor(
                [1.0, .3, .2, -.1] if g == 0 else
                ([.3, .1, 1.0, -.1] if g == 1 else [0., .1, .2, 1.0]),
                dtype=dtype, device=self.device)
        # 约简的真实计算边界：drop_D 直接删掉旁观者 sender 通道（张量降维），
        # merge_stats 把逐人 sender 压成 3 组充分统计量。不是「置零假装约简」。
        drop = reduction in ("drop_D", "all")
        self.merge = reduction in ("merge_stats", "all")
        self.sender_idx = torch.tensor(
            [p for p in range(N) if not (drop and int(gp[p]) == 2)],
            dtype=torch.long, device=self.device)
        sgroup = self.group_of_player[self.sender_idx]
        self.sender_group = sgroup
        self.sender_rep = (torch.arange(3, dtype=torch.long, device=self.device)
                           if self.merge else sgroup)
        self.j = int(self.sender_rep.numel())
        lst = self.sender_idx.tolist()
        self.su_pos = None if self.merge else [lst.index(p) for p in (0, 2, 3)]
        self.self_mask = (None if self.merge else
                          (torch.arange(N, device=self.device)[:, None] ==
                           self.sender_idx[None, :]))
        self.drop = drop
        self.legal = self._build_legal()
        self.run_of_cfg = torch.zeros(1, dtype=torch.long, device=self.device)
        self.n_runs = 1
        self.set_trajectories(L, seed=self.seed)

    def _build_legal(self):
        B, H, Sh, M = self.codec.B, self.codec.H, self.codec.S, self.codec.M
        O, T = self.codec.n_obs, self.codec.T
        i = torch.arange(self.I, dtype=torch.long)
        bb = (i // (M * Sh * H)) % B
        g = i // (M * Sh * H * B * O * T)
        ratio = (bb.double() + .5) / B
        avail = ratio[:, None] * self.b0.cpu()[None, :]
        legal = torch.zeros((1, self.G, self.I, self.A), dtype=torch.bool)
        for gg in range(self.G):
            ok = (self.cost.cpu()[gg][None, :, :] <= avail[:, None, :]).all(-1)
            ok[:, (5, 3, 2)[gg]:] = False
            ok[:, 0] = True
            legal[0, gg] = ok & (g == gg)[:, None]
        return legal.to(self.device)

    CRN_KEYS = ("u_act", "u_obs", "u_disc", "u_noise", "cfg", "forced_t", "forced_p")

    def set_trajectories(self, L, seed=None):
        self.L0 = int(L)
        g = torch.Generator(device="cpu").manual_seed(int(seed if seed is not None else self.seed))
        rnd = lambda *s: torch.rand(*s, generator=g, dtype=self.dtype).to(self.device)
        self._crn = {"u_act": rnd(self.L0, self.T, self.N),
                     "u_obs": rnd(self.L0, self.T, self.N),
                     "u_disc": rnd(self.L0, self.T, self.N),
                     "u_noise": rnd(self.L0, self.T, self.N),
                     "cfg": torch.zeros(self.L0, dtype=torch.long, device=self.device),
                     "forced_t": torch.randint(self.T, (self.L0,), generator=g).to(self.device),
                     "forced_p": torch.randint(self.N, (self.L0,), generator=g).to(self.device)}
        self.set_view(getattr(self, "view_mode", "base"))

    def set_view(self, mode):
        self.view_mode = mode
        if mode == "base":
            for k, v in self._crn.items():
                setattr(self, k, v)
            self.L, self.replay_action = self.L0, None
        elif mode == "replay":
            A = self.A
            for k, v in self._crn.items():
                setattr(self, k, v.repeat(A, *([1] * (v.ndim - 1))))
            self.L = A * self.L0
            self.replay_action = torch.arange(A, device=self.device).repeat_interleave(self.L0)
        else:
            raise ValueError(mode)
        self.lin = torch.arange(self.L, device=self.device)
        return self

    def _keys(self, t, last_obs, budget, trust, meta):
        L, N = self.L, self.N
        c = self.codec
        ratio = (budget / self.b0[None, None, :]).mean(-1).clamp(0, 1)
        bb = torch.clamp((ratio * c.B).long(), 0, c.B - 1)
        hb = torch.clamp((trust * c.H).long(), 0, c.H - 1)
        sb = torch.zeros_like(bb)
        g = self.group_of_player[None, :].expand(L, N)
        return c.encode(g, t, last_obs, bb, hb, sb, meta.clamp(0, c.M - 1))

    def simulate(self, policy, forced_action=None):
        L, N, T, Kk = self.L, self.N, self.T, self.K
        dev, dt = self.device, self.dtype
        gp = self.group_of_player
        g_recv = gp[None, :, None].expand(L, N, N)     # [L, i(receiver), j]
        g_send = gp[None, None, :].expand(L, N, N)     # [L, i, j(sender)]
        keys = torch.empty((L, T, N), dtype=torch.long, device=dev)
        acts = torch.empty((L, T, N), dtype=torch.long, device=dev)
        budget = self.b0[None, None, :].expand(L, N, 2).clone()
        trust = torch.full((L, N), .5, dtype=dt, device=dev)
        last_obs = torch.full((L, N), Kk, dtype=torch.long, device=dev)
        meta = torch.zeros((L, N), dtype=torch.long, device=dev)
        incl = torch.zeros((L, 3), dtype=dt, device=dev)
        stab = torch.zeros(L, dtype=dt, device=dev)
        distract = torch.zeros(L, dtype=dt, device=dev)
        respond = torch.zeros(L, dtype=dt, device=dev)
        mask_ev, mask_tot = torch.zeros(L, dtype=dt, device=dev), 0
        lock_ev = torch.zeros(L, dtype=dt, device=dev)
        for t in range(T):
            key = self._keys(t, last_obs, budget, trust, meta)
            legal = self.legal[0, gp[None, :].expand(L, N), key]       # [L,N,5]
            pa = (policy[0, gp[None, :].expand(L, N), key] * legal.to(dt))
            pa = pa / pa.sum(-1, keepdim=True).clamp_min(1e-300)
            a = (pa.cumsum(-1) < self.u_act[:, t][:, :, None]).sum(-1).clamp(0, self.A - 1)
            a = torch.where(torch.gather(legal, 2, a[:, :, None]).squeeze(2), a,
                            torch.zeros_like(a))
            if forced_action is not None:
                force = (self.forced_t[:, None] == t) & \
                        (self.forced_p[:, None] == torch.arange(N, device=dev)[None, :]) & \
                        legal[:, :, forced_action]
                a = torch.where(force, torch.full_like(a, forced_action), a)
            elif self.replay_action is not None:
                fa = self.replay_action[:, None].expand(L, N)
                force = (self.forced_t[:, None] == t) & \
                        (self.forced_p[:, None] == torch.arange(N, device=dev)[None, :]) & \
                        torch.gather(legal, 2, fa[:, :, None]).squeeze(2)
                a = torch.where(force, fa, a)
            keys[:, t], acts[:, t] = key, a
            self.codec.mark(key, gp[None, :].expand(L, N), dev)
            if t >= 2:
                mask_ev += (~legal).any(-1).any(-1).to(dt)
                mask_tot += 1
            # --- observation channel (M5-like three states) -----------------
            j = self.j
            g_recv_k = gp[None, :, None].expand(L, N, j)                # [L,i,j]
            g_send_k = self.sender_rep[None, None, :].expand(L, N, j)
            j0 = int(self.sender_idx.numel())
            g_recv_0 = gp[None, :, None].expand(L, N, j0)
            g_send_0 = self.sender_group[None, None, :].expand(L, N, j0)
            aj = a[:, None, :].index_select(2, self.sender_idx).expand(L, N, -1)
            vs = self.out_signal[g_send_0, g_recv_0, aj]                 # [L,i,j0]
            if self.merge:
                # 约简②：逐人信号 -> 同类主体组均值充分统计量（sender 维度压到 3）
                vg = torch.zeros((L, N, 3), dtype=dt, device=dev)
                for gg in range(3):
                    sel = (self.sender_group == gg).nonzero().flatten()
                    if len(sel):
                        vg[:, :, gg] = vs[:, :, sel].float().mean(2)
                vs = torch.round(vg).long().clamp(0, Kk - 1)
            pj = self.pvis[g_send_k, g_recv_k].clone()                   # [L,i,j]
            if self.self_mask is not None:
                pj = torch.where(self.self_mask[None], torch.zeros_like(pj), pj)
            if self.drop:
                # 约简①：旁观者 D 的接收路径也不保留
                pj = torch.where(g_recv_k == 2, torch.zeros_like(pj), pj)
            crowd = (a[:, 0:4] == 2).to(dt).mean(-1)                    # M1
            pj = (pj * (1.0 - .35 * crowd[:, None, None]) +
                  .25 * trust[:, :, None] * .175 * 4.0).clamp(.01, .995)
            kern = self.comp[vs]                                         # [L,i,j,K]
            w = pj / pj.sum(2, keepdim=True).clamp_min(1e-9)
            q = torch.einsum("lij,lijk->lik", w, kern)
            q = q / q.sum(-1, keepdim=True).clamp_min(1e-9)
            o = (q.cumsum(-1) < self.u_obs[:, t][:, :, None]).sum(-1).clamp(0, Kk - 1)
            detected = self.u_disc[:, t] < pj.mean(2).clamp(.02, .98)
            full = self.u_noise[:, t] < .60
            meta = torch.where(detected, torch.where(full, 2, 1), 0).long()
            last_obs = torch.where(detected & full, o, torch.full_like(o, Kk))
            # M inclination toward the 3 suitors
            contrib = ((o >= 2).to(dt)[:, :, None] *
                       w * (vs + 1).to(dt) / 4.0)[:, 1, :]               # [L,j]
            if self.merge:
                # 合并同类主体后个体身份不可分辨 -> 三个 suitor 槽同分布
                incl += contrib.mean(-1, keepdim=True).expand(-1, 3)
            else:
                incl += contrib[:, self.su_pos]
            # --- M2 2D resource settlement ----------------------------------
            cost = self.cost[gp[None, :].expand(L, N), a]
            resp = (a == 3) | (a == 4)
            gain = torch.zeros_like(cost)
            gain[..., 1] += resp.to(dt) * 1.2 + (a == 0).to(dt) * .4
            budget = (budget - cost + gain).clamp_min(0.)
            stab += (a[:, 1] != 0).to(dt)
            resp_su = resp[:, [0, 2, 3]].to(dt).mean(-1)
            distract += resp_su
            respond += resp_su
            if t > 0:
                lock_ev += ((last_obs[:, 0] == 0) | (last_obs[:, 0] == Kk)).to(dt)
            ev = torch.where(last_obs[:, 1] >= 2, 1.,
                             torch.where(last_obs[:, 1] == 0, -1., 0.))
            trust[:, 1] = (trust[:, 1] + torch.where(ev > 0, .04, -.20 * ev.abs())).clamp(0., 1.)
        inc = incl / (incl.sum(-1, keepdim=True).clamp_min(1e-9) + 1e-3)
        win = torch.softmax(3.0 * inc, -1)
        res = (budget / self.b0[None, None, :]).mean(-1).clamp(0, 1)
        st = (0.72 * stab / T +
              0.08 * respond * S.D_RESPONSE_FLOOR / 8).clamp(0, 1)
        u = torch.zeros((L, N, self.D), dtype=dt, device=dev)
        for k, p in enumerate([0, 2, 3]):
            u[:, p, 0] = win[:, k]
        u[:, :, 1] = res
        u[:, :, 2] = st[:, None].expand(L, N).clone()
        u[:, :, 3] = (distract / T + .25 * respond / T).clamp(0, 1)[:, None].expand(L, N).clone()
        fuse = torch.where(st < S.FUSE_STABILITY_THRESHOLD,
                           S.FUSE_PENALTY * (S.FUSE_STABILITY_THRESHOLD - st) ** 2,
                           torch.zeros_like(st))
        scores = (u * self.wplayer[None]).sum(-1) - fuse[:, None]
        ignore = (respond == 0).to(dt)
        bonus = .10 * S.D_RESPONSE_FLOOR * (1.0 - torch.exp(-respond * S.D_RESPONSE_FLOOR / .7)) \
            - .20 * ignore
        scores[:, 0:4] += bonus[:, None]
        return {"keys": keys, "actions": acts, "scores": scores, "utilities": u,
                "cfg": self.cfg, "forced_t": self.forced_t, "forced_p": self.forced_p,
                "win_share": win,
                "diagnostics": {"mask_rate": float((mask_ev / max(mask_tot, 1)).mean()),
                                "lock_rate": float((lock_ev / (T - 1)).mean()),
                                "u_win": float(u[:, 0, 0].mean()),
                                "u_distract": float(u[:, 0, 3].mean()),
                                "u_stab": float(u[:, 0, 2].mean()),
                                "u_res": float(u[:, 0, 1].mean())}}


def project_policy(pi_full, full_env, target_env):
    """把完整模型的共享策略表投影到压缩 Z_t 的编码空间（按 visited 键等权平均）。"""
    if target_env.I == full_env.I:
        return pi_full.clone()
    c0, c1 = full_env.codec, target_env.codec
    out = torch.zeros((1, target_env.G, target_env.I, target_env.A),
                      dtype=pi_full.dtype, device=pi_full.device)
    cnt = torch.zeros((1, target_env.G, target_env.I, 1),
                      dtype=pi_full.dtype, device=pi_full.device)
    vis = c0.visited
    if vis is None:
        return out + pi_full.mean(1, keepdim=True)
    for g in range(target_env.G):
        idx = vis[g].nonzero().flatten()
        if not len(idx):
            continue
        k = idx.long()
        m0 = c0.M * c0.S * c0.H
        b = (k // m0) % c0.B
        rest = k // (m0 * c0.B)
        obs = rest % c0.n_obs
        rest = rest // c0.n_obs
        t = rest % c0.T
        hb = torch.clamp(((k // (c0.M * c0.S)) % c0.H).float() *
                         c1.H / c0.H, 0, c1.H - 1).long()
        bb = torch.clamp(b.float() * c1.B / c0.B, 0, c1.B - 1).long()
        mc = torch.clamp((k % c0.M).float() * c1.M / c0.M, 0, c1.M - 1).long()
        kc = c1.encode(torch.full_like(k, g), t, obs, bb, hb,
                       torch.zeros_like(k), mc)
        out[0, g].index_add_(0, kc, pi_full[0, g, k])
        cnt[0, g].index_add_(0, kc, torch.ones((len(kc), 1), dtype=pi_full.dtype,
                                               device=pi_full.device))
    p = out / cnt.clamp_min(1.)
    p = p.masked_fill(~target_env.legal, 0)
    s = p.sum(-1, keepdim=True)
    fallback = target_env.legal.to(p.dtype)
    return torch.where(s > 0, p / s.clamp_min(1e-300),
                       fallback / fallback.sum(-1, keepdim=True).clamp_min(1.))


def terminal_distribution(ev, bins=4):
    """终局分布：winner(3) × u_res/u_stab/u_distract(各 bins) 的联合直方图。"""
    u = ev["utilities"][:, 0].double().cpu().numpy()
    win = ev["win_share"].double().cpu().numpy().argmax(1)
    code = win
    for d in range(3):
        b = np.clip((u[:, d + 1] * bins).astype(int), 0, bins - 1)
        code = code * bins + b
    n = 3 * bins ** 3
    h = np.bincount(code, minlength=n).astype(float) + 1e-9
    return h / h.sum(), u.mean(0)


def kl(p, q):
    return float((p * np.log(p / q)).sum())


def timed_simulate(env, pi, repeats=3):
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        ev = env.simulate(pi)
        if env.device.type == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)), ev


def run(device="cuda", fast=False, out_dir=None):
    global OUT
    if out_dir:
        OUT = Path(out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    for N in GRID_N:
        for T in GRID_T:
            seed = G.MASTER_SEED + 600000 + 101 * N + 7 * T
            full = ScalingEnv(N, T, "none", device=device, L=EVAL_L, seed=seed)
            solver = VectorMCCFR(full, device, EVAL_L, seed=seed,
                                 iterations=8 if fast else E_ITER,
                                 train_trajectories=TRAIN_L, mc_se_max=1e9,
                                 regret_discount=0.90)
            res = solver.solve()
            pi_full = res.policy                        # [1,3,I_full,5] 全员共享
            _, ev_full = timed_simulate(full, pi_full)
            p_full, u_full = terminal_distribution(ev_full)
            t_full = timed_simulate(full, pi_full)[0]
            sc_full = float(ev_full["scores"][:, 0].double().mean().item())
            for red in REDUCTIONS:
                env = full if red == "none" else ScalingEnv(
                    N, T, red, device=device, L=EVAL_L, seed=seed)
                pi = pi_full if red == "none" else project_policy(pi_full, full, env)
                t_red, ev = (t_full, ev_full) if red == "none" else timed_simulate(env, pi)
                p, u = (p_full, u_full) if red == "none" else terminal_distribution(ev)
                sc = sc_full if red == "none" else float(ev["scores"][:, 0].double().mean().item())
                rows.append({"N": N, "T": T, "reduction": red,
                             "kl": 0.0 if red == "none" else kl(p_full, p),
                             "utility_bias": float(np.abs(u - u_full).mean()),
                             "score_bias": float(sc - sc_full),
                             "gpu_speedup": t_full / max(t_red, 1e-9),
                             "simulate_ms": t_red * 1000,
                             "full_simulate_ms": t_full * 1000,
                             "policy_iterations": solver.iterations,
                             "eval_trajectories": EVAL_L,
                             "infoset_code_space": env.I,
                             "u_win": float(u[0]), "u_res": float(u[1]),
                             "u_stab": float(u[2]), "u_distract": float(u[3])})
            print(f"  [suite_e] N={N} T={T} full={t_full*1000:.1f}ms "
                  f"I={full.I} it={solver.iterations}", flush=True)
    # GPU vs CPU 加速比参考（最小规模，避免长时间占用 CPU）
    try:
        cpu = ScalingEnv(8, 8, "none", device="cpu", L=EVAL_L,
                         seed=G.MASTER_SEED + 600001)
        tc, _ = timed_simulate(cpu, torch.zeros((1, 3, cpu.I, 5), dtype=torch.float64) +
                                cpu.legal.to(torch.float64) /
                                cpu.legal.sum(-1, keepdim=True).clamp_min(1.), repeats=1)
        gpu = ScalingEnv(8, 8, "none", device=device, L=EVAL_L,
                         seed=G.MASTER_SEED + 600001)
        tg, _ = timed_simulate(gpu, gpu.legal.to(torch.float64) /
                               gpu.legal.sum(-1, keepdim=True).clamp_min(1.), repeats=1)
        cpu_gpu_speedup = tc / max(tg, 1e-9)
    except Exception as exc:                     # 显式记录，不静默略过
        cpu_gpu_speedup, tc, tg, exc_msg = None, None, None, str(exc)
    else:
        exc_msg = None
    # 帕累托边界（x=加速比最大, y=KL/效用偏差最小；排除 none 对照）
    cand = [r for r in rows if r["reduction"] != "none"]
    pareto = []
    for a in cand:
        dominated = any((b["gpu_speedup"] >= a["gpu_speedup"] and
                         b["kl"] <= a["kl"] and b["utility_bias"] <= a["utility_bias"] and
                         (b["gpu_speedup"] > a["gpu_speedup"] or b["kl"] < a["kl"] or
                          b["utility_bias"] < a["utility_bias"])) for b in cand if b is not a)
        if not dominated:
            pareto.append(a)
    C.write_rows(OUT / "suite_e_results.csv", rows)
    md = ["# Suite E 命题 1 约简边界与规模外推（论文 3.3/3.4 节实证闭环）", "",
          f"数据源：`suite_e_results.csv`（{len(rows)} 行；全部数值由代码从评估结果计算）。", "",
          "## 实验设置", "",
          f"- 规模网格 $N\\in\\{{{','.join(map(str, GRID_N))}\\}}\\times "
          f"T\\in\\{{{','.join(map(str, GRID_T))}\\}}$，同源种子 {G.MASTER_SEED} 派生。",
          "- 全员自适应策略、同类主体共享策略表（无木桩）：完整模型上以 MCCFR 求 $\\pi^*$，"
          "再投影到各约简模型的信息集编码空间做前向评估。",
          f"- 每次评估 {EVAL_L} 条轨迹；策略求解 {8 if fast else E_ITER} 轮，"
          f"训练 CRN 子批 {TRAIN_L} 条（规模外推套件，非 65536 主基准）。",
          "- 终局分布 = winner(3) × u_res/u_stab/u_distract 各 4 箱的联合直方图；"
          "KL 为 $D_{KL}(P_{full}\\|P_{red})$（1e-9 平滑）；效用偏差为 4 维平均绝对差。",
          "- GPU 加速比 = 完整模型单次 simulate 中位耗时 / 约简模型单次 simulate 中位耗时"
          "（同 N,T,L，3 次取中位数）。", "",
          "| 约简 | 语义 |",
          "|:---|:---|"]
    for r in REDUCTIONS:
        md.append(f"| {r} | {REDUCTION_SEMANTICS[r]} |")
    md += ["", "## 网格结果（KL / 效用偏差 / GPU 加速比）", "",
           "| N | T | 约简 | KL | 4 维效用偏差 | 标量化分差 | GPU 加速比 | 信息集编码空间 | simulate ms |",
           "|---:|---:|:---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['N']} | {r['T']} | {r['reduction']} | {r['kl']:.6f} | "
                  f"{r['utility_bias']:.6f} | {r['score_bias']:+.6f} | "
                  f"{r['gpu_speedup']:.3f} | {r['infoset_code_space']} | "
                  f"{r['simulate_ms']:.2f} |")
    md += ["", "## 帕累托边界（非支配约简：加速比 / KL / 效用偏差）", "",
           "| N | T | 约简 | GPU 加速比 | KL | 4 维效用偏差 |",
           "|---:|---:|:---|---:|---:|---:|"]
    for r in pareto:
        md.append(f"| {r['N']} | {r['T']} | {r['reduction']} | {r['gpu_speedup']:.3f} | "
                  f"{r['kl']:.6f} | {r['utility_bias']:.6f} |")
    if cpu_gpu_speedup is not None:
        md += ["", f"GPU/CPU 参考加速比（N=8,T=8,L={EVAL_L} 单次 simulate）："
               f"{cpu_gpu_speedup:.2f}×（CPU {tc*1000:.1f}ms / GPU {tg*1000:.1f}ms）。"]
    elif exc_msg:
        md += ["", f"GPU/CPU 参考加速比测量失败（如实记录）：{exc_msg}"]
    md += ["", "## 命题 1 条件与诚实性声明", "",
           "> 命题 1 要求约简模型沿用 $Z_0$ 初始分布、同一 $Z_t$ 下 $Z_{t+1}$ 条件分布相同、"
           "且 $Y=f(Z_T)$。本套件的 `compress_Z` 主动**违反**充分性（bucket 合并、冲击状态压缩），"
           "`drop_D` 只在 D 路径不改变保留主体的后续分布时才无损，"
           "`merge_stats` 只在给定各类人数后个体身份不影响联合分布时才无损；"
           "因此 KL>0 应被解读为「约简边界的经验定位」，而不是对命题 1 的证伪或验证。",
           "> 有限样本的直方图接近只能说明在已检验的策略/规模下误差较小，"
           "**不能替代分布等价证明**；策略为采样 MCCFR 均衡代理，"
           "K L 与效用偏差均含 Monte-Carlo 噪声（见 `suite_e_results.csv`）。", ""]
    (OUT / "suite_e_reduction.md").write_text("\n".join(md), encoding="utf-8")
    payload = {"STATUS": "PASS", "suite": "suite_e_reduction", "device": device,
               "grid": {"N": list(GRID_N), "T": list(GRID_T)}, "n_rows": len(rows),
               "reductions": list(REDUCTIONS), "semantics": REDUCTION_SEMANTICS,
               "iterations": 8 if fast else E_ITER, "eval_trajectories": EVAL_L,
               "train_trajectories": TRAIN_L, "master_seed": G.MASTER_SEED,
               "pareto": pareto, "gpu_cpu_speedup_reference": cpu_gpu_speedup,
               "max_kl": max(r["kl"] for r in rows),
               "max_utility_bias": max(r["utility_bias"] for r in rows),
               "max_gpu_speedup": max(r["gpu_speedup"] for r in rows),
               "runtime_s": float(time.time() - t0),
               "gpu_peak_bytes": int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0}
    C.write_manifest("suite_e", payload, path=OUT / "suite_e_audit_manifest.json",
                     scripts=("solvers/mccfr_trajectory.py",
                              "experiments/run_suite_e_reduction.py"))
    (OUT / "suite_e_details.json").write_text(
        json.dumps({"rows": rows, "pareto": pareto}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"  [suite_e] STATUS=PASS rows={len(rows)} pareto={len(pareto)} "
          f"t={payload['runtime_s']:.1f}s peak={payload['gpu_peak_bytes']/1e9:.2f}GB",
          flush=True)
    return {"STATUS": "PASS", "n_rows": len(rows), "pareto": pareto,
            "max_kl": payload["max_kl"], "max_gpu_speedup": payload["max_gpu_speedup"],
            "runtime_s": payload["runtime_s"], "gpu_peak_bytes": payload["gpu_peak_bytes"],
            "rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    run(a.device, fast=a.fast)
