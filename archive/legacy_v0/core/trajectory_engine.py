"""Batched finite-horizon graph process. No application imports."""
import torch
from core.scenario_spec import ScenarioSpec


def channel_kernel(mats):
    if (not torch.isfinite(mats).all() or (mats < 0).any() or
            not torch.allclose(mats.sum(-1), torch.ones_like(mats[..., 0]))):
        raise ValueError("expected stochastic rows")
    comp = torch.einsum("cpij,cpjk,cpkl->cpil",
                        mats[:, :, 0], mats[:, :, 1], mats[:, :, 2])
    return comp / comp.sum(-1, keepdim=True).clamp_min(1e-12)


class VisibilityCopula:
    @staticmethod
    def sample(pc, pf, pr, mode, coupled, joint, extra):
        p11 = torch.where(mode > 0.5, torch.minimum(pc, pf),
                  torch.where(mode < -0.5,
                              (pc + pf - 1.0).clamp_min(0.0), pc * pf))
        e1 = joint[:, 0] < pc
        e2 = joint[:, 1] < torch.where(
            e1, p11 / pc.clamp_min(1e-9),
            (pf - p11) / (1.0 - pc).clamp_min(1e-9))


        p11r = torch.minimum(pr, pc)
        er_coup = extra < torch.where(
            e1, p11r / pc.clamp_min(1e-9),
            (pr - p11r) / (1.0 - pc).clamp_min(1e-9))
        er = torch.where(coupled > 0.5, er_coup,
                         extra < pr)

        return e1, e2, er


def interference(probability, coefficient, pressure, magnitude):
    return probability * (1.0 - coefficient[:, None] * pressure[:, None]) - .05 * magnitude[:, None]


def shock_transition(previous, uniform, stationary, transition, persistent, cutoff):
    tail = transition.shape[0]-1
    use_row = (previous == tail) & (uniform < cutoff) & persistent
    probs = torch.where(use_row[:, None], transition[previous], stationary[None, :])
    return (uniform[:, None] > probs.cumsum(-1)).sum(-1).clamp(0, tail).long()


def hysteresis(trust, event, rise, fall):
    return (trust + torch.where(event > 0, rise, -fall * event.abs())).clamp(0., 1.)


def fuse_penalty(value, threshold, scale):
    return torch.where(value < threshold, scale * (threshold-value)**2, torch.zeros_like(value))


def decode_row(row, visibility, u_value, u_column, detected):
    """Sample [q * row, 1-q] by conditional inversion, preserving paired draws.
    K is contact only, K+1 denotes no record outside the kernel.
    Return the coupled latent value separately for historical payoff rules.
    """
    k = row.size(-1)
    latent = (row.cumsum(-1) < u_value[:, None]).sum(-1).clamp(0, k - 1)
    symbol = torch.where(u_column >= visibility, k, latent)
    return torch.where(detected, symbol, k + 1), latent


def partition(symbol, missing, confirm, bias):
    # Private interpretation may pool records. Never change the raw symbol.
    no_content = symbol >= missing
    meta_i = torch.where(symbol == missing + 1, 0, torch.where(no_content, 1, 2)).long()
    meta_i = torch.where(no_content & (confirm | bias), 1, meta_i)
    obs_code = torch.where(no_content & bias, 0, missing)
    return meta_i, torch.where(no_content, obs_code, symbol), no_content & bias


class InfosetCodec:
    """Mixed-radix keys, with a dense visited bitmap."""
    def __init__(self, n_groups, T, K, n_budget_buckets=4, n_trust_buckets=4,
                 n_shock_buckets=3, n_meta=3):
        self.n_groups, self.T, self.K = n_groups, T, K
        self.n_obs = K + 1
        self.B, self.H, self.S, self.M = (n_budget_buckets, n_trust_buckets,
                                          n_shock_buckets, n_meta)
        self.size = n_groups * T * self.n_obs * self.B * self.H * self.S * self.M
        self.visited = None

    def encode(self, group, t, obs, budget_bucket, trust_bucket, shock_bucket, meta):
        """All arguments are equal-shaped torch int64 tensors (or python ints)."""
        k = group * self.T + t
        k = k * self.n_obs + obs
        k = k * self.B + budget_bucket
        k = k * self.H + trust_bucket
        k = k * self.S + shock_bucket
        k = k * self.M + meta
        return k.long()

    def mark(self, keys, group_ids, device):
        if self.visited is None:
            self.visited = torch.zeros((self.n_groups, self.size),
                                      dtype=torch.bool, device=device)
        self.visited[group_ids, keys] = True

    def count(self):
        return int(self.visited.sum().item()) if self.visited is not None else 0


class TrajectoryEngine:
    def __init__(self, spec: ScenarioSpec, matrices, params, *, device="cuda",
                 L=65536, seed=20261215, dtype=torch.float64):
        self.spec = spec
        self.P, self.D = len(spec.sharing), spec.dimensions
        self.G, self.A = len(spec.groups), max(g.actions for g in spec.groups)
        self.T, self.K = spec.horizon, spec.alphabet
        if tuple(matrices.shape[1:]) != (len(spec.edges), 3, self.K, self.K):
            raise ValueError("incompatible graph or channel shape")
        self.device = torch.device(device)
        self.dtype = dtype
        self.seed = int(seed)
        self.C = int(matrices.shape[0])
        plist = [dict(params)] * self.C if isinstance(params, dict) else [dict(p) for p in params]
        if len(plist) != self.C:
            raise ValueError("params length must equal ensemble batch C")
        self.params = plist
        self.codec = InfosetCodec(self.G, self.T, self.K)
        self.I = self.codec.size
        self.L = int(L)
        self.group_of_player = spec.sharing.to(self.device)
        get = lambda k, d: torch.tensor([float(p.get(k, d)) for p in plist],
                                        dtype=dtype, device=self.device)
        self.b0 = torch.stack([torch.as_tensor(p.get("budget", spec.resources.initial),
                                               dtype=dtype) for p in plist]).to(self.device)
        self.mask_gain = get("mask_gain", 1.0)

        self.delta_forget = get("delta_forget", 0.)
        self.res_dim = get("res_dim", 1.)
        self.skew = get("skew", 0.)
        self.content_vis = get("content_vis", 1.)
        self.obs_confirm = get("obs_confirm", 0.)
        self.silence_bias = get("silence_bias", 0.)
        self.pulses = {i: get(group.pulse_parameter, 1.) < .5
                       for i, group in enumerate(spec.groups) if group.pulse_parameter}
        spec.configure(self, get)
        self.run_of_cfg = torch.tensor([int(p.get("run", 0)) for p in plist],
                                      dtype=torch.long, device=self.device)
        self.n_runs = int(self.run_of_cfg.max().item()) + 1
        mats = torch.as_tensor(matrices, dtype=dtype, device=self.device)
        self.comp = channel_kernel(mats)
        self.out = spec.output.to(self.device)
        gc = spec.resources.costs[None].expand(self.C, -1, -1, -1).clone().to(dtype)
        b0 = self.b0.clone()
        one_d = (self.res_dim < 0.5)
        if bool(one_d.any()):
            gm = gc.mean(-1, keepdim=True).expand_as(gc)
            gc = torch.where(one_d.cpu()[:, None, None, None], gm, gc)
            bm = b0.mean(-1, keepdim=True).expand_as(b0)
            b0 = torch.where(one_d[:, None], bm, b0)
        self.gcost = gc.to(self.device)
        self.b0 = b0.to(self.device)
        self.senders, self.pair_idx = [], []
        for receiver in range(self.P):
            incoming = [(e.sender, j) for j,e in enumerate(spec.edges) if e.receiver == receiver]
            if not incoming:
                raise ValueError("each receiver needs an incoming edge")
            senders, indices = zip(*incoming)
            self.senders.append(torch.tensor(senders, device=self.device))
            self.pair_idx.append(torch.tensor(indices, device=self.device))
        self.legal = self._build_legal()
        self.set_trajectories(self.L, seed=self.seed)

    def _build_legal(self):
        """Legality from the bounded infoset code's budget bucket, per config."""
        B, H, Sh, M = self.codec.B, self.codec.H, self.codec.S, self.codec.M
        O, T = self.codec.n_obs, self.codec.T
        i = torch.arange(self.I, dtype=torch.long)
        bb = (i // (M * Sh * H)) % B
        g = i // (M * Sh * H * B * O * T)
        ratio = (bb.double() + 0.5) / B
        avail = ratio[None, :, None] * self.b0.cpu()[:, None, :] * \
            self.mask_gain.cpu()[:, None, None]
        cost = self.gcost.cpu()
        legal = torch.zeros((self.C, self.G, self.I, self.A), dtype=torch.bool)
        for gg in range(self.G):
            ok = (cost[:, gg][:, None, :, :] <= avail[:, :, None, :]).all(-1)
            ok[:, :, self.spec.groups[gg].actions:] = False
            ok[:, :, 0] = True
            self.spec.legal_mask(self, gg, ok)
            legal[:, gg] = ok & (g == gg)[None, :, None]
        return legal.to(self.device)

    CRN_KEYS = ("u_act", "u_obs", "u_disc", "u_by", "u_shock", "u_forget",
                "u_joint", "u_extra", "u_pulse", "cfg", "forced_t", "forced_p")

    def set_trajectories(self, L, seed=None):
        """Regenerate CRN draws deterministically (bit-reproducible)."""
        self.L0 = int(L)
        g = torch.Generator(device="cpu").manual_seed(int(seed if seed is not None else self.seed))
        rnd = lambda *s: torch.rand(*s, generator=g, dtype=self.dtype).to(self.device)
        self._crn = {
            "u_act": rnd(self.L0, self.T, self.P), "u_obs": rnd(self.L0, self.T, self.P),
            "u_disc": rnd(self.L0, self.T, self.P), "u_by": rnd(self.L0, self.T, self.P),
            "u_shock": rnd(self.L0, self.T),
            "u_forget": rnd(self.L0, self.T, self.P), "u_joint": rnd(self.L0, self.T, 2),
            "u_extra": rnd(self.L0, self.T), "u_pulse": rnd(self.L0, self.T, self.P),
            "cfg": torch.randint(self.C, (self.L0,), generator=g).to(self.device),
            "forced_t": torch.randint(self.T, (self.L0,), generator=g).to(self.device),
            "forced_p": torch.randint(self.P, (self.L0,), generator=g).to(self.device)}
        self.set_view(getattr(self, "view_mode", "base"))

    def set_view(self, mode):
        """'base' = one trajectory per CRN draw; 'replay' = all A forced
        counterfactual actions replayed inside ONE vectorised simulate call.
        Replay rows are a-major: reshape(A, L0, ...) recovers action index.
        """
        self.view_mode = mode
        if mode == "base":
            for k, v in self._crn.items():
                setattr(self, k, v)
            self.L = self.L0
            self.replay_action = None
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

    def _key(self, p, t, last_obs, budget, trust, shock_state, meta, forgot=None):
        g = self.group_of_player[p]
        phi = self.spec.memory(self, g)
        ratio = (budget[:, p] / self.b0[self.cfg]).mean(-1).clamp(0, 1)
        bb = torch.clamp((ratio * self.codec.B).long(), 0, self.codec.B - 1)
        hb_full = torch.clamp((trust[:, p] * self.codec.H).long(), 0, self.codec.H - 1)
        obs_recent = last_obs[:, p].clamp(0, self.K - 1)
        hb_recent = torch.clamp(((obs_recent.double() + 0.5) *
                                 self.codec.H / self.K).long(), 0, self.codec.H - 1)
        hb = torch.where(phi > 0.5, hb_full, hb_recent)
        sb = torch.where(phi > 0.5,
                         torch.clamp(shock_state.long(), 0, self.codec.S - 1),
                         torch.zeros_like(shock_state.long()))
        m = meta[:, p]
        if forgot is not None:
            m = torch.where(forgot, torch.zeros_like(m), m)
        return self.codec.encode(g.expand(self.L), t, last_obs[:, p], bb, hb, sb, m)

    def simulate(self, policy, forced_action=None):
        """One CRN-aligned trajectory simulation; returns utilities + diagnostics."""
        L, N, T, K = self.L, self.P, self.T, self.K
        cfg, lin = self.cfg, self.lin
        keys = torch.empty((L, T, N), dtype=torch.long, device=self.device)
        acts = torch.empty((L, T, N), dtype=torch.long, device=self.device)
        budget = self.b0[cfg][:, None, :].expand(L, N, -1).clone()
        trust = torch.full((L, N), 0.5, dtype=self.dtype, device=self.device)
        last_obs = torch.full((L, N), K, dtype=torch.long, device=self.device)
        meta = torch.zeros((L, N), dtype=torch.long, device=self.device)
        shock = torch.zeros(L, dtype=torch.long, device=self.device)
        state = self.spec.initialize(self)
        mask_ev = torch.zeros(L, dtype=self.dtype, device=self.device)
        mask_tot = torch.zeros(L, dtype=self.dtype, device=self.device)
        forgot_all = torch.zeros((L, T, N), dtype=torch.bool, device=self.device)
        silence_dec = torch.zeros(L, dtype=self.dtype, device=self.device)
        frechet_e1 = torch.zeros(L, dtype=self.dtype, device=self.device)
        frechet_e2 = torch.zeros(L, dtype=self.dtype, device=self.device)
        for t in range(T):
            shock, mag = self.spec.shock(self, shock, self.u_shock[:, t])

            a_t = torch.empty((L, N), dtype=torch.long, device=self.device)
            for p in range(N):
                forgot = self.u_forget[:, t, p] < self.delta_forget[cfg]
                forgot_all[:, t, p] = forgot
                key = self._key(p, t, last_obs, budget, trust, shock, meta, forgot)
                g = int(self.group_of_player[p].item())
                legal = self.legal[cfg, g, key]
                pa = policy[cfg, g, key] * legal.to(self.dtype)
                pa = pa / pa.sum(-1, keepdim=True).clamp_min(1e-300)
                cum = pa.cumsum(-1)
                a = (cum < self.u_act[:, t, p][:, None]).sum(-1).clamp(0, self.A - 1)
                a = torch.where(legal[lin, a], a, torch.zeros_like(a))
                a = self.spec.override(self, p, g, last_obs, legal, a)
                if g in self.pulses:
                    nlegal = legal.to(self.dtype).sum(-1)
                    pulse = (legal.to(self.dtype).cumsum(-1) <
                             self.u_pulse[:, t, p][:, None] * nlegal[:, None]).sum(-1)
                    pulse = pulse.clamp(0, self.A - 1)
                    pulse = torch.where(legal[lin, pulse], pulse, torch.zeros_like(pulse))
                    a = torch.where(self.pulses[g][cfg], pulse, a)
                if forced_action is not None:
                    force = (self.forced_t == t) & (self.forced_p == p) & \
                            legal[:, forced_action]
                    a = torch.where(force, torch.full_like(a, forced_action), a)
                elif self.replay_action is not None:
                    fa = self.replay_action
                    force = (self.forced_t == t) & (self.forced_p == p) & \
                            torch.gather(legal, 1, fa[:, None]).squeeze(1)
                    a = torch.where(force, fa, a)
                keys[:, t, p], acts[:, t, p] = key, a
                a_t[:, p] = a
                if t >= 2:
                    mask_ev += (~legal).any(-1).to(self.dtype)
                    mask_tot += 1.
            self.codec.mark(keys[:, t, :], self.group_of_player[None, :].expand(L, N),
                            self.device)
            crowd = self.spec.pressure(self, a_t)
            obs_t = torch.full((L, N), K, dtype=torch.long, device=self.device)
            for i in range(N):
                send = self.senders[i]
                vs = self.out[send[None, :], i, a_t[:, send]]
                pj, e1, e2 = self.spec.visibility(self, i, send, a_t, crowd, mag, trust, t)
                frechet_e1 += e1.to(self.dtype)
                frechet_e2 += e2.to(self.dtype)
                kern = self.comp[cfg[:, None], self.pair_idx[i][None, :], vs]

                tilt = torch.linspace(-1., 1., K, dtype=self.dtype, device=self.device)
                kern = (kern + (self.skew[cfg] * .04)[:, None, None] * tilt[None, None, :]).clamp_min(1e-9)
                kern = kern / kern.sum(-1, keepdim=True)
                w = pj / pj.sum(-1, keepdim=True).clamp_min(1e-9)
                q = (w[:, :, None] * kern).sum(1)
                q = q / q.sum(-1, keepdim=True).clamp_min(1e-9)
                detected = self.u_disc[:, t, i] < pj.mean(-1).clamp(0.02, 0.98)
                symbol, o = decode_row(q, self.content_vis[cfg], self.u_obs[:, t, i],
                                       self.u_by[:, t, i], detected)
                meta_i, obs_t[:, i], biased = partition(
                    symbol, K, self.obs_confirm[cfg] > .5, self.silence_bias[cfg] > .5)
                silence_dec += biased.to(self.dtype)
                meta[:, i] = meta_i
                last_obs[:, i] = obs_t[:, i]
                self.spec.observe(self, state, i, send, vs, w, o, obs_t[:, i])
            for p in range(N):
                g = int(self.group_of_player[p].item())
                cost = self.gcost[cfg, g, a_t[:, p]]
                cost, gain = self.spec.settlement(self, p, g, t, acts, forgot_all, cost)
                budget[:, p] = (budget[:, p] - cost + gain).clamp_min(0.)
            self.spec.update(self, state, t, a_t, obs_t, trust)
        u, scores, extra = self.spec.terminal(self, state, budget)
        for p, group in enumerate(self.spec.sharing.tolist()):
            if group in self.pulses:
                scores[:, p] = torch.where(self.pulses[group][cfg], torch.zeros_like(scores[:, p]), scores[:, p])
        return {"keys": keys, "actions": acts, "scores": scores, "utilities": u,
                "cfg": cfg, "forced_t": self.forced_t, "forced_p": self.forced_p,
                "diagnostics": {"mask_rate": float((mask_ev / mask_tot.clamp_min(1)).mean()),
                                **extra,
                                "frechet_edge_p1": float((frechet_e1 / (T * N)).mean()),
                                "frechet_edge_p2": float((frechet_e2 / (T * N)).mean()),
                                "silence_decoded_rate": float((silence_dec / (T * N)).mean()),
                                "imperfect_recall_approx": bool((self.delta_forget > 0).any()),
                                "n_full_content": float((meta == 2).float().mean()),
                                "n_contact_only": float((meta == 1).float().mean()),
                                "n_undiscovered": float((meta == 0).float().mean())}}


def fused_engine(spec, rows, matrices, seed):
    """Return a CUDA program for the four-symbol graph specialization."""
    from core.cuda_graph import compile_graph, graph_source
    if spec.alphabet != 4 or len(spec.edges)!=len(spec.sharing)*(len(spec.sharing)-1):
        raise ValueError("expected four symbols and a complete directed edge layout")
    return compile_graph(graph_source(spec))
