"""MEGUMI-Market. Four grades plus an explicit clarification and two missing symbols."""
from pathlib import Path
import torch
from core.scenario_spec import AgentGroup, DirectedEdge, ResourceSpec, GraphProgram

FACTORS = dict(content_vis=(0., .9), contact_meta_vis=(.2, .85), meta_fp=(0., .25),
               M_src_attr=(0., .3), channel_acc=(.55, .85), noise_skew=(0., .25),
               joint_det_corr=(-1, 1), budget_level=(.55, 1.05), budget_2d_hard=(0, 1),
               audit_vis=(.2, .8), fuse_penalty=(.15, 1.2), silence_as_neg=(0, 1),
               memory_window=(1, 16), prior_stickiness=(.1, .75), action_timing=(0, 1),
               open_exit=(0, 1))
BASE = dict(content_vis=.68, contact_meta_vis=.65, meta_fp=.10, M_src_attr=.12,
            channel_acc=.70, noise_skew=.10, joint_det_corr=0, budget_level=.85,
            budget_2d_hard=1, audit_vis=.5, fuse_penalty=.65, silence_as_neg=0,
            memory_window=16, prior_stickiness=.35, action_timing=1, open_exit=0,
            prior_bias_I=.35, payoff_timing=0, pool_retail=0, drop_audit=0,
            fold_broker=0, compress=0, kappa=1.25, trigger=.52, skew_dir=0.)
BANDS = dict(u_alpha=(.35,.70), u_res=(.25,.65), u_price_stab=(.55,.85),
             u_herding=(.15,.55), u_manip=(.15,.55), risk_alert_rate=(.15,.45),
             mask_rate=(.25,.65), lock_rate=(.25,.75))


def params(row):
    skew = row["noise_skew"] / .25
    a = 1/3 + skew*(.70-1/3)
    return dict(row, Q=row["channel_acc"], alpha=[a, (1-a)/2, (1-a)/2])


class Market:
    groups = tuple(AgentGroup(g, n) for g, n in zip("IBFR", (5,3,4,4)))
    sharing = torch.tensor([0,1,2,2,3,3,3,3])
    edges = tuple(DirectedEdge(i,j) for i in range(8) for j in range(8) if i != j)
    horizon, alphabet, dimensions = 16, 4, 6
    metrics = tuple(BANDS) + ("exit_rate","contact_only","false_contact","wrong_source",
                              "clarification","undetected","grade","verification","audit_hit",
                              "honest_rate","invest_rate","front_run","budget_violation")
    parameters = tuple(k for k in BASE if k != "channel_acc")
    costs = [[[1,.4],[.25,1],[.4,1],[0,2.5],[2.5,2.5]],
             [[0,0],[.4,1],[.4,1.5],[0,0],[0,0]],
             [[0,0],[1.5,.5],[1.5,.75],[0,2.5],[0,0]],
             [[0,0],[1.25,.5],[1.25,.5],[.1,1.5],[0,0]]]
    resources = ResourceSpec(torch.tensor([21.6,10.4])*BASE["budget_level"],torch.tensor(costs))
    device_rules = ("__device__ __constant__ float costs[40]={" +
                    ",".join(map(str,resources.costs.flatten().tolist())) + "};\n" +
                    Path(__file__).with_suffix(".cuh").read_text(encoding="utf8"))

    def health(self, metrics):
        return {k:metrics[k] for k,(a,b) in BANDS.items() if not a <= metrics[k] <= b}


SPEC: GraphProgram = Market()
