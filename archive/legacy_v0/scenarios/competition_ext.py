from pathlib import Path
from core.cuda_graph import DIAGNOSTICS
from scenarios.megumi_n8_t8 import CompetitionScenario

ALPHA=((.7,.15,.15),(.15,.15,.7))
G=dict(content_vis=(0,.90),meta_fp=(0,.25),M_src_attr=(0,.30),asym_vis_A=(-.2,.2),
       asym_budget_A=(-.25,.25),prior_bias_A=(.20,.50),R_kernel=(0,1),M_kernel=(0,1),
       Q=(.50,.85),alpha=ALPHA,crowd_coef=(.1,.6),hysteresis=(.08,.40))
H=dict(skew_dir=(-.6,.6),prior_stickiness=(.1,.75),asym_hyst_ratio=(1.,5.),
       vis_asymmetry=(-.3,.3),fuse_threshold=(.60,.74))
BASE=dict(pure_channel_mediation=1,content_vis=.95,meta_fp=.05,M_src_attr=.04,asym_vis_A=.08,
          asym_budget_A=0.,prior_bias_A=.44,R_kernel=1,M_kernel=1,Q=.65,alpha=(1/3,)*3,
          crowd_coef=.35,hysteresis=.175,skew_dir=0.,prior_stickiness=.2,
          asym_hyst_ratio=2.,vis_asymmetry=0.,fuse_threshold=.715,fuse_penalty=.6,
          timing="T0_simultaneous",gamma=1.,flow=0.,absorbing_exit=0,preference=0,
          response_bonus=.10,budget=12.)
BANDS=dict(u_win=(.30,.70),u_distract=(.15,.55),u_stab=(.55,.85),
           mask_rate=(.25,.70),lock_rate=(.25,.75),fuse_trigger_rate=(.15,.50))


class Extension(CompetitionScenario):
    parameters=tuple(k for k in BASE if k not in ("Q","alpha"))
    metrics=("u_win","u_res","u_stab","u_distract","contact_rate")+DIAGNOSTICS
    device_rules=Path(__file__).with_suffix(".cuh").read_text(encoding="utf8")
    def health(self,metrics):
        return {k:metrics[k] for k,(lo,hi) in BANDS.items() if not lo<=metrics[k]<=hi}


SPEC=Extension()
