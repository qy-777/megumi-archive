"""Two operational posts per division, two managers, executive and audit pool."""
from pathlib import Path
import torch
from core.cuda_graph import DIAGNOSTICS
from core.scenario_spec import AgentGroup,DirectedEdge,ResourceSpec
from scenarios.competition_ext import ALPHA

A=dict(p_am=(.30,.85),bypass_meta_vis=(.2,.85),audit_vis=(.2,.8),M_src_attr=(0,.3),
       Q=(.50,.85),alpha=ALPHA,skew_dir=(-.50,.60),meta_fp=(0,.25),
       peer_crowd_coef=(.10,.60),hysteresis_asym=(.08,.45),shock_amp_persist=(0.,.40),
       content_vis=(0,.90),budget_scale=(.50,1.05),fatigue=(0,.45),prior_bias=(.35,.65),
       mid_retaliation=(.05,.70),fuse_penalty=(.15,1.20))
B=dict(phi_e=(0,1),phi_m=(0,1),mid_kernel=(0,1),audit_motive=(0,1),delta_forget=(0,.2))
C=dict(a4_on=(0,1),res_dim=(0,1),budget_scale=A["budget_scale"],premium=(0,.275),fatigue=A["fatigue"])
D=dict(rho_vis=(-1,1),obs_confirm=(0,1),silence_bias=(0,1),audit_coupling=(0,1))
I={k:A[k] for k in ("bypass_meta_vis","content_vis","mid_retaliation","fuse_penalty")}
BASE=dict(p_hazard=.30,p_am=.65,bypass_meta_vis=.55,audit_vis=.55,M_src_attr=.05,
          Q=.65,alpha=(1/3,)*3,skew_dir=0,meta_fp=.08,peer_crowd_coef=.3,
          hysteresis_asym=.2,shock_amp_persist=.15,content_vis=.90,budget_scale=.65,
          fatigue=.12,prior_bias=.5,mid_retaliation=.35,fuse_penalty=.65,
          phi_e=1,phi_m=1,mid_kernel=1,audit_motive=1,delta_forget=0.,
          a4_on=1,res_dim=1,premium=0.,rho_vis=0.,obs_confirm=0,silence_bias=0,
          audit_coupling=0,prior_stickiness=.25,vis_asymmetry=0,
          gamma=1.,flow=0.,absorbing_exit=0,preference=0,timing="T0_simultaneous",
          fuse_threshold=.62,bypass_exemption=.45,fake_boost=.12,pure_channel_mediation=1,
          drop_audit=0,collapse_middle=0,compress_Z=0)
BANDS=dict(u_merit_promo=(.40,.75),u_res=(.25,.65),u_trust=(.55,.85),u_escalation=(.15,.55),
           u_conceal=(.15,.55),fuse_trigger_rate=(.15,.45),mask_rate=(.25,.65),lock_rate=(.25,.75))
CONTEXT=dict(mid_retaliation={"bypass_meta_vis":.85},premium={"a4_on":1},fatigue={"delta_forget":0},
             silence_bias={"obs_confirm":1},rho_vis={"audit_coupling":0},meta_fp={"bypass_meta_vis":.2},
             audit_coupling={"rho_vis":0},phi_e={"compress_Z":0},phi_m={"compress_Z":0},
             M_src_attr={"content_vis":.9},mid_kernel={"phi_m":1},delta_forget={"fatigue":.45})


class Bureaucracy:
    groups=(AgentGroup("front",5),AgentGroup("middle",5),AgentGroup("executive",5),
            AgentGroup("audit",5,"audit_motive"))
    dimensions=alphabet=4
    parameters=tuple(k for k in BASE if k not in ("Q","alpha"))
    metrics=("u_merit_promo","u_res","u_trust","u_escalation","u_conceal")+DIAGNOSTICS
    def __init__(self,n=8,t=16):
        if n not in (8,16,32):raise ValueError(n)
        self.sharing=torch.tensor([0,0,1,1,2,3,3,3]*(n//8))
        self.edges=tuple(DirectedEdge(i,j) for i in range(n) for j in range(n) if i!=j)
        self.horizon=t
        self.output=torch.tensor([1,3,0,3,3]).expand(n,n,5).clone()
        cost=torch.tensor([[.6,.65],[1.,1.25],[1.,1.],[1.8,1.5],[3.,3.]])
        self.resources=ResourceSpec(.65*t*cost.max(0).values,cost.expand(4,5,2))
        self.device_rules=Path(__file__).with_suffix(".cuh").read_text(encoding="utf8")
    def health(self,metrics):
        return {k:metrics[k] for k,(lo,hi) in BANDS.items() if not lo<=metrics[k]<=hi}
    def configure(self,env,get):
        for name in self.parameters:
            if name!="timing":setattr(env,name,get(name,BASE[name]))
    def legal_mask(self,env,group,mask):
        mask[:,:,4]&=env.a4_on.cpu()[:,None]>.5
    def memory(self,env,group):
        return (env.phi_e if group==2 else env.phi_m)[env.cfg]
    def initialize(self,env):
        return torch.zeros(env.L,env.P,4,device=env.device,dtype=env.dtype)
    def shock(self,env,previous,uniform):
        nxt=(uniform<env.shock_amp_persist[env.cfg]*(1+previous)).long()
        return nxt,nxt*.15
    def override(self,env,player,group,last_obs,legal,action):
        if group!=1:return action
        rule=torch.where(last_obs[:,player]==3,1,2)
        return torch.where((env.mid_kernel[env.cfg]<.5)&legal[env.lin,rule],rule,action)
    def pressure(self,env,actions):
        return (actions==3).float().mean(1)
    def visibility(self,env,receiver,senders,actions,pressure,magnitude,trust,t):
        group=env.group_of_player
        cfg=env.cfg
        # The generic Python projection excludes all direct front-to-executive edges.
        incoming=group[senders]
        allowed=(incoming==1)|(incoming==3) if group[receiver]==2 else incoming!=2
        w=torch.where(incoming[None]==3,env.audit_vis[cfg,None],env.p_am[cfg,None])
        return w*allowed*(1-pressure[:,None]*env.peer_crowd_coef[cfg,None]),pressure,magnitude
    def observe(self,env,state,receiver,senders,signal,weights,draw,observed):
        state[:,receiver,0]+=((observed==0)|(observed==3))/self.horizon
    def settlement(self,env,player,group,t,actions,forgot,cost):
        a=actions[:,t,player]
        return cost,torch.stack([torch.zeros_like(a),.5*(a<=1)],1)
    def update(self,env,state,t,actions,observations,trust):
        trust.mul_(.8).add_(.2*(observations!=1))
        state[:,:,2]=trust
        state[:,:,3]+=(actions==3)/self.horizon
    def terminal(self,env,state,budget):
        state[:,:,1]=(budget/env.b0[env.cfg,None]).mean(-1)
        return state,state[:,:,0]+state[:,:,1]*.3+state[:,:,2]*.2,{}

