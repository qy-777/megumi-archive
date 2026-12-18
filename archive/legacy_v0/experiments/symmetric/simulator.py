"""Vectorized histories. Each column is a batch of independent paths."""
from dataclasses import dataclass
import numpy as np

I = np.eye(3)
P = np.ones_like(I)/3
# Conditional destinations given a mistake.
BIAS = np.array([[0,.85,.15],[.25,0,.75],[.8,.2,0]])
EMPTY = -1


@dataclass(frozen=True)
class Config:
    visibility_mode: str = "random"
    broadcast_corr: str = "shared"
    noise_layer: str = "out"
    matrix_structure: str = "biased"
    history_depth: str = "full"
    perturbation: bool = True
    resource_constraint: str = "tight"
    info_access: str = "private"
    policy_type: str = "adaptive"
    z: float = .6
    p: float = .65


def matrix(c):
    if not (0 < c.z <= 1 and 0 < c.p <= 1):
        raise ValueError("z,p outside (0,1]")
    q = (1+2*c.z)/3
    if c.matrix_structure == "biased":
        return q*I+(1-q)*BIAS
    return c.z*I+(1-c.z)*P


def layers(c, kernel):
    return tuple(kernel if k == c.noise_layer else I for k in ("out","base","in"))


def channel(c, kernel, rng, n, receivers, shift, value=0):
    # Preallocate independent uniforms even for missing edges for paired runs.
    d = rng.random((receivers,n)) < (1 if c.visibility_mode=="all" else c.p)
    uniforms = rng.random((3,receivers,n))
    if c.broadcast_corr=="shared":
        uniforms[0,:,:] = uniforms[0,0]
    r,j = np.nonzero(d)
    v = np.broadcast_to(value,(n,))[j]
    chain = []
    for k,m in enumerate(layers(c,kernel)):
        if m is not I:
            s = shift[j,None]
            rows = (1-abs(s))*m[v]+np.maximum(s,0)*I[v]+np.maximum(-s,0)*P[v]
            v = (uniforms[k,r,j,None] >= rows[:,:2].cumsum(1)).sum(1)
        out = np.full(d.shape,EMPTY)
        out[r,j] = v
        chain.append(out)
    return dict(found=d,x=chain[0],u=chain[1],y=chain[2])


def simulate(c, seed, n, kernel=None, trace=False):
    rng = np.random.default_rng(seed)
    m = matrix(c) if kernel is None else kernel
    if m.shape!=(3,3) or not (m>=0).all() or not np.allclose(m.sum(1),1):
        raise ValueError("invalid kernel")
    xi = rng.choice([-.12,.12],(3,n))*c.perturbation
    budget = 2 if c.resource_constraint=="tight" else 3
    h = [dict(b=(2,budget,1),message=0,xi=xi[0],
              **channel(c,m,rng,n,2,xi[0]))]
    b,c1 = h[0]["y"]
    private = c.info_access=="private"
    risk = b!=0 if private else np.full(n,h[0]["message"]!=0)
    verify = risk & (c.policy_type=="adaptive")
    check = budget-verify.astype(int)>=2
    spent = verify.astype(int)+2*check
    # Only appointment metadata can be discovered. No message if absent.
    calendar = (rng.random(n)<(1 if c.visibility_mode=="all" else c.p)) & verify
    rehearse = verify  # agreed response to a direct invitation
    h.append(dict(verify=verify,check=check,calendar=calendar,rehearse=rehearse,xi=xi[1],
                  b=(2-2*rehearse,budget-spent,1)))
    prepare = calendar if private else verify
    # The older broadcast affects terminal reliability via joint adverse readings.
    recent = .32*rehearse
    older = -.22*((b>0)&(c1>0))
    offsets = {"static":0,"window":recent,"full":recent+older}
    shift = xi[2]+offsets[c.history_depth]
    h.append(dict(prepare=prepare,message=0,xi=xi[2],
                  b=(2-2*rehearse,budget-spent,0),
                  **channel(c,m,rng,n,1,shift)))
    final = h[-1]["y"][0] if private else np.zeros(n,int)
    # Announced rule: A wins on clear submission or fallback unless withdrawn.
    win = (final==0) | (~prepare & (final!=2))
    delivery = (~prepare).astype(int)+check
    result = dict(A_slot=win,A_hours=2*rehearse,A_exposure=verify,
                  B_quality=(win & rehearse) | (~win & prepare),
                  B_progress=delivery,B_hours=spent,C_slot=~win,
                  C_delivery=~prepare,C_prep=prepare,
                  verify=verify,C_error=c1>0,C_missing=c1==EMPTY,
                  joint_error=(b>0)&(c1>0),calendar=calendar)
    return (result,h) if trace else result
