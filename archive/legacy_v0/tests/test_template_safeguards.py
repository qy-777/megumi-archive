"""Small deterministic fixtures, no saved experimental inputs."""
import numpy as np
import pytest
from experiments.templates.standard_pipeline import (
    propose, oracle_equivalence, sensitivity_gate, dual_oos_report, run_dual_oos,
)


def test_steep_bracket():
    history = []
    def observe(x):
        history.append(dict(parameters={"x":x}, observed={"u":np.tanh(30*(x-.3))},
                            failed={"u":True}))
    observe(.25)
    observe(.38)
    errors = []
    for _ in range(5):
        x = propose(history, {"u":(-.001,.001)}, {"u":("x",.45,.1,0,1)})["x"]
        assert .25 < x < .38 and abs(x-history[-1]["parameters"]["x"]) <= .1000001
        assert all(abs(x-r["parameters"]["x"]) > 1e-8 for r in history)
        observe(x)
        errors.append(abs(history[-1]["observed"]["u"]))
        if errors[-1] <= .001:
            break
    assert errors == sorted(errors,reverse=True) and errors[-1] <= .001


def test_clipped_duplicate():
    history = [dict(parameters={"x":x},observed={"u":0},failed={"u":0}) for x in (.9,1)]
    x = propose(history, {"u":(.3,.4)}, {"u":("x",1,.1,0,1)})["x"]
    assert .9 < x < 1


def test_oracle_zero():
    def solve():
        return np.random.default_rng(71).random((10,4))
    a = solve().mean(0)
    assert oracle_equivalence(a,solve().mean(0)) == [0]*4
    oracle_equivalence(a,np.nextafter(a,1))
    for b in (solve()[0],a+1e-10,a*np.nan):
        with pytest.raises(ValueError):
            oracle_equivalence(a,b)


def test_signal_vs_noise(tmp_path):
    rng = np.random.default_rng(12)
    rows = [dict(tier=t,dQ=q,delta_u0=.04*q,paired_se_u0=.0001)
            for t,scale in (("local",.01),("stress",.05))
            for q in rng.uniform(.8,1.2,50)*scale*rng.choice([-1,1],50)]
    probe = [dict(metric="u0",dQ_A=-.05,delta=-.005)]
    gate = dual_oos_report(tmp_path,rows,probe,dict(status="PASS",absolute_error=[0]),"u0")
    assert gate["status"] == "PASS" and (tmp_path/"oos_unilateral.csv").exists()
    assert (tmp_path/"oos_report.md").exists()
    for r in rows:
        if r["tier"] == "stress":
            r["delta_u0"] *= -1
    assert sensitivity_gate(rows,"u0")["status"] == "FAILED"
    for r in rows:
        r["delta_u0"] = rng.normal(0,.0001)
    assert sensitivity_gate(rows,"u0")["status"] == "FAILED"


def test_target_edges_only(tmp_path):
    from types import SimpleNamespace
    base = np.full((3,3,2,2),.5)
    plan = SimpleNamespace(matrices=base,target_edges=(1,),target_index=0,seed=17,
                           probe_count=4,fidelity=lambda m:(m[...,0,0].mean(),m[...,1,1].mean()))
    def paths(policy,m,seed):
        if seed >= 900001:
            np.testing.assert_array_equal(m[[0,2]],base[[0,2]])
        return np.full((6,1),plan.fidelity(m)[0])
    cases = [(t,i,base+q,q) for i,(t,q) in enumerate(
        [("local",-.01),("local",.01),("stress",-.05),("stress",.05)])]
    result = run_dual_oos(tmp_path,plan,None,lambda m:None,paths,cases,
                          dict(status="PASS",absolute_error=[0]))
    assert result["status"] == "PASS"

