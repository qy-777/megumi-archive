"""Market-specific guards. No writes to the published suites."""
import itertools
from fractions import Fraction

import numpy as np
import pytest
import torch

from core.cuda_graph import compile_graph, graph_source
from scenarios.market import BASE, BANDS, FACTORS, SPEC, params
from scripts.run_market_suite import contrasts, frechet, matrix, plans


def test_graph_and_channels():
    assert SPEC.sharing.tolist() == [0,1,2,2,3,3,3,3]
    assert [g.actions for g in SPEC.groups] == [5,3,4,4]
    assert len(SPEC.edges) == 56 and SPEC.resources.costs.shape == (4,5,2)
    assert len(BANDS) == 8 and len(FACTORS) == 16
    for q, skew in itertools.product(FACTORS["channel_acc"], FACTORS["noise_skew"]):
        p = params(dict(BASE, channel_acc=q, noise_skew=skew))
        blocks = matrix(p)
        np.testing.assert_allclose(blocks.sum(-1), 1)
        composed = blocks[:,0] @ blocks[:,1] @ blocks[:,2]
        np.testing.assert_allclose(np.diagonal(composed, axis1=1, axis2=2), q)


def test_design_and_marginals():
    x, cross = contrasts()
    assert x.shape == (64,16) and not x.sum(0).any()
    assert cross.shape == (16,120) and not cross.any()
    assert [len(rows) for _,_,_,rows in plans()] == [68,16,16,16,4,25]
    for r in frechet()["rows"]:
        a,b,c,d = map(lambda x: Fraction(str(x)), r["law"])
        assert a+b+c+d == 1
        assert b+d == c+d == Fraction(str(r["p"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device kernel")
def test_seven_keys_and_readable_zero():
    # Exercise the actual market delivery and key code on identity channels.
    prefix = graph_source(SPEC).split('extern "C" __global__ void simulate')[0]
    source = prefix + """
extern "C" __global__ void simulate(float *out){
    if(threadIdx.x) return;
    float cdf[48];
    for(int i=0;i<48;i++)cdf[i]=float(i%4 >= (i/4)%4);
    Draw d{13};
    Params p={};
    for(int j=0;j<7;j++){
        p.content_vis=j==5?0:1;
        bool wrong,fp;
        int y=deliver(p,cdf,0,1,min(j,4),j!=6,d,60,wrong,fp);
        out[j]=y;
        out[7+j]=token(0,0,y,.5f,false);
        out[14+j]=token(0,0,y,.5f,true);
    }
}
"""
    buf = torch.empty(21,device="cuda")
    compile_graph(source)(1,buf)
    symbols, regular, compressed = buf.reshape(3,7)
    assert symbols.tolist() == list(range(7))
    assert regular.unique().numel() == compressed.unique().numel() == 7


def test_training_budget_is_per_matrix():
    from scripts.run_market_suite import MarketStudy
    from experiments.night_solve import Study

    market = MarketStudy(SPEC)
    for configs in (10, 30, 40, 80):
        total = market.training_paths(configs)
        counts = np.bincount(np.arange(total) % configs)
        assert (counts == market.paths_per_config).all()
    assert Study(SPEC).training_paths(10) == 16384


def test_market_p1_protocol():
    from scripts.run_market_suite import MarketStudy, plans

    study = MarketStudy(SPEC, fast=True)
    assert study.steps == study.anchor_steps == 360
    assert study.paths_per_config == 3276
    assert SPEC.metrics[5] == "risk_alert_rate"
    assert "kappa" in SPEC.parameters
    assert all(row["kappa"] == 1.25 for _, _, _, rows in plans() for row in rows)
