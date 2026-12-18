import torch
from core.channel import Kernels, sample_broadcast, with_contact
from core.trajectory_engine import decode_row, partition


def test_absorption_and_zero():
    eye = ((1., 0.), (0., 1.))
    for layer in Kernels._fields:
        config = {(0, j): with_contact(Kernels(eye, eye, eye), q, layer)
                  for j, q in enumerate([0., 1., 1.])}
        obs = sample_broadcast(None, None, None, 0, {0: 1, 1: 0, 2: 1, 3: None},
                               config, rng=lambda: .5)
        assert [x.interpreted for x in obs.values()] == [2, 0, 1, None]


def test_factored_decoder_matches_expanded_row():
    row = ((.25, .75), (.5, .5))
    expected = with_contact(Kernels(row, row, row), .5).decode[0]
    u, w = torch.cartesian_prod(*[(torch.arange(4) + .5) / 4] * 2).T
    y, _ = decode_row(torch.tensor(row[0]).expand(16, -1), .5, u, w, u < 1)
    assert tuple((y.bincount() / 16).tolist()) == expected
    raw, _ = decode_row(torch.tensor(row[0]).expand(16, -1), .5, u, w, u > 1)
    assert (raw == 3).all()
    meta, value, _ = partition(torch.tensor([3, 2, 0, 1]), 2, False, False)
    assert list(zip(meta.tolist(), value.tolist())) == [(0, 2), (1, 2), (2, 0), (2, 1)]


def test_device_contact_encoding():
    import pytest
    from core.cuda_graph import BASE, compile_graph

    if not torch.cuda.is_available():
        pytest.skip("CUDA")
    code = "#define PERIODS 8\n#define METRICS 3\n" + (BASE / "graph_ops.cuh").read_text() + """
extern "C" __global__ void simulate(float *out){
    Draw d{13};
    float cdf[48];
    for(int i=0;i<48;i++) cdf[i]=float(i%4 >= (i/4)%4);
    for(int j=0;j<4;j++){
        Message m=channel(cdf,0,1,2,j==3?2:0,j!=0,j==1?0.f:1.f,0,0,0,d,0);
        out[2*j]=m.meta;
        out[2*j+1]=m.value;
        out[8+j]=key(0,0,m.value,m.meta,.5f,false,false);
        out[12+j]=mediated(true,m,1.f,.25f);
    }
}
"""
    out = torch.empty(16, device="cuda")
    compile_graph(code)(1, out)
    assert out[:8].tolist() == [0, 4, 1, 4, 2, 0, 2, 2]
    assert len(out[8:12].unique()) == 4
    torch.testing.assert_close(out[12:].cpu(), torch.tensor([.25, .25, 0., 2/3]))


def test_keys_and_fixed_action_cost():
    from types import SimpleNamespace
    from core.trajectory_engine import InfosetCodec
    from scenarios.megumi_n8_t8 import CompetitionScenario

    symbols = torch.tensor([5, 4, 0, 2])
    meta, value, _ = partition(symbols, 4, False, False)
    keys = InfosetCodec(1, 1, 4).encode(0, 0, value, 0, 0, 0, meta)
    assert keys.unique().numel() == 4
    env = SimpleNamespace(cfg=torch.zeros_like(keys), premium=torch.ones(1),
                          d_recovery=torch.ones(1), dtype=torch.float32, device="cpu",
                          observed=value, meta=meta)
    acts = torch.zeros((4, 1, 1), dtype=torch.long)
    cost, gain = CompetitionScenario().settlement(
        env, 0, 0, 0, acts, None, torch.ones(4, 2))
    assert torch.equal(cost, torch.ones(4, 2))
    torch.testing.assert_close(gain, torch.tensor([[0., .4]]).expand(4, -1))
