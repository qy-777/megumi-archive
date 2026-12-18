import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from core.scenario_spec import AgentGroup, DirectedEdge, ResourceSpec
from core.efg_compiler import compile_tree, pack_batch
from experiments import n8_crosscheck as tiny
from experiments.templates.standard_pipeline import Factor, Plan, analyze, check_design, run, sha


def fixture():
    tree = compile_tree(tiny.NP, tiny.expand)
    batch = pack_batch(tree, [tiny.Setting()], tiny.chance, tiny.legal, tiny.utility)
    return tree, batch, tiny.WEIGHTS


class BinaryGraph:
    """Two nodes, one group, a single resource and a binary alphabet."""
    sharing = torch.tensor([0,0])
    groups = (AgentGroup("shared",2),)
    edges = (DirectedEdge(0,1),DirectedEdge(1,0))
    resources = ResourceSpec(torch.tensor([4.]),torch.zeros(1,2,1))
    output = torch.tensor([0,1]).expand(2,2,2)
    horizon = alphabet = 2
    dimensions = 1

    def configure(self, env, get):
        env.rate = get("rate",.5)
        env.window = get("window",1.)

    def legal_mask(self, env, group, mask):
        pass

    def memory(self, env, group):
        return env.window[env.cfg]

    def initialize(self, env):
        return torch.zeros(env.L,env.P,dtype=env.dtype,device=env.device)

    def shock(self, env, previous, uniform):
        return previous, uniform*0

    def override(self, env, player, group, last_obs, legal, action):
        return action

    def pressure(self, env, actions):
        return None

    def visibility(self, env, receiver, senders, actions, pressure, magnitude, trust, t):
        rate = env.rate[env.cfg]
        return rate[:,None],rate,rate

    def observe(self, env, state, receiver, senders, signal, weights, draw, observed):
        state[:,receiver] += (observed==1).double()

    def settlement(self, env, player, group, t, actions, forgot, cost):
        return cost,0

    def update(self, env, state, t, actions, observations, trust):
        state += actions*.1

    def terminal(self, env, state, budget):
        return state[:,:,None],state.clone(),{}

    def health(self, metrics):
        return {"STATUS":"PASS" if 0<metrics["n_full_content"]<1 else "FAILED"}


def fidelity(m):
    return m[...,0,0].mean(),m[...,1,1].mean()


class PipelineTests(unittest.TestCase):
    def test_guards(self):
        x = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
        with self.assertRaises(ValueError):
            check_design(np.column_stack((x,x.prod(1))),4)
        table = analyze(x,[dict(flat=1,y=i) for i in x[:,0]],["x","z"])
        self.assertEqual(table["flat"]["x"]["status"],"DEGENERATE")
        self.assertEqual(table["y"]["z"]["status"],"NEGLIGIBLE")
        self.assertIsNone(table["y"]["x"]["p"])

    def test_six_stages(self):
        matrices = np.full((2,3,2,2),.5)
        plan = Plan(fixture,matrices,fidelity,{},{"visibility":Factor("rate",.2,.8)},
                    {"recent":{"window":0}},{"biased":(matrices,{"rate":.8})},
                    iterations=3,train=64,evaluation=128,samples=2,min_drop=0,max_se=.2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"success"
            audit = run(BinaryGraph(),plan,out,"cpu")
            self.assertEqual(audit["STATUS"],"PASS")
            for name,digest in audit["files"].items():
                self.assertEqual(sha(out/name),digest)
            with self.assertRaises(FileExistsError):
                run(BinaryGraph(),plan,out,"cpu")
            plan.factors["visibility"] = Factor("rate",.2,.2)
            failed = Path(tmp)/"failed"
            with self.assertRaisesRegex(ValueError,"inactive"):
                run(BinaryGraph(),plan,failed,"cpu")
            self.assertEqual(json.loads((failed/"audit_manifest.json").read_text())["stage"],"wiring")
