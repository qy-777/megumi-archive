import unittest
import numpy as np
from experiments.templates.audit_stats import analyze,bh,cvar,distances,design
from core.cuda_graph import compile_graph,BASE


class NightTests(unittest.TestCase):
    def test_statistics(self):
        np.testing.assert_allclose(bh([.04,.001,.03]),[.04,.003,.04])
        self.assertEqual(cvar(np.arange(20.)),.5)
        self.assertEqual(distances([0,2],[0,2]),dict(kl=0,tvd=0))
        for n in (4,5,12,17):
            x,_=design(n)
            self.assertEqual(len(np.unique(x,axis=0)),len(x))
            y=np.random.default_rng(5).normal(size=(len(x),10,2))*.01
            y[:,:,0]+=x[:,0,None]
            y[:,:,1]=1
            r=analyze(list(range(n)),["signal","constant"],y,y[:4])
            self.assertEqual(r["effects"][0]["status"],"Tier-1")
            self.assertIsNone(r["effects"][-1]["p"])

    def test_device_primitives(self):
        import torch
        if not torch.cuda.is_available(): self.skipTest("CUDA")
        code="#define PERIODS 8\n#define METRICS 3\n"+(BASE/"graph_ops.cuh").read_text()+"""
extern "C" __global__ void simulate(float *a){
    Draw d{13};
    Message x=channel(nullptr,0,1,2,0,false,1,1,1,0,d,0);
    a[0]=x.meta; a[1]=x.value;
    a[2]=attribution(1,2,1,.5f);
    a[3]=mediated(true,x,1,.25f);
    a[4]=exited(true,true,1,7);
    a[5]=stage(1,2,1);a[6]=stage(2,0,1);
    a[7]=horizon(1,0,1,.5f);
}
"""
        a=torch.empty(8,device="cuda")
        compile_graph(code)(1,a)
        self.assertEqual(a.tolist(),[1,4,2,.25,1,2,1,.5])

    def test_design_dimensions(self):
        from experiments.night_design import factorial
        from scenarios.bureaucracy import A,B,C,D,I,BASE
        from scenarios.competition_ext import G,H
        self.assertEqual(len({**A,**B,**C,**D}),29)
        for table in (A,G):
            rows=factorial(BASE,table,4)
            self.assertEqual(len(rows),68)
            self.assertTrue(all(r["Q"]==.675 for r in rows[-4:]))
        for table in (B,C,D,I,H):
            self.assertEqual(len(factorial(BASE,table)),16)

    def test_graph_backends(self):
        import torch
        if not torch.cuda.is_available():self.skipTest("CUDA")
        from experiments.night_solve import GraphCFR,matrices
        from scenarios.bureaucracy import Bureaucracy,BASE
        from scenarios.competition_ext import SPEC,BASE as ext
        from core.scenario_spec import ScenarioSpec
        for spec,row in [(SPEC,ext),(Bureaucracy(),BASE),(Bureaucracy(32,24),BASE)]:
            self.assertIsInstance(spec,ScenarioSpec)
            row=dict(row,content_vis=0.,meta_fp=1.)
            mat=matrices(.65,row["alpha"],len(spec.sharing))
            env=GraphCFR(spec,[row],[mat],20261215)
            pi=torch.full((1,env.keys,5),.2,device="cuda")
            raw,_=env.simulate(pi,64,45)
            self.assertTrue(torch.isfinite(raw).all())
            self.assertEqual(float(raw[13].sum()),0.)
            self.assertTrue(torch.equal(raw,env.simulate(pi,64,45)[0]))
            pay,keys=env.simulate(pi,64,45,True)
            self.assertTrue(torch.isfinite(pay).all())
            self.assertTrue(bool(((0<=keys)&(keys<env.keys)).all()))
