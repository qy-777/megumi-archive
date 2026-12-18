import unittest
import torch

from experiments.night_oos import zero_probe
from experiments.night_solve import Study
from experiments.run_bureaucracy_n8_t16 import grid
from scenarios.bureaucracy import BASE,Bureaucracy
from scenarios.competition_ext import SPEC, BASE as competition


class AlignmentTests(unittest.TestCase):
    def test_bracket(self):
        history=[dict(parameters=dict(BASE,fake_boost=x),observed=dict(u_conceal=y),failed={"u_conceal":y})
                 for x,y in [(.12,.0444),(.375,.56118)]]
        self.assertAlmostEqual(grid(history[:1],1)["fake_boost"],.12+.45*(.35-.0444))
        self.assertTrue(.25<grid(history,2)["fake_boost"]<.275)

    @unittest.skipUnless(torch.cuda.is_available(),"full CUDA solve")
    def test_zero_shift(self):
        for spec,p in [(SPEC,dict(competition,fuse_threshold=.74)),
                       (Bureaucracy(),dict(BASE,fake_boost=.2575))]:
            study=Study(spec)
            _,pi=study.solve([p],True)
            result=zero_probe(study,p,pi.mean(0))
            for err,se in zip(result["absolute_error"],result["mc_se"]):
                self.assertLessEqual(err,2*se)
            print(spec.__class__.__name__,result["absolute_error"])
