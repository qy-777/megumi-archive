import unittest
from dataclasses import replace
from itertools import combinations
import numpy as np
if __package__:
    from .simulator import Config, simulate, layers, matrix, EMPTY
else:
    from simulator import Config, simulate, layers, matrix, EMPTY
if __package__:
    from .experiments import X, design
else:
    from experiments import X, design


class TestSuite(unittest.TestCase):
    def test_design(self):
        for i,j in combinations(range(9),2):
            np.testing.assert_array_equal(np.bincount(2*X[:,i]+X[:,j]),[4]*4)

    def test_calibration(self):
        for z in np.linspace(.2,.95,16):
            for shape in ("biased","symmetric"):
                c = Config(z=z,matrix_structure=shape)
                m = matrix(c)
                self.assertEqual(np.linalg.matrix_rank(m),3)
                self.assertTrue((m>=0).all())
                np.testing.assert_allclose(m.sum(1),1)
                np.testing.assert_allclose(m.diagonal(),(1+2*z)/3)
                for layer in ("out","in","base"):
                    a,b,d = layers(replace(c,noise_layer=layer),m)
                    np.testing.assert_array_equal(a@b@d,m)

    def test_histories(self):
        for _,c in design():
            values,h = simulate(c,11,500,trace=True)
            for day in h:
                self.assertTrue(all(np.all(b>=0) for b in day["b"]))
                if "found" in day:
                    for k in ("x","u","y"):
                        np.testing.assert_array_equal(day[k]==EMPTY,~day["found"])
            if c.resource_constraint=="tight":
                self.assertFalse((h[1]["verify"] & h[1]["check"]).any())
            if c.info_access=="omniscient" or c.policy_type=="fixed":
                self.assertFalse(values["verify"].any())
            for k,v in simulate(c,11,500).items():
                np.testing.assert_array_equal(v,values[k])

    def test_broadcast(self):
        c = Config(visibility_mode="all",perturbation=False)
        for mode in ("shared","independent"):
            _,h = simulate(replace(c,broadcast_corr=mode),55,50000,trace=True)
            a,b = h[0]["x"]
            self.assertEqual(np.array_equal(a,b),mode=="shared")
            for x in (a,b):
                np.testing.assert_allclose(np.bincount(x)/len(x),matrix(c)[0],atol=.008)


if __name__=="__main__":
    unittest.main()
