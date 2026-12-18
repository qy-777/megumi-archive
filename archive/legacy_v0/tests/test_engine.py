"""Exact enumeration of equiprobable quantile cells, without sampling error."""
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import fsum
from unittest import TestCase

import torch

from core.channel import (accuracy, calibrate_iso_fidelity, channel_compose,
                          noise_kernels, sample_broadcast, symmetric, visibility_kernel)
from core.efg_compiler import CHANCE, TERMINAL, compile_tree, pack_batch
from experiments.orthogonal import dirichlet_ensemble, l16, phase_grid
from scenarios.minimal_toy import (Setting, WEIGHTS, chance, expand, legal,
                                   projection, toy_batch, utility)
from solvers.batched_cfr import (evaluate, exploitability, prepare, solve,
                                 terminal_distribution, uniform_policy)


I = ((1, 0), (0, 1))
FLIP = ((0, 1), (1, 0))
A = ((.75, .25), (0, 1))
B = ((.25, .75), (1, 0))


class PairChannelTests(TestCase):
    def test_exact_marginals_and_joint_distribution(self):
        # X1=1 on the top quarter, X2=1 on the top three quarters.
        # For recipient 2 transmission flips X2 and decoding preserves
        # that flipped value with probability 3/4.
        config = {(0, 1): (A, I, I),
                  (0, 2): (B, FLIP, ((.75, .25), (.25, .75)))}
        for coupled in (False, True):
            with self.subTest(coupled=coupled):
                counts = Counter()
                draws = 5 if coupled else 6
                for cells in product((.125, .375, .625, .875), repeat=draws):
                    obs = sample_broadcast((), (), None, 0, {1: 0, 2: 0}, config,
                                          broadcast_corr=coupled, rng=iter(cells).__next__)
                    counts[obs[1].interpreted, obs[2].interpreted] += 1
                joint = {xy: Fraction(n, 4**draws) for xy, n in counts.items()}
                self.assertEqual(joint[1, 0]+joint[1, 1], Fraction(1, 4))
                self.assertEqual(joint[0, 1]+joint[1, 1], Fraction(3, 8))
                # With a common draw, X1=1 implies X2=1.
                self.assertEqual(joint[1, 1], Fraction(1, 16) if coupled else Fraction(3, 32))

    def test_common_draw_and_distinct_input_rows(self):
        cfg = {(0, j): (A, I, I) for j in (1, 2, 3)}
        draws = iter([.25, .9, .9, .9, .9, .9, .9])
        obs = sample_broadcast((), (), None, 0, {1: 0, 2: 0, 3: 1, 4: None},
                              cfg, rng=draws.__next__)
        self.assertEqual(obs[1].expressed, obs[2].expressed)
        self.assertEqual((obs[1].expressed, obs[3].expressed), (0, 1))
        self.assertEqual(obs[4], (None, None, None))
        self.assertIsNone(next(draws, None))

    def test_same_receiver_different_senders_and_history(self):
        def conditional(history, actions, shock):
            return (I, I, FLIP if history and actions[0] and shock else I)
        cfg = {(0, 2): conditional, (1, 2): (I, I, I)}
        out, base, decode = noise_kernels((1,), (1,), True, cfg)
        self.assertEqual(decode[0, 2], FLIP)
        self.assertEqual(decode[1, 2], I)
        def observe(i, history=(1,), actions=(1,), shock=True):
            return sample_broadcast(history, actions, shock, i, {2: 0}, cfg)[2].interpreted
        self.assertEqual((observe(0), observe(1)), (1, 0))
        self.assertEqual((observe(0, ()), observe(0, actions=(0,)), observe(0, shock=False)), (0, 0, 0))

    def test_invalid_transition_laws(self):
        for bad in ((), ((1,),), ((.9, .2), (0, 1)), ((-1, 2), (0, 1)),
                    ((float('nan'), 0), (0, 1))):
            with self.assertRaises(ValueError):
                noise_kernels((), (), None, 0, 1, {(0, 1): (I, bad, I)})


class ExactTests(TestCase):
    def test_full_observation_law(self):
        cfg = dict(paths=((0, 1), (0, 2)), visibility=lambda h, a: {
            (True, True): .75, (True, False): .25})
        self.assertEqual(visibility_kernel((), (), dict(cfg, full_visibility=True)),
                         {(True, True): 1.})
        with self.assertRaises(ValueError):
            visibility_kernel((), (), dict(cfg, visibility={(False, True): .9}))
        for corr in (False, True):
            law = channel_compose(visibility_kernel((), (), cfg), {1: A, 2: B},
                                  {1: I, 2: FLIP}, {1: I, 2: ((.75, .25), (.25, .75))},
                                  corr, values={1: 0, 2: 0})
            self.assertEqual(fsum(law.values()), 1)
            def prob(pred):
                return fsum(p for (x, y), p in law.items() if pred(x, y))
            self.assertEqual(prob(lambda x, y: x.interpreted == 1), .25)
            self.assertEqual(prob(lambda x, y: y.interpreted == 1), .75*3/8)
            self.assertEqual(prob(lambda x, y: y == (None, None, None)), .25)
            self.assertEqual(prob(lambda x, y: x.interpreted == y.interpreted == 1),
                             .75*(1/16 if corr else 3/32))

    def test_fidelity(self):
        for k in (2, 3, 5):
            for z in (0, .4, 1):
                m = symmetric(k, z)
                self.assertAlmostEqual(accuracy(m, m, m), (1+(k-1)*z**3)/k, places=14)
        for layers in ((A, B, I), (B, A, I), (I, B, A), (A, I, B), (I, I, A)):
            for q in (.5, .72, .92, 1.):
                calibrated = calibrate_iso_fidelity(*layers, q)
                self.assertLess(abs(accuracy(*calibrated)-q), 1e-12)
                for m in calibrated:
                    for row in m:
                        self.assertAlmostEqual(fsum(row), 1., places=14)
                        self.assertGreaterEqual(min(row), 0.)

    def test_layer_permutation_with_noncommuting_kernels(self):
        layers = (((.9, .1, 0), (.1, .8, .1), (.2, .1, .7)),
                  ((.5, 0, .5), (.2, .8, 0), (.3, 0, .7)),
                  ((.3, .5, .2), (.1, .4, .5), (.1, .1, .8)))
        before = [accuracy(*p) for p in permutations(layers)]
        self.assertGreater(max(before)-min(before), .007)
        for order in permutations(layers):
            self.assertLess(abs(accuracy(*calibrate_iso_fidelity(*order, .75))-.75), 1e-12)

    def test_masks_and_exact_value(self):
        tree, batch = toy_batch()
        self.assertEqual(batch.terminal_utilities.shape, (64, 72, 2, 2))
        self.assertEqual(batch.legal_action_mask.shape, (64, 111, 2))
        self.assertEqual(batch.chance_probs.shape, (64, 36))
        g = prepare(tree, batch, "cpu")
        r = solve(g, WEIGHTS, iterations=25, check_every=25)
        self.assertTrue((r.policy[32:, 0, 1] == 0).all())
        self.assertTrue((r.policy[:32, 0, 1] == .5).all())
        self.assertLess(r.certificate.epsilon.max(), 1e-10)
        self.assertTrue(torch.allclose(r.utilities[32:, 1, 0], torch.ones(32, dtype=torch.float64)))
        # First point has detection .5 and mean environmental fidelity .875.
        self.assertAlmostEqual(float(r.utilities[0, 1, 0]), .5*.55*.875*.9)
        self.assertAlmostEqual(float(r.utilities[0, 1, 1]), .5)
        self.assertAlmostEqual(float(r.utilities[7, 1, 1]), 1., places=14)
        self.assertTrue(torch.allclose(terminal_distribution(g, r.policy).sum(1),
                                       torch.ones(64, dtype=torch.float64)))
        with self.assertRaises(ValueError):
            evaluate(g, torch.full_like(r.policy, .5))
        discounted = solve(g, WEIGHTS, iterations=30, method="dcfr")
        self.assertLess(discounted.certificate.epsilon.max(), 1e-10)
        self.assertEqual(discounted.policy[32:, 0, 1].count_nonzero(), 0)
        corrupted = batch.legal_action_mask.clone()
        corrupted[0, tree.info_nodes[1], 0] = False
        with self.assertRaises(ValueError):
            prepare(tree, batch._replace(legal_action_mask=corrupted), "cpu")
        with self.assertRaises(ValueError):
            prepare(tree, batch._replace(chance_probs=batch.chance_probs*.99), "cpu")

    def test_asymmetric_hidden_action_game(self):
        # Simultaneous 2x2. Player 1 must not observe player 0's action.
        tree = compile_tree(2, lambda h: (len(h), (0, 1)) if len(h) < 2 else (TERMINAL, ()),
                            lambda h, p: ())
        def payoff(h, cfg):
            v = ((2, -1), (-1, 1))[h[0]][h[1]]
            return ((v,), (-v,))
        batch = pack_batch(tree, [None], None, lambda h, cfg: (True, True), payoff)
        g = prepare(tree, batch, "cpu")
        w = ((1.,), (1.,))
        pi = uniform_policy(g)
        self.assertEqual(exploitability(g, pi, w).gains.tolist(), [[.25, .25]])
        r = solve(g, w, iterations=24000, check_every=1000)
        self.assertLess(r.certificate.epsilon.max(), 1e-4)
        self.assertLess((r.policy[:, :, 0]-.4).abs().max(), 1e-4)
        self.assertAlmostEqual(float(r.utilities[0, 0, 0]), .2, places=6)

    def test_repeated_decisions_and_projection(self):
        # Same player acts twice, with a hidden fair coin in between.
        def branch(h):
            return ((0, (0, 1)), (CHANCE, (0, 1)), (0, (0, 1)), (TERMINAL, ()))[len(h)]
        def model(key):
            tree = compile_tree(1, branch, key)
            batch = pack_batch(tree, [None], lambda h, c: {0: .5, 1: .5},
                               lambda h, c: (True, True),
                               lambda h, c: ((h[0]+2*h[2]+h[1], 1-h[0]),))
            return prepare(tree, batch, "cpu")
        g = model(lambda h, p: h[:1])
        pi = uniform_policy(g)
        self.assertEqual(evaluate(g, pi).tolist(), [[[2., .5]]])
        self.assertEqual(exploitability(g, pi, ((1., 0.),)).epsilon.item(), 1.5)
        # Differing objectives must not change the forward evaluator.
        r = solve(g, None, objective=lambda u, w: u[..., 1], iterations=2)
        self.assertEqual(r.utilities[0, 0, 1], 1.)
        reduced = model(lambda h, p: len(h))
        self.assertTrue(torch.equal(evaluate(g, pi), evaluate(reduced, uniform_policy(reduced))))
        with self.assertRaises(ValueError):
            solve(reduced, ((1., 0.),))

    def test_best_response_against_pure_strategy_enumeration(self):
        # Perfect recall with private chance observations, variable depth,
        # and a repeated decision by player 0. Histories remain distinct.
        def branch(h):
            if not h:
                return CHANCE, (0, 1)
            if len(h) == 1:
                return 0, (0, 1)
            if len(h) == 2 and h[0] == 1:
                return CHANCE, (2,)
            if h[-1] != "go":
                return 1, ("go", "stop")
            return 0, ("stop", "quit")

        def expand_game(h):
            return (TERMINAL, ()) if h and h[-1] in ("quit", "stop") else branch(h)

        tree = compile_tree(2, expand_game, lambda h, p: () if p else (h[0], h[1:2]))
        def score(h, cfg):
            return ((float(h[1] == h[0])+2*(h[-1] == "quit"),),
                    (float(("go" in h) == bool(h[0]))+h[1],))
        batch = pack_batch(tree, [None], lambda h, c: {2: 1.} if h else {0: .7, 1: .3},
                           lambda h, c: (True, True), score)
        g = prepare(tree, batch, "cpu")
        pi = uniform_policy(g)
        pi[..., 0], pi[..., 1] = .25, .75
        gains = exploitability(g, pi, ((1.,), (1.,))).gains
        for player in range(2):
            indices = (g.owner == player).nonzero().flatten().tolist()
            best = -float("inf")
            for actions in product((0, 1), repeat=len(indices)):
                candidate = pi.clone()
                candidate[0, indices] = 0
                candidate[0, indices, list(actions)] = 1
                best = max(best, evaluate(g, candidate)[0, player, 0].item())
            self.assertAlmostEqual(gains[0, player].item(),
                                   best-evaluate(g, pi)[0, player, 0].item(), places=12)

    def test_design(self):
        design = 2*l16()-1
        self.assertTrue(torch.equal(design.T@design, 16*torch.eye(15, dtype=torch.long)))
        self.assertEqual(design.sum(0).abs().sum(), 0)
        draws = dirichlet_ensemble(A, 5, 7)
        self.assertTrue(torch.equal(draws, dirichlet_ensemble(A, 5, 7)))
        self.assertEqual(draws[:, 1, 0].sum(), 0)
        self.assertTrue(torch.allclose(draws.sum(2), torch.ones_like(draws[:, :, 0])))
        grid, g = phase_grid(compile_tree(2, expand, projection), [0, 1], [0, .5, 1],
                             lambda x, y: Setting(x, y), chance, legal, utility, "cpu")
        self.assertEqual(tuple(grid.shape), (6, 2))
        self.assertEqual(tuple(g.utilities.shape), (6, 72, 2, 2))
