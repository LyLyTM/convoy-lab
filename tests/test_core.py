import unittest

import numpy as np

from convoy_lab.core import (consecutive_groups, drift_rates, greedy_groups,
                             make_world, oracle_dp, random_groups, relay_chain,
                             run_policy, screen_convoy)


class TestConvoyExactness(unittest.TestCase):
    def test_triangle_loosening_is_exact(self):
        for rho in (0.0, 0.5, 0.9, 0.99):
            w = make_world(rho=rho, seed=1)
            for G in (2, 4, 8, 16):
                res = screen_convoy(w, consecutive_groups(w["B"], G))
                self.assertEqual(res["misses"], 0, (rho, G))

    def test_exact_for_any_centre_and_grouping(self):
        w = make_world(rho=0.8, seed=2)
        for centre in ("majority", "first", "medoid"):
            res = screen_convoy(w, random_groups(w["B"], 4, seed=3),
                                centre=centre)
            self.assertEqual(res["misses"], 0, centre)
        res = screen_convoy(w, greedy_groups(w, 4))
        self.assertEqual(res["misses"], 0)

    def test_no_loosening_misses(self):
        w = make_world(rho=0.95, seed=0)
        res = screen_convoy(w, consecutive_groups(w["B"], 4), lam=0.0)
        self.assertGreater(res["miss_rate"], 0.05)

    def test_mean_radius_still_exact_in_toy_geometry(self):
        # Not a theorem: triangle slack absorbs the underestimate here.
        for rho in (0.8, 0.95):
            for G in (4, 16):
                w = make_world(rho=rho, seed=0)
                res = screen_convoy(w, consecutive_groups(w["B"], G),
                                    radius_stat="mean")
                self.assertEqual(res["misses"], 0, (rho, G))

    def test_needed_loosening_below_radius(self):
        w = make_world(rho=0.95, seed=0)
        res = screen_convoy(w, consecutive_groups(w["B"], 4))
        self.assertLess(res["needed_loosening"], res["radius"])

    def test_singleton_convoy_equals_separate(self):
        w = make_world(seed=0)
        res = screen_convoy(w, consecutive_groups(w["B"], 1))
        self.assertEqual(res["misses"], 0)
        self.assertAlmostEqual(res["survivors_per_block"],
                               res["challengers_per_block"])

    def test_cost_has_interior_optimum(self):
        w = make_world(rho=0.95, seed=0)
        costs = {G: screen_convoy(w, consecutive_groups(w["B"], G))
                 ["cost_per_block"] for G in (1, 2, 4, 8, 16, 32)}
        best = min(costs, key=costs.get)
        self.assertIn(best, (2, 4, 8))
        self.assertLess(costs[best], w["C"])

    def test_uncorrelated_blocks_no_saving(self):
        w = make_world(rho=0.0, seed=0)
        res = screen_convoy(w, consecutive_groups(w["B"], 4))
        self.assertGreater(res["cost_per_block"], w["C"])

    def test_relay_chain_exact_and_degrades(self):
        w = make_world(rho=0.95, seed=0)
        short = relay_chain(w, chain=2)
        long = relay_chain(w, chain=16)
        self.assertEqual(short["miss_rate"], 0.0)
        self.assertEqual(long["miss_rate"], 0.0)
        self.assertGreater(long["survivors_per_block"],
                           short["survivors_per_block"])


class TestRentOrBuy(unittest.TestCase):
    def test_dp_is_lower_bound(self):
        for scenario in ("constant", "shift", "decay", "bursts", "calm"):
            s = drift_rates(scenario)
            opt = oracle_dp(s)
            for policy, kw in (("rent_or_buy", {}), ("fixed", {"period": 14}),
                               ("fixed", {"period": 5})):
                self.assertLessEqual(opt, run_policy(s, policy=policy, **kw)
                                     + 1e-9, (scenario, policy, kw))

    def test_rent_or_buy_within_factor_two(self):
        for scenario in ("constant", "shift", "decay", "bursts", "calm"):
            s = drift_rates(scenario)
            ratio = run_policy(s) / oracle_dp(s)
            self.assertLessEqual(ratio, 2.0, scenario)

    def test_classic_ski_rental_worst_case(self):
        # constant rent 1/step, buy 100: horizon ends right after buying
        for T in (50, 100, 101, 150, 200, 400):
            s = np.ones(T)
            # excess model differs from ski rental; just check ratio bound
            self.assertLessEqual(run_policy(s) / oracle_dp(s), 2.0, T)

    def test_fixed_period_fragile_to_shift(self):
        s = drift_rates("shift")
        opt = oracle_dp(s)
        rob = run_policy(s) / opt
        fixed = run_policy(s, policy="fixed", period=32) / opt
        self.assertLess(rob, fixed)

    def test_misspecified_anchor_cost_hurts(self):
        s = drift_rates("constant")
        opt = oracle_dp(s)
        good = run_policy(s) / opt
        bad = run_policy(s, A_hat=10.0) / opt
        self.assertGreater(bad, good)

    def test_randomized_pays_premium_under_convex_excess(self):
        # Classic ski-rental randomization insures linear rent; here excess
        # is convex in anchor age, so early buying only costs.
        s = np.ones(400)
        det = run_policy(s)
        rng = np.random.default_rng(0)
        rand = np.mean([run_policy(s, policy="randomized", rng=rng)
                        for _ in range(50)])
        self.assertGreater(rand, det)

    def test_drift_stops_right_after_reanchor(self):
        s = np.zeros(400)
        s[:15] = 1.0
        ratio = run_policy(s) / oracle_dp(s)
        self.assertGreater(ratio, 1.4)
        self.assertLessEqual(ratio, 2.0)


if __name__ == "__main__":
    unittest.main()
