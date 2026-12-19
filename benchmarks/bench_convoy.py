"""Benchmark tables for convoy-lab.  Run: python benchmarks/bench_convoy.py"""
import time

import numpy as np

from convoy_lab.core import (consecutive_groups, drift_rates, greedy_groups,
                             make_world, oracle_dp, random_groups, relay_chain,
                             run_policy, screen_convoy)

SEEDS = range(5)


def avg(fn):
    vals = [fn(s) for s in SEEDS]
    return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}


def main():
    t0 = time.time()

    print("== 1. Group size G (rho=0.95, tau=0.34, m=256, C=512) ==")
    for G in (1, 2, 4, 8, 16, 32):
        r = avg(lambda s, G=G: screen_convoy(
            make_world(rho=0.95, seed=s), consecutive_groups(64, G)))
        print(f"G={G:2d} radius={r['radius']:.3f} need={r['needed_loosening']:.3f} "
              f"surv={r['survivors_per_block']:.0f} chal={r['challengers_per_block']:.0f} "
              f"cost={r['cost_per_block']:.0f} miss={r['miss_rate']:.4f}")

    print("\n== 2. Correlation rho x G: cost per block (separate=512) ==")
    for rho in (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.995):
        row = []
        for G in (2, 4, 8, 16):
            r = avg(lambda s, G=G, rho=rho: screen_convoy(
                make_world(rho=rho, seed=s), consecutive_groups(64, G)))
            row.append(f"G{G}:{r['cost_per_block']:.0f}")
        print(f"rho={rho:<6} " + " ".join(row))

    print("\n== 3. Threshold tau (G=4): the tau+radius -> 0.5 cliff ==")
    for tau in (0.26, 0.30, 0.34, 0.38, 0.42):
        r = avg(lambda s, tau=tau: screen_convoy(
            make_world(rho=0.95, seed=s), consecutive_groups(64, 4), tau=tau))
        print(f"tau={tau:.2f} tau+radius={tau + r['radius']:.3f} "
              f"chal={r['challengers_per_block']:.0f} surv={r['survivors_per_block']:.0f} "
              f"cost={r['cost_per_block']:.0f}")

    print("\n== 4. Sketch dimension m (G=4) ==")
    for m in (32, 64, 128, 256, 512, 1024):
        r = avg(lambda s, m=m: screen_convoy(
            make_world(rho=0.95, seed=s, m=m), consecutive_groups(64, 4)))
        print(f"m={m:4d} radius={r['radius']:.3f} chal={r['challengers_per_block']:.0f} "
              f"surv={r['survivors_per_block']:.0f} cost={r['cost_per_block']:.0f}")

    print("\n== 5. Loosening factor lambda (G=4): exactness vs survivors ==")
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        r = avg(lambda s, lam=lam: screen_convoy(
            make_world(rho=0.95, seed=s), consecutive_groups(64, 4), lam=lam))
        print(f"lam={lam:.2f} surv={r['survivors_per_block']:.0f} "
              f"cost={r['cost_per_block']:.0f} miss_rate={r['miss_rate']:.4f}")

    print("\n== 6. Centre choice (G=4) and radius statistic ==")
    for centre in ("majority", "first", "medoid"):
        r = avg(lambda s, c=centre: screen_convoy(
            make_world(rho=0.95, seed=s), consecutive_groups(64, 4), centre=c))
        print(f"{centre:9s} radius={r['radius']:.3f} surv={r['survivors_per_block']:.0f} "
              f"cost={r['cost_per_block']:.0f} miss={r['miss_rate']:.4f}")
    for stat in ("mean", 0.75, 0.9):
        r = avg(lambda s, st=stat: screen_convoy(
            make_world(rho=0.95, seed=s), consecutive_groups(64, 4),
            radius_stat=st))
        print(f"radius={stat!s:5s} radius={r['radius']:.3f} surv={r['survivors_per_block']:.0f} "
              f"cost={r['cost_per_block']:.0f} miss={r['miss_rate']:.4f}")

    print("\n== 7. Grouping strategy (G=4, rho=0.8 and rogue blocks) ==")
    for rho, rogue in ((0.8, 0.0), (0.95, 0.1), (0.95, 0.25)):
        for name, gf in (("consecutive", lambda w, s: consecutive_groups(64, 4)),
                         ("random", lambda w, s: random_groups(64, 4, seed=s)),
                         ("greedy-nn", lambda w, s: greedy_groups(w, 4))):
            r = avg(lambda s, gf=gf, rho=rho, rogue=rogue: screen_convoy(
                make_world(rho=rho, seed=s, rogue=rogue),
                gf(make_world(rho=rho, seed=s, rogue=rogue), s)))
            print(f"rho={rho} rogue={rogue} {name:12s} radius={r['radius']:.3f} "
                  f"surv={r['survivors_per_block']:.0f} cost={r['cost_per_block']:.0f}")

    print("\n== 8. Relay chain vs convoy (rho=0.95) ==")
    for chain in (2, 4, 8, 16):
        r = avg(lambda s, ch=chain: relay_chain(make_world(rho=0.95, seed=s),
                                                chain=ch))
        print(f"chain={chain:2d} surv={r['survivors_per_block']:.0f} "
              f"cost={r['cost_per_block']:.0f} miss={r['miss_rate']:.4f}")

    print("\n== 9. Rescore cost alpha (G=4): break-even vs separate 512 ==")
    for alpha in (0.25, 0.5, 1.0, 2.0, 4.0):
        r = avg(lambda s, a=alpha: screen_convoy(
            make_world(rho=0.95, seed=s), consecutive_groups(64, 4), alpha=a))
        print(f"alpha={alpha:.2f} cost={r['cost_per_block']:.0f}")

    print("\n== 10. Chunk count C scaling (G=4) ==")
    for C in (128, 512, 2048, 8192):
        r = avg(lambda s, C=C: screen_convoy(
            make_world(rho=0.95, seed=s, C=C), consecutive_groups(64, 4)))
        print(f"C={C:5d} chal={r['challengers_per_block']:.0f} "
              f"surv={r['survivors_per_block']:.0f} cost={r['cost_per_block']:.0f} "
              f"ratio={r['cost_per_block'] / C:.3f}")

    print("\n== 11. Rent-or-buy anchors vs DP hindsight (A=100, T=400) ==")
    for scenario in ("constant", "shift", "decay", "bursts", "calm"):
        s = drift_rates(scenario)
        opt = oracle_dp(s)
        rob = run_policy(s) / opt
        fixed = {p: run_policy(s, policy="fixed", period=p) / opt
                 for p in (7, 14, 32)}
        rng = np.random.default_rng(0)
        rand = np.mean([run_policy(s, policy="randomized", rng=rng)
                        for _ in range(100)]) / opt
        print(f"{scenario:9s} oracle={opt:.0f} rent-or-buy={rob:.3f} "
              f"randomized={rand:.3f} fixed7={fixed[7]:.3f} "
              f"fixed14={fixed[14]:.3f} fixed32={fixed[32]:.3f}")

    print("\n== 12. Theta and anchor-cost misspecification (constant drift) ==")
    s = drift_rates("constant")
    opt = oracle_dp(s)
    for theta in (0.25, 0.5, 1.0, 2.0, 4.0):
        print(f"theta={theta:.2f} ratio={run_policy(s, theta=theta) / opt:.3f}")
    for a_hat in (10.0, 30.0, 100.0, 300.0, 1000.0):
        print(f"A_hat={a_hat:6.0f} ratio={run_policy(s, A_hat=a_hat) / opt:.3f}")

    print("\n== 13. Adversarial horizon (constant drift, vary T) ==")
    for T in (30, 60, 90, 120, 180, 400):
        s = np.ones(T)
        opt = oracle_dp(s)
        rng = np.random.default_rng(0)
        rand = np.mean([run_policy(s, policy="randomized", rng=rng)
                        for _ in range(200)]) / opt
        print(f"T={T:3d} oracle={opt:.0f} det={run_policy(s) / opt:.3f} "
              f"rand={rand:.3f}")

    print("\n== 14. Anchor cost A sweep (shift scenario) ==")
    s = drift_rates("shift")
    for A in (10.0, 30.0, 100.0, 300.0, 1000.0):
        opt = oracle_dp(s, A=A)
        print(f"A={A:6.0f} oracle={opt:.0f} rob={run_policy(s, A=A) / opt:.3f} "
              f"fixed14={run_policy(s, A=A, policy='fixed', period=14) / opt:.3f}")


    print("\n== 15. Drift stops right after re-anchor (worst case) ==")
    for stop in (10, 14, 15, 20, 28, 50):
        s = np.zeros(400); s[:stop] = 1.0
        print(f"stop={stop:2d} oracle={oracle_dp(s):.0f} rob={run_policy(s) / oracle_dp(s):.3f}")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
