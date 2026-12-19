"""Toy simulation of Convoy group screening + rent-or-buy anchors.

Model
-----
B query blocks, C key chunks, dimension d.  Neighbouring query blocks are
AR(1)-correlated with coefficient rho (adjacent blocks / query heads sharing
one KV head look alike).  Some key chunks are planted aligned with points on
the query trajectory so every block has a non-trivial challenger set; the
rest are random.

Each vector gets a sign sketch s(x) = sign(R x), R random Gaussian, m bits.
A chunk is a *challenger* for a block when the normalised Hamming distance
between sketches is <= tau.  Screening a block separately costs C sketch
comparisons and yields its challenger set exactly (within the sketch world).

A *convoy* groups G blocks, screens every chunk once against the convoy
centre sketch with the threshold loosened by the convoy radius
r = max_b Hamming(centre, block_b).  By the triangle inequality every true
challenger of every member survives; members then rescore only survivors.
Cost per block = C/G screening + alpha * survivors rescore, alpha = 1 by
default (same unit).  Separate screening costs C per block.

Anchors: over a stream of steps the query drifts away from the last anchor
(full route recomputation, cost A).  Relaying from an anchor of age a at step
t costs excess e(a, t) = s_t * a on top of a common base.  Policies decide
when to re-anchor; a DP over last-anchor times gives the hindsight optimum.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- world

def make_world(B=64, C=512, d=128, m=256, rho=0.95, seed=0, plant_per_topic=8,
               topic_every=4, align=0.9, noise=0.45, rogue=0.0):
    """Return dict with block/chunk sketches and exact Hamming distances.

    rogue: fraction of blocks replaced by uncorrelated queries (outliers).
    """
    r = np.random.default_rng(seed)
    q = np.zeros((B, d))
    q[0] = r.standard_normal(d)
    for b in range(1, B):
        q[b] = rho * q[b - 1] + np.sqrt(max(0.0, 1 - rho ** 2)) * r.standard_normal(d)
    if rogue > 0:
        mask = r.random(B) < rogue
        q[mask] = r.standard_normal((int(mask.sum()), d))
    k = r.standard_normal((C, d))
    n_topics = max(1, B // topic_every)
    n_plant = min(C, plant_per_topic * n_topics)
    for i in range(n_plant):
        b = min(B - 1, (i // plant_per_topic) * topic_every)
        k[i] = align * q[b] / np.linalg.norm(q[b]) * np.sqrt(d) \
            + noise * r.standard_normal(d)
    R = r.standard_normal((m, d))
    qs = np.sign(q @ R.T)
    ks = np.sign(k @ R.T)
    qs[qs == 0] = 1
    ks[ks == 0] = 1
    D = (m - qs @ ks.T) / (2.0 * m)          # B x C normalised Hamming
    return {"qs": qs, "ks": ks, "D": D, "B": B, "C": C, "m": m}


def challengers(world, tau=0.34):
    return world["D"] <= tau                  # B x C bool, exact in sketch world


# ---------------------------------------------------------------- convoy

def centre_of(group_sketches, kind="majority"):
    if kind == "majority":
        c = np.sign(group_sketches.sum(0))
        c[c == 0] = 1
        return c
    if kind == "first":
        return group_sketches[0].copy()
    if kind == "medoid":
        m = group_sketches.shape[1]
        dd = (m - group_sketches @ group_sketches.T) / (2.0 * m)
        return group_sketches[int(np.argmin(dd.max(1)))].copy()
    raise ValueError(kind)


def screen_convoy(world, groups, tau=0.34, lam=1.0, centre="majority",
                  radius_stat="max", alpha=1.0):
    """Screen chunk set once per convoy; rescore survivors per member.

    groups: list of lists of block indices partitioning range(B).
    lam: loosening = lam * radius (lam=1 is the triangle-inequality bound).
    radius_stat: 'max' (exact), 'mean' or a float quantile in (0,1).
    Returns aggregate metrics; misses counted against exact challengers.
    """
    qs, ks, D, C, m = world["qs"], world["ks"], world["D"], world["C"], world["m"]
    chal = D <= tau
    tot_surv = tot_miss = tot_chal = 0
    radii, needs = [], []
    for grp in groups:
        grp = list(grp)
        c = centre_of(qs[grp], centre)
        dists = (m - qs[grp] @ c) / (2.0 * m)
        if radius_stat == "max":
            radius = float(dists.max())
        elif radius_stat == "mean":
            radius = float(dists.mean())
        else:
            radius = float(np.quantile(dists, float(radius_stat)))
        radii.append(radius)
        dc = (m - ks @ c) / (2.0 * m)
        surv = dc <= tau + lam * radius
        true_union = chal[grp].any(0)
        if true_union.any():
            needs.append(max(0.0, float((dc[true_union] - tau).max())))
        tot_surv += int(surv.sum()) * len(grp)
        tot_miss += int((chal[grp] & ~surv[None, :]).sum())
        tot_chal += int(chal[grp].sum())
    B = world["B"]
    screen_per_block = C * len(groups) / B
    surv_per_block = tot_surv / B
    return {
        "cost_per_block": screen_per_block + alpha * surv_per_block,
        "screen_per_block": screen_per_block,
        "survivors_per_block": surv_per_block,
        "challengers_per_block": tot_chal / B,
        "miss_rate": tot_miss / max(1, tot_chal),
        "misses": tot_miss,
        "radius": float(np.mean(radii)),
        "needed_loosening": float(np.mean(needs)) if needs else 0.0,
        "separate_cost": float(C),
    }


def consecutive_groups(B, G):
    return [list(range(g, min(B, g + G))) for g in range(0, B, G)]


def random_groups(B, G, seed=0):
    r = np.random.default_rng(seed)
    perm = r.permutation(B)
    return [sorted(perm[g:g + G].tolist()) for g in range(0, B, G)]


def greedy_groups(world, G):
    """Group each unassigned block with its G-1 nearest sketch neighbours."""
    qs, m, B = world["qs"], world["m"], world["B"]
    dd = (m - qs @ qs.T) / (2.0 * m)
    left = set(range(B))
    groups = []
    while left:
        seed_b = min(left)
        near = sorted(left, key=lambda b: dd[seed_b, b])[:G]
        groups.append(sorted(near))
        left -= set(near)
    return groups


def relay_chain(world, tau=0.34, chain=8, lam=1.0, alpha=1.0):
    """Relay challengers block-to-block: block b inherits survivors screened
    by the chain head with loosening lam * dist(head, b); every `chain`
    blocks a fresh full screen (anchor) is paid.  Exact iff lam >= 1."""
    qs, ks, D, C, m, B = (world["qs"], world["ks"], world["D"],
                          world["C"], world["m"], world["B"])
    chal = D <= tau
    tot_surv = tot_miss = tot_chal = anchors = 0
    for head in range(0, B, chain):
        anchors += 1
        dc = (m - ks @ qs[head]) / (2.0 * m)
        for b in range(head, min(B, head + chain)):
            dist = (m - qs[b] @ qs[head]) / (2.0 * m)
            surv = dc <= tau + lam * dist
            tot_surv += int(surv.sum())
            tot_miss += int((chal[b] & ~surv).sum())
            tot_chal += int(chal[b].sum())
    return {
        "cost_per_block": C * anchors / B + alpha * tot_surv / B,
        "survivors_per_block": tot_surv / B,
        "miss_rate": tot_miss / max(1, tot_chal),
        "anchors": anchors,
    }


# ---------------------------------------------------------------- anchors

def drift_rates(scenario, T=400):
    t = np.arange(T)
    if scenario == "constant":
        return np.ones(T)
    if scenario == "shift":
        return np.where(t < T // 2, 0.2, 3.0)
    if scenario == "decay":
        return 3.0 * np.exp(-t / 80.0) + 0.1
    if scenario == "bursts":
        s = np.full(T, 0.3)
        s[(t % 50) >= 45] = 4.0
        return s
    if scenario == "calm":
        return np.full(T, 0.05)
    raise ValueError(scenario)


def segment_cost(s, start, end, A):
    """Anchor at `start`, relay until `end` exclusive; excess + anchor cost."""
    ages = np.arange(end - start)
    return A + float((s[start:end] * ages).sum())


def oracle_dp(s, A=100.0):
    """Hindsight-optimal anchor schedule via DP over last anchor time."""
    T = len(s)
    # prefix sums for O(1) segment excess: sum_{t in [a,b)} s_t*(t-a)
    ps = np.concatenate([[0.0], np.cumsum(s)])
    pst = np.concatenate([[0.0], np.cumsum(s * np.arange(T))])
    def seg(a, b):
        return A + (pst[b] - pst[a]) - a * (ps[b] - ps[a])
    dp = np.full(T + 1, np.inf)
    dp[0] = 0.0
    for b in range(1, T + 1):
        dp[b] = min(dp[a] + seg(a, b) for a in range(b))
    return float(dp[T])


def run_policy(s, A=100.0, policy="rent_or_buy", theta=1.0, period=14,
               rng=None, A_hat=None):
    """Simulate an online anchor policy.  Returns total excess+anchor cost.

    rent_or_buy: re-anchor when accumulated relay excess since the anchor
    reaches theta * A_hat (A_hat = believed anchor cost, default true A).
    fixed: re-anchor every `period` steps.
    randomized: theta drawn per segment from the classic ski-rental density
    f(x) ~ e^x on [0,1] (threshold = x * A_hat).
    """
    T = len(s)
    A_hat = A if A_hat is None else A_hat
    total = 0.0
    age = 0
    accum = 0.0
    total += A                      # initial anchor at t=0
    def draw_theta():
        u = rng.random()
        return np.log(1.0 + u * (np.e - 1.0))   # density prop. to e^x on [0,1]
    thr = theta * A_hat
    if policy == "randomized":
        thr = draw_theta() * A_hat
    for t in range(T):
        if t > 0:
            if policy == "fixed" and age >= period:
                total += A; age = 0; accum = 0.0
            elif policy in ("rent_or_buy", "randomized") and accum >= thr:
                total += A; age = 0; accum = 0.0
                if policy == "randomized":
                    thr = draw_theta() * A_hat
        excess = s[t] * age
        total += excess
        accum += excess
        age += 1
    return float(total)
