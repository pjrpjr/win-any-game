"""Exact Sequence-Form Counterfactual Regret Minimization Plus (CFR+, DCFR, PCFR+).

Implements bit-exact full-tree counterfactual value computation via von Stengel's sparse
Sequence-Form matrices (A @ y and B.T @ x) with bottom-up infoset dynamic programming:
- Exact CFR+ (Tammelin 2014): alternating updates, regret flooring R^+ = max(0, R^+ + r),
  and linear reach-weighted strategy averaging.
- Exact DCFR (Brown & Sandholm 2019): discounted positive/negative regrets and polynomial averaging.
- Exact Predictive CFR+ (PCFR+, Farina et al. 2021): optimistic prediction step for rapid O(1/T) convergence.

Zero Monte Carlo variance: every iteration computes exact counterfactual values across all
information sets and optionally logs exact best-response exploitability trajectories.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from win_anygame.kernel.efg import ExploitabilityCertificate, ExtensiveFormGame, StrategyProfile


@dataclass
class CFRResult:
    algorithm: str
    iterations_executed: int
    converged: bool
    elapsed_seconds: float
    profile: StrategyProfile
    certificate: ExploitabilityCertificate
    exploitability_history: list[tuple[int, float]] = field(default_factory=list)


def solve_cfr_plus(
    game: ExtensiveFormGame,
    max_iterations: int = 10_000,
    target_epsilon: float = 1e-4,
    variant: Literal["cfr_plus", "pcfr_plus", "dcfr"] = "cfr_plus",
    check_every: int = 100,
    linear_avg_delay: int = 0,
    dcfr_alpha: float = 1.5,
    dcfr_beta: float = 0.0,
    dcfr_gamma: float = 2.0,
    tremble_eps: float = 0.0,
) -> CFRResult:
    """Solve a 2-player extensive-form game with exact CFR+ / PCFR+ / DCFR.

    When `tremble_eps > 0` (Farina, Kroer & Sandholm 2017 Behavioral-Space Perturbed CFR+),
    every behavioral distribution is projected onto the eta-trembled simplex
        pi^(eta)(a | I) = (1 - eta) * pi_RM+(a | I) + eta / |A(I)|
    preventing depth-underflow and ensuring strictly positive reach at every off-path infoset.
    """
    if tremble_eps < 0.0 or tremble_eps >= 1.0:
        raise ValueError(f"tremble_eps must be in [0, 1), got {tremble_eps!r}.")
    t0 = time.perf_counter()
    sf = game.to_sequence_form()
    # Exact affine payoff normalization (A -> (A - mu0 * P_term) / span0) makes CFR+ bit-exact
    # scale-invariant across 1e-9 .. 1e+12 payoff magnitudes without altering Nash equilibria.
    span0 = game.payoff_span[0]
    span1 = game.payoff_span[1]
    mu0 = 0.5 * (game.payoff_min[0] + game.payoff_max[0])
    mu1 = 0.5 * (game.payoff_min[1] + game.payoff_max[1])
    A = ((sf.A - mu0 * sf.P_term) / span0).tocsc() if span0 > 0.0 else sf.A
    BT = (((sf.B - mu1 * sf.P_term) / span1).T).tocsc() if span1 > 0.0 else sf.B.T.tocsc()

    # Pre-index infoset topology per player for fast inner loops
    infosets_p = game.infosets_by_player
    num_isets = (len(infosets_p[0]), len(infosets_p[1]))
    num_seqs = game.num_sequences

    parent_seq: tuple[list[int], list[int]] = ([], [])
    seq_slices: tuple[list[tuple[int, int]], list[tuple[int, int]]] = ([], [])
    n_actions: tuple[list[int], list[int]] = ([], [])
    children_of_seq: tuple[list[list[int]], list[list[int]]] = (
        [[] for _ in range(num_seqs[0])],
        [[] for _ in range(num_seqs[1])],
    )

    for p in (0, 1):
        for iset in infosets_p[p]:
            parent_seq[p].append(iset.parent_seq)
            start = iset.seq_ids[0]
            end = iset.seq_ids[-1] + 1
            # Verify contiguous sequence allocation (guaranteed by EFG compiler)
            assert list(iset.seq_ids) == list(range(start, end))
            seq_slices[p].append((start, end))
            n_actions[p].append(len(iset.actions))
            children_of_seq[p][iset.parent_seq].append(iset.local_idx)

    # Regret vectors indexed by sequence id (index 0 unused)
    regrets = [np.zeros(num_seqs[0], dtype=np.float64), np.zeros(num_seqs[1], dtype=np.float64)]
    last_inst_regret = [np.zeros(num_seqs[0], dtype=np.float64), np.zeros(num_seqs[1], dtype=np.float64)]

    # Current behavioral strategies stored flat over sequence ids (1..num_seqs-1)
    curr_strat = [np.zeros(num_seqs[0], dtype=np.float64), np.zeros(num_seqs[1], dtype=np.float64)]
    curr_plan = [np.zeros(num_seqs[0], dtype=np.float64), np.zeros(num_seqs[1], dtype=np.float64)]
    avg_plan = [np.zeros(num_seqs[0], dtype=np.float64), np.zeros(num_seqs[1], dtype=np.float64)]
    avg_weight_sum = [0.0, 0.0]

    # Initialize uniform strategy and realization plan
    for p in (0, 1):
        curr_plan[p][0] = 1.0
        for idx in range(num_isets[p]):
            s, e = seq_slices[p][idx]
            k = n_actions[p][idx]
            u = 1.0 / k
            curr_strat[p][s:e] = u
            p_reach = curr_plan[p][parent_seq[p][idx]]
            curr_plan[p][s:e] = p_reach * u

    def _update_strategy_and_plan(p: int, use_prediction: bool) -> None:
        reg = regrets[p]
        last_r = last_inst_regret[p]
        strat = curr_strat[p]
        plan = curr_plan[p]
        plan[0] = 1.0
        for idx in range(num_isets[p]):
            s, e = seq_slices[p][idx]
            if use_prediction:
                eff = np.maximum(reg[s:e] + last_r[s:e], 0.0)
            else:
                eff = np.maximum(reg[s:e], 0.0)
            total = float(np.sum(eff))
            if total > 1e-30:
                probs = eff / total
            else:
                probs = np.full(e - s, 1.0 / (e - s), dtype=np.float64)
            if tremble_eps > 0.0:
                probs = (1.0 - tremble_eps) * probs + (tremble_eps / float(e - s))
            strat[s:e] = probs
            plan[s:e] = plan[parent_seq[p][idx]] * probs

    def _compute_regrets_and_update(p: int, opp_plan: np.ndarray, t: int) -> None:
        g = np.asarray((A @ opp_plan) if p == 0 else (BT @ opp_plan), dtype=np.float64).ravel()
        v_iset = np.zeros(num_isets[p], dtype=np.float64)
        strat = curr_strat[p]
        reg = regrets[p]
        last_r = last_inst_regret[p]
        ch_of_seq = children_of_seq[p]

        # Bottom-up exact counterfactual value & regret sweep
        for idx in range(num_isets[p] - 1, -1, -1):
            s, e = seq_slices[p][idx]
            q_vals = g[s:e].copy()
            for offset, sid in enumerate(range(s, e)):
                ch_list = ch_of_seq[sid]
                if ch_list:
                    acc = 0.0
                    for c_idx in ch_list:
                        acc += v_iset[c_idx]
                    q_vals[offset] += acc
            v = float(np.dot(strat[s:e], q_vals))
            v_iset[idx] = v
            inst_r = q_vals - v
            last_r[s:e] = inst_r

            if variant == "dcfr":
                # Discount previous regrets before adding instantaneous regret
                if t > 1:
                    t_prev = float(t - 1)
                    pos_scale = (t_prev ** dcfr_alpha) / (t_prev ** dcfr_alpha + 1.0)
                    neg_scale = (t_prev ** dcfr_beta) / (t_prev ** dcfr_beta + 1.0) if dcfr_beta > 0 else 0.0
                    cur = reg[s:e]
                    reg[s:e] = np.where(cur > 0.0, cur * pos_scale, cur * neg_scale) + inst_r
                else:
                    reg[s:e] = inst_r
            else:
                # CFR+ and PCFR+: floor cumulative regrets at 0
                reg[s:e] = np.maximum(reg[s:e] + inst_r, 0.0)

    def _build_avg_profile() -> StrategyProfile:
        p0_plan = avg_plan[0] / avg_weight_sum[0] if avg_weight_sum[0] > 0 else curr_plan[0]
        p1_plan = avg_plan[1] / avg_weight_sum[1] if avg_weight_sum[1] > 0 else curr_plan[1]
        return StrategyProfile(
            p0=game.realization_to_behavioral(0, p0_plan),
            p1=game.realization_to_behavioral(1, p1_plan),
        )

    history: list[tuple[int, float]] = []
    converged = False
    best_profile: StrategyProfile | None = None
    best_cert: ExploitabilityCertificate | None = None
    it_done = 0

    for t in range(1, max_iterations + 1):
        it_done = t
        if variant == "dcfr":
            w = float(t) ** dcfr_gamma
        elif variant == "pcfr_plus":
            w = float(t) ** 2
        else:
            w = float(max(0, t - linear_avg_delay))

        # Exact Alternating CFR+ / PCFR+ / DCFR (Tammelin 2014, Burch et al. 2019, Farina et al. 2021):
        # 1) P0 evaluates regret of current x^t against y^t, accumulates x^t, then updates x^{t+1}
        _compute_regrets_and_update(0, curr_plan[1], t)
        if w > 0.0:
            avg_plan[0] += w * curr_plan[0]
            avg_weight_sum[0] += w
        _update_strategy_and_plan(0, use_prediction=(variant == "pcfr_plus"))

        # 2) P1 evaluates regret of current y^t against FRESH x^{t+1}, accumulates y^t, then updates y^{t+1}
        _compute_regrets_and_update(1, curr_plan[0], t)
        if w > 0.0:
            avg_plan[1] += w * curr_plan[1]
            avg_weight_sum[1] += w
        _update_strategy_and_plan(1, use_prediction=(variant == "pcfr_plus"))

        if (t % check_every == 0) or (t == max_iterations):
            prof = _build_avg_profile()
            cert = game.certify_exploitability(prof, epsilon_threshold=target_epsilon)
            history.append((t, cert.max_exploitability))
            if best_cert is None or cert.relative_exploitability < best_cert.relative_exploitability:
                best_cert = cert
                best_profile = prof
            if cert.certified_epsilon_1e4:
                converged = True
                break

    assert best_profile is not None and best_cert is not None
    elapsed = time.perf_counter() - t0
    return CFRResult(
        algorithm=variant,
        iterations_executed=it_done,
        converged=converged,
        elapsed_seconds=elapsed,
        profile=best_profile,
        certificate=best_cert,
        exploitability_history=history,
    )
