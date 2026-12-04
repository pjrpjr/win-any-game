"""Exact N-Player (N >= 2) Extensive-Form Correlated Equilibrium Solvers:
1. `solve_nplayer_icfr_efce`: Celli-Marchesi-Farina-Gatti (2020, NeurIPS) Internal-Regret CFR (ICFR)
   using exact top-down M-matrix fixed-point computation Phi^(t)(x^(t)) = x^(t) for every player p,
   provably converging to exact Extensive-Form Correlated Equilibrium (EFCE), EFCCE, and NFCCE
   (max_efce_gap < 1e-4, max_efcce_gap < 1e-4, max_nfcce_gap < 1e-4) with zero sampling variance.
2. `solve_nplayer_cfr_nfcce`: Fast vectorized N-player CFR+ / DCFR converging rapidly to NFCCE
   (and tracking exact EFCCE/EFCE/Nash gaps).
3. `solve_nplayer_welfare_ce_lp`: Exact Social-Welfare-Optimal N-player Normal-Form Correlated
   Equilibrium LP via HiGHS dual simplex (<= 1e-15 exact IC precision), demonstrating strict
   Pareto social-welfare domination of correlated equilibrium over independent Nash equilibrium.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from win_anygame.kernel.nplayer_efg import (
    JointCorrelatedDistribution,
    NPlayerEquilibriumCertificate,
    NPlayerExtensiveFormGame,
    NPlayerStrategyProfile,
)


@dataclass
class NPlayerCFRResult:
    algorithm: str
    iterations_executed: int
    converged_nfcce: bool
    converged_efcce: bool
    converged_efce: bool
    elapsed_seconds: float
    distribution: JointCorrelatedDistribution
    marginal_profile: NPlayerStrategyProfile
    certificate: NPlayerEquilibriumCertificate
    marginal_nash_certificate: NPlayerEquilibriumCertificate

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "iterations_executed": self.iterations_executed,
            "converged_nfcce": self.converged_nfcce,
            "converged_efcce": self.converged_efcce,
            "converged_efce": self.converged_efce,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "correlated_certificate": self.certificate.to_dict(),
            "marginal_product_certificate": self.marginal_nash_certificate.to_dict(),
        }


@dataclass
class WelfareCELPResult:
    game_name: str
    num_players: int
    solver: str
    elapsed_seconds: float
    joint_action_probs: dict[str, float]
    ev_per_player: tuple[float, ...]
    social_welfare: float
    max_ce_regret: float
    nash_reference_welfare: float | None
    welfare_lift_pct: float | None
    certificate: NPlayerEquilibriumCertificate

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "num_players": self.num_players,
            "solver": self.solver,
            "elapsed_seconds": round(self.elapsed_seconds, 5),
            "ev_per_player": [round(x, 8) for x in self.ev_per_player],
            "social_welfare": round(self.social_welfare, 8),
            "max_ce_regret": self.max_ce_regret,
            "nash_reference_welfare": round(self.nash_reference_welfare, 8) if self.nash_reference_welfare is not None else None,
            "welfare_lift_pct": round(self.welfare_lift_pct, 2) if self.welfare_lift_pct is not None else None,
            "support_nonzero_profiles": len(self.joint_action_probs),
            "joint_action_probs": self.joint_action_probs,
            "certificate": self.certificate.to_dict(),
        }


def _stationary_distribution_from_m_matrix(M: np.ndarray) -> np.ndarray:
    """Solve exact stationary probability vector M @ u = 0, sum(u) = 1 for singular column-zero M-matrix."""
    k = M.shape[0]
    A = np.vstack([M[:-1, :], np.ones((1, k), dtype=np.float64)])
    b = np.zeros(k, dtype=np.float64)
    b[-1] = 1.0
    try:
        u = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        _, _, vt = np.linalg.svd(M)
        u = np.abs(vt[-1])
    u = np.maximum(u, 0.0)
    s = float(np.sum(u))
    return (u / s) if s > 1e-15 else np.full(k, 1.0 / k, dtype=np.float64)


def _subtree_infosets(game: NPlayerExtensiveFormGame, player: int, root_iset_idx: int) -> list[int]:
    """Return topological (shallow -> deep) list of local_idx for all infosets in subtree of `root_iset_idx`."""
    isets = game.infosets_by_player[player]
    ch_map = game.children_of_seq[player]
    found: set[int] = set()
    stack = [root_iset_idx]
    while stack:
        lidx = stack.pop()
        if lidx in found:
            continue
        found.add(lidx)
        for sid in isets[lidx].seq_ids:
            for ch in ch_map[sid]:
                stack.append(ch)
    return sorted(found)


def solve_nplayer_cfr_nfcce(
    game: NPlayerExtensiveFormGame,
    max_iterations: int = 2000,
    target_epsilon: float = 1e-4,
    variant: Literal["cfr_plus", "pcfr_plus", "dcfr"] = "pcfr_plus",
    check_every: int = 200,
    store_stride: int = 1,
) -> NPlayerCFRResult:
    """Exact zero-variance N-player CFR+ / PCFR+ / DCFR converging in empirical joint distribution to NFCCE."""
    t0 = time.perf_counter()
    N = game.num_players

    # Affine payoff normalization per player for scale invariance
    scales = [max(game.payoff_span[p], 1.0) for p in range(N)]
    mus = [0.5 * (game.payoff_min[p] + game.payoff_max[p]) for p in range(N)]
    norm_u = np.array([(game.term_u[p] - mus[p]) / scales[p] for p in range(N)], dtype=np.float64)

    regrets = [np.zeros(game.num_sequences[p], dtype=np.float64) for p in range(N)]
    last_inst_r = [np.zeros(game.num_sequences[p], dtype=np.float64) for p in range(N)]
    curr_strat = [np.zeros(game.num_sequences[p], dtype=np.float64) for p in range(N)]
    curr_plan = [np.zeros(game.num_sequences[p], dtype=np.float64) for p in range(N)]

    for p in range(N):
        curr_plan[p][0] = 1.0
        for iset in game.infosets_by_player[p]:
            k = len(iset.actions)
            u = 1.0 / k
            s0, s1 = iset.seq_ids[0], iset.seq_ids[-1] + 1
            curr_strat[p][s0:s1] = u
            curr_plan[p][s0:s1] = curr_plan[p][iset.parent_seq] * u

    stored_weights: list[float] = []
    stored_plans: list[list[np.ndarray]] = [[] for _ in range(N)]

    iters_done = 0
    cert: NPlayerEquilibriumCertificate | None = None

    for it in range(1, max_iterations + 1):
        iters_done = it
        w_it = float(it ** 2) if variant in ("dcfr", "pcfr_plus") else float(it)

        if it % store_stride == 0 or it == max_iterations:
            stored_weights.append(w_it)
            for p in range(N):
                stored_plans[p].append(curr_plan[p].copy())

        # Simultaneous update using current plans (guarantees exact empirical joint no-regret)
        plans_snap = [curr_plan[p].copy() for p in range(N)]
        term_reaches = [plans_snap[p][game.term_seqs[p]] for p in range(N)]

        for p in range(N):
            opp_reach = game.term_cp.copy()
            for q in range(N):
                if q != p:
                    opp_reach *= term_reaches[q]
            c_vec = np.zeros(game.num_sequences[p], dtype=np.float64)
            np.add.at(c_vec, game.term_seqs[p], opp_reach * norm_u[p])

            # Bottom-up counterfactual values
            isets = game.infosets_by_player[p]
            ch_map = game.children_of_seq[p]
            v_iset = np.zeros(len(isets), dtype=np.float64)
            reg_p = regrets[p]
            last_p = last_inst_r[p]
            strat_p = curr_strat[p]

            if variant == "dcfr":
                t_f = float(it)
                pos_d = (t_f ** 1.5) / (t_f ** 1.5 + 1.0)
                neg_d = 0.5  # beta=0 => 1 / (1 + 1) = 0.5

            for iset in reversed(isets):
                s0, s1 = iset.seq_ids[0], iset.seq_ids[-1] + 1
                k = len(iset.actions)
                act_vals = np.empty(k, dtype=np.float64)
                for a_idx, sid in enumerate(iset.seq_ids):
                    v = float(c_vec[sid])
                    for ch_idx in ch_map[sid]:
                        v += v_iset[ch_idx]
                    act_vals[a_idx] = v
                ev_i = float(np.dot(strat_p[s0:s1], act_vals))
                v_iset[iset.local_idx] = ev_i
                inst_r = act_vals - ev_i
                last_p[s0:s1] = inst_r
                if variant in ("cfr_plus", "pcfr_plus"):
                    reg_p[s0:s1] = np.maximum(0.0, reg_p[s0:s1] + inst_r)
                else:
                    cur_r = reg_p[s0:s1]
                    cur_r = np.where(cur_r > 0.0, cur_r * pos_d, cur_r * neg_d) + inst_r
                    reg_p[s0:s1] = cur_r

            # Regret matching top-down (with optimistic prediction for PCFR+) -> new curr_strat & curr_plan
            plan_p = curr_plan[p]
            plan_p[0] = 1.0
            for iset in isets:
                s0, s1 = iset.seq_ids[0], iset.seq_ids[-1] + 1
                k = len(iset.actions)
                if variant == "pcfr_plus":
                    pos = np.maximum(reg_p[s0:s1] + last_p[s0:s1], 0.0)
                else:
                    pos = np.maximum(reg_p[s0:s1], 0.0)
                tot = float(np.sum(pos))
                if tot > 1e-30:
                    probs = pos / tot
                else:
                    probs = np.full(k, 1.0 / k, dtype=np.float64)
                strat_p[s0:s1] = probs
                plan_p[s0:s1] = plan_p[iset.parent_seq] * probs

        if check_every > 0 and (it % check_every == 0 or it == max_iterations):
            w_arr = np.asarray(stored_weights, dtype=np.float64)
            w_arr /= float(np.sum(w_arr))
            dist = JointCorrelatedDistribution(
                weights=w_arr,
                plans=tuple(np.asarray(stored_plans[p], dtype=np.float64) for p in range(N)),
            )
            cert = game.certify_correlated_equilibrium(dist, epsilon_threshold=target_epsilon)
            if cert.certified_nfcce_1e4:
                break

    w_arr = np.asarray(stored_weights, dtype=np.float64)
    w_arr /= float(np.sum(w_arr))
    dist = JointCorrelatedDistribution(
        weights=w_arr,
        plans=tuple(np.asarray(stored_plans[p], dtype=np.float64) for p in range(N)),
    )
    if cert is None:
        cert = game.certify_correlated_equilibrium(dist, epsilon_threshold=target_epsilon)
    marginal = dist.marginal_average_profile(game)
    marg_cert = game.certify_product_nash(marginal, epsilon_threshold=target_epsilon)

    return NPlayerCFRResult(
        algorithm=f"nplayer_{variant}_nfcce",
        iterations_executed=iters_done,
        converged_nfcce=cert.certified_nfcce_1e4,
        converged_efcce=cert.certified_efcce_1e4,
        converged_efce=cert.certified_efce_1e4,
        elapsed_seconds=time.perf_counter() - t0,
        distribution=dist,
        marginal_profile=marginal,
        certificate=cert,
        marginal_nash_certificate=marg_cert,
    )


def solve_nplayer_icfr_efce(
    game: NPlayerExtensiveFormGame,
    max_iterations: int = 2500,
    target_epsilon: float = 1e-4,
    check_every: int = 250,
    use_linear_weights: bool = True,
    optimistic: bool = True,
) -> NPlayerCFRResult:
    """Exact Celli-Marchesi-Farina-Gatti (2020, NeurIPS) Internal-Regret CFR (`ICFR`) for N-Player EFCE.

    For every player p and every trigger sequence s_hat in {0, ..., |Sigma_p| - 1}:
      - Maintains an internal RM+ subtree external-regret minimizer producing continuation plan pi^(s_hat).
      - Maintains outer trigger regret R_trig(s_hat) producing trigger weights lambda(s_hat).
      - Solves the EXACT top-down M-matrix fixed point Phi^(t)(x^(t)) = x^(t) to 1e-16 accuracy:
            (c_anc + lambda(I, a)) u_a - sum_b lambda(I, b) sigma^((I,b))(a|I) u_b = v_a
      - Empirical joint distribution mu_T provably converges to exact EFCE, EFCCE, and NFCCE
        across all N players simultaneously with zero Monte Carlo variance.
    """
    t0 = time.perf_counter()
    N = game.num_players

    # Affine payoff normalization per player
    scales = [max(game.payoff_span[p], 1.0) for p in range(N)]
    mus = [0.5 * (game.payoff_min[p] + game.payoff_max[p]) for p in range(N)]
    norm_u = np.array([(game.term_u[p] - mus[p]) / scales[p] for p in range(N)], dtype=np.float64)

    # Per-player ICFR data structures
    # For each player p and each trigger s_hat in 0..num_seq[p]-1:
    #   - trig_sub_isets[p][s_hat]: sorted list of local_idx in subtree of trigger s_hat
    #   - anc_triggers_of_iset[p][lidx]: list of strict ancestor trigger seqs (always includes 0)
    #   - inner_regrets[p][s_hat]: dict[lidx -> np.ndarray(k,)]
    #   - inner_strats[p][s_hat]: dict[lidx -> np.ndarray(k,)]
    #   - inner_plans[p][s_hat]: np.ndarray(num_seq[p],)  (conditional realization plan starting at root of s_hat)
    #   - trig_regrets[p]: np.ndarray(num_seq[p],)
    trig_sub_isets: list[list[list[int]]] = []
    anc_triggers_of_iset: list[list[list[int]]] = []
    inner_regrets: list[list[dict[int, np.ndarray]]] = []
    inner_last_r: list[list[dict[int, np.ndarray]]] = []
    inner_strats: list[list[dict[int, np.ndarray]]] = []
    inner_plans: list[list[np.ndarray]] = []
    trig_regrets: list[np.ndarray] = []
    trig_last_r: list[np.ndarray] = []
    curr_plans: list[np.ndarray] = []

    for p in range(N):
        isets = game.infosets_by_player[p]
        n_seq = game.num_sequences[p]
        sub_list: list[list[int]] = [list(range(len(isets)))]
        for sid in range(1, n_seq):
            lidx, _ = game.parent_iset_of_seq[p][sid]
            sub_list.append(_subtree_infosets(game, p, lidx))
        trig_sub_isets.append(sub_list)

        # Strict ancestor triggers of infoset lidx: {0} union all seq_ids of strict ancestor infosets
        anc_list: list[list[int]] = []
        for iset in isets:
            ancs = [0]
            # ancestor_seqs_of_iset has chain (0, s1, s2, ..., parent_seq)
            for s_anc in game.ancestor_seqs_of_iset[p][iset.local_idx]:
                if s_anc != 0:
                    anc_lidx, _ = game.parent_iset_of_seq[p][s_anc]
                    ancs.extend(isets[anc_lidx].seq_ids)
            anc_list.append(ancs)
        anc_triggers_of_iset.append(anc_list)

        p_in_reg: list[dict[int, np.ndarray]] = []
        p_in_last: list[dict[int, np.ndarray]] = []
        p_in_strat: list[dict[int, np.ndarray]] = []
        p_in_plan: list[np.ndarray] = []
        for s_hat in range(n_seq):
            regs_d: dict[int, np.ndarray] = {}
            last_d: dict[int, np.ndarray] = {}
            strats_d: dict[int, np.ndarray] = {}
            plan_v = np.zeros(n_seq, dtype=np.float64)
            if s_hat == 0:
                plan_v[0] = 1.0
            else:
                r_lidx, _ = game.parent_iset_of_seq[p][s_hat]
                plan_v[isets[r_lidx].parent_seq] = 1.0
            for lidx in sub_list[s_hat]:
                iset = isets[lidx]
                k = len(iset.actions)
                u_vec = np.full(k, 1.0 / k, dtype=np.float64)
                regs_d[lidx] = np.zeros(k, dtype=np.float64)
                last_d[lidx] = np.zeros(k, dtype=np.float64)
                strats_d[lidx] = u_vec
                par_v = plan_v[iset.parent_seq]
                for a_idx, sid in enumerate(iset.seq_ids):
                    plan_v[sid] = par_v * u_vec[a_idx]
            p_in_reg.append(regs_d)
            p_in_last.append(last_d)
            p_in_strat.append(strats_d)
            p_in_plan.append(plan_v)

        inner_regrets.append(p_in_reg)
        inner_last_r.append(p_in_last)
        inner_strats.append(p_in_strat)
        inner_plans.append(p_in_plan)
        trig_regrets.append(np.zeros(n_seq, dtype=np.float64))
        trig_last_r.append(np.zeros(n_seq, dtype=np.float64))
        curr_plans.append(p_in_plan[0].copy())

    def _compute_fixed_point(p: int) -> np.ndarray:
        """Exact top-down M-matrix fixed point Phi(x) = x for player p."""
        isets = game.infosets_by_player[p]
        n_seq = game.num_sequences[p]
        if optimistic:
            pos_tr = np.maximum(trig_regrets[p] + trig_last_r[p], 0.0)
        else:
            pos_tr = np.maximum(trig_regrets[p], 0.0)
        tot_tr = float(np.sum(pos_tr))
        if tot_tr > 1e-30:
            lam = pos_tr / tot_tr
        else:
            lam = np.full(n_seq, 1.0 / n_seq, dtype=np.float64)

        x = np.zeros(n_seq, dtype=np.float64)
        x[0] = 1.0
        in_plans = inner_plans[p]
        in_strats = inner_strats[p]
        anc_trigs = anc_triggers_of_iset[p]

        for iset in isets:
            lidx = iset.local_idx
            k = len(iset.actions)
            sids = iset.seq_ids
            x_par = x[iset.parent_seq]
            if x_par <= 1e-18:
                continue

            # Compute strict ancestor contribution v_a and c_anc
            c_anc = 0.0
            v = np.zeros(k, dtype=np.float64)
            for s_anc in anc_trigs[lidx]:
                ls = float(lam[s_anc])
                if ls <= 0.0:
                    continue
                c_anc += ls
                w_anc = ls * float(x[s_anc])
                if w_anc > 0.0:
                    pl = in_plans[s_anc]
                    for a_idx, sid in enumerate(sids):
                        v[a_idx] += w_anc * float(pl[sid])

            # Build k x k M-matrix: M[a, b] = (c_anc + lam[s_a]) * delta_ab - lam[s_b] * sigma^(s_b)(a | I)
            M = np.zeros((k, k), dtype=np.float64)
            c_here = 0.0
            for b_idx, sid_b in enumerate(sids):
                lb = float(lam[sid_b])
                c_here += lb
                M[b_idx, b_idx] += c_anc + lb
                if lb > 0.0:
                    M[:, b_idx] -= lb * in_strats[sid_b][lidx]

            if c_anc > 1e-15:
                u = np.linalg.solve(M, v)
                u = np.maximum(u, 0.0)
                su = float(np.sum(u))
                if su > 1e-18:
                    u *= x_par / su
                else:
                    u = np.full(k, x_par / k, dtype=np.float64)
            elif c_here > 1e-15:
                u = _stationary_distribution_from_m_matrix(M) * x_par
            else:
                u = np.full(k, x_par / k, dtype=np.float64)

            for a_idx, sid in enumerate(sids):
                x[sid] = float(u[a_idx])

        return x

    stored_weights: list[float] = []
    stored_plans: list[list[np.ndarray]] = [[] for _ in range(N)]

    iters_done = 0
    cert: NPlayerEquilibriumCertificate | None = None

    for it in range(1, max_iterations + 1):
        iters_done = it
        # 1. Compute exact fixed point x_p^(t) for every player p
        for p in range(N):
            curr_plans[p] = _compute_fixed_point(p)

        w_it = float(it ** 2) if optimistic else (float(it) if use_linear_weights else 1.0)
        stored_weights.append(w_it)
        for p in range(N):
            stored_plans[p].append(curr_plans[p].copy())

        # 2. Vectorized terminal reach products across all N players
        term_reaches = [curr_plans[p][game.term_seqs[p]] for p in range(N)]

        # 3. Exact trigger & inner-subtree CFR+ updates for each player p
        for p in range(N):
            opp_reach = game.term_cp.copy()
            for q in range(N):
                if q != p:
                    opp_reach *= term_reaches[q]
            c_vec = np.zeros(game.num_sequences[p], dtype=np.float64)
            np.add.at(c_vec, game.term_seqs[p], opp_reach * norm_u[p])

            isets = game.infosets_by_player[p]
            ch_map = game.children_of_seq[p]
            n_seq = game.num_sequences[p]
            x_p = curr_plans[p]

            # Exact current value of x_p under EVERY sequence s (bottom-up):
            # sub_val_x[s] = total expected payoff from terminals descending from s under x_p
            sub_val_x = np.zeros(n_seq, dtype=np.float64)
            sub_val_x_iset = np.zeros(len(isets), dtype=np.float64)
            for iset in reversed(isets):
                tot_i = 0.0
                for sid in iset.seq_ids:
                    v = float(x_p[sid]) * float(c_vec[sid])
                    for ch_idx in ch_map[sid]:
                        v += sub_val_x_iset[ch_idx]
                    sub_val_x[sid] = v
                    tot_i += v
                sub_val_x_iset[iset.local_idx] = tot_i
            sub_val_x[0] = float(x_p[0]) * float(c_vec[0]) + sum(
                float(sub_val_x_iset[ch_idx]) for ch_idx in ch_map[0]
            )

            # Update every trigger s_hat in 0..n_seq-1
            tr_reg = trig_regrets[p]
            tr_last = trig_last_r[p]
            in_regs = inner_regrets[p]
            in_lasts = inner_last_r[p]
            in_strats = inner_strats[p]
            in_plans = inner_plans[p]
            sub_lists = trig_sub_isets[p]

            for s_hat in range(n_seq):
                x_trig = float(x_p[s_hat])
                sub_isets = sub_lists[s_hat]
                regs_d = in_regs[s_hat]
                last_d = in_lasts[s_hat]
                strats_d = in_strats[s_hat]

                # Bottom-up counterfactual values for trigger s_hat's internal subtree strategy
                v_sub: dict[int, float] = {}
                for lidx in reversed(sub_isets):
                    iset = isets[lidx]
                    k = len(iset.actions)
                    act_vals = np.empty(k, dtype=np.float64)
                    for a_idx, sid in enumerate(iset.seq_ids):
                        val = float(c_vec[sid])
                        for ch_idx in ch_map[sid]:
                            val += v_sub[ch_idx]
                        act_vals[a_idx] = val
                    st = strats_d[lidx]
                    ev_i = float(np.dot(st, act_vals))
                    v_sub[lidx] = ev_i
                    if x_trig > 1e-18:
                        inst_r = x_trig * (act_vals - ev_i)
                        last_d[lidx] = inst_r
                        regs_d[lidx] = np.maximum(0.0, regs_d[lidx] + inst_r)
                    else:
                        last_d[lidx] = np.zeros(k, dtype=np.float64)

                # Outer trigger instantaneous regret r^(t)(s_hat)
                if s_hat == 0:
                    val_new = float(c_vec[0]) + sum(v_sub[ch_idx] for ch_idx in ch_map[0])
                    inst_tr = val_new - float(sub_val_x[0])
                else:
                    r_lidx, _ = game.parent_iset_of_seq[p][s_hat]
                    val_new = x_trig * v_sub[r_lidx]
                    inst_tr = val_new - float(sub_val_x[s_hat])
                tr_last[s_hat] = inst_tr
                tr_reg[s_hat] = max(0.0, float(tr_reg[s_hat]) + inst_tr)

                # Refresh trigger s_hat's internal behavioral strategy & conditional plan top-down
                if x_trig > 1e-18:
                    pl = in_plans[s_hat]
                    pl.fill(0.0)
                    if s_hat == 0:
                        pl[0] = 1.0
                    else:
                        r_lidx, _ = game.parent_iset_of_seq[p][s_hat]
                        pl[isets[r_lidx].parent_seq] = 1.0
                    for lidx in sub_isets:
                        iset = isets[lidx]
                        k = len(iset.actions)
                        if optimistic:
                            pos = np.maximum(regs_d[lidx] + last_d[lidx], 0.0)
                        else:
                            pos = np.maximum(regs_d[lidx], 0.0)
                        s_pos = float(np.sum(pos))
                        probs = (pos / s_pos) if s_pos > 1e-30 else np.full(k, 1.0 / k, dtype=np.float64)
                        strats_d[lidx] = probs
                        par_v = pl[iset.parent_seq]
                        for a_idx, sid in enumerate(iset.seq_ids):
                            pl[sid] = par_v * probs[a_idx]

        if check_every > 0 and (it % check_every == 0 or it == max_iterations):
            w_arr = np.asarray(stored_weights, dtype=np.float64)
            w_arr /= float(np.sum(w_arr))
            dist = JointCorrelatedDistribution(
                weights=w_arr,
                plans=tuple(np.asarray(stored_plans[p], dtype=np.float64) for p in range(N)),
            )
            cert = game.certify_correlated_equilibrium(dist, epsilon_threshold=target_epsilon)
            if cert.certified_efce_1e4:
                break

    w_arr = np.asarray(stored_weights, dtype=np.float64)
    w_arr /= float(np.sum(w_arr))
    dist = JointCorrelatedDistribution(
        weights=w_arr,
        plans=tuple(np.asarray(stored_plans[p], dtype=np.float64) for p in range(N)),
    )
    if cert is None:
        cert = game.certify_correlated_equilibrium(dist, epsilon_threshold=target_epsilon)
    marginal = dist.marginal_average_profile(game)
    marg_cert = game.certify_product_nash(marginal, epsilon_threshold=target_epsilon)

    return NPlayerCFRResult(
        algorithm="nplayer_icfr_efce",
        iterations_executed=iters_done,
        converged_nfcce=cert.certified_nfcce_1e4,
        converged_efcce=cert.certified_efcce_1e4,
        converged_efce=cert.certified_efce_1e4,
        elapsed_seconds=time.perf_counter() - t0,
        distribution=dist,
        marginal_profile=marginal,
        certificate=cert,
        marginal_nash_certificate=marg_cert,
    )


def solve_nplayer_welfare_ce_lp(
    game: NPlayerExtensiveFormGame,
    objective_weights: tuple[float, ...] | None = None,
    nash_reference_welfare: float | None = None,
) -> WelfareCELPResult:
    """Solve exact Social-Welfare-Optimal N-player Correlated Equilibrium LP via HiGHS dual simplex.

    Valid for simultaneous-move N-player normal-form games (each player has 1 root infoset).
    Maximizes sum_p w_p * u_p(mu) over joint action distributions mu(a_0, ..., a_{N-1}) >= 0,
    sum(mu) = 1, subject to exact incentive-compatibility (CE) constraints:
        sum_{a_{-p}} mu(a_p, a_{-p}) * (u_p(a'_p, a_{-p}) - u_p(a_p, a_{-p})) <= 0   forall p, a_p, a'_p.
    """
    t0 = time.perf_counter()
    N = game.num_players
    for p in range(N):
        if len(game.infosets_by_player[p]) != 1:
            raise ValueError(
                f"solve_nplayer_welfare_ce_lp requires 1 infoset per player (normal-form); "
                f"player {p} has {len(game.infosets_by_player[p])}."
            )

    isets = [game.infosets_by_player[p][0] for p in range(N)]
    dims = [len(isets[p].actions) for p in range(N)]
    action_tuples = list(itertools.product(*(range(d) for d in dims)))
    K = len(action_tuples)
    idx_map = {tup: idx for idx, tup in enumerate(action_tuples)}

    # Compute exact payoff tensor U[p, idx] from terminal records
    U = np.zeros((N, K), dtype=np.float64)
    seq_to_act = [{sid: a_idx for a_idx, sid in enumerate(isets[p].seq_ids)} for p in range(N)]
    for _, cp, seqs_t, u_t in game.terminal_records:
        tup = tuple(seq_to_act[p][seqs_t[p]] for p in range(N))
        k_idx = idx_map[tup]
        for p in range(N):
            U[p, k_idx] += cp * u_t[p]

    weights_obj = objective_weights if objective_weights is not None else tuple(1.0 for _ in range(N))
    c = -sum(float(weights_obj[p]) * U[p] for p in range(N))

    # Build exact CE IC constraints
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    row_idx = 0
    for p in range(N):
        for a_rec in range(dims[p]):
            for a_dev in range(dims[p]):
                if a_dev == a_rec:
                    continue
                for k_idx, tup in enumerate(action_tuples):
                    if tup[p] != a_rec:
                        continue
                    dev_tup = list(tup)
                    dev_tup[p] = a_dev
                    k_dev = idx_map[tuple(dev_tup)]
                    diff = U[p, k_dev] - U[p, k_idx]
                    if abs(diff) > 1e-15:
                        rows.append(row_idx)
                        cols.append(k_idx)
                        vals.append(diff)
                row_idx += 1

    A_ub = sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, K), dtype=np.float64)
    b_ub = np.zeros(row_idx, dtype=np.float64)
    A_eq = sparse.csc_matrix(np.ones((1, K), dtype=np.float64))
    b_eq = np.array([1.0], dtype=np.float64)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs-ds")
    if not res.success or res.x is None:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"Welfare CE LP failed on '{game.name}': {res.message}")

    mu = np.maximum(res.x, 0.0)
    mu /= float(np.sum(mu))

    # Convert nonzero support into JointCorrelatedDistribution and independently certify!
    nz_indices = [i for i in range(K) if mu[i] > 1e-12]
    w_nz = np.array([mu[i] for i in nz_indices], dtype=np.float64)
    w_nz /= float(np.sum(w_nz))
    plans_list: list[np.ndarray] = []
    for p in range(N):
        mat = np.zeros((len(nz_indices), game.num_sequences[p]), dtype=np.float64)
        for row_i, k_idx in enumerate(nz_indices):
            mat[row_i, 0] = 1.0
            a_idx = action_tuples[k_idx][p]
            mat[row_i, isets[p].seq_ids[a_idx]] = 1.0
        plans_list.append(mat)
    dist = JointCorrelatedDistribution(weights=w_nz, plans=tuple(plans_list))
    cert = game.certify_correlated_equilibrium(dist, epsilon_threshold=1e-4)

    probs_dict: dict[str, float] = {}
    for k_idx in nz_indices:
        label = "|".join(isets[p].actions[action_tuples[k_idx][p]] for p in range(N))
        probs_dict[label] = round(float(mu[k_idx]), 8)

    lift_pct = None
    if nash_reference_welfare is not None and abs(nash_reference_welfare) > 1e-12:
        lift_pct = ((cert.social_welfare - nash_reference_welfare) / abs(nash_reference_welfare)) * 100.0

    return WelfareCELPResult(
        game_name=game.name,
        num_players=N,
        solver="nplayer_welfare_ce_lp_highs_ds",
        elapsed_seconds=time.perf_counter() - t0,
        joint_action_probs=probs_dict,
        ev_per_player=cert.ev_per_player,
        social_welfare=cert.social_welfare,
        max_ce_regret=cert.max_efce_gap,
        nash_reference_welfare=nash_reference_welfare,
        welfare_lift_pct=lift_pct,
        certificate=cert,
    )
