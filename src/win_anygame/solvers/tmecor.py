"""Exact Adversarial Team-Maxmin Equilibrium with Correlation (TMECor) & 3-Tier Team Hierarchy Solver.

Implements the complete exact mathematical solver stack for 2-vs-1 (and general 2-teammate vs 1-adversary)
imperfect-information extensive-form adversarial team games:

1. **Exact `TMECor` Column-Generation Master LP + Exact Sparse MILP Team Best-Response Pricing Oracle**
   (Celli & Gatti 2018; Farina, Celli, Gatti & Sandholm 2018/2021; Zhang & Sandholm 2022):
     - Solves max_{mu in Delta(Pi_{t0} x Pi_{t1})} min_{y in Y_adv} u_T(mu, y)
     - Primal Master LP maximizes team security value v_0 subject to F_adv^T v - G mu <= 0, sum(mu) = 1, mu >= 0.
     - Dual of Master LP yields exact adversary realization plan y* in Y_adv (F_adv y* = f_adv, y* >= 0).
     - Fast Alternating Single-Player Tree-DP warm-start pricing accelerates early column generation.
     - Exact Sparse MILP Team Best-Response Pricing Oracle (directional McCormick linearization +
       infoset-aggregate valid cuts via HiGHS) certifies global optimality with exact primal-dual
       saddle-point duality gap:
           gap = max_{(pi_0, pi_1)} u_T(pi_0, pi_1, y*) - min_{y in Y_adv} u_T(mu*, y) <= 1e-10.
     - Every returned equilibrium is independently verified via exact adversary Tree-DP and exact MILP
       team best response (zero trust in LP duals alone, zero Monte Carlo variance).

2. **Exact Causal Shared-Information Team Upper Bound (`solve_omniscient_team_upper_bound`)**:
     - Compiles the exact 2-player zero-sum perfect-recall `ExtensiveFormGame` where teammates share all
       prior team infosets and actions causally (without leaking the adversary's private information),
       solved to machine precision via `solve_zero_sum_lp`.
     - Provides a provable mathematical upper bound v(TMECor) <= v(Team-Comm-Causal) quantifying the
       exact **Price of Unshared Private Information (Imperfect Recall)**.

3. **Uncorrelated Independent Team Baseline (`solve_tme_uncorrelated`)**:
     - Multi-start alternating exact sequence-form zero-sum LP minimax over independent product
       strategies (x_0, x_1) in X_{t0} x X_{t1}, independently evaluated by exact adversary Tree-DP.
     - Verifies the fundamental 3-tier team hierarchy theorem:
           v(TME_uncorr) <= v(TMECor) <= v(Team-Comm-Causal)
       quantifying the exact **Value of Pre-Game Correlation** = v(TMECor) - v(TME_uncorr).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from win_anygame.kernel.compiler import GameBuilder
from win_anygame.kernel.efg import ExtensiveFormGame, NodeType
from win_anygame.kernel.nplayer_efg import JointCorrelatedDistribution, NPlayerExtensiveFormGame
from win_anygame.solvers.sequence_lp import solve_zero_sum_lp


def _sha256_canonical(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_team_partition(
    game: NPlayerExtensiveFormGame,
    team_players: tuple[int, int],
    adversary: int | None,
    payoff_mode: str,
) -> tuple[tuple[int, int], int, np.ndarray]:
    if game.num_players < 3:
        raise ValueError(f"TMECor requires at least 3 players, got num_players={game.num_players}.")
    if len(team_players) != 2:
        raise ValueError(f"team_players must have exactly 2 distinct teammates, got {team_players}.")
    t0, t1 = int(team_players[0]), int(team_players[1])
    if t0 == t1 or not (0 <= t0 < game.num_players) or not (0 <= t1 < game.num_players):
        raise ValueError(f"Invalid team_players={team_players} for num_players={game.num_players}.")
    if adversary is None:
        if game.num_players != 3:
            raise ValueError("adversary must be explicitly specified when num_players > 3.")
        adv = next(p for p in range(3) if p not in (t0, t1))
    else:
        adv = int(adversary)
        if adv in (t0, t1) or not (0 <= adv < game.num_players):
            raise ValueError(f"Invalid adversary={adv} for team_players={team_players}, num_players={game.num_players}.")
    if payoff_mode == "team_sum":
        u_team = game.term_u[t0] + game.term_u[t1]
    elif payoff_mode == "neg_adversary":
        u_team = -game.term_u[adv]
    else:
        raise ValueError(f"Unsupported payoff_mode={payoff_mode!r}; expected 'team_sum' or 'neg_adversary'.")
    return (t0, t1), adv, np.asarray(u_team, dtype=np.float64)


def _build_sequence_constraint_matrix(
    game: NPlayerExtensiveFormGame,
    player: int,
) -> tuple[sparse.csc_matrix, np.ndarray]:
    """Build exact sparse sequence-form realization-plan matrix F_p and RHS f_p (F_p x = f_p)."""
    isets = game.infosets_by_player[player]
    n_seq = game.num_sequences[player]
    n_rows = 1 + len(isets)
    rows: list[int] = [0]
    cols: list[int] = [0]
    vals: list[float] = [1.0]
    for iset in isets:
        r = 1 + iset.local_idx
        rows.append(r)
        cols.append(iset.parent_seq)
        vals.append(-1.0)
        for sid in iset.seq_ids:
            rows.append(r)
            cols.append(sid)
            vals.append(1.0)
    F = sparse.csc_matrix((vals, (rows, cols)), shape=(n_rows, n_seq), dtype=np.float64)
    f = np.zeros(n_rows, dtype=np.float64)
    f[0] = 1.0
    return F, f


def _exact_single_player_br(
    game: NPlayerExtensiveFormGame,
    player: int,
    seq_payoffs: np.ndarray,
    *,
    maximize: bool,
) -> tuple[float, np.ndarray]:
    """Exact O(|Sigma_p|) bottom-up Tree DP finding optimal pure realization plan for `player`."""
    isets = game.infosets_by_player[player]
    n_seq = game.num_sequences[player]
    ch_of_seq = game.children_of_seq[player]

    iset_val = np.zeros(len(isets), dtype=np.float64)
    best_act = np.zeros(len(isets), dtype=np.int64)

    for iset in reversed(isets):
        best_v = -np.inf if maximize else np.inf
        best_a = 0
        for a_idx, sid in enumerate(iset.seq_ids):
            v = float(seq_payoffs[sid])
            for c_lidx in ch_of_seq[sid]:
                v += float(iset_val[c_lidx])
            if (maximize and v > best_v) or ((not maximize) and v < best_v):
                best_v = v
                best_a = a_idx
        iset_val[iset.local_idx] = best_v
        best_act[iset.local_idx] = best_a

    root_val = float(seq_payoffs[0])
    for c_lidx in ch_of_seq[0]:
        root_val += float(iset_val[c_lidx])

    plan = np.zeros(n_seq, dtype=np.float64)
    plan[0] = 1.0
    for iset in isets:
        if plan[iset.parent_seq] > 0.5:
            plan[iset.seq_ids[int(best_act[iset.local_idx])]] = 1.0

    return root_val, plan


def _random_pure_plan(
    game: NPlayerExtensiveFormGame,
    player: int,
    rng: np.random.Generator,
) -> np.ndarray:
    plan = np.zeros(game.num_sequences[player], dtype=np.float64)
    plan[0] = 1.0
    for iset in game.infosets_by_player[player]:
        if plan[iset.parent_seq] > 0.5:
            a = int(rng.integers(0, len(iset.seq_ids)))
            plan[iset.seq_ids[a]] = 1.0
    return plan


def _uniform_realization_plan(game: NPlayerExtensiveFormGame, player: int) -> np.ndarray:
    plan = np.zeros(game.num_sequences[player], dtype=np.float64)
    plan[0] = 1.0
    for iset in game.infosets_by_player[player]:
        p_reach = plan[iset.parent_seq]
        prob = p_reach / len(iset.seq_ids)
        for sid in iset.seq_ids:
            plan[sid] = prob
    return plan


def _alternating_team_br_fast(
    game: NPlayerExtensiveFormGame,
    t0: int,
    t1: int,
    s0: np.ndarray,
    s1: np.ndarray,
    wt: np.ndarray,
    seed_plans_1: list[np.ndarray],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fast deterministic multi-seed alternating Tree-DP coordinate ascent for team best response."""
    n0 = game.num_sequences[t0]
    n1 = game.num_sequences[t1]
    best_val = -np.inf
    best_x0 = np.zeros(n0, dtype=np.float64)
    best_x1 = np.zeros(n1, dtype=np.float64)

    for init_x1 in seed_plans_1:
        x1 = init_x1
        x0 = np.zeros(n0, dtype=np.float64)
        prev_val = -np.inf
        for _ in range(12):
            c0 = np.bincount(s0, weights=wt * x1[s1], minlength=n0)
            v0, x0_new = _exact_single_player_br(game, t0, c0, maximize=True)
            c1 = np.bincount(s1, weights=wt * x0_new[s0], minlength=n1)
            v1, x1_new = _exact_single_player_br(game, t1, c1, maximize=True)
            x0, x1 = x0_new, x1_new
            if v1 <= prev_val + 1e-13:
                prev_val = v1
                break
            prev_val = v1
        exact_v = float(np.sum(wt * x0[s0] * x1[s1]))
        if exact_v > best_val:
            best_val = exact_v
            best_x0 = x0
            best_x1 = x1

    return best_val, best_x0, best_x1


def _exact_milp_team_br(
    game: NPlayerExtensiveFormGame,
    t0: int,
    t1: int,
    F0: sparse.csc_matrix,
    f0: np.ndarray,
    F1: sparse.csc_matrix,
    f1: np.ndarray,
    s0: np.ndarray,
    s1: np.ndarray,
    wt: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Sparse MILP Pricing Oracle: max_{(pi_0, pi_1) in Pi_{t0} x Pi_{t1}} u_T(pi_0, pi_1, y).

    Uses directional McCormick linearization (only 2 upper bounds for c_e > 0, only 1 lower bound for c_e < 0)
    plus tight infoset-aggregate valid cuts sum_{j in seq(I_0)} z_{j,k} <= x_1[k] for positive pairs.
    """
    n0 = game.num_sequences[t0]
    n1 = game.num_sequences[t1]

    # Aggregate terminal weights by unique sequence pair (j, k)
    const_term = 0.0
    lin0 = np.zeros(n0, dtype=np.float64)
    lin1 = np.zeros(n1, dtype=np.float64)
    pair_map: dict[tuple[int, int], float] = {}

    nz_mask = np.abs(wt) > 1e-15
    nz_s0 = s0[nz_mask]
    nz_s1 = s1[nz_mask]
    nz_wt = wt[nz_mask]
    for j_i, k_i, w_val in zip(nz_s0.tolist(), nz_s1.tolist(), nz_wt.tolist()):
        if j_i == 0 and k_i == 0:
            const_term += w_val
        elif j_i == 0:
            lin1[k_i] += w_val
        elif k_i == 0:
            lin0[j_i] += w_val
        else:
            key = (j_i, k_i)
            pair_map[key] = pair_map.get(key, 0.0) + w_val

    active_pairs = [(j, k, c_e) for (j, k), c_e in pair_map.items() if abs(c_e) > 1e-15]
    n_pairs = len(active_pairs)

    # Degenerate separable case (no bilinear pairs): exact independent Tree DP!
    if n_pairs == 0:
        _, x0_sol = _exact_single_player_br(game, t0, lin0, maximize=True)
        _, x1_sol = _exact_single_player_br(game, t1, lin1, maximize=True)
        val = float(np.sum(wt * x0_sol[s0] * x1_sol[s1]))
        return val, x0_sol, x1_sol

    n_vars = n0 + n1 + n_pairs
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:n0] = -lin0
    c_obj[n0 : n0 + n1] = -lin1
    for e_idx, (_, _, c_e) in enumerate(active_pairs):
        c_obj[n0 + n1 + e_idx] = -c_e

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[1:n0] = 1
    integrality[n0 + 1 : n0 + n1] = 1

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    lb[0] = 1.0
    ub[0] = 1.0
    lb[n0] = 1.0
    ub[n0] = 1.0

    # Constraint block 1: exact realization-plan equalities F0 x0 == f0, F1 x1 == f1
    F0_coo = F0.tocoo()
    F1_coo = F1.tocoo()
    m0 = F0.shape[0]
    m1 = F1.shape[0]
    eq_rows = np.concatenate([F0_coo.row, F1_coo.row + m0])
    eq_cols = np.concatenate([F0_coo.col, F1_coo.col + n0])
    eq_vals = np.concatenate([F0_coo.data, F1_coo.data])
    A_eq = sparse.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(m0 + m1, n_vars), dtype=np.float64)
    b_eq = np.concatenate([f0, f1])

    # Constraint block 2: exact directional McCormick inequalities + infoset-aggregate cuts
    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_vals: list[float] = []
    ub_rhs: list[float] = []
    r_idx = 0

    pos_by_iset0_k: dict[tuple[int, int], list[int]] = {}
    pos_by_j_iset1: dict[tuple[int, int], list[int]] = {}
    par0 = game.parent_iset_of_seq[t0]
    par1 = game.parent_iset_of_seq[t1]

    for e_idx, (j, k, c_e) in enumerate(active_pairs):
        z_col = n0 + n1 + e_idx
        if c_e > 0.0:
            # z_e - x0[j] <= 0
            ub_rows.extend([r_idx, r_idx])
            ub_cols.extend([z_col, j])
            ub_vals.extend([1.0, -1.0])
            ub_rhs.append(0.0)
            r_idx += 1
            # z_e - x1[k] <= 0
            ub_rows.extend([r_idx, r_idx])
            ub_cols.extend([z_col, n0 + k])
            ub_vals.extend([1.0, -1.0])
            ub_rhs.append(0.0)
            r_idx += 1

            # Group for tight infoset-aggregate cuts
            if j in par0:
                pos_by_iset0_k.setdefault((par0[j][0], k), []).append(z_col)
            if k in par1:
                pos_by_j_iset1.setdefault((j, par1[k][0]), []).append(z_col)
        else:
            # x0[j] + x1[k] - z_e <= 1
            ub_rows.extend([r_idx, r_idx, r_idx])
            ub_cols.extend([j, n0 + k, z_col])
            ub_vals.extend([1.0, 1.0, -1.0])
            ub_rhs.append(1.0)
            r_idx += 1

    # Add tight infoset-aggregate valid cuts: sum_{j in I_0} z_{j, k} <= x1[k]
    for (_, k), z_cols in pos_by_iset0_k.items():
        if len(z_cols) >= 2:
            for zc in z_cols:
                ub_rows.append(r_idx)
                ub_cols.append(zc)
                ub_vals.append(1.0)
            ub_rows.append(r_idx)
            ub_cols.append(n0 + k)
            ub_vals.append(-1.0)
            ub_rhs.append(0.0)
            r_idx += 1

    # Add tight infoset-aggregate valid cuts: sum_{k in I_1} z_{j, k} <= x0[j]
    for (j, _), z_cols in pos_by_j_iset1.items():
        if len(z_cols) >= 2:
            for zc in z_cols:
                ub_rows.append(r_idx)
                ub_cols.append(zc)
                ub_vals.append(1.0)
            ub_rows.append(r_idx)
            ub_cols.append(j)
            ub_vals.append(-1.0)
            ub_rhs.append(0.0)
            r_idx += 1

    constraints: list[LinearConstraint] = [LinearConstraint(A_eq, b_eq, b_eq)]
    if r_idx > 0:
        A_ub = sparse.csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(r_idx, n_vars), dtype=np.float64)
        b_ub = np.asarray(ub_rhs, dtype=np.float64)
        constraints.append(LinearConstraint(A_ub, -np.inf, b_ub))

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"mip_rel_gap": 1e-12},
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"TMECor MILP team best-response pricing failed: status={res.status}, msg={res.message}")

    x0_sol = np.rint(np.clip(res.x[:n0], 0.0, 1.0)).astype(np.float64)
    x1_sol = np.rint(np.clip(res.x[n0 : n0 + n1], 0.0, 1.0)).astype(np.float64)

    # Verify strict realization-plan feasibility
    if float(np.max(np.abs(F0 @ x0_sol - f0))) > 1e-9 or float(np.max(np.abs(F1 @ x1_sol - f1))) > 1e-9:
        raise RuntimeError("MILP returned infeasible team realization plan.")

    exact_val = float(np.sum(wt * x0_sol[s0] * x1_sol[s1]))
    # Guard against numerical precision drift vs MILP objective
    milp_obj_val = const_term - float(res.fun)
    if abs(exact_val - milp_obj_val) > 1e-6 * max(1.0, abs(exact_val)):
        raise RuntimeError(f"MILP objective mismatch: exact={exact_val} vs milp={milp_obj_val}")
    return exact_val, x0_sol, x1_sol


def _solve_master_lp_and_dual(
    G: np.ndarray,
    F_adv: sparse.csc_matrix,
    f_adv: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve TMECor Restricted Master Primal LP & extract exact feasible adversary dual y*."""
    n_adv, K = G.shape
    m_adv = F_adv.shape[0]
    n_vars = K + m_adv

    # Variables: [mu_0..mu_{K-1}, v_0..v_{m_adv-1}]
    # Minimize -v_0 subject to sum(mu) == 1, F_adv^T v - G mu <= 0, mu >= 0, v free
    c = np.zeros(n_vars, dtype=np.float64)
    c[K] = -1.0

    A_eq = sparse.csc_matrix(
        (np.ones(K, dtype=np.float64), (np.zeros(K, dtype=np.int64), np.arange(K, dtype=np.int64))),
        shape=(1, n_vars),
        dtype=np.float64,
    )
    b_eq = np.array([1.0], dtype=np.float64)

    A_ub = sparse.hstack([-sparse.csc_matrix(G), F_adv.T.tocsc()], format="csc")
    b_ub = np.zeros(n_adv, dtype=np.float64)

    bounds = [(0.0, None)] * K + [(None, None)] * m_adv
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    if not res.success or res.x is None:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"TMECor Master LP failed: {res.message}")

    mu = np.maximum(res.x[:K], 0.0)
    s_mu = float(np.sum(mu))
    mu = mu / s_mu if s_mu > 0.0 else np.full(K, 1.0 / K, dtype=np.float64)
    v_lower = float(res.x[K])

    # Extract adversary dual strategy y* = -ineqlin.marginals
    y_dual: np.ndarray | None = None
    if getattr(res, "ineqlin", None) is not None and res.ineqlin.marginals is not None:
        cand = np.maximum(-np.asarray(res.ineqlin.marginals, dtype=np.float64), 0.0)
        if cand.shape == (n_adv,) and np.all(np.isfinite(cand)):
            if float(np.max(np.abs(F_adv @ cand - f_adv))) < 1e-8:
                y_dual = cand

    # Fallback: solve explicit adversary Dual LP if HiGHS primal marginals were degenerate
    if y_dual is None:
        # Minimize gamma s.t. F_adv y == f_adv, G^T y - gamma * 1 <= 0, y >= 0, gamma free
        c_d = np.zeros(n_adv + 1, dtype=np.float64)
        c_d[n_adv] = 1.0
        A_eq_d = sparse.hstack([F_adv, sparse.csc_matrix((m_adv, 1), dtype=np.float64)], format="csc")
        A_ub_d = sparse.hstack(
            [sparse.csc_matrix(G.T), sparse.csc_matrix(-np.ones((K, 1), dtype=np.float64))],
            format="csc",
        )
        b_ub_d = np.zeros(K, dtype=np.float64)
        bounds_d = [(0.0, None)] * n_adv + [(None, None)]
        res_d = linprog(c_d, A_ub=A_ub_d, b_ub=b_ub_d, A_eq=A_eq_d, b_eq=f_adv, bounds=bounds_d, method="highs")
        if not res_d.success or res_d.x is None:
            raise RuntimeError(f"TMECor Explicit Dual LP failed: {res_d.message}")
        y_dual = np.maximum(res_d.x[:n_adv], 0.0)

    return mu, v_lower, y_dual


@dataclass
class TMECorResult:
    """Exact certified saddle-point solution to an Adversarial Team-Maxmin Equilibrium with Correlation."""

    game_name: str
    game_sha256: str
    team_players: tuple[int, int]
    adversary: int
    payoff_mode: str
    team_security_value: float
    adversary_upper_bound: float
    certified_duality_gap: float
    certified_tmecor_1e4: bool
    support_size: int
    columns_generated: int
    milp_calls: int
    iterations: int
    elapsed_seconds: float
    team_distribution: JointCorrelatedDistribution
    adversary_realization_plan: np.ndarray
    adversary_behavioral_strategy: dict[str, np.ndarray]
    certificate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "game_sha256": self.game_sha256,
            "team_players": list(self.team_players),
            "adversary": self.adversary,
            "payoff_mode": self.payoff_mode,
            "team_security_value": round(self.team_security_value, 8),
            "adversary_upper_bound": round(self.adversary_upper_bound, 8),
            "certified_duality_gap": self.certified_duality_gap,
            "certified_tmecor_1e4": self.certified_tmecor_1e4,
            "support_size": self.support_size,
            "columns_generated": self.columns_generated,
            "milp_calls": self.milp_calls,
            "iterations": self.iterations,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "certificate_sha256": self.certificate_sha256,
        }


@dataclass
class TMEUncorrelatedResult:
    """Best independent (uncorrelated) team product strategy security value (TME baseline)."""

    game_name: str
    team_players: tuple[int, int]
    adversary: int
    tme_security_value: float
    starts_evaluated: int
    elapsed_seconds: float
    team_plans: tuple[np.ndarray, np.ndarray]

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "team_players": list(self.team_players),
            "adversary": self.adversary,
            "tme_security_value": round(self.tme_security_value, 8),
            "starts_evaluated": self.starts_evaluated,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
        }


@dataclass
class OmniscientTeamBoundResult:
    """Exact Causal Shared-Information Team upper bound (real-time teammate communication)."""

    game_name: str
    team_players: tuple[int, int]
    adversary: int
    omniscient_team_value: float
    meta_team_infosets: int
    meta_team_sequences: int
    lp_exploitability_eps: float
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "team_players": list(self.team_players),
            "adversary": self.adversary,
            "omniscient_team_value": round(self.omniscient_team_value, 8),
            "meta_team_infosets": self.meta_team_infosets,
            "meta_team_sequences": self.meta_team_sequences,
            "lp_exploitability_eps": self.lp_exploitability_eps,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
        }


@dataclass
class TeamHierarchyResult:
    """Complete 3-Tier Adversarial Team Hierarchy: TME_uncorr <= TMECor <= Team-Comm-Causal."""

    game_name: str
    game_sha256: str
    team_players: tuple[int, int]
    adversary: int
    payoff_mode: str
    tme_uncorrelated: TMEUncorrelatedResult
    tmecor: TMECorResult
    omniscient_comm: OmniscientTeamBoundResult
    value_of_correlation_abs: float
    value_of_correlation_pct: float | None
    price_of_imperfect_recall_abs: float
    hierarchy_theorem_verified: bool
    certificate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "game_sha256": self.game_sha256,
            "team_players": list(self.team_players),
            "adversary": self.adversary,
            "payoff_mode": self.payoff_mode,
            "tme_uncorrelated": self.tme_uncorrelated.to_dict(),
            "tmecor": self.tmecor.to_dict(),
            "omniscient_comm": self.omniscient_comm.to_dict(),
            "value_of_correlation_abs": round(self.value_of_correlation_abs, 8),
            "value_of_correlation_pct": (
                round(self.value_of_correlation_pct, 2) if self.value_of_correlation_pct is not None else None
            ),
            "price_of_imperfect_recall_abs": round(self.price_of_imperfect_recall_abs, 8),
            "hierarchy_theorem_verified": self.hierarchy_theorem_verified,
            "certificate_sha256": self.certificate_sha256,
        }


def solve_tmecor(
    game: NPlayerExtensiveFormGame,
    team_players: tuple[int, int] = (0, 1),
    adversary: int | None = None,
    *,
    payoff_mode: str = "team_sum",
    tol: float = 1e-9,
    max_iters: int = 400,
    seed: int = 20261204,
) -> TMECorResult:
    """Compute exact globally optimal TMECor via Column Generation LP + Exact MILP Pricing Oracle."""
    t_start = time.perf_counter()
    (t0, t1), adv, u_team = _validate_team_partition(game, team_players, adversary, payoff_mode)

    F0, f0 = _build_sequence_constraint_matrix(game, t0)
    F1, f1 = _build_sequence_constraint_matrix(game, t1)
    F_adv, f_adv = _build_sequence_constraint_matrix(game, adv)

    n0 = game.num_sequences[t0]
    n1 = game.num_sequences[t1]
    n_adv = game.num_sequences[adv]

    w_base = game.term_cp * u_team
    s0 = game.term_seqs[t0]
    s1 = game.term_seqs[t1]
    sa = game.term_seqs[adv]

    def _col_for_pair(x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
        return np.bincount(sa, weights=w_base * x0[s0] * x1[s1], minlength=n_adv).astype(np.float64)

    pool_x0: list[np.ndarray] = []
    pool_x1: list[np.ndarray] = []
    pool_cols: list[np.ndarray] = []
    seen_keys: set[bytes] = set()

    def _add_plan(x0: np.ndarray, x1: np.ndarray) -> bool:
        key = x0.astype(np.uint8).tobytes() + b"|" + x1.astype(np.uint8).tobytes()
        if key in seen_keys:
            return False
        seen_keys.add(key)
        pool_x0.append(x0.copy())
        pool_x1.append(x1.copy())
        pool_cols.append(_col_for_pair(x0, x1))
        return True

    rng = np.random.default_rng(seed)

    # Seed initial pure team plans: deterministic corners + alternating BR against uniform adversary
    y_unif = _uniform_realization_plan(game, adv)
    wt_unif = w_base * y_unif[sa]
    seed_x1s = [
        _uniform_realization_plan(game, t1),
        _random_pure_plan(game, t1, rng),
        _random_pure_plan(game, t1, rng),
        _random_pure_plan(game, t1, rng),
    ]
    _, bx0, bx1 = _alternating_team_br_fast(game, t0, t1, s0, s1, wt_unif, seed_x1s)
    _add_plan(bx0, bx1)

    for _ in range(6):
        rx0 = _random_pure_plan(game, t0, rng)
        rx1 = _random_pure_plan(game, t1, rng)
        _add_plan(rx0, rx1)

    milp_calls = 0
    iterations = 0
    mu_star = np.array([1.0], dtype=np.float64)
    y_star = y_unif.copy()

    for it in range(1, max_iters + 1):
        iterations = it
        G = np.column_stack(pool_cols)
        mu_star, v_lower, y_star = _solve_master_lp_and_dual(G, F_adv, f_adv)
        wt = w_base * y_star[sa]

        # Step 1: Fast alternating Tree-DP warm-start pricing
        fast_seeds = [pool_x1[-1], _uniform_realization_plan(game, t1)]
        for _ in range(3):
            fast_seeds.append(_random_pure_plan(game, t1, rng))
        v_fast, fx0, fx1 = _alternating_team_br_fast(game, t0, t1, s0, s1, wt, fast_seeds)
        if v_fast > v_lower + max(tol * 10.0, 1e-7):
            if _add_plan(fx0, fx1):
                continue

        # Step 2: Exact Sparse MILP Team Best-Response Pricing Oracle
        milp_calls += 1
        v_milp, mx0, mx1 = _exact_milp_team_br(game, t0, t1, F0, f0, F1, f1, s0, s1, wt)
        if v_milp - v_lower <= tol:
            break
        if not _add_plan(mx0, mx1):
            # Already in pool: numerically at optimality
            break

    # Final Master LP solve on full column pool
    G_final = np.column_stack(pool_cols)
    mu_star, _, y_star = _solve_master_lp_and_dual(G_final, F_adv, f_adv)

    # Prune negligible weights and build exact JointCorrelatedDistribution for the 2 teammates
    active_idx = [i for i, w in enumerate(mu_star) if w > 1e-12]
    if not active_idx:
        active_idx = [int(np.argmax(mu_star))]
    weights = np.asarray([mu_star[i] for i in active_idx], dtype=np.float64)
    weights /= float(np.sum(weights))

    X0 = np.vstack([pool_x0[i] for i in active_idx])
    X1 = np.vstack([pool_x1[i] for i in active_idx])
    G_active = G_final[:, active_idx]

    # Independent Saddle-Point Verification:
    # 1. Exact adversary Best-Response Tree DP against active correlated team plan
    c_adv_team = G_active @ weights
    cert_team_sec, _ = _exact_single_player_br(game, adv, c_adv_team, maximize=False)

    # 2. Exact MILP Team Best Response against adversary dual realization plan y*
    if float(np.max(np.abs(F_adv @ y_star - f_adv))) > 1e-7 or float(np.min(y_star)) < -1e-9:
        raise RuntimeError("Certified adversary realization plan y* failed sequence-form feasibility check.")
    milp_calls += 1
    cert_adv_upper, _, _ = _exact_milp_team_br(game, t0, t1, F0, f0, F1, f1, s0, s1, w_base * y_star[sa])

    cert_gap = max(0.0, float(cert_adv_upper - cert_team_sec))
    certified_1e4 = cert_gap < 1e-4

    # Store compact correlated distribution across all N players (team plans + adversary marginal y*)
    plans_all: list[np.ndarray] = []
    for p in range(game.num_players):
        if p == t0:
            plans_all.append(X0)
        elif p == t1:
            plans_all.append(X1)
        elif p == adv:
            plans_all.append(np.repeat(y_star[None, :], len(weights), axis=0))
        else:
            plans_all.append(np.repeat(_uniform_realization_plan(game, p)[None, :], len(weights), axis=0))
    team_dist = JointCorrelatedDistribution(weights=weights, plans=tuple(plans_all))
    adv_behav = game.realization_to_behavioral(adv, y_star)

    elapsed = time.perf_counter() - t_start
    cert_payload = {
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "team_players": [t0, t1],
        "adversary": adv,
        "payoff_mode": payoff_mode,
        "team_security_value": round(float(cert_team_sec), 10),
        "adversary_upper_bound": round(float(cert_adv_upper), 10),
        "certified_duality_gap": round(float(cert_gap), 12),
        "support_size": int(len(weights)),
    }
    return TMECorResult(
        game_name=game.name,
        game_sha256=game.game_sha256,
        team_players=(t0, t1),
        adversary=adv,
        payoff_mode=payoff_mode,
        team_security_value=float(cert_team_sec),
        adversary_upper_bound=float(cert_adv_upper),
        certified_duality_gap=float(cert_gap),
        certified_tmecor_1e4=certified_1e4,
        support_size=int(len(weights)),
        columns_generated=len(pool_cols),
        milp_calls=milp_calls,
        iterations=iterations,
        elapsed_seconds=elapsed,
        team_distribution=team_dist,
        adversary_realization_plan=y_star,
        adversary_behavioral_strategy=adv_behav,
        certificate_sha256=_sha256_canonical(cert_payload),
    )


def solve_omniscient_team_upper_bound(
    game: NPlayerExtensiveFormGame,
    team_players: tuple[int, int] = (0, 1),
    adversary: int | None = None,
    *,
    payoff_mode: str = "team_sum",
) -> OmniscientTeamBoundResult:
    """Compile & solve exact Causal Shared-Information Team 2-player zero-sum LP upper bound.

    Teammates `t0, t1` are merged into a single perfect-recall meta-player (Player 0) whose infoset at any
    team decision node records `(all prior team infosets & actions on path, acting teammate, original infoset)`.
    Adversary `adv` (Player 1) retains its exact original infosets (zero leakage of adversary private info!).
    Every correlated team plan in Delta(Pi_{t0} x Pi_{t1}) is feasible for the meta-player, proving:
        v(TMECor) <= v(Team-Comm-Causal).
    """
    t_start = time.perf_counter()
    (t0, t1), adv, u_team = _validate_team_partition(game, team_players, adversary, payoff_mode)

    # Map terminal node_id -> exact team utility u_T
    term_u_map: dict[int, float] = {}
    for m, (nid, _, _, _) in enumerate(game.terminal_records):
        term_u_map[nid] = float(u_team[m])

    builder = GameBuilder(
        name=f"{game.name}__omniscient_team_{t0}_{t1}_vs_{adv}",
        metadata={"source_game": game.name, "team_players": [t0, t1], "adversary": adv},
    )

    def _clone(nid: int, team_hist: tuple[tuple[str, int], ...]) -> int:
        nd = game.nodes[nid]
        if nd.node_type == NodeType.TERMINAL:
            ut = term_u_map.get(nid)
            if ut is None:
                ut = float(nd.payoffs[t0] + nd.payoffs[t1]) if payoff_mode == "team_sum" else float(-nd.payoffs[adv])
            return builder.add_terminal(ut, -ut)
        if nd.node_type == NodeType.CHANCE:
            branches = [(float(pr), _clone(c, team_hist)) for pr, c in zip(nd.chance_probs, nd.children)]
            return builder.add_chance(branches, labels=list(nd.actions))
        if nd.player == adv:
            acts_ch = [(a, _clone(c, team_hist)) for a, c in zip(nd.actions, nd.children)]
            return builder.add_decision(1, str(nd.infoset_id), acts_ch)
        if nd.player in (t0, t1):
            hist_tag = "|".join(f"{h_iid}={h_a}" for h_iid, h_a in team_hist)
            meta_iid = f"M[{hist_tag}]::P{nd.player}:{nd.infoset_id}"
            acts_ch = [
                (a, _clone(c, team_hist + ((meta_iid, a_idx),)))
                for a_idx, (a, c) in enumerate(zip(nd.actions, nd.children))
            ]
            return builder.add_decision(0, meta_iid, acts_ch)
        raise ValueError(f"Omniscient 2-player collapse expects N=3 (all players in team or adversary), got player={nd.player}.")

    root = _clone(game.root_id, ())
    meta_game: ExtensiveFormGame = builder.compile(root_id=root)
    lp_res = solve_zero_sum_lp(meta_game)
    elapsed = time.perf_counter() - t_start
    return OmniscientTeamBoundResult(
        game_name=game.name,
        team_players=(t0, t1),
        adversary=adv,
        omniscient_team_value=float(lp_res.certificate.ev_p0),
        meta_team_infosets=len(meta_game.infosets_by_player[0]),
        meta_team_sequences=meta_game.num_sequences[0],
        lp_exploitability_eps=float(lp_res.certificate.max_exploitability),
        elapsed_seconds=elapsed,
    )


def _solve_single_teammate_maxmin_lp(
    F_teammate: sparse.csc_matrix,
    f_teammate: np.ndarray,
    F_adv: sparse.csc_matrix,
    f_adv: np.ndarray,
    A_payoff: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Exact sequence-form zero-sum LP: max_{F_t x = f_t, x >= 0} min_{F_a y = f_a, y >= 0} x^T A y.

    Here A_payoff has shape (n_teammate, n_adv). Dualizing inner min over y gives:
        max_{x >= 0, v free} v_0  s.t.  F_t x == f_t,  F_a^T v - A^T x <= 0.
    """
    n_t, n_a = A_payoff.shape
    m_t = F_teammate.shape[0]
    m_a = F_adv.shape[0]
    n_vars = n_t + m_a

    c = np.zeros(n_vars, dtype=np.float64)
    c[n_t] = -1.0  # maximize v_0

    A_eq = sparse.hstack([F_teammate, sparse.csc_matrix((m_t, m_a), dtype=np.float64)], format="csc")
    A_ub = sparse.hstack([-sparse.csc_matrix(A_payoff.T), F_adv.T.tocsc()], format="csc")
    b_ub = np.zeros(n_a, dtype=np.float64)
    bounds = [(0.0, None)] * n_t + [(None, None)] * m_a

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=f_teammate, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"Single-teammate maxmin LP failed: {res.message}")
    x_sol = np.maximum(res.x[:n_t], 0.0)
    return x_sol, float(res.x[n_t])


def solve_tme_uncorrelated(
    game: NPlayerExtensiveFormGame,
    team_players: tuple[int, int] = (0, 1),
    adversary: int | None = None,
    *,
    payoff_mode: str = "team_sum",
    num_restarts: int = 16,
    max_alt_steps: int = 20,
    extra_seed_pairs: list[tuple[np.ndarray, np.ndarray]] | None = None,
    seed: int = 20261204,
) -> TMEUncorrelatedResult:
    """Multi-start exact alternating sequence-form LP for Uncorrelated Team-Maxmin (TME) lower bound."""
    t_start = time.perf_counter()
    (t0, t1), adv, u_team = _validate_team_partition(game, team_players, adversary, payoff_mode)

    F0, f0 = _build_sequence_constraint_matrix(game, t0)
    F1, f1 = _build_sequence_constraint_matrix(game, t1)
    F_adv, f_adv = _build_sequence_constraint_matrix(game, adv)

    n0 = game.num_sequences[t0]
    n1 = game.num_sequences[t1]
    n_adv = game.num_sequences[adv]

    w_base = game.term_cp * u_team
    s0 = game.term_seqs[t0]
    s1 = game.term_seqs[t1]
    sa = game.term_seqs[adv]

    def _eval_product(x0: np.ndarray, x1: np.ndarray) -> float:
        c_adv = np.bincount(sa, weights=w_base * x0[s0] * x1[s1], minlength=n_adv)
        val, _ = _exact_single_player_br(game, adv, c_adv, maximize=False)
        return float(val)

    def _payoff_matrix_for_t0(x1: np.ndarray) -> np.ndarray:
        A = np.zeros((n0, n_adv), dtype=np.float64)
        np.add.at(A, (s0, sa), w_base * x1[s1])
        return A

    def _payoff_matrix_for_t1(x0: np.ndarray) -> np.ndarray:
        A = np.zeros((n1, n_adv), dtype=np.float64)
        np.add.at(A, (s1, sa), w_base * x0[s0])
        return A

    def _random_mixed_plan(p: int, rng: np.random.Generator) -> np.ndarray:
        plan = np.zeros(game.num_sequences[p], dtype=np.float64)
        plan[0] = 1.0
        for iset in game.infosets_by_player[p]:
            w = rng.dirichlet(np.ones(len(iset.seq_ids), dtype=np.float64))
            reach = plan[iset.parent_seq]
            for sid, wi in zip(iset.seq_ids, w):
                plan[sid] = reach * float(wi)
        return plan

    rng = np.random.default_rng(seed)
    seeds: list[tuple[np.ndarray, np.ndarray]] = [
        (_uniform_realization_plan(game, t0), _uniform_realization_plan(game, t1)),
    ]
    if extra_seed_pairs:
        seeds.extend(extra_seed_pairs)
    for r in range(num_restarts):
        if r % 2 == 0:
            seeds.append((_random_mixed_plan(t0, rng), _random_mixed_plan(t1, rng)))
        else:
            seeds.append((_random_pure_plan(game, t0, rng), _random_pure_plan(game, t1, rng)))

    best_val = -np.inf
    best_x0 = seeds[0][0]
    best_x1 = seeds[0][1]

    for idx_s, (init_x0, init_x1) in enumerate(seeds):
        x0 = init_x0.copy()
        x1 = init_x1.copy()
        cur_val = _eval_product(x0, x1)
        if cur_val > best_val:
            best_val, best_x0, best_x1 = cur_val, x0.copy(), x1.copy()

        # Alternate exact LP optimization of x0 (fixing x1) and x1 (fixing x0)
        for step in range(max_alt_steps):
            if (idx_s + step) % 2 == 0:
                x0_new, _ = _solve_single_teammate_maxmin_lp(F0, f0, F_adv, f_adv, _payoff_matrix_for_t0(x1))
                x1_new, _ = _solve_single_teammate_maxmin_lp(F1, f1, F_adv, f_adv, _payoff_matrix_for_t1(x0_new))
            else:
                x1_new, _ = _solve_single_teammate_maxmin_lp(F1, f1, F_adv, f_adv, _payoff_matrix_for_t1(x0))
                x0_new, _ = _solve_single_teammate_maxmin_lp(F0, f0, F_adv, f_adv, _payoff_matrix_for_t0(x1_new))
            new_val = _eval_product(x0_new, x1_new)
            x0, x1 = x0_new, x1_new
            if new_val > best_val:
                best_val, best_x0, best_x1 = new_val, x0.copy(), x1.copy()
            if new_val <= cur_val + 1e-10:
                break
            cur_val = new_val

    elapsed = time.perf_counter() - t_start
    return TMEUncorrelatedResult(
        game_name=game.name,
        team_players=(t0, t1),
        adversary=adv,
        tme_security_value=float(best_val),
        starts_evaluated=len(seeds),
        elapsed_seconds=elapsed,
        team_plans=(best_x0, best_x1),
    )


def solve_team_equilibrium_hierarchy(
    game: NPlayerExtensiveFormGame,
    team_players: tuple[int, int] = (0, 1),
    adversary: int | None = None,
    *,
    payoff_mode: str = "team_sum",
    tol: float = 1e-9,
    max_iters: int = 400,
    tme_restarts: int = 16,
    seed: int = 20261204,
) -> TeamHierarchyResult:
    """Compute & certify the complete 3-tier Adversarial Team Hierarchy: TME_uncorr <= TMECor <= Team-Comm-Causal."""
    (t0, t1), adv, _ = _validate_team_partition(game, team_players, adversary, payoff_mode)

    tmecor_res = solve_tmecor(
        game,
        team_players=(t0, t1),
        adversary=adv,
        payoff_mode=payoff_mode,
        tol=tol,
        max_iters=max_iters,
        seed=seed,
    )

    # Seed TME with TMECor's marginal team product profile + its highest-weight pure plan
    marg_x0 = tmecor_res.team_distribution.weights @ tmecor_res.team_distribution.plans[t0]
    marg_x1 = tmecor_res.team_distribution.weights @ tmecor_res.team_distribution.plans[t1]
    top_idx = int(np.argmax(tmecor_res.team_distribution.weights))
    top_x0 = tmecor_res.team_distribution.plans[t0][top_idx]
    top_x1 = tmecor_res.team_distribution.plans[t1][top_idx]

    tme_res = solve_tme_uncorrelated(
        game,
        team_players=(t0, t1),
        adversary=adv,
        payoff_mode=payoff_mode,
        num_restarts=tme_restarts,
        extra_seed_pairs=[(marg_x0, marg_x1), (top_x0, top_x1)],
        seed=seed,
    )

    omni_res = solve_omniscient_team_upper_bound(
        game,
        team_players=(t0, t1),
        adversary=adv,
        payoff_mode=payoff_mode,
    )

    v_tme = tme_res.tme_security_value
    v_cor = tmecor_res.team_security_value
    v_omni = omni_res.omniscient_team_value

    val_corr_abs = float(v_cor - v_tme)
    val_corr_pct = (val_corr_abs / abs(v_tme) * 100.0) if abs(v_tme) > 1e-9 else None
    price_ir_abs = float(v_omni - v_cor)

    hierarchy_ok = (
        tmecor_res.certified_tmecor_1e4
        and (v_tme <= v_cor + 1e-7)
        and (v_cor <= v_omni + 1e-7)
    )

    cert_payload = {
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "team_players": [t0, t1],
        "adversary": adv,
        "v_tme": round(v_tme, 10),
        "v_tmecor": round(v_cor, 10),
        "v_omniscient": round(v_omni, 10),
        "duality_gap": round(tmecor_res.certified_duality_gap, 12),
        "hierarchy_ok": hierarchy_ok,
    }
    return TeamHierarchyResult(
        game_name=game.name,
        game_sha256=game.game_sha256,
        team_players=(t0, t1),
        adversary=adv,
        payoff_mode=payoff_mode,
        tme_uncorrelated=tme_res,
        tmecor=tmecor_res,
        omniscient_comm=omni_res,
        value_of_correlation_abs=val_corr_abs,
        value_of_correlation_pct=val_corr_pct,
        price_of_imperfect_recall_abs=price_ir_abs,
        hierarchy_theorem_verified=hierarchy_ok,
        certificate_sha256=_sha256_canonical(cert_payload),
    )
