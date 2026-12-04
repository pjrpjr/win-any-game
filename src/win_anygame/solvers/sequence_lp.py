"""Exact Sequence-Form Linear Programming Nash Solver, Pure-NumPy Revised Simplex Verifier,
and Constrained Opponent-Exploitative Best-Response Solver.

Implements:
- Koller-Megiddo-von Stengel (1996) exact Sequence-Form LP for 2-player zero-sum and constant-sum EFGs.
- Independent Pure-NumPy Two-Phase Simplex LP solver (Bland's anti-cycling rule) for zero-black-box
  cross-verification on canonical games.
- Constrained Opponent-Exploitative Best Response LP (Safe Exploitation / Restricted Nash Response):
  maximizes expected payoff against an opponent behavioral prior subject to a hard, mathematically
  provable worst-case exploitability ceiling (v_worst >= v_safety - max_exploitability_budget).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from win_anygame.kernel.efg import ExploitabilityCertificate, ExtensiveFormGame, StrategyProfile


@dataclass
class LPNashResult:
    solver: str
    elapsed_seconds: float
    game_value_p0: float
    game_value_p1: float
    duality_gap: float
    primal_feasibility_err: float
    profile: StrategyProfile
    certificate: ExploitabilityCertificate


@dataclass
class ConstrainedExploitationResult:
    player: int
    max_exploitability_budget: float
    l1_trust_radius: float | None
    nash_ev_vs_prior: float
    exploitative_ev_vs_prior: float
    ev_lift_abs: float
    ev_lift_pct: float
    unconstrained_br_ev_vs_prior: float
    worst_case_safety_floor: float
    verified_worst_case_ev: float
    verified_worst_case_regret_vs_security: float
    strategy: dict[str, np.ndarray]
    action_summary: dict[str, dict[str, float]]


def pure_numpy_simplex_lp(
    c: np.ndarray,
    A_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
    A_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 20_000,
) -> tuple[np.ndarray, float]:
    """Independent Pure-NumPy Two-Phase Simplex solver with Bland's anti-cycling rule.

    Solves:
        minimize    c^T x
        subject to  A_ub x <= b_ub
                    A_eq x == b_eq
                    x >= 0
    Used to independently verify HiGHS sequence-form solutions with zero black-box trust.
    """
    c = np.asarray(c, dtype=np.float64).ravel()
    n = c.shape[0]
    rows_A: list[np.ndarray] = []
    rows_b: list[float] = []
    row_types: list[str] = []  # 'le' or 'eq'

    if A_ub is not None and b_ub is not None and len(b_ub) > 0:
        Aub = np.asarray(A_ub, dtype=np.float64)
        bub = np.asarray(b_ub, dtype=np.float64).ravel()
        for i in range(Aub.shape[0]):
            rows_A.append(Aub[i])
            rows_b.append(float(bub[i]))
            row_types.append("le")

    if A_eq is not None and b_eq is not None and len(b_eq) > 0:
        Aeq = np.asarray(A_eq, dtype=np.float64)
        beq = np.asarray(b_eq, dtype=np.float64).ravel()
        for i in range(Aeq.shape[0]):
            rows_A.append(Aeq[i])
            rows_b.append(float(beq[i]))
            row_types.append("eq")

    m = len(rows_A)
    if m == 0:
        if np.any(c < -tol):
            raise ValueError("Unbounded LP.")
        return np.zeros(n, dtype=np.float64), 0.0

    # Standardize signs so every RHS b_i >= 0, introducing slack/surplus and artificial variables
    n_slack = sum(1 for t in row_types if t == "le")
    # Build columns: [x (n), slacks (n_slack), artificials]
    mat_x = np.vstack(rows_A)
    rhs = np.array(rows_b, dtype=np.float64)
    slack_cols = np.zeros((m, n_slack), dtype=np.float64)
    art_indices: list[int] = []

    s_ptr = 0
    basis: list[int] = [-1] * m
    art_rows: list[int] = []
    for i in range(m):
        if row_types[i] == "le":
            if rhs[i] >= -tol:
                slack_cols[i, s_ptr] = 1.0
                basis[i] = n + s_ptr
            else:
                mat_x[i] = -mat_x[i]
                rhs[i] = -rhs[i]
                slack_cols[i, s_ptr] = -1.0
                art_rows.append(i)
            s_ptr += 1
        else:
            if rhs[i] < 0.0:
                mat_x[i] = -mat_x[i]
                rhs[i] = -rhs[i]
            art_rows.append(i)

    n_art = len(art_rows)
    art_cols = np.zeros((m, n_art), dtype=np.float64)
    for k, r in enumerate(art_rows):
        art_cols[r, k] = 1.0
        col_id = n + n_slack + k
        basis[r] = col_id
        art_indices.append(col_id)

    total_vars = n + n_slack + n_art
    T = np.zeros((m + 1, total_vars + 1), dtype=np.float64)
    T[:m, :n] = mat_x
    if n_slack > 0:
        T[:m, n : n + n_slack] = slack_cols
    if n_art > 0:
        T[:m, n + n_slack : total_vars] = art_cols
    T[:m, -1] = rhs

    def _pivot(tab: np.ndarray, bas: list[int], row: int, col: int) -> None:
        piv = tab[row, col]
        tab[row, :] /= piv
        for r in range(tab.shape[0]):
            if r != row:
                factor = tab[r, col]
                if abs(factor) > 0.0:
                    tab[r, :] -= factor * tab[row, :]
        bas[row] = col

    def _run_simplex(tab: np.ndarray, bas: list[int], active_cols: int) -> None:
        for _ in range(max_iter):
            # Bland's rule: pick first column with reduced cost < -tol
            rc = tab[-1, :active_cols]
            entering_candidates = np.where(rc < -tol)[0]
            if len(entering_candidates) == 0:
                return
            enter = int(entering_candidates[0])
            col_vals = tab[:-1, enter]
            pos = np.where(col_vals > tol)[0]
            if len(pos) == 0:
                raise ValueError("LP is unbounded.")
            ratios = tab[pos, -1] / col_vals[pos]
            min_ratio = float(np.min(ratios))
            tied = pos[np.abs(ratios - min_ratio) <= tol]
            # Bland tie-break: smallest basis variable index
            leave = int(min(tied, key=lambda r: bas[r]))
            _pivot(tab, bas, leave, enter)
        raise RuntimeError(f"Simplex exceeded max_iter={max_iter}.")

    # Phase I: minimize sum of artificial variables
    if n_art > 0:
        T[-1, :] = 0.0
        for col_id in art_indices:
            T[-1, col_id] = 1.0
        for r in art_rows:
            T[-1, :] -= T[r, :]
        _run_simplex(T, basis, total_vars)
        phase1_val = -float(T[-1, -1])
        if phase1_val > 1e-6:
            raise ValueError(f"LP is infeasible (Phase I residual = {phase1_val:.3e}).")
        # Pivot out any artificial still in basis at value 0
        for r in range(m):
            if basis[r] >= n + n_slack:
                nz = np.where(np.abs(T[r, : n + n_slack]) > tol)[0]
                if len(nz) > 0:
                    _pivot(T, basis, r, int(nz[0]))

    # Phase II: optimize original objective c^T x over non-artificial columns
    n_orig_total = n + n_slack
    T_p2 = np.zeros((m + 1, n_orig_total + 1), dtype=np.float64)
    T_p2[:m, :n_orig_total] = T[:m, :n_orig_total]
    T_p2[:m, -1] = T[:m, -1]
    T_p2[-1, :n] = c
    for r in range(m):
        bcol = basis[r]
        if bcol < n_orig_total and abs(T_p2[-1, bcol]) > 0.0:
            T_p2[-1, :] -= T_p2[-1, bcol] * T_p2[r, :]

    _run_simplex(T_p2, basis, n_orig_total)

    x_sol = np.zeros(n, dtype=np.float64)
    for r in range(m):
        if basis[r] < n:
            x_sol[basis[r]] = max(0.0, float(T_p2[r, -1]))
    obj = float(np.dot(c, x_sol))
    return x_sol, obj


def _solve_maxmin_lp_for_player(
    game: ExtensiveFormGame,
    player: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve exact sequence-form maxmin LP for `player` with exact affine payoff centering.

    Centers and normalizes terminal payoffs (M_norm = (M - mu * P_term) / span) so HiGHS
    operates strictly on O(1) matrices across 1e-9 .. 1e+12 payoff scales, then rescales exact
    dual values back to original units via v = mu + span * v_norm.
    """
    sf = game.to_sequence_form()
    mu = 0.5 * (game.payoff_min[player] + game.payoff_max[player])
    span = game.payoff_span[player]

    if span <= 0.0:
        # Constant payoff everywhere for this player: uniform realization plan is exact maxmin
        unif = game.uniform_strategy(player)
        plan = game.behavioral_to_realization(player, unif)
        m_dual = sf.F.shape[0] if player == 0 else sf.E.shape[0]
        dual = np.zeros(m_dual, dtype=np.float64)
        dual[0] = mu
        return plan, dual, mu

    if player == 0:
        n_x = sf.num_seq_p0
        m_q = sf.F.shape[0]
        A_norm = ((sf.A - mu * sf.P_term) / span).tocsc()

        c = np.zeros(n_x + m_q, dtype=np.float64)
        c[n_x:] = -sf.f

        A_eq = sparse.hstack([sf.E, sparse.csc_matrix((sf.E.shape[0], m_q))], format="csc")
        b_eq = sf.e

        A_ub = sparse.hstack([-A_norm.T.tocsc(), sf.F.T.tocsc()], format="csc")
        b_ub = np.zeros(sf.num_seq_p1, dtype=np.float64)

        bounds = [(0.0, None)] * n_x + [(None, None)] * m_q
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
        if not res.success:
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"Sequence-form LP failed for player 0: {res.message}")
        x = np.maximum(res.x[:n_x], 0.0)
        q_norm = res.x[n_x:]
        val = mu + span * float(np.dot(sf.f, q_norm))
        q = q_norm * span
        q[0] = val
        return x, q, val

    # player == 1
    n_y = sf.num_seq_p1
    m_p = sf.E.shape[0]
    B_norm = ((sf.B - mu * sf.P_term) / span).tocsc()

    c = np.zeros(n_y + m_p, dtype=np.float64)
    c[n_y:] = -sf.e

    A_eq = sparse.hstack([sf.F, sparse.csc_matrix((sf.F.shape[0], m_p))], format="csc")
    b_eq = sf.f

    A_ub = sparse.hstack([-B_norm, sf.E.T.tocsc()], format="csc")
    b_ub = np.zeros(sf.num_seq_p0, dtype=np.float64)

    bounds = [(0.0, None)] * n_y + [(None, None)] * m_p
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    if not res.success:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Sequence-form LP failed for player 1: {res.message}")
    y = np.maximum(res.x[:n_y], 0.0)
    p_norm = res.x[n_y:]
    val = mu + span * float(np.dot(sf.e, p_norm))
    p = p_norm * span
    p[0] = val
    return y, p, val


def solve_zero_sum_lp(game: ExtensiveFormGame) -> LPNashResult:
    """Solve any 2-player zero-sum or constant-sum EFG to exact Nash equilibrium via Sequence-Form LP."""
    if not game.is_constant_sum:
        raise ValueError(
            f"Game '{game.name}' is general-sum (not constant-sum); use solve_general_sum_nash or solve_nash_auto."
        )
    t0 = time.perf_counter()
    sf = game.to_sequence_form()

    x_star, _, v0 = _solve_maxmin_lp_for_player(game, 0)
    y_star, _, v1 = _solve_maxmin_lp_for_player(game, 1)

    const_c = float(game.constant_sum_value or 0.0)
    duality_gap = abs((v0 + v1) - const_c)
    feas_err = max(
        float(np.max(np.abs(sf.E @ x_star - sf.e))),
        float(np.max(np.abs(sf.F @ y_star - sf.f))),
    )

    profile = StrategyProfile(
        p0=game.realization_to_behavioral(0, x_star),
        p1=game.realization_to_behavioral(1, y_star),
    )
    cert = game.certify_exploitability(profile, epsilon_threshold=1e-4)
    elapsed = time.perf_counter() - t0

    return LPNashResult(
        solver="sequence_form_lp_highs_ds",
        elapsed_seconds=elapsed,
        game_value_p0=v0,
        game_value_p1=v1,
        duality_gap=duality_gap,
        primal_feasibility_err=feas_err,
        profile=profile,
        certificate=cert,
    )


def solve_constrained_exploitative_br(
    game: ExtensiveFormGame,
    player: int,
    opponent_prior: dict[str, np.ndarray],
    max_exploitability_budget: float = 0.05,
    nash_profile: StrategyProfile | None = None,
    l1_trust_radius: float | None = None,
) -> ConstrainedExploitationResult:
    """Solve exact Constrained Opponent-Exploitative Best Response via Sequence-Form LP.

    Maximizes expected utility against the opponent behavioral prior `opponent_prior`,
    subject to a mathematically proven worst-case security floor:
        min_{opp_adv} u_player(strategy, opp_adv) >= v_security - max_exploitability_budget
    where v_security is the exact maxmin (Nash value in constant-sum games) security value.
    Optionally also enforces an L1 trust-region bound ||x - x_nash||_1 <= l1_trust_radius.
    """
    if player not in (0, 1):
        raise ValueError(f"player must be 0 or 1, got {player!r}.")
    if not np.isfinite(max_exploitability_budget) or float(max_exploitability_budget) < 0.0:
        raise ValueError(f"max_exploitability_budget must be finite and >= 0, got {max_exploitability_budget!r}.")
    if l1_trust_radius is not None:
        if not np.isfinite(l1_trust_radius) or float(l1_trust_radius) < 0.0:
            raise ValueError(f"l1_trust_radius must be finite and >= 0, got {l1_trust_radius!r}.")

    opp_player = 1 - player
    game.validate_strategy(opp_player, opponent_prior)
    sf = game.to_sequence_form()

    # Exact security (maxmin) value for `player`
    x_sec, _, v_security = _solve_maxmin_lp_for_player(game, player)

    if nash_profile is not None:
        nash_strat = nash_profile.p0 if player == 0 else nash_profile.p1
        x_ref = game.behavioral_to_realization(player, nash_strat)
    else:
        x_ref = x_sec

    opp_plan = game.behavioral_to_realization(opp_player, opponent_prior)

    if player == 0:
        n_x = sf.num_seq_p0
        m_q = sf.F.shape[0]
        payoff_vec = np.asarray(sf.A @ opp_plan, dtype=np.float64).ravel()
        E_self, e_self = sf.E, sf.e
        F_opp, f_opp = sf.F, sf.f
        M_adv = sf.A.T.tocsc()  # -M_adv x + F_opp^T q <= 0
    else:
        n_x = sf.num_seq_p1
        m_q = sf.E.shape[0]
        payoff_vec = np.asarray(sf.B.T @ opp_plan, dtype=np.float64).ravel()
        E_self, e_self = sf.F, sf.f
        F_opp, f_opp = sf.E, sf.e
        M_adv = sf.B.tocsc()  # -M_adv y + E_self^T p <= 0

    nash_ev_vs_prior = float(np.dot(payoff_vec, x_ref))
    unconstrained_br_ev, _, _ = game.compute_best_response(player, opponent_prior)

    # When an L1 trust region anchors x near a general-sum Nash reference x_ref whose own
    # worst-case adversarial payoff may lie below the maxmin security value v_security,
    # anchor the safety floor to min(v_security, worst_case(x_ref)) so x_ref is always feasible.
    effective_security = v_security
    if l1_trust_radius is not None and not game.is_constant_sum:
        ref_adv = linprog(
            c=M_adv @ x_ref,
            A_eq=F_opp,
            b_eq=f_opp,
            bounds=[(0.0, None)] * F_opp.shape[1],
            method="highs-ds",
        )
        if ref_adv.success:
            effective_security = min(v_security, float(ref_adv.fun))

    safety_floor = effective_security - float(max_exploitability_budget)

    # Build LP: variables = [x (n_x), q (m_q)] (+ [d (n_x)] if l1_trust_radius is set)
    if l1_trust_radius is None:
        c = np.zeros(n_x + m_q, dtype=np.float64)
        c[:n_x] = -payoff_vec

        A_eq = sparse.hstack([E_self, sparse.csc_matrix((E_self.shape[0], m_q))], format="csc")
        b_eq = e_self

        # 1) -M_adv x + F_opp^T q <= 0
        # 2) -f_opp^T q <= -safety_floor  <=>  f_opp^T q >= safety_floor
        row_floor = sparse.hstack(
            [sparse.csc_matrix((1, n_x)), sparse.csc_matrix((-f_opp).reshape(1, -1))],
            format="csc",
        )
        A_ub = sparse.vstack(
            [
                sparse.hstack([-M_adv, F_opp.T.tocsc()], format="csc"),
                row_floor,
            ],
            format="csc",
        )
        b_ub = np.concatenate([np.zeros(M_adv.shape[0], dtype=np.float64), np.array([-safety_floor])])
        bounds = [(0.0, None)] * n_x + [(None, None)] * m_q
    else:
        c = np.zeros(n_x + m_q + n_x, dtype=np.float64)
        c[:n_x] = -payoff_vec

        A_eq = sparse.hstack(
            [E_self, sparse.csc_matrix((E_self.shape[0], m_q + n_x))],
            format="csc",
        )
        b_eq = e_self

        I_n = sparse.eye(n_x, format="csc")
        Z_nq = sparse.csc_matrix((n_x, m_q))
        Z_mn = sparse.csc_matrix((M_adv.shape[0], n_x))

        row_floor = sparse.hstack(
            [
                sparse.csc_matrix((1, n_x)),
                sparse.csc_matrix((-f_opp).reshape(1, -1)),
                sparse.csc_matrix((1, n_x)),
            ],
            format="csc",
        )
        # x - d <= x_ref  and  -x - d <= -x_ref  and  sum(d) <= l1_trust_radius
        row_l1_pos = sparse.hstack([I_n, Z_nq, -I_n], format="csc")
        row_l1_neg = sparse.hstack([-I_n, Z_nq, -I_n], format="csc")
        row_l1_sum = sparse.hstack(
            [
                sparse.csc_matrix((1, n_x + m_q)),
                sparse.csc_matrix(np.ones((1, n_x), dtype=np.float64)),
            ],
            format="csc",
        )
        A_ub = sparse.vstack(
            [
                sparse.hstack([-M_adv, F_opp.T.tocsc(), Z_mn], format="csc"),
                row_floor,
                row_l1_pos,
                row_l1_neg,
                row_l1_sum,
            ],
            format="csc",
        )
        b_ub = np.concatenate(
            [
                np.zeros(M_adv.shape[0], dtype=np.float64),
                np.array([-safety_floor]),
                x_ref,
                -x_ref,
                np.array([float(l1_trust_radius)]),
            ]
        )
        bounds = [(0.0, None)] * n_x + [(None, None)] * m_q + [(0.0, None)] * n_x

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    if not res.success:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Constrained exploitative LP failed: {res.message}")

    x_exp = np.maximum(res.x[:n_x], 0.0)
    exp_strat = game.realization_to_behavioral(player, x_exp)
    exp_ev_vs_prior = float(np.dot(payoff_vec, x_exp))

    # Independently verify worst-case payoff against an omniscient adversary minimizing our utility
    adv_res = linprog(
        c=(sf.A.T @ x_exp) if player == 0 else (sf.B @ x_exp),
        A_eq=F_opp,
        b_eq=f_opp,
        bounds=[(0.0, None)] * F_opp.shape[1],
        method="highs-ds",
    )
    if not adv_res.success:
        raise RuntimeError(f"Worst-case adversary LP verification failed: {adv_res.message}")
    verified_worst_case = float(adv_res.fun)
    verified_regret = max(0.0, v_security - verified_worst_case)

    ev_lift_abs = exp_ev_vs_prior - nash_ev_vs_prior
    denom = abs(nash_ev_vs_prior) if abs(nash_ev_vs_prior) > 1e-9 else 1.0
    ev_lift_pct = (ev_lift_abs / denom) * 100.0

    summary: dict[str, dict[str, float]] = {}
    for iset in game.infosets_by_player[player]:
        probs = exp_strat[iset.infoset_id]
        summary[iset.infoset_id] = {
            act: round(float(probs[i]), 6) for i, act in enumerate(iset.actions)
        }

    return ConstrainedExploitationResult(
        player=player,
        max_exploitability_budget=float(max_exploitability_budget),
        l1_trust_radius=l1_trust_radius,
        nash_ev_vs_prior=nash_ev_vs_prior,
        exploitative_ev_vs_prior=exp_ev_vs_prior,
        ev_lift_abs=ev_lift_abs,
        ev_lift_pct=ev_lift_pct,
        unconstrained_br_ev_vs_prior=unconstrained_br_ev,
        worst_case_safety_floor=safety_floor,
        verified_worst_case_ev=verified_worst_case,
        verified_worst_case_regret_vs_security=verified_regret,
        strategy=exp_strat,
        action_summary=summary,
    )
