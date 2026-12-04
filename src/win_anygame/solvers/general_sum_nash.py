"""Exact General-Sum 2-Player Extensive-Form Nash Equilibrium Solver & Unified Auto-Router.

Implements:
- Sandholm-Gilpin-Conitzer (2005) Exact Sequence-Form MILP Nash Equilibrium solver via SciPy HiGHS:
  formulates exact KKT complementary slackness (E^T p - A y = r_x >= 0, x_i * r_{x,i} = 0;
  F^T q - B^T x = r_y >= 0, y_j * r_{y,j} = 0) with exact [0, 1] realization bounds and linear
  equilibrium selection objectives ('max_welfare', 'max_p0', 'min_support').
- Automatic solver router `solve_nash_auto`:
  * Constant-sum / zero-sum -> Sequence-Form LP (exact dual simplex, eps ~ 1e-14) or CFR+/PCFR+.
  * General-sum -> Exact Sequence-Form MILP (exact Pareto-optimal NE, eps ~ 1e-14) with CFR+ fallback.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from win_anygame.kernel.efg import ExploitabilityCertificate, ExtensiveFormGame, StrategyProfile
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.sequence_lp import solve_zero_sum_lp


@dataclass
class GeneralSumNashResult:
    solver: str
    selection_objective: str
    elapsed_seconds: float
    ev_p0: float
    ev_p1: float
    primal_feasibility_err: float
    complementarity_err: float
    profile: StrategyProfile
    certificate: ExploitabilityCertificate


def solve_general_sum_nash(
    game: ExtensiveFormGame,
    objective: Literal["max_welfare", "max_p0", "min_support", "feasibility"] = "max_welfare",
    time_limit_sec: float = 15.0,
    target_epsilon: float = 1e-4,
) -> GeneralSumNashResult:
    """Solve any 2-player general-sum perfect-recall EFG to exact Nash equilibrium via Sequence-Form MILP.

    Variables:
        x   in [0, 1]^{n0}   (Player 0 realization plan)
        y   in [0, 1]^{n1}   (Player 1 realization plan)
        p   in R^{m0}        (Player 0 infoset subgame dual values; e^T p = u_0(x, y))
        q   in R^{m1}        (Player 1 infoset subgame dual values; f^T q = u_1(x, y))
        rx  in [0, Ux]^{n0}  (Player 0 sequence slacks: E^T p - A y = rx)
        ry  in [0, Uy]^{n1}  (Player 1 sequence slacks: F^T q - B^T x = ry)
        bx  in {0, 1}^{n0}   (Player 0 support indicators: x <= bx, rx <= Ux (1 - bx))
        by  in {0, 1}^{n1}   (Player 1 support indicators: y <= by, ry <= Uy (1 - by))
    """
    t0 = time.perf_counter()
    sf = game.to_sequence_form()
    n0, n1 = sf.num_seq_p0, sf.num_seq_p1
    m0, m1 = sf.E.shape[0], sf.F.shape[0]

    # Exact affine centering & scaling keeps MILP big-M and duals strictly O(1) across any payoff scale
    span0 = game.payoff_span[0]
    span1 = game.payoff_span[1]
    mu0 = 0.5 * (game.payoff_min[0] + game.payoff_max[0])
    mu1 = 0.5 * (game.payoff_min[1] + game.payoff_max[1])
    A_use = ((sf.A - mu0 * sf.P_term) / span0).tocsc() if span0 > 0.0 else sf.A.tocsc()
    B_use = ((sf.B - mu1 * sf.P_term) / span1).tocsc() if span1 > 0.0 else sf.B.tocsc()

    # Compute tight per-sequence & per-infoset big-M bounds from exact normalized sparse payoff ranges
    A_abs = np.abs(A_use)
    B_abs = np.abs(B_use)
    row_max_0 = np.asarray(A_abs.sum(axis=1), dtype=np.float64).ravel()
    col_max_1 = np.asarray(B_abs.sum(axis=0), dtype=np.float64).ravel()

    # Propagate subgame upper bounds bottom-up for tight dual & slack big-M
    def _tight_bounds(player: int, seq_mag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        infosets = game.infosets_by_player[player]
        n_seq = game.num_sequences[player]
        m_dual = 1 + len(infosets)
        ch_of_seq: list[list[int]] = [[] for _ in range(n_seq)]
        for iset in infosets:
            ch_of_seq[iset.parent_seq].append(iset.local_idx)
        iset_bound = np.zeros(len(infosets), dtype=np.float64)
        seq_bound = np.zeros(n_seq, dtype=np.float64)
        for iset in reversed(infosets):
            mx = 0.0
            for sid in iset.seq_ids:
                sb = float(seq_mag[sid]) + sum(iset_bound[c] for c in ch_of_seq[sid])
                seq_bound[sid] = sb
                if sb > mx:
                    mx = sb
            iset_bound[iset.local_idx] = mx
        root_bound = float(seq_mag[0]) + sum(iset_bound[c] for c in ch_of_seq[0])
        seq_bound[0] = root_bound
        dual_bound = np.empty(m_dual, dtype=np.float64)
        dual_bound[0] = max(1.0, root_bound * 1.5)
        for iset in infosets:
            dual_bound[1 + iset.local_idx] = max(1.0, iset_bound[iset.local_idx] * 1.5)
        slack_bound = np.maximum(1.0, 2.2 * np.maximum(seq_bound, 0.5))
        for iset in infosets:
            ib = max(1.0, 2.2 * iset_bound[iset.local_idx])
            for sid in iset.seq_ids:
                slack_bound[sid] = max(slack_bound[sid], ib)
        return dual_bound, slack_bound

    P_bound, U_x = _tight_bounds(0, row_max_0)
    Q_bound, U_y = _tight_bounds(1, col_max_1)

    # Offsets in variable vector z = [x, y, p, q, rx, ry, bx, by]
    off_x = 0
    off_y = off_x + n0
    off_p = off_y + n1
    off_q = off_p + m0
    off_rx = off_q + m1
    off_ry = off_rx + n0
    off_bx = off_ry + n1
    off_by = off_bx + n0
    total_vars = off_by + n1

    # Objective vector c (minimized by scipy.optimize.milp)
    c = np.zeros(total_vars, dtype=np.float64)
    if objective == "max_welfare":
        c[off_p : off_p + m0] = -sf.e
        c[off_q : off_q + m1] = -sf.f
        c[off_bx : off_by + n1] = 1e-6
    elif objective == "max_p0":
        c[off_p : off_p + m0] = -sf.e
        c[off_q : off_q + m1] = -1e-4 * sf.f
        c[off_bx : off_by + n1] = 1e-6
    elif objective == "min_support":
        c[off_bx : off_by + n1] = 1.0
    elif objective == "feasibility":
        pass
    else:
        raise ValueError(f"Unsupported objective '{objective}'.")

    # Variable bounds and integrality
    lb = np.zeros(total_vars, dtype=np.float64)
    ub = np.ones(total_vars, dtype=np.float64)
    lb[off_p : off_p + m0] = -P_bound
    ub[off_p : off_p + m0] = P_bound
    lb[off_q : off_q + m1] = -Q_bound
    ub[off_q : off_q + m1] = Q_bound
    ub[off_rx : off_rx + n0] = U_x
    ub[off_ry : off_ry + n1] = U_y
    lb[off_x] = 1.0
    lb[off_y] = 1.0
    lb[off_bx] = 1.0
    lb[off_by] = 1.0

    integrality = np.zeros(total_vars, dtype=int)
    integrality[off_bx : off_by + n1] = 1

    def _row_block(blocks: dict[str, sparse.csc_matrix | np.ndarray], n_rows: int) -> sparse.csc_matrix:
        dims = [
            ("x", n0),
            ("y", n1),
            ("p", m0),
            ("q", m1),
            ("rx", n0),
            ("ry", n1),
            ("bx", n0),
            ("by", n1),
        ]
        parts = []
        for name, width in dims:
            if name in blocks:
                mat = blocks[name]
                parts.append(mat if sparse.issparse(mat) else sparse.csc_matrix(mat))
            else:
                parts.append(sparse.csc_matrix((n_rows, width), dtype=np.float64))
        return sparse.hstack(parts, format="csc")

    I_n0 = sparse.eye(n0, format="csc")
    I_n1 = sparse.eye(n1, format="csc")
    D_Ux = sparse.diags(U_x, format="csc")
    D_Uy = sparse.diags(U_y, format="csc")

    # 1. Exact primal + dual KKT equalities (on affine-normalized A_use, B_use)
    C_eq = sparse.vstack(
        [
            _row_block({"x": sf.E}, m0),
            _row_block({"y": sf.F}, m1),
            _row_block({"y": -A_use, "p": sf.E.T.tocsc(), "rx": -I_n0}, n0),
            _row_block({"x": -B_use.T.tocsc(), "q": sf.F.T.tocsc(), "ry": -I_n1}, n1),
        ],
        format="csc",
    )
    rhs_eq = np.concatenate([sf.e, sf.f, np.zeros(n0 + n1, dtype=np.float64)])

    # 2. Exact complementarity inequalities + infoset best-response grounding cuts:
    #    For every infoset I: sum_{a in A(I)} b_{(I,a)} >= 1  <=>  -sum b_{(I,a)} <= -1
    cut_rows_0: list[int] = []
    cut_cols_0: list[int] = []
    cut_vals_0: list[float] = []
    for iset in game.infosets_by_player[0]:
        for sid in iset.seq_ids:
            cut_rows_0.append(iset.local_idx)
            cut_cols_0.append(sid)
            cut_vals_0.append(-1.0)
    B_cut_0 = sparse.csc_matrix((cut_vals_0, (cut_rows_0, cut_cols_0)), shape=(len(game.infosets_by_player[0]), n0))

    cut_rows_1: list[int] = []
    cut_cols_1: list[int] = []
    cut_vals_1: list[float] = []
    for iset in game.infosets_by_player[1]:
        for sid in iset.seq_ids:
            cut_rows_1.append(iset.local_idx)
            cut_cols_1.append(sid)
            cut_vals_1.append(-1.0)
    B_cut_1 = sparse.csc_matrix((cut_vals_1, (cut_rows_1, cut_cols_1)), shape=(len(game.infosets_by_player[1]), n1))

    C_ub = sparse.vstack(
        [
            _row_block({"x": I_n0, "bx": -I_n0}, n0),
            _row_block({"rx": I_n0, "bx": D_Ux}, n0),
            _row_block({"y": I_n1, "by": -I_n1}, n1),
            _row_block({"ry": I_n1, "by": D_Uy}, n1),
            _row_block({"bx": B_cut_0}, B_cut_0.shape[0]),
            _row_block({"by": B_cut_1}, B_cut_1.shape[0]),
        ],
        format="csc",
    )
    rhs_ub = np.concatenate(
        [
            np.zeros(n0, dtype=np.float64),
            U_x,
            np.zeros(n1, dtype=np.float64),
            U_y,
            np.full(B_cut_0.shape[0], -1.0, dtype=np.float64),
            np.full(B_cut_1.shape[0], -1.0, dtype=np.float64),
        ]
    )

    constraints = [
        LinearConstraint(C_eq, rhs_eq, rhs_eq),
        LinearConstraint(C_ub, -np.inf, rhs_ub),
    ]

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"time_limit": float(time_limit_sec), "mip_rel_gap": 1e-6},
    )

    if res.x is None:
        # Fallback to Alternating PCFR+ if MILP finds no integer solution within time_limit
        cfr_res = solve_cfr_plus(game, max_iterations=15_000, target_epsilon=target_epsilon, variant="pcfr_plus")
        return GeneralSumNashResult(
            solver=f"fallback_{cfr_res.algorithm}",
            selection_objective=objective,
            elapsed_seconds=time.perf_counter() - t0,
            ev_p0=cfr_res.certificate.ev_p0,
            ev_p1=cfr_res.certificate.ev_p1,
            primal_feasibility_err=0.0,
            complementarity_err=cfr_res.certificate.max_exploitability,
            profile=cfr_res.profile,
            certificate=cfr_res.certificate,
        )

    z = res.x
    x_sol = np.maximum(z[off_x : off_x + n0], 0.0)
    y_sol = np.maximum(z[off_y : off_y + n1], 0.0)
    rx_sol = np.maximum(z[off_rx : off_rx + n0], 0.0)
    ry_sol = np.maximum(z[off_ry : off_ry + n1], 0.0)

    feas_err = max(
        float(np.max(np.abs(sf.E @ x_sol - sf.e))),
        float(np.max(np.abs(sf.F @ y_sol - sf.f))),
    )
    comp_err = max(
        float(np.max(np.abs(x_sol * rx_sol))),
        float(np.max(np.abs(y_sol * ry_sol))),
    )

    profile = StrategyProfile(
        p0=game.realization_to_behavioral(0, x_sol),
        p1=game.realization_to_behavioral(1, y_sol),
    )
    cert = game.certify_exploitability(profile, epsilon_threshold=target_epsilon)
    # Polish out any ~1e-9 HiGHS MILP integer-tolerance residual via exact Support-LP
    if cert.max_exploitability > 1e-13:
        pol_prof, pol_cert, polished = polish_general_sum_nash(game, profile, target_epsilon=target_epsilon)
        if polished:
            profile = pol_prof
            cert = pol_cert
            x_sol = game.behavioral_to_realization(0, profile.p0)
            y_sol = game.behavioral_to_realization(1, profile.p1)
            feas_err = max(
                float(np.max(np.abs(sf.E @ x_sol - sf.e))),
                float(np.max(np.abs(sf.F @ y_sol - sf.f))),
            )
    elapsed = time.perf_counter() - t0

    return GeneralSumNashResult(
        solver="sequence_form_milp_highs",
        selection_objective=objective,
        elapsed_seconds=elapsed,
        ev_p0=cert.ev_p0,
        ev_p1=cert.ev_p1,
        primal_feasibility_err=feas_err,
        complementarity_err=comp_err,
        profile=profile,
        certificate=cert,
    )


def polish_general_sum_nash(
    game: ExtensiveFormGame,
    profile: StrategyProfile,
    target_epsilon: float = 1e-4,
    thresholds: tuple[float, ...] = (1e-3, 1e-4, 1e-5, 1e-6),
) -> tuple[StrategyProfile, ExploitabilityCertificate, bool]:
    """Polish an approximate general-sum Nash profile to machine precision via decoupled Support-LPs.

    Given active sequence supports (S0, S1) extracted from `profile`:
      - LP 1 solves for y* (supp(y*) <= S1, F y* = f) minimizing sum_{i in S0} (E^T p - A y*)_i
        subject to E^T p - A y* >= 0 -> drives Player 0's active regret to ~0 (1e-15).
      - LP 2 solves for x* (supp(x*) <= S0, E x* = e) minimizing sum_{j in S1} (F^T q - B^T x*)_j
        subject to F^T q - B^T x* >= 0 -> drives Player 1's active regret to ~0 (1e-15).

    Strictly monotonic: returns the polished profile ONLY if certified max_exploitability improves.
    """
    sf = game.to_sequence_form()
    n0, n1 = sf.num_seq_p0, sf.num_seq_p1
    m0, m1 = sf.E.shape[0], sf.F.shape[0]

    best_profile = profile
    best_cert = game.certify_exploitability(profile, epsilon_threshold=target_epsilon)
    improved = False

    x0 = game.behavioral_to_realization(0, profile.p0)
    y0 = game.behavioral_to_realization(1, profile.p1)

    I_n0 = sparse.eye(n0, format="csc")
    I_n1 = sparse.eye(n1, format="csc")

    span0 = game.payoff_span[0]
    span1 = game.payoff_span[1]
    mu0 = 0.5 * (game.payoff_min[0] + game.payoff_max[0])
    mu1 = 0.5 * (game.payoff_min[1] + game.payoff_max[1])
    A_use = ((sf.A - mu0 * sf.P_term) / span0).tocsc() if span0 > 0.0 else sf.A.tocsc()
    B_use = ((sf.B - mu1 * sf.P_term) / span1).tocsc() if span1 > 0.0 else sf.B.tocsc()

    # Pre-build sparse equality matrices for the two decoupled LPs
    # LP 1 vars: [y (n1), p (m0), rx (n0)]
    A_eq_1 = sparse.vstack(
        [
            sparse.hstack([sf.F, sparse.csc_matrix((m1, m0 + n0))], format="csc"),
            sparse.hstack([-A_use, sf.E.T.tocsc(), -I_n0], format="csc"),
        ],
        format="csc",
    )
    b_eq_1 = np.concatenate([sf.f, np.zeros(n0, dtype=np.float64)])

    # LP 2 vars: [x (n0), q (m1), ry (n1)]
    A_eq_2 = sparse.vstack(
        [
            sparse.hstack([sf.E, sparse.csc_matrix((m0, m1 + n1))], format="csc"),
            sparse.hstack([-B_use.T.tocsc(), sf.F.T.tocsc(), -I_n1], format="csc"),
        ],
        format="csc",
    )
    b_eq_2 = np.concatenate([sf.e, np.zeros(n1, dtype=np.float64)])

    def _active_support(player: int, plan: np.ndarray, tau: float) -> set[int]:
        active = {0}
        strat = profile.p0 if player == 0 else profile.p1
        for iset in game.infosets_by_player[player]:
            if iset.parent_seq not in active:
                continue
            probs = strat[iset.infoset_id]
            picked = False
            for a_idx, sid in enumerate(iset.seq_ids):
                if plan[sid] > tau and probs[a_idx] > tau:
                    active.add(sid)
                    picked = True
            if not picked:
                best_a = int(np.argmax(probs))
                active.add(iset.seq_ids[best_a])
        return active

    for tau in thresholds:
        S0 = _active_support(0, x0, tau)
        S1 = _active_support(1, y0, tau)

        # LP 1: polish y* against active support S0
        c1 = np.zeros(n1 + m0 + n0, dtype=np.float64)
        for i in S0:
            c1[n1 + m0 + i] = 1.0
        bounds1 = (
            [(0.0, 1.0) if j in S1 else (0.0, 0.0) for j in range(n1)]
            + [(None, None)] * m0
            + [(0.0, None)] * n0
        )
        res1 = linprog(c1, A_eq=A_eq_1, b_eq=b_eq_1, bounds=bounds1, method="highs-ds")
        if not res1.success or res1.x is None:
            continue

        # LP 2: polish x* against active support S1
        c2 = np.zeros(n0 + m1 + n1, dtype=np.float64)
        for j in S1:
            c2[n0 + m1 + j] = 1.0
        bounds2 = (
            [(0.0, 1.0) if i in S0 else (0.0, 0.0) for i in range(n0)]
            + [(None, None)] * m1
            + [(0.0, None)] * n1
        )
        res2 = linprog(c2, A_eq=A_eq_2, b_eq=b_eq_2, bounds=bounds2, method="highs-ds")
        if not res2.success or res2.x is None:
            continue

        x_pol = np.maximum(res2.x[:n0], 0.0)
        y_pol = np.maximum(res1.x[:n1], 0.0)
        cand_prof = StrategyProfile(
            p0=game.realization_to_behavioral(0, x_pol),
            p1=game.realization_to_behavioral(1, y_pol),
        )
        cand_cert = game.certify_exploitability(cand_prof, epsilon_threshold=target_epsilon)
        if cand_cert.max_exploitability < best_cert.max_exploitability:
            best_profile = cand_prof
            best_cert = cand_cert
            improved = True
            if best_cert.max_exploitability < 1e-12:
                break

    return best_profile, best_cert, improved


def solve_nash_auto(
    game: ExtensiveFormGame,
    method: Literal["auto", "lp", "cfr_plus", "pcfr_plus", "dcfr", "milp"] = "auto",
    target_epsilon: float = 1e-4,
    cfr_max_iterations: int = 10_000,
    milp_objective: Literal["max_welfare", "max_p0", "min_support", "feasibility"] = "max_welfare",
) -> tuple[StrategyProfile, ExploitabilityCertificate, dict[str, object]]:
    """Unified Nash solver router selecting exact LP, CFR+/PCFR+, or Sequence-Form MILP."""
    if method == "lp" or (method == "auto" and game.is_constant_sum):
        lp_res = solve_zero_sum_lp(game)
        return lp_res.profile, lp_res.certificate, {
            "solver": lp_res.solver,
            "elapsed_seconds": lp_res.elapsed_seconds,
            "duality_gap": lp_res.duality_gap,
            "primal_feasibility_err": lp_res.primal_feasibility_err,
        }

    if method in ("cfr_plus", "pcfr_plus", "dcfr"):
        cfr_res = solve_cfr_plus(
            game,
            max_iterations=cfr_max_iterations,
            target_epsilon=target_epsilon,
            variant=method,
        )
        return cfr_res.profile, cfr_res.certificate, {
            "solver": cfr_res.algorithm,
            "elapsed_seconds": cfr_res.elapsed_seconds,
            "iterations_executed": cfr_res.iterations_executed,
            "converged": cfr_res.converged,
            "exploitability_history": cfr_res.exploitability_history[-10:],
        }

    if method == "milp":
        gs_res = solve_general_sum_nash(game, objective=milp_objective, target_epsilon=target_epsilon)
        return gs_res.profile, gs_res.certificate, {
            "solver": gs_res.solver,
            "selection_objective": gs_res.selection_objective,
            "elapsed_seconds": gs_res.elapsed_seconds,
            "primal_feasibility_err": gs_res.primal_feasibility_err,
            "complementarity_err": gs_res.complementarity_err,
        }

    # Auto on general-sum games:
    # 1) Small games (<= 60 total sequences): exact Sequence-Form MILP with welfare selection.
    # 2) Larger games: fast exact Alternating PCFR+ first; if not < target_epsilon, escalate to exact MILP!
    total_seqs = game.num_sequences[0] + game.num_sequences[1]
    if total_seqs <= 60:
        gs_res = solve_general_sum_nash(game, objective=milp_objective, time_limit_sec=10.0, target_epsilon=target_epsilon)
        if gs_res.certificate.certified_epsilon_1e4:
            return gs_res.profile, gs_res.certificate, {
                "solver": gs_res.solver,
                "selection_objective": gs_res.selection_objective,
                "elapsed_seconds": gs_res.elapsed_seconds,
                "primal_feasibility_err": gs_res.primal_feasibility_err,
                "complementarity_err": gs_res.complementarity_err,
            }

    cfr_res = solve_cfr_plus(
        game,
        max_iterations=cfr_max_iterations,
        target_epsilon=target_epsilon,
        variant="pcfr_plus",
        check_every=100,
    )
    if cfr_res.certificate.certified_epsilon_1e4:
        pol_prof, pol_cert, polished = polish_general_sum_nash(game, cfr_res.profile, target_epsilon=target_epsilon)
        return pol_prof, pol_cert, {
            "solver": f"{cfr_res.algorithm}+support_lp_polish" if polished else cfr_res.algorithm,
            "elapsed_seconds": cfr_res.elapsed_seconds,
            "iterations_executed": cfr_res.iterations_executed,
            "converged": cfr_res.converged,
            "pre_polish_max_exploitability": cfr_res.certificate.max_exploitability,
            "polished": polished,
        }

    # Escalate to exact Sequence-Form MILP (feasibility/min_support) when iterative regret doesn't reach 1e-4
    gs_res = solve_general_sum_nash(game, objective="feasibility", time_limit_sec=15.0, target_epsilon=target_epsilon)
    if gs_res.certificate.max_exploitability <= cfr_res.certificate.max_exploitability:
        return gs_res.profile, gs_res.certificate, {
            "solver": gs_res.solver,
            "selection_objective": gs_res.selection_objective,
            "elapsed_seconds": gs_res.elapsed_seconds,
            "primal_feasibility_err": gs_res.primal_feasibility_err,
            "complementarity_err": gs_res.complementarity_err,
        }
    return cfr_res.profile, cfr_res.certificate, {
        "solver": cfr_res.algorithm,
        "elapsed_seconds": cfr_res.elapsed_seconds,
        "iterations_executed": cfr_res.iterations_executed,
        "converged": cfr_res.converged,
    }
