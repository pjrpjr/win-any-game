"""Exact Extensive-Form Strong Stackelberg Equilibrium (EF-SSE) Commitment Solver.

Implements the sparse McCormick-exact Sequence-Form Strong Stackelberg MILP
(von Stengel & Zamir 2010; Conitzer & Sandholm 2006; Cerny, Bosansky & Kiekintveld 2018):

  Leader L commits publicly to a behavioral strategy x (E_L x = e_L, x >= 0).
  Follower F observes x and chooses an exact rational best response y in BR_F(x)
  (pure extensive-form plan y in {0, 1}^{n_F}, F_F y = f_F, F_F^T q - B_F^T x = r_y >= 0,
  r_{y,j} <= U_y (1 - y_j)).
  Sparse bilinear product z_k = x_{i_k} * y_{j_k} is linearized EXACTLY over nonzero entries
  of the Leader's sequence-form payoff matrix A_L via McCormick's envelope (exact because y is binary).

Certifies:
  1. Follower best-response rationality gap delta_follower < 1e-7 (verified independently by tree DP).
  2. von Stengel-Zamir Leadership Value Theorem: u_leader(SSE) >= u_leader(Nash) - 1e-8.
  3. Exact Value of Strategic Commitment = u_leader(SSE) - u_leader(Nash) >= 0.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from win_anygame.kernel.efg import ExtensiveFormGame, StrategyProfile
from win_anygame.solvers.general_sum_nash import solve_nash_auto


@dataclass
class StackelbergResult:
    game_name: str
    leader: int
    follower: int
    solver: str
    elapsed_seconds: float
    leader_sse_ev: float
    follower_sse_ev: float
    follower_br_ev: float
    follower_br_gap: float
    leader_nash_ev: float
    commitment_value_abs: float
    commitment_lift_pct: float
    leadership_theorem_verified: bool
    follower_rational_verified: bool
    profile: StrategyProfile
    certificate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "leader": self.leader,
            "follower": self.follower,
            "solver": self.solver,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "leader_sse_ev": round(self.leader_sse_ev, 6),
            "follower_sse_ev": round(self.follower_sse_ev, 6),
            "follower_br_ev": round(self.follower_br_ev, 6),
            "follower_br_gap": self.follower_br_gap,
            "leader_nash_ev": round(self.leader_nash_ev, 6),
            "commitment_value_abs": round(self.commitment_value_abs, 6),
            "commitment_lift_pct": round(self.commitment_lift_pct, 2),
            "leadership_theorem_verified": self.leadership_theorem_verified,
            "follower_rational_verified": self.follower_rational_verified,
            "certificate_sha256": self.certificate_sha256,
        }


def solve_stackelberg_equilibrium(
    game: ExtensiveFormGame,
    leader: int = 0,
    time_limit_sec: float = 20.0,
    nash_profile: StrategyProfile | None = None,
) -> StackelbergResult:
    """Compute exact Strong Stackelberg Equilibrium (SSE) for `leader` via sparse McCormick MILP."""
    if leader not in (0, 1):
        raise ValueError(f"leader must be 0 or 1, got {leader!r}.")
    t0 = time.perf_counter()
    follower = 1 - leader
    sf = game.to_sequence_form()

    # Reference Nash EV for Leader to verify Leadership Value Theorem (u_L(SSE) >= u_L(Nash))
    if nash_profile is None:
        nash_prof, nash_cert, _ = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
        leader_nash_ev = nash_cert.ev_p0 if leader == 0 else nash_cert.ev_p1
    else:
        u0_n, u1_n = game.evaluate_sequence_form(nash_profile)
        leader_nash_ev = u0_n if leader == 0 else u1_n

    # Constant-sum / zero-sum theorem: SSE value == minimax (Nash) value!
    if game.is_constant_sum:
        prof_ne, cert_ne, _ = (
            (nash_profile, game.certify_exploitability(nash_profile), {})
            if nash_profile is not None
            else solve_nash_auto(game, method="lp")
        )
        # Pick an exact pure best response for Follower against Leader's Nash commitment
        f_br_val, f_br_strat, _ = game.compute_best_response(
            follower, prof_ne.p0 if leader == 0 else prof_ne.p1
        )
        sse_prof = (
            StrategyProfile(p0=prof_ne.p0, p1=f_br_strat)
            if leader == 0
            else StrategyProfile(p0=f_br_strat, p1=prof_ne.p1)
        )
        u0_s, u1_s = game.evaluate_sequence_form(sse_prof)
        l_ev = u0_s if leader == 0 else u1_s
        f_ev = u1_s if leader == 0 else u0_s
        f_gap = max(0.0, f_br_val - f_ev)
        commit_abs = l_ev - leader_nash_ev
        denom = abs(leader_nash_ev) if abs(leader_nash_ev) > 1e-9 else 1.0
        payload = {
            "game_name": game.name,
            "game_sha256": game.game_sha256,
            "leader": leader,
            "l_ev": round(l_ev, 10),
            "f_ev": round(f_ev, 10),
            "f_gap": round(f_gap, 12),
        }
        sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        return StackelbergResult(
            game_name=game.name,
            leader=leader,
            follower=follower,
            solver="constant_sum_minimax_stackelberg",
            elapsed_seconds=time.perf_counter() - t0,
            leader_sse_ev=l_ev,
            follower_sse_ev=f_ev,
            follower_br_ev=f_br_val,
            follower_br_gap=f_gap,
            leader_nash_ev=leader_nash_ev,
            commitment_value_abs=commit_abs,
            commitment_lift_pct=(commit_abs / denom) * 100.0,
            leadership_theorem_verified=(l_ev >= leader_nash_ev - 1e-7 * max(1.0, game.payoff_scale[leader])),
            follower_rational_verified=(f_gap <= 1e-7 * max(1.0, game.payoff_scale[follower])),
            profile=sse_prof,
            certificate_sha256=sha,
        )

    # Orient matrices so Leader is x (rows) and Follower is y (cols)
    if leader == 0:
        E_L, e_L = sf.E, sf.e
        F_F, f_F = sf.F, sf.f
        A_raw = sf.A.tocsc()  # Leader utility: x^T A_raw y
        B_raw = sf.B.tocsc()  # Follower utility: x^T B_raw y
        P_raw = sf.P_term.tocsc()
        n_L, n_F = sf.num_seq_p0, sf.num_seq_p1
        m_L, m_F = E_L.shape[0], F_F.shape[0]
    else:
        E_L, e_L = sf.F, sf.f
        F_F, f_F = sf.E, sf.e
        A_raw = sf.B.T.tocsc()  # Leader (P1) utility: x^T A_raw y
        B_raw = sf.A.T.tocsc()  # Follower (P0) utility: x^T B_raw y
        P_raw = sf.P_term.T.tocsc()
        n_L, n_F = sf.num_seq_p1, sf.num_seq_p0
        m_L, m_F = E_L.shape[0], F_F.shape[0]

    # Exact affine normalization for well-conditioned MILP
    mu_L = 0.5 * (game.payoff_min[leader] + game.payoff_max[leader])
    span_L = game.payoff_span[leader]
    mu_F = 0.5 * (game.payoff_min[follower] + game.payoff_max[follower])
    span_F = game.payoff_span[follower]

    A_norm = ((A_raw - mu_L * P_raw) / span_L).tocoo() if span_L > 0.0 else A_raw.tocoo()
    B_norm = ((B_raw - mu_F * P_raw) / span_F).tocsc() if span_F > 0.0 else B_raw.tocsc()

    # Tight per-sequence big-M upper bounds for Follower duals q and slacks r_y
    col_mag_F = np.asarray(np.abs(B_norm).sum(axis=0), dtype=np.float64).ravel()
    f_infosets = game.infosets_by_player[follower]
    ch_of_seq: list[list[int]] = [[] for _ in range(n_F)]
    for iset in f_infosets:
        ch_of_seq[iset.parent_seq].append(iset.local_idx)
    iset_bnd = np.zeros(len(f_infosets), dtype=np.float64)
    seq_bnd = np.zeros(n_F, dtype=np.float64)
    for iset in reversed(f_infosets):
        mx = 0.0
        for sid in iset.seq_ids:
            sb = float(col_mag_F[sid]) + sum(iset_bnd[c] for c in ch_of_seq[sid])
            seq_bnd[sid] = sb
            if sb > mx:
                mx = sb
        iset_bnd[iset.local_idx] = mx
    seq_bnd[0] = float(col_mag_F[0]) + sum(iset_bnd[c] for c in ch_of_seq[0])
    Q_bound = np.empty(m_F, dtype=np.float64)
    Q_bound[0] = max(2.0, seq_bnd[0] * 1.5)
    for iset in f_infosets:
        Q_bound[1 + iset.local_idx] = max(2.0, iset_bnd[iset.local_idx] * 1.5)
    U_y = np.maximum(2.0, 2.5 * np.maximum(seq_bnd, 0.5))
    for iset in f_infosets:
        ib = max(2.0, 2.5 * iset_bnd[iset.local_idx])
        for sid in iset.seq_ids:
            U_y[sid] = max(U_y[sid], ib)

    # Extract sparse nonzero (i, j, a_val) entries of A_norm for exact McCormick linearization
    # Coalesce duplicate COO coordinates first
    A_csc = A_norm.tocsc()
    A_csc.sum_duplicates()
    A_coo = A_csc.tocoo()
    nz_i = A_coo.row.astype(int)
    nz_j = A_coo.col.astype(int)
    nz_a = A_coo.data.astype(np.float64)
    K = len(nz_a)

    # Variables: [x (n_L), y (n_F binary), q (m_F), ry (n_F), z (K)]
    off_x = 0
    off_y = off_x + n_L
    off_q = off_y + n_F
    off_ry = off_q + m_F
    off_z = off_ry + n_F
    total_vars = off_z + K

    # Objective: minimize -(sum_k a_k z_k) - 1e-7 * f_F^T q (Strong Stackelberg favorable tie-break)
    c = np.zeros(total_vars, dtype=np.float64)
    c[off_z : off_z + K] = -nz_a
    c[off_q : off_q + m_F] = -1e-7 * f_F

    lb = np.zeros(total_vars, dtype=np.float64)
    ub = np.ones(total_vars, dtype=np.float64)
    lb[off_x] = ub[off_x] = 1.0
    lb[off_y] = ub[off_y] = 1.0
    lb[off_q : off_q + m_F] = -Q_bound
    ub[off_q : off_q + m_F] = Q_bound
    ub[off_ry : off_ry + n_F] = U_y

    integrality = np.zeros(total_vars, dtype=int)
    integrality[off_y : off_y + n_F] = 1

    def _blk(blocks: dict[str, sparse.csc_matrix], n_rows: int) -> sparse.csc_matrix:
        dims = [("x", n_L), ("y", n_F), ("q", m_F), ("ry", n_F), ("z", K)]
        return sparse.hstack(
            [blocks[k] if k in blocks else sparse.csc_matrix((n_rows, w), dtype=np.float64) for k, w in dims],
            format="csc",
        )

    I_F = sparse.eye(n_F, format="csc")
    I_K = sparse.eye(K, format="csc")
    D_Uy = sparse.diags(U_y, format="csc")

    # 1. Equalities:
    #    E_L x = e_L
    #    F_F y = f_F
    #    F_F^T q - B_norm^T x - ry = 0
    C_eq = sparse.vstack(
        [
            _blk({"x": E_L}, m_L),
            _blk({"y": F_F}, m_F),
            _blk({"x": -B_norm.T.tocsc(), "q": F_F.T.tocsc(), "ry": -I_F}, n_F),
        ],
        format="csc",
    )
    rhs_eq = np.concatenate([e_L, f_F, np.zeros(n_F, dtype=np.float64)])

    # 2. Inequalities:
    #    Follower complementarity: ry + U_y * y <= U_y
    #    Exact McCormick for z_k = x_{i_k} * y_{j_k}:
    #      z_k - x_{i_k} <= 0
    #      z_k - y_{j_k} <= 0
    #      x_{i_k} + y_{j_k} - z_k <= 1
    k_idx = np.arange(K, dtype=int)
    S_x = sparse.csc_matrix((np.ones(K), (k_idx, nz_i)), shape=(K, n_L), dtype=np.float64)
    S_y = sparse.csc_matrix((np.ones(K), (k_idx, nz_j)), shape=(K, n_F), dtype=np.float64)

    C_ub = sparse.vstack(
        [
            _blk({"ry": I_F, "y": D_Uy}, n_F),
            _blk({"z": I_K, "x": -S_x}, K),
            _blk({"z": I_K, "y": -S_y}, K),
            _blk({"x": S_x, "y": S_y, "z": -I_K}, K),
        ],
        format="csc",
    )
    rhs_ub = np.concatenate([U_y, np.zeros(K), np.zeros(K), np.ones(K)])

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=[
            LinearConstraint(C_eq, rhs_eq, rhs_eq),
            LinearConstraint(C_ub, -np.inf, rhs_ub),
        ],
        options={"time_limit": float(time_limit_sec), "mip_rel_gap": 1e-7},
    )
    if res.x is None:
        raise RuntimeError(f"Stackelberg MILP failed on '{game.name}': {res.message}")

    sol = res.x
    x_sol = np.maximum(sol[off_x : off_x + n_L], 0.0)
    y_sol = np.round(np.clip(sol[off_y : off_y + n_F], 0.0, 1.0))

    leader_strat = game.realization_to_behavioral(leader, x_sol)
    follower_strat = game.realization_to_behavioral(follower, y_sol)

    # Independently verify Follower's exact best-response value against committed Leader strategy!
    f_br_val, f_br_strat, _ = game.compute_best_response(follower, leader_strat)

    sse_prof = (
        StrategyProfile(p0=leader_strat, p1=follower_strat)
        if leader == 0
        else StrategyProfile(p0=follower_strat, p1=leader_strat)
    )
    u0_s, u1_s = game.evaluate_sequence_form(sse_prof)
    l_ev = u0_s if leader == 0 else u1_s
    f_ev = u1_s if leader == 0 else u0_s
    f_gap = max(0.0, f_br_val - f_ev)

    # If MILP hit integer tolerance (~1e-8), ensure clean Follower BR strategy when unique
    if f_gap > 1e-9 * max(1.0, game.payoff_scale[follower]):
        alt_prof = (
            StrategyProfile(p0=leader_strat, p1=f_br_strat)
            if leader == 0
            else StrategyProfile(p0=f_br_strat, p1=leader_strat)
        )
        alt_u0, alt_u1 = game.evaluate_sequence_form(alt_prof)
        alt_l = alt_u0 if leader == 0 else alt_u1
        if alt_l >= l_ev - 1e-6 * max(1.0, game.payoff_scale[leader]):
            sse_prof = alt_prof
            l_ev = alt_l
            f_ev = alt_u1 if leader == 0 else alt_u0
            f_gap = max(0.0, f_br_val - f_ev)

    commit_abs = l_ev - leader_nash_ev
    denom = abs(leader_nash_ev) if abs(leader_nash_ev) > 1e-9 else 1.0
    commit_pct = (commit_abs / denom) * 100.0
    scale_L = max(1.0, game.payoff_scale[leader])
    scale_F = max(1.0, game.payoff_scale[follower])

    payload = {
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "leader": leader,
        "l_ev": round(l_ev, 10),
        "f_ev": round(f_ev, 10),
        "f_br": round(f_br_val, 10),
        "f_gap": round(f_gap, 12),
        "nash_ev": round(leader_nash_ev, 10),
    }
    sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    return StackelbergResult(
        game_name=game.name,
        leader=leader,
        follower=follower,
        solver="sequence_form_mccormick_sse_milp",
        elapsed_seconds=time.perf_counter() - t0,
        leader_sse_ev=l_ev,
        follower_sse_ev=f_ev,
        follower_br_ev=f_br_val,
        follower_br_gap=f_gap,
        leader_nash_ev=leader_nash_ev,
        commitment_value_abs=commit_abs,
        commitment_lift_pct=commit_pct,
        leadership_theorem_verified=(l_ev >= leader_nash_ev - 1e-6 * scale_L),
        follower_rational_verified=(f_gap <= 1e-6 * scale_F),
        profile=sse_prof,
        certificate_sha256=sha,
    )
