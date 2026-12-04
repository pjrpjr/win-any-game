"""Exact Trembling-Hand / Quasi-Perfect Equilibrium Refinement & Sequential Rationality Certifier.

Implements Selten (1975), Kreps & Wilson (1982), and Miltersen & Sorensen (2010):
1. `certify_sequential_rationality(game, profile, witness_profile=None, tremble_eps=1e-7)`:
   - Evaluates exact Bayesian conditional subgame regret rho_p(I) at EVERY information set I
     (both on-path and off-path) under strictly positive beliefs induced by `witness_profile`
     (a trembling-hand sequence witness pi^(eta) -> pi*, or uniform eta-tremble if none supplied).
   - Independently audits `singleton_subgame_max_regret` (belief-independent subgame perfection
     at every singleton / single-history infoset — immediately exposing non-credible threats such
     as Entry-Deterrence 'fight' and off-path negative-surplus signing regardless of beliefs).
2. `solve_quasi_perfect_equilibrium(game, tremble_eps=1e-4)`:
   - Constant-sum / zero-sum: exact Miltersen-Sorensen (2010) Two-Sided Trembling-Hand LP
     (enforcing BOTH L_0 x >= 0 and dual opponent tremble + L_1^T w, w >= 0), producing a
     consistent strictly-mixed witness pi^(eta) and exact limit Nash pi*.
   - Small general-sum (<= 60 seqs): Selten (1975) eta-trembled Sequence-Form MILP + exact
     Support-LP Polish, mathematically eliminating non-credible threats.
   - Large general-sum: eta-trembled Alternating PCFR+ (learning consistent off-path beliefs
     and strategies across every infoset) + exact Support-LP Polish + bottom-up off-path
     sequential rationality refinement.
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

from win_anygame.kernel.efg import (
    ExploitabilityCertificate,
    ExtensiveFormGame,
    InfoSet,
    NodeType,
    StrategyProfile,
)
from win_anygame.solvers.general_sum_nash import polish_general_sum_nash, solve_nash_auto


@dataclass
class SequentialRationalityReport:
    """Exact on-path + off-path sequential rationality audit (Kreps-Wilson / Miltersen-Sorensen)."""

    game_name: str
    tremble_eps: float
    used_consistent_witness: bool
    total_infosets_p0: int
    total_infosets_p1: int
    off_path_infosets_p0: int
    off_path_infosets_p1: int
    max_conditional_regret_p0: float
    max_conditional_regret_p1: float
    max_conditional_regret: float
    relative_conditional_regret: float
    singleton_subgame_max_regret: float
    worst_infoset_id: str | None
    sequentially_rational_1e4: bool
    report_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "tremble_eps": self.tremble_eps,
            "used_consistent_witness": self.used_consistent_witness,
            "total_infosets_p0": self.total_infosets_p0,
            "total_infosets_p1": self.total_infosets_p1,
            "off_path_infosets_p0": self.off_path_infosets_p0,
            "off_path_infosets_p1": self.off_path_infosets_p1,
            "max_conditional_regret_p0": self.max_conditional_regret_p0,
            "max_conditional_regret_p1": self.max_conditional_regret_p1,
            "max_conditional_regret": self.max_conditional_regret,
            "relative_conditional_regret": self.relative_conditional_regret,
            "singleton_subgame_max_regret": self.singleton_subgame_max_regret,
            "worst_infoset_id": self.worst_infoset_id,
            "sequentially_rational_1e4": self.sequentially_rational_1e4,
            "report_sha256": self.report_sha256,
        }


@dataclass
class QuasiPerfectResult:
    solver: str
    tremble_eps: float
    elapsed_seconds: float
    profile: StrategyProfile
    witness_profile: StrategyProfile
    nash_certificate: ExploitabilityCertificate
    sequential_report: SequentialRationalityReport


def _tremble_strategy(
    game: ExtensiveFormGame,
    player: int,
    strategy: dict[str, np.ndarray],
    eta: float,
) -> dict[str, np.ndarray]:
    """Ensure every action has strictly positive probability >= eta/k via convex mixture."""
    out: dict[str, np.ndarray] = {}
    for iset in game.infosets_by_player[player]:
        k = len(iset.actions)
        base = np.asarray(strategy[iset.infoset_id], dtype=np.float64)
        out[iset.infoset_id] = (1.0 - eta) * base + (eta / float(k))
    return out


def _compute_infoset_opponent_chance_reach(
    game: ExtensiveFormGame,
    player: int,
    opp_strategy: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute sum_{h in I} pi_c(h) * pi_{-p}(h) for every infoset I of `player`."""
    reach: dict[str, float] = {iset.infoset_id: 0.0 for iset in game.infosets_by_player[player]}

    def dfs(nid: int, opp_chance_prob: float) -> None:
        if opp_chance_prob <= 0.0:
            return
        nd = game.nodes[nid]
        if nd.node_type == NodeType.TERMINAL:
            return
        if nd.node_type == NodeType.CHANCE:
            for c, pr in zip(nd.children, nd.chance_probs):
                if pr > 0.0:
                    dfs(c, opp_chance_prob * float(pr))
            return
        if nd.player == player:
            reach[nd.infoset_id] += opp_chance_prob  # type: ignore[index]
            for c in nd.children:
                dfs(c, opp_chance_prob)
        else:
            probs = opp_strategy[nd.infoset_id]  # type: ignore[index]
            for a_idx, c in enumerate(nd.children):
                pr = float(probs[a_idx])
                if pr > 0.0:
                    dfs(c, opp_chance_prob * pr)

    dfs(game.root_id, 1.0)
    return reach


def _conditional_infoset_regrets(
    game: ExtensiveFormGame,
    player: int,
    own_strategy: dict[str, np.ndarray],
    opp_strictly_pos_strategy: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Compute exact Bayesian conditional subgame regret rho_p(I) at every infoset I."""
    sf = game.to_sequence_form()
    opp_player = 1 - player
    opp_plan = game.behavioral_to_realization(opp_player, opp_strictly_pos_strategy)
    c = (
        np.asarray(sf.A @ opp_plan, dtype=np.float64).ravel()
        if player == 0
        else np.asarray(sf.B.T @ opp_plan, dtype=np.float64).ravel()
    )

    infosets = game.infosets_by_player[player]
    ch_of_seq: dict[int, list[InfoSet]] = {}
    for iset in infosets:
        ch_of_seq.setdefault(iset.parent_seq, []).append(iset)

    reach_opp = _compute_infoset_opponent_chance_reach(game, player, opp_strictly_pos_strategy)

    v_act: dict[int, float] = {}
    v_opt: dict[int, float] = {}
    cond_regrets: dict[str, float] = {}
    opt_actions: dict[str, np.ndarray] = {}

    for iset in reversed(infosets):
        k = len(iset.actions)
        q_act = np.zeros(k, dtype=np.float64)
        q_opt = np.zeros(k, dtype=np.float64)
        for a_idx, sid in enumerate(iset.seq_ids):
            base_val = float(c[sid])
            q_act[a_idx] = base_val + sum(v_act[ch.local_idx] for ch in ch_of_seq.get(sid, ()))
            q_opt[a_idx] = base_val + sum(v_opt[ch.local_idx] for ch in ch_of_seq.get(sid, ()))

        probs = np.asarray(own_strategy[iset.infoset_id], dtype=np.float64)
        val_act = float(np.dot(probs, q_act))
        best_opt = float(np.max(q_opt))
        v_act[iset.local_idx] = val_act
        v_opt[iset.local_idx] = best_opt

        r_opp = reach_opp[iset.infoset_id]
        if r_opp > 1e-30:
            cond_regrets[iset.infoset_id] = max(0.0, (best_opt - val_act) / r_opp)
        else:
            cond_regrets[iset.infoset_id] = 0.0

        best_a = int(np.argmax(q_opt))
        dist = np.zeros(k, dtype=np.float64)
        dist[best_a] = 1.0
        opt_actions[iset.infoset_id] = dist

    return cond_regrets, opt_actions


def certify_sequential_rationality(
    game: ExtensiveFormGame,
    profile: StrategyProfile,
    witness_profile: StrategyProfile | None = None,
    tremble_eps: float = 1e-7,
    threshold: float = 1e-4,
) -> SequentialRationalityReport:
    """Certify on-path + off-path sequential rationality across every infoset of both players.

    If `witness_profile` is provided, verifies it is strictly positive and close to `profile`
    (Kreps-Wilson consistency: ||witness - profile||_inf <= 0.05) and computes exact conditional
    regrets under the consistent witness beliefs. Also checks singleton-subgame perfection.
    """
    game.validate_strategy(0, profile.p0)
    game.validate_strategy(1, profile.p1)

    reach0_unp = _compute_infoset_opponent_chance_reach(game, 0, profile.p1)
    reach1_unp = _compute_infoset_opponent_chance_reach(game, 1, profile.p0)
    x = game.behavioral_to_realization(0, profile.p0)
    y = game.behavioral_to_realization(1, profile.p1)

    off_p0 = sum(
        1 for iset in game.infosets_by_player[0]
        if x[iset.parent_seq] * reach0_unp[iset.infoset_id] < 1e-12
    )
    off_p1 = sum(
        1 for iset in game.infosets_by_player[1]
        if y[iset.parent_seq] * reach1_unp[iset.infoset_id] < 1e-12
    )

    used_witness = False
    if witness_profile is not None:
        game.validate_strategy(0, witness_profile.p0)
        game.validate_strategy(1, witness_profile.p1)
        # Verify Kreps-Wilson proximity: witness must be close to limit profile
        max_diff = 0.0
        for p_idx, (s_lim, s_wit) in enumerate(((profile.p0, witness_profile.p0), (profile.p1, witness_profile.p1))):
            for iset in game.infosets_by_player[p_idx]:
                diff = float(np.max(np.abs(s_lim[iset.infoset_id] - s_wit[iset.infoset_id])))
                if diff > max_diff:
                    max_diff = diff
        if max_diff > 0.05:
            raise ValueError(f"Witness profile diverges from limit profile (L_inf={max_diff:.4f} > 0.05).")
        # Add tiny 1e-12 floor solely to guard floating-point underflow while preserving witness ratios
        p0_belief_src = _tremble_strategy(game, 0, witness_profile.p0, eta=1e-12)
        p1_belief_src = _tremble_strategy(game, 1, witness_profile.p1, eta=1e-12)
        used_witness = True
    else:
        p0_belief_src = _tremble_strategy(game, 0, profile.p0, eta=tremble_eps)
        p1_belief_src = _tremble_strategy(game, 1, profile.p1, eta=tremble_eps)

    reg0, _ = _conditional_infoset_regrets(game, 0, profile.p0, p1_belief_src)
    reg1, _ = _conditional_infoset_regrets(game, 1, profile.p1, p0_belief_src)

    max_r0 = max(reg0.values(), default=0.0)
    max_r1 = max(reg1.values(), default=0.0)
    max_r = max(max_r0, max_r1)

    # Belief-independent singleton subgame perfection audit (|node_ids| == 1)
    singleton_regs = [
        reg0[iset.infoset_id] for iset in game.infosets_by_player[0] if len(iset.node_ids) == 1
    ] + [
        reg1[iset.infoset_id] for iset in game.infosets_by_player[1] if len(iset.node_ids) == 1
    ]
    singleton_max = max(singleton_regs, default=0.0)

    worst_id: str | None = None
    worst_val = -1.0
    for d in (reg0, reg1):
        for iid, val in d.items():
            if val > worst_val:
                worst_val = val
                worst_id = iid

    span0, span1 = game.payoff_span
    rel_r0 = (max_r0 / span0) if span0 > 0.0 else (0.0 if max_r0 <= 1e-15 else np.inf)
    rel_r1 = (max_r1 / span1) if span1 > 0.0 else (0.0 if max_r1 <= 1e-15 else np.inf)
    rel_r = max(float(rel_r0), float(rel_r1))

    max_span = max(span0, span1)
    if max_span == 0.0:
        ok = max_r < threshold
    elif max_span <= 1e4:
        ok = (max_r < threshold) and (rel_r < threshold) and (singleton_max < threshold)
    else:
        ok = (rel_r < threshold) and (singleton_max < threshold * max(1.0, max_span * 1e-4))

    payload = {
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "tremble_eps": tremble_eps,
        "used_witness": used_witness,
        "off_p0": off_p0,
        "off_p1": off_p1,
        "max_r0": round(max_r0, 10),
        "max_r1": round(max_r1, 10),
        "rel_r": round(rel_r, 10),
        "singleton_max": round(singleton_max, 10),
        "worst_id": worst_id,
        "ok": ok,
    }
    sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    return SequentialRationalityReport(
        game_name=game.name,
        tremble_eps=tremble_eps,
        used_consistent_witness=used_witness,
        total_infosets_p0=game.num_infosets[0],
        total_infosets_p1=game.num_infosets[1],
        off_path_infosets_p0=off_p0,
        off_path_infosets_p1=off_p1,
        max_conditional_regret_p0=max_r0,
        max_conditional_regret_p1=max_r1,
        max_conditional_regret=max_r,
        relative_conditional_regret=rel_r,
        singleton_subgame_max_regret=singleton_max,
        worst_infoset_id=worst_id,
        sequentially_rational_1e4=ok,
        report_sha256=sha,
    )


def _build_tremble_L(game: ExtensiveFormGame, player: int, eta: float) -> sparse.csc_matrix:
    """Build matrix L_p such that (L_p x)_{(I,a)} = x_{(I,a)} - eff_eta * x_{parent(I)} >= 0."""
    n_s = game.num_sequences[player]
    rows: list[int] = [0]
    cols: list[int] = [0]
    vals: list[float] = [1.0]
    for iset in game.infosets_by_player[player]:
        k = len(iset.actions)
        eff_eta = min(eta, 0.4 / float(k))
        for sid in iset.seq_ids:
            rows.extend([sid, sid])
            cols.extend([sid, iset.parent_seq])
            vals.extend([1.0, -eff_eta])
    return sparse.csc_matrix((vals, (rows, cols)), shape=(n_s, n_s), dtype=np.float64)


def _strip_tremble_plan(game: ExtensiveFormGame, player: int, plan: np.ndarray, eta: float) -> dict[str, np.ndarray]:
    """Convert eta-perturbed realization plan to limit behavioral strategy stripping floor mass."""
    strat: dict[str, np.ndarray] = {}
    for iset in game.infosets_by_player[player]:
        k = len(iset.actions)
        eff_eta = min(eta, 0.4 / float(k))
        p_reach = plan[iset.parent_seq]
        vals = np.array([plan[sid] for sid in iset.seq_ids], dtype=np.float64)
        if p_reach > 1e-24:
            probs = np.maximum(vals / p_reach, 0.0)
            excess = np.maximum(probs - eff_eta * 1.05, 0.0)
            s = float(np.sum(excess))
            strat[iset.infoset_id] = (excess / s) if s > 1e-12 else (probs / float(np.sum(probs)))
        else:
            strat[iset.infoset_id] = np.full(k, 1.0 / k, dtype=np.float64)
    return strat


def _solve_two_sided_perturbed_zero_sum_lp(
    game: ExtensiveFormGame,
    eta: float,
) -> tuple[StrategyProfile, StrategyProfile]:
    """Miltersen-Sorensen (2010) Two-Sided Trembling-Hand Sequence-Form LP.

    Solves the exact eta-perturbed game where BOTH players satisfy L_0 x >= 0 and L_1 y >= 0:
      Player 0: max_{x >= 0, q, w >= 0} f^T q  s.t.  E x = e,  -L_0 x <= 0,  -A^T x + F^T q + L_1^T w <= 0
      Player 1: max_{y >= 0, p, z >= 0} e^T p  s.t.  F y = f,  -L_1 y <= 0,  -B   y + E^T p + L_0^T z <= 0
    Returns (limit_profile, witness_perturbed_profile).
    """
    sf = game.to_sequence_form()
    L0 = _build_tremble_L(game, 0, eta)
    L1 = _build_tremble_L(game, 1, eta)
    # Only rows 1..n-1 are tremble constraints (row 0 is x_0 = 1 >= 0, already enforced by E x = e)
    L0_sub = L0[1:, :].tocsc()
    L1_sub = L1[1:, :].tocsc()

    plans: list[np.ndarray] = []
    for player in (0, 1):
        mu = 0.5 * (game.payoff_min[player] + game.payoff_max[player])
        span = game.payoff_span[player]
        if span <= 0.0:
            plans.append(game.behavioral_to_realization(player, game.uniform_strategy(player)))
            continue

        if player == 0:
            n_x, m_q, n_w = sf.num_seq_p0, sf.F.shape[0], L1_sub.shape[0]
            E_s, e_s = sf.E, sf.e
            F_o, f_o = sf.F, sf.f
            L_s, L_o = L0_sub, L1_sub
            M_norm = ((sf.A - mu * sf.P_term) / span).T.tocsc()
        else:
            n_x, m_q, n_w = sf.num_seq_p1, sf.E.shape[0], L0_sub.shape[0]
            E_s, e_s = sf.F, sf.f
            F_o, f_o = sf.E, sf.e
            L_s, L_o = L1_sub, L0_sub
            M_norm = ((sf.B - mu * sf.P_term) / span).tocsc()

        # Variables: [x (n_x), q (m_q), w (n_w)]
        c = np.zeros(n_x + m_q + n_w, dtype=np.float64)
        c[n_x : n_x + m_q] = -f_o

        A_eq = sparse.hstack([E_s, sparse.csc_matrix((E_s.shape[0], m_q + n_w))], format="csc")
        A_ub = sparse.vstack(
            [
                sparse.hstack([-M_norm, F_o.T.tocsc(), L_o.T.tocsc()], format="csc"),
                sparse.hstack([-L_s, sparse.csc_matrix((L_s.shape[0], m_q + n_w))], format="csc"),
            ],
            format="csc",
        )
        b_ub = np.zeros(M_norm.shape[0] + L_s.shape[0], dtype=np.float64)
        bounds = [(0.0, None)] * n_x + [(None, None)] * m_q + [(0.0, None)] * n_w

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=e_s, bounds=bounds, method="highs-ds")
        if not res.success:
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=e_s, bounds=bounds, method="highs")
        if not res.success or res.x is None:
            raise RuntimeError(f"Two-sided trembling-hand LP failed for player {player}: {res.message}")
        plans.append(np.maximum(res.x[:n_x], 0.0))

    witness = StrategyProfile(
        p0=game.realization_to_behavioral(0, plans[0], eps=1e-30),
        p1=game.realization_to_behavioral(1, plans[1], eps=1e-30),
    )
    limit = StrategyProfile(
        p0=_strip_tremble_plan(game, 0, plans[0], eta),
        p1=_strip_tremble_plan(game, 1, plans[1], eta),
    )
    return limit, witness


def _solve_perturbed_general_sum_milp(
    game: ExtensiveFormGame,
    eta: float = 1e-4,
    time_limit_sec: float = 10.0,
) -> tuple[StrategyProfile, StrategyProfile] | None:
    """Selten (1975) eta-trembled general-sum Sequence-Form MILP."""
    sf = game.to_sequence_form()
    n0, n1 = sf.num_seq_p0, sf.num_seq_p1
    m0, m1 = sf.E.shape[0], sf.F.shape[0]

    span0, span1 = game.payoff_span
    mu0 = 0.5 * (game.payoff_min[0] + game.payoff_max[0])
    mu1 = 0.5 * (game.payoff_min[1] + game.payoff_max[1])
    A_use = ((sf.A - mu0 * sf.P_term) / span0).tocsc() if span0 > 0.0 else sf.A.tocsc()
    B_use = ((sf.B - mu1 * sf.P_term) / span1).tocsc() if span1 > 0.0 else sf.B.tocsc()

    L0 = _build_tremble_L(game, 0, eta)
    L1 = _build_tremble_L(game, 1, eta)

    U_x = np.full(n0, 4.0 * max(1.0, float(np.max(np.abs(A_use.toarray()))) * m0), dtype=np.float64)
    U_y = np.full(n1, 4.0 * max(1.0, float(np.max(np.abs(B_use.toarray()))) * m1), dtype=np.float64)
    P_b = float(np.max(U_x))
    Q_b = float(np.max(U_y))

    off_x, off_y = 0, n0
    off_p, off_q = n0 + n1, n0 + n1 + m0
    off_rx, off_ry = off_q + m1, off_q + m1 + n0
    off_bx, off_by = off_ry + n1, off_ry + n1 + n0
    total = off_by + n1

    c = np.zeros(total, dtype=np.float64)
    c[off_p : off_p + m0] = -sf.e
    c[off_q : off_q + m1] = -sf.f
    c[off_bx : off_by + n1] = 1e-6

    lb = np.zeros(total, dtype=np.float64)
    ub = np.ones(total, dtype=np.float64)
    lb[off_p : off_p + m0], ub[off_p : off_p + m0] = -P_b, P_b
    lb[off_q : off_q + m1], ub[off_q : off_q + m1] = -Q_b, Q_b
    ub[off_rx : off_rx + n0] = U_x
    ub[off_ry : off_ry + n1] = U_y
    lb[off_x] = ub[off_x] = lb[off_y] = ub[off_y] = 1.0
    lb[off_bx] = ub[off_bx] = lb[off_by] = ub[off_by] = 1.0

    integrality = np.zeros(total, dtype=int)
    integrality[off_bx : off_by + n1] = 1

    def _blk(blocks: dict[str, sparse.csc_matrix], n_rows: int) -> sparse.csc_matrix:
        dims = [("x", n0), ("y", n1), ("p", m0), ("q", m1), ("rx", n0), ("ry", n1), ("bx", n0), ("by", n1)]
        return sparse.hstack(
            [blocks[k] if k in blocks else sparse.csc_matrix((n_rows, w), dtype=np.float64) for k, w in dims],
            format="csc",
        )

    I0 = sparse.eye(n0, format="csc")
    I1 = sparse.eye(n1, format="csc")
    D_Ux = sparse.diags(U_x, format="csc")
    D_Uy = sparse.diags(U_y, format="csc")

    C_eq = sparse.vstack(
        [
            _blk({"x": sf.E}, m0),
            _blk({"y": sf.F}, m1),
            _blk({"y": -A_use, "p": sf.E.T.tocsc(), "rx": -I0}, n0),
            _blk({"x": -B_use.T.tocsc(), "q": sf.F.T.tocsc(), "ry": -I1}, n1),
        ],
        format="csc",
    )
    rhs_eq = np.concatenate([sf.e, sf.f, np.zeros(n0 + n1, dtype=np.float64)])

    C_ub = sparse.vstack(
        [
            _blk({"x": -L0}, n0),
            _blk({"x": L0, "bx": -I0}, n0),
            _blk({"rx": I0, "bx": D_Ux}, n0),
            _blk({"y": -L1}, n1),
            _blk({"y": L1, "by": -I1}, n1),
            _blk({"ry": I1, "by": D_Uy}, n1),
        ],
        format="csc",
    )
    rhs_ub = np.concatenate([np.zeros(n0), np.zeros(n0), U_x, np.zeros(n1), np.zeros(n1), U_y])

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=[LinearConstraint(C_eq, rhs_eq, rhs_eq), LinearConstraint(C_ub, -np.inf, rhs_ub)],
        options={"time_limit": float(time_limit_sec), "mip_rel_gap": 1e-6},
    )
    if res.x is None:
        return None

    z = res.x
    x_p = np.maximum(z[off_x : off_x + n0], 0.0)
    y_p = np.maximum(z[off_y : off_y + n1], 0.0)
    witness = StrategyProfile(
        p0=game.realization_to_behavioral(0, x_p, eps=1e-30),
        p1=game.realization_to_behavioral(1, y_p, eps=1e-30),
    )
    limit = StrategyProfile(
        p0=_strip_tremble_plan(game, 0, x_p, eta),
        p1=_strip_tremble_plan(game, 1, y_p, eta),
    )
    return limit, witness


def _refine_off_path_sequential_rationality(
    game: ExtensiveFormGame,
    profile: StrategyProfile,
    tremble_eps: float = 1e-7,
    fixed_witness: StrategyProfile | None = None,
    max_rounds: int = 10,
) -> StrategyProfile:
    """Replace off-path zero-reach infoset strategies with exact conditional best responses.

    Guarantees that updating off-path infosets NEVER increases unperturbed Nash exploitability
    beyond numerical tolerance, while eliminating non-credible threats and uniform fallback play.
    """
    curr_p0 = {k: v.copy() for k, v in profile.p0.items()}
    curr_p1 = {k: v.copy() for k, v in profile.p1.items()}
    base_cert = game.certify_exploitability(StrategyProfile(curr_p0, curr_p1))
    eps_ceiling = max(base_cert.max_exploitability + 1e-11, 1e-11 * max(1.0, max(game.payoff_scale)))

    for _ in range(max_rounds):
        changed = False
        for player in (0, 1):
            own = curr_p0 if player == 0 else curr_p1
            opp = curr_p1 if player == 0 else curr_p0
            if fixed_witness is not None:
                opp_wit = _tremble_strategy(game, 1 - player, fixed_witness.p1 if player == 0 else fixed_witness.p0, eta=1e-12)
            else:
                opp_wit = _tremble_strategy(game, 1 - player, opp, eta=tremble_eps)
            x_own = game.behavioral_to_realization(player, own)
            reach_opp_unp = _compute_infoset_opponent_chance_reach(game, player, opp)
            cond_regs, opt_acts = _conditional_infoset_regrets(game, player, own, opp_wit)
            span_p = max(1.0, game.payoff_span[player])

            for iset in reversed(game.infosets_by_player[player]):
                iid = iset.infoset_id
                on_path_reach = x_own[iset.parent_seq] * reach_opp_unp[iid]
                if on_path_reach < 1e-12 and cond_regs[iid] > 1e-10 * span_p:
                    old_vec = own[iid].copy()
                    own[iid] = opt_acts[iid]
                    test_cert = game.certify_exploitability(StrategyProfile(curr_p0, curr_p1))
                    if test_cert.max_exploitability <= eps_ceiling:
                        changed = True
                    else:
                        own[iid] = old_vec
        if not changed:
            break

    return StrategyProfile(p0=curr_p0, p1=curr_p1)


def solve_quasi_perfect_equilibrium(
    game: ExtensiveFormGame,
    tremble_eps: float = 1e-4,
    audit_tremble_eps: float = 1e-7,
    target_epsilon: float = 1e-4,
) -> QuasiPerfectResult:
    """Compute an exact Nash equilibrium refined to Quasi-Perfect / Sequentially Rational play."""
    t0 = time.perf_counter()
    total_seqs = game.num_sequences[0] + game.num_sequences[1]
    witness_prof: StrategyProfile | None = None

    if game.is_constant_sum and total_seqs <= 80:
        # Exact Miltersen-Sorensen Two-Sided Trembling-Hand LP (zero depth-underflow on shallow trees)
        limit_prof, cand_wit = _solve_two_sided_perturbed_zero_sum_lp(game, eta=tremble_eps)
        pol_prof, pol_cert, _ = polish_general_sum_nash(game, limit_prof, target_epsilon=target_epsilon)
        if pol_cert.max_exploitability <= 1e-10 * max(1.0, max(game.payoff_scale)):
            base_prof = pol_prof
            witness_prof = cand_wit
            solver_name = "miltersen_sorensen_two_sided_lp+support_polish"
        else:
            base_prof, _, _ = solve_nash_auto(game, method="lp", target_epsilon=target_epsilon)
            solver_name = "sequence_form_lp+offpath_sequential_refinement"
    elif game.is_constant_sum:
        base_prof, _, _ = solve_nash_auto(game, method="lp", target_epsilon=target_epsilon)
        solver_name = "sequence_form_lp+offpath_sequential_refinement"
    elif total_seqs <= 60:
        milp_out = _solve_perturbed_general_sum_milp(game, eta=tremble_eps)
        if milp_out is not None:
            limit_prof, cand_wit = milp_out
            pol_prof, pol_cert, _ = polish_general_sum_nash(game, limit_prof, target_epsilon=target_epsilon)
            if pol_cert.certified_epsilon_1e4:
                base_prof = pol_prof
                witness_prof = cand_wit
                solver_name = "selten_tremble_milp+support_lp_polish"
            else:
                base_prof, _, _ = solve_nash_auto(game, method="auto", target_epsilon=target_epsilon)
                solver_name = "auto_nash+offpath_sequential_refinement"
        else:
            base_prof, _, _ = solve_nash_auto(game, method="auto", target_epsilon=target_epsilon)
            solver_name = "auto_nash+offpath_sequential_refinement"
    else:
        base_prof, _, meta = solve_nash_auto(game, method="auto", target_epsilon=target_epsilon)
        solver_name = f"{meta.get('solver', 'auto')}+offpath_sequential_refinement"

    refined_prof = _refine_off_path_sequential_rationality(
        game,
        base_prof,
        tremble_eps=audit_tremble_eps,
        fixed_witness=witness_prof,
    )

    if witness_prof is None:
        final_witness = StrategyProfile(
            p0=_tremble_strategy(game, 0, refined_prof.p0, eta=audit_tremble_eps),
            p1=_tremble_strategy(game, 1, refined_prof.p1, eta=audit_tremble_eps),
        )
    else:
        final_witness = witness_prof

    nash_cert = game.certify_exploitability(refined_prof, epsilon_threshold=target_epsilon)
    seq_rep = certify_sequential_rationality(
        game,
        refined_prof,
        witness_profile=final_witness,
        tremble_eps=audit_tremble_eps,
        threshold=target_epsilon,
    )

    return QuasiPerfectResult(
        solver=solver_name,
        tremble_eps=tremble_eps,
        elapsed_seconds=time.perf_counter() - t0,
        profile=refined_prof,
        witness_profile=final_witness,
        nash_certificate=nash_cert,
        sequential_report=seq_rep,
    )
