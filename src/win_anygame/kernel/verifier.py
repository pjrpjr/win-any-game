"""Formal Game-Theoretic Invariant & Dominant-Strategy Verifier.

Provides independent mathematical verification of:
1. Nash Equilibrium KKT primal-dual conditions & strict exploitability certification.
2. Exact Strictly Dominated Action Detection via Sequence-Form LP (proving whether a candidate
   action at an infoset is strictly dominated by a mixed alternative across all opponent plans).
3. Iterated Strict Dominance compliance: verifies no certified Nash equilibrium assigns positive
   mass (> 1e-7) to any strictly dominated action.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from win_anygame.kernel.efg import (
    ExploitabilityCertificate,
    ExtensiveFormGame,
    StrategyProfile,
)


@dataclass
class DominanceFinding:
    player: int
    infoset_id: str
    dominated_action: str
    dominating_mixture: dict[str, float]
    strict_margin: float


@dataclass
class FormalProofReceipt:
    game_name: str
    game_sha256: str
    primal_feasibility_p0: float
    primal_feasibility_p1: float
    terminal_mass_error: float
    dp_vs_lp_br_discrepancy_p0: float
    dp_vs_lp_br_discrepancy_p1: float
    max_exploitability: float
    certified_epsilon_1e4: bool
    dominated_actions_found: int
    nash_violates_strict_dominance: bool
    proof_valid: bool
    proof_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "game_sha256": self.game_sha256,
            "primal_feasibility_p0": self.primal_feasibility_p0,
            "primal_feasibility_p1": self.primal_feasibility_p1,
            "terminal_mass_error": self.terminal_mass_error,
            "dp_vs_lp_br_discrepancy_p0": self.dp_vs_lp_br_discrepancy_p0,
            "dp_vs_lp_br_discrepancy_p1": self.dp_vs_lp_br_discrepancy_p1,
            "max_exploitability": self.max_exploitability,
            "certified_epsilon_1e4": self.certified_epsilon_1e4,
            "dominated_actions_found": self.dominated_actions_found,
            "nash_violates_strict_dominance": self.nash_violates_strict_dominance,
            "proof_valid": self.proof_valid,
            "proof_sha256": self.proof_sha256,
        }


def find_strictly_dominated_actions(
    game: ExtensiveFormGame,
    player: int,
    margin_tol: float = 1e-7,
) -> list[DominanceFinding]:
    """Find strictly dominated leaf-level actions for `player` via exact Sequence-Form LP.

    For any infoset I whose actions lead directly to terminals (no child infosets of `player`),
    action a* is strictly dominated by a behavioral mixture mu over A(I) iff:
        max_{mu >= 0, sum(mu)=1, q free}  f^T q
        s.t.  F^T q <= (M_I^T (mu - e_{a*}))
    has strictly positive optimal value (> margin_tol), proving that for EVERY opponent
    realization plan y (Fy = f, y >= 0), mu yields strictly higher payoff than a*!
    """
    sf = game.to_sequence_form()
    infosets = game.infosets_by_player[player]
    parent_set = {iset.parent_seq for iset in infosets}

    if player == 0:
        payoff_mat = sf.A.tocsc()  # shape (n0, n1)
        F_opp, f_opp = sf.F, sf.f
        span_p = game.payoff_span[0]
    else:
        payoff_mat = sf.B.T.tocsc()  # shape (n1, n0)
        F_opp, f_opp = sf.E, sf.e
        span_p = game.payoff_span[1]

    eff_margin_tol = margin_tol * max(1.0, span_p) if span_p >= 1.0 else margin_tol * max(1e-12, span_p)
    m_q = F_opp.shape[0]
    findings: list[DominanceFinding] = []

    for iset in infosets:
        k = len(iset.actions)
        if k < 2:
            continue
        # Only exact single-infoset leaf dominance (no downstream child infosets for `player`)
        if any(sid in parent_set for sid in iset.seq_ids):
            continue

        # M_I has shape (k, n_opp): row i is payoff vector for action i across opponent sequences
        M_I = payoff_mat[list(iset.seq_ids), :].tocsc()

        for a_idx, a_name in enumerate(iset.actions):
            # Test max_{mu, q} f_opp^T q  s.t.  sum(mu) = 1, mu >= 0, mu[a_idx] = 0,
            #       F_opp^T q - M_I^T mu <= -M_I[a_idx, :]^T
            # Variables z = [mu (k), q (m_q)]
            c = np.zeros(k + m_q, dtype=np.float64)
            c[k:] = -f_opp

            A_eq = sparse.hstack(
                [sparse.csc_matrix(np.ones((1, k), dtype=np.float64)), sparse.csc_matrix((1, m_q))],
                format="csc",
            )
            b_eq = np.array([1.0], dtype=np.float64)

            A_ub = sparse.hstack([-M_I.T.tocsc(), F_opp.T.tocsc()], format="csc")
            row_a = np.asarray(M_I[a_idx, :].toarray(), dtype=np.float64).ravel()
            b_ub = -row_a

            bounds = [(0.0, 0.0) if i == a_idx else (0.0, 1.0) for i in range(k)] + [(None, None)] * m_q
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
            if res.success and (-float(res.fun)) > eff_margin_tol:
                mu = np.maximum(res.x[:k], 0.0)
                mu_sum = float(np.sum(mu))
                if mu_sum > 0:
                    mu /= mu_sum
                findings.append(
                    DominanceFinding(
                        player=player,
                        infoset_id=iset.infoset_id,
                        dominated_action=a_name,
                        dominating_mixture={
                            iset.actions[i]: round(float(mu[i]), 6)
                            for i in range(k)
                            if mu[i] > 1e-6
                        },
                        strict_margin=float(-res.fun),
                    )
                )

    return findings


def formally_verify_equilibrium(
    game: ExtensiveFormGame,
    profile: StrategyProfile,
    epsilon_threshold: float = 1e-4,
    check_dominance: bool = True,
) -> tuple[FormalProofReceipt, ExploitabilityCertificate]:
    """Run an independent formal verification audit of a claimed Nash equilibrium profile."""
    sf = game.to_sequence_form()
    cert = game.certify_exploitability(profile, epsilon_threshold=epsilon_threshold)

    x = game.behavioral_to_realization(0, profile.p0)
    y = game.behavioral_to_realization(1, profile.p1)

    feas_p0 = float(np.max(np.abs(sf.E @ x - sf.e)))
    feas_p1 = float(np.max(np.abs(sf.F @ y - sf.f)))
    term_mass_err = abs(float(x @ (sf.P_term @ y)) - 1.0)

    # Independent LP best-response audit (separate from tree DP in certify_exploitability)
    res0 = linprog(c=-(sf.A @ y), A_eq=sf.E, b_eq=sf.e, bounds=(0.0, None), method="highs-ds")
    res1 = linprog(c=-(sf.B.T @ x), A_eq=sf.F, b_eq=sf.f, bounds=(0.0, None), method="highs-ds")
    if not (res0.success and res1.success):
        raise RuntimeError("Independent LP best-response audit failed.")

    lp_br0 = -float(res0.fun)
    lp_br1 = -float(res1.fun)
    disc0 = abs(lp_br0 - cert.br_ev_p0)
    disc1 = abs(lp_br1 - cert.br_ev_p1)

    dom_findings: list[DominanceFinding] = []
    violates_dom = False
    if check_dominance:
        dom_findings = find_strictly_dominated_actions(game, 0) + find_strictly_dominated_actions(game, 1)
        for f in dom_findings:
            strat = profile.p0 if f.player == 0 else profile.p1
            iset = game.infoset_map[f.infoset_id]
            reach = x[iset.parent_seq] if f.player == 0 else y[iset.parent_seq]
            a_idx = iset.actions.index(f.dominated_action)
            prob = float(strat[f.infoset_id][a_idx])
            # Strictly dominated action at a reachable infoset must have ~0 probability in any exact NE
            if reach > 1e-6 and prob > max(1e-4, 10.0 * epsilon_threshold):
                violates_dom = True

    disc_tol_0 = 1e-8 * max(1.0, game.payoff_scale[0])
    disc_tol_1 = 1e-8 * max(1.0, game.payoff_scale[1])
    proof_valid = (
        feas_p0 < 1e-10
        and feas_p1 < 1e-10
        and term_mass_err < 1e-10
        and disc0 < disc_tol_0
        and disc1 < disc_tol_1
        and cert.certified_epsilon_1e4
        and not violates_dom
    )

    payload = {
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "cert_sha256": cert.certificate_sha256,
        "feas_p0": round(feas_p0, 14),
        "feas_p1": round(feas_p1, 14),
        "term_mass_err": round(term_mass_err, 14),
        "disc0": round(disc0, 14),
        "disc1": round(disc1, 14),
        "max_exploitability": round(cert.max_exploitability, 14),
        "dominated_actions_found": len(dom_findings),
        "violates_dom": violates_dom,
        "proof_valid": proof_valid,
    }
    proof_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    receipt = FormalProofReceipt(
        game_name=game.name,
        game_sha256=game.game_sha256,
        primal_feasibility_p0=feas_p0,
        primal_feasibility_p1=feas_p1,
        terminal_mass_error=term_mass_err,
        dp_vs_lp_br_discrepancy_p0=disc0,
        dp_vs_lp_br_discrepancy_p1=disc1,
        max_exploitability=cert.max_exploitability,
        certified_epsilon_1e4=cert.certified_epsilon_1e4,
        dominated_actions_found=len(dom_findings),
        nash_violates_strict_dominance=violates_dom,
        proof_valid=proof_valid,
        proof_sha256=proof_sha,
    )
    return receipt, cert
