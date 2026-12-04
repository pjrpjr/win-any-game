"""Exact mathematical verification tests for CFR+, Sequence-Form LP, Pure-NumPy Simplex,
General-Sum Sequence-Form MILP, and Constrained Safe-Exploitative Best Response.
"""

from __future__ import annotations

import numpy as np
import pytest

from win_anygame.games.canonical_poker import build_kuhn_poker, build_leduc_holdem
from win_anygame.games.commercial_games import (
    build_cloud_spot_bidding_war,
    build_enterprise_saas_renewal,
    build_marketplace_take_rate_duel,
    build_multi_vendor_rfq,
)
from win_anygame.games.registry import build_heuristic_baseline_strategy
from win_anygame.kernel.compiler import compile_game_spec_ir
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.general_sum_nash import solve_general_sum_nash, solve_nash_auto
from win_anygame.solvers.sequence_lp import (
    pure_numpy_simplex_lp,
    solve_constrained_exploitative_br,
    solve_zero_sum_lp,
)


def test_kuhn_poker_exact_nash_lp_simplex_and_cfr() -> None:
    """Validate Kuhn Poker exact analytical value (-1/18) across HiGHS LP, Pure-NumPy Simplex, and CFR+."""
    game = build_kuhn_poker()
    assert game.num_nodes == 55
    assert game.num_infosets == (6, 6)
    assert game.num_sequences == (13, 13)

    # 1. Exact Sequence-Form LP (HiGHS dual simplex)
    lp_res = solve_zero_sum_lp(game)
    assert abs(lp_res.game_value_p0 - (-1.0 / 18.0)) < 1e-12
    assert abs(lp_res.game_value_p1 - (1.0 / 18.0)) < 1e-12
    assert lp_res.duality_gap < 1e-12
    assert lp_res.certificate.max_exploitability < 1e-12
    assert lp_res.certificate.certified_epsilon_1e4

    # Verify analytical Kuhn equilibrium behavioral constraints:
    # P1 with Q after bet calls 1/3; P1 with J after check bets 1/3; P1 with K always calls/bets
    assert abs(float(lp_res.profile.p1["P1:Q:b"][1]) - (1.0 / 3.0)) < 1e-9
    assert abs(float(lp_res.profile.p1["P1:J:c"][1]) - (1.0 / 3.0)) < 1e-9
    assert abs(float(lp_res.profile.p1["P1:K:b"][1]) - 1.0) < 1e-9
    assert abs(float(lp_res.profile.p1["P1:K:c"][1]) - 1.0) < 1e-9
    alpha = float(lp_res.profile.p0["P0:J:"][1])
    assert -1e-9 <= alpha <= (1.0 / 3.0) + 1e-9
    assert abs(float(lp_res.profile.p0["P0:K:"][1]) - 3.0 * alpha) < 1e-9
    assert abs(float(lp_res.profile.p0["P0:Q:cb"][1]) - (alpha + 1.0 / 3.0)) < 1e-9

    # 2. Independent Pure-NumPy Two-Phase Simplex cross-check on Player 0's sequence-form LP
    #    Variables: [x (>=0), q_pos (>=0), q_neg (>=0)] where q = q_pos - q_neg
    sf = game.to_sequence_form()
    n_x = sf.num_seq_p0
    m_q = sf.F.shape[0]
    c = np.zeros(n_x + 2 * m_q, dtype=np.float64)
    c[n_x : n_x + m_q] = -sf.f
    c[n_x + m_q :] = sf.f
    A_eq = np.hstack([sf.E.toarray(), np.zeros((sf.E.shape[0], 2 * m_q))])
    b_eq = sf.e
    A_ub = np.hstack([-sf.A.T.toarray(), sf.F.T.toarray(), -sf.F.T.toarray()])
    b_ub = np.zeros(sf.num_seq_p1, dtype=np.float64)
    z_sol, obj = pure_numpy_simplex_lp(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq)
    v0_simplex = -obj
    assert abs(v0_simplex - (-1.0 / 18.0)) < 1e-10

    # 3. Exact Alternating CFR+ & PCFR+ & DCFR convergence < 1e-4
    for variant in ("cfr_plus", "pcfr_plus", "dcfr"):
        cfr_res = solve_cfr_plus(game, max_iterations=1500, target_epsilon=1e-4, variant=variant, check_every=50)
        assert cfr_res.converged
        assert cfr_res.certificate.max_exploitability < 1e-4
        assert abs(cfr_res.certificate.ev_p0 - (-1.0 / 18.0)) < 2e-4


def test_leduc_holdem_exact_nash_lp_and_cfr() -> None:
    """Validate Full 288-infoset Leduc Hold'em exact Nash value (-0.085606424) via LP and CFR+."""
    game = build_leduc_holdem()
    assert game.num_infosets == (144, 144)
    assert game.num_sequences == (337, 337)

    lp_res = solve_zero_sum_lp(game)
    assert abs(lp_res.game_value_p0 - (-0.085606424)) < 1e-6
    assert lp_res.duality_gap < 1e-11
    assert lp_res.certificate.max_exploitability < 1e-12
    assert lp_res.certificate.certified_epsilon_1e4

    # Cross-check with exact Alternating DCFR (< 1e-4)
    cfr_res = solve_cfr_plus(game, max_iterations=2500, target_epsilon=1e-4, variant="dcfr", check_every=100)
    assert cfr_res.converged
    assert cfr_res.certificate.max_exploitability < 1e-4
    assert abs(cfr_res.certificate.ev_p0 - lp_res.game_value_p0) < 2e-4


def test_constant_sum_shifted_lp_and_general_sum_milp() -> None:
    """Verify constant-sum LP (u0+u1=10) and general-sum MILP welfare selection on Battle of the Sexes."""
    shifted_mp = compile_game_spec_ir({
        "kind": "normal_form",
        "name": "shifted_matching_pennies",
        "actions_p0": ["H", "T"],
        "actions_p1": ["H", "T"],
        "payoff_matrix": [[6, 4], [4, 6]],
        "payoff_matrix_p1": [[4, 6], [6, 4]],
    })
    assert not shifted_mp.is_zero_sum
    assert shifted_mp.is_constant_sum
    assert abs((shifted_mp.constant_sum_value or 0.0) - 10.0) < 1e-12
    lp_res = solve_zero_sum_lp(shifted_mp)
    assert abs(lp_res.game_value_p0 - 5.0) < 1e-12
    assert abs(lp_res.game_value_p1 - 5.0) < 1e-12
    assert lp_res.certificate.max_exploitability < 1e-12

    # General-sum Battle of the Sexes: max_welfare MILP selects a Pareto-optimal pure NE (sum = 5.0)
    bos = compile_game_spec_ir({
        "kind": "normal_form",
        "name": "battle_of_the_sexes",
        "actions_p0": ["Opera", "Football"],
        "actions_p1": ["Opera", "Football"],
        "payoff_matrix": [[3, 0], [0, 2]],
        "payoff_matrix_p1": [[2, 0], [0, 3]],
    })
    gs_res = solve_general_sum_nash(bos, objective="max_welfare")
    assert gs_res.certificate.max_exploitability < 1e-12
    assert abs((gs_res.ev_p0 + gs_res.ev_p1) - 5.0) < 1e-9


@pytest.mark.parametrize(
    "builder",
    [
        build_enterprise_saas_renewal,
        build_multi_vendor_rfq,
        build_cloud_spot_bidding_war,
        build_marketplace_take_rate_duel,
    ],
)
def test_all_four_commercial_games_certify_epsilon_lt_1e4(builder) -> None:
    """All 4 live-data-calibrated commercial games must solve to provable epsilon < 1e-4."""
    game = builder()
    profile, cert, _ = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
    assert cert.certified_epsilon_1e4
    assert cert.max_exploitability < 1e-4
    assert cert.avg_exploitability < 1e-4
    # Re-verify independently via tree evaluation
    u0, u1 = game.evaluate_profile(profile)
    assert abs(u0 - cert.ev_p0) < 1e-10
    assert abs(u1 - cert.ev_p1) < 1e-10


def test_constrained_safe_exploitation_monotonicity_and_safety_bound() -> None:
    """Verify Safe-Exploitation LP guarantees exact worst-case safety floor & monotonic EV frontier."""
    game = build_leduc_holdem()
    lp_res = solve_zero_sum_lp(game)
    human = build_heuristic_baseline_strategy(game)

    budgets = [0.0, 0.1, 0.5, 2.0]
    evs = []
    for b in budgets:
        res = solve_constrained_exploitative_br(
            game=game,
            player=0,
            opponent_prior=human.p1,
            max_exploitability_budget=b,
            nash_profile=lp_res.profile,
        )
        # Hard worst-case safety floor must hold within floating-point precision
        assert res.verified_worst_case_ev >= res.worst_case_safety_floor - 1e-7
        assert res.verified_worst_case_regret_vs_security <= b + 1e-7
        assert res.exploitative_ev_vs_prior <= res.unconstrained_br_ev_vs_prior + 1e-7
        evs.append(res.exploitative_ev_vs_prior)

    # Monotonic non-decreasing EV as exploitation budget expands
    for i in range(len(evs) - 1):
        assert evs[i + 1] >= evs[i] - 1e-7
    assert evs[-1] > evs[0] + 0.1

    # Verify L1 trust-region constraint holds strictly
    l1_res = solve_constrained_exploitative_br(
        game=game,
        player=0,
        opponent_prior=human.p1,
        max_exploitability_budget=2.0,
        nash_profile=lp_res.profile,
        l1_trust_radius=1.0,
    )
    x_nash = game.behavioral_to_realization(0, lp_res.profile.p0)
    x_exp = game.behavioral_to_realization(0, l1_res.strategy)
    assert float(np.sum(np.abs(x_exp - x_nash))) <= 1.0 + 1e-7
