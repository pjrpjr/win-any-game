"""Tests for Decoupled Support-LP Polish (<1e-12), Formal Dominance Verifier,
SLA Penalty Bargaining, and Combinatorial Multi-Slot Package Auctions.
"""

from __future__ import annotations

import numpy as np
import pytest

from win_anygame.api.server import handle_solve_request
from win_anygame.games.commercial_games import (
    build_cloud_spot_bidding_war,
    build_enterprise_saas_renewal,
    build_marketplace_take_rate_duel,
    build_multi_vendor_rfq,
)
from win_anygame.games.mechanisms import (
    build_combinatorial_auction,
    build_sla_penalty_bargaining,
)
from win_anygame.games.registry import (
    GAME_REGISTRY,
    build_builtin_game,
    build_heuristic_baseline_strategy,
    build_llm_baseline_strategy,
)
from win_anygame.games.tournament import run_head_to_head_tournament
from win_anygame.kernel.compiler import compile_game_spec_ir
from win_anygame.kernel.verifier import (
    find_strictly_dominated_actions,
    formally_verify_equilibrium,
)
from win_anygame.solvers.general_sum_nash import solve_nash_auto


def test_strict_dominance_prover_on_prisoners_dilemma() -> None:
    """Formal dominance LP must prove 'Cooperate' is strictly dominated for both players."""
    pd = compile_game_spec_ir({
        "kind": "normal_form",
        "name": "prisoners_dilemma",
        "actions_p0": ["Cooperate", "Defect"],
        "actions_p1": ["Cooperate", "Defect"],
        "payoff_matrix": [[-1, -3], [0, -2]],
        "payoff_matrix_p1": [[-1, 0], [-3, -2]],
    })
    dom0 = find_strictly_dominated_actions(pd, 0)
    dom1 = find_strictly_dominated_actions(pd, 1)
    assert len(dom0) == 1 and dom0[0].dominated_action == "Cooperate"
    assert abs(dom0[0].strict_margin - 1.0) < 1e-9
    assert len(dom1) == 1 and dom1[0].dominated_action == "Cooperate"
    assert abs(dom1[0].strict_margin - 1.0) < 1e-9

    profile, cert, _ = solve_nash_auto(pd)
    receipt, _ = formally_verify_equilibrium(pd, profile, check_dominance=True)
    assert receipt.proof_valid
    assert not receipt.nash_violates_strict_dominance
    assert cert.max_exploitability < 1e-12
    assert float(profile.p0["P0:root"][1]) > 0.999999
    assert float(profile.p1["P1:root"][1]) > 0.999999


@pytest.mark.parametrize(
    "builder",
    [
        build_enterprise_saas_renewal,
        build_multi_vendor_rfq,
        build_cloud_spot_bidding_war,
        build_marketplace_take_rate_duel,
    ],
)
def test_support_lp_polish_achieves_machine_precision_1e12(builder) -> None:
    """Decoupled Support-LP polish drives all 4 general-sum commercial games below 1e-12 exploitability."""
    game = builder()
    profile, cert, meta = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
    assert cert.max_exploitability < 1e-12, f"{game.name}: eps={cert.max_exploitability:.3e}"
    assert meta.get("polished") is True or "milp" in str(meta.get("solver", ""))
    receipt, _ = formally_verify_equilibrium(game, profile, check_dominance=True)
    assert receipt.proof_valid
    assert not receipt.nash_violates_strict_dominance


@pytest.mark.parametrize("builder", [build_sla_penalty_bargaining, build_combinatorial_auction])
def test_sla_and_combinatorial_mechanisms_exact_nash_and_invariants(builder) -> None:
    """Verify SLA Penalty Bargaining and Combinatorial Package Auction compile, verify, and solve to <1e-12."""
    game = builder()
    sf = game.to_sequence_form()
    prof, cert, _ = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
    assert cert.certified_epsilon_1e4
    assert cert.max_exploitability < 1e-12

    x = game.behavioral_to_realization(0, prof.p0)
    y = game.behavioral_to_realization(1, prof.p1)
    assert float(np.max(np.abs(sf.E @ x - sf.e))) < 1e-12
    assert float(np.max(np.abs(sf.F @ y - sf.f))) < 1e-12
    assert abs(float(x @ (sf.P_term @ y)) - 1.0) < 1e-12

    receipt, _ = formally_verify_equilibrium(game, prof, check_dominance=True)
    assert receipt.proof_valid

    # Verify Emperor Shell API handles the mechanism seamlessly with formal proof receipt
    api_res = handle_solve_request({"game_spec_ir": {"kind": "builtin", "game_id": game.name}})
    assert api_res["exploitability_epsilon"] < 1e-12
    assert api_res["formal_proof_receipt"]["proof_valid"] is True

    # Verify positive strategic EV lift vs heuristic human & LLM baselines
    human = build_heuristic_baseline_strategy(game)
    llm = build_llm_baseline_strategy(game)
    t_h = run_head_to_head_tournament(game, prof, human, "heuristic_human", num_trials=2000, seed=77)
    t_l = run_head_to_head_tournament(game, prof, llm, "llm_heuristic", num_trials=2000, seed=88)
    assert t_h.exploitative_ev_lift_abs > 0.0
    assert t_l.exploitative_ev_lift_abs > 0.0


def test_all_eight_registered_games_pass_formal_verification() -> None:
    """Every registered canonical + commercial + mechanism game must emit a valid FormalProofReceipt."""
    assert len(GAME_REGISTRY) == 8
    for gid in GAME_REGISTRY:
        game = build_builtin_game(gid)
        profile, cert, _ = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
        receipt, _ = formally_verify_equilibrium(game, profile, check_dominance=True)
        assert cert.max_exploitability < 1e-12, f"{gid}: max_eps={cert.max_exploitability}"
        assert receipt.proof_valid, f"{gid}: formal proof failed: {receipt.to_dict()}"
