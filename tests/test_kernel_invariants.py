"""Automated invariant tests for the 1mm Diamond EFG Kernel & Exploitability Certifier."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from win_anygame.games.canonical_poker import build_kuhn_poker, build_leduc_holdem
from win_anygame.games.commercial_games import (
    build_cloud_spot_bidding_war,
    build_enterprise_saas_renewal,
    build_marketplace_take_rate_duel,
    build_multi_vendor_rfq,
)
from win_anygame.kernel.compiler import GameBuilder, compile_game_spec_ir
from win_anygame.kernel.efg import GameValidationError, ImperfectRecallError, StrategyProfile


def test_imperfect_recall_is_rejected() -> None:
    """Kuhn (1953) perfect recall violation (forgetting own earlier move) must raise ImperfectRecallError."""
    b = GameBuilder("absent_minded_driver")
    t1 = b.add_terminal(1.0, -1.0)
    t2 = b.add_terminal(0.0, 0.0)
    t3 = b.add_terminal(-1.0, 1.0)
    # Same infoset 'I0' reached both at root AND after taking action 'continue' at 'I0'
    n2 = b.add_decision(0, "I0", [("exit", t2), ("continue", t3)])
    root = b.add_decision(0, "I0", [("exit", t1), ("continue", n2)])
    with pytest.raises(ImperfectRecallError):
        b.compile(root_id=root)


def test_unnormalized_chance_is_rejected() -> None:
    b = GameBuilder("bad_chance")
    t1 = b.add_terminal(1.0, -1.0)
    t2 = b.add_terminal(-1.0, 1.0)
    root = b.add_chance([(0.4, t1), (0.4, t2)])
    with pytest.raises(GameValidationError):
        b.compile(root_id=root)


def test_mismatched_infoset_actions_rejected() -> None:
    b = GameBuilder("bad_actions")
    t1, t2, t3, t4 = (b.add_terminal(i, -i) for i in range(4))
    n1 = b.add_decision(1, "I1", [("a", t1), ("b", t2)])
    n2 = b.add_decision(1, "I1", [("a", t3), ("c", t4)])
    root = b.add_decision(0, "I0", [("L", n1), ("R", n2)])
    with pytest.raises(GameValidationError):
        b.compile(root_id=root)


@pytest.mark.parametrize(
    "builder",
    [
        build_kuhn_poker,
        build_leduc_holdem,
        build_enterprise_saas_renewal,
        build_multi_vendor_rfq,
        build_cloud_spot_bidding_war,
        build_marketplace_take_rate_duel,
    ],
)
def test_sequence_form_and_br_invariants_all_games(builder) -> None:
    """Verify Ex=e, Fy=f, x^T P_term y == 1, tree EV == bilinear EV, and DP BR == LP BR."""
    game = builder()
    sf = game.to_sequence_form()
    rng = np.random.default_rng(42)

    # Random behavioral strategy profile
    p0 = {
        iset.infoset_id: rng.dirichlet(np.ones(len(iset.actions)))
        for iset in game.infosets_by_player[0]
    }
    p1 = {
        iset.infoset_id: rng.dirichlet(np.ones(len(iset.actions)))
        for iset in game.infosets_by_player[1]
    }
    prof = StrategyProfile(p0=p0, p1=p1)

    x = game.behavioral_to_realization(0, prof.p0)
    y = game.behavioral_to_realization(1, prof.p1)

    # 1. Exact realization plan equations
    assert float(np.max(np.abs(sf.E @ x - sf.e))) < 1e-12
    assert float(np.max(np.abs(sf.F @ y - sf.f))) < 1e-12

    # 2. Total probability mass over terminal nodes == 1.0
    total_prob = float(x @ (sf.P_term @ y))
    assert abs(total_prob - 1.0) < 1e-12

    # 3. Tree evaluator == Sequence-form bilinear form
    u0_tree, u1_tree = game.evaluate_profile(prof)
    u0_sf, u1_sf = game.evaluate_sequence_form(prof)
    assert abs(u0_tree - u0_sf) < 1e-11
    assert abs(u1_tree - u1_sf) < 1e-11

    # 4. Exact Best-Response DP == independent Sequence-Form LP maximization
    br0_dp, br0_strat, _ = game.compute_best_response(0, prof.p1)
    res0 = linprog(c=-(sf.A @ y), A_eq=sf.E, b_eq=sf.e, bounds=(0.0, None), method="highs-ds")
    assert res0.success
    assert abs(br0_dp - (-float(res0.fun))) < 1e-10
    # Evaluating the returned BR strategy matches br0_dp
    br0_eval, _ = game.evaluate_sequence_form(StrategyProfile(br0_strat, prof.p1))
    assert abs(br0_eval - br0_dp) < 1e-10

    br1_dp, br1_strat, _ = game.compute_best_response(1, prof.p0)
    res1 = linprog(c=-(sf.B.T @ x), A_eq=sf.F, b_eq=sf.f, bounds=(0.0, None), method="highs-ds")
    assert res1.success
    assert abs(br1_dp - (-float(res1.fun))) < 1e-10
    _, br1_eval = game.evaluate_sequence_form(StrategyProfile(prof.p0, br1_strat))
    assert abs(br1_eval - br1_dp) < 1e-10

    # 5. Deterministic game & certificate hashes
    cert1 = game.certify_exploitability(prof)
    cert2 = game.certify_exploitability(prof)
    assert cert1.certificate_sha256 == cert2.certificate_sha256
    assert cert1.delta_p0 >= 0.0 and cert1.delta_p1 >= 0.0


def test_declarative_ir_compilation_variants() -> None:
    """Verify normal_form, bayesian_normal_form, and extensive_tree IR compilation."""
    nf = compile_game_spec_ir({
        "kind": "normal_form",
        "name": "rps",
        "actions_p0": ["R", "P", "S"],
        "actions_p1": ["R", "P", "S"],
        "payoff_matrix": [[0, -1, 1], [1, 0, -1], [-1, 1, 0]],
    })
    assert nf.is_zero_sum and nf.num_infosets == (1, 1)

    # Proper 4D grid of [u0, u1] general-sum payoff pairs: payoffs[t0][t1][a0][a1] = [u0, u1]
    bayes = compile_game_spec_ir({
        "kind": "bayesian_normal_form",
        "name": "simple_bayes_auction",
        "types_p0": ["low", "high"],
        "types_p1": ["low", "high"],
        "prior_joint": [[0.25, 0.25], [0.25, 0.25]],
        "actions_p0": ["low_bid", "high_bid"],
        "actions_p1": ["low_bid", "high_bid"],
        "payoffs": [
            [
                [[[1, 1], [0, 2]], [[2, 0], [0.5, 0.5]]],
                [[[1, 1], [0, 3]], [[2, 0], [0.5, 1.5]]],
            ],
            [
                [[[3, 0], [1, 1]], [[4, 0], [2, 1]]],
                [[[3, 0], [1, 2]], [[4, 0], [2, 2]]],
            ],
        ],
    })
    assert bayes.num_infosets == (2, 2)
    assert not bayes.is_zero_sum

    # Extensive tree declarative IR
    ext = compile_game_spec_ir({
        "kind": "extensive_tree",
        "name": "mini_signaling",
        "root": {
            "type": "chance",
            "branches": [
                {
                    "label": "strong",
                    "prob": 0.5,
                    "child": {
                        "type": "decision",
                        "player": 0,
                        "infoset": "P0:strong",
                        "actions": {
                            "signal": {
                                "type": "decision",
                                "player": 1,
                                "infoset": "P1:saw_signal",
                                "actions": {
                                    "fight": {"type": "terminal", "payoffs": [2.0, -2.0]},
                                    "yield": {"type": "terminal", "payoffs": [4.0, 0.0]},
                                },
                            },
                            "quiet": {"type": "terminal", "payoffs": [1.0, 1.0]},
                        },
                    },
                },
                {
                    "label": "weak",
                    "prob": 0.5,
                    "child": {
                        "type": "decision",
                        "player": 0,
                        "infoset": "P0:weak",
                        "actions": {
                            "signal": {
                                "type": "decision",
                                "player": 1,
                                "infoset": "P1:saw_signal",
                                "actions": {
                                    "fight": {"type": "terminal", "payoffs": [-3.0, 3.0]},
                                    "yield": {"type": "terminal", "payoffs": [3.0, -1.0]},
                                },
                            },
                            "quiet": {"type": "terminal", "payoffs": [0.0, 2.0]},
                        },
                    },
                },
            ],
        },
    })
    assert ext.num_infosets == (2, 1)
    assert not ext.is_zero_sum
