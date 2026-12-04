"""Generation 4 Tests: Quasi-Perfect / Trembling-Hand Refinement, Sequential Rationality Certifier,
Online Dirichlet-Bayesian Safe-Exploitation Adaptation, Bait-and-Switch Adversarial Survival,
and Expanded 7-Company SEC EDGAR Provenance.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from win_anygame.api.server import handle_solve_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.canonical_poker import build_kuhn_poker, build_leduc_holdem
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
from win_anygame.games.registry import build_heuristic_baseline_strategy
from win_anygame.kernel.compiler import compile_game_spec_ir
from win_anygame.kernel.efg import StrategyProfile
from win_anygame.solvers.general_sum_nash import solve_nash_auto
from win_anygame.solvers.online_bayesian import (
    simulate_bait_and_switch_attack,
    simulate_online_adaptation,
)
from win_anygame.solvers.refinement import (
    certify_sequential_rationality,
    solve_quasi_perfect_equilibrium,
)

ROOT = Path(__file__).resolve().parents[1]
CLI_CMD = [sys.executable, "-m", "win_anygame.cli"]


def test_quasi_perfect_eliminates_non_credible_threat_in_entry_deterrence() -> None:
    """Plain max_welfare Nash picks non-credible (stay_out, fight); Quasi-Perfect uniquely selects (enter, accommodate)."""
    entry = compile_game_spec_ir({
        "kind": "extensive_tree",
        "name": "entry_noncredible_threat",
        "root": {
            "type": "decision",
            "player": 0,
            "infoset": "Entrant:decide",
            "actions": {
                "stay_out": {"type": "terminal", "payoffs": [0.0, 10.0]},
                "enter": {
                    "type": "decision",
                    "player": 1,
                    "infoset": "Incumbent:respond",
                    "actions": {
                        "accommodate": {"type": "terminal", "payoffs": [2.0, 2.0]},
                        "fight": {"type": "terminal", "payoffs": [-2.0, -1.0]},
                    },
                },
            },
        },
    })
    # Plain MILP max_welfare falls for the non-credible threat (stay_out, fight)
    plain_prof, plain_cert, _ = solve_nash_auto(entry, method="milp", milp_objective="max_welfare")
    assert plain_cert.max_exploitability < 1e-12
    plain_seq = certify_sequential_rationality(entry, plain_prof)
    assert not plain_seq.sequentially_rational_1e4
    assert plain_seq.singleton_subgame_max_regret > 2.5

    # Quasi-Perfect Refinement annihilates the non-credible threat!
    qp = solve_quasi_perfect_equilibrium(entry)
    assert qp.nash_certificate.max_exploitability < 1e-12
    assert qp.sequential_report.sequentially_rational_1e4
    assert qp.sequential_report.max_conditional_regret < 1e-9
    assert qp.sequential_report.singleton_subgame_max_regret < 1e-9
    # Uniquely selects enter (index 1) and accommodate (index 0)
    assert float(qp.profile.p0["Entrant:decide"][1]) > 0.999999
    assert float(qp.profile.p1["Incumbent:respond"][0]) > 0.999999


def test_quasi_perfect_eliminates_offpath_negative_surplus_signing_in_saas_renewal() -> None:
    """In enterprise_saas_renewal, off-path easy_switch buyer facing $92k hold_firm MUST churn (100%), not sign 50/50."""
    g = build_enterprise_saas_renewal()
    qp = solve_quasi_perfect_equilibrium(g)
    assert qp.nash_certificate.max_exploitability < 1e-12
    assert qp.sequential_report.singleton_subgame_max_regret < 1e-9

    # Verify easy_switch (value=58) facing quote_92 + hold_firm (price=92 -> sign loses -32) plays 100% churn!
    checked = 0
    for iset in g.infosets_by_player[0]:
        if "easy_switch" in iset.infoset_id and "quote_92" in iset.infoset_id and "hold_firm" in iset.infoset_id:
            probs = qp.profile.p0[iset.infoset_id]
            # actions = ("sign", "churn")
            assert float(probs[0]) < 1e-9 and float(probs[1]) > 0.999999, f"Irrational off-path sign at {iset.infoset_id}: {probs}"
            checked += 1
    assert checked >= 3


@pytest.mark.parametrize(
    "builder",
    [
        build_kuhn_poker,
        build_multi_vendor_rfq,
        build_cloud_spot_bidding_war,
        build_marketplace_take_rate_duel,
        build_sla_penalty_bargaining,
        build_combinatorial_auction,
    ],
)
def test_quasi_perfect_full_sequential_rationality_on_six_games(builder) -> None:
    """Miltersen-Sorensen / Selten refinement certifies BOTH Nash <1e-12 AND sequential rationality <1e-4."""
    g = builder()
    qp = solve_quasi_perfect_equilibrium(g)
    assert qp.nash_certificate.max_exploitability < 1e-12
    assert qp.sequential_report.sequentially_rational_1e4
    assert qp.sequential_report.max_conditional_regret < 1e-4
    assert qp.sequential_report.singleton_subgame_max_regret < 1e-9


def test_online_bayesian_adaptation_learns_unknown_opponent_safely() -> None:
    """Zero-knowledge Dirichlet-Bayesian exploiter beats static Nash while holding hard worst-case safety."""
    for builder, budget, min_capture in (
        (build_leduc_holdem, 0.25, 45.0),
        (build_cloud_spot_bidding_war, 8.0, 80.0),
        (build_multi_vendor_rfq, 2.0, 80.0),
    ):
        g = builder()
        qp = solve_quasi_perfect_equilibrium(g)
        human = build_heuristic_baseline_strategy(g)
        rep = simulate_online_adaptation(
            game=g,
            player=0,
            nash_profile=qp.profile,
            true_opponent_strategy=human.p1,
            max_exploitability_budget=budget,
            n_episodes=400,
            resolve_every=25,
            seed=42,
        )
        assert rep.safety_invariant_held_all_steps
        assert rep.max_worst_case_regret_seen <= budget + 1e-6
        assert rep.ev_gain_over_nash > 0.0
        assert rep.oracle_lift_captured_pct >= min_capture, f"{g.name}: captured={rep.oracle_lift_captured_pct:.1f}%"


def test_online_bait_and_switch_adversarial_survival_beats_naive_br() -> None:
    """Under bait-and-switch adversary, Safe Online Exploiter holds worst-case floor while Naive BR gets crushed."""
    g = build_leduc_holdem()
    qp = solve_quasi_perfect_equilibrium(g)
    human = build_heuristic_baseline_strategy(g)
    bs = simulate_bait_and_switch_attack(
        game=g,
        player=0,
        nash_profile=qp.profile,
        bait_opponent_strategy=human.p1,
        max_exploitability_budget=0.25,
        bait_episodes=200,
        seed=99,
    )
    assert bs.safe_floor_guaranteed
    assert bs.safe_regret_vs_security <= 0.25 + 1e-6
    # Naive unconstrained online BR suffers catastrophic post-switch loss (> 1.5 chips/hand worse!)
    assert bs.safety_advantage_over_naive_br > 1.5


def test_expanded_seven_company_sec_xbrl_provenance_and_cli_refine_flag(tmp_path: Path) -> None:
    """Verify >=7 real SEC EDGAR 10-K companies (>=4 SaaS + 3 Marketplaces) and CLI `--refine` flag."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    saas_cos = {c["company"]: c for c in manifest["sources"]["saas_renewal"]["metrics"]["companies"]}
    mkt_cos = {c["company"]: c for c in manifest["sources"]["marketplace_take_rate"]["metrics"]["companies"]}
    assert {"datadog", "salesforce", "snowflake", "cloudflare"} <= set(saas_cos.keys())
    assert {"uber", "etsy", "airbnb"} <= set(mkt_cos.keys())
    for name, c in {**saas_cos, **mkt_cos}.items():
        assert c["revenue_usd"] > 5e8, f"{name} revenue too low"
        assert 0.25 < c["gross_margin_ratio"] < 0.95, f"{name} gross margin out of range: {c}"

    # Test API + CLI --refine integration
    api_res = handle_solve_request({
        "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
        "solver_options": {"refine_quasi_perfect": True},
    })
    assert api_res["sequential_rationality_report"]["sequentially_rational_1e4"] is True
    assert api_res["exploitability_epsilon"] < 1e-12

    out_path = tmp_path / "kuhn_refined.json"
    subprocess.run([*CLI_CMD, "solve", "--game", "kuhn_poker", "--refine", "--output", str(out_path)], check=True, capture_output=True)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["sequential_rationality_report"]["sequentially_rational_1e4"] is True
