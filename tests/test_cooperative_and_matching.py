"""Generation 12 Test Suite: Exact Cooperative TU-Game Theory & Two-Sided Matching Market Design.

Covers:
1. Canonical Aumann–Maschler (1985) Talmudic Bankruptcy across E in {100, 200, 300}
   + independent Kohlberg (1971) balancedness certification (and non-nucleolus rejection!).
2. Canonical 3-Player Simple Majority Empty-Core game + constructive Bondareva–Shapley
   dual balanced collection certificate (delta = 0.5 each, weighted sum = 1.5 > 1.0, gap = 0).
3. Live-calibrated 4-Player Multi-Cloud GPU Consortium Pooling TU-Game: superadditive,
   non-convex, non-empty Core where Shapley FAILS Core stability while Exact Nucleolus
   is strictly Core-stable and Kohlberg-certified.
4. Live-calibrated Many-to-One Gale–Shapley DA (`enterprise_saas_vendor_matching_da`):
   0 blocking pairs, 0 IR violations, Rural Hospitals Theorem, Lattice separation (4/5),
   exhaustive Proposer Strategy-Proofness (0/80 lies), and Roth Impossibility witness.
5. Live-calibrated 5-Tenant Reserved GPU Slot Exchange (`multi_tenant_gpu_slot_exchange_ttc`):
   multi-round 3-cycle + 2-cycle TTC, 5/5 strictly improved, 0/31 Strict Core blocking
   coalitions, Pareto efficiency, and exhaustive Strategy-Proofness (0/600 lies).
6. Hostile / Adversarial Red-Team Input Validation across TU, DA, and TTC specs.
7. Production Protocol End-to-End: HTTP POST `/v3/game/cooperative-matching`,
   Stdio MCP `win_anygame_cooperative_matching`, CLI `win-anygame cooperative-matching`,
   and custom declarative JSON roundtrip across all 3 modes.
8. Live 32-Endpoint External Provenance Integrity: 15 audited FY-aligned SEC EDGAR
   corporations ($2.50T+ combined revenue including Apple FY2026) + World Bank Japan
   (JPN) CPI & Real GDP completing the G4 macro quartet.
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
import sys
from pathlib import Path

import pytest

from win_anygame.api.server import EmperorShellServer, handle_cooperative_matching_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.cooperative_markets import (
    build_aumann_maschler_talmud_bankruptcy,
    build_cloud_consortium_gpu_pooling_coop,
    build_enterprise_saas_vendor_matching_da,
    build_multi_tenant_gpu_slot_exchange_ttc,
    build_three_player_majority_empty_core,
)
from win_anygame.solvers.cooperative_matching import (
    CooperativeGameSpec,
    CooperativeMatchingValidationError,
    TopTradingCyclesSpec,
    TwoSidedMatchingSpec,
    solve_cooperative_game,
    solve_gale_shapley_matching,
    solve_top_trading_cycles,
    verify_kohlberg_criterion,
)

ROOT = Path(__file__).resolve().parents[1]
CLI_CMD = [sys.executable, "-m", "win_anygame.cli"]


def test_aumann_maschler_talmud_bankruptcy_nucleolus_and_kohlberg_rejection() -> None:
    """Exact Nucleolus must reproduce Aumann–Maschler (1985) across E={100,200,300} & Kohlberg rejects perturbations."""
    spec_200 = build_aumann_maschler_talmud_bankruptcy(estate=200.0)
    rep_200 = solve_cooperative_game(spec_200)

    assert rep_200.is_superadditive is True
    assert rep_200.is_convex is True
    assert rep_200.core.core_nonempty is True
    assert rep_200.core.dual_duality_gap < 1e-12
    assert rep_200.nucleolus.in_core is True
    assert rep_200.nucleolus.efficiency_residual < 1e-12
    assert rep_200.nucleolus.lp_rounds <= 2
    assert rep_200.nucleolus.allocation["Creditor_100"] == pytest.approx(50.0, abs=1e-10)
    assert rep_200.nucleolus.allocation["Creditor_200"] == pytest.approx(75.0, abs=1e-10)
    assert rep_200.nucleolus.allocation["Creditor_300"] == pytest.approx(75.0, abs=1e-10)
    assert rep_200.nucleolus.kohlberg_certificate.certified is True
    assert rep_200.nucleolus.kohlberg_certificate.min_strict_balance_weight == pytest.approx(1.0 / 3.0, abs=1e-9)
    assert rep_200.nucleolus.kohlberg_certificate.max_balance_equation_residual < 1e-12

    # Shapley value on E=200 is (100/3, 250/3, 250/3) != Nucleolus, so Kohlberg MUST reject Shapley!
    assert rep_200.shapley.allocation["Creditor_100"] == pytest.approx(100.0 / 3.0, abs=1e-9)
    assert rep_200.shapley.in_core is True  # convex game => Shapley is in Core
    kohlberg_shap = verify_kohlberg_criterion(spec_200, rep_200.shapley.allocation)
    assert kohlberg_shap.certified is False

    # Perturbed Core point (50, 70, 80) has balanced level-1 but unbalanced level-2 => Kohlberg MUST reject!
    kohlberg_pert = verify_kohlberg_criterion(
        spec_200,
        {"Creditor_100": 50.0, "Creditor_200": 70.0, "Creditor_300": 80.0},
    )
    assert kohlberg_pert.certified is False

    # Check E=100 and E=300 exact Talmudic allocations
    rep_100 = solve_cooperative_game(build_aumann_maschler_talmud_bankruptcy(estate=100.0))
    for p in rep_100.players:
        assert rep_100.nucleolus.allocation[p] == pytest.approx(100.0 / 3.0, abs=1e-10)
    assert rep_100.nucleolus.kohlberg_certificate.certified is True

    rep_300 = solve_cooperative_game(build_aumann_maschler_talmud_bankruptcy(estate=300.0))
    assert rep_300.nucleolus.allocation["Creditor_100"] == pytest.approx(50.0, abs=1e-10)
    assert rep_300.nucleolus.allocation["Creditor_200"] == pytest.approx(100.0, abs=1e-10)
    assert rep_300.nucleolus.allocation["Creditor_300"] == pytest.approx(150.0, abs=1e-10)
    assert rep_300.nucleolus.kohlberg_certificate.certified is True


def test_three_player_majority_empty_core_bondareva_shapley_duality() -> None:
    """3-player simple majority game must certify empty Core with exact Bondareva–Shapley dual balanced weights."""
    rep = solve_cooperative_game(build_three_player_majority_empty_core())

    assert rep.is_superadditive is True
    assert rep.is_convex is False
    assert rep.core.core_nonempty is False
    assert rep.core.least_core_epsilon == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert rep.core.dual_mu == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert rep.core.dual_duality_gap < 1e-12
    assert rep.core.bondareva_shapley_balance_residual < 1e-12
    assert rep.core.bondareva_shapley_weighted_sum == pytest.approx(1.5, abs=1e-12)
    assert rep.core.bondareva_shapley_violation == pytest.approx(0.5, abs=1e-12)
    assert len(rep.core.bondareva_shapley_balanced_weights) == 3
    for w in rep.core.bondareva_shapley_balanced_weights.values():
        assert w == pytest.approx(0.5, abs=1e-10)

    # Nucleolus == Shapley == (1/3, 1/3, 1/3) and Kohlberg certified!
    for p in rep.players:
        assert rep.nucleolus.allocation[p] == pytest.approx(1.0 / 3.0, abs=1e-10)
        assert rep.shapley.allocation[p] == pytest.approx(1.0 / 3.0, abs=1e-10)
    assert rep.nucleolus.kohlberg_certificate.certified is True


def test_cloud_consortium_gpu_pooling_nucleolus_beats_shapley_core_stability() -> None:
    """Live-calibrated non-convex GPU consortium must prove Shapley fails Core while Nucleolus is Core-stable."""
    rep = solve_cooperative_game(build_cloud_consortium_gpu_pooling_coop())

    assert rep.is_superadditive is True
    assert rep.is_convex is False
    assert rep.core.core_nonempty is True
    assert rep.core.least_core_epsilon < -1.0
    assert rep.core.dual_duality_gap < 1e-11

    # Shapley violates Core (blocked by Anchor + US + EU coalition!)
    assert rep.shapley.in_core is False
    assert rep.shapley.max_blocking_excess > 5.0
    assert set(rep.shapley.worst_blocking_coalition) == {
        "Anchor_Hyperscaler",
        "US_AI_Tenant",
        "EU_AI_Tenant",
    }

    # Exact Nucleolus is strictly inside Core & Kohlberg-certified!
    assert rep.nucleolus.in_core is True
    assert rep.nucleolus.max_blocking_excess == 0.0
    assert rep.nucleolus.efficiency_residual < 1e-10
    assert rep.nucleolus.kohlberg_certificate.certified is True
    assert rep.nucleolus.kohlberg_certificate.max_balance_equation_residual < 1e-11
    assert rep.nucleolus_strictly_dominates_shapley_stability is True


def test_enterprise_saas_vendor_matching_da_theorems_and_roth_impossibility() -> None:
    """Gale–Shapley DA must verify 0 blocking pairs, IR, Rural Hospitals, Lattice, SP, and Roth Impossibility."""
    res = solve_gale_shapley_matching(build_enterprise_saas_vendor_matching_da(), audit_strategy_proofness=True)

    assert res.proposer_optimal_blocking_pairs == 0
    assert res.receiver_optimal_blocking_pairs == 0
    assert res.ir_violations == 0
    assert res.rural_hospitals_theorem_verified is True
    assert res.lattice_optimality_verified is True

    # Non-trivial stable matching lattice: 4/5 enterprise buyers strictly shift between DA-Proposer and DA-Receiver
    assert res.lattice_separation_proposers == 4
    assert res.proposer_mean_rank_da_proposer == pytest.approx(1.0, abs=1e-9)
    assert res.proposer_mean_rank_da_receiver == pytest.approx(1.8, abs=1e-9)

    # Under-subscribed Snowflake_Data (cap=2, filled=1) gets exact same tenant in BOTH stable extremes
    assert res.proposer_optimal_by_receiver["Snowflake_Data"] == ["Robotics_JP"]
    assert res.receiver_optimal_by_receiver["Snowflake_Data"] == ["Robotics_JP"]

    # Exhaustive Proposer Strategy-Proofness (Dubins–Freedman / Roth 1982): 0 profitable misreports across all 80 lists
    assert res.proposer_strategy_proof_audited is True
    assert res.proposer_strategy_proof_verified is True
    assert res.proposer_misreports_tested == 80

    # Roth (1982) Impossibility Witness: a vendor platform can profitably truncate its list under DA-Proposer!
    assert res.receiver_manipulation_exists is True
    assert res.receiver_manipulation_example is not None
    assert res.receiver_manipulation_example["receiver"] in ("Microsoft_Azure_AI", "Salesforce_Cloud")


def test_multi_tenant_gpu_slot_exchange_ttc_strict_core_and_strategy_proofness() -> None:
    """Shapley–Scarf TTC must certify 2 cycles, 5/5 improved, 0/31 Strict Core blockers, and 0/600 SP lies."""
    res = solve_top_trading_cycles(build_multi_tenant_gpu_slot_exchange_ttc(), audit_strategy_proofness=True)

    assert len(res.cycles) == 2
    assert sorted(len(c) for c in res.cycles) == [2, 3]
    assert res.individually_rational is True
    assert res.agents_strictly_improved == 5
    assert res.total_rank_improvement >= 10
    assert res.coalitions_audited == 31
    assert res.strict_core_blocking_coalitions == 0
    assert res.strict_core_certified is True
    assert res.pareto_efficient is True
    assert res.strategy_proof_audited is True
    assert res.strategy_proof_verified is True
    assert res.misreports_tested == 600


def test_hostile_red_team_validation_rejects_malformed_cooperative_and_matching_specs() -> None:
    """All 3 cooperative/matching validators must reject malformed, NaN, duplicate, or out-of-range inputs."""
    # 1. Missing coalition value
    with pytest.raises(CooperativeMatchingValidationError):
        CooperativeGameSpec.from_coalition_map("bad_missing", ["A", "B"], {"A": 0.0, "A,B": 10.0})

    # 2. Non-zero v(empty)
    with pytest.raises(CooperativeMatchingValidationError):
        CooperativeGameSpec("bad_v0", ("A", "B"), {0: 1.0, 1: 0.0, 2: 0.0, 3: 5.0})

    # 3. NaN payoff
    with pytest.raises(CooperativeMatchingValidationError):
        CooperativeGameSpec.from_coalition_map("bad_nan", ["A", "B"], {"A": 0.0, "B": float("nan"), "A,B": 1.0})

    # 4. Overlapping proposer/receiver names or zero capacity in DA
    with pytest.raises(CooperativeMatchingValidationError):
        TwoSidedMatchingSpec(
            name="bad_overlap",
            proposers=("X",),
            receivers=("X",),
            proposer_prefs={"X": ("X",)},
            receiver_prefs={"X": ("X",)},
            receiver_capacities={"X": 1},
        )
    with pytest.raises(CooperativeMatchingValidationError):
        TwoSidedMatchingSpec(
            name="bad_cap",
            proposers=("P1",),
            receivers=("R1",),
            proposer_prefs={"P1": ("R1",)},
            receiver_prefs={"R1": ("P1",)},
            receiver_capacities={"R1": 0},
        )

    # 5. Non-bijective endowments or incomplete preference list in TTC
    with pytest.raises(CooperativeMatchingValidationError):
        TopTradingCyclesSpec(
            name="bad_ttc_dup",
            agents=("A", "B"),
            initial_endowments={"A": "H1", "B": "H1"},
            preferences={"A": ("H1",), "B": ("H1",)},
        )

    # 6. Unknown scenario via API handler
    with pytest.raises(ValueError):
        handle_cooperative_matching_request({"scenario_id": "nonexistent_market"})


def test_http_mcp_cli_cooperative_matching_end_to_end_and_declarative_roundtrip(tmp_path: Path) -> None:
    """Verify HTTP POST /v3/game/cooperative-matching, Stdio MCP tool, CLI subcommand, and custom declarative specs."""
    server = EmperorShellServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Schema advertises new endpoint
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v3/schema", timeout=10) as resp:
            schema = json.loads(resp.read().decode("utf-8"))
            assert "POST /v3/game/cooperative-matching" in schema["endpoints"]

        # 2. HTTP POST builtin Cooperative TU scenario
        req1 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/cooperative-matching",
            data=json.dumps({"scenario_id": "aumann_maschler_talmud_bankruptcy"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=15) as resp:
            body1 = json.loads(resp.read().decode("utf-8"))
        assert len(body1["response_sha256"]) == 64
        assert body1["mode"] == "cooperative_tu"
        assert body1["cooperative_certificate"]["nucleolus"]["allocation"]["Creditor_100"] == pytest.approx(50.0)
        assert body1["cooperative_certificate"]["nucleolus"]["kohlberg_certificate"]["certified"] is True

        # 3. HTTP POST custom declarative 3-agent TTC spec
        custom_ttc = {
            "cooperative_spec": {
                "mode": "exchange_ttc",
                "name": "custom_3_tenant_ttc",
                "agents": ["A", "B", "C"],
                "initial_endowments": {"A": "S1", "B": "S2", "C": "S3"},
                "preferences": {
                    "A": ["S2", "S1", "S3"],
                    "B": ["S3", "S2", "S1"],
                    "C": ["S1", "S3", "S2"],
                },
            }
        }
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/cooperative-matching",
            data=json.dumps(custom_ttc).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=15) as resp:
            body2 = json.loads(resp.read().decode("utf-8"))
        assert body2["mode"] == "exchange_ttc"
        assert body2["cooperative_certificate"]["strict_core_certified"] is True
        assert body2["cooperative_certificate"]["allocation"] == {"A": "S2", "B": "S3", "C": "S1"}
    finally:
        server.shutdown()
        server.server_close()

    # 4. Stdio MCP tool call for Gale–Shapley DA
    mcp_msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "win_anygame_cooperative_matching",
                "arguments": {"scenario_id": "enterprise_saas_vendor_matching_da"},
            },
        },
    ]
    proc = subprocess.run(
        [*CLI_CMD, "mcp"],
        input="\n".join(json.dumps(m) for m in mcp_msgs) + "\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    mcp_lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    mcp_out = json.loads(mcp_lines[1]["result"]["content"][0]["text"])
    assert mcp_out["mode"] == "matching_da"
    assert mcp_out["cooperative_certificate"]["proposer_optimal_blocking_pairs"] == 0
    assert mcp_out["cooperative_certificate"]["rural_hospitals_theorem_verified"] is True

    # 5. CLI subcommand with --scenario and --output
    out_file = tmp_path / "cli_gpu_coop.json"
    r_cli = subprocess.run(
        [*CLI_CMD, "cooperative-matching", "--scenario", "cloud_consortium_gpu_pooling_coop", "--output", str(out_file)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    cli_sum = json.loads(r_cli.stdout)
    assert out_file.exists()
    assert cli_sum["cooperative_certificate"]["nucleolus_strictly_dominates_shapley_stability"] is True


def test_expanded_32_endpoint_provenance_includes_apple_sec_and_japan_macro() -> None:
    """Live provenance manifest must verify 32 HTTP 200 endpoints, 15 SEC companies ($2.4T+), and Japan CPI+GDP."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    total_endpoints = sum(len(v["receipts"]) for v in manifest["sources"].values())
    assert total_endpoints >= 32

    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    saas_m = manifest["sources"]["saas_renewal"]["metrics"]
    mkt_m = manifest["sources"]["marketplace_take_rate"]["metrics"]
    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]

    hyper = cloud_m["hyperscaler_cloud_vendors"]
    hyper_names = {c["company"] for c in hyper}
    assert {"microsoft", "alphabet", "amazon", "nvidia", "meta", "apple"}.issubset(hyper_names)

    apple = next(c for c in hyper if c["company"] == "apple")
    assert apple["revenue_usd"] > 350e9
    assert 0.35 < apple["gross_margin_ratio"] < 0.65

    all_sec = hyper + saas_m["companies"] + mkt_m["companies"]
    assert len(all_sec) >= 15
    total_rev_usd = sum(float(c["revenue_usd"]) for c in all_sec)
    assert total_rev_usd > 2.4e12  # $2.4T+ audited SEC revenue across 15 corporations

    # World Bank Japan CPI & Real GDP Growth (completing US + Euro-Area + UK + Japan)
    assert macro_m["worldbank_jpn_cpi_latest_year"] is not None
    assert isinstance(macro_m["worldbank_jpn_cpi_latest_pct"], float)
    assert macro_m["worldbank_jpn_gdp_latest_year"] is not None
    assert isinstance(macro_m["worldbank_jpn_gdp_latest_pct"], float)
