"""Generation 15 Tests: Exact Algorithmic Bargaining Theory (NBS, KSBS, Rubinstein + Outside Options),
Competitive Fisher Market Equilibrium / Varian CEEI Fair Division, Hostile Validation,
HTTP/MCP/CLI Protocol, and Expanded 44-Endpoint / 21-SEC ($2.83T) + World Bank KOR Provenance.
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
import sys
from pathlib import Path

import numpy as np
import pytest

from win_anygame.api.server import EmperorShellServer, handle_bargaining_markets_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.bargaining_markets import (
    build_enterprise_ai_joint_venture_bargaining,
    build_fisher_market_ceei_equal_incomes_canonical,
    build_multi_tenant_cloud_gpu_fisher_market,
    build_nash_vs_kalai_smorodinsky_asymmetric_frontier,
    build_rubinstein_outside_option_saas_renewal,
)
from win_anygame.solvers.bargaining_and_markets import (
    BargainingMarketValidationError,
    BargainingSpec,
    FisherMarketSpec,
    RubinsteinBargainingSpec,
    solve_bargaining_problem,
    solve_fisher_market_equilibrium,
    solve_rubinstein_bargaining,
)

ROOT = Path(__file__).resolve().parents[1]
CLI_CMD = [sys.executable, "-m", "win_anygame.cli"]


def test_canonical_nbs_vs_ksbs_exact_analytical_and_axioms() -> None:
    """Verify exact closed-form NBS (6.5, 3.25) vs KSBS (65/9, 26/9), Supporting Hyperplane, Affine Covariance & IIA."""
    spec = build_nash_vs_kalai_smorodinsky_asymmetric_frontier()
    rep = solve_bargaining_problem(spec)

    assert rep.certified is True
    assert abs(rep.nash_solution["Firm_Alpha"] - 6.5) < 1e-12
    assert abs(rep.nash_solution["Firm_Beta"] - 3.25) < 1e-12
    assert rep.nash_supporting_hyperplane_gap < 1e-13
    assert rep.nash_affine_covariance_err < 1e-12
    assert rep.nash_iia_tested is True
    assert rep.nash_iia_invariance_err < 1e-12

    assert abs(rep.utopia_point["Firm_Alpha"] - 10.0) < 1e-12
    assert abs(rep.utopia_point["Firm_Beta"] - 4.0) < 1e-12
    assert abs(rep.kalai_smorodinsky_solution["Firm_Alpha"] - 65.0 / 9.0) < 1e-12
    assert abs(rep.kalai_smorodinsky_solution["Firm_Beta"] - 26.0 / 9.0) < 1e-12
    assert abs(rep.ksbs_relative_gain_ratio - 13.0 / 18.0) < 1e-12
    assert rep.ksbs_proportionality_err < 1e-12
    assert rep.ksbs_pareto_gap < 1e-12
    assert rep.nbs_vs_ksbs_l1_distance > 1.0


def test_live_3player_enterprise_ai_joint_venture_bargaining() -> None:
    """Live SEC-calibrated 3-player AI JV bargaining certifies weighted NBS, KSBS, IIA & strict IR."""
    spec = build_enterprise_ai_joint_venture_bargaining()
    rep = solve_bargaining_problem(spec)

    assert rep.certified is True
    assert len(rep.players) == 3
    assert rep.nash_supporting_hyperplane_gap < 1e-12
    assert rep.nash_affine_covariance_err < 1e-10
    assert rep.nash_iia_tested is True
    assert rep.nash_iia_invariance_err < 1e-10
    assert rep.ksbs_proportionality_err < 1e-12
    assert rep.ksbs_pareto_gap < 1e-12
    assert rep.nbs_vs_ksbs_l1_distance > 0.5
    for p in rep.players:
        assert rep.nash_solution[p] > rep.disagreement[p]
        assert rep.kalai_smorodinsky_solution[p] > rep.disagreement[p]
    # Live Intel & Qualcomm SEC margins are present in calibration metadata
    cal = spec.metadata["calibration_sources"]
    assert cal["intel_gm"] is not None and 0.25 < float(cal["intel_gm"]) < 0.60
    assert cal["qualcomm_gm"] is not None and 0.40 < float(cal["qualcomm_gm"]) < 0.75


def test_rubinstein_outside_option_principle_nonbinding_and_binding_and_brw_limit() -> None:
    """Certify Rubinstein (1982) SPE, Binmore-Shaked-Sutton Outside-Option Principle (non-binding & binding), and BRW limit."""
    # A. Live-calibrated non-binding outside options -> split identical to unconstrained Rubinstein!
    live_spec = build_rubinstein_outside_option_saas_renewal()
    live_res = solve_rubinstein_bargaining(live_spec)
    assert live_res.certified is True
    assert live_res.outside_option_p0_binds is False
    assert live_res.outside_option_p1_binds is False
    assert live_res.outside_option_principle_verified is True
    assert abs(live_res.spe_round0_p0_offer_shares[0] - live_res.unconstrained_rubinstein_shares[0]) < 1e-12
    assert live_res.spe_fixed_point_residual < 1e-12
    assert live_res.spe_max_one_shot_deviation_gain == 0.0
    assert live_res.brw_limit_convergence_err < 1e-5

    # B. Binding responder outside option (o_1 > delta_1 * u_1*) -> responder gets exact o_1!
    bind_p1_spec = RubinsteinBargainingSpec(
        name="binding_responder_outside_option",
        surplus=100.0,
        delta_p0=0.90,
        delta_p1=0.80,
        outside_option_p0=10.0,
        outside_option_p1=65.0,
    )
    bind_p1_res = solve_rubinstein_bargaining(bind_p1_spec)
    assert bind_p1_res.certified is True
    assert bind_p1_res.outside_option_p1_binds is True
    assert bind_p1_res.outside_option_principle_verified is True
    assert abs(bind_p1_res.spe_round0_p0_offer_shares[1] - 65.0) < 1e-12
    assert abs(bind_p1_res.spe_round0_p0_offer_shares[0] - 35.0) < 1e-12
    assert bind_p1_res.spe_max_one_shot_deviation_gain == 0.0

    # C. Binding proposer outside option (o_0 > delta_0 * x_0) -> P1 must offer at least o_0 in round 1!
    bind_p0_spec = RubinsteinBargainingSpec(
        name="binding_proposer_outside_option",
        surplus=100.0,
        delta_p0=0.80,
        delta_p1=0.95,
        outside_option_p0=60.0,
        outside_option_p1=5.0,
    )
    bind_p0_res = solve_rubinstein_bargaining(bind_p0_spec)
    assert bind_p0_res.certified is True
    assert bind_p0_res.outside_option_p0_binds is True
    assert bind_p0_res.spe_fixed_point_residual < 1e-12
    assert bind_p0_res.spe_max_one_shot_deviation_gain == 0.0
    assert bind_p0_res.spe_round0_p0_offer_shares[0] > bind_p0_res.unconstrained_rubinstein_shares[0]


def test_canonical_ceei_fisher_market_exact_rational_walrasian_and_fair_division() -> None:
    """Verify coupled 3x3 Varian CEEI exact prices (15/11, 10/11, 8/11), 0.0 Duality Gap, EF, Prop & PO."""
    spec = build_fisher_market_ceei_equal_incomes_canonical()
    rep = solve_fisher_market_equilibrium(spec)

    assert rep.certified is True
    assert rep.is_ceei_equal_incomes is True
    assert abs(rep.equilibrium_prices["GPU_Cluster"] - 15.0 / 11.0) < 1e-12
    assert abs(rep.equilibrium_prices["Storage_Fabric"] - 10.0 / 11.0) < 1e-12
    assert abs(rep.equilibrium_prices["Network_Backbone"] - 8.0 / 11.0) < 1e-12

    assert abs(rep.allocations["Alice"]["GPU_Cluster"] - 4.0 / 15.0) < 1e-12
    assert abs(rep.allocations["Alice"]["Storage_Fabric"] - 7.0 / 10.0) < 1e-12
    assert abs(rep.allocations["Bob"]["GPU_Cluster"] - 11.0 / 15.0) < 1e-12
    assert abs(rep.allocations["Carol"]["Storage_Fabric"] - 3.0 / 10.0) < 1e-12
    assert abs(rep.allocations["Carol"]["Network_Backbone"] - 1.0) < 1e-12

    assert rep.eisenberg_gale_duality_gap < 1e-12
    assert rep.market_clearing_max_err < 1e-12
    assert rep.budget_exhaustion_max_err < 1e-12
    assert rep.max_mbb_utility_regret < 1e-12
    assert rep.pareto_improvement_gap < 1e-12
    assert rep.envy_free_verified is True
    assert rep.max_weighted_envy < 1e-12
    assert rep.proportional_verified is True
    assert abs(rep.min_proportionality_ratio - 1.2) < 1e-12


def test_live_multi_tenant_cloud_gpu_fisher_market_asymmetric_budgets() -> None:
    """Live 4x4 transatlantic Cloud GPU Fisher market certifies exact Walrasian clearing, PO, EF & Proportionality."""
    spec = build_multi_tenant_cloud_gpu_fisher_market()
    rep = solve_fisher_market_equilibrium(spec)

    assert rep.certified is True
    assert rep.is_ceei_equal_incomes is False
    assert all(p > 0.0 for p in rep.equilibrium_prices.values())
    assert rep.eisenberg_gale_duality_gap < 1e-12
    assert rep.market_clearing_max_err < 1e-12
    assert rep.budget_exhaustion_max_err < 1e-12
    assert rep.max_mbb_utility_regret < 1e-11
    assert rep.pareto_improvement_gap < 1e-12
    assert rep.envy_free_verified is True
    assert rep.max_weighted_envy < 1e-12
    assert rep.proportional_verified is True
    assert rep.min_proportionality_ratio > 1.05


def test_hostile_red_team_bargaining_and_fisher_validation() -> None:
    """Hostile/degenerate bargaining, Rubinstein, and Fisher specs must fail cleanly with explicit errors."""
    # No strictly individually rational point (all vertices <= disagreement)
    with pytest.raises(BargainingMarketValidationError, match="strictly individually rational"):
        solve_bargaining_problem(
            BargainingSpec(
                name="infeasible_bargaining",
                players=("A", "B"),
                vertices=np.array([[1.0, 1.0], [2.0, 0.5]]),
                disagreement=np.array([2.0, 1.0]),
            )
        )

    # Non-positive bargaining weights
    with pytest.raises(BargainingMarketValidationError, match="strictly positive"):
        BargainingSpec(
            name="bad_weights",
            players=("A", "B"),
            vertices=np.array([[0.0, 0.0], [1.0, 1.0]]),
            disagreement=np.array([0.0, 0.0]),
            weights=np.array([1.0, 0.0]),
        )

    # Rubinstein invalid discount factor & outside options >= surplus
    with pytest.raises(BargainingMarketValidationError, match="strictly in \\(0, 1\\)"):
        RubinsteinBargainingSpec(name="bad_delta", surplus=10.0, delta_p0=1.0, delta_p1=0.9)
    with pytest.raises(BargainingMarketValidationError, match="strictly less than total surplus"):
        RubinsteinBargainingSpec(
            name="too_large_outside",
            surplus=10.0,
            delta_p0=0.9,
            delta_p1=0.9,
            outside_option_p0=6.0,
            outside_option_p1=5.0,
        )

    # Fisher market zero-valued good & zero budget
    with pytest.raises(BargainingMarketValidationError, match="positively valued"):
        FisherMarketSpec(
            name="unwanted_good",
            buyers=("A", "B"),
            goods=("G1", "G2"),
            budgets=np.array([1.0, 1.0]),
            supplies=np.array([1.0, 1.0]),
            valuations=np.array([[1.0, 0.0], [2.0, 0.0]]),
        )
    with pytest.raises(BargainingMarketValidationError, match="strictly positive"):
        FisherMarketSpec(
            name="zero_budget",
            buyers=("A", "B"),
            goods=("G1", "G2"),
            budgets=np.array([1.0, 0.0]),
            supplies=np.array([1.0, 1.0]),
            valuations=np.array([[1.0, 2.0], [2.0, 1.0]]),
        )

    # Unknown API scenario / mode
    with pytest.raises(ValueError):
        handle_bargaining_markets_request({"scenario_id": "nonexistent_market"})
    with pytest.raises(ValueError):
        handle_bargaining_markets_request({"market_spec": {"mode": "unknown_mode"}})


def test_http_mcp_cli_bargaining_markets_and_declarative_roundtrip(tmp_path: Path) -> None:
    """Verify HTTP POST /v3/game/bargaining-markets (builtin + declarative), GET /v3/schema, MCP tool & CLI receipt."""
    server = EmperorShellServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v3/schema", timeout=10) as resp:
            schema = json.loads(resp.read().decode("utf-8"))
        assert "POST /v3/game/bargaining-markets" in schema["endpoints"]

        # 1. Builtin CEEI scenario over HTTP
        req1 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/bargaining-markets",
            data=json.dumps({"scenario_id": "fisher_market_ceei_equal_incomes_canonical"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=15) as resp:
            body1 = json.loads(resp.read().decode("utf-8"))
        assert body1["mode"] == "fisher_market"
        assert body1["market_certificate"]["certified"] is True
        assert body1["market_certificate"]["envy_free_verified"] is True
        assert len(body1["response_sha256"]) == 64

        # 2. Declarative custom Rubinstein over HTTP
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/bargaining-markets",
            data=json.dumps({
                "market_spec": {
                    "mode": "rubinstein_bargaining",
                    "name": "custom_api_rubinstein",
                    "surplus": 50.0,
                    "delta_p0": 0.92,
                    "delta_p1": 0.88,
                    "outside_option_p0": 10.0,
                    "outside_option_p1": 8.0,
                }
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=15) as resp:
            body2 = json.loads(resp.read().decode("utf-8"))
        assert body2["mode"] == "rubinstein_bargaining"
        assert body2["market_certificate"]["certified"] is True
        assert body2["market_certificate"]["outside_option_principle_verified"] is True

        # 3. Declarative custom Axiomatic Bargaining over HTTP
        req3 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/bargaining-markets",
            data=json.dumps({
                "market_spec": {
                    "mode": "axiomatic_bargaining",
                    "name": "custom_api_nbs",
                    "players": ["Buyer", "Seller"],
                    "vertices": [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [6.0, 6.0]],
                    "disagreement": [0.0, 0.0],
                    "weights": [0.5, 0.5],
                }
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3, timeout=15) as resp:
            body3 = json.loads(resp.read().decode("utf-8"))
        assert body3["mode"] == "axiomatic_bargaining"
        assert body3["market_certificate"]["certified"] is True
        assert abs(body3["market_certificate"]["nash_solution"]["Buyer"] - 6.0) < 1e-10
    finally:
        server.shutdown()
        server.server_close()

    # 4. Stdio MCP tool call
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "win_anygame_bargaining_markets",
                "arguments": {"scenario_id": "nash_vs_kalai_smorodinsky_asymmetric_frontier"},
            },
        },
    ]
    proc = subprocess.run(
        [*CLI_CMD, "mcp"],
        input="\n".join(json.dumps(m) for m in msgs) + "\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    mcp_res = json.loads(lines[1]["result"]["content"][0]["text"])
    assert mcp_res["market_certificate"]["certified"] is True
    assert abs(mcp_res["market_certificate"]["nash_solution"]["Firm_Alpha"] - 6.5) < 1e-10

    # 5. CLI subcommand + zero-trust SHA-256 receipt verification
    out_file = tmp_path / "gen15_cli_receipt.json"
    subprocess.run(
        [*CLI_CMD, "bargaining-markets", "--scenario", "multi_tenant_cloud_gpu_fisher_market", "--output", str(out_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    ver_proc = subprocess.run([*CLI_CMD, "verify-receipt", str(out_file)], capture_output=True, text=True, check=True)
    assert json.loads(ver_proc.stdout)["verified"] is True


def test_live_44_endpoint_provenance_21_sec_intel_qualcomm_and_worldbank_kor() -> None:
    """Verify expanded 44-endpoint live provenance: 21 SEC firms ($2.83T+, incl. Intel & Qualcomm) + World Bank KOR."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    total_endpoints = sum(len(v["receipts"]) for v in manifest["sources"].values())
    assert total_endpoints >= 44

    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    saas_m = manifest["sources"]["saas_renewal"]["metrics"]
    mkt_m = manifest["sources"]["marketplace_take_rate"]["metrics"]
    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]

    all_sec = (
        cloud_m["hyperscaler_cloud_vendors"]
        + saas_m["companies"]
        + mkt_m["companies"]
    )
    assert len(all_sec) >= 21
    total_rev_usd = sum(float(c["revenue_usd"]) for c in all_sec)
    assert total_rev_usd > 2.80e12  # > $2.80 Trillion audited FY-aligned revenue!

    by_co = {c["company"]: c for c in cloud_m["hyperscaler_cloud_vendors"]}
    assert "intel" in by_co and "qualcomm" in by_co
    assert by_co["intel"]["revenue_usd"] > 45e9 and 0.25 < by_co["intel"]["gross_margin_ratio"] < 0.60
    assert by_co["qualcomm"]["revenue_usd"] > 38e9 and 0.40 < by_co["qualcomm"]["gross_margin_ratio"] < 0.75

    # World Bank South Korea (KOR) completing G7-equivalent Macro Septet
    assert macro_m["worldbank_kor_cpi_latest_year"] is not None
    assert -2.0 < float(macro_m["worldbank_kor_cpi_latest_pct"]) < 15.0
    assert macro_m["worldbank_kor_gdp_latest_year"] is not None
    assert -10.0 < float(macro_m["worldbank_kor_gdp_latest_pct"]) < 15.0
