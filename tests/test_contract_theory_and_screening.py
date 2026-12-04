"""Generation 16 Tests: Principal-Agent Contract Theory, Moral Hazard (Grossman-Hart LP & DRTC 2019),
Multi-Agent Team Moral Hazard (Holmström 1982 Budget-Breaking Impossibility), Adverse Selection
Non-Linear Screening (Mussa-Rosen + Myerson PAVA Ironing + Direct Global IC/IR Convex QP),
Hostile Validation, HTTP/MCP/CLI Protocol & Expanded 48-Endpoint / 23-SEC ($3.03T+) + SGP Provenance.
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

from win_anygame.api.server import EmperorShellServer, handle_contract_theory_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.contract_markets import (
    build_cloud_sla_moral_hazard_contract,
    build_drtc_linear_vs_optimal_contract_canonical,
    build_enterprise_ai_saas_tiered_screening_menu,
    build_holmstrom_team_moral_hazard_budget_breaking,
    build_mussa_rosen_irregular_ironed_screening_canonical,
)
from win_anygame.solvers.contract_theory import (
    ContractTheoryValidationError,
    MoralHazardContractSpec,
    ScreeningMenuSpec,
    TeamMoralHazardSpec,
    solve_moral_hazard_contract,
    solve_nonlinear_screening_menu,
    solve_team_moral_hazard,
)

ROOT = Path(__file__).resolve().parents[1]
CLI_CMD = [sys.executable, "-m", "win_anygame.cli"]


def test_canonical_moral_hazard_strict_4tier_hierarchy_and_drtc_bound() -> None:
    """Certify strict 4-way separation First-Best > General > Monotone > Linear on Diligent_Craft & DRTC bound."""
    spec = build_drtc_linear_vs_optimal_contract_canonical()
    rep = solve_moral_hazard_contract(spec)

    assert rep.certified is True
    assert rep.hierarchy_verified is True
    assert rep.drtc_bound_verified is True
    assert rep.first_best_action == "Diligent_Craft"
    assert abs(rep.first_best_welfare - 7.22) < 1e-12

    # Strict 4-way profit separation on the exact same effort action!
    assert rep.optimal_general_contract.implemented_action == "Diligent_Craft"
    assert rep.optimal_monotone_contract.implemented_action == "Diligent_Craft"
    assert rep.optimal_linear_contract.implemented_action == "Diligent_Craft"
    assert rep.first_best_welfare > rep.optimal_general_contract.principal_profit + 0.3
    assert rep.optimal_general_contract.principal_profit > rep.optimal_monotone_contract.principal_profit + 0.3
    assert rep.optimal_monotone_contract.principal_profit > rep.optimal_linear_contract.principal_profit + 0.3

    # Holmström (1979) likelihood ratio pays strictly on Target_Precision (0 on Windfall_Lucky)
    assert rep.optimal_general_contract.transfers["Target_Precision"] > 2.5
    assert rep.optimal_general_contract.transfers["Windfall_Lucky"] < 1e-12
    assert rep.optimal_general_contract.lp_primal_dual_gap < 1e-12
    assert rep.optimal_general_contract.agent_ic_regret < 1e-12
    assert rep.opt_to_linear_ratio <= 3.0 + 1e-9


def test_live_cloud_sla_moral_hazard_contract_and_accenture_micron_calibration() -> None:
    """Live-calibrated 4x4 Cloud SLA contract certifies >+20% lift over Linear & exact LP duality."""
    spec = build_cloud_sla_moral_hazard_contract()
    rep = solve_moral_hazard_contract(spec)

    assert rep.certified is True
    assert rep.hierarchy_verified is True
    assert rep.drtc_bound_verified is True
    assert rep.nonlinear_lift_vs_linear_pct > 20.0
    assert rep.optimal_general_contract.lp_primal_dual_gap < 1e-12
    assert rep.optimal_general_contract.agent_ic_regret < 1e-12
    assert rep.optimal_linear_contract.linear_share_alpha is not None
    assert 0.0 < rep.optimal_linear_contract.linear_share_alpha < 1.0
    cal = spec.metadata["calibration_sources"]
    assert 0.25 < float(cal["accenture_gm"]) < 0.50
    assert 0.50 < float(cal["micron_gm"]) < 0.95


def test_holmstrom_1982_team_moral_hazard_budget_breaking_impossibility() -> None:
    """Certify Holmström (1982) Budget-Breaking Impossibility & exact 2-agent core team Nash contract."""
    spec = build_holmstrom_team_moral_hazard_budget_breaking()
    rep = solve_team_moral_hazard(spec)

    assert rep.certified is True
    assert len(rep.first_best_working_agents) == 3
    assert abs(rep.first_best_social_welfare - 3.2) < 1e-12
    assert rep.first_best_min_nash_bonus_sum is not None
    assert abs(rep.first_best_min_nash_bonus_sum - 165.0 / 7.0) < 1e-12
    # Sum of minimum Nash bonuses (23.57) > R (10.0) => Holmström Budget-Breaking Impossibility!
    assert rep.holmstrom_budget_balance_impossible_for_fb is True

    # Optimal Principal contract implements a 2-agent core team with exact bonus 4.0 each
    assert len(rep.optimal_principal_working_agents) == 2
    assert abs(rep.optimal_principal_total_bonus_on_success - 8.0) < 1e-12
    assert abs(rep.optimal_principal_profit - 1.4) < 1e-12
    assert rep.max_agent_nash_deviation_gain == 0.0


def test_canonical_mussa_rosen_irregular_pava_ironing_and_direct_qp_certification() -> None:
    """Verify PAVA Myerson Ironing bunching, 4 Nobel Adverse-Selection theorems & direct 4x4 QP agreement."""
    spec = build_mussa_rosen_irregular_ironed_screening_canonical()
    rep = solve_nonlinear_screening_menu(spec)

    assert rep.certified is True
    assert rep.ironing_was_active is True
    # Raw virtual valuation is non-monotone (Standard=3.6 > Pro=-0.5); PAVA pools them at 35/12 = 2.916667
    assert rep.raw_virtual_valuations["Standard"] > rep.raw_virtual_valuations["Pro"]
    assert abs(rep.ironed_virtual_valuations["Standard"] - 35.0 / 12.0) < 1e-12
    assert abs(rep.ironed_virtual_valuations["Pro"] - 35.0 / 12.0) < 1e-12
    assert abs(rep.second_best_quantities["Standard"] - rep.second_best_quantities["Pro"]) < 1e-12

    # Four foundational Adverse-Selection theorems
    assert rep.no_distortion_at_top_verified is True and rep.no_distortion_at_top_err == 0.0
    assert rep.downward_distortion_below_top_verified is True and rep.strict_downward_distortion_below_top is True
    assert rep.zero_rent_at_bottom_verified is True and rep.zero_rent_at_bottom_err == 0.0
    assert rep.max_global_ic_regret < 1e-12
    assert rep.max_ir_violation == 0.0

    # Independent direct 4x4 global IC/IR Convex QP agrees to machine precision!
    assert rep.independent_qp_quantity_diff < 1e-9
    assert rep.independent_qp_profit_diff < 1e-11
    assert rep.menu_lift_vs_posted_price_pct > 20.0


def test_live_5tier_enterprise_ai_saas_screening_menu_and_qp_verification() -> None:
    """Live 5-tier AI SaaS menu certifies exact screening theorems, QP match & >+15% lift over posted price."""
    spec = build_enterprise_ai_saas_tiered_screening_menu()
    rep = solve_nonlinear_screening_menu(spec)

    assert rep.certified is True
    assert rep.no_distortion_at_top_verified is True
    assert rep.strict_downward_distortion_below_top is True
    assert rep.zero_rent_at_bottom_verified is True
    assert rep.max_global_ic_regret < 1e-12
    assert rep.max_ir_violation == 0.0
    assert rep.independent_qp_quantity_diff < 1e-9
    assert rep.independent_qp_profit_diff < 1e-10
    assert rep.second_best_information_rents["Global_Hyperscale"] > rep.second_best_information_rents["Enterprise"] > 0.0
    assert rep.menu_lift_vs_posted_price_pct > 15.0


def test_hostile_red_team_contract_theory_and_screening_validation() -> None:
    """Hostile or malformed moral-hazard, team, and screening specs must fail cleanly."""
    # Distributions not summing to 1
    with pytest.raises(ContractTheoryValidationError, match="sum to 1.0"):
        MoralHazardContractSpec(
            name="bad_dist",
            actions=("A", "B"),
            costs=np.array([0.0, 1.0]),
            outcomes=("O1", "O2"),
            rewards=np.array([0.0, 5.0]),
            distributions=np.array([[0.5, 0.2], [0.2, 0.8]]),
        )

    # Non-monotone team success probabilities
    with pytest.raises(ContractTheoryValidationError, match="monotonicity"):
        TeamMoralHazardSpec(
            name="non_monotone_team",
            agents=("A", "B"),
            effort_costs=np.array([1.0, 1.0]),
            project_reward=10.0,
            success_probs={0: 0.5, 1: 0.3, 2: 0.6, 3: 0.9},
        )

    # Non-increasing buyer types & non-positive quadratic cost
    with pytest.raises(ContractTheoryValidationError, match="strictly increasing"):
        ScreeningMenuSpec(
            name="unsorted_types",
            type_names=("Low", "High"),
            thetas=np.array([5.0, 5.0]),
            prior=np.array([0.5, 0.5]),
            cost_quadratic=1.0,
        )
    with pytest.raises(ContractTheoryValidationError, match="strictly positive"):
        ScreeningMenuSpec(
            name="zero_kappa",
            type_names=("Low", "High"),
            thetas=np.array([2.0, 6.0]),
            prior=np.array([0.5, 0.5]),
            cost_quadratic=0.0,
        )

    # Invalid API scenario / mode
    with pytest.raises(ValueError):
        handle_contract_theory_request({"scenario_id": "nonexistent_contract"})
    with pytest.raises(ValueError):
        handle_contract_theory_request({"contract_spec": {"mode": "invalid_mode"}})


def test_http_mcp_cli_contract_theory_and_declarative_roundtrip(tmp_path: Path) -> None:
    """Verify HTTP POST /v3/game/contract-theory (builtin + declarative), GET /v3/schema, MCP & CLI receipt."""
    server = EmperorShellServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v3/schema", timeout=10) as resp:
            schema = json.loads(resp.read().decode("utf-8"))
        assert "POST /v3/game/contract-theory" in schema["endpoints"]

        # 1. Builtin Moral Hazard over HTTP
        req1 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/contract-theory",
            data=json.dumps({"scenario_id": "drtc_linear_vs_optimal_contract_canonical"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=15) as resp:
            body1 = json.loads(resp.read().decode("utf-8"))
        assert body1["mode"] == "moral_hazard"
        assert body1["contract_certificate"]["certified"] is True
        assert len(body1["response_sha256"]) == 64

        # 2. Declarative Team Moral Hazard over HTTP
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/contract-theory",
            data=json.dumps({
                "contract_spec": {
                    "mode": "team_moral_hazard",
                    "name": "custom_2agent_team",
                    "agents": ["DevA", "DevB"],
                    "effort_costs": [1.5, 1.5],
                    "project_reward": 10.0,
                    "success_probs": {"": 0.1, "DevA": 0.4, "DevB": 0.4, "DevA,DevB": 0.9},
                }
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=15) as resp:
            body2 = json.loads(resp.read().decode("utf-8"))
        assert body2["mode"] == "team_moral_hazard"
        assert body2["contract_certificate"]["certified"] is True
        assert body2["contract_certificate"]["max_agent_nash_deviation_gain"] == 0.0

        # 3. Declarative Non-Linear Screening over HTTP
        req3 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/contract-theory",
            data=json.dumps({
                "contract_spec": {
                    "mode": "nonlinear_screening",
                    "name": "custom_2tier_screening",
                    "type_names": ["Basic", "Premium"],
                    "thetas": [4.0, 10.0],
                    "prior": [0.5, 0.5],
                    "cost_quadratic": 1.0,
                }
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3, timeout=15) as resp:
            body3 = json.loads(resp.read().decode("utf-8"))
        assert body3["mode"] == "nonlinear_screening"
        assert body3["contract_certificate"]["certified"] is True
        assert body3["contract_certificate"]["no_distortion_at_top_verified"] is True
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
                "name": "win_anygame_contract_theory",
                "arguments": {"scenario_id": "mussa_rosen_irregular_ironed_screening_canonical"},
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
    assert mcp_res["contract_certificate"]["certified"] is True
    assert mcp_res["contract_certificate"]["ironing_was_active"] is True

    # 5. CLI subcommand + zero-trust SHA-256 receipt verification
    out_file = tmp_path / "gen16_cli_receipt.json"
    subprocess.run(
        [*CLI_CMD, "contract-theory", "--scenario", "enterprise_ai_saas_tiered_screening_menu", "--output", str(out_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    ver_proc = subprocess.run([*CLI_CMD, "verify-receipt", str(out_file)], capture_output=True, text=True, check=True)
    assert json.loads(ver_proc.stdout)["verified"] is True


def test_live_48_endpoint_provenance_23_sec_3trillion_micron_accenture_and_sgp() -> None:
    """Verify expanded 48-endpoint live provenance: 23 SEC firms (>$3.00T, incl. Micron & Accenture) + World Bank SGP."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    total_endpoints = sum(len(v["receipts"]) for v in manifest["sources"].values())
    assert total_endpoints >= 48

    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    saas_m = manifest["sources"]["saas_renewal"]["metrics"]
    mkt_m = manifest["sources"]["marketplace_take_rate"]["metrics"]
    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]

    all_sec = (
        cloud_m["hyperscaler_cloud_vendors"]
        + saas_m["companies"]
        + mkt_m["companies"]
    )
    assert len(all_sec) == 23
    total_rev_usd = sum(float(c["revenue_usd"]) for c in all_sec)
    assert total_rev_usd > 3.00e12  # > $3.00 TRILLION audited FY-aligned annual revenue!!

    by_co = {c["company"]: c for c in cloud_m["hyperscaler_cloud_vendors"]}
    assert "micron" in by_co and "accenture" in by_co
    assert by_co["micron"]["revenue_usd"] > 100e9 and 0.50 < by_co["micron"]["gross_margin_ratio"] < 0.95
    assert by_co["accenture"]["revenue_usd"] > 65e9 and 0.25 < by_co["accenture"]["gross_margin_ratio"] < 0.50

    # World Bank Singapore (SGP) completing 8-economy global macro octet
    assert macro_m["worldbank_sgp_cpi_latest_year"] is not None
    assert -2.0 < float(macro_m["worldbank_sgp_cpi_latest_pct"]) < 15.0
    assert macro_m["worldbank_sgp_gdp_latest_year"] is not None
    assert -10.0 < float(macro_m["worldbank_sgp_gdp_latest_pct"]) < 15.0
