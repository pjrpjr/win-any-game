"""Generation 10 Verification Suite: Exact Bayesian Persuasion & Multi-Receiver Information Design (BCE).

Tests:
1. Canonical Kamenica & Gentzkow (2011) Prosecutor-Judge benchmark across multiple priors:
   verifies exact optimal EV = min(1, 2p), exact supporting hyperplane w = [0, 2], 0.0 primal-dual gap,
   0.0 Bayes-plausibility error, 0.0 obedience regret, and 0.0 tangency error.
2. Live-Calibrated Single-Receiver Enterprise SaaS POC Disclosure (`saas_poc_disclosure`):
   verifies strict persuasion lift > 50% over Full Disclosure + constructive dual concavification proof.
3. Canonical 2-Receiver Information Design (`taneva_two_bidder_anti_coordination`):
   verifies exact analytical 4-way separation No-Disc (8/7) < Full-Disc (29/20) < Public-Nash (7/4) < Private-BCE (25/14),
   plus closed-loop EFG signaling tree certification (`max_efce_gap < 1e-12`).
4. Live-Calibrated 2-Receiver Commercial Information Design (`cloud_gpu_capacity_disclosure_2r` &
   `procurement_rfq_audit_disclosure_2r`): verifies strict 5-tier separation where Private BCE strictly beats
   BOTH Public-Nash AND Public-CE Persuasion, independently verified via compiled EFG trees!
5. Hostile Red-Team Validation & Closed-Loop Corruption Check:
   rejects malformed priors/shapes/modes AND proves that corrupting an optimal BCE signal tensor immediately
   breaks EFG independent obedience certification (`efce_gap > 0.1`).
6. End-to-End Production Protocol Roundtrip: HTTP `POST /v3/game/persuasion`, MCP `win_anygame_persuasion`,
   CLI `win-anygame persuasion`, AND caller-supplied declarative single- and multi-receiver specs.
7. Live 26-Endpoint External Provenance Integrity: verifies >= 13 FY-aligned SEC EDGAR corporations
   (including Microsoft, Alphabet, Amazon, NVIDIA with >$1.7T combined revenue) + World Bank US & Euro-Area GDP.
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

from win_anygame.api.mcp_stdio import dispatch_mcp_message
from win_anygame.api.server import EmperorShellServer, handle_persuasion_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.information_design import (
    build_cloud_gpu_capacity_disclosure_2r,
    build_kg_prosecutor_judge,
    build_procurement_rfq_audit_disclosure_2r,
    build_saas_poc_disclosure,
    build_taneva_two_bidder_anti_coordination,
)
from win_anygame.solvers.persuasion import (
    BayesianPersuasionSpec,
    MultiReceiverPersuasionSpec,
    analyze_multi_receiver_information_design,
    compile_persuasion_to_efg_and_certify,
    solve_bayesian_persuasion_lp,
    solve_multi_receiver_bce_persuasion_lp,
)

ROOT = Path(__file__).resolve().parents[1]
CLI_CMD = [sys.executable, "-m", "win_anygame.cli"]


@pytest.mark.parametrize("p_guilty", [0.20, 0.30, 0.45, 0.65])
def test_kamenica_gentzkow_prosecutor_judge_exact_concavification_proof(p_guilty: float) -> None:
    """Verify exact Kamenica-Gentzkow optimal EV = min(1, 2p) & constructive dual supporting hyperplane."""
    spec = build_kg_prosecutor_judge(p_guilty)
    res = solve_bayesian_persuasion_lp(spec)

    expected_opt = min(1.0, 2.0 * p_guilty)
    expected_no = 0.0 if p_guilty < 0.5 else 1.0
    assert res.certified_optimal_1e4 is True
    assert abs(res.optimal_sender_ev - expected_opt) < 1e-11
    assert abs(res.no_disclosure_ev - expected_no) < 1e-11
    assert abs(res.full_disclosure_ev - p_guilty) < 1e-11
    assert res.primal_dual_gap < 1e-12
    assert res.max_bayes_plausibility_err < 1e-12
    assert res.max_obedience_regret < 1e-12
    assert res.max_dual_feasibility_violation < 1e-12
    assert res.max_posterior_tangency_err < 1e-12
    if p_guilty < 0.5:
        assert abs(float(res.dual_hyperplane_weights[0])) < 1e-11
        assert abs(float(res.dual_hyperplane_weights[1]) - 2.0) < 1e-11


def test_saas_poc_disclosure_live_calibrated_persuasion_lift_and_dual_proof() -> None:
    """Verify live-calibrated 3-state SaaS POC disclosure strictly beats Full & No Disclosure."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    spec = build_saas_poc_disclosure(manifest)
    res = solve_bayesian_persuasion_lp(spec)

    assert res.certified_optimal_1e4 is True
    assert res.primal_dual_gap < 1e-11
    assert res.max_obedience_regret < 1e-11
    assert res.max_dual_feasibility_violation < 1e-11
    assert res.max_posterior_tangency_err < 1e-11
    assert res.optimal_sender_ev > res.full_disclosure_ev + 1.0
    assert res.optimal_sender_ev > res.no_disclosure_ev + 1.0
    assert (res.lift_over_best_baseline_pct or 0.0) > 50.0


def test_taneva_two_bidder_exact_analytical_four_way_separation_and_efg_cert() -> None:
    """Verify exact 8/7 < 29/20 < 7/4 < 25/14 separation and closed-loop EFG certification."""
    spec = build_taneva_two_bidder_anti_coordination()
    rep = analyze_multi_receiver_information_design(spec, grid_resolution=100)

    assert rep.hierarchy_theorem_verified is True
    assert abs(rep.no_disclosure_nash_ev - 8.0 / 7.0) < 1e-8
    assert abs(rep.full_disclosure_nash_ev - 1.45) < 1e-8
    assert abs(rep.public_persuasion_nash_ev - 1.75) < 1e-8
    assert abs(rep.private_bce_result.optimal_bce_sender_ev - 25.0 / 14.0) < 1e-9
    assert rep.private_bce_result.primal_dual_gap < 1e-12
    assert rep.private_bce_result.max_obedience_regret < 1e-12
    assert rep.private_bce_result.efg_independent_efce_gap < 1e-12
    assert rep.private_bce_result.efg_independent_nash_gap < 1e-12


def test_commercial_multi_receiver_bce_strictly_beats_public_ce_and_certifies_in_efg() -> None:
    """Verify live-calibrated Cloud GPU & Procurement RFQ BCE strictly beats ALL Public Persuasion (even Public-CE!)."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    for builder in (build_cloud_gpu_capacity_disclosure_2r, build_procurement_rfq_audit_disclosure_2r):
        spec = builder(manifest)
        rep = analyze_multi_receiver_information_design(spec, grid_resolution=100)
        assert rep.hierarchy_theorem_verified is True
        assert rep.private_bce_result.certified_bce_1e4 is True
        assert rep.private_bce_result.primal_dual_gap < 1e-11
        assert rep.private_bce_result.max_obedience_regret < 1e-11
        assert rep.private_bce_result.efg_independent_efce_gap < 1e-11
        # Strict separation: Private BCE strictly beats even Public-Signal Correlated Equilibrium!
        assert rep.lift_private_vs_public_ce_abs > 0.1
        assert rep.lift_private_vs_public_nash_abs > 0.1


def test_persuasion_red_team_validation_and_corrupted_signal_efg_detection() -> None:
    """Reject malformed specs and verify closed-loop EFG certifier catches non-obedient signals."""
    with pytest.raises(ValueError, match="sum to 1.0"):
        BayesianPersuasionSpec(
            name="bad_prior",
            states=("s0", "s1"),
            actions=("a0", "a1"),
            prior=np.array([0.4, 0.4]),
            sender_u=np.zeros((2, 2)),
            receiver_u=np.zeros((2, 2)),
        )
    with pytest.raises(ValueError, match="N>=2 receivers"):
        MultiReceiverPersuasionSpec(
            name="bad_n",
            states=("s0", "s1"),
            actions_per_receiver=(("a0", "a1"),),
            prior=np.array([0.5, 0.5]),
            sender_u=np.zeros((2, 2)),
            receiver_u=(np.zeros((2, 2)),),
        )

    # Corrupt Taneva BCE signal: always recommend (enter, enter) even in weak_market -> violates obedience!
    spec = build_taneva_two_bidder_anti_coordination()
    bad_pi = np.zeros((2, 2, 2), dtype=np.float64)
    bad_pi[0, 1, 1] = 1.0  # weak_market -> always (enter, enter)
    bad_pi[1, 1, 1] = 1.0  # strong_market -> always (enter, enter)
    _, bad_cert = compile_persuasion_to_efg_and_certify(spec, bad_pi)
    assert bad_cert.certified_efce_1e4 is False
    assert bad_cert.max_efce_gap > 0.5  # expected payoff -0.75 vs 0.0 -> massive deviation regret!

    # Also test 3-receiver direct BCE LP + EFG closed-loop certification!
    spec_3r = MultiReceiverPersuasionSpec(
        name="three_receiver_congestion_persuasion",
        states=("low", "high"),
        actions_per_receiver=(("wait", "go"), ("wait", "go"), ("wait", "go")),
        prior=np.array([0.5, 0.5]),
        sender_u=np.array(
            [
                [[[0, 1], [1, 2]], [[1, 2], [2, 0]]],
                [[[0, 1], [1, 2]], [[1, 2], [2, 3]]],
            ],
            dtype=np.float64,
        ),
        receiver_u=tuple(
            np.array(
                [
                    [[[0, 0], [0, 0]], [[1, 1], [1, -4]]] if i == 0 else
                    ([[[0, 0], [1, 1]], [[0, 0], [1, -4]]] if i == 1 else
                     [[[0, 1], [0, 1]], [[0, 1], [0, -4]]]),
                    [[[0, 0], [0, 0]], [[2, 2], [2, 1]]] if i == 0 else
                    ([[[0, 0], [2, 2]], [[0, 0], [2, 1]]] if i == 1 else
                     [[[0, 2], [0, 2]], [[0, 2], [0, 1]]]),
                ],
                dtype=np.float64,
            )
            for i in range(3)
        ),
    )
    res_3r = solve_multi_receiver_bce_persuasion_lp(spec_3r, verify_via_efg=True)
    assert res_3r.certified_bce_1e4 is True
    assert res_3r.efg_independent_efce_gap < 1e-12
    assert res_3r.primal_dual_gap < 1e-12


def test_persuasion_http_mcp_cli_and_declarative_spec_roundtrip(tmp_path: Path) -> None:
    """Verify HTTP POST /v3/game/persuasion, MCP win_anygame_persuasion, CLI persuasion, and custom spec."""
    # 1. HTTP POST /v3/game/persuasion with custom declarative single-receiver spec (p=0.25 -> opt=0.50!)
    custom_spec = {
        "mode": "single_receiver",
        "name": "custom_credit_audit_persuasion",
        "states": ["default", "repay"],
        "actions": ["deny", "approve"],
        "prior": [0.75, 0.25],
        "sender_u": [[0.0, 1.0], [0.0, 1.0]],
        "receiver_u": [[1.0, 0.0], [0.0, 1.0]],
    }
    server = EmperorShellServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/persuasion",
            data=json.dumps({"persuasion_spec": custom_spec}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            http_res = json.loads(resp.read().decode("utf-8"))
        cert = http_res["persuasion_certificate"]
        assert cert["certified_optimal_1e4"] is True
        assert abs(cert["optimal_sender_ev"] - 0.5) < 1e-10
        assert cert["primal_dual_gap"] < 1e-12
    finally:
        server.shutdown()
        server.server_close()

    # 2. MCP win_anygame_persuasion on multi-receiver scenario
    mcp_resp = dispatch_mcp_message({
        "jsonrpc": "2.0",
        "id": 101,
        "method": "tools/call",
        "params": {
            "name": "win_anygame_persuasion",
            "arguments": {"scenario_id": "taneva_two_bidder_anti_coordination", "grid_resolution": 60},
        },
    })
    assert mcp_resp is not None and mcp_resp["result"]["isError"] is False
    mcp_data = json.loads(mcp_resp["result"]["content"][0]["text"])
    assert mcp_data["information_design_report"]["hierarchy_theorem_verified"] is True
    assert abs(mcp_data["persuasion_certificate"]["optimal_bce_sender_ev"] - 25.0 / 14.0) < 1e-7

    # 3. CLI win-anygame persuasion
    out_file = tmp_path / "persuasion_out.json"
    proc = subprocess.run(
        [*CLI_CMD, "persuasion", "--scenario", "saas_poc_disclosure", "--output", str(out_file)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    cli_summary = json.loads(proc.stdout)
    assert cli_summary["persuasion_certificate"]["certified_optimal_1e4"] is True
    assert out_file.exists()

    with pytest.raises(ValueError):
        handle_persuasion_request({"scenario_id": "nonexistent_scenario"})


def test_gen10_live_thirteen_company_sec_xbrl_and_worldbank_gdp_provenance() -> None:
    """Verify live 26-endpoint provenance: >=13 FY-aligned SEC companies (>$1.7T rev) + US & Euro-Area GDP."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    total_endpoints = sum(len(v["receipts"]) for v in manifest["sources"].values())
    assert total_endpoints >= 26

    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    hyperscalers = {c["company"]: c for c in cloud_m["hyperscaler_cloud_vendors"]}
    assert {"microsoft", "alphabet", "amazon", "nvidia"} <= set(hyperscalers.keys())
    for name in ("microsoft", "alphabet", "amazon", "nvidia"):
        c = hyperscalers[name]
        assert c["revenue_usd"] > 1e11, f"{name} revenue too low"
        assert 0.40 < c["gross_margin_ratio"] < 0.90, f"{name} GM out of range"
        assert c["fiscal_end"] >= "2025-12-31", f"{name} fiscal_end stale: {c['fiscal_end']}"

    saas_cos = manifest["sources"]["saas_renewal"]["metrics"]["companies"]
    mkt_cos = manifest["sources"]["marketplace_take_rate"]["metrics"]["companies"]
    all_sec = list(hyperscalers.values()) + saas_cos + mkt_cos
    assert len(all_sec) >= 13
    total_rev_b = sum(float(c["revenue_usd"]) for c in all_sec) / 1e9
    assert total_rev_b > 1700.0  # > $1.7 Trillion combined FY-aligned SEC 10-K revenue!

    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]
    assert -10.0 < float(macro_m["worldbank_us_gdp_latest_pct"]) < 15.0
    assert -10.0 < float(macro_m["worldbank_emu_gdp_latest_pct"]) < 15.0
    assert len(macro_m["worldbank_us_gdp_series"]) >= 3
    assert len(macro_m["worldbank_emu_gdp_series"]) >= 3
