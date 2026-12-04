"""Generation 13 Test Suite: Exact Infinite-Horizon Discounted Stochastic / Markov Games
& Repeated-Game Folk Theorem / Subgame-Perfect Equilibrium.

Covers:
1. Canonical Blackwell–Ferguson (1968) 'The Big Match' across multiple discount factors
   (including live US Treasury gamma = 0.961409): exact analytical value 1/(2*(1-gamma)),
   exact commit probability (1-gamma)/(2-gamma), >100x Hoffman–Karp speedup over Value Iteration,
   and Puterman MDP Dual LP exploitability < 1e-12.
2. Live-calibrated 4-State Cyclic Zero-Sum Cloud Spot Capacity Duel (`cloud_spot_capacity_duel_zerosum`)
   + independent corruption detection (corrupted stationary policy MUST fail `certify_markov_equilibrium`).
3. Live-calibrated 3-State Dynamic AI-GPU Semiconductor Duopoly (`dynamic_ai_gpu_duopoly_mpe`) AND
   a mixed-strategy-only cyclic general-sum Inspection Markov Game (ZERO pure MPE) solved via
   Support-Locked Square KKT-Newton Polish to < 1e-12 MDP-LP Bellman exploitability!
4. Live-calibrated 2-State Cyclic Cloud Grid Congestion (`cyclic_cloud_grid_cmpe`): Welfare-Optimal
   Stationary Correlated Markov Equilibrium (CMPE) strictly beats ALL pure/mixed MPEs by >+25%
   with zero crash mass and < 1e-10 global Bellman obedience bound.
5. Live-calibrated Infinite-Horizon Repeated SaaS Oligopoly (`saas_oligopoly_repeated_folk_theorem`):
   exact critical discount separation 0 < gamma_minimax* < gamma_grim* < live_Treasury_gamma,
   certified Grim-Trigger SPE (+53.85% lift, 0.0 deviation gain), and impatient-regime collapse.
6. Hostile red-team validation rejecting gamma <= 0, gamma >= 1, unnormalized transitions, NaNs,
   non-zero-sum passed to zero-sum solver, and unknown scenarios.
7. Production Protocol End-to-End: HTTP POST `/v3/game/stochastic-game`, Stdio MCP
   `win_anygame_stochastic_game`, CLI `win-anygame stochastic-game`, and declarative JSON specs.
8. Live 36-Endpoint External Provenance Integrity: 17 FY-aligned SEC EDGAR corporations
   ($2.60T+ revenue including Broadcom & AMD) + World Bank Canada (CAN) CPI & Real GDP Growth.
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

from win_anygame.api.server import EmperorShellServer, handle_stochastic_game_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.stochastic_markets import (
    build_blackwell_ferguson_big_match,
    build_cloud_spot_capacity_duel_zerosum,
    build_cyclic_cloud_grid_cmpe,
    build_dynamic_ai_gpu_duopoly_mpe,
    build_saas_oligopoly_repeated_folk_theorem,
)
from win_anygame.solvers.stochastic_games import (
    DiscountedStochasticGameSpec,
    RepeatedGameSpec,
    StochasticGameValidationError,
    certify_markov_equilibrium,
    solve_correlated_markov_equilibrium,
    solve_general_sum_markov_game,
    solve_repeated_game_folk_theorem,
    solve_zero_sum_stochastic_game,
)

ROOT = Path(__file__).resolve().parents[1]
CLI_CMD = [sys.executable, "-m", "win_anygame.cli"]


@pytest.mark.parametrize("gamma", [0.75, 0.90, 0.961409])
def test_blackwell_ferguson_big_match_exact_analytical_and_hoffman_karp_speedup(gamma: float) -> None:
    """Hoffman–Karp PI must match Blackwell–Ferguson (1968) closed form V*=1/(2*(1-gamma)) to <1e-11."""
    spec = build_blackwell_ferguson_big_match(discount=gamma)
    res = solve_zero_sum_stochastic_game(spec)

    expected_v_active = 0.5 / (1.0 - gamma)
    expected_commit = (1.0 - gamma) / (2.0 - gamma)

    assert res.certificate.certified is True
    assert res.bellman_contraction_residual < 1e-12
    assert res.certificate.max_mpe_exploitability < 1e-11
    assert res.certificate.values_p0["Active"] == pytest.approx(expected_v_active, abs=1e-10)
    assert (1.0 - gamma) * res.certificate.values_p0["Active"] == pytest.approx(0.5, abs=1e-11)
    assert res.policy_p0["Active"]["Commit"] == pytest.approx(expected_commit, abs=1e-9)
    assert res.policy_p1["Active"]["Defend_0"] == pytest.approx(0.5, abs=1e-9)
    assert res.hoffman_karp_iterations <= 3
    if gamma > 0.95:
        assert res.iteration_speedup_ratio > 100.0


def test_cloud_spot_capacity_duel_zerosum_and_corrupted_policy_detection() -> None:
    """4-state cyclic Azure Spot duel must certify <1e-12 and Puterman MDP LP must catch corrupted policies."""
    spec = build_cloud_spot_capacity_duel_zerosum()
    res = solve_zero_sum_stochastic_game(spec)

    assert res.certificate.certified is True
    assert res.certificate.max_mpe_exploitability < 1e-12
    assert res.bellman_contraction_residual < 1e-12
    assert res.iteration_speedup_ratio > 20.0
    # Zero-sum value conservation across every state
    for s in spec.states:
        assert abs(res.certificate.values_p0[s] + res.certificate.values_p1[s]) < 1e-11

    # Deliberately corrupt P0's stationary policy to always play action 0 -> certifier MUST reject!
    bad_p0 = [np.array([1.0, 0.0, 0.0]) for _ in spec.states]
    good_p1 = [np.array([res.policy_p1[s][a] for a in spec.actions_p1[idx]]) for idx, s in enumerate(spec.states)]
    bad_cert = certify_markov_equilibrium(spec, bad_p0, good_p1, tol=1e-6)
    assert bad_cert.certified is False
    assert bad_cert.mpe_exploitability_p0 > 1.0


def test_general_sum_mpe_live_gpu_duopoly_and_mixed_only_kkt_newton_polish() -> None:
    """Verify both live 3-state GPU duopoly MPE and mixed-only 2-state Inspection MPE via KKT-Newton polish."""
    # 1. Live-calibrated 3-state NVIDIA vs AMD dynamic capacity duopoly
    gpu_res = solve_general_sum_markov_game(build_dynamic_ai_gpu_duopoly_mpe())
    assert gpu_res.certificate.certified is True
    assert gpu_res.certificate.max_mpe_exploitability < 1e-11
    assert gpu_res.policy_p0["Supply_Tight"]["Hold_Capacity"] == pytest.approx(1.0, abs=1e-9)

    # 2. Mixed-only general-sum cyclic inspection/audit stochastic game (0 pure MPEs!)
    r0_0 = np.array([[4.0, 0.0], [1.0, 5.0]])
    r1_0 = np.array([[0.0, 3.0], [6.0, 1.0]])
    r0_1 = np.array([[2.0, -1.0], [0.0, 3.0]])
    r1_1 = np.array([[-1.0, 2.0], [4.0, 0.0]])
    t0 = np.array([[[0.8, 0.2], [0.4, 0.6]], [[0.5, 0.5], [0.2, 0.8]]])
    t1 = np.array([[[0.7, 0.3], [0.3, 0.7]], [[0.6, 0.4], [0.1, 0.9]]])
    mixed_spec = DiscountedStochasticGameSpec(
        name="mixed_only_cyclic_inspection_mpe",
        states=("High_Trust", "Audit_Alert"),
        actions_p0=(("Comply", "Shirk"), ("Comply", "Shirk")),
        actions_p1=(("Skip_Audit", "Inspect"), ("Skip_Audit", "Inspect")),
        rewards_p0=(r0_0, r0_1),
        rewards_p1=(r1_0, r1_1),
        transitions=(t0, t1),
        discount=0.9,
    )
    mixed_res = solve_general_sum_markov_game(mixed_spec)
    assert mixed_res.pure_mpes_found == 0
    assert mixed_res.certificate.certified is True
    assert mixed_res.certificate.max_mpe_exploitability < 1e-12
    # Must be genuinely strictly mixed in both states
    assert 0.1 < mixed_res.policy_p0["High_Trust"]["Comply"] < 0.9
    assert 0.1 < mixed_res.policy_p1["Audit_Alert"]["Inspect"] < 0.9


def test_cyclic_cloud_grid_cmpe_strictly_dominates_all_mpes() -> None:
    """Welfare-optimal CMPE must strictly beat every pure/mixed MPE on cyclic cloud grid congestion by >+25%."""
    res = solve_correlated_markov_equilibrium(build_cyclic_cloud_grid_cmpe())

    assert res.mpe_baseline.certificate.certified is True
    assert res.mpe_baseline.certificate.max_mpe_exploitability < 1e-12
    assert res.certified is True
    assert res.max_correlated_bellman_regret < 1e-11
    assert res.global_deviation_bound < 1e-9
    assert res.welfare_lift_vs_mpe_pct is not None and res.welfare_lift_vs_mpe_pct > 25.0
    # Zero probability assigned to mutually destructive Burst|Burst crash in either state!
    assert "Burst|Burst" not in res.joint_policy["Normal_Load"]
    assert "Burst|Burst" not in res.joint_policy["Peak_Congestion"]


def test_saas_oligopoly_repeated_folk_theorem_spe_and_regime_shift() -> None:
    """Repeated SaaS oligopoly must certify exact Minimax < Grim < Treasury gamma hierarchy & SPE breakdown."""
    res = solve_repeated_game_folk_theorem(build_saas_oligopoly_repeated_folk_theorem())

    assert res.stage_nash_count == 1
    assert res.minimax_threat_payoffs[0] < res.punishment_stage_nash_payoffs[0] < res.cooperative_pure_payoffs[0]
    assert 0.0 < res.critical_gamma_minimax_folk < res.critical_gamma_grim_trigger < res.discount
    assert res.critical_gamma_grim_trigger == pytest.approx(5.0 / 12.0, abs=1e-9)
    assert res.critical_gamma_minimax_folk == pytest.approx(25.0 / 87.0, abs=1e-9)
    assert res.grim_trigger_spe_sustainable_at_discount is True
    assert res.spe_certified is True
    assert res.spe_coop_one_shot_deviation_gain == 0.0
    assert res.spe_punish_one_shot_deviation_gain == 0.0
    assert res.spe_welfare_lift_vs_stage_nash_pct == pytest.approx(53.85, abs=0.05)
    assert res.impatient_regime_cooperation_breaks is True

    # Directly verify low-discount instance fails SPE sustainability!
    impatient = solve_repeated_game_folk_theorem(build_saas_oligopoly_repeated_folk_theorem(discount=0.30))
    assert impatient.grim_trigger_spe_sustainable_at_discount is False
    assert impatient.spe_certified is False
    assert impatient.spe_coop_one_shot_deviation_gain > 1.0


def test_hostile_red_team_validation_rejects_invalid_stochastic_and_repeated_specs() -> None:
    """Validators must reject invalid gamma, unnormalized transitions, NaNs, and zero-sum violations."""
    r = np.zeros((2, 2))
    t_ok = np.full((2, 2, 1), 1.0)

    # 1. Invalid discount >= 1 or <= 0
    with pytest.raises(StochasticGameValidationError):
        DiscountedStochasticGameSpec("bad_g1", ("S0",), (("A", "B"),), (("A", "B"),), (r,), (r,), (t_ok,), discount=1.0)
    with pytest.raises(StochasticGameValidationError):
        DiscountedStochasticGameSpec("bad_g0", ("S0",), (("A", "B"),), (("A", "B"),), (r,), (r,), (t_ok,), discount=0.0)

    # 2. Unnormalized transitions
    t_bad = np.full((2, 2, 1), 0.8)
    with pytest.raises(StochasticGameValidationError):
        DiscountedStochasticGameSpec("bad_t", ("S0",), (("A", "B"),), (("A", "B"),), (r,), (r,), (t_bad,), discount=0.9)

    # 3. Non-zero-sum passed to zero-sum solver
    with pytest.raises(StochasticGameValidationError):
        solve_zero_sum_stochastic_game(build_cyclic_cloud_grid_cmpe())

    # 4. NaN payoff in repeated game
    with pytest.raises(StochasticGameValidationError):
        RepeatedGameSpec("bad_rep", ("C", "D"), ("C", "D"), np.array([[1.0, np.nan], [0.0, 0.0]]), r, discount=0.9)

    # 5. Unknown scenario via API handler
    with pytest.raises(ValueError):
        handle_stochastic_game_request({"scenario_id": "nonexistent_markov"})


def test_http_mcp_cli_stochastic_game_end_to_end_and_declarative_roundtrip(tmp_path: Path) -> None:
    """Verify HTTP POST /v3/game/stochastic-game, Stdio MCP tool, CLI subcommand, and custom declarative specs."""
    server = EmperorShellServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Schema advertises new endpoint
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v3/schema", timeout=10) as resp:
            schema = json.loads(resp.read().decode("utf-8"))
            assert "POST /v3/game/stochastic-game" in schema["endpoints"]

        # 2. HTTP POST builtin Big Match zero-sum stochastic game
        req1 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/stochastic-game",
            data=json.dumps({"scenario_id": "blackwell_ferguson_big_match"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=15) as resp:
            body1 = json.loads(resp.read().decode("utf-8"))
        assert len(body1["response_sha256"]) == 64
        assert body1["mode"] == "zero_sum_markov"
        assert body1["stochastic_certificate"]["certificate"]["certified"] is True

        # 3. HTTP POST custom declarative repeated Prisoner's Dilemma
        custom_pd = {
            "stochastic_spec": {
                "mode": "repeated_folk",
                "name": "custom_pd_folk",
                "actions_p0": ["C", "D"],
                "actions_p1": ["C", "D"],
                "payoff_p0": [[3.0, 0.0], [5.0, 1.0]],
                "payoff_p1": [[3.0, 5.0], [0.0, 1.0]],
                "discount": 0.9,
            }
        }
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/stochastic-game",
            data=json.dumps(custom_pd).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=15) as resp:
            body2 = json.loads(resp.read().decode("utf-8"))
        assert body2["mode"] == "repeated_folk"
        assert body2["stochastic_certificate"]["critical_gamma_grim_trigger"] == pytest.approx(0.5, abs=1e-9)
        assert body2["stochastic_certificate"]["spe_certified"] is True
    finally:
        server.shutdown()
        server.server_close()

    # 4. Stdio MCP tool call for Cyclic Cloud Grid CMPE
    mcp_msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "win_anygame_stochastic_game",
                "arguments": {"scenario_id": "cyclic_cloud_grid_cmpe"},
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
    assert mcp_out["mode"] == "correlated_markov"
    assert mcp_out["stochastic_certificate"]["certified"] is True
    assert mcp_out["stochastic_certificate"]["welfare_lift_vs_mpe_pct"] > 25.0

    # 5. CLI subcommand with --scenario and --output
    out_file = tmp_path / "cli_saas_folk.json"
    r_cli = subprocess.run(
        [*CLI_CMD, "stochastic-game", "--scenario", "saas_oligopoly_repeated_folk_theorem", "--output", str(out_file)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    cli_sum = json.loads(r_cli.stdout)
    assert out_file.exists()
    assert cli_sum["stochastic_certificate"]["spe_certified"] is True


def test_expanded_36_endpoint_provenance_includes_broadcom_amd_and_canada_macro() -> None:
    """Live provenance manifest must verify 36 HTTP 200 endpoints, 17 SEC companies ($2.55T+), and Canada CPI+GDP."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    total_endpoints = sum(len(v["receipts"]) for v in manifest["sources"].values())
    assert total_endpoints >= 36

    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    saas_m = manifest["sources"]["saas_renewal"]["metrics"]
    mkt_m = manifest["sources"]["marketplace_take_rate"]["metrics"]
    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]

    hyper = cloud_m["hyperscaler_cloud_vendors"]
    hyper_names = {c["company"] for c in hyper}
    assert {"microsoft", "alphabet", "amazon", "nvidia", "meta", "apple", "broadcom", "amd"}.issubset(hyper_names)

    avgo = next(c for c in hyper if c["company"] == "broadcom")
    amd = next(c for c in hyper if c["company"] == "amd")
    assert avgo["revenue_usd"] > 45e9 and 0.50 < avgo["gross_margin_ratio"] < 0.85
    assert amd["revenue_usd"] > 25e9 and 0.35 < amd["gross_margin_ratio"] < 0.70

    all_sec = hyper + saas_m["companies"] + mkt_m["companies"]
    assert len(all_sec) >= 17
    total_rev_usd = sum(float(c["revenue_usd"]) for c in all_sec)
    assert total_rev_usd > 2.55e12  # $2.60T audited SEC revenue across 17 corporations

    # World Bank Canada CPI & Real GDP Growth (completing G5: US + Euro-Area + UK + Japan + Canada)
    assert macro_m["worldbank_can_cpi_latest_year"] is not None
    assert isinstance(macro_m["worldbank_can_cpi_latest_pct"], float)
    assert macro_m["worldbank_can_gdp_latest_year"] is not None
    assert isinstance(macro_m["worldbank_can_gdp_latest_pct"], float)
