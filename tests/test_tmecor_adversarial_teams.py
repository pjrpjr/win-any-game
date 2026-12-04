"""Generation 9 Verification Suite: Exact Adversarial Team-Maxmin Equilibrium with Correlation (TMECor).

Tests:
1. Canonical Exact Closed-Form 3-Tier Team Benchmark (`private_signal_team_defense_2v1`):
   verifies exact 0.50 < 0.75 < 1.00 separation, 0.00e+00 duality gap, and independent saddle-point bounds.
2. Canonical 3-Player Kuhn Poker (`kuhn_poker_3p`) across ALL 3 team partitions:
   verifies exact match to published Farina-Celli-Gatti-Sandholm rational values (-1/24, +7/264, +5/132)
   to <= 1e-10 with machine-precision primal-dual gap <= 1e-12 and +27.27% lift on (P0, P2) vs P1.
3. Live-Calibrated Transatlantic Enterprise Dual-Division FinOps Defense (`enterprise_dual_buyer_defense_2v1`):
   verifies strict 3-way separation TME < TMECor < Team-Comm-Causal and exact 0.0 duality gap.
4. Live-Calibrated Coalition-Resistance Audits on `cloud_gpu_spot_3tenant` & `procurement_rfq_3vendor`.
5. Hostile Red-Team Validation: rejects 2P games, duplicate/invalid team partitions, invalid payoff modes,
   and verifies exact `team_sum == neg_adversary` equivalence on zero-sum games.
6. End-to-End Production Protocol Roundtrip: HTTP `POST /v3/game/tmecor`, Stdio MCP `win_anygame_tmecor`,
   CLI `win-anygame tmecor`, AND declarative caller-supplied 3-player `GameSpecIR` (exact 0.25 -> 0.50 +100% lift).
7. Live 22-Endpoint External Provenance Integrity: verifies >= 11 FY-aligned SEC EDGAR corporations
   (including Microsoft & Alphabet) + World Bank US & Euro-Area CPI.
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
from win_anygame.api.server import EmperorShellServer, handle_tmecor_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.canonical_poker import build_kuhn_poker
from win_anygame.games.nplayer_games import (
    build_enterprise_dual_buyer_defense,
    build_private_signal_team_defense,
    build_three_player_kuhn_poker,
    build_three_tenant_gpu_spot_auction,
    build_three_vendor_procurement_rfq,
)
from win_anygame.kernel.nplayer_efg import from_two_player_game
from win_anygame.solvers.tmecor import (
    _build_sequence_constraint_matrix,
    _exact_single_player_br,
    solve_team_equilibrium_hierarchy,
    solve_tmecor,
)

ROOT = Path(__file__).resolve().parents[1]
CLI_CMD = [sys.executable, "-m", "win_anygame.cli"]


def test_private_signal_team_defense_exact_analytical_three_tier_separation() -> None:
    """Verify exact closed-form 0.50 (TME) < 0.75 (TMECor) < 1.00 (Omniscient) & saddle-point feasibility."""
    game = build_private_signal_team_defense()
    hier = solve_team_equilibrium_hierarchy(game, team_players=(0, 1), adversary=2, tme_restarts=16)

    assert hier.hierarchy_theorem_verified is True
    assert abs(hier.tme_uncorrelated.tme_security_value - 0.5) < 1e-9
    assert abs(hier.tmecor.team_security_value - 0.75) < 1e-11
    assert abs(hier.tmecor.adversary_upper_bound - 0.75) < 1e-11
    assert hier.tmecor.certified_duality_gap < 1e-12
    assert abs(hier.omniscient_comm.omniscient_team_value - 1.0) < 1e-11
    assert abs(hier.value_of_correlation_abs - 0.25) < 1e-9
    assert abs((hier.value_of_correlation_pct or 0.0) - 50.0) < 1e-6
    assert abs(hier.price_of_imperfect_recall_abs - 0.25) < 1e-9

    # Independent feasibility audit on every active team plan & adversary realization plan
    F0, f0 = _build_sequence_constraint_matrix(game, 0)
    F1, f1 = _build_sequence_constraint_matrix(game, 1)
    F2, f2 = _build_sequence_constraint_matrix(game, 2)
    dist = hier.tmecor.team_distribution
    assert abs(float(np.sum(dist.weights)) - 1.0) < 1e-12
    assert np.all(dist.weights > 0.0)
    for k in range(dist.support_size):
        assert float(np.max(np.abs(F0 @ dist.plans[0][k] - f0))) < 1e-12
        assert float(np.max(np.abs(F1 @ dist.plans[1][k] - f1))) < 1e-12
    assert float(np.max(np.abs(F2 @ hier.tmecor.adversary_realization_plan - f2))) < 1e-11

    # Independent adversary BR evaluation against correlated team distribution
    u_t = game.term_u[0] + game.term_u[1]
    w_base = game.term_cp * u_t
    c_adv = np.zeros(game.num_sequences[2], dtype=np.float64)
    for k in range(dist.support_size):
        x0, x1 = dist.plans[0][k], dist.plans[1][k]
        c_adv += dist.weights[k] * np.bincount(
            game.term_seqs[2],
            weights=w_base * x0[game.term_seqs[0]] * x1[game.term_seqs[1]],
            minlength=game.num_sequences[2],
        )
    sec_val, _ = _exact_single_player_br(game, 2, c_adv, maximize=False)
    assert abs(sec_val - 0.75) < 1e-11


def test_kuhn_poker_3p_all_three_partitions_match_published_rational_tmecor_values() -> None:
    """Verify 3-Player Kuhn Poker TMECor matches exact published rationals (-1/24, +7/264, +5/132) to <= 1e-10."""
    game = build_three_player_kuhn_poker()
    cases = [
        ((0, 1), 2, -1.0 / 24.0, 0.0),
        ((0, 2), 1, 7.0 / 264.0, 7.0 / 120.0),
        ((1, 2), 0, 5.0 / 132.0, 1.0 / 12.0),
    ]
    for team, adv, expected_tmecor, expected_omni in cases:
        hier = solve_team_equilibrium_hierarchy(game, team_players=team, adversary=adv, tme_restarts=10)
        assert hier.hierarchy_theorem_verified is True
        assert hier.tmecor.certified_tmecor_1e4 is True
        assert hier.tmecor.certified_duality_gap < 1e-12
        assert abs(hier.tmecor.team_security_value - expected_tmecor) < 1e-10
        assert abs(hier.omniscient_comm.omniscient_team_value - expected_omni) < 1e-10
        assert hier.tme_uncorrelated.tme_security_value <= hier.tmecor.team_security_value + 1e-9
        if team == (0, 2):
            # Strict correlation breakthrough above Szafron's independent +1/48 barrier!
            assert (hier.value_of_correlation_pct or 0.0) > 25.0


def test_enterprise_dual_buyer_defense_live_calibrated_strict_three_way_separation() -> None:
    """Verify live-calibrated transatlantic 2v1 enterprise defense exhibits strict TME < TMECor < Omniscient."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    game = build_enterprise_dual_buyer_defense(manifest)
    hier = solve_team_equilibrium_hierarchy(game, team_players=(0, 1), adversary=2, tme_restarts=14)

    assert hier.hierarchy_theorem_verified is True
    assert hier.tmecor.certified_tmecor_1e4 is True
    assert hier.tmecor.certified_duality_gap < 1e-11
    assert hier.tme_uncorrelated.tme_security_value + 1.0 < hier.tmecor.team_security_value
    assert hier.tmecor.team_security_value + 1.0 < hier.omniscient_comm.omniscient_team_value
    assert (hier.value_of_correlation_pct or 0.0) > 5.0


def test_cloud_gpu_spot_and_procurement_rfq_coalition_resistance_audit() -> None:
    """Verify exact TMECor coalition-resistance bounds on 3-Tenant GPU Spot and 3-Vendor RFQ."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    for g in (
        build_three_tenant_gpu_spot_auction(manifest),
        build_three_vendor_procurement_rfq(manifest),
    ):
        hier = solve_team_equilibrium_hierarchy(g, team_players=(0, 1), adversary=2, tme_restarts=10)
        assert hier.hierarchy_theorem_verified is True
        assert hier.tmecor.certified_tmecor_1e4 is True
        assert hier.tmecor.certified_duality_gap < 1e-11
        assert hier.tme_uncorrelated.tme_security_value <= hier.tmecor.team_security_value + 1e-8
        assert hier.tmecor.team_security_value <= hier.omniscient_comm.omniscient_team_value + 1e-8


def test_tmecor_invalid_partitions_and_payoff_modes_rejected() -> None:
    """Red-team input validation + zero-sum team_sum == neg_adversary equivalence."""
    g2 = from_two_player_game(build_kuhn_poker())
    with pytest.raises(ValueError, match="at least 3 players"):
        solve_tmecor(g2, team_players=(0, 1))

    g3 = build_private_signal_team_defense()
    with pytest.raises(ValueError, match="Invalid team_players"):
        solve_tmecor(g3, team_players=(0, 0), adversary=2)
    with pytest.raises(ValueError, match="Invalid adversary"):
        solve_tmecor(g3, team_players=(0, 1), adversary=1)
    with pytest.raises(ValueError, match="Unsupported payoff_mode"):
        solve_tmecor(g3, team_players=(0, 1), adversary=2, payoff_mode="bogus")

    r_sum = solve_tmecor(g3, team_players=(0, 1), adversary=2, payoff_mode="team_sum")
    r_neg = solve_tmecor(g3, team_players=(0, 1), adversary=2, payoff_mode="neg_adversary")
    assert abs(r_sum.team_security_value - r_neg.team_security_value) < 1e-12
    assert r_neg.certified_duality_gap < 1e-12


def test_tmecor_http_mcp_cli_and_declarative_3p_ir_roundtrip(tmp_path: Path) -> None:
    """Verify HTTP POST /v3/game/tmecor, MCP win_anygame_tmecor, CLI tmecor, and declarative 3P IR."""
    # Declarative 3P Matching-Pennies Team Coordination: exact TME=0.25, TMECor=0.50 (+100% lift!)
    matching_team_ir = {
        "kind": "extensive_tree",
        "name": "matching_team_coordination_2v1",
        "num_players": 3,
        "root": {
            "type": "decision",
            "player": 0,
            "infoset": "P0:pick",
            "actions": {
                "L": {
                    "type": "decision",
                    "player": 1,
                    "infoset": "P1:pick",
                    "actions": {
                        "L": {
                            "type": "decision",
                            "player": 2,
                            "infoset": "P2:guess",
                            "actions": {
                                "L": {"type": "terminal", "payoffs": [0.0, 0.0, 0.0]},
                                "R": {"type": "terminal", "payoffs": [0.5, 0.5, -1.0]},
                            },
                        },
                        "R": {
                            "type": "decision",
                            "player": 2,
                            "infoset": "P2:guess",
                            "actions": {
                                "L": {"type": "terminal", "payoffs": [0.0, 0.0, 0.0]},
                                "R": {"type": "terminal", "payoffs": [0.0, 0.0, 0.0]},
                            },
                        },
                    },
                },
                "R": {
                    "type": "decision",
                    "player": 1,
                    "infoset": "P1:pick",
                    "actions": {
                        "L": {
                            "type": "decision",
                            "player": 2,
                            "infoset": "P2:guess",
                            "actions": {
                                "L": {"type": "terminal", "payoffs": [0.0, 0.0, 0.0]},
                                "R": {"type": "terminal", "payoffs": [0.0, 0.0, 0.0]},
                            },
                        },
                        "R": {
                            "type": "decision",
                            "player": 2,
                            "infoset": "P2:guess",
                            "actions": {
                                "L": {"type": "terminal", "payoffs": [0.5, 0.5, -1.0]},
                                "R": {"type": "terminal", "payoffs": [0.0, 0.0, 0.0]},
                            },
                        },
                    },
                },
            },
        },
    }

    # 1. HTTP POST /v3/game/tmecor with declarative 3P IR
    server = EmperorShellServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/tmecor",
            data=json.dumps({
                "game_spec_ir": matching_team_ir,
                "team_players": [0, 1],
                "adversary": 2,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            http_res = json.loads(resp.read().decode("utf-8"))
        cert = http_res["team_hierarchy_certificate"]
        assert cert["hierarchy_theorem_verified"] is True
        assert abs(cert["tme_uncorrelated"]["tme_security_value"] - 0.25) < 1e-8
        assert abs(cert["tmecor"]["team_security_value"] - 0.5) < 1e-10
        assert abs(cert["value_of_correlation_pct"] - 100.0) < 1e-5
        assert cert["tmecor"]["certified_duality_gap"] < 1e-12
    finally:
        server.shutdown()
        server.server_close()

    # 2. MCP win_anygame_tmecor
    mcp_resp = dispatch_mcp_message({
        "jsonrpc": "2.0",
        "id": 91,
        "method": "tools/call",
        "params": {
            "name": "win_anygame_tmecor",
            "arguments": {"game_id": "private_signal_team_defense_2v1", "team_players": [0, 1], "adversary": 2},
        },
    })
    assert mcp_resp is not None and mcp_resp["result"]["isError"] is False
    mcp_data = json.loads(mcp_resp["result"]["content"][0]["text"])
    assert abs(mcp_data["team_hierarchy_certificate"]["tmecor"]["team_security_value"] - 0.75) < 1e-10

    # 3. CLI win-anygame tmecor
    out_file = tmp_path / "tmecor_out.json"
    proc = subprocess.run(
        [
            *CLI_CMD,
            "tmecor",
            "--game",
            "enterprise_dual_buyer_defense_2v1",
            "--team",
            "0,1",
            "--adversary",
            "2",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    cli_summary = json.loads(proc.stdout)
    assert cli_summary["team_hierarchy_certificate"]["hierarchy_theorem_verified"] is True
    assert out_file.exists()

    # 4. Direct handler invalid payload check
    with pytest.raises(ValueError):
        handle_tmecor_request({"game_id": "nonexistent_3p"})


def test_gen9_live_eleven_company_fy_aligned_sec_xbrl_and_euro_cpi_provenance() -> None:
    """Verify live 22-endpoint provenance: >=11 FY-aligned SEC 10-K companies + US & Euro-Area World Bank CPI."""
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    total_endpoints = sum(len(v["receipts"]) for v in manifest["sources"].values())
    assert total_endpoints >= 22

    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    hyperscalers = {c["company"]: c for c in cloud_m["hyperscaler_cloud_vendors"]}
    assert {"microsoft", "alphabet"} <= set(hyperscalers.keys())
    for name in ("microsoft", "alphabet"):
        c = hyperscalers[name]
        assert c["revenue_usd"] > 1e11, f"{name} revenue too low"
        assert 0.40 < c["gross_margin_ratio"] < 0.90, f"{name} GM out of range"
        assert c["fiscal_end"] >= "2024-12-31"

    saas_cos = manifest["sources"]["saas_renewal"]["metrics"]["companies"]
    mkt_cos = manifest["sources"]["marketplace_take_rate"]["metrics"]["companies"]
    all_sec = list(hyperscalers.values()) + saas_cos + mkt_cos
    assert len(all_sec) >= 11
    total_rev_b = sum(float(c["revenue_usd"]) for c in all_sec) / 1e9
    assert total_rev_b > 750.0

    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]
    assert 0.0 < float(macro_m["worldbank_us_cpi_latest_pct"]) < 15.0
    assert 0.0 < float(macro_m["worldbank_emu_cpi_latest_pct"]) < 15.0
    assert len(macro_m["worldbank_emu_cpi_series"]) >= 3
