"""Tests for SHA-256 external data provenance, Emperor Shell HTTP API, and 10k tournament lift."""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.request
from pathlib import Path

from win_anygame.api.server import EmperorShellServer, handle_solve_request
from win_anygame.data.harvester import load_manifest
from win_anygame.games.canonical_poker import build_leduc_holdem
from win_anygame.games.commercial_games import (
    build_cloud_spot_bidding_war,
    build_enterprise_saas_renewal,
    build_marketplace_take_rate_duel,
    build_multi_vendor_rfq,
)
from win_anygame.games.registry import (
    build_heuristic_baseline_strategy,
    build_llm_baseline_strategy,
)
from win_anygame.games.tournament import run_head_to_head_tournament
from win_anygame.solvers.general_sum_nash import solve_nash_auto

ROOT = Path(__file__).resolve().parents[1]


def test_external_provenance_manifest_and_raw_sha256_integrity() -> None:
    """Verify real harvested public data files exist and match their recorded SHA-256 digests."""
    ext_dir = ROOT / "data" / "external"
    manifest = load_manifest(ext_dir)
    assert manifest["schema_version"] == "win-anygame.provenance.v1"
    sources = manifest["sources"]
    assert set(sources.keys()) == {
        "cloud_spot",
        "saas_renewal",
        "marketplace_take_rate",
        "procurement_rfq",
        "macro_discount_and_priors",
    }

    # Verify Azure raw file SHA-256 on disk
    az = sources["cloud_spot"]
    assert az["metrics"]["paired_sku_count"] >= 5
    assert 0.05 < az["metrics"]["mean_spot_to_ondemand_ratio"] < 0.75
    for rec in az["receipts"]:
        assert rec["http_status"] == 200
        raw_path = ext_dir / rec["file"]
        assert raw_path.exists()
        expected_sha = rec.get("sha256") or rec["file_sha256"]
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == expected_sha

    # Verify GSA & UK FTS raw files SHA-256 on disk
    rfq = sources["procurement_rfq"]
    assert rfq["metrics"]["gsa_rate_samples"] >= 10
    for rec in rfq["receipts"]:
        assert rec["http_status"] == 200
        raw_path = ext_dir / rec["file"]
        assert raw_path.exists()
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == rec["sha256"]

    # Verify SEC EDGAR extracted receipts and margins
    for key in ("saas_renewal", "marketplace_take_rate"):
        src = sources[key]
        assert 0.30 < src["metrics"]["mean_gross_margin_ratio"] < 0.95
        for rec in src["receipts"]:
            assert rec["http_status"] == 200
            assert len(rec["raw_payload_sha256"]) == 64
            assert (ext_dir / rec["file"]).exists()


def test_emperor_shell_http_post_v3_game_solve() -> None:
    """Verify live HTTP POST /v3/game/solve end-to-end against EmperorShellServer."""
    server = EmperorShellServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Health check
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        # Solve Kuhn Poker via HTTP POST /v3/game/solve
        payload = {
            "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
            "solver_options": {"method": "auto", "max_exploitability_budget": 0.25},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/solve",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))

        assert body["game_name"] == "kuhn_poker"
        assert body["exploitability_epsilon"] < 1e-4
        assert body["exploitability_certificate"]["certified_epsilon_1e4"] is True
        assert "player_0" in body["nash_mixed_strategy"]
        assert "player_0_best_response" in body["best_response_tree"]
        lift = body["expected_ev_lift_proof"]
        assert lift["constrained_exploitative_ev_vs_prior"] >= lift["nash_ev_vs_opponent_prior"] - 1e-9
        assert lift["verified_worst_case_regret_vs_security"] <= 0.25 + 1e-6

        # Also test declarative normal-form payload via in-process handler
        nf_res = handle_solve_request({
            "game_spec_ir": {
                "kind": "normal_form",
                "name": "pricing_duel_2x2",
                "actions_p0": ["Hold", "Cut"],
                "actions_p1": ["Hold", "Cut"],
            },
            "payoff_matrix": [[3.0, -1.0], [4.0, 0.0]],
            "opponent_priors": {"P1:root": {"Hold": 0.8, "Cut": 0.2}},
        })
        assert nf_res["exploitability_epsilon"] < 1e-4
    finally:
        server.shutdown()
        server.server_close()


def test_five_blood_proof_games_dominate_baselines_by_18pct_over_10k_trials() -> None:
    """Verify >= +18% expected-payoff domination over heuristic human & LLM baselines across 10,000 trials."""
    builders = [
        build_leduc_holdem,
        build_enterprise_saas_renewal,
        build_multi_vendor_rfq,
        build_cloud_spot_bidding_war,
        build_marketplace_take_rate_duel,
    ]
    for fn in builders:
        game = fn()
        profile, cert, _ = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
        assert cert.certified_epsilon_1e4
        human = build_heuristic_baseline_strategy(game)
        llm = build_llm_baseline_strategy(game)

        res_h = run_head_to_head_tournament(game, profile, human, "heuristic_human", num_trials=10_000, seed=101)
        res_l = run_head_to_head_tournament(game, profile, llm, "llm_heuristic", num_trials=10_000, seed=202)
        assert res_h.dominates_18pct, f"{game.name} vs human lift={res_h.exploitative_ev_lift_pct:.2f}%"
        assert res_l.dominates_18pct, f"{game.name} vs llm lift={res_l.exploitative_ev_lift_pct:.2f}%"
