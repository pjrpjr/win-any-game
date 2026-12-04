"""Generation 7 Tests: Exact N-Player (N >= 3) Perfect-Recall EFG Compiler,
Optimistic Internal-Regret CFR (`OICFR-EFCE`) & `PCFR+-NFCCE`, Social-Welfare CE LP,
HTTP/CLI/MCP Protocol, and Live Transatlantic GPU Spot + ECB FX Provenance.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from win_anygame.api.mcp_stdio import dispatch_mcp_message
from win_anygame.api.server import EmperorShellServer, handle_solve_nplayer_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.nplayer_games import (
    build_three_player_congestion_chicken,
    build_three_player_kuhn_poker,
    build_three_tenant_gpu_spot_auction,
    build_three_vendor_procurement_rfq,
)
from win_anygame.kernel.efg import GameValidationError, ImperfectRecallError
from win_anygame.kernel.nplayer_efg import NPlayerGameBuilder, NPlayerStrategyProfile
from win_anygame.solvers.nplayer_efcce import (
    solve_nplayer_cfr_nfcce,
    solve_nplayer_icfr_efce,
    solve_nplayer_welfare_ce_lp,
)

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "data" / "external"


def test_nplayer_compiler_rejects_imperfect_recall_and_invalid_payoffs() -> None:
    """Kuhn (1953) perfect recall and payoff-tuple arity are strictly enforced across all N players."""
    # Imperfect recall for Player 2: forgets own earlier action L vs R
    b = NPlayerGameBuilder("imp_recall_3p", num_players=3)
    t1 = b.add_terminal((1.0, 0.0, 0.0))
    t2 = b.add_terminal((0.0, 1.0, 0.0))
    t3 = b.add_terminal((0.0, 0.0, 1.0))
    t4 = b.add_terminal((1.0, 1.0, 1.0))
    p2_a = b.add_decision(2, "P2:forgot", [("x", t1), ("y", t2)])
    p2_b = b.add_decision(2, "P2:forgot", [("x", t3), ("y", t4)])
    root = b.add_decision(2, "P2:root", [("L", p2_a), ("R", p2_b)])
    with pytest.raises(ImperfectRecallError, match="Perfect recall violated for player 2"):
        b.compile(root_id=root)

    # Wrong payoff tuple length rejected
    b2 = NPlayerGameBuilder("bad_arity", num_players=3)
    with pytest.raises(GameValidationError, match="Expected 3 payoffs"):
        b2.add_terminal((1.0, -1.0))


def test_three_player_kuhn_poker_exact_efce_and_analytical_theorem() -> None:
    """Optimistic ICFR certifies 3-Player Kuhn Poker to exact EFCE/EFCCE/NFCCE < 1e-4,
    preserves exact zero-sum conservation, and recovers Szafron-Gibson-Sturtevant (2013)
    analytical Player-1 value v1* = -1/48 (-0.020833...)."""
    g = build_three_player_kuhn_poker()
    assert g.num_players == 3
    assert g.is_zero_sum is True
    assert g.num_nodes == 601
    assert g.num_infosets == (16, 16, 16)

    res = solve_nplayer_icfr_efce(g, max_iterations=2000, target_epsilon=1e-4, check_every=250, optimistic=True)
    cert = res.certificate
    assert cert.certified_nfcce_1e4 is True
    assert cert.certified_efcce_1e4 is True
    assert cert.certified_efce_1e4 is True
    assert cert.max_nfcce_gap <= cert.max_efcce_gap + 1e-12
    assert cert.max_efcce_gap <= cert.max_efce_gap + 1e-12
    assert cert.max_efce_gap < 1e-4

    # Exact zero-sum conservation and Szafron-Gibson-Sturtevant (2013) Theorem 1 bounds
    assert abs(cert.social_welfare) < 1e-7
    assert abs(cert.ev_per_player[1] - (-1.0 / 48.0)) < 1.5e-3
    assert -1.0 / 24.0 - 2e-3 <= cert.ev_per_player[0] <= -1.0 / 48.0 + 2e-3
    assert 1.0 / 24.0 - 2e-3 <= cert.ev_per_player[2] <= 1.0 / 16.0 + 2e-3

    # Uniform non-equilibrium profile MUST be rejected cleanly with large gaps
    unif_cert = g.certify_product_nash(g.uniform_profile())
    assert unif_cert.certified_efce_1e4 is False
    assert unif_cert.max_nfcce_gap > 0.05


def test_three_vendor_rfq_and_three_tenant_gpu_spot_certified_efce_lt_1e4() -> None:
    """Both live-calibrated 3-player commercial games certify exact EFCE/EFCCE/NFCCE < 1e-4."""
    manifest = verify_provenance_manifest(EXT_DIR)
    for g in (
        build_three_vendor_procurement_rfq(manifest=manifest),
        build_three_tenant_gpu_spot_auction(manifest=manifest),
    ):
        assert g.num_players == 3
        r_pcfr = solve_nplayer_cfr_nfcce(g, max_iterations=1000, target_epsilon=1e-4, variant="pcfr_plus", check_every=250)
        assert r_pcfr.certificate.certified_nfcce_1e4 is True
        assert r_pcfr.certificate.max_nfcce_gap < 1e-4

        r_icfr = solve_nplayer_icfr_efce(g, max_iterations=1000, target_epsilon=1e-4, check_every=250, optimistic=True)
        assert r_icfr.certificate.certified_efce_1e4 is True
        assert r_icfr.certificate.certified_efcce_1e4 is True
        assert r_icfr.certificate.max_efce_gap < 1e-4
        # Symmetry across 3 symmetric competitors
        evs = r_icfr.certificate.ev_per_player
        assert max(evs) - min(evs) < 1e-2


def test_three_player_congestion_chicken_welfare_ce_lp_strictly_pareto_dominates_nash() -> None:
    """Exact Social-Welfare CE LP achieves welfare 38/3 = 12.6667 (+77.8% over symmetric Nash 7.125),
    strictly improving EVERY player's EV simultaneously with exact 0.00e+00 CE regret."""
    g = build_three_player_congestion_chicken()
    sym_nash = NPlayerStrategyProfile(tuple({f"P{p}:move": np.array([0.25, 0.75])} for p in range(3)))
    nc = g.certify_product_nash(sym_nash)
    assert nc.max_nfcce_gap < 1e-12
    assert abs(nc.social_welfare - 7.125) < 1e-9

    ce = solve_nplayer_welfare_ce_lp(g, nash_reference_welfare=nc.social_welfare)
    assert ce.max_ce_regret < 1e-12
    assert ce.certificate.certified_efce_1e4 is True
    assert abs(ce.social_welfare - (38.0 / 3.0)) < 1e-7
    assert ce.welfare_lift_pct is not None and ce.welfare_lift_pct > 75.0
    # Strict Pareto improvement for all 3 players
    for p in range(3):
        assert ce.ev_per_player[p] > nc.ev_per_player[p] + 0.9


def test_nplayer_http_mcp_and_cli_roundtrip(tmp_path: Path) -> None:
    """End-to-end verification of HTTP POST /v3/game/solve-nplayer, MCP win_anygame_solve_nplayer,
    and CLI win-anygame solve-nplayer + HTTP 400 validation."""
    srv = EmperorShellServer("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/v3/game/solve-nplayer"
        body = json.dumps({
            "game_id": "congestion_chicken_3p",
            "method": "welfare_ce_lp",
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["correlated_certificate"]["certified_efce_1e4"] is True
        assert abs(data["welfare_ce_lp_result"]["social_welfare"] - (38.0 / 3.0)) < 1e-6
        rec_sha = data["response_sha256"]
        unsigned = {k: v for k, v in data.items() if k != "response_sha256"}
        comp = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        assert rec_sha == comp

        # Invalid game_id returns HTTP 400
        bad = json.dumps({"game_id": "nonexistent_3p"}).encode("utf-8")
        req_bad = urllib.request.Request(url, data=bad, headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_bad, timeout=10.0)
        assert exc_info.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()

    # MCP roundtrip
    mcp_resp = dispatch_mcp_message({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {
            "name": "win_anygame_solve_nplayer",
            "arguments": {"game_id": "cloud_gpu_spot_3tenant", "method": "icfr_efce", "max_iterations": 500},
        },
    })
    assert mcp_resp is not None and mcp_resp["result"]["isError"] is False
    mcp_out = json.loads(mcp_resp["result"]["content"][0]["text"])
    assert mcp_out["correlated_certificate"]["certified_efce_1e4"] is True

    # CLI roundtrip
    receipt = tmp_path / "nplayer_cli_receipt.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "win_anygame.cli",
            "solve-nplayer",
            "--game",
            "cloud_gpu_spot_3tenant",
            "--method",
            "icfr_efce",
            "--max-iters",
            "500",
            "--output",
            str(receipt),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["correlated_certificate"]["certified_efce_1e4"] is True
    assert receipt.exists()
    direct = handle_solve_nplayer_request({"game_id": "cloud_gpu_spot_3tenant", "method": "icfr_efce", "max_iterations": 500})
    assert abs(direct["correlated_certificate"]["max_efce_gap"] - cli_out["correlated_certificate"]["max_efce_gap"]) < 1e-9


def test_gen7_live_transatlantic_gpu_and_ecb_fx_provenance() -> None:
    """Cryptographically verify 10 transatlantic Azure GPU SKUs (eastus + westeurope) and ECB FX rates."""
    manifest = verify_provenance_manifest(EXT_DIR)
    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]

    assert cloud_m["gpu_paired_sku_count"] >= 8
    assert set(cloud_m["gpu_regions"]) >= {"eastus", "westeurope"}
    assert (EXT_DIR / "azure_gpu_eu_spot_raw.json").exists()

    assert 0.5 <= float(macro_m["ecb_usd_to_eur"]) <= 1.5
    assert 0.5 <= float(macro_m["ecb_usd_to_gbp"]) <= 1.5
    assert (EXT_DIR / "ecb_fx_rates_raw.json").exists()
