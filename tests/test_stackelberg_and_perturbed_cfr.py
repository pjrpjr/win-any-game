"""Generation 5 Tests: Exact Extensive-Form Strong Stackelberg Equilibrium (EF-SSE),
Behavioral-Space eta-Perturbed CFR+, Production Stackelberg HTTP/CLI/MCP Interfaces,
and Live Azure NVIDIA GPU Spot + EU TED v3 Procurement Provenance.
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

import pytest

from win_anygame.api.mcp_stdio import dispatch_mcp_message
from win_anygame.api.server import EmperorShellServer, handle_stackelberg_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.registry import build_builtin_game
from win_anygame.kernel.compiler import compile_game_spec_ir
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.refinement import certify_sequential_rationality
from win_anygame.solvers.stackelberg import solve_stackelberg_equilibrium

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "data" / "external"


def _vsz_spec() -> dict:
    return {
        "kind": "normal_form",
        "name": "von_stengel_zamir_leadership",
        "actions_p0": ["Top", "Bottom"],
        "actions_p1": ["Left", "Right"],
        "payoff_matrix": [[2.0, 4.0], [1.0, 3.0]],
        "payoff_matrix_p1": [[1.0, 0.0], [0.0, 1.0]],
    }


def test_von_stengel_zamir_exact_analytical_stackelberg() -> None:
    """Unique Nash is (Top, Left) with EV=2.0; exact SSE commitment yields EV=3.5 (+75%)."""
    g = compile_game_spec_ir(_vsz_spec())
    res = solve_stackelberg_equilibrium(g, leader=0)
    assert res.solver == "sequence_form_mccormick_sse_milp"
    assert abs(res.leader_nash_ev - 2.0) < 1e-9
    assert abs(res.leader_sse_ev - 3.5) < 1e-9
    assert abs(res.commitment_lift_pct - 75.0) < 1e-6
    assert res.follower_br_gap < 1e-12
    assert res.leadership_theorem_verified is True
    assert res.follower_rational_verified is True
    # Optimal Leader commitment is (0.5 Top, 0.5 Bottom)
    p0_root = next(iter(res.profile.p0.values()))
    assert abs(float(p0_root[0]) - 0.5) < 1e-7
    assert abs(float(p0_root[1]) - 0.5) < 1e-7


def test_kuhn_poker_zero_sum_stackelberg_minimax_equivalence() -> None:
    """In any constant-sum game, Strong Stackelberg commitment value equals minimax Nash value."""
    kuhn = build_builtin_game("kuhn_poker")
    res0 = solve_stackelberg_equilibrium(kuhn, leader=0)
    res1 = solve_stackelberg_equilibrium(kuhn, leader=1)
    assert res0.solver == "constant_sum_minimax_stackelberg"
    assert abs(res0.leader_sse_ev - (-1.0 / 18.0)) < 1e-9
    assert abs(res1.leader_sse_ev - (1.0 / 18.0)) < 1e-9
    assert abs(res0.commitment_value_abs) < 1e-9
    assert abs(res1.commitment_value_abs) < 1e-9
    assert res0.follower_br_gap < 1e-12
    assert res1.follower_br_gap < 1e-12


@pytest.mark.parametrize(
    "game_id,leader,min_lift_pct",
    [
        ("cloud_spot_bidding_war", 0, 50.0),
        ("multi_vendor_sealed_bid_rfq", 0, 50.0),
        ("two_sided_marketplace_take_rate_duel", 0, 20.0),
        ("sla_penalty_bargaining", 0, 0.0),
        ("sla_penalty_bargaining", 1, 0.0),
        ("combinatorial_package_auction", 0, 0.0),
    ],
)
def test_commercial_games_exact_stackelberg_leadership_theorem(
    game_id: str,
    leader: int,
    min_lift_pct: float,
) -> None:
    """Every commercial game obeys von Stengel-Zamir Leadership Theorem & exact Follower BR."""
    manifest = verify_provenance_manifest(EXT_DIR)
    g = build_builtin_game(game_id, manifest=manifest)
    res = solve_stackelberg_equilibrium(g, leader=leader, time_limit_sec=20.0)
    assert res.leadership_theorem_verified is True
    assert res.follower_rational_verified is True
    assert res.follower_br_gap < 1e-9
    assert res.leader_sse_ev >= res.leader_nash_ev - 1e-7
    assert res.commitment_lift_pct >= min_lift_pct - 1e-6


def test_stackelberg_invalid_leader_raises() -> None:
    g = compile_game_spec_ir(_vsz_spec())
    with pytest.raises(ValueError, match="leader must be 0 or 1"):
        solve_stackelberg_equilibrium(g, leader=2)


def test_perturbed_cfr_strictly_positive_reach_and_deep_tree_refinement() -> None:
    """Farina-Kroer-Sandholm behavioral-space eta-Perturbed CFR+ eliminates off-path zero reach
    and dramatically reduces deep-tree conditional regret on Full Leduc Hold'em."""
    leduc = build_builtin_game("leduc_holdem")
    eta = 1e-3
    res = solve_cfr_plus(
        leduc,
        max_iterations=1000,
        target_epsilon=1e-9,
        variant="dcfr",
        check_every=1000,
        tremble_eps=eta,
    )
    # Every infoset behavioral probability strictly satisfies >= eta / |A(I)|
    for player_idx, strat in ((0, res.profile.p0), (1, res.profile.p1)):
        for iset in leduc.infosets_by_player[player_idx]:
            probs = strat[iset.infoset_id]
            floor = eta / len(iset.actions)
            assert float(probs.min()) >= floor - 1e-9
            assert abs(float(probs.sum()) - 1.0) < 1e-9

    # Zero off-path infosets + >10x conditional regret reduction (down from 11.00 to <1.2)
    seq = certify_sequential_rationality(leduc, res.profile)
    assert seq.off_path_infosets_p0 == 0
    assert seq.off_path_infosets_p1 == 0
    assert seq.max_conditional_regret < 1.2
    assert res.certificate.relative_exploitability < 0.02


def test_perturbed_cfr_invalid_tremble_raises() -> None:
    kuhn = build_builtin_game("kuhn_poker")
    with pytest.raises(ValueError, match="tremble_eps"):
        solve_cfr_plus(kuhn, max_iterations=10, tremble_eps=-0.1)
    with pytest.raises(ValueError, match="tremble_eps"):
        solve_cfr_plus(kuhn, max_iterations=10, tremble_eps=1.0)


def test_stackelberg_http_endpoint_and_validation() -> None:
    """Live HTTP POST /v3/game/stackelberg returns SHA-256 signed exact SSE and rejects invalid leader."""
    srv = EmperorShellServer("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/v3/game/stackelberg"
        body = json.dumps({"game_spec_ir": _vsz_spec(), "leader": 0}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert abs(data["stackelberg_certificate"]["leader_sse_ev"] - 3.5) < 1e-6
        assert data["stackelberg_certificate"]["leadership_theorem_verified"] is True
        # Verify canonical response_sha256
        rec_sha = data["response_sha256"]
        unsigned = {k: v for k, v in data.items() if k != "response_sha256"}
        comp = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        assert rec_sha == comp

        # Invalid leader=2 must return HTTP 400
        bad = json.dumps({"game_spec_ir": _vsz_spec(), "leader": 2}).encode("utf-8")
        req_bad = urllib.request.Request(url, data=bad, headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_bad, timeout=10.0)
        assert exc_info.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_stackelberg_mcp_and_cli_roundtrip(tmp_path: Path) -> None:
    """MCP tool win_anygame_stackelberg and CLI win-anygame stackelberg produce matching certified receipts."""
    # MCP
    resp = dispatch_mcp_message({
        "jsonrpc": "2.0",
        "id": 77,
        "method": "tools/call",
        "params": {
            "name": "win_anygame_stackelberg",
            "arguments": {"game_spec_ir": _vsz_spec(), "leader": 0},
        },
    })
    assert resp is not None and resp["result"]["isError"] is False
    mcp_out = json.loads(resp["result"]["content"][0]["text"])
    assert abs(mcp_out["stackelberg_certificate"]["leader_sse_ev"] - 3.5) < 1e-6

    # CLI
    receipt = tmp_path / "sse_cli_receipt.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "win_anygame.cli",
            "stackelberg",
            "--game",
            "combinatorial_package_auction",
            "--leader",
            "0",
            "--output",
            str(receipt),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_summary = json.loads(proc.stdout)
    cli_cert = cli_summary["stackelberg_certificate"]
    assert cli_cert["leadership_theorem_verified"] is True
    assert cli_cert["follower_rational_verified"] is True
    assert receipt.exists()
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["stackelberg_certificate"]["follower_br_gap"] < 1e-9
    # Independent handler consistency
    direct = handle_stackelberg_request({"game_spec_ir": {"kind": "builtin", "game_id": "combinatorial_package_auction"}, "leader": 0})
    assert abs(direct["stackelberg_certificate"]["leader_sse_ev"] - cli_cert["leader_sse_ev"]) < 1e-6


def test_gen5_live_azure_gpu_and_eu_ted_provenance() -> None:
    """Cryptographically verify live Azure NVIDIA GPU Spot and EU TED v3 CPV-72000000 provenance feeds."""
    manifest = verify_provenance_manifest(EXT_DIR)
    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    rfq_m = manifest["sources"]["procurement_rfq"]["metrics"]

    assert cloud_m["gpu_paired_sku_count"] >= 3
    assert cloud_m["gpu_mean_spot_discount_pct"] is not None
    assert 30.0 <= float(cloud_m["gpu_mean_spot_discount_pct"]) <= 95.0
    assert (EXT_DIR / "azure_gpu_spot_ondemand_raw.json").exists()

    assert rfq_m["eu_ted_cpv72_sampled"] >= 10
    assert rfq_m["eu_ted_cpv72_total_notices"] > 100_000
    assert (EXT_DIR / "eu_ted_it_procurement_raw.json").exists()
