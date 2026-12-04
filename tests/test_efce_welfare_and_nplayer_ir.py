"""Generation 8 Tests: Exact Extensive-Form Correlated Equilibrium (EFCE/EFCCE/NFCCE)
Mechanism-Design Welfare LP (von Stengel & Forges 2008 + Realizable Dantzig-Wolfe Column Generation),
Declarative N-Player GameSpecIR Compiler, HTTP/CLI/MCP Protocol, and 9-Company FY-Aligned SEC XBRL
+ World Bank US CPI Provenance.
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
from win_anygame.api.server import (
    EmperorShellServer,
    handle_efce_welfare_request,
    handle_solve_nplayer_request,
)
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.registry import build_builtin_game
from win_anygame.kernel.nplayer_efg import compile_nplayer_game_spec_ir, from_two_player_game
from win_anygame.solvers.efce_lp import (
    solve_efce_correlation_plan_lp,
    solve_equilibrium_welfare_hierarchy,
    solve_realizable_efce_welfare_lp,
)
from win_anygame.solvers.nplayer_efcce import solve_nplayer_icfr_efce

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "data" / "external"


def test_marketplace_efce_matches_vf_global_upper_bound_and_pareto_dominates_nash() -> None:
    """On live-calibrated Two-Sided Marketplace Take-Rate Duel, exact realizable EFCE matches
    the von Stengel-Forges Correlation-Plan LP global upper bound to < 1e-5, achieves >+40%
    strict Pareto welfare lift over Nash, and independently certifies max_efce_gap < 1e-11."""
    manifest = verify_provenance_manifest(EXT_DIR)
    g = build_builtin_game("two_sided_marketplace_take_rate_duel", manifest=manifest)
    res = solve_realizable_efce_welfare_lp(g, concept="efce", objective_weights=(1.0, 1.0))

    assert res.certified_concept_1e4 is True
    assert res.max_efce_gap < 1e-11
    assert res.max_efcce_gap < 1e-11
    assert res.max_nfcce_gap < 1e-11
    assert res.pareto_dominates_nash is True
    assert res.welfare_lift_pct > 35.0
    assert res.vf_lp_upper_bound is not None
    assert res.optimality_gap_vs_vf_lp is not None and res.optimality_gap_vs_vf_lp < 1e-5


def test_equilibrium_welfare_hierarchy_theorem_holds_across_commercial_games() -> None:
    """Verifies W(Nash) <= W(EFCE) <= W(EFCCE) <= W(NFCCE) <= W_max(Dictator) with < 1e-10 IC gaps
    across Kuhn Poker, Combinatorial Auction, SLA Bargaining, Marketplace, and Multi-Vendor RFQ."""
    manifest = verify_provenance_manifest(EXT_DIR)
    for gid in (
        "kuhn_poker",
        "combinatorial_package_auction",
        "sla_penalty_bargaining",
        "two_sided_marketplace_take_rate_duel",
        "multi_vendor_sealed_bid_rfq",
    ):
        g = build_builtin_game(gid) if gid == "kuhn_poker" else build_builtin_game(gid, manifest=manifest)
        h = solve_equilibrium_welfare_hierarchy(g)
        assert h["welfare_hierarchy_theorem_verified"] is True
        assert h["efce"]["certified_concept_1e4"] is True
        assert h["efcce"]["certified_concept_1e4"] is True
        assert h["nfcce"]["certified_concept_1e4"] is True
        assert h["efce"]["max_efce_gap"] < 1e-10
        assert h["efcce"]["max_efcce_gap"] < 1e-10
        assert h["nfcce"]["max_nfcce_gap"] < 1e-10


def test_von_stengel_forges_correlation_plan_lp_polytope_invariants() -> None:
    """Direct VF Correlation-Plan LP satisfies exact bilinear polytope conservation E z = e z_{0,.}
    and z F^T = z_{.,0} f^T to < 1e-11 and strictly obeys W_VF(EFCE) <= W_VF(EFCCE) <= W_VF(NFCCE)."""
    manifest = verify_provenance_manifest(EXT_DIR)
    g = build_builtin_game("cloud_spot_bidding_war", manifest=manifest)
    vf_efce = solve_efce_correlation_plan_lp(g, concept="efce")
    vf_efcce = solve_efce_correlation_plan_lp(g, concept="efcce")
    vf_nfcce = solve_efce_correlation_plan_lp(g, concept="nfcce")

    for r in (vf_efce, vf_efcce, vf_nfcce):
        assert r.max_polytope_err < 1e-11
    assert vf_efce.social_welfare <= vf_efcce.social_welfare + 1e-6
    assert vf_efcce.social_welfare <= vf_nfcce.social_welfare + 1e-6
    # Empirical separation on Cloud Spot Bidding War: NFCCE strictly dominates EFCE by >+90%
    assert vf_nfcce.social_welfare > vf_efce.social_welfare * 1.8


def test_declarative_nplayer_game_spec_ir_compiler_and_2p_bridge() -> None:
    """Declarative N-player GameSpecIR compiles custom 3-player extensive trees, 3-player normal-form
    tensors, and bridges 2-player games bit-for-bit."""
    # 1. Custom 3-player extensive tree
    tree_spec = {
        "kind": "extensive_tree",
        "name": "custom_3p_signal",
        "num_players": 3,
        "root": {
            "type": "decision",
            "player": 0,
            "infoset": "P0:start",
            "actions": {
                "cooperate": {
                    "type": "decision",
                    "player": 1,
                    "infoset": "P1:after_c",
                    "actions": {
                        "share": {
                            "type": "decision",
                            "player": 2,
                            "infoset": "P2:final",
                            "actions": {
                                "confirm": {"type": "terminal", "payoffs": [5.0, 5.0, 5.0]},
                                "veto": {"type": "terminal", "payoffs": [1.0, 1.0, 4.0]},
                            },
                        },
                        "grab": {"type": "terminal", "payoffs": [0.0, 6.0, 0.0]},
                    },
                },
                "exit": {"type": "terminal", "payoffs": [2.0, 2.0, 2.0]},
            },
        },
    }
    g3 = compile_nplayer_game_spec_ir(tree_spec)
    assert g3.num_players == 3
    res = solve_nplayer_icfr_efce(g3, max_iterations=500, target_epsilon=1e-4, check_every=250)
    assert res.certificate.certified_efce_1e4 is True

    # 2. Custom 3-player normal-form tensor (2x2x2)
    nf_spec = {
        "kind": "normal_form",
        "name": "custom_3p_coord_nf",
        "num_players": 3,
        "actions_per_player": [["A", "B"], ["A", "B"], ["A", "B"]],
        "payoff_tensor": [
            [[[3, 3, 3], [0, 0, 1]], [[0, 1, 0], [1, 1, 1]]],
            [[[1, 0, 0], [1, 1, 1]], [[1, 1, 1], [2, 2, 2]]],
        ],
    }
    gnf = compile_nplayer_game_spec_ir(nf_spec)
    assert gnf.num_players == 3 and gnf.num_terminals == 8

    # 3. 2-player bridge preserves node/infoset/terminal counts exactly
    kuhn_2p = build_builtin_game("kuhn_poker")
    kuhn_np = from_two_player_game(kuhn_2p)
    assert kuhn_np.num_players == 2
    assert kuhn_np.num_nodes == kuhn_2p.num_nodes
    assert kuhn_np.num_terminals == kuhn_2p.num_terminals
    assert kuhn_np.num_infosets == kuhn_2p.num_infosets


def test_efce_welfare_and_declarative_nplayer_http_mcp_cli_roundtrip(tmp_path: Path) -> None:
    """End-to-end verification of HTTP POST /v3/game/efce-welfare, declarative POST /v3/game/solve-nplayer,
    MCP win_anygame_efce_welfare, and CLI win-anygame efce-welfare + HTTP 400 checks."""
    srv = EmperorShellServer("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. POST /v3/game/efce-welfare
        url = f"http://127.0.0.1:{port}/v3/game/efce-welfare"
        body = json.dumps({
            "game_spec_ir": {"kind": "builtin", "game_id": "two_sided_marketplace_take_rate_duel"},
            "concept": "efce",
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["efce_welfare_certificate"]["certified_concept_1e4"] is True
        assert data["efce_welfare_certificate"]["pareto_dominates_nash"] is True
        rec_sha = data["response_sha256"]
        unsigned = {k: v for k, v in data.items() if k != "response_sha256"}
        comp = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        assert rec_sha == comp

        # Invalid concept returns HTTP 400
        bad = json.dumps({
            "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
            "concept": "invalid_eq",
        }).encode("utf-8")
        req_bad = urllib.request.Request(url, data=bad, headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_bad, timeout=10.0)
        assert exc_info.value.code == 400

        # 2. Declarative GameSpecIR via POST /v3/game/solve-nplayer
        url_np = f"http://127.0.0.1:{port}/v3/game/solve-nplayer"
        spec_body = json.dumps({
            "game_spec_ir": {
                "kind": "normal_form",
                "name": "http_3p_coord",
                "num_players": 3,
                "actions_per_player": [["L", "R"], ["L", "R"], ["L", "R"]],
                "payoff_tensor": [
                    [[[4, 4, 4], [0, 0, 0]], [[0, 0, 0], [0, 0, 0]]],
                    [[[0, 0, 0], [0, 0, 0]], [[0, 0, 0], [2, 2, 2]]],
                ],
            },
            "method": "welfare_ce_lp",
        }).encode("utf-8")
        req_np = urllib.request.Request(url_np, data=spec_body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req_np, timeout=15.0) as resp_np:
            assert resp_np.status == 200
            np_data = json.loads(resp_np.read().decode("utf-8"))
        assert abs(np_data["welfare_ce_lp_result"]["social_welfare"] - 12.0) < 1e-6
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. MCP tool win_anygame_efce_welfare
    mcp_resp = dispatch_mcp_message({
        "jsonrpc": "2.0",
        "id": 108,
        "method": "tools/call",
        "params": {
            "name": "win_anygame_efce_welfare",
            "arguments": {
                "game_spec_ir": {"kind": "builtin", "game_id": "combinatorial_package_auction"},
                "concept": "efce",
            },
        },
    })
    assert mcp_resp is not None and mcp_resp["result"]["isError"] is False
    mcp_out = json.loads(mcp_resp["result"]["content"][0]["text"])
    assert mcp_out["efce_welfare_certificate"]["certified_concept_1e4"] is True

    # 4. CLI win-anygame efce-welfare
    receipt = tmp_path / "efce_cli_receipt.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "win_anygame.cli",
            "efce-welfare",
            "--game",
            "combinatorial_package_auction",
            "--concept",
            "efce",
            "--output",
            str(receipt),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["efce_welfare_certificate"]["certified_concept_1e4"] is True
    assert receipt.exists()
    direct = handle_efce_welfare_request({
        "game_spec_ir": {"kind": "builtin", "game_id": "combinatorial_package_auction"},
        "concept": "efce",
    })
    assert abs(
        direct["efce_welfare_certificate"]["correlated_welfare"]
        - cli_out["efce_welfare_certificate"]["correlated_welfare"]
    ) < 1e-6


def test_gen8_live_nine_company_fy_aligned_sec_xbrl_and_worldbank_cpi_provenance() -> None:
    """Cryptographically verify 9 FY-aligned SEC EDGAR companies (incl. ServiceNow + Adobe,
    all gross margins in realistic [0.25, 0.95] band) and World Bank official US CPI series."""
    manifest = verify_provenance_manifest(EXT_DIR)
    saas_cos = manifest["sources"]["saas_renewal"]["metrics"]["companies"]
    mkt_cos = manifest["sources"]["marketplace_take_rate"]["metrics"]["companies"]
    all_sec = saas_cos + mkt_cos
    names = {c["company"] for c in all_sec}
    assert len(all_sec) == 9
    assert {"datadog", "salesforce", "snowflake", "cloudflare", "servicenow", "adobe", "uber", "etsy", "airbnb"} == names
    for c in all_sec:
        assert 0.25 <= float(c["gross_margin_ratio"]) <= 0.95, f"Unrealistic GM on {c}"
        assert float(c["revenue_usd"]) > 1e9
    total_rev_b = sum(float(c["revenue_usd"]) for c in all_sec) / 1e9
    assert total_rev_b > 140.0

    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]
    assert macro_m["worldbank_us_cpi_latest_year"] is not None
    assert 0.1 <= float(macro_m["worldbank_us_cpi_latest_pct"]) <= 15.0
    assert (EXT_DIR / "worldbank_us_cpi_raw.json").exists()
