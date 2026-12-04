"""Generation 6 Tests: Real-Time Safe Nested Subgame Solving (Burch 2014 / Moravcik 2016 / Brown & Sandholm 2017),
Nested Fine-Action Refinement, General-Sum Commercial Subgame Safety, HTTP/CLI/MCP Protocol,
and Live US Treasury + Polymarket Macro Provenance.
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
from win_anygame.api.server import EmperorShellServer, handle_resolve_subgame_request
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.canonical_poker import build_leduc_holdem
from win_anygame.games.registry import build_builtin_game, build_heuristic_baseline_strategy
from win_anygame.kernel.efg import StrategyProfile
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.general_sum_nash import solve_nash_auto
from win_anygame.solvers.sequence_lp import solve_zero_sum_lp
from win_anygame.solvers.subgame import (
    SubgameValidationError,
    _player_exploitability,
    build_burch_unsafe_subgame_counterexample,
    discover_public_subgames,
    extract_public_subgame,
    solve_refined_action_subgame,
    solve_subgame,
)

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "data" / "external"


def test_burch_counterexample_unsafe_blowup_vs_reach_maxmargin_exact_nash() -> None:
    """Proves mathematically:
    - Unsafe Bayesian subgame solving blows up exploitability 0.30 -> 1.50 (-400%, safe=False).
    - Resolve & Maxmargin guarantee zero exploitability increase (0.30 -> 0.30, safe=True).
    - Brown-Sandholm Reach-Maxmargin unlocks trunk gift g(L)=0.30 -> EXACT 0.000000 Nash (+100%).
    """
    game, bp, sg = build_burch_unsafe_subgame_counterexample()

    r_unsafe = solve_subgame(game, sg, bp, player=0, method="unsafe")
    assert abs(r_unsafe.blueprint_player_exploitability - 0.30) < 1e-9
    assert abs(r_unsafe.resolved_player_exploitability - 1.50) < 1e-9
    assert r_unsafe.safety_theorem_verified is False

    r_res = solve_subgame(game, sg, bp, player=0, method="resolve")
    assert r_res.safety_theorem_verified is True
    assert r_res.resolved_player_exploitability <= r_res.blueprint_player_exploitability + 1e-9

    r_mm = solve_subgame(game, sg, bp, player=0, method="maxmargin")
    assert r_mm.safety_theorem_verified is True
    assert r_mm.resolved_player_exploitability <= r_mm.blueprint_player_exploitability + 1e-9

    r_rmm = solve_subgame(game, sg, bp, player=0, method="reach_maxmargin")
    assert r_rmm.safety_theorem_verified is True
    assert abs(r_rmm.total_trunk_reach_gifts - 0.30) < 1e-9
    assert r_rmm.resolved_player_exploitability < 1e-9
    assert abs(r_rmm.exploitability_reduction_pct - 100.0) < 1e-6
    assert abs(float(r_rmm.subgame_strategy["P0:sub"][0]) - 0.5) < 1e-7
    assert abs(float(r_rmm.subgame_strategy["P0:sub"][1]) - 0.5) < 1e-7


def test_subgame_closedness_and_antichain_validation_rejects_invalid_cuts() -> None:
    """Passing a split infoset (missing sibling node) or ancestor-descendant pair MUST raise SubgameValidationError."""
    kuhn = build_builtin_game("kuhn_poker")
    # Pick a single node from multi-node infoset P1:J:c -> straddles infoset boundary!
    iset_p1_jc = kuhn.infoset_map["P1:J:c"]
    assert len(iset_p1_jc.node_ids) >= 2
    with pytest.raises(SubgameValidationError, match="NOT closed"):
        extract_public_subgame(kuhn, entry_nodes=[iset_p1_jc.node_ids[0]], auto_close=False)

    # Ancestor + descendant pair must fail antichain check
    parent_n = iset_p1_jc.node_ids[0]
    child_n = kuhn.nodes[parent_n].children[0]
    with pytest.raises(SubgameValidationError, match="antichain"):
        extract_public_subgame(kuhn, entry_nodes=[parent_n, child_n], auto_close=False)

    # Auto-discovery finds valid closed public subgames cleanly
    found = discover_public_subgames(kuhn)
    assert len(found) >= 2


def test_leduc_exact_nash_unsafe_destroys_equilibrium_while_safe_preserves_zero() -> None:
    """On Full Leduc Hold'em exact Nash (eps=0), Unsafe Subgame Solving destroys Nash safety,
    while Resolve, Maxmargin, and Reach-Maxmargin preserve exact 0.000000 across all 15 flop subgames."""
    leduc = build_leduc_holdem(flop_max_raises=2)
    nash_bp = solve_zero_sum_lp(leduc).profile
    flop_tags = list(dict.fromkeys(
        f"|{iset.infoset_id.split('|')[1]}|{iset.infoset_id.split('|')[2]}"
        for iset in leduc.infosets_by_player[0]
        if iset.infoset_id.split("|")[1] != "-" and iset.infoset_id.split("|")[2].endswith("/")
    ))
    assert len(flop_tags) == 15

    # Unsafe destroys exact Nash
    cur_u = nash_bp
    u_violations = 0
    for tag in flop_tags:
        sg = extract_public_subgame(leduc, public_tag=tag, subgame_id=f"u{tag}")
        r = solve_subgame(leduc, sg, cur_u, player=0, method="unsafe")
        cur_u = r.spliced_profile
        if not r.safety_theorem_verified:
            u_violations += 1
    c_u = leduc.certify_exploitability(cur_u)
    assert u_violations >= 1
    assert _player_exploitability(leduc, 0, c_u.br_ev_p1, c_u) > 0.05

    # Safe methods preserve exact 0.000000 with 0 violations (test both player=0 and player=1 on reach_maxmargin)
    for m in ("resolve", "maxmargin", "reach_maxmargin"):
        cur = nash_bp
        for tag in flop_tags:
            sg = extract_public_subgame(leduc, public_tag=tag, subgame_id=f"{m}{tag}")
            r = solve_subgame(leduc, sg, cur, player=0, method=m)  # type: ignore[arg-type]
            assert r.safety_theorem_verified is True
            cur = r.spliced_profile
        cf = leduc.certify_exploitability(cur)
        assert _player_exploitability(leduc, 0, cf.br_ev_p1, cf) < 1e-9

    # Symmetry check: player=1 safe re-solving on Leduc flop subgame
    sg_p1 = extract_public_subgame(leduc, public_tag="|K|kk/")
    r_p1 = solve_subgame(leduc, sg_p1, nash_bp, player=1, method="reach_maxmargin")
    assert r_p1.safety_theorem_verified is True
    assert r_p1.resolved_player_exploitability < 1e-9


def test_leduc_coarse_cfr_and_nested_fine_action_subgame_refinement() -> None:
    """Safe subgame solving strictly slashes exploitability on BOTH:
    (a) Coarse 20-iter CFR+ blueprint (>50% reduction via Reach-Maxmargin, 0 violations)
    (b) Nested Fine-Action Refinement (coarse flop_max_raises=1 -> fine flop_max_raises=2, >80% reduction).
    """
    fine = build_leduc_holdem(flop_max_raises=2)
    flop_tags = list(dict.fromkeys(
        f"|{iset.infoset_id.split('|')[1]}|{iset.infoset_id.split('|')[2]}"
        for iset in fine.infosets_by_player[0]
        if iset.infoset_id.split("|")[1] != "-" and iset.infoset_id.split("|")[2].endswith("/")
    ))

    # (a) Coarse 20-iter CFR+ -> Reach-Maxmargin
    coarse_cfr = solve_cfr_plus(fine, max_iterations=20, target_epsilon=1e-9, check_every=20).profile
    e0_cfr = _player_exploitability(fine, 0, fine.certify_exploitability(coarse_cfr).br_ev_p1, fine.certify_exploitability(coarse_cfr))
    cur = coarse_cfr
    for tag in flop_tags:
        sg = extract_public_subgame(fine, public_tag=tag)
        r = solve_subgame(fine, sg, cur, player=0, method="reach_maxmargin")
        assert r.safety_theorem_verified is True
        cur = r.spliced_profile
    ef_cfr = _player_exploitability(fine, 0, fine.certify_exploitability(cur).br_ev_p1, fine.certify_exploitability(cur))
    assert (e0_cfr - ef_cfr) / e0_cfr > 0.50

    # (b) Nested Fine-Action Refinement via solve_refined_action_subgame (single-subgame + continual)
    coarse_act = build_leduc_holdem(flop_max_raises=1)
    coarse_bp = solve_zero_sum_lp(coarse_act).profile
    sg0 = extract_public_subgame(fine, public_tag=flop_tags[0])
    r_one = solve_refined_action_subgame(coarse_act, fine, coarse_bp, sg0, player=0, method="maxmargin")
    assert r_one.safety_theorem_verified is True
    assert r_one.resolved_player_exploitability <= r_one.blueprint_player_exploitability + 1e-9

    cur_a = r_one.spliced_profile
    for tag in flop_tags[1:]:
        sg = extract_public_subgame(fine, public_tag=tag)
        r = solve_subgame(fine, sg, cur_a, player=0, method="maxmargin")
        assert r.safety_theorem_verified is True
        cur_a = r.spliced_profile
    ef_act = _player_exploitability(fine, 0, fine.certify_exploitability(cur_a).br_ev_p1, fine.certify_exploitability(cur_a))
    assert (r_one.blueprint_player_exploitability - ef_act) / r_one.blueprint_player_exploitability > 0.80


def test_enterprise_saas_general_sum_safe_subgame_recovers_exact_nash() -> None:
    """On general-sum Enterprise SaaS Renewal Round-2 `|quote_92`, `general_sum_safe` recovers
    exact full-game Nash Buyer EV (~5.0901) and drives Vendor deviation 0.3473 -> 0.0000 safely."""
    manifest = verify_provenance_manifest(EXT_DIR)
    saas = build_builtin_game("enterprise_saas_renewal", manifest=manifest)
    saas_bp, saas_cert, _ = solve_nash_auto(saas)
    hum = build_heuristic_baseline_strategy(saas)
    sg = extract_public_subgame(saas, public_tag="|quote_92", subgame_id="saas_quote_92")
    p0_imp = dict(saas_bp.p0)
    for iid in sg.infosets_p0:
        p0_imp[iid] = hum.p0[iid]
    bp_imp = StrategyProfile(p0=p0_imp, p1=saas_bp.p1)

    res = solve_subgame(saas, sg, bp_imp, player=0, method="general_sum_safe")
    assert res.safety_theorem_verified is True
    assert res.resolved_player_ev_vs_bp > res.blueprint_player_ev_vs_bp + 9.0
    assert abs(res.resolved_player_ev_vs_bp - saas_cert.ev_p0) < 1e-3
    assert res.resolved_player_exploitability < 1e-9


def test_subgame_http_endpoint_mcp_and_cli_roundtrip(tmp_path: Path) -> None:
    """End-to-end verification of HTTP POST /v3/game/resolve-subgame, MCP win_anygame_resolve_subgame,
    and CLI win-anygame resolve-subgame + HTTP 400 validation."""
    srv = EmperorShellServer("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/v3/game/resolve-subgame"
        body = json.dumps({
            "game_spec_ir": {"kind": "builtin", "game_id": "leduc_holdem"},
            "public_tag": "|K|kk/",
            "player": 0,
            "method": "reach_maxmargin",
            "blueprint_cfr_iterations": 20,
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["subgame_certificate"]["safety_theorem_verified"] is True
        rec_sha = data["response_sha256"]
        unsigned = {k: v for k, v in data.items() if k != "response_sha256"}
        comp = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        assert rec_sha == comp

        # Invalid method must return HTTP 400
        bad = json.dumps({
            "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
            "public_tag": ":c",
            "method": "invalid_algo",
        }).encode("utf-8")
        req_bad = urllib.request.Request(url, data=bad, headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_bad, timeout=10.0)
        assert exc_info.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()

    # MCP tool roundtrip
    mcp_resp = dispatch_mcp_message({
        "jsonrpc": "2.0",
        "id": 88,
        "method": "tools/call",
        "params": {
            "name": "win_anygame_resolve_subgame",
            "arguments": {
                "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
                "public_tag": ":c",
                "player": 0,
                "method": "reach_maxmargin",
            },
        },
    })
    assert mcp_resp is not None and mcp_resp["result"]["isError"] is False
    mcp_out = json.loads(mcp_resp["result"]["content"][0]["text"])
    assert mcp_out["subgame_certificate"]["safety_theorem_verified"] is True

    # CLI roundtrip
    receipt = tmp_path / "subgame_cli_receipt.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "win_anygame.cli",
            "resolve-subgame",
            "--game",
            "kuhn_poker",
            "--public-tag",
            ":c",
            "--player",
            "0",
            "--method",
            "reach_maxmargin",
            "--output",
            str(receipt),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["subgame_certificate"]["safety_theorem_verified"] is True
    assert receipt.exists()
    direct = handle_resolve_subgame_request({
        "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
        "public_tag": ":c",
        "player": 0,
        "method": "reach_maxmargin",
    })
    assert abs(
        direct["subgame_certificate"]["resolved_opp_br_ev"]
        - cli_out["subgame_certificate"]["resolved_opp_br_ev"]
    ) < 1e-8


def test_gen6_live_us_treasury_and_polymarket_provenance() -> None:
    """Cryptographically verify live US Treasury Fiscal Data and Polymarket read-only priors."""
    manifest = verify_provenance_manifest(EXT_DIR)
    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]

    assert macro_m["treasury_bills_pct"] is not None
    assert 0.1 <= float(macro_m["treasury_bills_pct"]) <= 15.0
    assert 0.85 <= float(macro_m["implied_annual_discount_factor"]) <= 0.999
    assert (EXT_DIR / "us_treasury_rates_raw.json").exists()

    assert macro_m["polymarket_active_markets_sampled"] >= 5
    assert float(macro_m["polymarket_total_24hr_volume_usd"]) > 100_000.0
    assert (EXT_DIR / "polymarket_macro_priors_raw.json").exists()
