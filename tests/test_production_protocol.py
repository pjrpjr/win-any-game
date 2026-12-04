"""Generation 3 Production Protocol Tests: *CLI_CMD, HTTP/JSON v3 endpoints, Stdio MCP,
Zero-Trust Receipt Verification, Multi-Region Provenance, and Guardrail Auditor.
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.error
import urllib.request
import sys
from pathlib import Path

import pytest

from win_anygame.api.server import EmperorShellServer
from win_anygame.data.harvester import verify_provenance_manifest

ROOT = Path(__file__).resolve().parents[1]
CLI_CMD = [sys.executable, "-m", "win_anygame.cli"]
PYTHON = sys.executable


def test_cli_list_games_and_verify_provenance() -> None:
    """Installed `win-anygame` CLI must list all 8 games and verify multi-region external provenance."""
    r1 = subprocess.run([*CLI_CMD, "list-games", "--json"], capture_output=True, text=True, check=True)
    payload = json.loads(r1.stdout)
    assert payload["count"] == 8
    ids = {g["game_id"] for g in payload["games"]}
    assert {
        "kuhn_poker",
        "leduc_holdem",
        "enterprise_saas_renewal",
        "multi_vendor_sealed_bid_rfq",
        "cloud_spot_bidding_war",
        "two_sided_marketplace_take_rate_duel",
        "sla_penalty_bargaining",
        "combinatorial_package_auction",
    } == ids

    r2 = subprocess.run([*CLI_CMD, "verify-provenance"], capture_output=True, text=True, check=True)
    vp = json.loads(r2.stdout)
    assert vp["verified"] is True
    assert len(vp["manifest_sha256"]) == 64

    # Verify multi-region Azure provenance depth (>= 16 paired SKUs across >= 2 global regions)
    manifest = verify_provenance_manifest(ROOT / "data" / "external")
    az = manifest["sources"]["cloud_spot"]["metrics"]
    assert az["paired_sku_count"] >= 16
    assert len(az["regions"]) >= 2


def test_cli_solve_and_zero_trust_receipt_verification_with_tamper_rejection(tmp_path: Path) -> None:
    """`win-anygame solve` emits a SHA-256-sealed receipt; `verify-receipt` passes genuine & rejects 1-byte tamper."""
    out_file = tmp_path / "saas_receipt.json"
    r_solve = subprocess.run(
        [*CLI_CMD, "solve", "--game", "enterprise_saas_renewal", "--output", str(out_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(r_solve.stdout)
    assert summary["proof_valid"] is True
    assert summary["exploitability_epsilon"] < 1e-12
    assert out_file.exists()

    # Independent zero-trust verification MUST succeed and re-verify strategy exploitability
    r_ver = subprocess.run([*CLI_CMD, "verify-receipt", str(out_file)], capture_output=True, text=True, check=True)
    ver = json.loads(r_ver.stdout)
    assert ver["verified"] is True
    assert ver["independent_strategy_reverification"]["proof_valid"] is True
    assert ver["independent_strategy_reverification"]["max_exploitability"] < 1e-12

    # Tamper 1 field in receipt -> verify-receipt MUST exit non-zero!
    tampered = json.loads(out_file.read_text(encoding="utf-8"))
    tampered["exploitability_epsilon"] = float(tampered["exploitability_epsilon"]) + 1e-6
    tampered_path = tmp_path / "tampered_receipt.json"
    tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    r_bad = subprocess.run([*CLI_CMD, "verify-receipt", str(tampered_path)], capture_output=True, text=True)
    assert r_bad.returncode != 0


def test_cli_solve_custom_declarative_spec_file(tmp_path: Path) -> None:
    """CLI solves an external declarative GameSpecIR JSON file cleanly."""
    spec_path = tmp_path / "custom_duel.json"
    spec_path.write_text(
        json.dumps({
            "game_spec_ir": {
                "kind": "normal_form",
                "name": "cli_custom_pricing_duel",
                "actions_p0": ["Premium", "Discount"],
                "actions_p1": ["Premium", "Discount"],
                "payoff_matrix": [[5.0, 1.0], [6.0, 2.0]],
                "payoff_matrix_p1": [[5.0, 6.0], [1.0, 2.0]],
            }
        }),
        encoding="utf-8",
    )
    out_path = tmp_path / "custom_out.json"
    subprocess.run([*CLI_CMD, "solve", "--spec", str(spec_path), "--output", str(out_path)], check=True, capture_output=True)
    r_ver = subprocess.run([*CLI_CMD, "verify-receipt", str(out_path)], capture_output=True, text=True, check=True)
    assert json.loads(r_ver.stdout)["verified"] is True


def test_http_v3_discovery_schema_and_independent_verify_endpoint() -> None:
    """Verify GET /v3/games, GET /v3/schema, POST /v3/game/solve (response_sha256), and POST /v3/game/verify."""
    server = EmperorShellServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v3/games", timeout=10) as resp:
            assert resp.status == 200
            games_body = json.loads(resp.read().decode("utf-8"))
            assert games_body["count"] == 8

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v3/schema", timeout=10) as resp:
            assert resp.status == 200
            schema = json.loads(resp.read().decode("utf-8"))
            assert "POST /v3/game/solve" in schema["endpoints"]
            assert "POST /v3/game/verify" in schema["endpoints"]

        # Solve Kuhn Poker via HTTP
        solve_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/solve",
            data=json.dumps({"game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"}}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(solve_req, timeout=15) as resp:
            solved = json.loads(resp.read().decode("utf-8"))
        assert len(solved["response_sha256"]) == 64
        assert solved["formal_proof_receipt"]["proof_valid"] is True

        # Independently verify the returned Nash profile via POST /v3/game/verify
        ver_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/verify",
            data=json.dumps({
                "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
                "strategy_profile": solved["nash_mixed_strategy"],
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(ver_req, timeout=15) as resp:
            verified = json.loads(resp.read().decode("utf-8"))
        assert verified["formal_proof_receipt"]["proof_valid"] is True
        assert verified["exploitability_epsilon"] < 1e-11

        # Deliberately corrupt strategy (always fold with K) -> POST /v3/game/verify MUST reject!
        bad_strat = json.loads(json.dumps(solved["nash_mixed_strategy"]))
        bad_strat["player_1"]["P1:K:b"] = {"fold": 1.0, "call": 0.0}
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v3/game/verify",
            data=json.dumps({
                "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
                "strategy_profile": bad_strat,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(bad_req, timeout=15) as resp:
            bad_ver = json.loads(resp.read().decode("utf-8"))
        assert bad_ver["formal_proof_receipt"]["proof_valid"] is False
        assert bad_ver["exploitability_epsilon"] > 0.1
    finally:
        server.shutdown()
        server.server_close()


def test_stdio_mcp_jsonrpc_server_end_to_end() -> None:
    """Verify `win-anygame mcp` Stdio JSON-RPC 2.0 protocol: initialize, tools/list, tools/call."""
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "win_anygame_verify_provenance", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "win_anygame_solve",
                "arguments": {"game_spec_ir": {"kind": "builtin", "game_id": "combinatorial_package_auction"}},
            },
        },
    ]
    stdin_payload = "\n".join(json.dumps(m) for m in messages) + "\n"
    proc = subprocess.run([*CLI_CMD, "mcp"], input=stdin_payload, capture_output=True, text=True, check=True, timeout=30)
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 4  # 4 responses (notification produces no response)
    assert lines[0]["id"] == 1 and lines[0]["result"]["serverInfo"]["name"] == "win-anygame-mcp"
    tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
    assert {
        "win_anygame_list_games",
        "win_anygame_solve",
        "win_anygame_verify",
        "win_anygame_verify_provenance",
        "win_anygame_stackelberg",
        "win_anygame_resolve_subgame",
        "win_anygame_solve_nplayer",
        "win_anygame_efce_welfare",
        "win_anygame_tmecor",
        "win_anygame_persuasion",
        "win_anygame_mechanism_design",
        "win_anygame_cooperative_matching",
        "win_anygame_stochastic_game",
        "win_anygame_congestion_routing",
        "win_anygame_bargaining_markets",
        "win_anygame_contract_theory",
    } == tool_names

    prov_res = json.loads(lines[2]["result"]["content"][0]["text"])
    assert prov_res["verified"] is True

    solve_res = json.loads(lines[3]["result"]["content"][0]["text"])
    assert solve_res["exploitability_epsilon"] < 1e-12
    assert solve_res["formal_proof_receipt"]["proof_valid"] is True


def test_guardrail_and_secret_leak_auditor_passes_zero_violations() -> None:
    """Static + cryptographic guardrail audit script must exit 0 with 0 violations."""
    r = subprocess.run(
        [PYTHON, str(ROOT / "scripts" / "verify_guardrails.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    rep = json.loads(r.stdout)
    assert rep["audit_passed"] is True
    assert rep["violations_count"] == 0
    assert rep["files_scanned"] >= 15
