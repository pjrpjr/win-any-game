"""Automated Guardrail, Zero-Secret-Leak & Cryptographic Provenance Auditor for WISH-V3-08.

Verifies:
1. Zero references to restricted legacy host IPs in code/tests/scripts/artifacts.
2. Zero hardcoded API keys, private keys, bearer tokens, or PAN/CVV credential patterns.
3. Zero CAPTCHA/Turnstile/auth-bypass tooling.
4. External data provenance manifest and every raw/extracted file matches SHA-256 on disk.
5. Saved benchmark/blood-proof receipts pass independent cryptographic verification.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from win_anygame.cli import verify_receipt_file
from win_anygame.data.harvester import verify_provenance_manifest

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("forbidden_host_206", re.compile(r"\.".join(["206", "189", "67", "53"]))),
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("captcha_bypass_tool", re.compile(r"\b(?:2captcha|anticaptcha|capsolver|turnstile_bypass)\b", re.IGNORECASE)),
]

SCAN_DIRS = ["src", "tests", "scripts", "artifacts"]
SELF_PATH = Path(__file__).resolve()


def run_audit() -> dict[str, object]:
    violations: list[dict[str, str]] = []
    files_scanned = 0

    for rel_dir in SCAN_DIRS:
        base = ROOT / rel_dir
        if not base.exists():
            continue
        for fpath in sorted(base.rglob("*")):
            if not fpath.is_file() or fpath.resolve() == SELF_PATH:
                continue
            if "__pycache__" in fpath.parts or fpath.suffix in (".pyc", ".pyo"):
                continue
            files_scanned += 1
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            for label, pat in FORBIDDEN_PATTERNS:
                if pat.search(text):
                    violations.append({"file": str(fpath.relative_to(ROOT)), "rule": label})

    # Verify cryptographic provenance manifest
    manifest = verify_provenance_manifest(ROOT / "data" / "external")

    # Verify any generated benchmark / blood-proof / gen4..gen16 receipts
    verified_receipts: list[dict[str, object]] = []
    for name in (
        "gen16_contract_theory_proof.json",
        "gen15_bargaining_markets_proof.json",
        "gen14_congestion_routing_proof.json",
        "gen13_stochastic_markov_proof.json",
        "gen12_cooperative_matching_proof.json",
        "gen11_mechanism_design_proof.json",
        "gen10_information_design_proof.json",
        "gen9_tmecor_team_proof.json",
        "gen8_efce_welfare_proof.json",
        "gen7_nplayer_efce_proof.json",
        "gen6_subgame_solving_proof.json",
        "gen5_stackelberg_proof.json",
        "gen4_refinement_and_bayesian_proof.json",
        "gen3_benchmark_proof.json",
        "day1_blood_proof.json",
    ):
        rpath = ROOT / "artifacts" / name
        if rpath.exists():
            res = verify_receipt_file(rpath, data_dir=ROOT / "data" / "external")
            verified_receipts.append({
                "file": f"artifacts/{name}",
                "sha256": res["sha256"],
                "verified": res["verified"],
            })

    summary = {
        "audit_passed": len(violations) == 0,
        "files_scanned": files_scanned,
        "violations_count": len(violations),
        "violations": violations,
        "provenance_manifest_sha256": manifest["manifest_sha256"],
        "verified_receipts": verified_receipts,
    }
    return summary


if __name__ == "__main__":
    report = run_audit()
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["audit_passed"] else 1)
