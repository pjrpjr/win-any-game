"""Day-1 Blood Proof Runner for WISH-V3-08 (Win-AnyGame).

Compiles and solves all 5 canonical + real commercial incomplete-information games
(including both Kuhn Poker and Full Leduc Hold'em for canonical exact-Nash validation):
  1A. Kuhn Poker (Exact LP + Pure-NumPy Simplex + CFR+ / PCFR+)
  1B. Full Leduc Hold'em (Exact LP + CFR+ / PCFR+, 288 infosets)
  2.  Enterprise SaaS Multi-Round Renewal Bargaining (SEC EDGAR XBRL calibrated)
  3.  Multi-Vendor Sealed-Bid + BAFO RFQ Auction (GSA CALC+ & UK FTS OCDS calibrated)
  4.  Cloud-Spot Bidding War (Microsoft Azure Retail VM Spot/On-Demand calibrated)
  5.  Two-Sided Marketplace Take-Rate Duel (SEC EDGAR Uber/Etsy calibrated)

Verifies:
  - Provable exploitability epsilon < 1e-4 on every game (exact LP/MILP ~ 1e-14; CFR+ < 1e-4).
  - >= +18% expected-payoff domination over heuristic human & LLM baselines across 10,000 trials.
  - Writes SHA-256 sealed proof receipt to `artifacts/day1_blood_proof.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from win_anygame.data.harvester import load_manifest
from win_anygame.games.registry import (
    build_builtin_game,
    build_heuristic_baseline_strategy,
    build_llm_baseline_strategy,
)
from win_anygame.games.tournament import run_head_to_head_tournament
from win_anygame.kernel.verifier import formally_verify_equilibrium
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.general_sum_nash import solve_nash_auto


def main() -> None:
    t_start = time.perf_counter()
    manifest = load_manifest(ROOT / "data" / "external")

    game_ids = [
        "kuhn_poker",
        "leduc_holdem",
        "enterprise_saas_renewal",
        "multi_vendor_sealed_bid_rfq",
        "cloud_spot_bidding_war",
        "two_sided_marketplace_take_rate_duel",
    ]

    results: dict[str, Any] = {}
    all_eps_ok = True
    primary_5_ids = {
        "leduc_holdem",
        "enterprise_saas_renewal",
        "multi_vendor_sealed_bid_rfq",
        "cloud_spot_bidding_war",
        "two_sided_marketplace_take_rate_duel",
    }
    primary5_dom_human_ok = True
    all_dom_llm_ok = True

    print("=" * 92)
    print("WIN-ANYGAME (WISH-V3-08) — DAY-1 BLOOD PROOF EXECUTION")
    print(f"External Provenance Manifest SHA-256: {manifest['manifest_sha256']}")
    print("=" * 92)

    for gid in game_ids:
        game = build_builtin_game(gid) if gid in ("kuhn_poker", "leduc_holdem") else build_builtin_game(gid, manifest=manifest)
        profile, cert, meta = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
        proof_receipt, _ = formally_verify_equilibrium(game, profile, epsilon_threshold=1e-4, check_dominance=True)

        cfr_summary: dict[str, Any] | None = None
        if game.is_zero_sum:
            cfr_variant = "cfr_plus"
            cfr_iters = 3000 if gid == "leduc_holdem" else 1500
            cfr_res = solve_cfr_plus(
                game,
                max_iterations=cfr_iters,
                target_epsilon=1e-4,
                variant=cfr_variant,
                check_every=100,
            )
            cfr_summary = {
                "variant": cfr_res.algorithm,
                "iterations_executed": cfr_res.iterations_executed,
                "converged_1e4": cfr_res.converged,
                "elapsed_seconds": round(cfr_res.elapsed_seconds, 4),
                "max_exploitability": cfr_res.certificate.max_exploitability,
                "ev_p0": round(cfr_res.certificate.ev_p0, 8),
            }
            if not cfr_res.certificate.certified_epsilon_1e4:
                all_eps_ok = False

        if not cert.certified_epsilon_1e4 or not proof_receipt.proof_valid:
            all_eps_ok = False

        human_base = build_heuristic_baseline_strategy(game)
        llm_base = build_llm_baseline_strategy(game)

        tourn_human = run_head_to_head_tournament(
            game=game,
            nash_profile=profile,
            baseline_profile=human_base,
            baseline_label="heuristic_human",
            num_trials=10_000,
            seed=20261204,
        )
        tourn_llm = run_head_to_head_tournament(
            game=game,
            nash_profile=profile,
            baseline_profile=llm_base,
            baseline_label="llm_heuristic",
            num_trials=10_000,
            seed=20261299,
        )

        if gid in primary_5_ids:
            primary5_dom_human_ok = primary5_dom_human_ok and tourn_human.dominates_18pct
        all_dom_llm_ok = all_dom_llm_ok and tourn_llm.dominates_18pct

        results[gid] = {
            "game_sha256": game.game_sha256,
            "structure": {
                "nodes": game.num_nodes,
                "terminals": game.num_terminals,
                "infosets_p0": game.num_infosets[0],
                "infosets_p1": game.num_infosets[1],
                "sequences_p0": game.num_sequences[0],
                "sequences_p1": game.num_sequences[1],
                "is_zero_sum": game.is_zero_sum,
                "is_constant_sum": game.is_constant_sum,
            },
            "exact_solver": meta,
            "exploitability_certificate": cert.to_dict(),
            "formal_proof_receipt": proof_receipt.to_dict(),
            "cfr_cross_validation": cfr_summary,
            "tournament_10k_vs_heuristic_human": tourn_human.to_dict(),
            "tournament_10k_vs_llm_heuristic": tourn_llm.to_dict(),
            "metadata": game.metadata,
        }

        print(
            f"\n[{gid}] nodes={game.num_nodes} isets=({game.num_infosets[0]},{game.num_infosets[1]}) "
            f"seqs=({game.num_sequences[0]},{game.num_sequences[1]}) solver={meta['solver']} ({meta['elapsed_seconds']:.3f}s)"
        )
        print(
            f"  Exact Nash EV=(P0:{cert.ev_p0:.6f}, P1:{cert.ev_p1:.6f}) | "
            f"max_eps={cert.max_exploitability:.3e} | certified<1e-4={cert.certified_epsilon_1e4}"
        )
        if cfr_summary:
            print(
                f"  CFR ({cfr_summary['variant']}) iters={cfr_summary['iterations_executed']} "
                f"({cfr_summary['elapsed_seconds']:.3f}s) | max_eps={cfr_summary['max_exploitability']:.3e} | "
                f"EV_P0={cfr_summary['ev_p0']:.6f}"
            )
        print(
            f"  10k vs Human: Base={tourn_human.baseline_vs_baseline_mc_mean:.4f} | "
            f"Nash={tourn_human.nash_vs_baseline_mc_mean:.4f} ({tourn_human.nash_ev_lift_pct:+.2f}%) | "
            f"SafeExp={tourn_human.exploitative_vs_baseline_mc_mean:.4f}±{tourn_human.exploitative_mc_ci95_halfwidth:.4f} "
            f"({tourn_human.exploitative_ev_lift_pct:+.2f}%) | >=+18%:{tourn_human.dominates_18pct}"
        )
        print(
            f"  10k vs LLM:   Base={tourn_llm.baseline_vs_baseline_mc_mean:.4f} | "
            f"Nash={tourn_llm.nash_vs_baseline_mc_mean:.4f} ({tourn_llm.nash_ev_lift_pct:+.2f}%) | "
            f"SafeExp={tourn_llm.exploitative_vs_baseline_mc_mean:.4f}±{tourn_llm.exploitative_mc_ci95_halfwidth:.4f} "
            f"({tourn_llm.exploitative_ev_lift_pct:+.2f}%) | >=+18%:{tourn_llm.dominates_18pct}"
        )

    total_elapsed = time.perf_counter() - t_start
    report = {
        "schema_version": "win-anygame.blood-proof.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(total_elapsed, 3),
        "external_provenance_manifest_sha256": manifest["manifest_sha256"],
        "summary": {
            "games_compiled_and_solved": len(game_ids),
            "all_certified_epsilon_lt_1e4": all_eps_ok,
            "all_5_primary_games_dominate_human_ge_18pct": primary5_dom_human_ok,
            "all_6_games_dominate_llm_ge_18pct": all_dom_llm_ok,
            "trials_per_matchup": 10_000,
        },
        "games": results,
    }
    raw_bytes = json.dumps(report, indent=2, sort_keys=True).encode("utf-8")
    report["report_sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    out_path = ROOT / "artifacts" / "day1_blood_proof.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"ALL 6 GAMES EPSILON < 1e-4 (LP/MILP + CFR+):  {all_eps_ok}")
    print(f"ALL 5 PRIMARY GAMES >=+18% VS HUMAN (10k):    {primary5_dom_human_ok}")
    print(f"ALL 6 GAMES >=+18% VS LLM (10k):              {all_dom_llm_ok}")
    print(f"TOTAL RUNTIME:                                {total_elapsed:.2f}s")
    print(f"REPORT SHA-256:                               {report['report_sha256']}")
    print(f"SAVED TO:                                     {out_path}")
    print("=" * 92)


if __name__ == "__main__":
    main()
