"""Generation 5 Proof Runner: Exact Extensive-Form Strong Stackelberg Equilibrium (EF-SSE),
Behavioral-Space Perturbed CFR+ Deep-Tree Off-Path Refinement, and Live GPU/EU-TED Provenance.

Produces a SHA-256-sealed proof artifact at `artifacts/gen5_stackelberg_proof.json`
documenting:
1. Analytical von Stengel-Zamir / Conitzer-Sandholm Leadership Game (unique Nash 2.0 -> exact SSE 3.5, +75%).
2. Zero-Sum Minimax Equivalence Theorem on Kuhn Poker (SSE == Nash == -1/18).
3. Exact EF-SSE across all 6 commercial general-sum games (leader=0, plus leader=1 role-reversal
   on Enterprise SaaS Renewal and SLA Penalty Bargaining), verifying:
   - Follower exact DP best-response gap < 1e-9 on every game.
   - von Stengel-Zamir Leadership Value Theorem (u_L(SSE) >= u_L(Nash)) on every game.
   - Exact Value of Strategic Commitment (% lift over Nash).
4. Behavioral-Space eta-Perturbed CFR+ (Farina, Kroer & Sandholm 2017) deep-tree conditional
   regret reduction on Full Leduc Hold'em and Enterprise SaaS Renewal.
5. Expanded Live Public Provenance: Azure NVIDIA GPU Spot (A100/T4) + EU TED v3 CPV-72000000 IT tenders.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.registry import build_builtin_game
from win_anygame.kernel.compiler import compile_game_spec_ir
from win_anygame.kernel.efg import ExtensiveFormGame
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.general_sum_nash import solve_nash_auto
from win_anygame.solvers.refinement import (
    certify_sequential_rationality,
    solve_quasi_perfect_equilibrium,
)
from win_anygame.solvers.stackelberg import solve_stackelberg_equilibrium


def _build_von_stengel_zamir_leadership_game() -> ExtensiveFormGame:
    """Classic Conitzer-Sandholm / von Stengel-Zamir commitment leadership game.

    Top strictly dominates Bottom for Player 0 (2 > 1, 4 > 3), so (Top, Left) with
    payoffs (2, 1) is the UNIQUE Nash equilibrium. Under Strong Stackelberg commitment,
    committing to (0.5 Top, 0.5 Bottom) induces Follower to play Right, yielding exact
    Leader EV = 3.5 (+75.0% commitment lift).
    """
    return compile_game_spec_ir({
        "kind": "normal_form",
        "name": "von_stengel_zamir_leadership",
        "actions_p0": ["Top", "Bottom"],
        "actions_p1": ["Left", "Right"],
        "payoff_matrix": [[2.0, 4.0], [1.0, 3.0]],
        "payoff_matrix_p1": [[1.0, 0.0], [0.0, 1.0]],
    })


def _min_behavioral_prob(profile_dict: dict[str, Any]) -> float:
    mn = 1.0
    for probs in profile_dict.values():
        for v in probs:
            if float(v) < mn:
                mn = float(v)
    return mn


def main() -> None:
    t0 = time.perf_counter()
    manifest = verify_provenance_manifest(ROOT / "data" / "external")

    # 1. Analytical von Stengel-Zamir leadership proof
    vsz = _build_von_stengel_zamir_leadership_game()
    vsz_sse = solve_stackelberg_equilibrium(vsz, leader=0)

    # 2. Constant-sum minimax equivalence on Kuhn Poker
    kuhn = build_builtin_game("kuhn_poker")
    kuhn_sse = solve_stackelberg_equilibrium(kuhn, leader=0)

    # 3. Exact EF-SSE across all 6 commercial general-sum games
    commercial_targets: list[tuple[str, int, float]] = [
        ("enterprise_saas_renewal", 0, 30.0),
        ("enterprise_saas_renewal", 1, 30.0),
        ("cloud_spot_bidding_war", 0, 20.0),
        ("multi_vendor_sealed_bid_rfq", 0, 20.0),
        ("two_sided_marketplace_take_rate_duel", 0, 20.0),
        ("sla_penalty_bargaining", 0, 20.0),
        ("sla_penalty_bargaining", 1, 20.0),
        ("combinatorial_package_auction", 0, 20.0),
    ]
    commercial_sse: dict[str, Any] = {}
    for gid, leader, tlim in commercial_targets:
        game = build_builtin_game(gid, manifest=manifest)
        res = solve_stackelberg_equilibrium(game, leader=leader, time_limit_sec=tlim)
        key = f"{gid}__leader_p{leader}"
        commercial_sse[key] = res.to_dict()

    # 4. Deep-tree Behavioral-Space Perturbed CFR+ vs unperturbed Nash/QPE
    deep_tree_perturbed: dict[str, Any] = {}
    for gid, variant, iters, eta in (
        ("leduc_holdem", "dcfr", 1500, 1e-3),
        ("enterprise_saas_renewal", "pcfr_plus", 1200, 1e-3),
    ):
        g = build_builtin_game(gid) if gid == "leduc_holdem" else build_builtin_game(gid, manifest=manifest)
        p_unpert, _, _ = solve_nash_auto(g)
        r_unpert = certify_sequential_rationality(g, p_unpert)
        qp_gen4 = solve_quasi_perfect_equilibrium(g)
        cfr_pert = solve_cfr_plus(
            g,
            max_iterations=iters,
            target_epsilon=1e-9,
            variant=variant,
            check_every=iters,
            tremble_eps=eta,
        )
        r_pert = certify_sequential_rationality(g, cfr_pert.profile)
        span = max(g.payoff_span[0], g.payoff_span[1], 1.0)
        min_p = min(_min_behavioral_prob(cfr_pert.profile.p0), _min_behavioral_prob(cfr_pert.profile.p1))
        deep_tree_perturbed[gid] = {
            "variant": variant,
            "iterations": iters,
            "tremble_eps": eta,
            "unperturbed_nash_cond_regret": round(r_unpert.max_conditional_regret, 6),
            "gen4_qpe_cond_regret": round(qp_gen4.sequential_report.max_conditional_regret, 6),
            "perturbed_cfr_cond_regret": round(r_pert.max_conditional_regret, 6),
            "perturbed_cfr_rel_cond_regret": round(r_pert.max_conditional_regret / span, 6),
            "cond_regret_reduction_vs_unperturbed_x": round(
                r_unpert.max_conditional_regret / max(r_pert.max_conditional_regret, 1e-12), 2
            ),
            "perturbed_cfr_nash_exploitability": round(cfr_pert.certificate.max_exploitability, 6),
            "perturbed_cfr_rel_exploitability": round(cfr_pert.certificate.relative_exploitability, 6),
            "perturbed_cfr_off_path_infosets": [r_pert.off_path_infosets_p0, r_pert.off_path_infosets_p1],
            "min_behavioral_prob": min_p,
            "elapsed_seconds": round(cfr_pert.elapsed_seconds, 4),
        }

    # 5. Live Gen-5 expanded provenance snapshot
    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    rfq_m = manifest["sources"]["procurement_rfq"]["metrics"]
    expanded_prov = {
        "azure_cpu_paired_skus": cloud_m["paired_sku_count"],
        "azure_gpu_paired_skus": cloud_m.get("gpu_paired_sku_count", 0),
        "azure_gpu_mean_spot_discount_pct": cloud_m.get("gpu_mean_spot_discount_pct"),
        "azure_gpu_skus": [g["arm_sku"] for g in cloud_m.get("gpu_paired_skus", [])],
        "eu_ted_cpv72_sampled": rfq_m.get("eu_ted_cpv72_sampled", 0),
        "eu_ted_cpv72_total_notices": rfq_m.get("eu_ted_cpv72_total_notices", 0),
    }

    all_leadership_ok = (
        vsz_sse.leadership_theorem_verified
        and kuhn_sse.leadership_theorem_verified
        and all(v["leadership_theorem_verified"] for v in commercial_sse.values())
    )
    all_follower_ok = (
        vsz_sse.follower_rational_verified
        and kuhn_sse.follower_rational_verified
        and all(v["follower_rational_verified"] for v in commercial_sse.values())
    )
    max_follower_gap = max(
        [vsz_sse.follower_br_gap, kuhn_sse.follower_br_gap]
        + [float(v["follower_br_gap"]) for v in commercial_sse.values()]
    )

    report: dict[str, Any] = {
        "schema_version": "win-anygame.gen5-proof.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
        "external_provenance_manifest_sha256": manifest["manifest_sha256"],
        "summary": {
            "von_stengel_zamir_exact_3_5": abs(vsz_sse.leader_sse_ev - 3.5) < 1e-9,
            "kuhn_minimax_equivalence": abs(kuhn_sse.leader_sse_ev - (-1.0 / 18.0)) < 1e-9,
            "all_leadership_theorem_verified": all_leadership_ok,
            "all_follower_rational_verified": all_follower_ok,
            "max_follower_br_gap": max_follower_gap,
            "leduc_cond_regret_reduction_x": deep_tree_perturbed["leduc_holdem"]["cond_regret_reduction_vs_unperturbed_x"],
            "saas_cond_regret_reduction_x": deep_tree_perturbed["enterprise_saas_renewal"]["cond_regret_reduction_vs_unperturbed_x"],
            "azure_gpu_paired_skus": expanded_prov["azure_gpu_paired_skus"],
            "eu_ted_cpv72_total_notices": expanded_prov["eu_ted_cpv72_total_notices"],
        },
        "von_stengel_zamir_leadership": vsz_sse.to_dict(),
        "kuhn_poker_minimax_stackelberg": kuhn_sse.to_dict(),
        "commercial_stackelberg_equilibria": commercial_sse,
        "deep_tree_perturbed_cfr": deep_tree_perturbed,
        "expanded_live_provenance": expanded_prov,
    }
    raw = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out = ROOT / "artifacts" / "gen5_stackelberg_proof.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "saved_to": str(out),
        "receipt_sha256": report["receipt_sha256"],
        "summary": report["summary"],
        "commercial_lifts_pct": {k: v["commitment_lift_pct"] for k, v in commercial_sse.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
