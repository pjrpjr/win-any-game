"""Generation 4 Proof Runner: Quasi-Perfect Off-Path Refinement & Online Bayesian Safe Adaptation.

Produces a SHA-256-sealed proof artifact at `artifacts/gen4_refinement_and_bayesian_proof.json`
documenting:
1. Entry-Deterrence non-credible threat elimination: BEFORE (plain MILP) vs AFTER (Quasi-Perfect).
2. All 8 registered games: Nash exploitability, singleton subgame regret, BEFORE/AFTER off-path
   conditional regret, and EV vs heuristic human baseline.
3. Zero-knowledge Online Dirichlet-Bayesian Safe Adaptation (Leduc, Cloud-Spot, RFQ) +
   Adversarial Bait-and-Switch survival advantage over Naive Unconstrained Online BR.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.registry import GAME_REGISTRY, build_builtin_game, build_heuristic_baseline_strategy
from win_anygame.kernel.compiler import compile_game_spec_ir
from win_anygame.kernel.efg import StrategyProfile
from win_anygame.solvers.general_sum_nash import solve_nash_auto
from win_anygame.solvers.online_bayesian import (
    simulate_bait_and_switch_attack,
    simulate_online_adaptation,
)
from win_anygame.solvers.refinement import (
    certify_sequential_rationality,
    solve_quasi_perfect_equilibrium,
)


def main() -> None:
    manifest = verify_provenance_manifest(ROOT / "data" / "external")

    # 1. Entry Deterrence non-credible threat BEFORE vs AFTER
    entry = compile_game_spec_ir({
        "kind": "extensive_tree",
        "name": "entry_noncredible_threat",
        "root": {
            "type": "decision",
            "player": 0,
            "infoset": "Entrant:decide",
            "actions": {
                "stay_out": {"type": "terminal", "payoffs": [0.0, 10.0]},
                "enter": {
                    "type": "decision",
                    "player": 1,
                    "infoset": "Incumbent:respond",
                    "actions": {
                        "accommodate": {"type": "terminal", "payoffs": [2.0, 2.0]},
                        "fight": {"type": "terminal", "payoffs": [-2.0, -1.0]},
                    },
                },
            },
        },
    })
    p_plain, _, _ = solve_nash_auto(entry, method="milp", milp_objective="max_welfare")
    seq_plain = certify_sequential_rationality(entry, p_plain)
    qp_entry = solve_quasi_perfect_equilibrium(entry)

    # 2. All 8 registered games BEFORE vs AFTER off-path refinement
    refinement_audit: dict[str, Any] = {}
    for gid in GAME_REGISTRY:
        g = build_builtin_game(gid) if gid in ("kuhn_poker", "leduc_holdem") else build_builtin_game(gid, manifest=manifest)
        p_base, _, _ = solve_nash_auto(g)
        r_before = certify_sequential_rationality(g, p_base)
        qp = solve_quasi_perfect_equilibrium(g)
        human = build_heuristic_baseline_strategy(g)
        ev_before, _ = g.evaluate_sequence_form(StrategyProfile(p_base.p0, human.p1))
        ev_after, _ = g.evaluate_sequence_form(StrategyProfile(qp.profile.p0, human.p1))
        refinement_audit[gid] = {
            "solver": qp.solver,
            "nash_max_exploitability": qp.nash_certificate.max_exploitability,
            "off_path_infosets": [qp.sequential_report.off_path_infosets_p0, qp.sequential_report.off_path_infosets_p1],
            "before_max_cond_regret": round(r_before.max_conditional_regret, 6),
            "after_max_cond_regret": qp.sequential_report.max_conditional_regret,
            "singleton_subgame_max_regret": qp.sequential_report.singleton_subgame_max_regret,
            "sequentially_rational_1e4": qp.sequential_report.sequentially_rational_1e4,
            "ev_vs_human_before": round(ev_before, 6),
            "ev_vs_human_after": round(ev_after, 6),
        }

    # 3. Online Dirichlet-Bayesian Safe Adaptation + Bait-and-Switch survival
    online_results: dict[str, Any] = {}
    for gid, budget in (
        ("leduc_holdem", 0.25),
        ("cloud_spot_bidding_war", 8.0),
        ("multi_vendor_sealed_bid_rfq", 2.0),
    ):
        g = build_builtin_game(gid) if gid == "leduc_holdem" else build_builtin_game(gid, manifest=manifest)
        qp = solve_quasi_perfect_equilibrium(g)
        human = build_heuristic_baseline_strategy(g)
        ad = simulate_online_adaptation(
            g, 0, qp.profile, human.p1, max_exploitability_budget=budget, n_episodes=500, resolve_every=25, seed=42
        )
        bs = simulate_bait_and_switch_attack(
            g, 0, qp.profile, human.p1, max_exploitability_budget=budget, bait_episodes=200, seed=99
        )
        online_results[gid] = {
            "online_adaptation": ad.to_dict(),
            "bait_and_switch_attack": bs.to_dict(),
        }

    report: dict[str, Any] = {
        "schema_version": "win-anygame.gen4-proof.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_provenance_manifest_sha256": manifest["manifest_sha256"],
        "entry_deterrence_noncredible_threat": {
            "before_entrant_stay_out_prob": round(float(p_plain.p0["Entrant:decide"][0]), 6),
            "before_incumbent_fight_prob": round(float(p_plain.p1["Incumbent:respond"][1]), 6),
            "before_singleton_regret": round(seq_plain.singleton_subgame_max_regret, 6),
            "after_entrant_enter_prob": round(float(qp_entry.profile.p0["Entrant:decide"][1]), 6),
            "after_incumbent_accommodate_prob": round(float(qp_entry.profile.p1["Incumbent:respond"][0]), 6),
            "after_singleton_regret": qp_entry.sequential_report.singleton_subgame_max_regret,
            "after_nash_exploitability": qp_entry.nash_certificate.max_exploitability,
        },
        "eight_game_refinement_audit": refinement_audit,
        "online_bayesian_safe_adaptation": online_results,
    }
    raw = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out = ROOT / "artifacts" / "gen4_refinement_and_bayesian_proof.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "saved_to": str(out),
        "receipt_sha256": report["receipt_sha256"],
        "entry_threat_eliminated": report["entry_deterrence_noncredible_threat"]["after_singleton_regret"] == 0.0,
        "all_8_singleton_subgame_regret_zero": all(
            v["singleton_subgame_max_regret"] < 1e-9 for v in refinement_audit.values()
        ),
        "leduc_bait_switch_advantage": online_results["leduc_holdem"]["bait_and_switch_attack"]["safety_advantage_over_naive_br"],
        "cloud_online_capture_pct": online_results["cloud_spot_bidding_war"]["online_adaptation"]["oracle_lift_captured_pct"],
    }, indent=2))


if __name__ == "__main__":
    main()
