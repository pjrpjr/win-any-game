"""Generation 6 Proof Runner: Real-Time Safe Nested Subgame Solving (Burch 2014 / Moravcik 2016 / Brown & Sandholm 2017)
and Live US Treasury + Polymarket Macro Provenance.

Produces a SHA-256-sealed proof artifact at `artifacts/gen6_subgame_solving_proof.json` documenting:
1. Burch-Johanson-Bowling / Brown-Sandholm Counterexample:
   - Unsafe Bayesian subgame solving blows up exploitability 0.30 -> 1.50 (-400%).
   - Resolve & Maxmargin guarantee zero increase (0.30 -> 0.30).
   - Reach-Maxmargin unlocks trunk gift g(L)=0.30 to recover EXACT 0.000000 Nash (+100%).
2. Full Leduc Hold'em (1,936 nodes, 15 exact closed Flop Public Subgames):
   - Exact Nash blueprint (0.0000): Unsafe destroys Nash (0.0 -> 0.078969, 4 safety violations),
     while Resolve, Maxmargin, and Reach-Maxmargin preserve EXACT 0.000000 (0 violations).
   - Coarse 20-iter CFR+ blueprint (0.1964): Unsafe violates safety, while Reach-Maxmargin slashes
     full-game exploitability by >54% (0.1964 -> 0.0889) with 0 violations in ~15ms/subgame.
3. Nested Fine-Action Subgame Refinement (Coarse Leduc flop_max_raises=1 -> Full Leduc flop_max_raises=2):
   - Unlocks missing flop re-raise actions in real time without re-solving the preflop trunk,
     slashing exploitability by 86.7% (1.1343 -> 0.1510) with 0 safety violations in ~12ms/subgame.
4. General-Sum Commercial Safe Subgame Refinement (Enterprise SaaS Renewal Round-2 `|quote_92`):
   - `general_sum_safe` recovers exact full-game Nash Buyer EV (-5.1739 -> +5.0901) and drives
     Vendor deviation 0.3473 -> 0.0000 in ~10ms (~55x faster than Unsafe MILP which worsens Vendor delta).
5. Expanded Live Public Provenance: US Treasury Fiscal Data (4.014% T-Bill -> gamma=0.9614) +
   Polymarket Gamma read-only prediction market priors ($10.35M 24h volume across 10 active markets).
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
from win_anygame.games.canonical_poker import build_leduc_holdem
from win_anygame.games.registry import build_builtin_game, build_heuristic_baseline_strategy
from win_anygame.kernel.efg import ExtensiveFormGame, StrategyProfile
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.general_sum_nash import solve_nash_auto
from win_anygame.solvers.sequence_lp import solve_zero_sum_lp
from win_anygame.solvers.subgame import (
    _player_exploitability,
    build_burch_unsafe_subgame_counterexample,
    extract_public_subgame,
    lift_coarse_strategy_to_fine_game,
    solve_subgame,
)


def _leduc_flop_tags(leduc: ExtensiveFormGame) -> list[str]:
    tags: list[str] = []
    for iset in leduc.infosets_by_player[0]:
        parts = iset.infoset_id.split("|")
        if parts[1] != "-" and parts[2].endswith("/"):
            tag = f"|{parts[1]}|{parts[2]}"
            if tag not in tags:
                tags.append(tag)
    return tags


def _run_leduc_continual_suite(
    leduc: ExtensiveFormGame,
    init_profile: StrategyProfile,
    flop_tags: list[str],
    methods: tuple[str, ...] = ("unsafe", "resolve", "maxmargin", "reach_maxmargin"),
) -> dict[str, Any]:
    c_init = leduc.certify_exploitability(init_profile)
    e_init = _player_exploitability(leduc, 0, c_init.br_ev_p1, c_init)
    out: dict[str, Any] = {
        "initial_p0_exploitability": round(e_init, 8),
        "num_flop_subgames": len(flop_tags),
        "methods": {},
    }
    for m in methods:
        cur = init_profile
        tot_t = 0.0
        violations = 0
        for tag in flop_tags:
            sg = extract_public_subgame(leduc, public_tag=tag, subgame_id=f"flop{tag}")
            r = solve_subgame(leduc, sg, cur, player=0, method=m)  # type: ignore[arg-type]
            cur = r.spliced_profile
            tot_t += r.elapsed_seconds
            if not r.safety_theorem_verified:
                violations += 1
        c_fin = leduc.certify_exploitability(cur)
        e_fin = _player_exploitability(leduc, 0, c_fin.br_ev_p1, c_fin)
        red_pct = ((e_init - e_fin) / e_init * 100.0) if e_init > 1e-12 else (0.0 if e_fin <= 1e-9 else -999.0)
        out["methods"][m] = {
            "final_p0_exploitability": round(e_fin, 8),
            "exploitability_delta": round(e_fin - e_init, 8),
            "exploitability_reduction_pct": round(red_pct, 2),
            "safety_violations": violations,
            "all_steps_safe": violations == 0,
            "total_elapsed_seconds": round(tot_t, 4),
            "avg_ms_per_subgame": round((tot_t / len(flop_tags)) * 1000.0, 2),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    manifest = verify_provenance_manifest(ROOT / "data" / "external")

    # 1. Burch-Johanson-Bowling / Brown-Sandholm Unsafe-vs-Safe Counterexample
    g_b, bp_b, sg_b = build_burch_unsafe_subgame_counterexample()
    burch_results: dict[str, Any] = {}
    for m in ("unsafe", "resolve", "maxmargin", "reach_maxmargin"):
        r = solve_subgame(g_b, sg_b, bp_b, player=0, method=m)  # type: ignore[arg-type]
        entry = r.to_dict()
        entry["resolved_p0_sub_probs"] = [round(float(x), 6) for x in r.subgame_strategy["P0:sub"]]
        burch_results[m] = entry

    # 2. Full Leduc Hold'em (15 closed Flop Public Subgames): Exact Nash & Coarse 20-iter CFR+
    leduc = build_leduc_holdem(flop_max_raises=2)
    flop_tags = _leduc_flop_tags(leduc)

    leduc_nash = solve_zero_sum_lp(leduc).profile
    leduc_nash_suite = _run_leduc_continual_suite(leduc, leduc_nash, flop_tags)

    leduc_coarse_cfr = solve_cfr_plus(
        leduc, max_iterations=20, target_epsilon=1e-9, variant="cfr_plus", check_every=20
    ).profile
    leduc_coarse_cfr_suite = _run_leduc_continual_suite(leduc, leduc_coarse_cfr, flop_tags)

    # 3. Nested Fine-Action Subgame Refinement (Coarse Flop max_raises=1 -> Full Leduc max_raises=2)
    leduc_coarse_act = build_leduc_holdem(flop_max_raises=1)
    coarse_act_bp = solve_zero_sum_lp(leduc_coarse_act).profile
    lifted_act_bp = lift_coarse_strategy_to_fine_game(leduc_coarse_act, leduc, coarse_act_bp)
    leduc_nested_action_suite = _run_leduc_continual_suite(leduc, lifted_act_bp, flop_tags)
    leduc_nested_action_suite["coarse_nodes"] = leduc_coarse_act.num_nodes
    leduc_nested_action_suite["fine_nodes"] = leduc.num_nodes

    # 4. General-Sum Commercial Safe Subgame Refinement (Enterprise SaaS Renewal Round-2 `|quote_92`)
    saas = build_builtin_game("enterprise_saas_renewal", manifest=manifest)
    saas_bp, saas_bp_cert, _ = solve_nash_auto(saas)
    hum = build_heuristic_baseline_strategy(saas)
    sg_q92 = extract_public_subgame(saas, public_tag="|quote_92", subgame_id="saas_quote_92")
    p0_imp = dict(saas_bp.p0)
    for iid in sg_q92.infosets_p0:
        p0_imp[iid] = hum.p0[iid]
    saas_bp_imp = StrategyProfile(p0=p0_imp, p1=saas_bp.p1)

    saas_results: dict[str, Any] = {}
    for m in ("unsafe", "maxmargin", "reach_maxmargin", "general_sum_safe"):
        r = solve_subgame(saas, sg_q92, saas_bp_imp, player=0, method=m)  # type: ignore[arg-type]
        saas_results[m] = r.to_dict()

    # 5. Live Gen-6 Macro Discount & Prediction-Market Provenance snapshot
    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]

    report: dict[str, Any] = {
        "schema_version": "win-anygame.gen6-proof.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
        "external_provenance_manifest_sha256": manifest["manifest_sha256"],
        "summary": {
            "burch_unsafe_blowup_verified": burch_results["unsafe"]["resolved_player_exploitability"] > 1.49,
            "burch_reach_maxmargin_exact_zero_nash": burch_results["reach_maxmargin"]["resolved_player_exploitability"] < 1e-9,
            "leduc_nash_unsafe_violations": leduc_nash_suite["methods"]["unsafe"]["safety_violations"],
            "leduc_nash_all_safe_methods_exact_zero": all(
                leduc_nash_suite["methods"][m]["final_p0_exploitability"] < 1e-9
                and leduc_nash_suite["methods"][m]["all_steps_safe"]
                for m in ("resolve", "maxmargin", "reach_maxmargin")
            ),
            "leduc_coarse_cfr_reach_maxmargin_reduction_pct": leduc_coarse_cfr_suite["methods"]["reach_maxmargin"]["exploitability_reduction_pct"],
            "leduc_nested_action_maxmargin_reduction_pct": leduc_nested_action_suite["methods"]["maxmargin"]["exploitability_reduction_pct"],
            "saas_general_sum_safe_recovers_exact_nash_ev": abs(
                saas_results["general_sum_safe"]["resolved_player_ev_vs_bp"] - saas_bp_cert.ev_p0
            ) < 1e-3,
            "saas_general_sum_safe_opp_delta_zero": saas_results["general_sum_safe"]["resolved_player_exploitability"] < 1e-9,
            "us_treasury_tbill_pct": macro_m["treasury_bills_pct"],
            "us_treasury_annual_discount_factor": macro_m["implied_annual_discount_factor"],
            "polymarket_active_markets_sampled": macro_m["polymarket_active_markets_sampled"],
            "polymarket_total_24hr_volume_usd": macro_m["polymarket_total_24hr_volume_usd"],
        },
        "burch_unsafe_vs_safe_counterexample": burch_results,
        "leduc_exact_nash_continual_subgames": leduc_nash_suite,
        "leduc_coarse_cfr_continual_subgames": leduc_coarse_cfr_suite,
        "leduc_nested_fine_action_subgames": leduc_nested_action_suite,
        "enterprise_saas_general_sum_subgame": saas_results,
        "macro_discount_and_market_priors": macro_m,
    }
    raw = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["receipt_sha256"] = hashlib.sha256(raw).hexdigest()

    out = ROOT / "artifacts" / "gen6_subgame_solving_proof.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "saved_to": str(out),
        "receipt_sha256": report["receipt_sha256"],
        "summary": report["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
