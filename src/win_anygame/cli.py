"""Deterministic Production CLI for WISH-V3-08 (Win-AnyGame).

Subcommands:
  win-anygame list-games [--json]
  win-anygame solve (--game ID | --spec PATH) [--method ...] [--budget FLOAT] [--l1-radius FLOAT] [--output PATH]
  win-anygame verify-receipt PATH
  win-anygame verify-provenance [--dir PATH]
  win-anygame benchmark [--trials 10000] [--seed 20261204] [--output PATH]
  win-anygame serve [--host 127.0.0.1] [--port 8088]
  win-anygame mcp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from win_anygame.api.mcp_stdio import run_stdio_mcp_server
from win_anygame.api.server import (
    EmperorShellServer,
    handle_bargaining_markets_request,
    handle_congestion_routing_request,
    handle_contract_theory_request,
    handle_cooperative_matching_request,
    handle_efce_welfare_request,
    handle_mechanism_design_request,
    handle_persuasion_request,
    handle_resolve_subgame_request,
    handle_solve_nplayer_request,
    handle_solve_request,
    handle_stackelberg_request,
    handle_stochastic_game_request,
    handle_tmecor_request,
    handle_verify_request,
    list_registered_games,
)
from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.auction_mechanisms import (
    COMBINATORIAL_AUCTION_REGISTRY,
    MULTI_ITEM_MECHANISM_REGISTRY,
    SINGLE_ITEM_AUCTION_REGISTRY,
)
from win_anygame.games.bargaining_markets import (
    BARGAINING_REGISTRY,
    FISHER_MARKET_REGISTRY,
    RUBINSTEIN_REGISTRY,
)
from win_anygame.games.congestion_networks import (
    ATOMIC_CONGESTION_REGISTRY,
    NONATOMIC_ROUTING_REGISTRY,
)
from win_anygame.games.contract_markets import (
    MORAL_HAZARD_REGISTRY,
    SCREENING_MENU_REGISTRY,
    TEAM_MORAL_HAZARD_REGISTRY,
)
from win_anygame.games.cooperative_markets import (
    COOPERATIVE_GAME_REGISTRY,
    MATCHING_MARKET_REGISTRY,
    TTC_EXCHANGE_REGISTRY,
)
from win_anygame.games.stochastic_markets import (
    REPEATED_GAME_REGISTRY,
    STOCHASTIC_GENERAL_SUM_REGISTRY,
    STOCHASTIC_ZERO_SUM_REGISTRY,
)
from win_anygame.games.information_design import (
    INFORMATION_DESIGN_MULTI_REGISTRY,
    INFORMATION_DESIGN_SINGLE_REGISTRY,
)
from win_anygame.games.nplayer_games import NPLAYER_GAME_REGISTRY
from win_anygame.games.registry import (
    GAME_REGISTRY,
    build_builtin_game,
    build_heuristic_baseline_strategy,
    build_llm_baseline_strategy,
)
from win_anygame.games.tournament import run_head_to_head_tournament
from win_anygame.kernel.verifier import formally_verify_equilibrium
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.general_sum_nash import solve_nash_auto
from win_anygame.solvers.sequence_lp import solve_constrained_exploitative_br

ROOT_DIR = Path(__file__).resolve().parents[2]


def _canonical_sha256(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_reproducible_benchmark(
    trials: int = 10_000,
    seed: int = 20261204,
    data_dir: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run the full 8-game reproducible benchmark proof + CFR convergence + Pareto frontier."""
    t_start = time.perf_counter()
    ext_dir = data_dir if data_dir is not None else (ROOT_DIR / "data" / "external")
    manifest = verify_provenance_manifest(ext_dir)

    games_out: dict[str, Any] = {}
    all_8_eps_ok = True
    all_8_proofs_valid = True
    primary_5 = {
        "leduc_holdem",
        "enterprise_saas_renewal",
        "multi_vendor_sealed_bid_rfq",
        "cloud_spot_bidding_war",
        "two_sided_marketplace_take_rate_duel",
    }
    primary_5_dom_human = True
    all_6_blood_dom_llm = True

    for gid in GAME_REGISTRY:
        game = (
            build_builtin_game(gid)
            if gid in ("kuhn_poker", "leduc_holdem")
            else build_builtin_game(gid, manifest=manifest)
        )
        profile, cert, meta = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
        proof, _ = formally_verify_equilibrium(game, profile, epsilon_threshold=1e-4, check_dominance=True)

        if not cert.certified_epsilon_1e4 or cert.max_exploitability >= 1e-4:
            all_8_eps_ok = False
        if not proof.proof_valid:
            all_8_proofs_valid = False

        human_base = build_heuristic_baseline_strategy(game)
        llm_base = build_llm_baseline_strategy(game)
        t_h = run_head_to_head_tournament(game, profile, human_base, "heuristic_human", num_trials=trials, seed=seed)
        t_l = run_head_to_head_tournament(game, profile, llm_base, "llm_heuristic", num_trials=trials, seed=seed + 95)

        if gid in primary_5:
            primary_5_dom_human = primary_5_dom_human and t_h.dominates_18pct
        if gid in primary_5 or gid == "kuhn_poker":
            all_6_blood_dom_llm = all_6_blood_dom_llm and t_l.dominates_18pct

        games_out[gid] = {
            "game_sha256": game.game_sha256,
            "structure": {
                "nodes": game.num_nodes,
                "terminals": game.num_terminals,
                "infosets": [game.num_infosets[0], game.num_infosets[1]],
                "sequences": [game.num_sequences[0], game.num_sequences[1]],
                "is_zero_sum": game.is_zero_sum,
            },
            "solver_meta": meta,
            "exploitability_certificate": cert.to_dict(),
            "formal_proof_receipt": proof.to_dict(),
            "tournament_vs_human": t_h.to_dict(),
            "tournament_vs_llm": t_l.to_dict(),
        }

    # CFR+ / PCFR+ / DCFR convergence benchmark on Kuhn Poker & Full Leduc Hold'em
    cfr_bench: dict[str, Any] = {}
    for gid, max_it in (("kuhn_poker", 1500), ("leduc_holdem", 3000)):
        g = build_builtin_game(gid)
        variants: dict[str, Any] = {}
        for var in ("cfr_plus", "pcfr_plus", "dcfr"):
            if gid == "leduc_holdem" and var == "pcfr_plus":
                it_lim = 5000
            else:
                it_lim = max_it
            r = solve_cfr_plus(g, max_iterations=it_lim, target_epsilon=1e-4, variant=var, check_every=100)
            variants[var] = {
                "iterations": r.iterations_executed,
                "converged_1e4": r.converged,
                "elapsed_seconds": round(r.elapsed_seconds, 4),
                "max_exploitability": r.certificate.max_exploitability,
                "ev_p0": round(r.certificate.ev_p0, 8),
            }
        cfr_bench[gid] = variants

    # Safe-Exploitation Pareto frontier on Leduc Hold'em & Enterprise SaaS Renewal
    pareto_out: dict[str, list[dict[str, float]]] = {}
    for gid, budgets in (
        ("leduc_holdem", [0.0, 0.05, 0.20, 0.50, 2.0]),
        ("enterprise_saas_renewal", [0.0, 1.0, 5.0, 15.0]),
    ):
        g = build_builtin_game(gid) if gid == "leduc_holdem" else build_builtin_game(gid, manifest=manifest)
        prof, _, _ = solve_nash_auto(g)
        human = build_heuristic_baseline_strategy(g)
        pts: list[dict[str, float]] = []
        for b in budgets:
            sr = solve_constrained_exploitative_br(
                game=g,
                player=0,
                opponent_prior=human.p1,
                max_exploitability_budget=b,
                nash_profile=prof,
            )
            pts.append({
                "budget": b,
                "ev_vs_human": round(sr.exploitative_ev_vs_prior, 6),
                "verified_worst_case_ev": round(sr.verified_worst_case_ev, 6),
                "verified_worst_case_regret": round(sr.verified_worst_case_regret_vs_security, 6),
            })
        pareto_out[gid] = pts

    report: dict[str, Any] = {
        "schema_version": "win-anygame.benchmark.v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "trials_per_matchup": trials,
        "seed": seed,
        "external_provenance_manifest_sha256": manifest["manifest_sha256"],
        "summary": {
            "games_evaluated": len(games_out),
            "all_8_games_epsilon_lt_1e4": all_8_eps_ok,
            "all_8_games_formal_proof_valid": all_8_proofs_valid,
            "all_5_primary_games_dominate_human_ge_18pct": primary_5_dom_human,
            "all_6_blood_proof_games_dominate_llm_ge_18pct": all_6_blood_dom_llm,
        },
        "games": games_out,
        "cfr_convergence_benchmark": cfr_bench,
        "safe_exploitation_pareto_frontier": pareto_out,
    }
    report["receipt_sha256"] = _canonical_sha256(report)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def verify_receipt_file(receipt_path: Path, data_dir: Path | None = None) -> dict[str, Any]:
    """Independently verify any solve or benchmark receipt JSON file."""
    if not receipt_path.exists():
        raise FileNotFoundError(f"Receipt file not found: {receipt_path}")
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Receipt must be a JSON object.")

    # Detect receipt digest field
    hash_field = None
    for candidate in ("response_sha256", "receipt_sha256", "report_sha256"):
        if candidate in data:
            hash_field = candidate
            break
    if hash_field is None:
        raise ValueError("Receipt missing SHA-256 signature field (response_sha256/receipt_sha256/report_sha256).")

    recorded = str(data[hash_field])
    body = {k: v for k, v in data.items() if k != hash_field}
    # Support both canonical compact digest (v3) and indented digest (v1)
    recomputed_compact = _canonical_sha256(body)
    recomputed_indented = hashlib.sha256(json.dumps(body, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    if recorded not in (recomputed_compact, recomputed_indented):
        raise ValueError(
            f"Receipt cryptographic tamper detected ({hash_field}): recorded={recorded}, "
            f"recomputed={recomputed_compact}."
        )

    ext_dir = data_dir if data_dir is not None else (ROOT_DIR / "data" / "external")
    manifest = verify_provenance_manifest(ext_dir)
    if "external_provenance_manifest_sha256" in data:
        if data["external_provenance_manifest_sha256"] != manifest["manifest_sha256"]:
            raise ValueError(
                "Receipt provenance manifest SHA-256 does not match live verified data/external/provenance_manifest.json."
            )

    reverified_strategy: dict[str, Any] | None = None
    if "game_spec_ir" in data and "nash_mixed_strategy" in data:
        reverified_strategy = handle_verify_request({
            "game_spec_ir": data["game_spec_ir"],
            "strategy_profile": data["nash_mixed_strategy"],
            "target_epsilon": 1e-4,
        })
        if not reverified_strategy["formal_proof_receipt"]["proof_valid"]:
            raise ValueError("Independent strategy re-verification FAILED formal proof validity!")

    return {
        "verified": True,
        "receipt_path": str(receipt_path),
        "hash_field": hash_field,
        "sha256": recorded,
        "provenance_manifest_sha256": manifest["manifest_sha256"],
        "independent_strategy_reverification": (
            {
                "max_exploitability": reverified_strategy["exploitability_epsilon"],
                "proof_valid": reverified_strategy["formal_proof_receipt"]["proof_valid"],
            }
            if reverified_strategy is not None
            else None
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="win-anygame",
        description="WISH-V3-08 (Win-AnyGame): Exact EFG Compiler & CFR+/LP/MILP Nash Equilibrium Solver",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list-games", help="List all registered games with structure and SHA-256 digests")
    p_list.add_argument("--json", action="store_true", dest="as_json")

    p_solve = sub.add_parser("solve", help="Compile and solve a builtin game or JSON GameSpecIR")
    grp = p_solve.add_mutually_exclusive_group(required=True)
    grp.add_argument("--game", help="Builtin game id")
    grp.add_argument("--spec", type=Path, help="Path to JSON payload containing game_spec_ir")
    p_solve.add_argument("--method", default="auto", choices=["auto", "lp", "cfr_plus", "pcfr_plus", "dcfr", "milp"])
    p_solve.add_argument("--epsilon", type=float, default=1e-4)
    p_solve.add_argument("--budget", type=float, default=None)
    p_solve.add_argument("--l1-radius", type=float, default=None)
    p_solve.add_argument("--refine", action="store_true", help="Apply Quasi-Perfect / Trembling-Hand off-path refinement")
    p_solve.add_argument("--focal-player", type=int, default=0, choices=[0, 1])
    p_solve.add_argument("--output", type=Path, default=None, help="Write SHA-256-sealed JSON receipt to path")

    p_vr = sub.add_parser("verify-receipt", help="Cryptographically verify a solve or benchmark receipt JSON")
    p_vr.add_argument("receipt", type=Path)
    p_vr.add_argument("--data-dir", type=Path, default=None)

    p_vp = sub.add_parser("verify-provenance", help="Cryptographically audit external public data provenance")
    p_vp.add_argument("--dir", type=Path, default=None)

    p_bm = sub.add_parser("benchmark", help="Run full 8-game reproducible benchmark proof")
    p_bm.add_argument("--trials", type=int, default=10_000)
    p_bm.add_argument("--seed", type=int, default=20261204)
    p_bm.add_argument("--output", type=Path, default=ROOT_DIR / "artifacts" / "gen3_benchmark_proof.json")

    p_sse = sub.add_parser("stackelberg", help="Compute exact Strong Stackelberg Equilibrium (EF-SSE) commitment")
    grp_s = p_sse.add_mutually_exclusive_group(required=True)
    grp_s.add_argument("--game", help="Builtin game id")
    grp_s.add_argument("--spec", type=Path, help="Path to JSON payload containing game_spec_ir")
    p_sse.add_argument("--leader", type=int, default=0, choices=[0, 1])
    p_sse.add_argument("--time-limit", type=float, default=20.0)
    p_sse.add_argument("--output", type=Path, default=None)

    p_sg = sub.add_parser("resolve-subgame", help="Real-time Safe Nested Subgame Solving (Reach-Maxmargin / Maxmargin / Gadget LP)")
    grp_sg = p_sg.add_mutually_exclusive_group(required=True)
    grp_sg.add_argument("--game", help="Builtin game id")
    grp_sg.add_argument("--spec", type=Path, help="Path to JSON payload containing game_spec_ir")
    p_sg.add_argument("--public-tag", required=True, help="Public history/infoset substring selecting closed subgame")
    p_sg.add_argument("--player", type=int, default=0, choices=[0, 1])
    p_sg.add_argument(
        "--method",
        default="reach_maxmargin",
        choices=["reach_maxmargin", "maxmargin", "resolve", "general_sum_safe", "unsafe"],
    )
    p_sg.add_argument("--blueprint-cfr-iters", type=int, default=None, help="Optional coarse CFR+ blueprint iterations")
    p_sg.add_argument("--output", type=Path, default=None)

    p_np = sub.add_parser("solve-nplayer", help="Solve N-player (N >= 2) game for exact EFCE/EFCCE/NFCCE or Welfare CE LP")
    grp_np = p_np.add_mutually_exclusive_group(required=True)
    grp_np.add_argument("--game", choices=sorted(NPLAYER_GAME_REGISTRY.keys()))
    grp_np.add_argument("--spec", type=Path, help="Path to JSON payload containing N-player game_spec_ir")
    p_np.add_argument(
        "--method",
        default="icfr_efce",
        choices=["icfr_efce", "pcfr_plus", "dcfr", "cfr_plus", "welfare_ce_lp"],
    )
    p_np.add_argument("--max-iters", type=int, default=1500)
    p_np.add_argument("--epsilon", type=float, default=1e-4)
    p_np.add_argument("--output", type=Path, default=None)

    p_ew = sub.add_parser("efce-welfare", help="Compute exact realizable Welfare-Optimal EFCE/EFCCE/NFCCE mechanism")
    grp_ew = p_ew.add_mutually_exclusive_group(required=True)
    grp_ew.add_argument("--game", help="Builtin 2-player game id")
    grp_ew.add_argument("--spec", type=Path, help="Path to JSON payload containing game_spec_ir")
    p_ew.add_argument("--concept", default="efce", choices=["efce", "efcce", "nfcce"])
    p_ew.add_argument("--output", type=Path, default=None)

    p_tm = sub.add_parser("tmecor", help="Compute exact Adversarial Team-Maxmin Equilibrium with Correlation (TMECor) & 3-tier hierarchy")
    grp_tm = p_tm.add_mutually_exclusive_group(required=True)
    grp_tm.add_argument("--game", choices=sorted(NPLAYER_GAME_REGISTRY.keys()))
    grp_tm.add_argument("--spec", type=Path, help="Path to JSON payload containing 3-player game_spec_ir")
    p_tm.add_argument("--team", default="0,1", help="Comma-separated 2 teammate player indices, e.g. 0,1")
    p_tm.add_argument("--adversary", type=int, default=None, help="Adversary player index (inferred for N=3)")
    p_tm.add_argument("--payoff-mode", default="team_sum", choices=["team_sum", "neg_adversary"])
    p_tm.add_argument("--tme-restarts", type=int, default=12)
    p_tm.add_argument("--output", type=Path, default=None)

    p_ps = sub.add_parser("persuasion", help="Exact Bayesian Persuasion (Kamenica-Gentzkow) & Multi-Receiver BCE Information Design")
    grp_ps = p_ps.add_mutually_exclusive_group(required=True)
    grp_ps.add_argument(
        "--scenario",
        choices=sorted(
            list(INFORMATION_DESIGN_SINGLE_REGISTRY.keys()) + list(INFORMATION_DESIGN_MULTI_REGISTRY.keys())
        ),
    )
    grp_ps.add_argument("--spec", type=Path, help="Path to JSON payload containing persuasion_spec")
    p_ps.add_argument("--grid-resolution", type=int, default=80)
    p_ps.add_argument("--output", type=Path, default=None)

    p_md = sub.add_parser("mechanism-design", help="Exact Optimal Mechanism & Auction Design (Myerson, Multi-Item MILP/Lottery LP, Combinatorial VCG/DSIC)")
    grp_md = p_md.add_mutually_exclusive_group(required=True)
    grp_md.add_argument(
        "--scenario",
        choices=sorted(
            list(SINGLE_ITEM_AUCTION_REGISTRY.keys())
            + list(MULTI_ITEM_MECHANISM_REGISTRY.keys())
            + list(COMBINATORIAL_AUCTION_REGISTRY.keys())
        ),
    )
    grp_md.add_argument("--spec", type=Path, help="Path to JSON payload containing mechanism_spec")
    p_md.add_argument("--output", type=Path, default=None)

    p_cm = sub.add_parser(
        "cooperative-matching",
        help="Exact Cooperative TU Games (Core, Nucleolus/Kohlberg, Shapley) & Matching Markets (Gale-Shapley DA, TTC)",
    )
    grp_cm = p_cm.add_mutually_exclusive_group(required=True)
    grp_cm.add_argument(
        "--scenario",
        choices=sorted(
            list(COOPERATIVE_GAME_REGISTRY.keys())
            + list(MATCHING_MARKET_REGISTRY.keys())
            + list(TTC_EXCHANGE_REGISTRY.keys())
        ),
    )
    grp_cm.add_argument("--spec", type=Path, help="Path to JSON payload containing cooperative_spec")
    p_cm.add_argument("--skip-sp-audit", action="store_true", help="Skip exhaustive strategy-proofness permutation audit")
    p_cm.add_argument("--output", type=Path, default=None)

    p_sg = sub.add_parser(
        "stochastic-game",
        help="Exact Infinite-Horizon Discounted Stochastic / Markov Games (Hoffman-Karp, MPE, CMPE) & Repeated-Game Folk Theorem SPE",
    )
    grp_sg = p_sg.add_mutually_exclusive_group(required=True)
    grp_sg.add_argument(
        "--scenario",
        choices=sorted(
            list(STOCHASTIC_ZERO_SUM_REGISTRY.keys())
            + list(STOCHASTIC_GENERAL_SUM_REGISTRY.keys())
            + list(REPEATED_GAME_REGISTRY.keys())
        ),
    )
    grp_sg.add_argument("--spec", type=Path, help="Path to JSON payload containing stochastic_spec")
    p_sg.add_argument(
        "--mode",
        choices=["zero_sum_markov", "general_sum_markov", "correlated_markov", "repeated_folk"],
        default=None,
    )
    p_sg.add_argument("--output", type=Path, default=None)

    p_cr = sub.add_parser(
        "congestion-routing",
        help="Exact Non-Atomic Selfish Routing (Wardrop, Pigouvian Tolling, Braess Audit) & Atomic Rosenthal Potential Games",
    )
    grp_cr = p_cr.add_mutually_exclusive_group(required=True)
    grp_cr.add_argument(
        "--scenario",
        choices=sorted(
            list(NONATOMIC_ROUTING_REGISTRY.keys())
            + list(ATOMIC_CONGESTION_REGISTRY.keys())
        ),
    )
    grp_cr.add_argument("--spec", type=Path, help="Path to JSON payload containing routing_spec")
    p_cr.add_argument("--skip-braess-audit", action="store_true", help="Skip edge-deletion Braess audit")
    p_cr.add_argument("--output", type=Path, default=None)

    p_bm2 = sub.add_parser(
        "bargaining-markets",
        help="Exact Axiomatic Bargaining (NBS & KSBS), Rubinstein Outside-Option SPE & Competitive Fisher / CEEI Markets",
    )
    grp_bm2 = p_bm2.add_mutually_exclusive_group(required=True)
    grp_bm2.add_argument(
        "--scenario",
        choices=sorted(
            list(BARGAINING_REGISTRY.keys())
            + list(RUBINSTEIN_REGISTRY.keys())
            + list(FISHER_MARKET_REGISTRY.keys())
        ),
    )
    grp_bm2.add_argument("--spec", type=Path, help="Path to JSON payload containing market_spec")
    p_bm2.add_argument("--output", type=Path, default=None)

    p_ct = sub.add_parser(
        "contract-theory",
        help="Exact Principal-Agent Moral Hazard (General/Monotone/Linear), Team Moral Hazard & Non-Linear Screening Menus",
    )
    grp_ct = p_ct.add_mutually_exclusive_group(required=True)
    grp_ct.add_argument(
        "--scenario",
        choices=sorted(
            list(MORAL_HAZARD_REGISTRY.keys())
            + list(TEAM_MORAL_HAZARD_REGISTRY.keys())
            + list(SCREENING_MENU_REGISTRY.keys())
        ),
    )
    grp_ct.add_argument("--spec", type=Path, help="Path to JSON payload containing contract_spec")
    p_ct.add_argument("--output", type=Path, default=None)

    p_srv = sub.add_parser("serve", help="Run Emperor Shell HTTP server (/v3/game/solve)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8088)

    sub.add_parser("mcp", help="Run Stdio JSON-RPC 2.0 MCP server")

    args = parser.parse_args(argv)

    if args.cmd == "list-games":
        info = list_registered_games()
        if args.as_json:
            print(json.dumps(info, indent=2, sort_keys=True))
        else:
            for item in info["games"]:
                print(
                    f"{item['game_id']:36s} nodes={item['nodes']:4d} isets={str(tuple(item['infosets'])):10s} "
                    f"seqs={str(tuple(item['sequences'])):10s} zero_sum={str(item['is_zero_sum']):5s} "
                    f"sha256={item['game_sha256'][:12]}"
                )
        return 0

    if args.cmd == "solve":
        if args.game:
            payload: dict[str, Any] = {"game_spec_ir": {"kind": "builtin", "game_id": args.game}}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            payload = loaded if "game_spec_ir" in loaded else {"game_spec_ir": loaded}
        opts = dict(payload.get("solver_options") or {})
        opts["method"] = args.method
        opts["target_epsilon"] = args.epsilon
        opts["focal_player"] = args.focal_player
        if args.budget is not None:
            opts["max_exploitability_budget"] = args.budget
        if args.l1_radius is not None:
            opts["l1_trust_radius"] = args.l1_radius
        if args.refine:
            opts["refine_quasi_perfect"] = True
        payload["solver_options"] = opts

        result = handle_solve_request(payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "game_name": result["game_name"],
                        "exploitability_epsilon": result["exploitability_epsilon"],
                        "proof_valid": result["formal_proof_receipt"]["proof_valid"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "verify-receipt":
        out = verify_receipt_file(args.receipt, data_dir=args.data_dir)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.cmd == "verify-provenance":
        ext_dir = args.dir if args.dir is not None else (ROOT_DIR / "data" / "external")
        m = verify_provenance_manifest(ext_dir)
        summary = {
            "verified": True,
            "manifest_sha256": m["manifest_sha256"],
            "harvested_at_utc": m["harvested_at_utc"],
            "sources": {
                k: {
                    "source_id": v["source_id"],
                    "receipts": len(v["receipts"]),
                }
                for k, v in m["sources"].items()
            },
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.cmd == "benchmark":
        rep = run_reproducible_benchmark(trials=args.trials, seed=args.seed, output_path=args.output)
        print(
            json.dumps(
                {
                    "saved_to": str(args.output),
                    "receipt_sha256": rep["receipt_sha256"],
                    "external_provenance_manifest_sha256": rep["external_provenance_manifest_sha256"],
                    "total_elapsed_seconds": rep["total_elapsed_seconds"],
                    "summary": rep["summary"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.cmd == "stackelberg":
        if args.game:
            payload = {"game_spec_ir": {"kind": "builtin", "game_id": args.game}}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            payload = loaded if "game_spec_ir" in loaded else {"game_spec_ir": loaded}
        payload["leader"] = args.leader
        payload["time_limit_sec"] = args.time_limit
        result = handle_stackelberg_request(payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "game_name": result["game_name"],
                        "stackelberg_certificate": result["stackelberg_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "resolve-subgame":
        if args.game:
            payload = {"game_spec_ir": {"kind": "builtin", "game_id": args.game}}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            payload = loaded if "game_spec_ir" in loaded else {"game_spec_ir": loaded}
        payload["public_tag"] = args.public_tag
        payload["player"] = args.player
        payload["method"] = args.method
        if args.blueprint_cfr_iters is not None:
            payload["blueprint_cfr_iterations"] = args.blueprint_cfr_iters
        result = handle_resolve_subgame_request(payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "game_name": result["game_name"],
                        "subgame_certificate": result["subgame_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "solve-nplayer":
        if args.game:
            np_payload: dict[str, Any] = {"game_id": args.game}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            np_payload = loaded if "game_spec_ir" in loaded else {"game_spec_ir": loaded}
        np_payload["method"] = args.method
        np_payload["max_iterations"] = args.max_iters
        np_payload["target_epsilon"] = args.epsilon
        result = handle_solve_nplayer_request(np_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "game_name": result["game_name"],
                        "correlated_certificate": result["correlated_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "efce-welfare":
        if args.game:
            ew_payload: dict[str, Any] = {"game_spec_ir": {"kind": "builtin", "game_id": args.game}}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            ew_payload = loaded if "game_spec_ir" in loaded else {"game_spec_ir": loaded}
        ew_payload["concept"] = args.concept
        result = handle_efce_welfare_request(ew_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "game_name": result["game_name"],
                        "efce_welfare_certificate": result["efce_welfare_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "tmecor":
        if args.game:
            tm_payload: dict[str, Any] = {"game_id": args.game}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            tm_payload = loaded if "game_spec_ir" in loaded else {"game_spec_ir": loaded}
        team_parts = [int(tok.strip()) for tok in str(args.team).split(",") if tok.strip()]
        tm_payload["team_players"] = team_parts
        if args.adversary is not None:
            tm_payload["adversary"] = args.adversary
        tm_payload["payoff_mode"] = args.payoff_mode
        tm_payload["tme_restarts"] = args.tme_restarts
        result = handle_tmecor_request(tm_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "game_name": result["game_name"],
                        "team_hierarchy_certificate": result["team_hierarchy_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "persuasion":
        if args.scenario:
            ps_payload: dict[str, Any] = {"scenario_id": args.scenario}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            ps_payload = loaded if "persuasion_spec" in loaded else {"persuasion_spec": loaded}
        ps_payload["grid_resolution"] = args.grid_resolution
        result = handle_persuasion_request(ps_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "scenario_id": result["scenario_id"],
                        "mode": result["mode"],
                        "persuasion_certificate": result["persuasion_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "mechanism-design":
        if args.scenario:
            md_payload: dict[str, Any] = {"scenario_id": args.scenario}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            md_payload = loaded if "mechanism_spec" in loaded else {"mechanism_spec": loaded}
        result = handle_mechanism_design_request(md_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "scenario_id": result["scenario_id"],
                        "mode": result["mode"],
                        "mechanism_certificate": result["mechanism_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "cooperative-matching":
        if args.scenario:
            cm_payload: dict[str, Any] = {"scenario_id": args.scenario}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            cm_payload = loaded if "cooperative_spec" in loaded else {"cooperative_spec": loaded}
        cm_payload["audit_strategy_proofness"] = not bool(args.skip_sp_audit)
        result = handle_cooperative_matching_request(cm_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "scenario_id": result["scenario_id"],
                        "mode": result["mode"],
                        "cooperative_certificate": result["cooperative_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "stochastic-game":
        if args.scenario:
            sg_payload: dict[str, Any] = {"scenario_id": args.scenario}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            sg_payload = loaded if "stochastic_spec" in loaded else {"stochastic_spec": loaded}
        if args.mode:
            sg_payload["mode"] = args.mode
        result = handle_stochastic_game_request(sg_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "scenario_id": result["scenario_id"],
                        "mode": result["mode"],
                        "stochastic_certificate": result["stochastic_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "congestion-routing":
        if args.scenario:
            cr_payload: dict[str, Any] = {"scenario_id": args.scenario}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            cr_payload = loaded if "routing_spec" in loaded else {"routing_spec": loaded}
        cr_payload["run_braess_audit"] = not bool(args.skip_braess_audit)
        result = handle_congestion_routing_request(cr_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "scenario_id": result["scenario_id"],
                        "mode": result["mode"],
                        "routing_certificate": result["routing_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "bargaining-markets":
        if args.scenario:
            bm2_payload: dict[str, Any] = {"scenario_id": args.scenario}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            bm2_payload = loaded if "market_spec" in loaded else {"market_spec": loaded}
        result = handle_bargaining_markets_request(bm2_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "scenario_id": result["scenario_id"],
                        "mode": result["mode"],
                        "market_certificate": result["market_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "contract-theory":
        if args.scenario:
            ct_payload: dict[str, Any] = {"scenario_id": args.scenario}
        else:
            loaded = json.loads(args.spec.read_text(encoding="utf-8"))
            ct_payload = loaded if "contract_spec" in loaded else {"contract_spec": loaded}
        result = handle_contract_theory_request(ct_payload)
        serialized = json.dumps(result, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
            print(
                json.dumps(
                    {
                        "saved_to": str(args.output),
                        "scenario_id": result["scenario_id"],
                        "mode": result["mode"],
                        "contract_certificate": result["contract_certificate"],
                        "response_sha256": result["response_sha256"],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(serialized)
        return 0

    if args.cmd == "serve":
        srv = EmperorShellServer(args.host, args.port)
        print(f"Win-AnyGame Emperor Shell listening on http://{args.host}:{args.port}/v3/game/solve")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.server_close()
        return 0

    if args.cmd == "mcp":
        run_stdio_mcp_server()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
