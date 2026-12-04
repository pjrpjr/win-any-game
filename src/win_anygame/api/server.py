"""Emperor Shell HTTP/JSON Interface: POST /v3/game/solve, POST /v3/game/verify, GET /v3/games, GET /v3/schema.

Contract (WAR_ORDER.md):
    POST /v3/game/solve
    Input:  {game_spec_ir, information_sets?, payoff_matrix?, opponent_priors?, solver_options?}
    Output: {nash_mixed_strategy, exploitability_epsilon, best_response_tree, expected_ev_lift_proof,
             formal_proof_receipt, response_sha256, ...}

Zero external web-framework bloat: uses Python stdlib `http.server.ThreadingHTTPServer`
plus direct in-process `handle_solve_request` / `handle_verify_request` for deterministic testing.
"""

from __future__ import annotations

import hashlib
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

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
from win_anygame.games.registry import GAME_REGISTRY, build_builtin_game, build_heuristic_baseline_strategy
from win_anygame.kernel.compiler import compile_game_spec_ir
from win_anygame.kernel.efg import ExtensiveFormGame, StrategyProfile
from win_anygame.kernel.nplayer_efg import compile_nplayer_game_spec_ir
from win_anygame.kernel.verifier import formally_verify_equilibrium
from win_anygame.solvers.bargaining_and_markets import (
    BargainingSpec,
    FisherMarketSpec,
    RubinsteinBargainingSpec,
    solve_bargaining_problem,
    solve_fisher_market_equilibrium,
    solve_rubinstein_bargaining,
)
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.efce_lp import solve_realizable_efce_welfare_lp
from win_anygame.solvers.general_sum_nash import solve_nash_auto
from win_anygame.solvers.nplayer_efcce import (
    solve_nplayer_cfr_nfcce,
    solve_nplayer_icfr_efce,
    solve_nplayer_welfare_ce_lp,
)
from win_anygame.solvers.refinement import certify_sequential_rationality, solve_quasi_perfect_equilibrium
from win_anygame.solvers.sequence_lp import solve_constrained_exploitative_br
from win_anygame.solvers.stackelberg import solve_stackelberg_equilibrium
from win_anygame.solvers.subgame import extract_public_subgame, solve_subgame
from win_anygame.solvers.congestion_routing import (
    AtomicCongestionGameSpec,
    NonAtomicRoutingSpec,
    solve_atomic_congestion_game,
    solve_nonatomic_routing_game,
)
from win_anygame.solvers.contract_theory import (
    MoralHazardContractSpec,
    ScreeningMenuSpec,
    TeamMoralHazardSpec,
    solve_moral_hazard_contract,
    solve_nonlinear_screening_menu,
    solve_team_moral_hazard,
)
from win_anygame.solvers.cooperative_matching import (
    CooperativeGameSpec,
    TopTradingCyclesSpec,
    TwoSidedMatchingSpec,
    solve_cooperative_game,
    solve_gale_shapley_matching,
    solve_top_trading_cycles,
)
from win_anygame.solvers.stochastic_games import (
    DiscountedStochasticGameSpec,
    RepeatedGameSpec,
    solve_correlated_markov_equilibrium,
    solve_general_sum_markov_game,
    solve_repeated_game_folk_theorem,
    solve_zero_sum_stochastic_game,
)
from win_anygame.solvers.mechanism_design import (
    CombinatorialAuctionSpec,
    MultiItemMechanismSpec,
    SingleItemAuctionSpec,
    solve_combinatorial_auction_design,
    solve_multi_item_mechanism,
    solve_single_item_optimal_auction,
)
from win_anygame.solvers.persuasion import (
    BayesianPersuasionSpec,
    MultiReceiverPersuasionSpec,
    analyze_multi_receiver_information_design,
    solve_bayesian_persuasion_lp,
    solve_multi_receiver_bce_persuasion_lp,
)
from win_anygame.solvers.tmecor import solve_team_equilibrium_hierarchy

_VALID_SOLVER_METHODS = frozenset({"auto", "lp", "cfr_plus", "pcfr_plus", "dcfr", "milp"})
_VALID_SUBGAME_METHODS = frozenset({"unsafe", "resolve", "maxmargin", "reach_maxmargin", "general_sum_safe"})
_VALID_NPLAYER_METHODS = frozenset({"icfr_efce", "pcfr_plus", "dcfr", "cfr_plus", "welfare_ce_lp"})
_VALID_CORR_CONCEPTS = frozenset({"efce", "efcce", "nfcce"})
_VALID_TEAM_PAYOFF_MODES = frozenset({"team_sum", "neg_adversary"})
MAX_REQUEST_BYTES = 2 * 1024 * 1024  # 2 MiB hard ceiling against memory DoS


def _sha256_canonical(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _parse_behavioral_strategy(
    game: ExtensiveFormGame,
    player: int,
    raw_strat: dict[str, Any],
    allow_missing_default_uniform: bool = False,
) -> dict[str, np.ndarray]:
    parsed: dict[str, np.ndarray] = {}
    for iset in game.infosets_by_player[player]:
        if iset.infoset_id not in raw_strat:
            if allow_missing_default_uniform:
                parsed[iset.infoset_id] = np.full(len(iset.actions), 1.0 / len(iset.actions), dtype=np.float64)
                continue
            raise ValueError(f"Strategy for player {player} missing infoset '{iset.infoset_id}'.")
        entry = raw_strat[iset.infoset_id]
        if isinstance(entry, dict):
            vec = np.array([float(entry.get(a, 0.0)) for a in iset.actions], dtype=np.float64)
        else:
            vec = np.asarray(entry, dtype=np.float64)
        if vec.shape != (len(iset.actions),) or not np.all(np.isfinite(vec)) or np.any(vec < -1e-9):
            raise ValueError(f"Invalid probability distribution at infoset '{iset.infoset_id}': {entry!r}.")
        vec = np.maximum(vec, 0.0)
        s = float(np.sum(vec))
        if s <= 0.0:
            if allow_missing_default_uniform:
                parsed[iset.infoset_id] = np.full(len(iset.actions), 1.0 / len(iset.actions), dtype=np.float64)
            else:
                raise ValueError(f"Zero-sum probability distribution at infoset '{iset.infoset_id}'.")
        else:
            parsed[iset.infoset_id] = vec / s
    return parsed


def _parse_opponent_prior(
    game: ExtensiveFormGame,
    player: int,
    raw_prior: dict[str, Any] | None,
) -> dict[str, np.ndarray]:
    """Parse caller-supplied opponent behavioral prior (or fall back to domain heuristic baseline)."""
    opp_player = 1 - player
    if not raw_prior:
        base = build_heuristic_baseline_strategy(game)
        return base.p1 if player == 0 else base.p0
    return _parse_behavioral_strategy(game, opp_player, raw_prior, allow_missing_default_uniform=True)


def get_api_schema() -> dict[str, Any]:
    """Return machine-readable JSON Schema contract for Win-AnyGame Emperor Shell v3."""
    return {
        "schema_version": "win-anygame.api.v3",
        "endpoints": {
            "GET /health": {"returns": {"status": "ok", "kernel": "win-anygame-v3"}},
            "GET /v3/games": {"returns": "List of registered builtin games with structures and SHA-256 digests"},
            "GET /v3/schema": {"returns": "This machine-readable contract"},
            "POST /v3/game/solve": {
                "request": {
                    "type": "object",
                    "required": ["game_spec_ir"],
                    "properties": {
                        "game_spec_ir": {
                            "type": "object",
                            "description": "kind in {extensive_tree, bayesian_normal_form, normal_form, builtin}",
                        },
                        "information_sets": {"type": "object"},
                        "payoff_matrix": {"type": "array"},
                        "opponent_priors": {"type": "object"},
                        "solver_options": {
                            "type": "object",
                            "properties": {
                                "method": {"enum": sorted(_VALID_SOLVER_METHODS)},
                                "target_epsilon": {"type": "number", "exclusiveMinimum": 0},
                                "cfr_max_iterations": {"type": "integer", "minimum": 1, "maximum": 500000},
                                "focal_player": {"enum": [0, 1]},
                                "max_exploitability_budget": {"type": "number", "minimum": 0},
                                "l1_trust_radius": {"type": "number", "minimum": 0},
                                "check_dominance": {"type": "boolean"},
                            },
                        },
                    },
                },
                "response_required": [
                    "game_name",
                    "game_sha256",
                    "nash_mixed_strategy",
                    "exploitability_epsilon",
                    "exploitability_certificate",
                    "formal_proof_receipt",
                    "best_response_tree",
                    "expected_ev_lift_proof",
                    "response_sha256",
                ],
            },
            "POST /v3/game/verify": {
                "request": {
                    "type": "object",
                    "required": ["game_spec_ir", "strategy_profile"],
                    "properties": {
                        "game_spec_ir": {"type": "object"},
                        "strategy_profile": {
                            "type": "object",
                            "required": ["player_0", "player_1"],
                        },
                        "target_epsilon": {"type": "number", "exclusiveMinimum": 0},
                    },
                },
            },
            "POST /v3/game/stackelberg": {
                "request": {
                    "type": "object",
                    "required": ["game_spec_ir"],
                    "properties": {
                        "game_spec_ir": {"type": "object"},
                        "payoff_matrix": {"type": "array"},
                        "leader": {"enum": [0, 1]},
                        "time_limit_sec": {"type": "number", "exclusiveMinimum": 0},
                    },
                },
            },
            "POST /v3/game/resolve-subgame": {
                "request": {
                    "type": "object",
                    "required": ["game_spec_ir"],
                    "properties": {
                        "game_spec_ir": {"type": "object"},
                        "public_tag": {"type": "string"},
                        "entry_nodes": {"type": "array", "items": {"type": "integer"}},
                        "player": {"enum": [0, 1]},
                        "method": {"enum": sorted(_VALID_SUBGAME_METHODS)},
                        "blueprint_profile": {"type": "object"},
                        "blueprint_cfr_iterations": {"type": "integer", "minimum": 1, "maximum": 50000},
                    },
                },
            },
            "POST /v3/game/solve-nplayer": {
                "request": {
                    "type": "object",
                    "properties": {
                        "game_id": {"enum": sorted(NPLAYER_GAME_REGISTRY.keys())},
                        "game_spec_ir": {"type": "object", "description": "Declarative N-player GameSpecIR"},
                        "method": {"enum": sorted(_VALID_NPLAYER_METHODS)},
                        "max_iterations": {"type": "integer", "minimum": 10, "maximum": 50000},
                        "target_epsilon": {"type": "number", "exclusiveMinimum": 0},
                    },
                },
            },
            "POST /v3/game/efce-welfare": {
                "request": {
                    "type": "object",
                    "required": ["game_spec_ir"],
                    "properties": {
                        "game_spec_ir": {"type": "object"},
                        "concept": {"enum": sorted(_VALID_CORR_CONCEPTS)},
                        "objective_weights": {"type": "array", "items": {"type": "number"}},
                    },
                },
            },
            "POST /v3/game/tmecor": {
                "request": {
                    "type": "object",
                    "properties": {
                        "game_id": {"enum": sorted(NPLAYER_GAME_REGISTRY.keys())},
                        "game_spec_ir": {"type": "object", "description": "Declarative 3-player GameSpecIR"},
                        "team_players": {"type": "array", "items": {"type": "integer"}},
                        "adversary": {"type": "integer"},
                        "payoff_mode": {"enum": sorted(_VALID_TEAM_PAYOFF_MODES)},
                        "tme_restarts": {"type": "integer", "minimum": 1, "maximum": 64},
                    },
                },
            },
            "POST /v3/game/persuasion": {
                "request": {
                    "type": "object",
                    "properties": {
                        "scenario_id": {
                            "enum": sorted(
                                list(INFORMATION_DESIGN_SINGLE_REGISTRY.keys())
                                + list(INFORMATION_DESIGN_MULTI_REGISTRY.keys())
                            )
                        },
                        "persuasion_spec": {
                            "type": "object",
                            "description": "Declarative single_receiver or multi_receiver persuasion spec",
                        },
                        "grid_resolution": {"type": "integer", "minimum": 10, "maximum": 400},
                    },
                },
            },
            "POST /v3/game/mechanism-design": {
                "request": {
                    "type": "object",
                    "properties": {
                        "scenario_id": {
                            "enum": sorted(
                                list(SINGLE_ITEM_AUCTION_REGISTRY.keys())
                                + list(MULTI_ITEM_MECHANISM_REGISTRY.keys())
                                + list(COMBINATORIAL_AUCTION_REGISTRY.keys())
                            )
                        },
                        "mechanism_spec": {
                            "type": "object",
                            "description": "Declarative single_item, multi_item, or combinatorial mechanism spec",
                        },
                    },
                },
            },
            "POST /v3/game/cooperative-matching": {
                "request": {
                    "type": "object",
                    "properties": {
                        "scenario_id": {
                            "enum": sorted(
                                list(COOPERATIVE_GAME_REGISTRY.keys())
                                + list(MATCHING_MARKET_REGISTRY.keys())
                                + list(TTC_EXCHANGE_REGISTRY.keys())
                            )
                        },
                        "cooperative_spec": {
                            "type": "object",
                            "description": "Declarative cooperative_tu, matching_da, or exchange_ttc specification",
                        },
                        "audit_strategy_proofness": {"type": "boolean"},
                    },
                },
            },
            "POST /v3/game/stochastic-game": {
                "request": {
                    "type": "object",
                    "properties": {
                        "scenario_id": {
                            "enum": sorted(
                                list(STOCHASTIC_ZERO_SUM_REGISTRY.keys())
                                + list(STOCHASTIC_GENERAL_SUM_REGISTRY.keys())
                                + list(REPEATED_GAME_REGISTRY.keys())
                            )
                        },
                        "stochastic_spec": {
                            "type": "object",
                            "description": "Declarative zero_sum_markov, general_sum_markov, correlated_markov, or repeated_folk spec",
                        },
                        "mode": {"enum": ["zero_sum_markov", "general_sum_markov", "correlated_markov", "repeated_folk"]},
                    },
                },
            },
            "POST /v3/game/congestion-routing": {
                "request": {
                    "type": "object",
                    "properties": {
                        "scenario_id": {
                            "enum": sorted(
                                list(NONATOMIC_ROUTING_REGISTRY.keys())
                                + list(ATOMIC_CONGESTION_REGISTRY.keys())
                            )
                        },
                        "routing_spec": {
                            "type": "object",
                            "description": "Declarative nonatomic_routing or atomic_congestion specification",
                        },
                        "run_braess_audit": {"type": "boolean"},
                    },
                },
            },
            "POST /v3/game/bargaining-markets": {
                "request": {
                    "type": "object",
                    "properties": {
                        "scenario_id": {
                            "enum": sorted(
                                list(BARGAINING_REGISTRY.keys())
                                + list(RUBINSTEIN_REGISTRY.keys())
                                + list(FISHER_MARKET_REGISTRY.keys())
                            )
                        },
                        "market_spec": {
                            "type": "object",
                            "description": "Declarative axiomatic_bargaining, rubinstein_bargaining, or fisher_market specification",
                        },
                    },
                },
            },
            "POST /v3/game/contract-theory": {
                "request": {
                    "type": "object",
                    "properties": {
                        "scenario_id": {
                            "enum": sorted(
                                list(MORAL_HAZARD_REGISTRY.keys())
                                + list(TEAM_MORAL_HAZARD_REGISTRY.keys())
                                + list(SCREENING_MENU_REGISTRY.keys())
                            )
                        },
                        "contract_spec": {
                            "type": "object",
                            "description": "Declarative moral_hazard, team_moral_hazard, or nonlinear_screening specification",
                        },
                    },
                },
            },
        },
    }


def list_registered_games() -> dict[str, Any]:
    """Return metadata and exact structural invariants for all registered games."""
    items: list[dict[str, Any]] = []
    for gid in GAME_REGISTRY:
        g = build_builtin_game(gid)
        items.append({
            "game_id": gid,
            "game_sha256": g.game_sha256,
            "nodes": g.num_nodes,
            "terminals": g.num_terminals,
            "infosets": [g.num_infosets[0], g.num_infosets[1]],
            "sequences": [g.num_sequences[0], g.num_sequences[1]],
            "is_zero_sum": g.is_zero_sum,
            "is_constant_sum": g.is_constant_sum,
            "category": g.metadata.get("category"),
            "provenance_source": g.metadata.get("provenance_source"),
            "manifest_sha256": g.metadata.get("manifest_sha256"),
        })
    return {"count": len(items), "games": items}


def handle_verify_request(payload: Any) -> dict[str, Any]:
    """Independently verify any claimed behavioral strategy profile against a game_spec_ir."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")
    if "game_spec_ir" not in payload or not isinstance(payload["game_spec_ir"], dict):
        raise ValueError("Missing required dict field 'game_spec_ir'.")
    raw_prof = payload.get("strategy_profile")
    if not isinstance(raw_prof, dict) or "player_0" not in raw_prof or "player_1" not in raw_prof:
        raise ValueError("Missing required 'strategy_profile' with 'player_0' and 'player_1' dicts.")

    target_epsilon = float(payload.get("target_epsilon", 1e-4))
    if not np.isfinite(target_epsilon) or target_epsilon <= 0.0:
        raise ValueError(f"target_epsilon must be finite and > 0, got {target_epsilon!r}.")

    game = compile_game_spec_ir(
        game_spec_ir=payload["game_spec_ir"],
        information_sets=payload.get("information_sets"),
        payoff_matrix=payload.get("payoff_matrix"),
    )
    p0 = _parse_behavioral_strategy(game, 0, raw_prof["player_0"], allow_missing_default_uniform=False)
    p1 = _parse_behavioral_strategy(game, 1, raw_prof["player_1"], allow_missing_default_uniform=False)
    profile = StrategyProfile(p0=p0, p1=p1)

    proof_receipt, cert = formally_verify_equilibrium(
        game,
        profile,
        epsilon_threshold=target_epsilon,
        check_dominance=bool(payload.get("check_dominance", True)),
    )
    result: dict[str, Any] = {
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "exploitability_epsilon": cert.max_exploitability,
        "relative_exploitability": cert.relative_exploitability,
        "exploitability_certificate": cert.to_dict(),
        "formal_proof_receipt": proof_receipt.to_dict(),
    }
    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_stackelberg_request(payload: Any) -> dict[str, Any]:
    """Compute exact Extensive-Form Strong Stackelberg Equilibrium (EF-SSE) commitment strategy."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")
    if "game_spec_ir" not in payload or not isinstance(payload["game_spec_ir"], dict):
        raise ValueError("Missing required dict field 'game_spec_ir'.")

    try:
        leader = int(payload.get("leader", 0))
        time_limit = float(payload.get("time_limit_sec", 20.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Stackelberg parameter: {exc}") from exc

    if leader not in (0, 1):
        raise ValueError(f"leader must be 0 or 1, got {leader!r}.")
    if not np.isfinite(time_limit) or time_limit <= 0.0 or time_limit > 120.0:
        raise ValueError(f"time_limit_sec must be in (0, 120], got {time_limit!r}.")

    game = compile_game_spec_ir(
        game_spec_ir=payload["game_spec_ir"],
        information_sets=payload.get("information_sets"),
        payoff_matrix=payload.get("payoff_matrix"),
    )
    sse = solve_stackelberg_equilibrium(game, leader=leader, time_limit_sec=time_limit)
    result: dict[str, Any] = {
        "schema_version": "win-anygame.stackelberg.v3",
        "game_spec_ir": payload["game_spec_ir"],
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "stackelberg_certificate": sse.to_dict(),
        "sse_mixed_strategy": sse.profile.to_serializable(game, precision=12),
    }
    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_resolve_subgame_request(payload: Any) -> dict[str, Any]:
    """Execute Real-Time Safe Nested Subgame Solving on a validated closed public subgame."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")
    if "game_spec_ir" not in payload or not isinstance(payload["game_spec_ir"], dict):
        raise ValueError("Missing required dict field 'game_spec_ir'.")

    try:
        player = int(payload.get("player", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid player parameter: {exc}") from exc
    if player not in (0, 1):
        raise ValueError(f"player must be 0 or 1, got {player!r}.")

    method = str(payload.get("method", "reach_maxmargin"))
    if method not in _VALID_SUBGAME_METHODS:
        raise ValueError(f"Unsupported subgame method '{method}'; allowed: {sorted(_VALID_SUBGAME_METHODS)}.")

    public_tag = payload.get("public_tag")
    entry_nodes = payload.get("entry_nodes")
    if (public_tag is None) == (entry_nodes is None):
        raise ValueError("Provide exactly one of 'public_tag' (string) or 'entry_nodes' (list of ints).")

    game = compile_game_spec_ir(
        game_spec_ir=payload["game_spec_ir"],
        information_sets=payload.get("information_sets"),
        payoff_matrix=payload.get("payoff_matrix"),
    )

    if entry_nodes is not None:
        if not isinstance(entry_nodes, list) or not all(isinstance(x, int) for x in entry_nodes):
            raise ValueError("'entry_nodes' must be a list of integer node IDs.")
        subgame = extract_public_subgame(game, entry_nodes=entry_nodes, auto_close=bool(payload.get("auto_close", False)))
    else:
        if not isinstance(public_tag, str) or not public_tag:
            raise ValueError("'public_tag' must be a non-empty string.")
        subgame = extract_public_subgame(game, public_tag=public_tag)

    raw_bp = payload.get("blueprint_profile")
    if raw_bp is not None:
        if not isinstance(raw_bp, dict) or "player_0" not in raw_bp or "player_1" not in raw_bp:
            raise ValueError("'blueprint_profile' must contain 'player_0' and 'player_1'.")
        bp = StrategyProfile(
            p0=_parse_behavioral_strategy(game, 0, raw_bp["player_0"], allow_missing_default_uniform=False),
            p1=_parse_behavioral_strategy(game, 1, raw_bp["player_1"], allow_missing_default_uniform=False),
        )
    elif payload.get("blueprint_cfr_iterations") is not None:
        iters = int(payload["blueprint_cfr_iterations"])
        if iters < 1 or iters > 50_000:
            raise ValueError(f"blueprint_cfr_iterations must be in [1, 50000], got {iters!r}.")
        bp = solve_cfr_plus(game, max_iterations=iters, target_epsilon=1e-9, check_every=iters).profile
    else:
        bp, _, _ = solve_nash_auto(game, method="auto", target_epsilon=1e-4)

    res = solve_subgame(game, subgame, bp, player=player, method=method)  # type: ignore[arg-type]
    sub_strat_ser: dict[str, dict[str, float]] = {}
    for iid, probs in sorted(res.subgame_strategy.items()):
        iset = game.infoset_map[iid]
        sub_strat_ser[iid] = {act: round(float(probs[i]), 12) for i, act in enumerate(iset.actions)}

    result: dict[str, Any] = {
        "schema_version": "win-anygame.subgame.v3",
        "game_spec_ir": payload["game_spec_ir"],
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "subgame_structure": subgame.to_dict(),
        "subgame_certificate": res.to_dict(),
        "resolved_subgame_strategy": sub_strat_ser,
        "spliced_full_strategy": res.spliced_profile.to_serializable(game, precision=12),
    }
    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_solve_nplayer_request(payload: Any) -> dict[str, Any]:
    """Solve an N-player (N >= 2) extensive-form game (builtin or declarative GameSpecIR) for exact EFCE/EFCCE/NFCCE or Welfare CE LP."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")
    has_spec = "game_spec_ir" in payload and payload["game_spec_ir"] is not None
    game_id = str(payload.get("game_id", "")).strip()
    if has_spec:
        if not isinstance(payload["game_spec_ir"], dict):
            raise ValueError("'game_spec_ir' must be a JSON object.")
        game = compile_nplayer_game_spec_ir(payload["game_spec_ir"])
        game_id = game.name
    else:
        if game_id not in NPLAYER_GAME_REGISTRY:
            raise ValueError(
                f"Unknown N-player game_id '{game_id}'. Available: {sorted(NPLAYER_GAME_REGISTRY.keys())}."
            )
        game = NPLAYER_GAME_REGISTRY[game_id]()
    method = str(payload.get("method", "icfr_efce"))
    if method not in _VALID_NPLAYER_METHODS:
        raise ValueError(f"Unsupported N-player method '{method}'; allowed: {sorted(_VALID_NPLAYER_METHODS)}.")

    try:
        max_iters = int(payload.get("max_iterations", 1500))
        target_eps = float(payload.get("target_epsilon", 1e-4))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid N-player solver option: {exc}") from exc

    if max_iters < 10 or max_iters > 50_000:
        raise ValueError(f"max_iterations must be in [10, 50000], got {max_iters!r}.")
    if not np.isfinite(target_eps) or target_eps <= 0.0:
        raise ValueError(f"target_epsilon must be finite and > 0, got {target_eps!r}.")

    if method == "welfare_ce_lp":
        nash_ref = game.metadata.get("symmetric_nash_welfare")
        lp_res = solve_nplayer_welfare_ce_lp(game, nash_reference_welfare=nash_ref)
        result: dict[str, Any] = {
            "schema_version": "win-anygame.nplayer.v3",
            "game_id": game_id,
            "game_name": game.name,
            "game_sha256": game.game_sha256,
            "num_players": game.num_players,
            "method": method,
            "welfare_ce_lp_result": lp_res.to_dict(),
            "correlated_certificate": lp_res.certificate.to_dict(),
        }
    elif method == "icfr_efce":
        res = solve_nplayer_icfr_efce(
            game, max_iterations=max_iters, target_epsilon=target_eps, check_every=min(250, max_iters)
        )
        result = {
            "schema_version": "win-anygame.nplayer.v3",
            "game_id": game_id,
            "game_name": game.name,
            "game_sha256": game.game_sha256,
            "num_players": game.num_players,
            "method": method,
            "solver_result": res.to_dict(),
            "correlated_certificate": res.certificate.to_dict(),
            "marginal_product_strategy": res.marginal_profile.to_serializable(game, precision=8),
        }
    else:
        res = solve_nplayer_cfr_nfcce(
            game,
            max_iterations=max_iters,
            target_epsilon=target_eps,
            variant=method,  # type: ignore[arg-type]
            check_every=min(250, max_iters),
        )
        result = {
            "schema_version": "win-anygame.nplayer.v3",
            "game_id": game_id,
            "game_name": game.name,
            "game_sha256": game.game_sha256,
            "num_players": game.num_players,
            "method": method,
            "solver_result": res.to_dict(),
            "correlated_certificate": res.certificate.to_dict(),
            "marginal_product_strategy": res.marginal_profile.to_serializable(game, precision=8),
        }

    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_efce_welfare_request(payload: Any) -> dict[str, Any]:
    """Compute exact realizable Social-Welfare-Optimal EFCE / EFCCE / NFCCE mediator mechanism."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")
    if "game_spec_ir" not in payload or not isinstance(payload["game_spec_ir"], dict):
        raise ValueError("Missing required dict field 'game_spec_ir'.")

    concept = str(payload.get("concept", "efce"))
    if concept not in _VALID_CORR_CONCEPTS:
        raise ValueError(f"Unsupported concept '{concept}'; allowed: {sorted(_VALID_CORR_CONCEPTS)}.")

    raw_w = payload.get("objective_weights", [1.0, 1.0])
    if not isinstance(raw_w, list) or len(raw_w) != 2:
        raise ValueError("'objective_weights' must be a 2-element numeric list.")
    try:
        weights = (float(raw_w[0]), float(raw_w[1]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid objective_weights: {exc}") from exc
    if not all(np.isfinite(weights)):
        raise ValueError(f"objective_weights must be finite, got {weights!r}.")

    game = compile_game_spec_ir(
        game_spec_ir=payload["game_spec_ir"],
        information_sets=payload.get("information_sets"),
        payoff_matrix=payload.get("payoff_matrix"),
    )
    res = solve_realizable_efce_welfare_lp(game, concept=concept, objective_weights=weights)  # type: ignore[arg-type]
    result: dict[str, Any] = {
        "schema_version": "win-anygame.efce-welfare.v3",
        "game_spec_ir": payload["game_spec_ir"],
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "efce_welfare_certificate": res.to_dict(),
        "correlated_certificate": res.certificate.to_dict(),
    }
    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_tmecor_request(payload: Any) -> dict[str, Any]:
    """Compute exact Adversarial Team-Maxmin Equilibrium with Correlation (TMECor) & 3-tier hierarchy."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")
    has_spec = "game_spec_ir" in payload and payload["game_spec_ir"] is not None
    game_id = str(payload.get("game_id", "")).strip()

    if has_spec:
        if not isinstance(payload["game_spec_ir"], dict):
            raise ValueError("'game_spec_ir' must be a JSON object.")
        game = compile_nplayer_game_spec_ir(payload["game_spec_ir"])
        if not game_id:
            game_id = game.name
    else:
        if game_id not in NPLAYER_GAME_REGISTRY:
            raise ValueError(
                f"Provide 'game_spec_ir' or known N-player 'game_id' in {sorted(NPLAYER_GAME_REGISTRY.keys())}; got {game_id!r}."
            )
        game = NPLAYER_GAME_REGISTRY[game_id]()

    raw_team = payload.get("team_players", [0, 1])
    if not isinstance(raw_team, list) or len(raw_team) != 2:
        raise ValueError("'team_players' must be a 2-element integer list.")
    try:
        team_players = (int(raw_team[0]), int(raw_team[1]))
        adv = int(payload["adversary"]) if payload.get("adversary") is not None else None
        tme_restarts = int(payload.get("tme_restarts", 12))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid TMECor parameter: {exc}") from exc

    payoff_mode = str(payload.get("payoff_mode", "team_sum"))
    if payoff_mode not in _VALID_TEAM_PAYOFF_MODES:
        raise ValueError(f"Unsupported payoff_mode '{payoff_mode}'; allowed: {sorted(_VALID_TEAM_PAYOFF_MODES)}.")
    if tme_restarts < 1 or tme_restarts > 64:
        raise ValueError(f"tme_restarts must be in [1, 64], got {tme_restarts!r}.")

    hier = solve_team_equilibrium_hierarchy(
        game,
        team_players=team_players,
        adversary=adv,
        payoff_mode=payoff_mode,
        tme_restarts=tme_restarts,
    )
    adv_idx = hier.adversary
    adv_strat_ser = {
        iset.infoset_id: {
            act: round(float(hier.tmecor.adversary_behavioral_strategy[iset.infoset_id][i]), 8)
            for i, act in enumerate(iset.actions)
        }
        for iset in game.infosets_by_player[adv_idx]
    }
    result: dict[str, Any] = {
        "schema_version": "win-anygame.tmecor.v3",
        "game_id": game_id,
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "team_hierarchy_certificate": hier.to_dict(),
        "adversary_behavioral_strategy": adv_strat_ser,
    }
    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_persuasion_request(payload: Any) -> dict[str, Any]:
    """Solve single-receiver Bayesian Persuasion LP or multi-receiver BCE Information Design LP."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    scenario_id = str(payload.get("scenario_id", "")).strip()
    raw_spec = payload.get("persuasion_spec")
    try:
        grid_res = int(payload.get("grid_resolution", 80))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid grid_resolution: {exc}") from exc
    if grid_res < 10 or grid_res > 400:
        raise ValueError(f"grid_resolution must be in [10, 400], got {grid_res!r}.")

    if raw_spec is not None:
        if not isinstance(raw_spec, dict):
            raise ValueError("'persuasion_spec' must be a JSON object.")
        mode = str(raw_spec.get("mode", "single_receiver")).strip()
        name = str(raw_spec.get("name", "custom_persuasion"))
        states = tuple(str(s) for s in raw_spec.get("states", []))
        prior = np.asarray(raw_spec.get("prior", []), dtype=np.float64)
        if mode == "single_receiver":
            actions = tuple(str(a) for a in raw_spec.get("actions", []))
            spec_s = BayesianPersuasionSpec(
                name=name,
                states=states,
                actions=actions,
                prior=prior,
                sender_u=np.asarray(raw_spec.get("sender_u", []), dtype=np.float64),
                receiver_u=np.asarray(raw_spec.get("receiver_u", []), dtype=np.float64),
            )
            res_s = solve_bayesian_persuasion_lp(spec_s)
            result: dict[str, Any] = {
                "schema_version": "win-anygame.persuasion.v3",
                "mode": "single_receiver",
                "scenario_id": name,
                "persuasion_certificate": res_s.to_dict(),
            }
        elif mode == "multi_receiver":
            acts_per_r = tuple(tuple(str(a) for a in acts) for acts in raw_spec.get("actions_per_receiver", []))
            raw_ru = raw_spec.get("receiver_u", [])
            if not isinstance(raw_ru, list):
                raise ValueError("'receiver_u' must be a list of utility tensors (one per receiver).")
            spec_m = MultiReceiverPersuasionSpec(
                name=name,
                states=states,
                actions_per_receiver=acts_per_r,
                prior=prior,
                sender_u=np.asarray(raw_spec.get("sender_u", []), dtype=np.float64),
                receiver_u=tuple(np.asarray(arr, dtype=np.float64) for arr in raw_ru),
            )
            if spec_m.num_receivers == 2:
                rep_m = analyze_multi_receiver_information_design(spec_m, grid_resolution=grid_res)
                result = {
                    "schema_version": "win-anygame.persuasion.v3",
                    "mode": "multi_receiver",
                    "scenario_id": name,
                    "information_design_report": rep_m.to_dict(),
                    "persuasion_certificate": rep_m.private_bce_result.to_dict(),
                }
            else:
                bce_m = solve_multi_receiver_bce_persuasion_lp(spec_m, verify_via_efg=True)
                result = {
                    "schema_version": "win-anygame.persuasion.v3",
                    "mode": "multi_receiver",
                    "scenario_id": name,
                    "persuasion_certificate": bce_m.to_dict(),
                }
        else:
            raise ValueError(f"Unsupported persuasion mode '{mode}'; expected 'single_receiver' or 'multi_receiver'.")
    elif scenario_id in INFORMATION_DESIGN_SINGLE_REGISTRY:
        spec_s = INFORMATION_DESIGN_SINGLE_REGISTRY[scenario_id]()
        res_s = solve_bayesian_persuasion_lp(spec_s)
        result = {
            "schema_version": "win-anygame.persuasion.v3",
            "mode": "single_receiver",
            "scenario_id": scenario_id,
            "persuasion_certificate": res_s.to_dict(),
        }
    elif scenario_id in INFORMATION_DESIGN_MULTI_REGISTRY:
        spec_m = INFORMATION_DESIGN_MULTI_REGISTRY[scenario_id]()
        rep_m = analyze_multi_receiver_information_design(spec_m, grid_resolution=grid_res)
        result = {
            "schema_version": "win-anygame.persuasion.v3",
            "mode": "multi_receiver",
            "scenario_id": scenario_id,
            "information_design_report": rep_m.to_dict(),
            "persuasion_certificate": rep_m.private_bce_result.to_dict(),
        }
    else:
        allowed = sorted(
            list(INFORMATION_DESIGN_SINGLE_REGISTRY.keys()) + list(INFORMATION_DESIGN_MULTI_REGISTRY.keys())
        )
        raise ValueError(f"Provide 'persuasion_spec' or known 'scenario_id' in {allowed}; got {scenario_id!r}.")

    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_mechanism_design_request(payload: Any) -> dict[str, Any]:
    """Solve Optimal Mechanism / Automated Auction Design (Myerson, Multi-Item MILP/Lottery LP, Combinatorial VCG/DSIC)."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    scenario_id = str(payload.get("scenario_id", "")).strip()
    raw_spec = payload.get("mechanism_spec")

    if raw_spec is not None:
        if not isinstance(raw_spec, dict):
            raise ValueError("'mechanism_spec' must be a JSON object.")
        mode = str(raw_spec.get("mode", "single_item")).strip()
        name = str(raw_spec.get("name", "custom_mechanism"))
        if mode == "single_item":
            spec_1 = SingleItemAuctionSpec(
                name=name,
                bidder_values=tuple(np.asarray(v, dtype=np.float64) for v in raw_spec.get("bidder_values", [])),
                bidder_probs=tuple(np.asarray(p, dtype=np.float64) for p in raw_spec.get("bidder_probs", [])),
                seller_cost=float(raw_spec.get("seller_cost", 0.0)),
            )
            res_1 = solve_single_item_optimal_auction(spec_1, verify_via_efg=(spec_1.num_bidders >= 2))
            result: dict[str, Any] = {
                "schema_version": "win-anygame.mechanism-design.v3",
                "mode": "single_item",
                "scenario_id": name,
                "mechanism_certificate": res_1.to_dict(),
            }
        elif mode == "multi_item":
            bc_raw = raw_spec.get("bundle_costs")
            spec_m = MultiItemMechanismSpec(
                name=name,
                item_names=tuple(str(x) for x in raw_spec.get("item_names", [])),
                type_names=tuple(str(x) for x in raw_spec.get("type_names", [])),
                prior=np.asarray(raw_spec.get("prior", []), dtype=np.float64),
                bundle_values=np.asarray(raw_spec.get("bundle_values", []), dtype=np.float64),
                bundle_costs=np.asarray(bc_raw, dtype=np.float64) if bc_raw is not None else None,
            )
            res_m = solve_multi_item_mechanism(spec_m)
            result = {
                "schema_version": "win-anygame.mechanism-design.v3",
                "mode": "multi_item",
                "scenario_id": name,
                "mechanism_certificate": res_m.to_dict(),
            }
        elif mode == "combinatorial":
            raw_bv = raw_spec.get("bidder_bundle_values", [])
            raw_bp = raw_spec.get("bidder_probs", [])
            raw_ic = raw_spec.get("item_costs", [0.0, 0.0])
            spec_c = CombinatorialAuctionSpec(
                name=name,
                item_names=tuple(str(x) for x in raw_spec.get("item_names", [])),  # type: ignore[arg-type]
                bidder_bundle_values=(np.asarray(raw_bv[0], dtype=np.float64), np.asarray(raw_bv[1], dtype=np.float64)),
                bidder_probs=(np.asarray(raw_bp[0], dtype=np.float64), np.asarray(raw_bp[1], dtype=np.float64)),
                item_costs=(float(raw_ic[0]), float(raw_ic[1])),
            )
            res_c = solve_combinatorial_auction_design(spec_c)
            result = {
                "schema_version": "win-anygame.mechanism-design.v3",
                "mode": "combinatorial",
                "scenario_id": name,
                "mechanism_certificate": res_c.to_dict(),
            }
        else:
            raise ValueError(f"Unsupported mechanism mode '{mode}'; expected 'single_item', 'multi_item', or 'combinatorial'.")
    elif scenario_id in SINGLE_ITEM_AUCTION_REGISTRY:
        res_1 = solve_single_item_optimal_auction(SINGLE_ITEM_AUCTION_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.mechanism-design.v3",
            "mode": "single_item",
            "scenario_id": scenario_id,
            "mechanism_certificate": res_1.to_dict(),
        }
    elif scenario_id in MULTI_ITEM_MECHANISM_REGISTRY:
        res_m = solve_multi_item_mechanism(MULTI_ITEM_MECHANISM_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.mechanism-design.v3",
            "mode": "multi_item",
            "scenario_id": scenario_id,
            "mechanism_certificate": res_m.to_dict(),
        }
    elif scenario_id in COMBINATORIAL_AUCTION_REGISTRY:
        res_c = solve_combinatorial_auction_design(COMBINATORIAL_AUCTION_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.mechanism-design.v3",
            "mode": "combinatorial",
            "scenario_id": scenario_id,
            "mechanism_certificate": res_c.to_dict(),
        }
    else:
        allowed = sorted(
            list(SINGLE_ITEM_AUCTION_REGISTRY.keys())
            + list(MULTI_ITEM_MECHANISM_REGISTRY.keys())
            + list(COMBINATORIAL_AUCTION_REGISTRY.keys())
        )
        raise ValueError(f"Provide 'mechanism_spec' or known 'scenario_id' in {allowed}; got {scenario_id!r}.")

    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_cooperative_matching_request(payload: Any) -> dict[str, Any]:
    """Solve Cooperative TU Games (Core, Bondareva-Shapley, Nucleolus, Kohlberg, Shapley),
    Many-to-One Gale-Shapley DA Matching, or Shapley-Scarf Top Trading Cycles (TTC)."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    scenario_id = str(payload.get("scenario_id", "")).strip()
    raw_spec = payload.get("cooperative_spec")
    audit_sp = bool(payload.get("audit_strategy_proofness", True))

    if raw_spec is not None:
        if not isinstance(raw_spec, dict):
            raise ValueError("'cooperative_spec' must be a JSON object.")
        mode = str(raw_spec.get("mode", "cooperative_tu")).strip()
        name = str(raw_spec.get("name", "custom_cooperative_market"))
        if mode == "cooperative_tu":
            players = raw_spec.get("players")
            coalitions = raw_spec.get("coalitions")
            if not isinstance(players, list) or not isinstance(coalitions, dict):
                raise ValueError("'cooperative_tu' requires list 'players' and dict 'coalitions'.")
            spec_tu = CooperativeGameSpec.from_coalition_map(
                name=name,
                players=[str(p) for p in players],
                coalitions={str(k): float(v) for k, v in coalitions.items()},
                metadata=dict(raw_spec.get("metadata") or {}),
            )
            rep_tu = solve_cooperative_game(spec_tu)
            result: dict[str, Any] = {
                "schema_version": "win-anygame.cooperative-matching.v3",
                "mode": "cooperative_tu",
                "scenario_id": name,
                "cooperative_certificate": rep_tu.to_dict(),
            }
        elif mode == "matching_da":
            proposers = tuple(str(x) for x in raw_spec.get("proposers", []))
            receivers = tuple(str(x) for x in raw_spec.get("receivers", []))
            p_prefs_raw = raw_spec.get("proposer_prefs", {})
            r_prefs_raw = raw_spec.get("receiver_prefs", {})
            r_caps_raw = raw_spec.get("receiver_capacities", {})
            if not isinstance(p_prefs_raw, dict) or not isinstance(r_prefs_raw, dict) or not isinstance(r_caps_raw, dict):
                raise ValueError("'matching_da' requires dict 'proposer_prefs', 'receiver_prefs', 'receiver_capacities'.")
            spec_da = TwoSidedMatchingSpec(
                name=name,
                proposers=proposers,
                receivers=receivers,
                proposer_prefs={str(k): tuple(str(v) for v in lst) for k, lst in p_prefs_raw.items()},
                receiver_prefs={str(k): tuple(str(v) for v in lst) for k, lst in r_prefs_raw.items()},
                receiver_capacities={str(k): int(v) for k, v in r_caps_raw.items()},
                metadata=dict(raw_spec.get("metadata") or {}),
            )
            rep_da = solve_gale_shapley_matching(spec_da, audit_strategy_proofness=audit_sp)
            result = {
                "schema_version": "win-anygame.cooperative-matching.v3",
                "mode": "matching_da",
                "scenario_id": name,
                "cooperative_certificate": rep_da.to_dict(),
            }
        elif mode == "exchange_ttc":
            agents = tuple(str(x) for x in raw_spec.get("agents", []))
            endow_raw = raw_spec.get("initial_endowments", {})
            prefs_raw = raw_spec.get("preferences", {})
            if not isinstance(endow_raw, dict) or not isinstance(prefs_raw, dict):
                raise ValueError("'exchange_ttc' requires dict 'initial_endowments' and 'preferences'.")
            spec_ttc = TopTradingCyclesSpec(
                name=name,
                agents=agents,
                initial_endowments={str(k): str(v) for k, v in endow_raw.items()},
                preferences={str(k): tuple(str(v) for v in lst) for k, lst in prefs_raw.items()},
                metadata=dict(raw_spec.get("metadata") or {}),
            )
            rep_ttc = solve_top_trading_cycles(spec_ttc, audit_strategy_proofness=audit_sp)
            result = {
                "schema_version": "win-anygame.cooperative-matching.v3",
                "mode": "exchange_ttc",
                "scenario_id": name,
                "cooperative_certificate": rep_ttc.to_dict(),
            }
        else:
            raise ValueError(
                f"Unsupported cooperative_spec mode '{mode}'; expected 'cooperative_tu', 'matching_da', or 'exchange_ttc'."
            )
    elif scenario_id in COOPERATIVE_GAME_REGISTRY:
        rep_tu = solve_cooperative_game(COOPERATIVE_GAME_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.cooperative-matching.v3",
            "mode": "cooperative_tu",
            "scenario_id": scenario_id,
            "cooperative_certificate": rep_tu.to_dict(),
        }
    elif scenario_id in MATCHING_MARKET_REGISTRY:
        rep_da = solve_gale_shapley_matching(
            MATCHING_MARKET_REGISTRY[scenario_id](),
            audit_strategy_proofness=audit_sp,
        )
        result = {
            "schema_version": "win-anygame.cooperative-matching.v3",
            "mode": "matching_da",
            "scenario_id": scenario_id,
            "cooperative_certificate": rep_da.to_dict(),
        }
    elif scenario_id in TTC_EXCHANGE_REGISTRY:
        rep_ttc = solve_top_trading_cycles(
            TTC_EXCHANGE_REGISTRY[scenario_id](),
            audit_strategy_proofness=audit_sp,
        )
        result = {
            "schema_version": "win-anygame.cooperative-matching.v3",
            "mode": "exchange_ttc",
            "scenario_id": scenario_id,
            "cooperative_certificate": rep_ttc.to_dict(),
        }
    else:
        allowed = sorted(
            list(COOPERATIVE_GAME_REGISTRY.keys())
            + list(MATCHING_MARKET_REGISTRY.keys())
            + list(TTC_EXCHANGE_REGISTRY.keys())
        )
        raise ValueError(f"Provide 'cooperative_spec' or known 'scenario_id' in {allowed}; got {scenario_id!r}.")

    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_stochastic_game_request(payload: Any) -> dict[str, Any]:
    """Solve Infinite-Horizon Discounted Stochastic / Markov Games (Zero-Sum Hoffman-Karp,
    General-Sum MPE, Correlated MPE) or Repeated-Game Folk Theorem & Grim-Trigger SPE."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    scenario_id = str(payload.get("scenario_id", "")).strip()
    raw_spec = payload.get("stochastic_spec")
    req_mode = str(payload.get("mode", "")).strip()

    if raw_spec is not None:
        if not isinstance(raw_spec, dict):
            raise ValueError("'stochastic_spec' must be a JSON object.")
        mode = req_mode or str(raw_spec.get("mode", "general_sum_markov")).strip()
        if mode == "repeated_folk":
            spec_rep = RepeatedGameSpec.from_dict(raw_spec)
            rep_res = solve_repeated_game_folk_theorem(spec_rep)
            result: dict[str, Any] = {
                "schema_version": "win-anygame.stochastic-game.v3",
                "mode": "repeated_folk",
                "scenario_id": spec_rep.name,
                "stochastic_certificate": rep_res.to_dict(),
            }
        elif mode == "zero_sum_markov":
            spec_sg = DiscountedStochasticGameSpec.from_dict(raw_spec)
            zs_res = solve_zero_sum_stochastic_game(spec_sg)
            result = {
                "schema_version": "win-anygame.stochastic-game.v3",
                "mode": "zero_sum_markov",
                "scenario_id": spec_sg.name,
                "stochastic_certificate": zs_res.to_dict(),
            }
        elif mode == "general_sum_markov":
            spec_sg = DiscountedStochasticGameSpec.from_dict(raw_spec)
            gs_res = solve_general_sum_markov_game(spec_sg)
            result = {
                "schema_version": "win-anygame.stochastic-game.v3",
                "mode": "general_sum_markov",
                "scenario_id": spec_sg.name,
                "stochastic_certificate": gs_res.to_dict(),
            }
        elif mode == "correlated_markov":
            spec_sg = DiscountedStochasticGameSpec.from_dict(raw_spec)
            cm_res = solve_correlated_markov_equilibrium(spec_sg)
            result = {
                "schema_version": "win-anygame.stochastic-game.v3",
                "mode": "correlated_markov",
                "scenario_id": spec_sg.name,
                "stochastic_certificate": cm_res.to_dict(),
            }
        else:
            raise ValueError(
                f"Unsupported stochastic_spec mode '{mode}'; expected 'zero_sum_markov', 'general_sum_markov', 'correlated_markov', or 'repeated_folk'."
            )
    elif scenario_id in STOCHASTIC_ZERO_SUM_REGISTRY:
        zs_res = solve_zero_sum_stochastic_game(STOCHASTIC_ZERO_SUM_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.stochastic-game.v3",
            "mode": "zero_sum_markov",
            "scenario_id": scenario_id,
            "stochastic_certificate": zs_res.to_dict(),
        }
    elif scenario_id in STOCHASTIC_GENERAL_SUM_REGISTRY:
        spec_sg = STOCHASTIC_GENERAL_SUM_REGISTRY[scenario_id]()
        if req_mode == "general_sum_markov":
            gs_res = solve_general_sum_markov_game(spec_sg)
            result = {
                "schema_version": "win-anygame.stochastic-game.v3",
                "mode": "general_sum_markov",
                "scenario_id": scenario_id,
                "stochastic_certificate": gs_res.to_dict(),
            }
        else:
            cm_res = solve_correlated_markov_equilibrium(spec_sg)
            result = {
                "schema_version": "win-anygame.stochastic-game.v3",
                "mode": "correlated_markov",
                "scenario_id": scenario_id,
                "stochastic_certificate": cm_res.to_dict(),
            }
    elif scenario_id in REPEATED_GAME_REGISTRY:
        rep_res = solve_repeated_game_folk_theorem(REPEATED_GAME_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.stochastic-game.v3",
            "mode": "repeated_folk",
            "scenario_id": scenario_id,
            "stochastic_certificate": rep_res.to_dict(),
        }
    else:
        allowed = sorted(
            list(STOCHASTIC_ZERO_SUM_REGISTRY.keys())
            + list(STOCHASTIC_GENERAL_SUM_REGISTRY.keys())
            + list(REPEATED_GAME_REGISTRY.keys())
        )
        raise ValueError(f"Provide 'stochastic_spec' or known 'scenario_id' in {allowed}; got {scenario_id!r}.")

    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_congestion_routing_request(payload: Any) -> dict[str, Any]:
    """Solve Non-Atomic Selfish Routing (Wardrop, Social Optimum, Pigouvian Tolling, Braess Audit)
    or Atomic Congestion / Rosenthal Potential Games (ALL PNEs, FIP, PoA, PoS)."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    scenario_id = str(payload.get("scenario_id", "")).strip()
    raw_spec = payload.get("routing_spec")
    run_braess = bool(payload.get("run_braess_audit", True))

    if raw_spec is not None:
        if not isinstance(raw_spec, dict):
            raise ValueError("'routing_spec' must be a JSON object.")
        mode = str(raw_spec.get("mode", "nonatomic_routing")).strip()
        if mode == "nonatomic_routing":
            spec_na = NonAtomicRoutingSpec.from_dict(raw_spec)
            rep_na = solve_nonatomic_routing_game(spec_na, run_braess_audit=run_braess)
            result: dict[str, Any] = {
                "schema_version": "win-anygame.congestion-routing.v3",
                "mode": "nonatomic_routing",
                "scenario_id": spec_na.name,
                "routing_certificate": rep_na.to_dict(),
            }
        elif mode == "atomic_congestion":
            spec_at = AtomicCongestionGameSpec.from_dict(raw_spec)
            rep_at = solve_atomic_congestion_game(spec_at)
            result = {
                "schema_version": "win-anygame.congestion-routing.v3",
                "mode": "atomic_congestion",
                "scenario_id": spec_at.name,
                "routing_certificate": rep_at.to_dict(),
            }
        else:
            raise ValueError(
                f"Unsupported routing_spec mode '{mode}'; expected 'nonatomic_routing' or 'atomic_congestion'."
            )
    elif scenario_id in NONATOMIC_ROUTING_REGISTRY:
        rep_na = solve_nonatomic_routing_game(
            NONATOMIC_ROUTING_REGISTRY[scenario_id](),
            run_braess_audit=run_braess,
        )
        result = {
            "schema_version": "win-anygame.congestion-routing.v3",
            "mode": "nonatomic_routing",
            "scenario_id": scenario_id,
            "routing_certificate": rep_na.to_dict(),
        }
    elif scenario_id in ATOMIC_CONGESTION_REGISTRY:
        rep_at = solve_atomic_congestion_game(ATOMIC_CONGESTION_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.congestion-routing.v3",
            "mode": "atomic_congestion",
            "scenario_id": scenario_id,
            "routing_certificate": rep_at.to_dict(),
        }
    else:
        allowed = sorted(
            list(NONATOMIC_ROUTING_REGISTRY.keys())
            + list(ATOMIC_CONGESTION_REGISTRY.keys())
        )
        raise ValueError(f"Provide 'routing_spec' or known 'scenario_id' in {allowed}; got {scenario_id!r}.")

    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_bargaining_markets_request(payload: Any) -> dict[str, Any]:
    """Solve Axiomatic Polyhedral Bargaining (NBS & KSBS), Strategic Rubinstein Alternating-Offers
    with Outside Options, or Competitive Fisher Market / Varian CEEI Fair Division."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    scenario_id = str(payload.get("scenario_id", "")).strip()
    raw_spec = payload.get("market_spec")

    if raw_spec is not None:
        if not isinstance(raw_spec, dict):
            raise ValueError("'market_spec' must be a JSON object.")
        mode = str(raw_spec.get("mode", "axiomatic_bargaining")).strip()
        if mode == "axiomatic_bargaining":
            spec_b = BargainingSpec.from_dict(raw_spec)
            rep_b = solve_bargaining_problem(spec_b)
            result: dict[str, Any] = {
                "schema_version": "win-anygame.bargaining-markets.v3",
                "mode": "axiomatic_bargaining",
                "scenario_id": spec_b.name,
                "market_certificate": rep_b.to_dict(),
            }
        elif mode == "rubinstein_bargaining":
            spec_r = RubinsteinBargainingSpec.from_dict(raw_spec)
            rep_r = solve_rubinstein_bargaining(spec_r)
            result = {
                "schema_version": "win-anygame.bargaining-markets.v3",
                "mode": "rubinstein_bargaining",
                "scenario_id": spec_r.name,
                "market_certificate": rep_r.to_dict(),
            }
        elif mode == "fisher_market":
            spec_f = FisherMarketSpec.from_dict(raw_spec)
            rep_f = solve_fisher_market_equilibrium(spec_f)
            result = {
                "schema_version": "win-anygame.bargaining-markets.v3",
                "mode": "fisher_market",
                "scenario_id": spec_f.name,
                "market_certificate": rep_f.to_dict(),
            }
        else:
            raise ValueError(
                f"Unsupported market_spec mode '{mode}'; expected 'axiomatic_bargaining', "
                "'rubinstein_bargaining', or 'fisher_market'."
            )
    elif scenario_id in BARGAINING_REGISTRY:
        rep_b = solve_bargaining_problem(BARGAINING_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.bargaining-markets.v3",
            "mode": "axiomatic_bargaining",
            "scenario_id": scenario_id,
            "market_certificate": rep_b.to_dict(),
        }
    elif scenario_id in RUBINSTEIN_REGISTRY:
        rep_r = solve_rubinstein_bargaining(RUBINSTEIN_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.bargaining-markets.v3",
            "mode": "rubinstein_bargaining",
            "scenario_id": scenario_id,
            "market_certificate": rep_r.to_dict(),
        }
    elif scenario_id in FISHER_MARKET_REGISTRY:
        rep_f = solve_fisher_market_equilibrium(FISHER_MARKET_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.bargaining-markets.v3",
            "mode": "fisher_market",
            "scenario_id": scenario_id,
            "market_certificate": rep_f.to_dict(),
        }
    else:
        allowed = sorted(
            list(BARGAINING_REGISTRY.keys())
            + list(RUBINSTEIN_REGISTRY.keys())
            + list(FISHER_MARKET_REGISTRY.keys())
        )
        raise ValueError(f"Provide 'market_spec' or known 'scenario_id' in {allowed}; got {scenario_id!r}.")

    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_contract_theory_request(payload: Any) -> dict[str, Any]:
    """Solve Principal-Agent Moral Hazard (General/Monotone/Linear + DRTC), Team Moral Hazard
    (Holmström Budget-Breaking), or Adverse Selection Non-Linear Screening (Mussa-Rosen / Myerson Ironing)."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    scenario_id = str(payload.get("scenario_id", "")).strip()
    raw_spec = payload.get("contract_spec")

    if raw_spec is not None:
        if not isinstance(raw_spec, dict):
            raise ValueError("'contract_spec' must be a JSON object.")
        mode = str(raw_spec.get("mode", "moral_hazard")).strip()
        if mode == "moral_hazard":
            spec_mh = MoralHazardContractSpec.from_dict(raw_spec)
            rep_mh = solve_moral_hazard_contract(spec_mh)
            result: dict[str, Any] = {
                "schema_version": "win-anygame.contract-theory.v3",
                "mode": "moral_hazard",
                "scenario_id": spec_mh.name,
                "contract_certificate": rep_mh.to_dict(),
            }
        elif mode == "team_moral_hazard":
            spec_tm = TeamMoralHazardSpec.from_dict(raw_spec)
            rep_tm = solve_team_moral_hazard(spec_tm)
            result = {
                "schema_version": "win-anygame.contract-theory.v3",
                "mode": "team_moral_hazard",
                "scenario_id": spec_tm.name,
                "contract_certificate": rep_tm.to_dict(),
            }
        elif mode == "nonlinear_screening":
            spec_sc = ScreeningMenuSpec.from_dict(raw_spec)
            rep_sc = solve_nonlinear_screening_menu(spec_sc)
            result = {
                "schema_version": "win-anygame.contract-theory.v3",
                "mode": "nonlinear_screening",
                "scenario_id": spec_sc.name,
                "contract_certificate": rep_sc.to_dict(),
            }
        else:
            raise ValueError(
                f"Unsupported contract_spec mode '{mode}'; expected 'moral_hazard', "
                "'team_moral_hazard', or 'nonlinear_screening'."
            )
    elif scenario_id in MORAL_HAZARD_REGISTRY:
        rep_mh = solve_moral_hazard_contract(MORAL_HAZARD_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.contract-theory.v3",
            "mode": "moral_hazard",
            "scenario_id": scenario_id,
            "contract_certificate": rep_mh.to_dict(),
        }
    elif scenario_id in TEAM_MORAL_HAZARD_REGISTRY:
        rep_tm = solve_team_moral_hazard(TEAM_MORAL_HAZARD_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.contract-theory.v3",
            "mode": "team_moral_hazard",
            "scenario_id": scenario_id,
            "contract_certificate": rep_tm.to_dict(),
        }
    elif scenario_id in SCREENING_MENU_REGISTRY:
        rep_sc = solve_nonlinear_screening_menu(SCREENING_MENU_REGISTRY[scenario_id]())
        result = {
            "schema_version": "win-anygame.contract-theory.v3",
            "mode": "nonlinear_screening",
            "scenario_id": scenario_id,
            "contract_certificate": rep_sc.to_dict(),
        }
    else:
        allowed = sorted(
            list(MORAL_HAZARD_REGISTRY.keys())
            + list(TEAM_MORAL_HAZARD_REGISTRY.keys())
            + list(SCREENING_MENU_REGISTRY.keys())
        )
        raise ValueError(f"Provide 'contract_spec' or known 'scenario_id' in {allowed}; got {scenario_id!r}.")

    result["response_sha256"] = _sha256_canonical(result)
    return result


def handle_solve_request(payload: Any) -> dict[str, Any]:
    """Execute the complete Win-AnyGame 1mm Diamond Kernel pipeline for a solve request."""
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")
    if "game_spec_ir" not in payload or not isinstance(payload["game_spec_ir"], dict):
        raise ValueError("Missing required dict field 'game_spec_ir'.")

    game = compile_game_spec_ir(
        game_spec_ir=payload["game_spec_ir"],
        information_sets=payload.get("information_sets"),
        payoff_matrix=payload.get("payoff_matrix"),
    )

    raw_opts = payload.get("solver_options")
    if raw_opts is None:
        opts: dict[str, Any] = {}
    elif isinstance(raw_opts, dict):
        opts = dict(raw_opts)
    else:
        raise ValueError("'solver_options' must be a JSON object if provided.")

    method = str(opts.get("method", "auto"))
    if method not in _VALID_SOLVER_METHODS:
        raise ValueError(f"Unsupported solver method '{method}'; allowed: {sorted(_VALID_SOLVER_METHODS)}.")

    try:
        target_epsilon = float(opts.get("target_epsilon", 1e-4))
        cfr_max_iters = int(opts.get("cfr_max_iterations", 10_000))
        focal_player = int(opts.get("focal_player", 0))
        default_budget = 0.05 * max(1.0, game.payoff_max[0] - game.payoff_min[0])
        max_exp_budget = float(opts.get("max_exploitability_budget", default_budget))
        l1_raw = opts.get("l1_trust_radius")
        l1_radius = float(l1_raw) if l1_raw is not None else None
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric field in solver_options: {exc}") from exc

    if not np.isfinite(target_epsilon) or target_epsilon <= 0.0:
        raise ValueError(f"target_epsilon must be finite and > 0, got {target_epsilon!r}.")
    if cfr_max_iters < 1 or cfr_max_iters > 500_000:
        raise ValueError(f"cfr_max_iterations must be in [1, 500000], got {cfr_max_iters!r}.")
    if focal_player not in (0, 1):
        raise ValueError(f"focal_player must be 0 or 1, got {focal_player!r}.")
    if not np.isfinite(max_exp_budget) or max_exp_budget < 0.0:
        raise ValueError(f"max_exploitability_budget must be finite and >= 0, got {max_exp_budget!r}.")
    if l1_radius is not None and (not np.isfinite(l1_radius) or l1_radius < 0.0):
        raise ValueError(f"l1_trust_radius must be finite and >= 0, got {l1_radius!r}.")

    raw_priors = payload.get("opponent_priors")
    if raw_priors is not None and not isinstance(raw_priors, dict):
        raise ValueError("'opponent_priors' must be a JSON object if provided.")

    refine_qp = bool(opts.get("refine_quasi_perfect", False))
    seq_report_dict: dict[str, Any] | None = None
    if refine_qp:
        qp_res = solve_quasi_perfect_equilibrium(game, target_epsilon=target_epsilon)
        profile = qp_res.profile
        cert = qp_res.nash_certificate
        solver_meta = {
            "solver": qp_res.solver,
            "elapsed_seconds": qp_res.elapsed_seconds,
            "tremble_eps": qp_res.tremble_eps,
        }
        seq_report_dict = qp_res.sequential_report.to_dict()
    else:
        profile, cert, solver_meta = solve_nash_auto(
            game,
            method=method,  # type: ignore[arg-type]
            target_epsilon=target_epsilon,
            cfr_max_iterations=cfr_max_iters,
        )
    proof_receipt, _ = formally_verify_equilibrium(
        game,
        profile,
        epsilon_threshold=target_epsilon,
        check_dominance=bool(opts.get("check_dominance", True)),
    )

    opp_prior = _parse_opponent_prior(game, focal_player, raw_priors)
    exp_res = solve_constrained_exploitative_br(
        game=game,
        player=focal_player,
        opponent_prior=opp_prior,
        max_exploitability_budget=max_exp_budget,
        nash_profile=profile,
        l1_trust_radius=l1_radius,
    )

    result: dict[str, Any] = {
        "schema_version": "win-anygame.solve.v3",
        "game_spec_ir": payload["game_spec_ir"],
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "structure": {
            "num_nodes": game.num_nodes,
            "num_terminals": game.num_terminals,
            "num_infosets_p0": game.num_infosets[0],
            "num_infosets_p1": game.num_infosets[1],
            "num_sequences_p0": game.num_sequences[0],
            "num_sequences_p1": game.num_sequences[1],
            "is_zero_sum": game.is_zero_sum,
            "is_constant_sum": game.is_constant_sum,
        },
        "solver_meta": solver_meta,
        "nash_mixed_strategy": profile.to_serializable(game, precision=12),
        "exploitability_epsilon": cert.max_exploitability,
        "relative_exploitability": cert.relative_exploitability,
        "exploitability_certificate": cert.to_dict(),
        "formal_proof_receipt": proof_receipt.to_dict(),
        "sequential_rationality_report": seq_report_dict,
        "best_response_tree": {
            "player_0_best_response": cert.br_tree_p0,
            "player_1_best_response": cert.br_tree_p1,
        },
        "expected_ev_lift_proof": {
            "focal_player": focal_player,
            "nash_ev_vs_opponent_prior": round(exp_res.nash_ev_vs_prior, 6),
            "constrained_exploitative_ev_vs_prior": round(exp_res.exploitative_ev_vs_prior, 6),
            "unconstrained_br_ev_vs_prior": round(exp_res.unconstrained_br_ev_vs_prior, 6),
            "ev_lift_abs": round(exp_res.ev_lift_abs, 6),
            "ev_lift_pct": round(exp_res.ev_lift_pct, 2),
            "max_exploitability_budget": round(exp_res.max_exploitability_budget, 6),
            "worst_case_safety_floor": round(exp_res.worst_case_safety_floor, 6),
            "verified_worst_case_ev": round(exp_res.verified_worst_case_ev, 6),
            "verified_worst_case_regret_vs_security": round(exp_res.verified_worst_case_regret_vs_security, 6),
            "constrained_exploitative_strategy": exp_res.action_summary,
        },
        "metadata": game.metadata,
    }
    result["response_sha256"] = _sha256_canonical(result)
    return result


class _EmperorHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, indent=2, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "kernel": "win-anygame-v3"})
            return
        if self.path == "/v3/games":
            self._send_json(HTTPStatus.OK, list_registered_games())
            return
        if self.path == "/v3/schema":
            self._send_json(HTTPStatus.OK, get_api_schema())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET path '{self.path}'"})

    def do_POST(self) -> None:
        if self.path not in (
            "/v3/game/solve",
            "/v3/game/verify",
            "/v3/game/stackelberg",
            "/v3/game/resolve-subgame",
            "/v3/game/solve-nplayer",
            "/v3/game/efce-welfare",
            "/v3/game/tmecor",
            "/v3/game/persuasion",
            "/v3/game/mechanism-design",
            "/v3/game/cooperative-matching",
            "/v3/game/stochastic-game",
            "/v3/game/congestion-routing",
            "/v3/game/bargaining-markets",
            "/v3/game/contract-theory",
        ):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST path '{self.path}'"})
            return
        try:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid Content-Length: {raw_len!r}"})
                return
            if length < 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Negative Content-Length not allowed."})
                return
            if length > MAX_REQUEST_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Payload exceeds {MAX_REQUEST_BYTES} bytes limit."},
                )
                return
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            if self.path == "/v3/game/solve":
                result = handle_solve_request(payload)
            elif self.path == "/v3/game/verify":
                result = handle_verify_request(payload)
            elif self.path == "/v3/game/stackelberg":
                result = handle_stackelberg_request(payload)
            elif self.path == "/v3/game/resolve-subgame":
                result = handle_resolve_subgame_request(payload)
            elif self.path == "/v3/game/solve-nplayer":
                result = handle_solve_nplayer_request(payload)
            elif self.path == "/v3/game/efce-welfare":
                result = handle_efce_welfare_request(payload)
            elif self.path == "/v3/game/tmecor":
                result = handle_tmecor_request(payload)
            elif self.path == "/v3/game/persuasion":
                result = handle_persuasion_request(payload)
            elif self.path == "/v3/game/mechanism-design":
                result = handle_mechanism_design_request(payload)
            elif self.path == "/v3/game/cooperative-matching":
                result = handle_cooperative_matching_request(payload)
            elif self.path == "/v3/game/stochastic-game":
                result = handle_stochastic_game_request(payload)
            elif self.path == "/v3/game/congestion-routing":
                result = handle_congestion_routing_request(payload)
            elif self.path == "/v3/game/bargaining-markets":
                result = handle_bargaining_markets_request(payload)
            else:
                result = handle_contract_theory_request(payload)
            self._send_json(HTTPStatus.OK, result)
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


class EmperorShellServer(ThreadingHTTPServer):
    """Lightweight stdlib ThreadingHTTPServer exposing /v3/game/solve, /v3/game/verify, /v3/games, /v3/schema."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8088) -> None:
        super().__init__((host, port), _EmperorHTTPHandler)


if __name__ == "__main__":
    srv = EmperorShellServer("127.0.0.1", 8088)
    print("Win-AnyGame Emperor Shell listening on http://127.0.0.1:8088/v3/game/solve")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.server_close()
