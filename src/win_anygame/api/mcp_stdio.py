"""Zero-dependency Stdio JSON-RPC 2.0 MCP Server for Win-AnyGame (WISH-V3-08).

Exposes 4 surgical 1mm-kernel tools over standard newline-delimited JSON-RPC 2.0 stdio:
- `win_anygame_list_games`: list all compiled canonical & calibrated commercial games.
- `win_anygame_solve`: compile + solve any game_spec_ir with exact Nash + Safe Exploitation + formal proof.
- `win_anygame_verify`: independently audit any claimed behavioral strategy profile.
- `win_anygame_verify_provenance`: cryptographically audit external public data SHA-256 receipts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from win_anygame.api.server import (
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
from win_anygame.data.harvester import verify_provenance_manifest

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS_CATALOG: list[dict[str, Any]] = [
    {
        "name": "win_anygame_list_games",
        "description": "List all 8 registered canonical and live-data-calibrated extensive-form games with SHA-256 digests.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "win_anygame_solve",
        "description": "Compile and solve any game_spec_ir for exact Nash equilibrium (eps < 1e-4) and constrained safe-exploitative best response.",
        "inputSchema": {
            "type": "object",
            "required": ["game_spec_ir"],
            "properties": {
                "game_spec_ir": {"type": "object"},
                "information_sets": {"type": "object"},
                "payoff_matrix": {"type": "array"},
                "opponent_priors": {"type": "object"},
                "solver_options": {"type": "object"},
            },
        },
    },
    {
        "name": "win_anygame_verify",
        "description": "Independently verify any claimed behavioral strategy profile via exact Best-Response DP/LP and strict dominance.",
        "inputSchema": {
            "type": "object",
            "required": ["game_spec_ir", "strategy_profile"],
            "properties": {
                "game_spec_ir": {"type": "object"},
                "strategy_profile": {"type": "object"},
                "target_epsilon": {"type": "number"},
            },
        },
    },
    {
        "name": "win_anygame_verify_provenance",
        "description": "Cryptographically verify SHA-256 integrity of external public calibration feeds (Azure, SEC EDGAR, GSA, UK FTS, EU TED).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "data_dir": {"type": "string"},
            },
        },
    },
    {
        "name": "win_anygame_stackelberg",
        "description": "Compute exact Extensive-Form Strong Stackelberg Equilibrium (EF-SSE) commitment strategy and certify Leadership Value Theorem.",
        "inputSchema": {
            "type": "object",
            "required": ["game_spec_ir"],
            "properties": {
                "game_spec_ir": {"type": "object"},
                "payoff_matrix": {"type": "array"},
                "leader": {"enum": [0, 1]},
                "time_limit_sec": {"type": "number"},
            },
        },
    },
    {
        "name": "win_anygame_resolve_subgame",
        "description": "Real-Time Safe Nested Subgame Solving (Reach-Maxmargin / Maxmargin / Gadget LP / General-Sum Safe) with certified non-increasing full-game exploitability.",
        "inputSchema": {
            "type": "object",
            "required": ["game_spec_ir"],
            "properties": {
                "game_spec_ir": {"type": "object"},
                "public_tag": {"type": "string"},
                "entry_nodes": {"type": "array"},
                "player": {"enum": [0, 1]},
                "method": {"enum": ["reach_maxmargin", "maxmargin", "resolve", "general_sum_safe", "unsafe"]},
                "blueprint_cfr_iterations": {"type": "integer"},
            },
        },
    },
    {
        "name": "win_anygame_solve_nplayer",
        "description": "Solve N-player (N >= 2) extensive-form games (builtin or declarative GameSpecIR) for certified EFCE/EFCCE/NFCCE (<1e-4) or exact Social-Welfare CE LP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "game_id": {"enum": sorted(NPLAYER_GAME_REGISTRY.keys())},
                "game_spec_ir": {"type": "object"},
                "method": {"enum": ["icfr_efce", "pcfr_plus", "dcfr", "cfr_plus", "welfare_ce_lp"]},
                "max_iterations": {"type": "integer"},
                "target_epsilon": {"type": "number"},
            },
        },
    },
    {
        "name": "win_anygame_efce_welfare",
        "description": "Compute exact realizable Social-Welfare-Optimal EFCE / EFCCE / NFCCE mediator mechanism via Dantzig-Wolfe Column Generation + von Stengel-Forges Correlation-Plan LP upper bound.",
        "inputSchema": {
            "type": "object",
            "required": ["game_spec_ir"],
            "properties": {
                "game_spec_ir": {"type": "object"},
                "concept": {"enum": ["efce", "efcce", "nfcce"]},
                "objective_weights": {"type": "array"},
            },
        },
    },
    {
        "name": "win_anygame_tmecor",
        "description": "Compute exact Adversarial Team-Maxmin Equilibrium with Correlation (TMECor) via Column-Generation LP + Exact Sparse MILP Pricing Oracle and certify 3-tier hierarchy (TME_uncorr <= TMECor <= Team-Comm-Causal).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "game_id": {"enum": sorted(NPLAYER_GAME_REGISTRY.keys())},
                "game_spec_ir": {"type": "object"},
                "team_players": {"type": "array", "items": {"type": "integer"}},
                "adversary": {"type": "integer"},
                "payoff_mode": {"enum": ["team_sum", "neg_adversary"]},
                "tme_restarts": {"type": "integer"},
            },
        },
    },
    {
        "name": "win_anygame_persuasion",
        "description": "Exact Bayesian Persuasion (Kamenica-Gentzkow 2011 Concavification LP + dual hyperplane proof) & Multi-Receiver Information Design (Bergemann-Morris 2016 Private BCE LP vs Public Persuasion + closed-loop EFG certification).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario_id": {
                    "enum": sorted(
                        list(INFORMATION_DESIGN_SINGLE_REGISTRY.keys())
                        + list(INFORMATION_DESIGN_MULTI_REGISTRY.keys())
                    )
                },
                "persuasion_spec": {"type": "object"},
                "grid_resolution": {"type": "integer"},
            },
        },
    },
    {
        "name": "win_anygame_mechanism_design",
        "description": "Exact Automated Optimal Mechanism & Auction Design: Myerson (1981) Ironed Virtual-Value Auction + DSIC/BIC LP + Multi-Item Deterministic Menu MILP / Randomized Lottery LP + 2x2 Combinatorial VCG vs Optimal DSIC + closed-loop EFG truthfulness certification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario_id": {
                    "enum": sorted(
                        list(SINGLE_ITEM_AUCTION_REGISTRY.keys())
                        + list(MULTI_ITEM_MECHANISM_REGISTRY.keys())
                        + list(COMBINATORIAL_AUCTION_REGISTRY.keys())
                    )
                },
                "mechanism_spec": {"type": "object"},
            },
        },
    },
    {
        "name": "win_anygame_cooperative_matching",
        "description": "Exact Cooperative TU-Game Theory (Least-Core LP + Bondareva-Shapley Dual Balancedness, Sequential LP Nucleolus + Kohlberg 1971 Balancedness Proof, Shapley Value) & Matching Market Design (Many-to-One Gale-Shapley DA + Rural Hospitals + Lattice + Strategy-Proofness, Shapley-Scarf TTC + Strict Core).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario_id": {
                    "enum": sorted(
                        list(COOPERATIVE_GAME_REGISTRY.keys())
                        + list(MATCHING_MARKET_REGISTRY.keys())
                        + list(TTC_EXCHANGE_REGISTRY.keys())
                    )
                },
                "cooperative_spec": {"type": "object"},
                "audit_strategy_proofness": {"type": "boolean"},
            },
        },
    },
    {
        "name": "win_anygame_stochastic_game",
        "description": "Exact Infinite-Horizon Discounted Stochastic / Markov Games (Zero-Sum Hoffman-Karp Policy Iteration, General-Sum Stationary MPE with KKT-Newton Polish, Welfare-Optimal Correlated MPE, Puterman MDP-LP Bellman Certification) & Repeated-Game Folk Theorem / Grim-Trigger SPE.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario_id": {
                    "enum": sorted(
                        list(STOCHASTIC_ZERO_SUM_REGISTRY.keys())
                        + list(STOCHASTIC_GENERAL_SUM_REGISTRY.keys())
                        + list(REPEATED_GAME_REGISTRY.keys())
                    )
                },
                "stochastic_spec": {"type": "object"},
                "mode": {"enum": ["zero_sum_markov", "general_sum_markov", "correlated_markov", "repeated_folk"]},
            },
        },
    },
    {
        "name": "win_anygame_congestion_routing",
        "description": "Exact Non-Atomic Network Routing (Beckmann Wardrop Equilibrium, Social Optimum, Roughgarden-Tardos PoA, Optimal Pigouvian Marginal-Cost Tolling, Braess's Paradox Edge Auditor) & Atomic Congestion / Rosenthal Potential Games (ALL PNEs, PoA, PoS, FIP).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario_id": {
                    "enum": sorted(
                        list(NONATOMIC_ROUTING_REGISTRY.keys())
                        + list(ATOMIC_CONGESTION_REGISTRY.keys())
                    )
                },
                "routing_spec": {"type": "object"},
                "run_braess_audit": {"type": "boolean"},
            },
        },
    },
    {
        "name": "win_anygame_bargaining_markets",
        "description": "Exact Algorithmic Bargaining (Weighted Nash Bargaining NBS, Kalai-Smorodinsky KSBS, Strategic Rubinstein Alternating-Offers + Outside-Option Principle & BRW Limit) & Competitive Fisher Market / Varian CEEI Fair Division (Eisenberg-Gale Dual + DPSV MBB Polish + Pareto/EF/Proportionality certification).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario_id": {
                    "enum": sorted(
                        list(BARGAINING_REGISTRY.keys())
                        + list(RUBINSTEIN_REGISTRY.keys())
                        + list(FISHER_MARKET_REGISTRY.keys())
                    )
                },
                "market_spec": {"type": "object"},
            },
        },
    },
    {
        "name": "win_anygame_contract_theory",
        "description": "Exact Principal-Agent Moral Hazard (Grossman-Hart LP, Monotone LL, Optimal Linear & DRTC 2019 Approximation Bound), Multi-Agent Team Moral Hazard (Holmstrom 1982 Budget-Breaking Impossibility) & Adverse Selection Non-Linear Screening Menu (Mussa-Rosen / Myerson Ironing double-certified via direct global IC/IR Convex QP).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario_id": {
                    "enum": sorted(
                        list(MORAL_HAZARD_REGISTRY.keys())
                        + list(TEAM_MORAL_HAZARD_REGISTRY.keys())
                        + list(SCREENING_MENU_REGISTRY.keys())
                    )
                },
                "contract_spec": {"type": "object"},
            },
        },
    },
]


def _default_external_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "external"


def dispatch_mcp_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "win-anygame-mcp", "version": "0.1.0"},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS_CATALOG}}

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        try:
            if tool_name == "win_anygame_list_games":
                out = list_registered_games()
            elif tool_name == "win_anygame_solve":
                out = handle_solve_request(args)
            elif tool_name == "win_anygame_verify":
                out = handle_verify_request(args)
            elif tool_name == "win_anygame_stackelberg":
                out = handle_stackelberg_request(args)
            elif tool_name == "win_anygame_resolve_subgame":
                out = handle_resolve_subgame_request(args)
            elif tool_name == "win_anygame_solve_nplayer":
                out = handle_solve_nplayer_request(args)
            elif tool_name == "win_anygame_efce_welfare":
                out = handle_efce_welfare_request(args)
            elif tool_name == "win_anygame_tmecor":
                out = handle_tmecor_request(args)
            elif tool_name == "win_anygame_persuasion":
                out = handle_persuasion_request(args)
            elif tool_name == "win_anygame_mechanism_design":
                out = handle_mechanism_design_request(args)
            elif tool_name == "win_anygame_cooperative_matching":
                out = handle_cooperative_matching_request(args)
            elif tool_name == "win_anygame_stochastic_game":
                out = handle_stochastic_game_request(args)
            elif tool_name == "win_anygame_congestion_routing":
                out = handle_congestion_routing_request(args)
            elif tool_name == "win_anygame_bargaining_markets":
                out = handle_bargaining_markets_request(args)
            elif tool_name == "win_anygame_contract_theory":
                out = handle_contract_theory_request(args)
            elif tool_name == "win_anygame_verify_provenance":
                ext_dir = Path(args["data_dir"]) if "data_dir" in args else _default_external_dir()
                m = verify_provenance_manifest(ext_dir)
                out = {
                    "verified": True,
                    "manifest_sha256": m["manifest_sha256"],
                    "harvested_at_utc": m["harvested_at_utc"],
                    "sources": sorted(m["sources"].keys()),
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Unknown tool '{tool_name}'"},
                }
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, sort_keys=True)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def run_stdio_mcp_server() -> None:
    """Serve newline-delimited JSON-RPC 2.0 MCP requests on stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("JSON-RPC message must be an object.")
            resp = dispatch_mcp_message(msg)
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()
