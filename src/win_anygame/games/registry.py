"""Game registry and realistic domain-grounded Heuristic Human & LLM-style baseline policies."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from win_anygame.games.canonical_poker import build_kuhn_poker, build_leduc_holdem
from win_anygame.games.commercial_games import (
    build_cloud_spot_bidding_war,
    build_enterprise_saas_renewal,
    build_marketplace_take_rate_duel,
    build_multi_vendor_rfq,
)
from win_anygame.games.mechanisms import (
    build_combinatorial_auction,
    build_sla_penalty_bargaining,
)
from win_anygame.kernel.efg import ExtensiveFormGame, InfoSet, StrategyProfile

GAME_REGISTRY: dict[str, Callable[..., ExtensiveFormGame]] = {
    "kuhn_poker": build_kuhn_poker,
    "leduc_holdem": build_leduc_holdem,
    "enterprise_saas_renewal": build_enterprise_saas_renewal,
    "multi_vendor_sealed_bid_rfq": build_multi_vendor_rfq,
    "cloud_spot_bidding_war": build_cloud_spot_bidding_war,
    "two_sided_marketplace_take_rate_duel": build_marketplace_take_rate_duel,
    "sla_penalty_bargaining": build_sla_penalty_bargaining,
    "combinatorial_package_auction": build_combinatorial_auction,
}


def build_builtin_game(game_id: str, **kwargs: Any) -> ExtensiveFormGame:
    if game_id not in GAME_REGISTRY:
        raise ValueError(f"Unknown builtin game_id '{game_id}'. Available: {sorted(GAME_REGISTRY)}")
    return GAME_REGISTRY[game_id](**kwargs)


def _dist(actions: tuple[str, ...], weights: dict[str, float]) -> np.ndarray:
    arr = np.array([max(0.0, float(weights.get(a, 0.0))) for a in actions], dtype=np.float64)
    s = float(np.sum(arr))
    if s <= 0.0:
        return np.full(len(actions), 1.0 / len(actions), dtype=np.float64)
    return arr / s


def _heuristic_policy_for_infoset(game_name: str, iset: InfoSet) -> np.ndarray:
    """Realistic bounded-rationality human domain heuristic per game & infoset."""
    iid = iset.infoset_id
    acts = iset.actions

    if game_name == "kuhn_poker":
        # Realistic casual human poker player: occasionally slowplays K (25%), over-bets Q for value (55%),
        # over-calls Q (80%), rarely bluffs J (5%), and hero-calls J (35%) to "keep opponents honest".
        card = iid.split(":")[1]
        if card == "K":
            return _dist(acts, {"bet": 0.75, "check": 0.25, "call": 0.95, "fold": 0.05})
        if card == "Q":
            return _dist(acts, {"check": 0.45, "bet": 0.55, "call": 0.80, "fold": 0.20})
        return _dist(acts, {"check": 0.95, "bet": 0.05, "fold": 0.65, "call": 0.35})

    if game_name == "leduc_holdem":
        # Straightforward human heuristic: bets pairs/K, rarely bluffs J, calls loosely with Q
        body = iid.split(":")[1]
        priv, board, _ = body.split("|")
        is_pair = (board != "-") and (priv == board)
        if is_pair:
            return _dist(acts, {"bet": 0.90, "raise": 0.85, "call": 0.14, "check": 0.10, "fold": 0.01})
        if priv == "K":
            return _dist(acts, {"bet": 0.70, "check": 0.30, "call": 0.75, "raise": 0.20, "fold": 0.05})
        if priv == "Q":
            return _dist(acts, {"check": 0.75, "bet": 0.25, "call": 0.65, "fold": 0.30, "raise": 0.05})
        # Weak J: human rarely bluffs and over-calls small preflop bets
        return _dist(acts, {"check": 0.92, "bet": 0.08, "fold": 0.65, "call": 0.32, "raise": 0.03})

    if game_name == "enterprise_saas_renewal":
        # Bounded-rational enterprise buyer/seller: accepts R1 modest discount or splits difference,
        # under-utilizes credible BATNA threats, and signs unfavorable final quotes when locked in.
        if iset.player == 0:
            parts = iid.split("|")
            b_type = parts[0].split(":")[1]
            if len(parts) == 2:  # R2 response to opening quote
                quote = parts[1]
                if b_type == "locked_in":
                    if quote == "quote_92":
                        return _dist(acts, {"accept_r1": 0.45, "counter_62": 0.35, "anchor_48": 0.15, "batna_rfp_threat": 0.05})
                    return _dist(acts, {"accept_r1": 0.75, "counter_62": 0.20, "anchor_48": 0.03, "batna_rfp_threat": 0.02})
                if b_type == "credible_oss":
                    if quote == "quote_64":
                        return _dist(acts, {"accept_r1": 0.70, "counter_62": 0.20, "anchor_48": 0.05, "batna_rfp_threat": 0.05})
                    return _dist(acts, {"accept_r1": 0.25, "counter_62": 0.45, "anchor_48": 0.20, "batna_rfp_threat": 0.10})
                # easy_switch: naively anchors without BATNA threat or walks
                return _dist(acts, {"accept_r1": 0.10, "counter_62": 0.40, "anchor_48": 0.40, "batna_rfp_threat": 0.10})
            # R4 sign vs churn: human buyer over-signs out of status-quo bias
            v_act = parts[3]
            if v_act == "hold_firm":
                return _dist(acts, {"sign": 0.65 if b_type != "easy_switch" else 0.30, "churn": 0.35 if b_type != "easy_switch" else 0.70})
            return _dist(acts, {"sign": 0.85, "churn": 0.15})
        else:
            # Vendor AE heuristic: opens high at list/modest, splits difference in R3
            if "|open" in iid:
                return _dist(acts, {"quote_92": 0.55, "quote_78": 0.35, "quote_64": 0.10})
            return _dist(acts, {"hold_firm": 0.25, "concede_mid": 0.45, "deep_floor": 0.20, "walk_away": 0.10})

    if game_name == "multi_vendor_sealed_bid_rfq":
        # Cost-plus naive human sales desk: adds rigid markup in R1, panics and over-cuts in BAFO
        parts = iid.split("|")
        cost_t = parts[0].split(":")[1]
        stage = parts[-1]
        if stage == "R1":
            if cost_t == "low_cost":
                # Greedy padding instead of equilibrium shading
                return _dist(acts, {"bid_94": 0.55, "bid_84": 0.35, "bid_74": 0.10})
            if cost_t == "mid_cost":
                return _dist(acts, {"bid_94": 0.45, "bid_84": 0.40, "bid_74": 0.15})
            # high_cost bids aggressively trying to win revenue -> winner's curse
            return _dist(acts, {"bid_74": 0.35, "bid_84": 0.45, "bid_94": 0.20})
        # BAFO panic discounting
        if cost_t == "high_cost":
            return _dist(acts, {"cut_12": 0.45, "cut_6": 0.35, "hold_r1": 0.20})
        return _dist(acts, {"hold_r1": 0.45, "cut_6": 0.30, "cut_12": 0.25})

    if game_name == "cloud_spot_bidding_war":
        # Naive DevOps heuristic: deadline jobs panic-lock On-Demand; batch jobs statically bid floor
        parts = iid.split("|")
        job_t = parts[0].split(":")[1]
        stage = parts[-1]
        if stage == "E1":
            if job_t == "deadline_sla":
                return _dist(acts, {"floor_bid": 0.40, "mid_bid": 0.40, "surge_bid": 0.20})
            return _dist(acts, {"floor_bid": 0.70, "mid_bid": 0.20, "surge_bid": 0.10})
        # E2
        if job_t == "deadline_sla":
            return _dist(acts, {"lock_ondemand": 0.65, "floor_bid": 0.15, "mid_bid": 0.10, "surge_bid": 0.10})
        return _dist(acts, {"floor_bid": 0.55, "lock_ondemand": 0.25, "mid_bid": 0.15, "surge_bid": 0.05})

    if game_name == "two_sided_marketplace_take_rate_duel":
        # Myopic exec heuristic: ignores liquidity moat / momentum, defaults to subsidy burn or static extraction
        parts = iid.split("|")
        stage = parts[-1]
        if stage == "P1":
            return _dist(acts, {"subsidy_8": 0.45, "competitive_15": 0.25, "extract_24": 0.30})
        return _dist(acts, {"undercut_10": 0.45, "match_16": 0.30, "harvest_24": 0.25})

    if game_name == "sla_penalty_bargaining":
        # Bounded-rational procurement/vendor SLA negotiation: customer passively accepts standard SLA tiers
        if iset.player == 0:
            return _dist(acts, {"accept_sla": 0.65, "demand_credits": 0.25, "demand_exit_right": 0.10})
        if "|R1" in iid:
            return _dist(acts, {"sla_999_base": 0.40, "sla_9995_plus": 0.40, "sla_9999_enterprise": 0.20})
        return _dist(acts, {"hold_terms": 0.35, "grant_credits": 0.40, "grant_exit_clause": 0.15, "walk_away": 0.10})

    if game_name == "combinatorial_package_auction":
        # Naive human combinatorial bidder: overbids bundle or ignores single-slot specialization
        if "synergy_bundle" in iid:
            return _dist(acts, {"bid_AB_72": 0.55, "bid_AB_56": 0.25, "bid_A_34": 0.10, "bid_B_34": 0.10})
        return _dist(acts, {"bid_A_34": 0.30, "bid_B_34": 0.30, "bid_AB_56": 0.25, "bid_AB_72": 0.15})

    return np.full(len(acts), 1.0 / len(acts), dtype=np.float64)


def _llm_policy_for_infoset(game_name: str, iset: InfoSet) -> np.ndarray:
    """Typical uncalibrated LLM CoT heuristic: middle-option bias, soft uniform-ish probabilities."""
    acts = iset.actions
    k = len(acts)
    if k == 2:
        # Uncalibrated 60/40 leaning toward polite/cooperative/middle choice
        if "check" in acts and "bet" in acts:
            return _dist(acts, {"check": 0.72, "bet": 0.28})
        if "fold" in acts and "call" in acts:
            return _dist(acts, {"call": 0.62, "fold": 0.38})
        if "sign" in acts and "churn" in acts:
            return _dist(acts, {"sign": 0.72, "churn": 0.28})
        return np.array([0.55, 0.45], dtype=np.float64)
    # Prefer middle actions with heavy entropy (classic LLM "balanced recommendation" failure mode)
    weights = np.ones(k, dtype=np.float64)
    mid = (k - 1) / 2.0
    for i in range(k):
        weights[i] = 1.6 - 0.35 * abs(i - mid)
    return weights / float(np.sum(weights))


def build_heuristic_baseline_strategy(game: ExtensiveFormGame) -> StrategyProfile:
    """Construct domain-grounded Heuristic Human baseline StrategyProfile for `game`."""
    p0 = {iset.infoset_id: _heuristic_policy_for_infoset(game.name, iset) for iset in game.infosets_by_player[0]}
    p1 = {iset.infoset_id: _heuristic_policy_for_infoset(game.name, iset) for iset in game.infosets_by_player[1]}
    return StrategyProfile(p0=p0, p1=p1)


def build_llm_baseline_strategy(game: ExtensiveFormGame) -> StrategyProfile:
    """Construct uncalibrated LLM-heuristic baseline StrategyProfile for `game`."""
    p0 = {iset.infoset_id: _llm_policy_for_infoset(game.name, iset) for iset in game.infosets_by_player[0]}
    p1 = {iset.infoset_id: _llm_policy_for_infoset(game.name, iset) for iset in game.infosets_by_player[1]}
    return StrategyProfile(p0=p0, p1=p1)
