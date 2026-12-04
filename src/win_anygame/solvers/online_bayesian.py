"""Online Dirichlet-Bayesian Safe-Exploitative Adaptation Engine.

Learns an unknown opponent's behavioral tendencies online from played trajectories with
ZERO oracle knowledge, while maintaining a hard, mathematically certified worst-case safety
floor at EVERY timestep via Constrained Sequence-Form Safe-Exploitation LP:

  1. Prior Dirichlet counts centered at Exact Nash: alpha_{I, a} = alpha_0 * pi_Nash(a | I).
  2. Posterior update on observed opponent moves (I, a): alpha_{I, a} += 1.
  3. Confidence-scaled exploitation budget:
         delta_t = delta_max * (n_obs / (n_obs + kappa))
     starts at delta_0 = 0 (pure unexploitable Nash) and smoothly unlocks safe exploitation
     only as empirical posterior variance shrinks.
  4. Re-solves exact Sequence-Form Safe-Exploitation LP against posterior mean E[pi_{-p} | data]
     subject to min_{adv} u_p(strategy_t, adv) >= v_security - delta_t >= v_security - delta_max.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from win_anygame.kernel.efg import ExtensiveFormGame, NodeType, StrategyProfile
from win_anygame.solvers.sequence_lp import (
    _solve_maxmin_lp_for_player,
    solve_constrained_exploitative_br,
)


@dataclass
class OnlineAdaptationReport:
    game_name: str
    player: int
    n_episodes: int
    seed: int
    max_exploitability_budget: float
    static_nash_ev: float
    oracle_safe_exp_ev: float
    online_final_ev: float
    online_realized_mean_ev: float
    ev_gain_over_nash: float
    oracle_lift_captured_pct: float
    max_worst_case_regret_seen: float
    safety_invariant_held_all_steps: bool
    trajectory_checkpoints: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "player": self.player,
            "n_episodes": self.n_episodes,
            "seed": self.seed,
            "max_exploitability_budget": self.max_exploitability_budget,
            "static_nash_ev": round(self.static_nash_ev, 6),
            "oracle_safe_exp_ev": round(self.oracle_safe_exp_ev, 6),
            "online_final_ev": round(self.online_final_ev, 6),
            "online_realized_mean_ev": round(self.online_realized_mean_ev, 6),
            "ev_gain_over_nash": round(self.ev_gain_over_nash, 6),
            "oracle_lift_captured_pct": round(self.oracle_lift_captured_pct, 2),
            "max_worst_case_regret_seen": round(self.max_worst_case_regret_seen, 6),
            "safety_invariant_held_all_steps": self.safety_invariant_held_all_steps,
            "trajectory_checkpoints": self.trajectory_checkpoints,
        }


@dataclass
class BaitAndSwitchReport:
    game_name: str
    bait_episodes: int
    v_security: float
    max_exploitability_budget: float
    safe_post_switch_worst_case_ev: float
    naive_br_post_switch_worst_case_ev: float
    safe_regret_vs_security: float
    naive_br_regret_vs_security: float
    safe_floor_guaranteed: bool
    safety_advantage_over_naive_br: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "bait_episodes": self.bait_episodes,
            "v_security": round(self.v_security, 6),
            "max_exploitability_budget": round(self.max_exploitability_budget, 6),
            "safe_post_switch_worst_case_ev": round(self.safe_post_switch_worst_case_ev, 6),
            "naive_br_post_switch_worst_case_ev": round(self.naive_br_post_switch_worst_case_ev, 6),
            "safe_regret_vs_security": round(self.safe_regret_vs_security, 6),
            "naive_br_regret_vs_security": round(self.naive_br_regret_vs_security, 6),
            "safe_floor_guaranteed": self.safe_floor_guaranteed,
            "safety_advantage_over_naive_br": round(self.safety_advantage_over_naive_br, 6),
        }


def sample_episode_with_trace(
    game: ExtensiveFormGame,
    profile: StrategyProfile,
    rng: np.random.Generator,
) -> tuple[tuple[float, float], list[tuple[int, str, int]]]:
    """Sample one playout and return ((u0, u1), [(player, infoset_id, action_idx), ...])."""
    nid = game.root_id
    trace: list[tuple[int, str, int]] = []
    while True:
        nd = game.nodes[nid]
        if nd.node_type == NodeType.TERMINAL:
            return nd.payoffs, trace
        if nd.node_type == NodeType.CHANCE:
            idx = int(rng.choice(len(nd.children), p=nd.chance_probs))
            nid = nd.children[idx]
        else:
            strat = profile.p0 if nd.player == 0 else profile.p1
            probs = strat[nd.infoset_id]  # type: ignore[index]
            idx = int(rng.choice(len(nd.children), p=probs))
            trace.append((nd.player, nd.infoset_id, idx))  # type: ignore[arg-type]
            nid = nd.children[idx]


class OnlineBayesianExploiter:
    """Dirichlet-Bayesian online opponent model coupled to Constrained Safe-Exploitation LP."""

    def __init__(
        self,
        game: ExtensiveFormGame,
        player: int,
        nash_profile: StrategyProfile,
        max_exploitability_budget: float,
        prior_strength: float = 6.0,
        confidence_half_life: float = 35.0,
    ) -> None:
        if player not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player!r}.")
        if max_exploitability_budget < 0.0:
            raise ValueError("max_exploitability_budget must be >= 0.")
        self.game = game
        self.player = player
        self.opp_player = 1 - player
        self.nash_profile = nash_profile
        self.max_exploitability_budget = float(max_exploitability_budget)
        self.prior_strength = float(prior_strength)
        self.confidence_half_life = float(confidence_half_life)

        opp_nash = nash_profile.p1 if player == 0 else nash_profile.p0
        # Dirichlet pseudocounts initialized at Exact Nash with small uniform smoothing
        self.alpha: dict[str, np.ndarray] = {}
        for iset in game.infosets_by_player[self.opp_player]:
            k = len(iset.actions)
            base = 0.95 * np.asarray(opp_nash[iset.infoset_id], dtype=np.float64) + 0.05 / float(k)
            self.alpha[iset.infoset_id] = self.prior_strength * base

        self.total_opp_observations: int = 0
        self.current_strategy: dict[str, np.ndarray] = (
            {k: v.copy() for k, v in nash_profile.p0.items()}
            if player == 0
            else {k: v.copy() for k, v in nash_profile.p1.items()}
        )
        self.last_verified_worst_case_regret: float = 0.0

    def current_budget(self) -> float:
        n = float(self.total_opp_observations)
        if self.confidence_half_life <= 0.0:
            return self.max_exploitability_budget
        return self.max_exploitability_budget * (n / (n + self.confidence_half_life))

    def posterior_mean(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for iid, vec in self.alpha.items():
            s = float(np.sum(vec))
            out[iid] = vec / s if s > 0.0 else np.full_like(vec, 1.0 / len(vec))
        return out

    def observe_trace(self, trace: list[tuple[int, str, int]]) -> None:
        for p, iid, a_idx in trace:
            if p == self.opp_player:
                self.alpha[iid][a_idx] += 1.0
                self.total_opp_observations += 1

    def update_policy(self) -> float:
        """Re-solve exact Constrained Safe-Exploitation LP against posterior mean belief."""
        budget = self.current_budget()
        res = solve_constrained_exploitative_br(
            game=self.game,
            player=self.player,
            opponent_prior=self.posterior_mean(),
            max_exploitability_budget=budget,
            nash_profile=self.nash_profile,
        )
        self.current_strategy = res.strategy
        self.last_verified_worst_case_regret = res.verified_worst_case_regret_vs_security
        return res.verified_worst_case_regret_vs_security


def simulate_online_adaptation(
    game: ExtensiveFormGame,
    player: int,
    nash_profile: StrategyProfile,
    true_opponent_strategy: dict[str, np.ndarray],
    max_exploitability_budget: float,
    n_episodes: int = 400,
    resolve_every: int = 25,
    seed: int = 20261204,
) -> OnlineAdaptationReport:
    """Run zero-knowledge online Bayesian adaptation against an unknown opponent policy."""
    rng = np.random.default_rng(seed)
    exploiter = OnlineBayesianExploiter(
        game=game,
        player=player,
        nash_profile=nash_profile,
        max_exploitability_budget=max_exploitability_budget,
    )

    def _ev_against_true(strat: dict[str, np.ndarray]) -> float:
        prof = (
            StrategyProfile(strat, true_opponent_strategy)
            if player == 0
            else StrategyProfile(true_opponent_strategy, strat)
        )
        u0, u1 = game.evaluate_sequence_form(prof)
        return u0 if player == 0 else u1

    nash_self = nash_profile.p0 if player == 0 else nash_profile.p1
    static_nash_ev = _ev_against_true(nash_self)
    oracle_res = solve_constrained_exploitative_br(
        game=game,
        player=player,
        opponent_prior=true_opponent_strategy,
        max_exploitability_budget=max_exploitability_budget,
        nash_profile=nash_profile,
    )
    oracle_ev = oracle_res.exploitative_ev_vs_prior

    realized = np.empty(n_episodes, dtype=np.float64)
    max_regret_seen = 0.0
    safety_ok = True
    checkpoints: list[dict[str, float]] = [
        {"episode": 0.0, "exact_ev": round(static_nash_ev, 6), "worst_case_regret": 0.0}
    ]

    for ep in range(1, n_episodes + 1):
        prof = (
            StrategyProfile(exploiter.current_strategy, true_opponent_strategy)
            if player == 0
            else StrategyProfile(true_opponent_strategy, exploiter.current_strategy)
        )
        (u0, u1), trace = sample_episode_with_trace(game, prof, rng)
        realized[ep - 1] = u0 if player == 0 else u1
        exploiter.observe_trace(trace)

        if ep % resolve_every == 0 or ep == n_episodes:
            reg = exploiter.update_policy()
            max_regret_seen = max(max_regret_seen, reg)
            if reg > max_exploitability_budget + 1e-6:
                safety_ok = False
            checkpoints.append({
                "episode": float(ep),
                "exact_ev": round(_ev_against_true(exploiter.current_strategy), 6),
                "worst_case_regret": round(reg, 6),
            })

    final_ev = _ev_against_true(exploiter.current_strategy)
    gain_over_nash = final_ev - static_nash_ev
    oracle_span = oracle_ev - static_nash_ev
    captured_pct = (gain_over_nash / oracle_span * 100.0) if oracle_span > 1e-9 else 100.0

    return OnlineAdaptationReport(
        game_name=game.name,
        player=player,
        n_episodes=n_episodes,
        seed=seed,
        max_exploitability_budget=max_exploitability_budget,
        static_nash_ev=static_nash_ev,
        oracle_safe_exp_ev=oracle_ev,
        online_final_ev=final_ev,
        online_realized_mean_ev=float(np.mean(realized)),
        ev_gain_over_nash=gain_over_nash,
        oracle_lift_captured_pct=captured_pct,
        max_worst_case_regret_seen=max_regret_seen,
        safety_invariant_held_all_steps=safety_ok,
        trajectory_checkpoints=checkpoints,
    )


def simulate_bait_and_switch_attack(
    game: ExtensiveFormGame,
    player: int,
    nash_profile: StrategyProfile,
    bait_opponent_strategy: dict[str, np.ndarray],
    max_exploitability_budget: float,
    bait_episodes: int = 200,
    seed: int = 999,
) -> BaitAndSwitchReport:
    """Adversarial bait-and-switch stress test: Safe Online Bayesian Exploiter vs Naive Unconstrained BR."""
    rng = np.random.default_rng(seed)
    _, _, v_security = _solve_maxmin_lp_for_player(game, player)

    exploiter = OnlineBayesianExploiter(
        game=game,
        player=player,
        nash_profile=nash_profile,
        max_exploitability_budget=max_exploitability_budget,
    )
    for ep in range(1, bait_episodes + 1):
        prof = (
            StrategyProfile(exploiter.current_strategy, bait_opponent_strategy)
            if player == 0
            else StrategyProfile(bait_opponent_strategy, exploiter.current_strategy)
        )
        _, trace = sample_episode_with_trace(game, prof, rng)
        exploiter.observe_trace(trace)
        if ep % 25 == 0 or ep == bait_episodes:
            exploiter.update_policy()

    # Naive unconstrained online BR against the exact same learned posterior belief
    _, naive_br_strat, _ = game.compute_best_response(player, exploiter.posterior_mean())

    # On episode bait_episodes+1, adversary switches to OMNISCIENT WORST-CASE counter-strategy!
    opp = 1 - player
    # Note: in zero-sum, opp BR minimizes player's utility; in general-sum, evaluate true worst-case via LP
    from scipy.optimize import linprog

    sf = game.to_sequence_form()
    if player == 0:
        F_opp, f_opp = sf.F, sf.f
        M_adv = sf.A.T.tocsc()
    else:
        F_opp, f_opp = sf.E, sf.e
        M_adv = sf.B.tocsc()

    def _true_worst_case(strat: dict[str, np.ndarray]) -> float:
        x_vec = game.behavioral_to_realization(player, strat)
        res = linprog(c=M_adv @ x_vec, A_eq=F_opp, b_eq=f_opp, bounds=(0.0, None), method="highs-ds")
        assert res.success
        return float(res.fun)

    safe_wc = _true_worst_case(exploiter.current_strategy)
    naive_wc = _true_worst_case(naive_br_strat)
    safe_reg = max(0.0, v_security - safe_wc)
    naive_reg = max(0.0, v_security - naive_wc)

    return BaitAndSwitchReport(
        game_name=game.name,
        bait_episodes=bait_episodes,
        v_security=v_security,
        max_exploitability_budget=max_exploitability_budget,
        safe_post_switch_worst_case_ev=safe_wc,
        naive_br_post_switch_worst_case_ev=naive_wc,
        safe_regret_vs_security=safe_reg,
        naive_br_regret_vs_security=naive_reg,
        safe_floor_guaranteed=(safe_wc >= v_security - max_exploitability_budget - 1e-6),
        safety_advantage_over_naive_br=safe_wc - naive_wc,
    )
