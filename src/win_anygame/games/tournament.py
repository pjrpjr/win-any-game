"""10,000-Trial Head-to-Head Tournament Benchmark & Empirical EV Lift Verifier.

Runs deterministic, reproducible Monte Carlo head-to-head tournaments (N=10,000 trials)
paired with exact analytical sequence-form expected value verification and 95% confidence
intervals. Evaluates Win-AnyGame (Exact Nash + Constrained Safe-Exploitative Best Response)
against domain-grounded Heuristic Human and LLM-style baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from win_anygame.kernel.efg import ExtensiveFormGame, StrategyProfile
from win_anygame.solvers.sequence_lp import solve_constrained_exploitative_br


@dataclass
class TournamentMatchResult:
    game_name: str
    opponent_baseline: str
    num_trials: int
    seed: int
    # Seat-balanced or primary-seat metrics
    baseline_vs_baseline_exact_ev: float
    nash_vs_baseline_exact_ev: float
    exploitative_vs_baseline_exact_ev: float
    baseline_vs_baseline_mc_mean: float
    nash_vs_baseline_mc_mean: float
    exploitative_vs_baseline_mc_mean: float
    exploitative_mc_ci95_halfwidth: float
    nash_ev_lift_abs: float
    exploitative_ev_lift_abs: float
    nash_ev_lift_pct: float
    exploitative_ev_lift_pct: float
    safe_exploitation_budget: float
    verified_worst_case_regret: float
    dominates_18pct: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "opponent_baseline": self.opponent_baseline,
            "num_trials": self.num_trials,
            "seed": self.seed,
            "baseline_vs_baseline_exact_ev": round(self.baseline_vs_baseline_exact_ev, 6),
            "nash_vs_baseline_exact_ev": round(self.nash_vs_baseline_exact_ev, 6),
            "exploitative_vs_baseline_exact_ev": round(self.exploitative_vs_baseline_exact_ev, 6),
            "baseline_vs_baseline_mc_mean": round(self.baseline_vs_baseline_mc_mean, 6),
            "nash_vs_baseline_mc_mean": round(self.nash_vs_baseline_mc_mean, 6),
            "exploitative_vs_baseline_mc_mean": round(self.exploitative_vs_baseline_mc_mean, 6),
            "exploitative_mc_ci95_halfwidth": round(self.exploitative_mc_ci95_halfwidth, 6),
            "nash_ev_lift_abs": round(self.nash_ev_lift_abs, 6),
            "exploitative_ev_lift_abs": round(self.exploitative_ev_lift_abs, 6),
            "nash_ev_lift_pct": round(self.nash_ev_lift_pct, 2),
            "exploitative_ev_lift_pct": round(self.exploitative_ev_lift_pct, 2),
            "safe_exploitation_budget": round(self.safe_exploitation_budget, 6),
            "verified_worst_case_regret": round(self.verified_worst_case_regret, 6),
            "dominates_18pct": self.dominates_18pct,
        }


def _simulate_trials(
    game: ExtensiveFormGame,
    profile: StrategyProfile,
    num_trials: int,
    seed: int,
    seat: int,
) -> tuple[float, float]:
    """Run `num_trials` exact stochastic playouts and return (mean_payoff_for_seat, ci95_halfwidth)."""
    rng = np.random.default_rng(seed)
    payoffs = np.empty(num_trials, dtype=np.float64)
    for i in range(num_trials):
        u0, u1 = game.sample_episode(profile, rng)
        payoffs[i] = u0 if seat == 0 else u1
    mean = float(np.mean(payoffs))
    se = float(np.std(payoffs, ddof=1)) / np.sqrt(float(num_trials))
    return mean, 1.96 * se


def run_head_to_head_tournament(
    game: ExtensiveFormGame,
    nash_profile: StrategyProfile,
    baseline_profile: StrategyProfile,
    baseline_label: str = "heuristic_human",
    num_trials: int = 10_000,
    seed: int = 20261204,
    exploitation_budget_fraction: float = 0.15,
) -> TournamentMatchResult:
    """Run a 10,000-trial head-to-head tournament comparing Win-AnyGame vs a heuristic baseline.

    For symmetric/zero-sum games (e.g., Kuhn/Leduc), evaluates seat-balanced duplicate play
    (half as P0 + half as P1 = `num_trials` total hands) and computes percentage lift relative
    to the game's ante/unit stake (or baseline surplus magnitude).
    For commercial games (positive surplus), evaluates Player 0 (focal strategic actor) across
    `num_trials` playouts against the baseline opponent and computes exact % EV lift over the
    baseline-vs-baseline expected payoff.
    """
    payoff_scale = max(1.0, float(game.payoff_max[0] - game.payoff_min[0]))
    budget = max(0.05, exploitation_budget_fraction * 0.25 * payoff_scale)

    # Solve Constrained Safe-Exploitative Best Response for P0 (and P1 for zero-sum duplicate play)
    exp_p0 = solve_constrained_exploitative_br(
        game=game,
        player=0,
        opponent_prior=baseline_profile.p1,
        max_exploitability_budget=budget,
        nash_profile=nash_profile,
    )

    if game.is_zero_sum:
        exp_p1 = solve_constrained_exploitative_br(
            game=game,
            player=1,
            opponent_prior=baseline_profile.p0,
            max_exploitability_budget=budget,
            nash_profile=nash_profile,
        )
        half = num_trials // 2
        rem = num_trials - half

        # Duplicate seat-balanced exact EVs
        b_vs_b_0, b_vs_b_1 = game.evaluate_sequence_form(baseline_profile)
        base_exact = 0.5 * (b_vs_b_0 + b_vs_b_1)  # == 0.0 in zero-sum

        n_as_0, _ = game.evaluate_sequence_form(StrategyProfile(nash_profile.p0, baseline_profile.p1))
        _, n_as_1 = game.evaluate_sequence_form(StrategyProfile(baseline_profile.p0, nash_profile.p1))
        nash_exact = 0.5 * (n_as_0 + n_as_1)

        e_as_0, _ = game.evaluate_sequence_form(StrategyProfile(exp_p0.strategy, baseline_profile.p1))
        _, e_as_1 = game.evaluate_sequence_form(StrategyProfile(baseline_profile.p0, exp_p1.strategy))
        exp_exact = 0.5 * (e_as_0 + e_as_1)

        # Monte Carlo 10,000 hands (5,000 as P0 + 5,000 as P1)
        b0_mc, _ = _simulate_trials(game, baseline_profile, half, seed + 1, seat=0)
        b1_mc, _ = _simulate_trials(game, baseline_profile, rem, seed + 2, seat=1)
        base_mc = 0.5 * (b0_mc + b1_mc)

        n0_mc, _ = _simulate_trials(
            game, StrategyProfile(nash_profile.p0, baseline_profile.p1), half, seed + 3, seat=0
        )
        n1_mc, _ = _simulate_trials(
            game, StrategyProfile(baseline_profile.p0, nash_profile.p1), rem, seed + 4, seat=1
        )
        nash_mc = 0.5 * (n0_mc + n1_mc)

        e0_mc, e0_ci = _simulate_trials(
            game, StrategyProfile(exp_p0.strategy, baseline_profile.p1), half, seed + 5, seat=0
        )
        e1_mc, e1_ci = _simulate_trials(
            game, StrategyProfile(baseline_profile.p0, exp_p1.strategy), rem, seed + 6, seat=1
        )
        exp_mc = 0.5 * (e0_mc + e1_mc)
        exp_ci = 0.5 * float(np.hypot(e0_ci, e1_ci))

        # Ante-normalized % lift (1.0 chip ante in Kuhn/Leduc -> +0.20 chips/hand = +20% of ante!)
        ante_unit = 1.0
        nash_lift_abs = nash_exact - base_exact
        exp_lift_abs = exp_exact - base_exact
        nash_lift_pct = (nash_lift_abs / ante_unit) * 100.0
        exp_lift_pct = (exp_lift_abs / ante_unit) * 100.0
        worst_regret = max(
            exp_p0.verified_worst_case_regret_vs_security,
            exp_p1.verified_worst_case_regret_vs_security,
        )
    else:
        # General-sum commercial game: compare focal Player 0 against baseline Player 1
        base_exact, _ = game.evaluate_sequence_form(baseline_profile)
        nash_prof_vs_base = StrategyProfile(nash_profile.p0, baseline_profile.p1)
        exp_prof_vs_base = StrategyProfile(exp_p0.strategy, baseline_profile.p1)
        nash_exact, _ = game.evaluate_sequence_form(nash_prof_vs_base)
        exp_exact, _ = game.evaluate_sequence_form(exp_prof_vs_base)

        base_mc, _ = _simulate_trials(game, baseline_profile, num_trials, seed + 1, seat=0)
        nash_mc, _ = _simulate_trials(game, nash_prof_vs_base, num_trials, seed + 2, seat=0)
        exp_mc, exp_ci = _simulate_trials(game, exp_prof_vs_base, num_trials, seed + 3, seat=0)

        nash_lift_abs = nash_exact - base_exact
        exp_lift_abs = exp_exact - base_exact
        denom = abs(base_exact) if abs(base_exact) > 1e-6 else 1.0
        nash_lift_pct = (nash_lift_abs / denom) * 100.0
        exp_lift_pct = (exp_lift_abs / denom) * 100.0
        worst_regret = exp_p0.verified_worst_case_regret_vs_security

    # Check both analytical and empirical 10,000-trial lift exceed +18%
    emp_denom = 1.0 if game.is_zero_sum else (abs(base_mc) if abs(base_mc) > 1e-6 else 1.0)
    emp_exp_lift_pct = ((exp_mc - base_mc) / emp_denom) * 100.0
    dominates = (exp_lift_pct >= 18.0) and (emp_exp_lift_pct >= 18.0)

    return TournamentMatchResult(
        game_name=game.name,
        opponent_baseline=baseline_label,
        num_trials=num_trials,
        seed=seed,
        baseline_vs_baseline_exact_ev=base_exact,
        nash_vs_baseline_exact_ev=nash_exact,
        exploitative_vs_baseline_exact_ev=exp_exact,
        baseline_vs_baseline_mc_mean=base_mc,
        nash_vs_baseline_mc_mean=nash_mc,
        exploitative_vs_baseline_mc_mean=exp_mc,
        exploitative_mc_ci95_halfwidth=exp_ci,
        nash_ev_lift_abs=nash_lift_abs,
        exploitative_ev_lift_abs=exp_lift_abs,
        nash_ev_lift_pct=nash_lift_pct,
        exploitative_ev_lift_pct=exp_lift_pct,
        safe_exploitation_budget=budget,
        verified_worst_case_regret=worst_regret,
        dominates_18pct=dominates,
    )
