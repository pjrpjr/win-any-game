"""Canonical & Live-Calibrated Principal-Agent Contract Theory, Team Moral Hazard & Screening Benchmarks.

Provides 5 rigorous problem generators across the 3 Gen-16 game families:
1. ``drtc_linear_vs_optimal_contract_canonical`` (Canonical Hidden-Action Moral Hazard):
   Exact 3-action, 3-outcome moral hazard problem demonstrating strict 4-tier separation
   ``First-Best > Optimal General LL > Optimal Monotone LL > Optimal Linear`` (Holmström 1979;
   Grossman–Hart 1983; Dütting–Roughgarden–Talgam-Cohen 2019) with exact LP strong duality.
2. ``cloud_sla_moral_hazard_contract`` (Live-Calibrated Cloud Vendor SLA & Uptime Contract):
   Enterprise buyer designing limited-liability uptime bonus contracts for a cloud/outsourcing vendor
   (calibrated from live SEC EDGAR Accenture/Microsoft/Micron margins and Azure Spot/On-Demand spreads).
3. ``holmstrom_team_moral_hazard_budget_breaking`` (Canonical 3-Agent Team Moral Hazard):
   Complementary 3-engineer production proving **Holmström (1982) Budget-Breaking Impossibility**
   (First-Best requires all 3 working with bonus sum ``23.57 > R = 10.0``), while the exact optimal
   Principal contract sustains a 2-agent core team (`0.0` Nash deviation gain, positive profit).
4. ``mussa_rosen_irregular_ironed_screening_canonical`` (Canonical Mussa–Rosen + Myerson Ironing):
   4-type adverse-selection menu with non-monotone raw virtual valuations activating exact PAVA
   Myerson ironing, independently double-certified against an unconstrained 4x4 global IC/IR Convex QP,
   verifying No Distortion at the Top, Downward Distortion Below, Zero Bottom Rent & Menu Lift.
5. ``enterprise_ai_saas_tiered_screening_menu`` (Live-Calibrated 5-Tier AI SaaS Screening Menu):
   5-segment enterprise AI/Cloud platform tiered capacity & SLA menu calibrated from live SEC SaaS/AI
   margins (Salesforce, ServiceNow, Adobe, NVIDIA, Micron, Accenture) and World Bank Singapore (`SGP`)
   / US / Euro-Area real GDP demand weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from win_anygame.solvers.contract_theory import (
    MoralHazardContractSpec,
    ScreeningMenuSpec,
    TeamMoralHazardSpec,
)


def _load_manifest_if_present(manifest_path: Path | None = None) -> dict[str, Any]:
    path = manifest_path or (Path(__file__).resolve().parents[3] / "data" / "external" / "provenance_manifest.json")
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def build_drtc_linear_vs_optimal_contract_canonical(
    manifest_path: Path | None = None,
) -> MoralHazardContractSpec:
    """Canonical 3-action, 3-outcome Moral Hazard with STRICT 4-way separation on ``Diligent_Craft``:
    First-Best (7.22) > Optimal General LL (6.7914) > Optimal Monotone LL (6.4411) > Optimal Linear (6.0819).
    """
    _ = manifest_path
    return MoralHazardContractSpec(
        name="drtc_linear_vs_optimal_contract_canonical",
        actions=("Shirk", "Gamble_HighVar", "Diligent_Craft"),
        costs=np.array([0.0, 0.80, 1.80], dtype=np.float64),
        outcomes=("Failure", "Target_Precision", "Windfall_Lucky"),
        rewards=np.array([0.0, 9.0, 10.0], dtype=np.float64),
        distributions=np.array(
            [
                [0.75, 0.15, 0.10],  # Shirk: R=2.35
                [0.40, 0.05, 0.55],  # Gamble_HighVar: Windfall-heavy (R=5.95, W=5.15)
                [0.02, 0.78, 0.20],  # Diligent_Craft: Target_Precision-heavy (R=9.02, W=7.22)
            ],
            dtype=np.float64,
        ),
        reservation_utility=0.0,
        metadata={
            "category": "canonical_moral_hazard",
            "analytical_first_best": 7.22,
            "analytical_optimal_general": 9.02 - 0.78 * (1.80 / 0.63),
            "reference": "Holmström (1979); Grossman & Hart (1983); Dütting–Roughgarden–Talgam-Cohen (2019)",
        },
    )


def build_cloud_sla_moral_hazard_contract(
    manifest_path: Path | None = None,
) -> MoralHazardContractSpec:
    """Live-calibrated Enterprise Cloud SLA & Uptime Moral Hazard Contract (4 effort levels x 4 SLA tiers)."""
    manifest = _load_manifest_if_present(manifest_path)
    sources = manifest.get("sources", {})
    cloud_m = sources.get("cloud_spot", {}).get("metrics", {})
    saas_m = sources.get("saas_renewal", {}).get("metrics", {})

    hyper = {c["company"]: c for c in cloud_m.get("hyperscaler_cloud_vendors", [])}
    acn_gm = float(hyper.get("accenture", {}).get("gross_margin_ratio") or 0.3205)
    mu_gm = float(hyper.get("micron", {}).get("gross_margin_ratio") or 0.8072)
    msft_gm = float(hyper.get("microsoft", {}).get("gross_margin_ratio") or 0.6794)
    saas_gm = float(saas_m.get("mean_gross_margin_ratio") or 0.7769)

    # Operational effort cost floor calibrated from live Accenture IT delivery cost floor (1 - acn_gm)
    # and cloud hyperscaler engineering efficiency
    ops_cost_scale = round(1.0 - 0.5 * (acn_gm + msft_gm), 4)
    costs = np.array(
        [
            0.0,
            round(4.5 * ops_cost_scale, 4),
            round(13.5 * ops_cost_scale, 4),
            round(29.0 * ops_cost_scale, 4),
        ],
        dtype=np.float64,
    )
    # Verifiable annual SLA uptime business revenue preserved ($M)
    rewards = np.array(
        [
            0.0,
            round(20.0 * saas_gm, 4),
            round(48.0 * saas_gm, 4),
            round(85.0 * (0.5 * saas_gm + 0.5 * mu_gm), 4),
        ],
        dtype=np.float64,
    )
    # Outcome probability matrix F_{i,j} = Pr(SLA outcome j | SRE effort i)
    distributions = np.array(
        [
            [0.65, 0.25, 0.08, 0.02],  # Minimal_Patch
            [0.25, 0.45, 0.24, 0.06],  # Standard_HA
            [0.06, 0.18, 0.54, 0.22],  # Active_MultiAZ
            [0.01, 0.05, 0.24, 0.70],  # ZeroDowntime_SRE
        ],
        dtype=np.float64,
    )
    return MoralHazardContractSpec(
        name="cloud_sla_moral_hazard_contract",
        actions=("Minimal_Patch", "Standard_HA", "Active_MultiAZ", "ZeroDowntime_SRE"),
        costs=costs,
        outcomes=("Major_Outage_99", "Degraded_99_9", "Compliant_99_95", "FiveNines_99_999"),
        rewards=rewards,
        distributions=distributions,
        reservation_utility=0.0,
        metadata={
            "category": "live_calibrated_cloud_sla_moral_hazard",
            "calibration_sources": {
                "accenture_gm": acn_gm,
                "micron_gm": mu_gm,
                "microsoft_gm": msft_gm,
                "saas_mean_gm": saas_gm,
                "ops_cost_scale": ops_cost_scale,
                "manifest_sha256": manifest.get("manifest_sha256", "unloaded"),
            },
        },
    )


def build_holmstrom_team_moral_hazard_budget_breaking(
    manifest_path: Path | None = None,
) -> TeamMoralHazardSpec:
    """Canonical 3-Agent Team Moral Hazard certifying Holmström (1982) Budget-Breaking Impossibility.

    - Project reward ``R = 10.0``, agent effort costs ``c = [2.2, 2.2, 2.2]``.
    - Success probability depends on number of working agents ``|S|``:
      ``p(0)=0.0, p(1)=0.15, p(2)=0.70, p(3)=0.98``.
    - First-Best requires all 3 agents working (``W_FB = 9.8 - 6.6 = 3.2``), yet Nash implementation
      of all 3 requires ``t_k* = 2.2 / (0.98 - 0.70) = 55/7`` each, totaling ``165/7 = 23.5714 > 10.0``
      (proving **Holmström 1982 Impossibility** for any budget-balanced partnership!).
    - Optimal Principal contract implements a 2-agent core team (`t_k* = 4.0`, total `8.0 <= 10.0`,
      Principal profit `0.70 * 2.0 = 1.40`, `0.0` Nash deviation gain).
    """
    _ = manifest_path
    p_by_count = {0: 0.0, 1: 0.15, 2: 0.70, 3: 0.98}
    success_probs = {mask: p_by_count[bin(mask).count("1")] for mask in range(8)}
    return TeamMoralHazardSpec(
        name="holmstrom_team_moral_hazard_budget_breaking",
        agents=("Frontend_Lead", "Backend_Lead", "ML_Systems_Lead"),
        effort_costs=np.array([2.2, 2.2, 2.2], dtype=np.float64),
        project_reward=10.0,
        success_probs=success_probs,
        metadata={
            "category": "canonical_team_moral_hazard",
            "analytical_fb_welfare": 3.2,
            "analytical_fb_min_bonus_sum": 165.0 / 7.0,
            "analytical_opt_profit": 1.4,
            "reference": "Holmström (1982); Babaioff, Feldman & Nisan (2006)",
        },
    )


def build_mussa_rosen_irregular_ironed_screening_canonical(
    manifest_path: Path | None = None,
) -> ScreeningMenuSpec:
    """Canonical 4-type Mussa–Rosen (1978) Non-Linear Screening with active PAVA Myerson Ironing.

    Types ``thetas = [2.0, 5.0, 7.0, 10.0]`` with non-monotone tail hazard prior ``[0.15, 0.50, 0.10, 0.25]``
    produces raw virtual valuations ``[-15.0, 3.6, -0.5, 10.0]`` — non-monotone between Standard (3.6) and
    Pro (-0.5) — activating exact PAVA Myerson Ironing to bunch `(Standard, Pro)` at `2.9167` while
    preserving exact No Distortion at the Top (`q_Enterprise = 10.0`) and Zero Rent at the Bottom!
    """
    _ = manifest_path
    return ScreeningMenuSpec(
        name="mussa_rosen_irregular_ironed_screening_canonical",
        type_names=("Economy", "Standard", "Pro", "Enterprise"),
        thetas=np.array([2.0, 5.0, 7.0, 10.0], dtype=np.float64),
        prior=np.array([0.15, 0.50, 0.10, 0.25], dtype=np.float64),
        cost_quadratic=1.0,
        cost_linear=0.0,
        q_max=None,
        reservation_utility=0.0,
        metadata={
            "category": "canonical_adverse_selection_screening",
            "reference": "Mussa & Rosen (1978); Baron & Myerson (1982); Maskin & Riley (1984)",
        },
    )


def build_enterprise_ai_saas_tiered_screening_menu(
    manifest_path: Path | None = None,
) -> ScreeningMenuSpec:
    """Live-calibrated 5-Tier Enterprise AI & Cloud SaaS Non-Linear Screening Menu."""
    manifest = _load_manifest_if_present(manifest_path)
    sources = manifest.get("sources", {})
    cloud_m = sources.get("cloud_spot", {}).get("metrics", {})
    saas_m = sources.get("saas_renewal", {}).get("metrics", {})
    macro_m = sources.get("macro_discount_and_priors", {}).get("metrics", {})

    hyper = {c["company"]: c for c in cloud_m.get("hyperscaler_cloud_vendors", [])}
    saas_gm = float(saas_m.get("mean_gross_margin_ratio") or 0.7769)
    acn_gm = float(hyper.get("accenture", {}).get("gross_margin_ratio") or 0.3205)
    mu_gm = float(hyper.get("micron", {}).get("gross_margin_ratio") or 0.8072)
    sgp_gdp = max(1.0, float(macro_m.get("worldbank_sgp_gdp_latest_pct") or 5.0259))
    us_gdp = max(0.5, float(macro_m.get("worldbank_us_gdp_latest_pct") or 2.1614))

    # Marginal willingness-to-pay per unit AI-GPU/SaaS SLA capacity ($k/unit) scaled by live APAC/US macro growth
    growth_mult = round(1.0 + (sgp_gdp + us_gdp) / 100.0, 4)
    thetas = np.array(
        [
            round(12.0 * growth_mult, 4),
            round(22.0 * growth_mult, 4),
            round(36.0 * growth_mult, 4),
            round(54.0 * growth_mult, 4),
            round(78.0 * growth_mult, 4),
        ],
        dtype=np.float64,
    )
    prior = np.array([0.24, 0.28, 0.22, 0.16, 0.10], dtype=np.float64)

    # Convex infrastructure provisioning cost calibrated from live SaaS/Micron/Accenture cost floors
    cost_linear = round(10.0 * (1.0 - saas_gm), 4)
    cost_quadratic = round(1.5 + (1.0 - acn_gm) + (1.0 - mu_gm), 4)

    return ScreeningMenuSpec(
        name="enterprise_ai_saas_tiered_screening_menu",
        type_names=("Starter", "Growth", "MidMarket", "Enterprise", "Global_Hyperscale"),
        thetas=thetas,
        prior=prior,
        cost_quadratic=cost_quadratic,
        cost_linear=cost_linear,
        q_max=None,
        reservation_utility=0.0,
        metadata={
            "category": "live_calibrated_saas_screening_menu",
            "calibration_sources": {
                "saas_mean_gm": saas_gm,
                "accenture_gm": acn_gm,
                "micron_gm": mu_gm,
                "sgp_gdp_pct": sgp_gdp,
                "us_gdp_pct": us_gdp,
                "growth_multiplier": growth_mult,
                "manifest_sha256": manifest.get("manifest_sha256", "unloaded"),
            },
        },
    )


MORAL_HAZARD_REGISTRY: dict[str, Callable[[Path | None], MoralHazardContractSpec]] = {
    "drtc_linear_vs_optimal_contract_canonical": build_drtc_linear_vs_optimal_contract_canonical,
    "cloud_sla_moral_hazard_contract": build_cloud_sla_moral_hazard_contract,
}

TEAM_MORAL_HAZARD_REGISTRY: dict[str, Callable[[Path | None], TeamMoralHazardSpec]] = {
    "holmstrom_team_moral_hazard_budget_breaking": build_holmstrom_team_moral_hazard_budget_breaking,
}

SCREENING_MENU_REGISTRY: dict[str, Callable[[Path | None], ScreeningMenuSpec]] = {
    "mussa_rosen_irregular_ironed_screening_canonical": build_mussa_rosen_irregular_ironed_screening_canonical,
    "enterprise_ai_saas_tiered_screening_menu": build_enterprise_ai_saas_tiered_screening_menu,
}


def build_moral_hazard_problem(name: str, manifest_path: Path | None = None) -> MoralHazardContractSpec:
    if name not in MORAL_HAZARD_REGISTRY:
        raise KeyError(f"Unknown moral hazard benchmark '{name}'. Available: {sorted(MORAL_HAZARD_REGISTRY.keys())}")
    return MORAL_HAZARD_REGISTRY[name](manifest_path)


def build_team_moral_hazard_problem(name: str, manifest_path: Path | None = None) -> TeamMoralHazardSpec:
    if name not in TEAM_MORAL_HAZARD_REGISTRY:
        raise KeyError(
            f"Unknown team moral hazard benchmark '{name}'. Available: {sorted(TEAM_MORAL_HAZARD_REGISTRY.keys())}"
        )
    return TEAM_MORAL_HAZARD_REGISTRY[name](manifest_path)


def build_screening_menu_problem(name: str, manifest_path: Path | None = None) -> ScreeningMenuSpec:
    if name not in SCREENING_MENU_REGISTRY:
        raise KeyError(f"Unknown screening menu benchmark '{name}'. Available: {sorted(SCREENING_MENU_REGISTRY.keys())}")
    return SCREENING_MENU_REGISTRY[name](manifest_path)


__all__ = [
    "MORAL_HAZARD_REGISTRY",
    "SCREENING_MENU_REGISTRY",
    "TEAM_MORAL_HAZARD_REGISTRY",
    "build_cloud_sla_moral_hazard_contract",
    "build_drtc_linear_vs_optimal_contract_canonical",
    "build_enterprise_ai_saas_tiered_screening_menu",
    "build_holmstrom_team_moral_hazard_budget_breaking",
    "build_moral_hazard_problem",
    "build_mussa_rosen_irregular_ironed_screening_canonical",
    "build_screening_menu_problem",
    "build_team_moral_hazard_problem",
]
