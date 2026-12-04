"""Canonical & Live-Calibrated Algorithmic Bargaining & Competitive Fisher Market Benchmarks.

Provides 5 rigorous problem generators across the 3 Gen-15 game families:
1. ``nash_vs_kalai_smorodinsky_asymmetric_frontier`` (Canonical 2-Player Polyhedral Bargaining):
   Exact closed-form Nash Bargaining ``(6.5, 3.25)`` vs Kalai–Smorodinsky ``(65/9, 26/9)`` with
   inactive vertices proving Independence of Irrelevant Alternatives (IIA), Affine Scale Covariance,
   and clean NBS-vs-KSBS geometric separation.
2. ``enterprise_ai_joint_venture_bargaining`` (Live-Calibrated 3-Player Polyhedral Bargaining):
   3-party Cloud Hyperscaler / AI Semiconductor / Enterprise SaaS joint-venture surplus frontier
   calibrated from live SEC EDGAR 10-K margins (Microsoft, Alphabet, Amazon, NVIDIA, Broadcom, AMD,
   Intel, Qualcomm, Salesforce, ServiceNow, Adobe).
3. ``rubinstein_outside_option_saas_renewal`` (Live-Calibrated Alternating-Offers Bargaining):
   Infinite-horizon strategic bargaining calibrated from live US Treasury risk-free discount rates,
   G7 World Bank CPI spreads (including South Korea ``KOR``), and SEC SaaS gross margins — proving
   the Binmore–Shaked–Sutton Outside-Option Principle and Binmore–Rubinstein–Wolinsky continuous-time
   convergence to asymmetric Nash Bargaining.
4. ``fisher_market_ceei_equal_incomes_canonical`` (Canonical 3x3 Varian CEEI Fair Division):
   Equal-income competitive Fisher market certifying exact Walrasian prices, zero Eisenberg–Gale
   duality gap, exact Pareto efficiency, exact Varian Envy-Freeness, and strict Proportionality.
5. ``multi_tenant_cloud_gpu_fisher_market`` (Live-Calibrated 4x4 Divisible Cloud GPU Fisher Market):
   Multi-tenant transatlantic GPU spot allocation market calibrated from live Azure EastUS/WestEU
   A100 & T4 spot prices, SEC semiconductor/cloud margins (Intel, Qualcomm, NVIDIA, Microsoft), and
   live US/Euro-Area/South-Korea macro growth weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from win_anygame.solvers.bargaining_and_markets import (
    BargainingSpec,
    FisherMarketSpec,
    RubinsteinBargainingSpec,
)


def _load_manifest_if_present(manifest_path: Path | None = None) -> dict[str, Any]:
    path = manifest_path or (Path(__file__).resolve().parents[3] / "data" / "external" / "provenance_manifest.json")
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def build_nash_vs_kalai_smorodinsky_asymmetric_frontier(
    manifest_path: Path | None = None,
) -> BargainingSpec:
    """Canonical 2-player asymmetric convex polyhedron separating NBS (6.5, 3.25) from KSBS (65/9, 26/9).

    Upper Pareto frontier: (0, 4) -> (6, 3.5) -> (9, 2) -> (10, 0), strictly concave slopes
    (-1/12, -1/2, -2). Exact symmetric NBS lies interior to [(6, 3.5), (9, 2)] at (6.5, 3.25),
    leaving (10, 0), (0, 4), and interior (2, 1) strictly inactive for exact IIA certification.
    """
    _ = manifest_path
    vertices = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [0.0, 4.0],
            [6.0, 3.5],
            [9.0, 2.0],
            [2.0, 1.0],
        ],
        dtype=np.float64,
    )
    return BargainingSpec(
        name="nash_vs_kalai_smorodinsky_asymmetric_frontier",
        players=("Firm_Alpha", "Firm_Beta"),
        vertices=vertices,
        disagreement=np.array([0.0, 0.0], dtype=np.float64),
        weights=np.array([0.5, 0.5], dtype=np.float64),
        metadata={
            "category": "canonical_axiomatic_bargaining",
            "analytical_nbs": [6.5, 3.25],
            "analytical_ksbs": [65.0 / 9.0, 26.0 / 9.0],
            "analytical_utopia": [10.0, 4.0],
            "reference": "Nash (1950); Kalai & Smorodinsky (1975)",
        },
    )


def build_enterprise_ai_joint_venture_bargaining(
    manifest_path: Path | None = None,
) -> BargainingSpec:
    """Live-calibrated 3-player Cloud / Semiconductor / SaaS Joint-Venture Bargaining problem."""
    manifest = _load_manifest_if_present(manifest_path)
    sources = manifest.get("sources", {})
    cloud_m = sources.get("cloud_spot", {}).get("metrics", {})
    saas_m = sources.get("saas_renewal", {}).get("metrics", {})

    hyper = {c["company"]: c for c in cloud_m.get("hyperscaler_cloud_vendors", [])}
    saas_map = {c["company"]: c for c in saas_m.get("companies", [])}

    # Live FY-aligned SEC 10-K gross margins across 3 ecosystem pillars
    cloud_gms = [hyper[k]["gross_margin_ratio"] for k in ("microsoft", "alphabet", "amazon") if k in hyper]
    semi_gms = [hyper[k]["gross_margin_ratio"] for k in ("nvidia", "broadcom", "amd", "intel", "qualcomm") if k in hyper]
    saas_gms = [saas_map[k]["gross_margin_ratio"] for k in ("salesforce", "servicenow", "adobe", "datadog") if k in saas_map]

    gm_cloud = float(np.mean(cloud_gms)) if cloud_gms else 0.594
    gm_semi = float(np.mean(semi_gms)) if semi_gms else 0.578
    gm_saas = float(np.mean(saas_gms)) if saas_gms else 0.805

    # Standalone disagreement profit index ($100M annual JV scale)
    d = np.array([round(20.0 * gm_cloud, 4), round(22.0 * gm_semi, 4), round(18.0 * gm_saas, 4)], dtype=np.float64)

    # Joint-venture synergy vertices ($M annual profit profiles across deal architectures)
    # 0: Disagreement fallback; 1-3: Single-pillar favored deals; 4-6: Co-engineered Pareto frontier; 7: interior suboptimal
    vertices = np.array(
        [
            d.tolist(),
            [d[0] + 62.0, d[1] + 10.0, d[2] + 8.0],   # Cloud-dominant hyperscale lock-in
            [d[0] + 12.0, d[1] + 68.0, d[2] + 9.0],   # Silicon-dominant accelerator exclusivity
            [d[0] + 10.0, d[1] + 12.0, d[2] + 54.0],  # SaaS-dominant vertical app bundle
            [d[0] + 44.0, d[1] + 42.0, d[2] + 24.0],  # Cloud+Silicon co-design frontier
            [d[0] + 38.0, d[1] + 26.0, d[2] + 40.0],  # Cloud+SaaS enterprise co-sell frontier
            [d[0] + 24.0, d[1] + 46.0, d[2] + 36.0],  # Silicon+SaaS edge-AI frontier
            [d[0] + 36.0, d[1] + 36.0, d[2] + 33.0],  # Balanced 3-pillar joint-venture apex
            [d[0] + 14.0, d[1] + 14.0, d[2] + 12.0],  # Strictly dominated interior baseline
        ],
        dtype=np.float64,
    )
    # Bargaining power weights calibrated from normalized standalone margin strength
    raw_w = np.array([gm_cloud * 1.15, gm_semi * 1.10, gm_saas * 0.90], dtype=np.float64)
    weights = raw_w / float(np.sum(raw_w))

    return BargainingSpec(
        name="enterprise_ai_joint_venture_bargaining",
        players=("Hyperscaler_Cloud", "AI_Semiconductor", "Enterprise_SaaS"),
        vertices=vertices,
        disagreement=d,
        weights=weights,
        metadata={
            "category": "live_calibrated_3p_bargaining",
            "calibration_sources": {
                "cloud_mean_gm": round(gm_cloud, 4),
                "semiconductor_mean_gm": round(gm_semi, 4),
                "saas_mean_gm": round(gm_saas, 4),
                "intel_gm": hyper.get("intel", {}).get("gross_margin_ratio"),
                "qualcomm_gm": hyper.get("qualcomm", {}).get("gross_margin_ratio"),
                "manifest_sha256": manifest.get("manifest_sha256", "unloaded"),
            },
        },
    )


def build_rubinstein_outside_option_saas_renewal(
    manifest_path: Path | None = None,
) -> RubinsteinBargainingSpec:
    """Live-calibrated Rubinstein (1982) + Binmore–Shaked–Sutton (1989) SaaS renewal bargaining."""
    manifest = _load_manifest_if_present(manifest_path)
    sources = manifest.get("sources", {})
    macro_m = sources.get("macro_discount_and_priors", {}).get("metrics", {})
    saas_m = sources.get("saas_renewal", {}).get("metrics", {})

    # Live US Treasury risk-free discount factor for investment-grade enterprise buyer
    delta_buyer = float(macro_m.get("implied_annual_discount_factor") or 0.9614)
    delta_buyer = max(0.85, min(0.985, delta_buyer))

    # Vendor faces higher effective WACC calibrated from US + EMU + South Korea inflation spread
    us_cpi = float(macro_m.get("worldbank_us_cpi_latest_pct") or 2.95)
    kor_cpi = float(macro_m.get("worldbank_kor_cpi_latest_pct") or 2.12)
    emu_cpi = float(macro_m.get("worldbank_emu_cpi_latest_pct") or 2.38)
    wacc_spread = (us_cpi + kor_cpi + emu_cpi) / 300.0 + 0.015  # ~4% real equity spread over T-Bill
    delta_vendor = round(max(0.75, min(delta_buyer - 0.015, delta_buyer - wacc_spread)), 6)

    saas_gm = float(saas_m.get("mean_gross_margin_ratio") or 0.767)
    surplus_pie = round(100.0 * saas_gm, 4)  # ~$76.7M divisible gross-margin surplus on $100M renewal

    # Compute unconstrained Rubinstein SPE to set a realistic non-binding outside option
    # verifying the Binmore–Shaked–Sutton Outside-Option Principle (positive threat < SPE => zero effect!)
    unconstrained_u0 = surplus_pie * (1.0 - delta_vendor) / (1.0 - delta_buyer * delta_vendor)
    unconstrained_u1 = surplus_pie - unconstrained_u0
    outside_buyer = round(0.55 * unconstrained_u0, 4)   # strictly < u0*, credible migration fallback
    outside_vendor = round(0.50 * delta_vendor * unconstrained_u1, 4)  # strictly < delta1 * u1*

    return RubinsteinBargainingSpec(
        name="rubinstein_outside_option_saas_renewal",
        surplus=surplus_pie,
        delta_p0=delta_buyer,
        delta_p1=delta_vendor,
        outside_option_p0=outside_buyer,
        outside_option_p1=outside_vendor,
        metadata={
            "category": "live_calibrated_rubinstein_bargaining",
            "players": ["Enterprise_Buyer", "SaaS_Vendor"],
            "calibration_sources": {
                "us_treasury_discount_factor": delta_buyer,
                "us_cpi_pct": us_cpi,
                "emu_cpi_pct": emu_cpi,
                "kor_cpi_pct": kor_cpi,
                "saas_mean_gross_margin": saas_gm,
                "manifest_sha256": manifest.get("manifest_sha256", "unloaded"),
            },
        },
    )


def build_fisher_market_ceei_equal_incomes_canonical(
    manifest_path: Path | None = None,
) -> FisherMarketSpec:
    """Canonical coupled 3-buyer, 3-good Equal-Incomes (CEEI) Fair Division Fisher Market (Varian 1974).

    Exact analytical Walrasian equilibrium:
    - Prices: ``p* = (15/11, 10/11, 8/11)`` (non-uniform, single connected MBB component)
    - Allocations: Alice ``(4/15, 7/10, 0)``, Bob ``(11/15, 0, 0)``, Carol ``(0, 3/10, 1)``
    - Certifies exact Varian CEEI: zero Envy, strict Proportionality (> 1.0), and zero Pareto gap.
    """
    _ = manifest_path
    return FisherMarketSpec(
        name="fisher_market_ceei_equal_incomes_canonical",
        buyers=("Alice", "Bob", "Carol"),
        goods=("GPU_Cluster", "Storage_Fabric", "Network_Backbone"),
        budgets=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        supplies=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        valuations=np.array(
            [
                [6.0, 4.0, 1.0],
                [6.0, 2.0, 1.0],
                [1.0, 5.0, 4.0],
            ],
            dtype=np.float64,
        ),
        metadata={
            "category": "canonical_ceei_fair_division",
            "analytical_prices": [15.0 / 11.0, 10.0 / 11.0, 8.0 / 11.0],
            "reference": "Eisenberg & Gale (1959); Varian (1974) CEEI",
        },
    )


def build_multi_tenant_cloud_gpu_fisher_market(
    manifest_path: Path | None = None,
) -> FisherMarketSpec:
    """Live-calibrated 4-tenant, 4-resource Transatlantic Cloud GPU Fisher Market."""
    manifest = _load_manifest_if_present(manifest_path)
    sources = manifest.get("sources", {})
    cloud_m = sources.get("cloud_spot", {}).get("metrics", {})
    macro_m = sources.get("macro_discount_and_priors", {}).get("metrics", {})

    gpu_skus = cloud_m.get("gpu_paired_skus", [])
    hyper = {c["company"]: c for c in cloud_m.get("hyperscaler_cloud_vendors", [])}

    # Extract live EastUS and WestEU GPU spot prices ($/hr)
    def _gpu_spot(region: str, substr: str, default: float) -> float:
        for row in gpu_skus:
            if row.get("region") == region and substr in str(row.get("arm_sku", "")):
                val = float(row.get("spot_usd_hr") or 0.0)
                if val > 0:
                    return val
        return default

    p_us_a100 = _gpu_spot("eastus", "A100", 1.15)
    p_eu_a100 = _gpu_spot("westeurope", "A100", 1.28)
    p_us_t4 = _gpu_spot("eastus", "T4", 0.22)
    p_eu_t4 = _gpu_spot("westeurope", "T4", 0.26)

    # Live SEC semiconductor margins + World Bank G7/KOR real GDP demand multipliers
    nvda_gm = float(hyper.get("nvidia", {}).get("gross_margin_ratio") or 0.71)
    intc_gm = float(hyper.get("intel", {}).get("gross_margin_ratio") or 0.35)
    qcom_gm = float(hyper.get("qualcomm", {}).get("gross_margin_ratio") or 0.53)
    msft_gm = float(hyper.get("microsoft", {}).get("gross_margin_ratio") or 0.69)

    us_gdp = max(0.5, float(macro_m.get("worldbank_us_gdp_latest_pct") or 2.8))
    emu_gdp = max(0.3, float(macro_m.get("worldbank_emu_gdp_latest_pct") or 0.9))
    kor_gdp = max(0.5, float(macro_m.get("worldbank_kor_gdp_latest_pct") or 1.01))

    # Tenant valuations per unit GPU-hr reflect live compute productivity & regional latency affinity
    valuations = np.array(
        [
            # AI Foundation Lab: heavy A100 preference across US & EU
            [round(5.5 * (1.0 + nvda_gm) / max(0.2, p_us_a100), 4),
             round(5.1 * (1.0 + nvda_gm) / max(0.2, p_eu_a100), 4),
             round(0.9 / max(0.1, p_us_t4), 4),
             round(0.8 / max(0.1, p_eu_t4), 4)],
            # Global Enterprise SaaS: balanced US/EU inference (high T4 efficiency + moderate A100)
            [round(2.8 * (1.0 + msft_gm) / max(0.2, p_us_a100), 4),
             round(3.1 * (1.0 + msft_gm) / max(0.2, p_eu_a100), 4),
             round(1.65 * (1.0 + emu_gdp / 10.0) / max(0.1, p_us_t4), 4),
             round(1.85 * (1.0 + emu_gdp / 10.0) / max(0.1, p_eu_t4), 4)],
            # Semiconductor EDA & Mobile SoC Verification (Intel/Qualcomm margin-calibrated)
            [round(3.6 * (1.0 + qcom_gm) / max(0.2, p_us_a100), 4),
             round(2.4 * (1.0 + intc_gm) / max(0.2, p_eu_a100), 4),
             round(1.90 * (1.0 + us_gdp / 10.0) / max(0.1, p_us_t4), 4),
             round(1.10 / max(0.1, p_eu_t4), 4)],
            # APAC / South Korea FinTech & AI Edge Inference (KOR real GDP-calibrated)
            [round(3.2 * (1.0 + kor_gdp / 5.0) / max(0.2, p_us_a100), 4),
             round(3.5 * (1.0 + kor_gdp / 5.0) / max(0.2, p_eu_a100), 4),
             round(1.30 / max(0.1, p_us_t4), 4),
             round(1.60 * (1.0 + kor_gdp / 8.0) / max(0.1, p_eu_t4), 4)],
        ],
        dtype=np.float64,
    )

    budgets = np.array([48.0, 34.0, 26.0, 22.0], dtype=np.float64)
    supplies = np.array([14.0, 11.0, 26.0, 22.0], dtype=np.float64)

    return FisherMarketSpec(
        name="multi_tenant_cloud_gpu_fisher_market",
        buyers=("AI_Foundation_Lab", "Global_SaaS_Suite", "Semiconductor_EDA", "APAC_FinTech_Cloud"),
        goods=("EastUS_A100_Spot", "WestEU_A100_Spot", "EastUS_T4_Spot", "WestEU_T4_Spot"),
        budgets=budgets,
        supplies=supplies,
        valuations=valuations,
        metadata={
            "category": "live_calibrated_cloud_gpu_fisher_market",
            "calibration_sources": {
                "eastus_a100_spot_usd_hr": p_us_a100,
                "westeu_a100_spot_usd_hr": p_eu_a100,
                "eastus_t4_spot_usd_hr": p_us_t4,
                "westeu_t4_spot_usd_hr": p_eu_t4,
                "nvidia_gm": nvda_gm,
                "intel_gm": intc_gm,
                "qualcomm_gm": qcom_gm,
                "us_gdp_pct": us_gdp,
                "emu_gdp_pct": emu_gdp,
                "kor_gdp_pct": kor_gdp,
                "manifest_sha256": manifest.get("manifest_sha256", "unloaded"),
            },
        },
    )


BARGAINING_REGISTRY: dict[str, Callable[[Path | None], BargainingSpec]] = {
    "nash_vs_kalai_smorodinsky_asymmetric_frontier": build_nash_vs_kalai_smorodinsky_asymmetric_frontier,
    "enterprise_ai_joint_venture_bargaining": build_enterprise_ai_joint_venture_bargaining,
}

RUBINSTEIN_REGISTRY: dict[str, Callable[[Path | None], RubinsteinBargainingSpec]] = {
    "rubinstein_outside_option_saas_renewal": build_rubinstein_outside_option_saas_renewal,
}

FISHER_MARKET_REGISTRY: dict[str, Callable[[Path | None], FisherMarketSpec]] = {
    "fisher_market_ceei_equal_incomes_canonical": build_fisher_market_ceei_equal_incomes_canonical,
    "multi_tenant_cloud_gpu_fisher_market": build_multi_tenant_cloud_gpu_fisher_market,
}


def build_bargaining_problem(name: str, manifest_path: Path | None = None) -> BargainingSpec:
    if name not in BARGAINING_REGISTRY:
        raise KeyError(f"Unknown bargaining benchmark '{name}'. Available: {sorted(BARGAINING_REGISTRY.keys())}")
    return BARGAINING_REGISTRY[name](manifest_path)


def build_rubinstein_problem(name: str, manifest_path: Path | None = None) -> RubinsteinBargainingSpec:
    if name not in RUBINSTEIN_REGISTRY:
        raise KeyError(f"Unknown Rubinstein benchmark '{name}'. Available: {sorted(RUBINSTEIN_REGISTRY.keys())}")
    return RUBINSTEIN_REGISTRY[name](manifest_path)


def build_fisher_market(name: str, manifest_path: Path | None = None) -> FisherMarketSpec:
    if name not in FISHER_MARKET_REGISTRY:
        raise KeyError(f"Unknown Fisher market benchmark '{name}'. Available: {sorted(FISHER_MARKET_REGISTRY.keys())}")
    return FISHER_MARKET_REGISTRY[name](manifest_path)


__all__ = [
    "BARGAINING_REGISTRY",
    "FISHER_MARKET_REGISTRY",
    "RUBINSTEIN_REGISTRY",
    "build_bargaining_problem",
    "build_enterprise_ai_joint_venture_bargaining",
    "build_fisher_market",
    "build_fisher_market_ceei_equal_incomes_canonical",
    "build_multi_tenant_cloud_gpu_fisher_market",
    "build_nash_vs_kalai_smorodinsky_asymmetric_frontier",
    "build_rubinstein_outside_option_saas_renewal",
    "build_rubinstein_problem",
]
