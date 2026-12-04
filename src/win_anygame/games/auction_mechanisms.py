"""Canonical & Live-Calibrated Optimal Mechanism & Automated Auction Design Benchmarks.

Single-Item Auctions (`SINGLE_ITEM_AUCTION_REGISTRY`):
1. `myerson_asymmetric_irregular_auction`: Canonical Myerson (1981) asymmetric + bimodal irregular
   single-item auction requiring BOTH weighted PAVA ironing AND bidder discrimination:
       R(VCG) < R(Anon-Reserve) < R(Myerson-Ironed) == R(DSIC-LP) == R(BIC-LP).
2. `procurement_rfq_myerson_auction`: Live-calibrated 2-bidder digital ad-slot / procurement auction
   anchored to live GSA CALC+ IQR dispersion, Meta Platforms (82.0% GM), and US/EU/UK macro data.

Multi-Item Mechanisms (`MULTI_ITEM_MECHANISM_REGISTRY`):
3. `hart_nisan_lottery_menu_2item`: Canonical 2-item, 4-type discrete lottery benchmark (Briest et al. 2010 /
   Pavlov 2011 / Hart & Reny 2015) exhibiting STRICT 4-way separation:
       R(Separate) < R(Grand-Bundle) < R(Deterministic-Menu-MILP) < R(Randomized-Lottery-LP)!
4. `saas_copilot_bundle_mechanism`: Live-calibrated Enterprise SaaS Core Platform + AI Copilot Add-On
   bundling/tiering mechanism (SEC 6-company SaaS 77.7% GM + NVIDIA 71.1% GM + US/EU/UK GDP priors).

2x2 Combinatorial Auctions (`COMBINATORIAL_AUCTION_REGISTRY`):
5. `cloud_gpu_combinatorial_2x2`: Live-calibrated 2-Bidder, 2-Item Cloud GPU (NVIDIA A100 + T4 Cluster)
   combinatorial auction grounded in live Azure transatlantic A100/T4 Spot & On-Demand prices + Hyperscaler/NVIDIA margins.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from win_anygame.data.harvester import load_manifest
from win_anygame.solvers.mechanism_design import (
    CombinatorialAuctionSpec,
    MultiItemMechanismSpec,
    SingleItemAuctionSpec,
)


def _default_manifest() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    return load_manifest(root / "data" / "external")


def build_myerson_asymmetric_irregular_auction() -> SingleItemAuctionSpec:
    """Canonical Myerson (1981) 2-Bidder Asymmetric + Bimodal Irregular Single-Item Auction.

    - Bidder 0 (Strong, bimodal irregular distribution requiring exact PAVA ironing!):
        values = [10, 20, 40, 100], probs = [0.25, 0.35, 0.05, 0.35]
        Notice unironed virtual values:
          phi(10) = 10 - 10*(0.75/0.25) = -20
          phi(20) = 20 - 20*(0.40/0.35) = -2.857
          phi(40) = 40 - 60*(0.35/0.05) = -380  <-- SHARP NON-MONOTONE DIP -> PAVA ironing mandatory!
          phi(100) = 100
    - Bidder 1 (Weak, regular distribution):
        values = [15, 30, 50], probs = [0.30, 0.45, 0.25]
        phi = [-20, 18.89, 50]
    Proves strict separation: VCG < Anonymous-Reserve < Myerson-Ironed == DSIC-LP == BIC-LP!
    """
    return SingleItemAuctionSpec(
        name="myerson_asymmetric_irregular_auction",
        bidder_values=(
            np.array([10.0, 20.0, 40.0, 100.0], dtype=np.float64),
            np.array([15.0, 30.0, 50.0], dtype=np.float64),
        ),
        bidder_probs=(
            np.array([0.25, 0.35, 0.05, 0.35], dtype=np.float64),
            np.array([0.30, 0.45, 0.25], dtype=np.float64),
        ),
        seller_cost=5.0,
        metadata={"category": "canonical_myerson_ironed", "reference": "Myerson (1981, MOR); Elkind (2007, EC)"},
    )


def build_procurement_rfq_myerson_auction(manifest: dict[str, Any] | None = None) -> SingleItemAuctionSpec:
    """Live-Calibrated 2-Bidder Asymmetric Enterprise Ad-Slot / Capacity Auction.

    Calibrated from live GSA CALC+ software hourly ceiling rates ($31.74 / $34.25 / $35.94),
    Meta Platforms FY2025 gross margin (~82.0%), and UK/EU/US macro indicators:
      - Incumbent Enterprise Bidder (higher high-end willingness-to-pay),
      - Challenger Growth Bidder (tighter lower-variance valuation band).
    """
    m = manifest if manifest is not None else _default_manifest()
    rfq_m = m["sources"]["procurement_rfq"]["metrics"]
    cloud_m = m["sources"]["cloud_spot"]["metrics"]
    q25 = float(rfq_m.get("gsa_rate_q25_usd_hr", 31.74))
    q50 = float(rfq_m.get("gsa_rate_median_usd_hr", 34.25))
    q75 = float(rfq_m.get("gsa_rate_q75_usd_hr", 35.94))
    meta_entry = next(
        (c for c in cloud_m.get("hyperscaler_cloud_vendors", []) if c["company"] == "meta"),
        None,
    )
    meta_gm = float(meta_entry["gross_margin_ratio"]) if meta_entry else 0.82
    seller_cost = round(q25 * (1.0 - meta_gm), 2)  # ~5.71 marginal delivery cost

    # Bidder 0 (Enterprise tier): wider heavy upper tail; Bidder 1 (Mid-market tier): compressed band
    v0 = np.array([round(q25 * 0.8, 2), round(q50 * 1.15, 2), round(q75 * 2.45, 2)], dtype=np.float64)
    p0 = np.array([0.35, 0.30, 0.35], dtype=np.float64)
    v1 = np.array([round(q25 * 0.9, 2), round(q50 * 1.35, 2), round(q75 * 1.65, 2)], dtype=np.float64)
    p1 = np.array([0.25, 0.45, 0.30], dtype=np.float64)

    return SingleItemAuctionSpec(
        name="procurement_rfq_myerson_auction",
        bidder_values=(v0, v1),
        bidder_probs=(p0, p1),
        seller_cost=seller_cost,
        metadata={
            "category": "commercial_single_item_myerson",
            "calibration": {"gsa_q25": q25, "gsa_q50": q50, "gsa_q75": q75, "meta_gm": meta_gm},
        },
    )


def build_hart_nisan_lottery_menu_2item() -> MultiItemMechanismSpec:
    """Canonical 2-Item, 4-Type Additive Mechanism with Exact Strict 4-Way Revenue Separation.

    Reference: Briest-Chawla-Kleinberg-Weinberg (2010); Pavlov (2011); Hart & Reny (2015, Econometrica).
    2 additive items {A, B}, 4 buyer types with valuations (v_A, v_B):
      - t0_low_B  (p=0.35): (1, 2) -> bundle = 3
      - t1_pure_A (p=0.25): (3, 0) -> bundle = 3
      - t2_high_A (p=0.20): (4, 2) -> bundle = 6
      - t3_high_B (p=0.20): (2, 4) -> bundle = 6
    Exact Strict 4-Way Separation Theorem:
      Separate Posted (2.85) < Grand Bundle (3.00) < Deterministic Menu MILP (3.05) < Randomized Lottery LP (3.10)!
    """
    raw = [
        ("t0_low_B", 0.35, 1.0, 2.0),
        ("t1_pure_A", 0.25, 3.0, 0.0),
        ("t2_high_A", 0.20, 4.0, 2.0),
        ("t3_high_B", 0.20, 2.0, 4.0),
    ]
    bv = np.array([[0.0, va, vb, va + vb] for _, _, va, vb in raw], dtype=np.float64)
    prior = np.array([p for _, p, _, _ in raw], dtype=np.float64)
    return MultiItemMechanismSpec(
        name="hart_nisan_lottery_menu_2item",
        item_names=("item_A", "item_B"),
        type_names=tuple(t for t, _, _, _ in raw),
        prior=prior,
        bundle_values=bv,
        bundle_costs=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        metadata={
            "category": "canonical_multi_item_lottery",
            "reference": "Briest et al. (2010); Hart & Reny (2015)",
            "analytical_separate": 2.85,
            "analytical_grand_bundle": 3.00,
            "analytical_deterministic_milp": 3.05,
            "analytical_randomized_lottery_lp": 3.10,
        },
    )


def build_saas_copilot_bundle_mechanism(manifest: dict[str, Any] | None = None) -> MultiItemMechanismSpec:
    """Live-Calibrated Enterprise SaaS Core Platform + AI Copilot Add-On Bundling & Lottery Menu Design.

    Calibrated from live SEC EDGAR 6-company SaaS gross margin (~77.7%), NVIDIA FY2026 AI-compute margin (~71.1%),
    and live US/Euro-Area/UK Real GDP growth priors:
      - Item 0: `core_saas_platform` (marginal cost anchored to 1 - saas_gm),
      - Item 1: `ai_copilot_addon` (marginal inference cost anchored to 1 - nvidia_gm),
      - 4 enterprise buyer segments {smb_core, dev_ai_heavy, regulated_core, global_enterprise} with
        heterogeneous valuations + modest bundle integration synergy.
    """
    m = manifest if manifest is not None else _default_manifest()
    saas_gm = float(m["sources"]["saas_renewal"]["metrics"].get("mean_gross_margin_ratio", 0.7769))
    cloud_m = m["sources"]["cloud_spot"]["metrics"]
    nv_entry = next(
        (c for c in cloud_m.get("hyperscaler_cloud_vendors", []) if c["company"] == "nvidia"),
        None,
    )
    nv_gm = float(nv_entry["gross_margin_ratio"]) if nv_entry else 0.7107
    macro_m = m["sources"]["macro_discount_and_priors"]["metrics"]
    us_gdp = float(macro_m.get("worldbank_us_gdp_latest_pct", 2.1614) or 2.1614)

    cost_core = round(10.0 * (1.0 - saas_gm), 2)     # ~2.23
    cost_ai = round(10.0 * (1.0 - nv_gm), 2)         # ~2.89
    bundle_costs = np.array([0.0, cost_core, cost_ai, round(cost_core + cost_ai, 2)], dtype=np.float64)

    # Slight macro shift in global_enterprise probability based on live US GDP growth
    p_ent = round(min(0.28, max(0.18, 0.19 + 0.015 * us_gdp)), 4)
    p_smb = 0.30
    p_dev = 0.25
    p_reg = round(1.0 - p_ent - p_smb - p_dev, 4)

    # Buyer WTP ($M ACV) for [none, core_only, ai_only, core+ai_bundle]
    bv = np.array(
        [
            [0.0, 12.0,  6.0, 18.0],   # smb_core
            [0.0,  7.0, 22.0, 29.0],   # dev_ai_heavy
            [0.0, 26.0,  5.0, 31.0],   # regulated_core
            [0.0, 30.0, 28.0, 62.0],   # global_enterprise (+4.0 integration synergy!)
        ],
        dtype=np.float64,
    )
    return MultiItemMechanismSpec(
        name="saas_copilot_bundle_mechanism",
        item_names=("core_saas_platform", "ai_copilot_addon"),
        type_names=("smb_core", "dev_ai_heavy", "regulated_core", "global_enterprise"),
        prior=np.array([p_smb, p_dev, p_reg, p_ent], dtype=np.float64),
        bundle_values=bv,
        bundle_costs=bundle_costs,
        metadata={
            "category": "commercial_multi_item_bundling",
            "calibration": {"saas_gm": saas_gm, "nvidia_gm": nv_gm, "us_gdp_pct": us_gdp},
        },
    )


def build_cloud_gpu_combinatorial_2x2(manifest: dict[str, Any] | None = None) -> CombinatorialAuctionSpec:
    """Live-Calibrated 2-Bidder, 2-Item Cloud GPU (NVIDIA A100 + T4 Cluster) Combinatorial Auction.

    Calibrated directly from live Azure transatlantic NVIDIA A100 ($3.673/hr OD, 81.5% Spot disc) and
    T4 ($0.526/hr OD, 65.7% Spot disc) prices + Hyperscaler/NVIDIA gross margins:
      - Item 0: `a100_training_cluster`, Item 1: `t4_inference_cluster`.
      - Bidder 0 (Foundation-Model Lab): strong synergy for owning BOTH A100 + T4 together!
      - Bidder 1 (Inference-First SaaS): values T4 standalone + moderate A100 burst value.
    Demonstrates Exact Optimal DSIC Combinatorial Auction strictly lifting seller profit over VCG!
    """
    m = manifest if manifest is not None else _default_manifest()
    cloud_m = m["sources"]["cloud_spot"]["metrics"]
    gpu_skus = cloud_m.get("gpu_paired_skus", [])
    a100_od = next((s["on_demand_usd_hr"] for s in gpu_skus if "A100" in s["arm_sku"] and s["region"] == "eastus"), 3.673)
    t4_od = next((s["on_demand_usd_hr"] for s in gpu_skus if "NC16as_T4" in s["arm_sku"] and s["region"] == "eastus"), 1.204)
    hyper_gm = float(cloud_m.get("hyperscaler_mean_gross_margin_ratio", 0.6224))

    # Normalized 10-hour cluster block costs anchored to live Azure On-Demand * (1 - hyperscaler_gm)
    c_a100 = round(10.0 * a100_od * (1.0 - hyper_gm), 2)   # ~13.87
    c_t4 = round(10.0 * t4_od * (1.0 - hyper_gm), 2)       # ~4.55

    # Bidder 0 (AI Training Lab): 3 types [low, mid, urgent] over [none, A100, T4, A100+T4]
    v0 = np.array(
        [
            [0.0, 22.0,  6.0, 32.0],
            [0.0, 42.0, 10.0, 62.0],
            [0.0, 74.0, 16.0, 108.0],
        ],
        dtype=np.float64,
    )
    p0 = np.array([0.35, 0.35, 0.30], dtype=np.float64)

    # Bidder 1 (Inference SaaS): 3 types [low, mid, peak] over [none, A100, T4, A100+T4]
    v1 = np.array(
        [
            [0.0, 14.0, 12.0, 26.0],
            [0.0, 28.0, 24.0, 50.0],
            [0.0, 46.0, 42.0, 82.0],
        ],
        dtype=np.float64,
    )
    p1 = np.array([0.30, 0.40, 0.30], dtype=np.float64)

    return CombinatorialAuctionSpec(
        name="cloud_gpu_combinatorial_2x2",
        item_names=("a100_training_cluster", "t4_inference_cluster"),
        bidder_bundle_values=(v0, v1),
        bidder_probs=(p0, p1),
        item_costs=(c_a100, c_t4),
        metadata={
            "category": "commercial_combinatorial_auction_design",
            "calibration": {"a100_od_usd_hr": a100_od, "t4_od_usd_hr": t4_od, "hyperscaler_gm": hyper_gm},
        },
    )


SINGLE_ITEM_AUCTION_REGISTRY = {
    "myerson_asymmetric_irregular_auction": build_myerson_asymmetric_irregular_auction,
    "procurement_rfq_myerson_auction": build_procurement_rfq_myerson_auction,
}

MULTI_ITEM_MECHANISM_REGISTRY = {
    "hart_nisan_lottery_menu_2item": build_hart_nisan_lottery_menu_2item,
    "saas_copilot_bundle_mechanism": build_saas_copilot_bundle_mechanism,
}

COMBINATORIAL_AUCTION_REGISTRY = {
    "cloud_gpu_combinatorial_2x2": build_cloud_gpu_combinatorial_2x2,
}
