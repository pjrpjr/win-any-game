"""Canonical & Live-Calibrated Bayesian Persuasion / Multi-Receiver Information Design Benchmarks.

1. `build_kg_prosecutor_judge`: Canonical Kamenica & Gentzkow (2011, AER) Prosecutor-Judge benchmark
   (prior 0.30 -> exact No-Disc 0.00, Full-Disc 0.30, Optimal BP 0.60, +100% lift over Full Disclosure).
2. `build_saas_poc_disclosure`: Live-calibrated Single-Receiver Enterprise SaaS POC & ROI Audit Disclosure
   (3 deployment-fit states grounded in live SEC EDGAR 6-company SaaS margins & World Bank US Real GDP growth).
3. `build_taneva_two_bidder_anti_coordination`: Canonical 2-Receiver Information Design benchmark
   (Taneva 2019, AER / Bergemann & Morris 2016) with strict 4-way separation:
       No-Disclosure < Full-Disclosure < Public-Persuasion < Private-BCE!
4. `build_cloud_gpu_capacity_disclosure_2r`: Live-calibrated 2-Receiver Cloud GPU Cluster Capacity &
   Preemption Transparency Design (Azure transatlantic A100 Spot + NVIDIA + AWS/Azure/GCP hyperscaler margins).
5. `build_procurement_rfq_audit_disclosure_2r`: Live-calibrated 2-Receiver Public Procurement Quality &
   Reserve Audit Disclosure (GSA CALC+ IQR dispersion, EU TED 406,456 IT notices, US/Euro GDP growth).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from win_anygame.data.harvester import load_manifest
from win_anygame.solvers.persuasion import BayesianPersuasionSpec, MultiReceiverPersuasionSpec


def _default_manifest() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    return load_manifest(root / "data" / "external")


def build_kg_prosecutor_judge(prior_guilty: float = 0.30) -> BayesianPersuasionSpec:
    """Canonical Kamenica & Gentzkow (2011, AER) Prosecutor-Judge Bayesian Persuasion Benchmark.

    States: {innocent, guilty}, prior = (1 - p, p) with default p = 0.30.
    Actions: {acquit, convict}.
    Sender (Prosecutor) gets 1 for convict, 0 for acquit regardless of state.
    Receiver (Judge) gets 1 for matching state (acquit|innocent, convict|guilty), 0 otherwise.
    Exact analytical optimum for p <= 0.5:
      - No-Disclosure EV   = 0.0
      - Full-Disclosure EV = p (0.30)
      - Optimal BP EV      = 2*p (0.60, +100% lift over Full Disclosure!), pi(convict|innocent) = p/(1-p) = 3/7.
    """
    if not (0.0 < prior_guilty < 1.0):
        raise ValueError(f"prior_guilty must be in (0, 1), got {prior_guilty}.")
    return BayesianPersuasionSpec(
        name="kg_prosecutor_judge",
        states=("innocent", "guilty"),
        actions=("acquit", "convict"),
        prior=np.array([1.0 - prior_guilty, prior_guilty], dtype=np.float64),
        sender_u=np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64),
        receiver_u=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        metadata={
            "category": "canonical_bayesian_persuasion",
            "reference": "Kamenica & Gentzkow (2011, AER)",
            "analytical_no_disc": 0.0 if prior_guilty < 0.5 else 1.0,
            "analytical_full_disc": prior_guilty,
            "analytical_optimal_bp": min(1.0, 2.0 * prior_guilty),
        },
    )


def build_saas_poc_disclosure(manifest: dict[str, Any] | None = None) -> BayesianPersuasionSpec:
    """Live-calibrated Single-Receiver Enterprise SaaS POC & Technical Audit Disclosure Design.

    Vendor (Sender) chooses how informative a Proof-of-Concept benchmark trial to run before Buyer (Receiver)
    decides between {walk_away, pilot_tier, enterprise_commit}.
    Calibrated from live SEC EDGAR 6-company SaaS gross margin (~77.7%) & World Bank US Real GDP growth (~2.16%):
      - 3 hidden technical-fit states {poor_fit, moderate_fit, strong_fit} with prior anchored to GDP expansion regime.
      - Under No-Disclosure, cautious buyer picks `pilot_tier` (or `walk_away`); under Full-Disclosure, buyer only
        commits to `enterprise_commit` in `strong_fit`. Optimal selective POC pooling induces maximum enterprise ACV!
    """
    m = manifest if manifest is not None else _default_manifest()
    saas_gm = float(m["sources"]["saas_renewal"]["metrics"].get("mean_gross_margin_ratio", 0.7769))
    macro_m = m["sources"]["macro_discount_and_priors"]["metrics"]
    us_gdp = float(macro_m.get("worldbank_us_gdp_latest_pct", 2.1614) or 2.1614)

    # Prior over {poor_fit, moderate_fit, strong_fit}: stronger GDP modestly raises strong_fit probability
    p_strong = round(min(0.32, max(0.18, 0.20 + 0.02 * us_gdp)), 4)
    p_mod = 0.36
    p_poor = round(1.0 - p_strong - p_mod, 4)

    # Vendor contribution profit ($M ACV * live SEC SaaS gross margin)
    pilot_profit = round(3.0 * saas_gm, 4)        # ~2.33
    ent_profit = round(10.0 * saas_gm, 4)         # ~7.77
    sender_u = np.array(
        [
            [0.0, pilot_profit, ent_profit],
            [0.0, pilot_profit, ent_profit],
            [0.0, pilot_profit, ent_profit],
        ],
        dtype=np.float64,
    )
    # Buyer net ROI ($M) across {walk_away, pilot_tier, enterprise_commit}
    receiver_u = np.array(
        [
            [0.0, -3.5, -10.5],   # poor_fit: buyer prefers walk_away
            [0.0, +2.4,  -1.8],   # moderate_fit: buyer prefers pilot_tier
            [0.0, +3.0,  +8.5],   # strong_fit: buyer strongly prefers enterprise_commit
        ],
        dtype=np.float64,
    )
    return BayesianPersuasionSpec(
        name="saas_poc_disclosure",
        states=("poor_fit", "moderate_fit", "strong_fit"),
        actions=("walk_away", "pilot_tier", "enterprise_commit"),
        prior=np.array([p_poor, p_mod, p_strong], dtype=np.float64),
        sender_u=sender_u,
        receiver_u=receiver_u,
        metadata={
            "category": "commercial_single_receiver_persuasion",
            "calibration": {"saas_gm": saas_gm, "us_gdp_pct": us_gdp},
        },
    )


def build_taneva_two_bidder_anti_coordination() -> MultiReceiverPersuasionSpec:
    """Canonical 2-Receiver Information Design Benchmark with Exact Closed-Form 4-Way Separation.

    Reference: Taneva (2019, AER) / Bergemann & Morris (2016) / Mathevet-Perego-Taneva (2020, Econometrica).
    States: {weak_market, strong_market} with prior (0.55, 0.45).
    Two competing receivers choose {stay, enter}:
      - Sender gets +1 per active entrant: v = a0 + a1 in {0, 1, 2} in BOTH states.
      - Receivers face state-dependent strategic interaction (`stay` always pays 0):
          * weak_market: `enter` alone pays +1, dual entry `(enter, enter)` pays -3 (crowding/price war).
          * strong_market: `enter` alone pays +1, dual entry `(enter, enter)` pays +2 (network complementarity).
    Exact Analytical 4-Way Hierarchy Theorem:
      - No-Disclosure Nash:     8/7 = 1.142857 (symmetric mixed Nash beats pure 1.0)
      - Full-Disclosure Nash:   29/20 = 1.450000 (+26.9% over No-Disc)
      - Public-Persuasion Nash: 7/4 = 1.750000 (+20.7% over Full-Disc)
      - Private-BCE Persuasion: 25/14 = 1.785714 (STRICTLY beating Public-Nash Persuasion!)
    """
    prior = np.array([0.55, 0.45], dtype=np.float64)
    # shape (S=2, K0=2, K1=2), actions = (stay=0, enter=1)
    sender_u = np.array(
        [
            [[0.0, 1.0], [1.0, 2.0]],  # weak_market
            [[0.0, 1.0], [1.0, 2.0]],  # strong_market
        ],
        dtype=np.float64,
    )
    u0 = np.array(
        [
            [[0.0, 0.0], [1.0, -3.0]],  # weak_market: R0 enters alone=+1, both=-3
            [[0.0, 0.0], [1.0,  2.0]],  # strong_market: R0 enters alone=+1, both=+2
        ],
        dtype=np.float64,
    )
    u1 = np.array(
        [
            [[0.0, 1.0], [0.0, -3.0]],  # weak_market: R1 enters alone=+1, both=-3
            [[0.0, 1.0], [0.0,  2.0]],  # strong_market: R1 enters alone=+1, both=+2
        ],
        dtype=np.float64,
    )
    return MultiReceiverPersuasionSpec(
        name="taneva_two_bidder_anti_coordination",
        states=("weak_market", "strong_market"),
        actions_per_receiver=(("stay", "enter"), ("stay", "enter")),
        prior=prior,
        sender_u=sender_u,
        receiver_u=(u0, u1),
        metadata={
            "category": "canonical_multi_receiver_bce",
            "reference": "Bergemann & Morris (2016); Taneva (2019, AER); Mathevet-Perego-Taneva (2020)",
            "analytical_no_disc": 8.0 / 7.0,
            "analytical_full_disc": 1.45,
            "analytical_public_persuasion": 1.75,
            "analytical_private_bce": 25.0 / 14.0,
        },
    )


def build_cloud_gpu_capacity_disclosure_2r(manifest: dict[str, Any] | None = None) -> MultiReceiverPersuasionSpec:
    """Live-Calibrated 2-Receiver Cloud GPU Cluster Capacity & Preemption Transparency Design.

    Cloud Platform (Sender) observes real-time cluster congestion state in {tight_capacity, abundant_capacity}
    and designs private telemetry/capacity advisories to 2 competing AI training tenants choosing
    {offload, spot_burst, reserved_commit}.
    Calibrated from live Azure transatlantic NVIDIA A100 Spot (~80.6% avg discount), live SEC EDGAR
    NVIDIA (~71.1% GM) + Hyperscaler (Microsoft/Alphabet/Amazon) cloud margins, and live GDP priors!
    """
    m = manifest if manifest is not None else _default_manifest()
    cloud_m = m["sources"]["cloud_spot"]["metrics"]
    gpu_skus = cloud_m.get("gpu_paired_skus", [])
    a100_discs = [s["discount_pct"] / 100.0 for s in gpu_skus if "A100" in s["arm_sku"]]
    a100_disc = float(np.mean(a100_discs)) if a100_discs else 0.806
    hyper_gm = float(cloud_m.get("hyperscaler_mean_gross_margin_ratio", 0.638))

    # Platform revenue/margin score per tenant action pair (offload=0, spot_burst=1, reserved_commit=2)
    r_spot = round(6.0 * (1.0 - a100_disc) * 5.0 * hyper_gm, 2)  # spot utilization contribution (~3.7)
    r_res = round(14.0 * hyper_gm, 2)                             # reserved commitment contribution (~8.9)
    overload_cost = round(11.0 * hyper_gm, 2)                     # dual-spot eviction SLA churn penalty

    sender_u = np.zeros((2, 3, 3), dtype=np.float64)
    u0 = np.zeros((2, 3, 3), dtype=np.float64)
    u1 = np.zeros((2, 3, 3), dtype=np.float64)

    # State 0 = tight_capacity (prior 0.58), State 1 = abundant_capacity (prior 0.42)
    for s in (0, 1):
        for a0 in (0, 1, 2):
            for a1 in (0, 1, 2):
                # Sender (Cloud Platform) net margin
                sv = (r_spot if a0 == 1 else (r_res if a0 == 2 else 0.0)) + (
                    r_spot if a1 == 1 else (r_res if a1 == 2 else 0.0)
                )
                if s == 0 and a0 == 1 and a1 == 1:
                    sv -= overload_cost  # dual spot bursts in tight state trigger preemption SLA storm
                if a0 == 2 and a1 == 2:
                    sv += 2.5  # high-margin dual reserved stability bonus
                sender_u[s, a0, a1] = round(sv, 4)

                # Tenant net utility (offload=0.0 baseline)
                for idx_t, (a_self, a_oth) in enumerate(((a0, a1), (a1, a0))):
                    if a_self == 0:
                        ut = 0.0
                    elif a_self == 1:  # spot_burst: great unless tight AND rival also bursts spot!
                        if s == 1:
                            ut = round(9.5 * a100_disc, 4)
                        else:
                            ut = round(6.0 * a100_disc, 4) if a_oth != 1 else -7.5
                    else:  # reserved_commit: guaranteed capacity, pays fixed premium over abundant spot
                        ut = 5.6 if s == 0 else 2.2
                    if idx_t == 0:
                        u0[s, a0, a1] = ut
                    else:
                        u1[s, a0, a1] = ut

    return MultiReceiverPersuasionSpec(
        name="cloud_gpu_capacity_disclosure_2r",
        states=("tight_capacity", "abundant_capacity"),
        actions_per_receiver=(
            ("offload", "spot_burst", "reserved_commit"),
            ("offload", "spot_burst", "reserved_commit"),
        ),
        prior=np.array([0.58, 0.42], dtype=np.float64),
        sender_u=sender_u,
        receiver_u=(u0, u1),
        metadata={
            "category": "commercial_multi_receiver_bce",
            "calibration": {"a100_mean_discount": round(a100_disc, 4), "hyperscaler_gm": hyper_gm},
        },
    )


def build_procurement_rfq_audit_disclosure_2r(manifest: dict[str, Any] | None = None) -> MultiReceiverPersuasionSpec:
    """Live-Calibrated 2-Receiver Public Procurement Scope & Reserve Audit Disclosure Design.

    Public Buyer (Sender) knows private project complexity state in {complex_spec, standard_spec}
    and designs private pre-bid audit briefings for 2 competing IT vendors choosing {pass_rfq, high_bid, sharp_bid}.
    Calibrated from live GSA CALC+ IQR dispersion (~12.26%), EU TED 406,456 IT notices, and live GDP growth.
    """
    m = manifest if manifest is not None else _default_manifest()
    rfq_m = m["sources"]["procurement_rfq"]["metrics"]
    iqr_disp = float(rfq_m.get("gsa_iqr_dispersion_ratio", 0.1226))
    macro_m = m["sources"]["macro_discount_and_priors"]["metrics"]
    emu_gdp = float(macro_m.get("worldbank_emu_gdp_latest_pct", 1.4111) or 1.4111)

    # Buyer surplus saved vs ceiling budget (100.0): higher when at least one vendor submits sharp_bid!
    sharp_saving = round(22.0 * (1.0 + iqr_disp), 2)   # ~24.70
    high_saving = round(8.5 * (1.0 + iqr_disp), 2)     # ~9.54
    complex_overrun = 6.0

    # Actions: pass_rfq=0, high_bid=1, sharp_bid=2
    sender_u = np.zeros((2, 3, 3), dtype=np.float64)
    u0 = np.zeros((2, 3, 3), dtype=np.float64)
    u1 = np.zeros((2, 3, 3), dtype=np.float64)

    for s in (0, 1):  # 0=complex_spec (high delivery cost), 1=standard_spec (low delivery cost)
        for a0 in (0, 1, 2):
            for a1 in (0, 1, 2):
                best_bid = max(a0, a1)
                if best_bid == 0:
                    sv = 0.0  # failed tender
                elif best_bid == 1:
                    sv = high_saving
                else:
                    # Sharp bid wins! Extra competition bonus if BOTH submit sharp_bid
                    sv = sharp_saving + (3.5 if (a0 == 2 and a1 == 2) else 0.0)
                    if s == 0 and a0 == 2 and a1 == 2:
                        sv -= complex_overrun  # winner's curse delivery risk in complex_spec
                sender_u[s, a0, a1] = round(sv, 4)

                # Vendor expected margin (wins if strictly sharper bid, splits 50/50 on tie)
                cost = 84.0 if s == 0 else 66.0
                price_high = 91.5
                price_sharp = 76.5
                for idx_v, (a_self, a_oth) in enumerate(((a0, a1), (a1, a0))):
                    if a_self == 0:
                        uv = 0.0
                    else:
                        bid_p = price_high if a_self == 1 else price_sharp
                        if a_self > a_oth:
                            win_prob = 1.0
                        elif a_self == a_oth:
                            win_prob = 0.5
                        else:
                            win_prob = 0.0
                        uv = round(win_prob * (bid_p - cost) - 0.5, 4)  # 0.5 bid-prep cost
                    if idx_v == 0:
                        u0[s, a0, a1] = uv
                    else:
                        u1[s, a0, a1] = uv

    p_complex = round(min(0.62, max(0.48, 0.55 - 0.01 * emu_gdp)), 4)
    return MultiReceiverPersuasionSpec(
        name="procurement_rfq_audit_disclosure_2r",
        states=("complex_spec", "standard_spec"),
        actions_per_receiver=(
            ("pass_rfq", "high_bid", "sharp_bid"),
            ("pass_rfq", "high_bid", "sharp_bid"),
        ),
        prior=np.array([p_complex, round(1.0 - p_complex, 4)], dtype=np.float64),
        sender_u=sender_u,
        receiver_u=(u0, u1),
        metadata={
            "category": "commercial_multi_receiver_bce",
            "calibration": {"gsa_iqr_dispersion": iqr_disp, "emu_gdp_pct": emu_gdp},
        },
    )


INFORMATION_DESIGN_SINGLE_REGISTRY = {
    "kg_prosecutor_judge": build_kg_prosecutor_judge,
    "saas_poc_disclosure": build_saas_poc_disclosure,
}

INFORMATION_DESIGN_MULTI_REGISTRY = {
    "taneva_two_bidder_anti_coordination": build_taneva_two_bidder_anti_coordination,
    "cloud_gpu_capacity_disclosure_2r": build_cloud_gpu_capacity_disclosure_2r,
    "procurement_rfq_audit_disclosure_2r": build_procurement_rfq_audit_disclosure_2r,
}
