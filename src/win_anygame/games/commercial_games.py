"""Four Real-World Commercial Incomplete-Information Extensive-Form Games.

Every commercial game is calibrated deterministically from live SHA-256 verified public
data stored in `data/external/provenance_manifest.json`:
1. Enterprise SaaS Multi-Round Renewal Bargaining (SEC EDGAR XBRL: Datadog + Salesforce margins).
2. Multi-Vendor Sealed-Bid + BAFO RFQ Procurement Auction (GSA CALC+ v3 rates + UK FTS OCDS).
3. Cloud-Spot Bidding War across 2 compute epochs (Azure Retail Prices eastus Spot/On-Demand SKUs).
4. Two-Sided Marketplace Take-Rate Duel across 2 periods (SEC EDGAR XBRL: Uber + Etsy economics).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from win_anygame.data.harvester import load_manifest
from win_anygame.kernel.compiler import GameBuilder
from win_anygame.kernel.efg import ExtensiveFormGame


def _default_manifest() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[3]
    return load_manifest(root / "data" / "external")


def build_enterprise_saas_renewal(manifest: dict[str, Any] | None = None) -> ExtensiveFormGame:
    """Compile multi-round incomplete-information Enterprise SaaS Renewal Bargaining.

    Calibrated from SEC EDGAR XBRL (Datadog CIK0001561550 & Salesforce CIK0001108524):
    - Normalized renewal ACV list price = 100.0 ($100k contract unit).
    - Vendor true marginal cost floor = 100 * mean_cost_floor_ratio (~21.18).
    - Player 0 = Enterprise Buyer (private migration BATNA / willingness-to-pay type).
    - Player 1 = SaaS Vendor AE (private quarter-end quota urgency / approval floor type).

    Sequential Structure (4 decision stages):
      1. Chance deals private (Buyer BATNA type, Vendor AE quota floor type).
      2. Round 1: Vendor opens with quote (`quote_92`, `quote_78`, `quote_64`).
      3. Round 2: Buyer responds (`accept_r1`, `anchor_48`, `counter_62`, `batna_rfp_threat`).
         `batna_rfp_threat` incurs buyer RFP diligence cost (-2.5) and shifts vendor perception.
      4. Round 3: Vendor issues Best-and-Final (`hold_firm`, `concede_mid`, `deep_floor`, `walk_away`).
      5. Round 4: Buyer signs (`sign`) or churns to BATNA (`churn`).
    """
    m = manifest if manifest is not None else _default_manifest()
    src = m["sources"]["saas_renewal"]
    gm = float(src["metrics"]["mean_gross_margin_ratio"])
    cost_floor = round(100.0 * float(src["metrics"]["mean_cost_floor_ratio"]), 2)

    # Buyer types: (name, prior_prob, reservation_value)
    buyer_types = [
        ("locked_in", 0.40, 96.0),
        ("credible_oss", 0.35, 76.0),
        ("easy_switch", 0.25, 58.0),
    ]
    # Vendor types anchored directly to SEC empirical cost_floor (~21.18)
    vendor_types = [
        ("eoq_desperate", 0.35, round(cost_floor + 14.0, 2)),  # ~35.18
        ("standard_ae", 0.40, round(cost_floor + 28.0, 2)),    # ~49.18
        ("margin_vp", 0.25, round(cost_floor + 44.0, 2)),      # ~65.18
    ]

    r1_quotes = [("quote_92", 92.0), ("quote_78", 78.0), ("quote_64", 64.0)]
    delay_gamma = 0.94
    rfp_cost = 2.5

    builder = GameBuilder(
        name="enterprise_saas_renewal",
        metadata={
            "category": "commercial_bargaining",
            "provenance_source": src["source_id"],
            "manifest_sha256": m["manifest_sha256"],
            "sec_mean_gross_margin": gm,
            "sec_marginal_cost_floor": cost_floor,
            "player_0_role": "Enterprise Buyer",
            "player_1_role": "SaaS Vendor AE",
        },
    )
    root = builder.reserve()
    chance_outcomes: list[tuple[float, int]] = []
    chance_labels: list[str] = []

    for b_name, b_pr, b_val in buyer_types:
        for v_name, v_pr, v_floor in vendor_types:
            joint_pr = b_pr * v_pr
            v_r1_children: list[tuple[str, int]] = []

            for q_label, q_price in r1_quotes:
                # Buyer R2 actions after observing q_label
                # 1) Immediate accept at R1 quote
                acc_nid = builder.add_terminal(b_val - q_price, q_price - v_floor)

                buyer_r2_children: list[tuple[str, int]] = [("accept_r1", acc_nid)]

                # 2) Counter-offers / BATNA threat -> Vendor R3 -> Buyer R4
                r2_moves = [
                    ("anchor_48", 48.0, 0.0),
                    ("counter_62", 62.0, 0.0),
                    ("batna_rfp_threat", 52.0, rfp_cost),
                ]
                for b_act, b_target, sig_cost in r2_moves:
                    # Vendor R3 final prices depend on q_price and buyer signal
                    p_hold = q_price
                    p_mid = round(0.5 * (q_price + b_target), 2)
                    p_deep = round(max(cost_floor + 10.0, min(b_target + 4.0, q_price - 18.0)), 2)

                    v_r3_children: list[tuple[str, int]] = []
                    for v_act, final_p in (
                        ("hold_firm", p_hold),
                        ("concede_mid", p_mid),
                        ("deep_floor", p_deep),
                    ):
                        # Buyer R4: sign vs churn
                        sign_u0 = delay_gamma * (b_val - final_p) - sig_cost
                        sign_u1 = delay_gamma * (final_p - v_floor)
                        churn_u0 = -sig_cost
                        churn_u1 = -4.0 if b_act == "batna_rfp_threat" else 0.0  # lost logo/churn penalty
                        sign_nid = builder.add_terminal(sign_u0, sign_u1)
                        churn_nid = builder.add_terminal(churn_u0, churn_u1)
                        b_r4_nid = builder.add_decision(
                            0,
                            f"B:{b_name}|{q_label}|{b_act}|{v_act}",
                            [("sign", sign_nid), ("churn", churn_nid)],
                        )
                        v_r3_children.append((v_act, b_r4_nid))

                    # Vendor can also walk away directly
                    walk_nid = builder.add_terminal(-sig_cost, 0.0)
                    v_r3_children.append(("walk_away", walk_nid))

                    v_r3_nid = builder.add_decision(
                        1,
                        f"V:{v_name}|{q_label}|{b_act}",
                        v_r3_children,
                    )
                    buyer_r2_children.append((b_act, v_r3_nid))

                b_r2_nid = builder.add_decision(
                    0,
                    f"B:{b_name}|{q_label}",
                    buyer_r2_children,
                )
                v_r1_children.append((q_label, b_r2_nid))

            v_r1_nid = builder.add_decision(1, f"V:{v_name}|open", v_r1_children)
            chance_outcomes.append((joint_pr, v_r1_nid))
            chance_labels.append(f"{b_name}|{v_name}")

    builder.add_chance(chance_outcomes, labels=chance_labels, node_id=root)
    return builder.compile(root_id=root)


def build_multi_vendor_rfq(manifest: dict[str, Any] | None = None) -> ExtensiveFormGame:
    """Compile 2-Round Multi-Vendor Sealed-Bid + BAFO Procurement RFQ Game.

    Calibrated from GSA CALC+ v3 software ceiling rates (Q25/Median/Q75 empirical dispersion)
    and UK Find a Tender OCDS releases:
    - Normalized buyer ceiling budget = 100.0 (scaled to GSA median hourly rate).
    - Vendors 0 and 1 draw private delivery costs derived from live GSA Q25/Median/Q75 ratios
      (scaled around 65% base cost ratio so positive vendor margins exist under the ceiling).
    - Round 1: Simultaneous sealed bid (`bid_74`, `bid_84`, `bid_94`).
      * If one vendor strictly underbids by >= 2 tiers, they win immediately!
      * If bids are tied or within 1 tier ("shortlist_close"), buyer triggers a sealed BAFO round!
    - Round 2 (BAFO): Shortlisted vendors simultaneously choose `hold_r1`, `cut_6`, or `cut_12`.
      Lowest final bid wins (50/50 split on exact tie), minus private cost; loser incurs BAFO prep cost (-1.5).
    """
    m = manifest if manifest is not None else _default_manifest()
    src = m["sources"]["procurement_rfq"]
    q25 = float(src["metrics"]["gsa_rate_q25_usd_hr"])
    med = float(src["metrics"]["gsa_rate_median_usd_hr"])
    q75 = float(src["metrics"]["gsa_rate_q75_usd_hr"])
    disp = max(0.08, float(src["metrics"]["gsa_iqr_dispersion_ratio"]))

    # Map empirical GSA dispersion onto private delivery cost tiers (base 66.0 out of 100 ceiling)
    c_low = round(66.0 * (1.0 - 1.4 * disp), 2)
    c_mid = 66.0
    c_high = round(66.0 * (1.0 + 1.4 * disp), 2)

    cost_types = [
        ("low_cost", 0.35, c_low),
        ("mid_cost", 0.40, c_mid),
        ("high_cost", 0.25, c_high),
    ]
    r1_bids = [("bid_74", 74.0, 0), ("bid_84", 84.0, 1), ("bid_94", 94.0, 2)]
    bafo_cuts = [("hold_r1", 0.0), ("cut_6", 6.0), ("cut_12", 12.0)]
    bafo_prep_cost = 1.5

    builder = GameBuilder(
        name="multi_vendor_sealed_bid_rfq",
        metadata={
            "category": "commercial_auction_rfq",
            "provenance_source": src["source_id"],
            "manifest_sha256": m["manifest_sha256"],
            "gsa_rate_q25": q25,
            "gsa_rate_median": med,
            "gsa_rate_q75": q75,
            "gsa_iqr_dispersion": disp,
            "calibrated_cost_tiers": [c_low, c_mid, c_high],
            "player_0_role": "Vendor A (Strategic Bidder)",
            "player_1_role": "Vendor B (Competing Bidder)",
        },
    )
    root = builder.reserve()
    chance_outcomes: list[tuple[float, int]] = []
    chance_labels: list[str] = []

    def award_terminal(p0: float, p1: float, c0: float, c1: float, prep: float) -> int:
        if p0 < p1 - 1e-9:
            return builder.add_terminal(p0 - c0 - prep, -prep)
        if p1 < p0 - 1e-9:
            return builder.add_terminal(-prep, p1 - c1 - prep)
        # Exact tie: 50% award expectation
        return builder.add_terminal(0.5 * (p0 - c0) - prep, 0.5 * (p1 - c1) - prep)

    for t0_name, pr0, c0 in cost_types:
        for t1_name, pr1, c1 in cost_types:
            joint_pr = pr0 * pr1
            p0_r1_children: list[tuple[str, int]] = []
            for b0_lbl, b0_val, b0_idx in r1_bids:
                p1_r1_children: list[tuple[str, int]] = []
                for b1_lbl, b1_val, b1_idx in r1_bids:
                    if abs(b0_idx - b1_idx) >= 2:
                        # Decisive R1 award (no BAFO needed)
                        tid = award_terminal(b0_val, b1_val, c0, c1, prep=0.0)
                        p1_r1_children.append((b1_lbl, tid))
                    else:
                        # Shortlist BAFO triggered! Each vendor knows ONLY their own R1 bid and that bids were close
                        p0_bafo_children: list[tuple[str, int]] = []
                        for k0_lbl, k0_cut in bafo_cuts:
                            p1_bafo_children: list[tuple[str, int]] = []
                            for k1_lbl, k1_cut in bafo_cuts:
                                tid = award_terminal(
                                    b0_val - k0_cut,
                                    b1_val - k1_cut,
                                    c0,
                                    c1,
                                    prep=bafo_prep_cost,
                                )
                                p1_bafo_children.append((k1_lbl, tid))
                            p1_bafo_nid = builder.add_decision(
                                1,
                                f"V1:{t1_name}|{b1_lbl}|BAFO",
                                p1_bafo_children,
                            )
                            p0_bafo_children.append((k0_lbl, p1_bafo_nid))
                        p0_bafo_nid = builder.add_decision(
                            0,
                            f"V0:{t0_name}|{b0_lbl}|BAFO",
                            p0_bafo_children,
                        )
                        p1_r1_children.append((b1_lbl, p0_bafo_nid))
                # Simultaneous R1 move: V1 does NOT observe V0's bid or cost
                p1_r1_nid = builder.add_decision(1, f"V1:{t1_name}|R1", p1_r1_children)
                p0_r1_children.append((b0_lbl, p1_r1_nid))
            p0_r1_nid = builder.add_decision(0, f"V0:{t0_name}|R1", p0_r1_children)
            chance_outcomes.append((joint_pr, p0_r1_nid))
            chance_labels.append(f"{t0_name}|{t1_name}")

    builder.add_chance(chance_outcomes, labels=chance_labels, node_id=root)
    return builder.compile(root_id=root)


def build_cloud_spot_bidding_war(manifest: dict[str, Any] | None = None) -> ExtensiveFormGame:
    """Compile 2-Epoch Cloud-Spot GPU/VM Capacity Bidding War.

    Calibrated directly from live Microsoft Azure Retail Prices (`eastus`, 8 paired Linux VM SKUs):
    - On-Demand reference cost = 100.0 units per epoch.
    - Live empirical Azure Spot floor = 100 * mean_spot_to_ondemand_ratio (~21.42 units, 78.58% discount!).
    - Two compute desks compete for a single Spot cluster across 2 sequential epochs:
      * Private workload urgency types: `deadline_sla` (job value 132, forced On-Demand fallback if preempted),
        `batch_flex` (job value 92, prefers Spot or pauses if surge > value).
      * Epoch 1: Simultaneous sealed Spot bids (`floor_24`, `mid_48`, `surge_76`).
        Highest bidder wins Spot at clearing price `max(spot_floor, 0.5*(win_bid + lose_bid))`;
        loser falls back to On-Demand (cost 100) if `deadline_sla` or defers (-12 checkpoint penalty) if `batch_flex`.
      * Public signal: Epoch-1 clearing regime (`calm` vs `hot`) is observed by both desks before Epoch 2!
      * Epoch 2: Both desks bid again (`floor_24`, `mid_48`, `surge_76`, `buy_ondemand`) under updated spot scarcity!
    """
    m = manifest if manifest is not None else _default_manifest()
    src = m["sources"]["cloud_spot"]
    spot_ratio = float(src["metrics"]["mean_spot_to_ondemand_ratio"])
    spot_floor = round(100.0 * spot_ratio, 2)  # ~21.42

    # Desk workload urgency types: (name, prior_prob, job_value_per_epoch, must_use_ondemand_fallback)
    desk_types = [
        ("deadline_sla", 0.50, 130.0, True),
        ("batch_flex", 0.50, 88.0, False),
    ]
    e1_bids = [
        ("floor_bid", round(spot_floor + 4.0, 2)),
        ("mid_bid", round(spot_floor + 28.0, 2)),
        ("surge_bid", round(spot_floor + 56.0, 2)),
    ]
    e2_actions = [
        ("floor_bid", round(spot_floor + 4.0, 2)),
        ("mid_bid", round(spot_floor + 30.0, 2)),
        ("surge_bid", round(spot_floor + 58.0, 2)),
        ("lock_ondemand", 100.0),
    ]
    preempt_penalty = 10.0

    def epoch_payoffs(
        b0: float,
        b1: float,
        v0: float,
        v1: float,
        must_od0: bool,
        must_od1: bool,
        scarcity_surcharge: float,
    ) -> tuple[float, float]:
        # Handle explicit lock_ondemand (b == 100.0)
        if b0 >= 99.5 and b1 >= 99.5:
            return (v0 - 100.0, v1 - 100.0)
        if b0 >= 99.5:
            clear1 = max(spot_floor + scarcity_surcharge, b1 * 0.85)
            return (v0 - 100.0, v1 - clear1)
        if b1 >= 99.5:
            clear0 = max(spot_floor + scarcity_surcharge, b0 * 0.85)
            return (v0 - clear0, v1 - 100.0)

        # Both bid in spot auction
        clear_p = max(spot_floor + scarcity_surcharge, 0.5 * (b0 + b1))
        lose0 = (v0 - 100.0 - preempt_penalty) if must_od0 else (-preempt_penalty)
        lose1 = (v1 - 100.0 - preempt_penalty) if must_od1 else (-preempt_penalty)
        if b0 > b1 + 1e-9:
            return (v0 - clear_p, lose1)
        if b1 > b0 + 1e-9:
            return (lose0, v1 - clear_p)
        # Tie -> 50/50 allocation
        return (0.5 * (v0 - clear_p) + 0.5 * lose0, 0.5 * (v1 - clear_p) + 0.5 * lose1)

    builder = GameBuilder(
        name="cloud_spot_bidding_war",
        metadata={
            "category": "commercial_cloud_spot_auction",
            "provenance_source": src["source_id"],
            "manifest_sha256": m["manifest_sha256"],
            "azure_region": src["metrics"]["region"],
            "azure_paired_skus": src["metrics"]["paired_sku_count"],
            "azure_mean_spot_ratio": spot_ratio,
            "azure_mean_spot_discount_pct": src["metrics"]["mean_spot_discount_pct"],
            "calibrated_spot_floor": spot_floor,
            "player_0_role": "Compute Desk A",
            "player_1_role": "Compute Desk B",
        },
    )
    root = builder.reserve()
    chance_outcomes: list[tuple[float, int]] = []
    chance_labels: list[str] = []

    for t0_name, pr0, v0, od0 in desk_types:
        for t1_name, pr1, v1, od1 in desk_types:
            joint_pr = pr0 * pr1
            p0_e1_children: list[tuple[str, int]] = []
            for a0_lbl, b0_val in e1_bids:
                p1_e1_children: list[tuple[str, int]] = []
                for a1_lbl, b1_val in e1_bids:
                    u0_e1, u1_e1 = epoch_payoffs(b0_val, b1_val, v0, v1, od0, od1, scarcity_surcharge=0.0)
                    # Public clearing regime observed after Epoch 1
                    regime = "hot" if max(b0_val, b1_val) >= spot_floor + 50.0 else "calm"
                    surcharge = 14.0 if regime == "hot" else 0.0

                    # Epoch 2 simultaneous bids conditioned on own type, own E1 bid, and public regime
                    p0_e2_children: list[tuple[str, int]] = []
                    for c0_lbl, c0_val in e2_actions:
                        p1_e2_children: list[tuple[str, int]] = []
                        for c1_lbl, c1_val in e2_actions:
                            u0_e2, u1_e2 = epoch_payoffs(
                                c0_val, c1_val, v0, v1, od0, od1, scarcity_surcharge=surcharge
                            )
                            tid = builder.add_terminal(u0_e1 + u0_e2, u1_e1 + u1_e2)
                            p1_e2_children.append((c1_lbl, tid))
                        p1_e2_nid = builder.add_decision(
                            1,
                            f"D1:{t1_name}|{a1_lbl}|{regime}|E2",
                            p1_e2_children,
                        )
                        p0_e2_children.append((c0_lbl, p1_e2_nid))
                    p0_e2_nid = builder.add_decision(
                        0,
                        f"D0:{t0_name}|{a0_lbl}|{regime}|E2",
                        p0_e2_children,
                    )
                    p1_e1_children.append((a1_lbl, p0_e2_nid))
                p1_e1_nid = builder.add_decision(1, f"D1:{t1_name}|E1", p1_e1_children)
                p0_e1_children.append((a0_lbl, p1_e1_nid))
            p0_e1_nid = builder.add_decision(0, f"D0:{t0_name}|E1", p0_e1_children)
            chance_outcomes.append((joint_pr, p0_e1_nid))
            chance_labels.append(f"{t0_name}|{t1_name}")

    builder.add_chance(chance_outcomes, labels=chance_labels, node_id=root)
    return builder.compile(root_id=root)


def build_marketplace_take_rate_duel(manifest: dict[str, Any] | None = None) -> ExtensiveFormGame:
    """Compile 2-Period Two-Sided Marketplace Take-Rate & Subsidy War.

    Calibrated from SEC EDGAR XBRL (Uber CIK0001543151 & Etsy CIK0001370637):
    - Live empirical marketplace gross margin ratio = ~71.64% -> variable fulfillment/payment cost = ~28.36%.
    - Two competing platforms (Platform A vs Platform B) each draw private liquidity-moat type:
      * `deep_moat` (merchant switching resistance +3.5pp advantage)
      * `thin_moat` (commodity matching, high cross-side elasticity)
    - Period 1 (Simultaneous): Set take-rate (`subsidy_8`, `competitive_15`, `extract_24`).
      * Lower take-rate captures higher share of Period-1 GMV AND builds installed merchant liquidity into Period 2!
      * Both platforms observe the opponent's Period-1 take-rate before Period 2.
    - Period 2 (Simultaneous Retaliation / Harvest): Set Period-2 take-rate (`undercut_10`, `match_16`, `harvest_24`).
      * Total market GMV expands when average take-rate is lower (elastic demand) and shrinks under double extraction!
    """
    m = manifest if manifest is not None else _default_manifest()
    src = m["sources"]["marketplace_take_rate"]
    gm = float(src["metrics"]["mean_gross_margin_ratio"])
    # Payment + trust/safety variable cost per GMV unit (~4.5% of GMV -> ~28% of a 16% take rate)
    var_cost_gmv = round(0.16 * (1.0 - gm), 4)

    moat_types = [
        ("deep_moat", 0.45, 0.035),
        ("thin_moat", 0.55, 0.0),
    ]
    p1_rates = [("subsidy_8", 0.08), ("competitive_15", 0.15), ("extract_24", 0.24)]
    p2_rates = [("undercut_10", 0.10), ("match_16", 0.16), ("harvest_24", 0.24)]

    def period_profit(
        r0: float,
        r1: float,
        adv0: float,
        adv1: float,
        momentum0: float,
        base_gmv: float = 1000.0,
    ) -> tuple[float, float, float]:
        """Compute (profit_p0, profit_p1, next_momentum0) via logit cross-side network elasticity."""
        # Lower take-rate + deeper moat + installed momentum attracts GMV share
        score0 = -16.0 * r0 + 16.0 * adv0 + momentum0
        score1 = -16.0 * r1 + 16.0 * adv1 - momentum0
        diff = max(-8.0, min(8.0, score0 - score1))
        share0 = 1.0 / (1.0 + float(pow(2.718281828459045, -diff)))
        share1 = 1.0 - share0

        # Market size elasticity: high average take-rate depresses total transaction volume
        avg_r = 0.5 * (r0 + r1)
        gmv_total = base_gmv * max(0.65, 1.28 - 1.8 * avg_r)

        # Net margin per GMV unit = take_rate - variable fulfillment cost; subsidy_8 includes promo burn
        net0 = (r0 - var_cost_gmv) - (0.025 if r0 <= 0.09 else 0.0)
        net1 = (r1 - var_cost_gmv) - (0.025 if r1 <= 0.09 else 0.0)
        prof0 = gmv_total * share0 * net0
        prof1 = gmv_total * share1 * net1
        next_mom = 1.1 * (share0 - 0.5)
        return prof0, prof1, next_mom

    builder = GameBuilder(
        name="two_sided_marketplace_take_rate_duel",
        metadata={
            "category": "commercial_marketplace_pricing",
            "provenance_source": src["source_id"],
            "manifest_sha256": m["manifest_sha256"],
            "sec_mean_gross_margin": gm,
            "calibrated_var_cost_pct_gmv": var_cost_gmv,
            "player_0_role": "Platform A",
            "player_1_role": "Platform B",
        },
    )
    root = builder.reserve()
    chance_outcomes: list[tuple[float, int]] = []
    chance_labels: list[str] = []

    for m0_name, pr0, adv0 in moat_types:
        for m1_name, pr1, adv1 in moat_types:
            joint_pr = pr0 * pr1
            p0_r1_children: list[tuple[str, int]] = []
            for a0_lbl, r0_1 in p1_rates:
                p1_r1_children: list[tuple[str, int]] = []
                for a1_lbl, r1_1 in p1_rates:
                    prof0_1, prof1_1, mom = period_profit(r0_1, r1_1, adv0, adv1, momentum0=0.0)
                    # Period 2: Both platforms observe both P1 rates (a0_lbl, a1_lbl)
                    p0_r2_children: list[tuple[str, int]] = []
                    for b0_lbl, r0_2 in p2_rates:
                        p1_r2_children: list[tuple[str, int]] = []
                        for b1_lbl, r1_2 in p2_rates:
                            prof0_2, prof1_2, _ = period_profit(
                                r0_2, r1_2, adv0, adv1, momentum0=mom, base_gmv=1150.0
                            )
                            tid = builder.add_terminal(prof0_1 + prof0_2, prof1_1 + prof1_2)
                            p1_r2_children.append((b1_lbl, tid))
                        p1_r2_nid = builder.add_decision(
                            1,
                            f"M1:{m1_name}|{a0_lbl}_{a1_lbl}|P2",
                            p1_r2_children,
                        )
                        p0_r2_children.append((b0_lbl, p1_r2_nid))
                    p0_r2_nid = builder.add_decision(
                        0,
                        f"M0:{m0_name}|{a0_lbl}_{a1_lbl}|P2",
                        p0_r2_children,
                    )
                    p1_r1_children.append((a1_lbl, p0_r2_nid))
                p1_r1_nid = builder.add_decision(1, f"M1:{m1_name}|P1", p1_r1_children)
                p0_r1_children.append((a0_lbl, p1_r1_nid))
            p0_r1_nid = builder.add_decision(0, f"M0:{m0_name}|P1", p0_r1_children)
            chance_outcomes.append((joint_pr, p0_r1_nid))
            chance_labels.append(f"{m0_name}|{m1_name}")

    builder.add_chance(chance_outcomes, labels=chance_labels, node_id=root)
    return builder.compile(root_id=root)
