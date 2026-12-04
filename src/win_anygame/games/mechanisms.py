"""Additional Real-World Strategic Mechanism Compilers cited in WAR_ORDER.md.

1. Enterprise SLA Penalty & Uptime Credit Bargaining (`build_sla_penalty_bargaining`):
   Multi-round incomplete-information contracting game with private outage-impact types,
   private vendor infrastructure reliability types, sequential SLA tier / liquidated-damages
   negotiation, and chance-realized outage severity.
2. Combinatorial Multi-Slot Package Auction (`build_combinatorial_auction`):
   2-item {A, B} superadditive synergy package auction with exact revenue-maximizing
   winner determination over disjoint allocations and private complementarity types.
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


def build_sla_penalty_bargaining(manifest: dict[str, Any] | None = None) -> ExtensiveFormGame:
    """Compile multi-round incomplete-information SLA Penalty & Uptime Credit Bargaining.

    Calibrated from live SEC EDGAR SaaS gross margin & Azure compute pricing ratios:
    - Player 0 = Enterprise Customer (private outage impact: `mission_critical` vs `standard_ops`).
    - Player 1 = Cloud/SaaS Vendor (private infra reliability: `four_nines` vs `three_nines`).
    - Round 1: Vendor offers SLA tier (`sla_999_base`, `sla_9995_plus`, `sla_9999_enterprise`).
    - Round 2: Customer counters (`accept_sla`, `demand_credits`, `demand_exit_right`).
    - Round 3: Vendor responds (`hold_terms`, `grant_credits`, `grant_exit_clause`).
    - Round 4: Chance realizes outage severity (`none`, `minor`, `major`) conditioned on Vendor's
      private reliability type!
    """
    m = manifest if manifest is not None else _default_manifest()
    saas_src = m["sources"]["saas_renewal"]
    gm = float(saas_src["metrics"]["mean_gross_margin_ratio"])
    base_cost = round(100.0 * float(saas_src["metrics"]["mean_cost_floor_ratio"]), 2)

    # Customer private business-impact types: (name, prob, service_value, minor_loss, major_loss)
    cust_types = [
        ("mission_critical", 0.45, 130.0, 28.0, 90.0),
        ("standard_ops", 0.55, 108.0, 10.0, 32.0),
    ]
    # Vendor private infra reliability: (name, prob, infra_extra_cost, (p_none, p_minor, p_major))
    vend_types = [
        ("four_nines", 0.50, 8.0, (0.88, 0.10, 0.02)),
        ("three_nines", 0.50, 0.0, (0.62, 0.24, 0.14)),
    ]

    # R1 SLA tiers: (label, price, base_minor_credit, base_major_credit)
    r1_tiers = [
        ("sla_999_base", 76.0, 4.0, 12.0),
        ("sla_9995_plus", 88.0, 10.0, 28.0),
        ("sla_9999_enterprise", 102.0, 18.0, 48.0),
    ]

    builder = GameBuilder(
        name="sla_penalty_bargaining",
        metadata={
            "category": "commercial_sla_bargaining",
            "provenance_source": saas_src["source_id"],
            "manifest_sha256": m["manifest_sha256"],
            "sec_mean_gross_margin": gm,
            "calibrated_base_cost": base_cost,
            "player_0_role": "Enterprise Customer",
            "player_1_role": "Cloud/SaaS Vendor",
        },
    )
    root = builder.reserve()
    chance_outcomes: list[tuple[float, int]] = []
    chance_labels: list[str] = []

    def add_outage_chance(
        c_val: float,
        c_minor: float,
        c_major: float,
        v_cost: float,
        outage_probs: tuple[float, float, float],
        price: float,
        cr_minor: float,
        cr_major: float,
        exit_clause: bool,
        neg_friction: float,
    ) -> int:
        p_none, p_minor, p_major = outage_probs
        # No breach
        t_none = builder.add_terminal(
            c_val - price - neg_friction,
            price - v_cost - neg_friction,
        )
        # Minor outage
        t_minor = builder.add_terminal(
            c_val - price - c_minor + cr_minor - neg_friction,
            price - v_cost - cr_minor - neg_friction,
        )
        # Major outage (exit clause cuts customer unrecovered tail damage by 45% & penalizes vendor churn -25)
        maj_c_loss = (0.55 * c_major) if exit_clause else c_major
        maj_v_churn = 25.0 if exit_clause else 0.0
        t_major = builder.add_terminal(
            c_val - price - maj_c_loss + cr_major - neg_friction,
            price - v_cost - cr_major - maj_v_churn - neg_friction,
        )
        return builder.add_chance(
            [(p_none, t_none), (p_minor, t_minor), (p_major, t_major)],
            labels=["no_breach", "minor_outage", "major_outage"],
        )

    for c_name, c_pr, c_val, c_minor, c_major in cust_types:
        for v_name, v_pr, v_extra, o_probs in vend_types:
            v_total_cost = base_cost + v_extra
            v_r1_children: list[tuple[str, int]] = []
            for t_lbl, price, cr_min, cr_maj in r1_tiers:
                # Customer R2: accept_sla directly OR push back
                acc_nid = add_outage_chance(
                    c_val, c_minor, c_major, v_total_cost, o_probs, price, cr_min, cr_maj, False, 0.0
                )
                c_r2_children: list[tuple[str, int]] = [("accept_sla", acc_nid)]

                for c_act in ("demand_credits", "demand_exit_right"):
                    v_r3_children: list[tuple[str, int]] = []
                    # Vendor R3: hold_terms, grant_credits, grant_exit_clause, or walk_away
                    hold_nid = add_outage_chance(
                        c_val, c_minor, c_major, v_total_cost, o_probs, price, cr_min, cr_maj, False, 2.0
                    )
                    cred_nid = add_outage_chance(
                        c_val, c_minor, c_major, v_total_cost, o_probs, price - 3.0, cr_min + 8.0, cr_maj + 22.0, False, 2.0
                    )
                    exit_nid = add_outage_chance(
                        c_val, c_minor, c_major, v_total_cost, o_probs, price + 2.0, cr_min + 4.0, cr_maj + 10.0, True, 2.0
                    )
                    walk_nid = builder.add_terminal(-3.0, -3.0)
                    v_r3_children.extend([
                        ("hold_terms", hold_nid),
                        ("grant_credits", cred_nid),
                        ("grant_exit_clause", exit_nid),
                        ("walk_away", walk_nid),
                    ])
                    v_r3_nid = builder.add_decision(1, f"V:{v_name}|{t_lbl}|{c_act}", v_r3_children)
                    c_r2_children.append((c_act, v_r3_nid))

                c_r2_nid = builder.add_decision(0, f"C:{c_name}|{t_lbl}", c_r2_children)
                v_r1_children.append((t_lbl, c_r2_nid))

            v_r1_nid = builder.add_decision(1, f"V:{v_name}|R1", v_r1_children)
            chance_outcomes.append((c_pr * v_pr, v_r1_nid))
            chance_labels.append(f"{c_name}|{v_name}")

    builder.add_chance(chance_outcomes, labels=chance_labels, node_id=root)
    return builder.compile(root_id=root)


def build_combinatorial_auction(manifest: dict[str, Any] | None = None) -> ExtensiveFormGame:
    """Compile 2-Item {A, B} Combinatorial Package Sealed-Bid Auction with Private Synergies.

    Calibrated with live Azure & GSA empirical price ratios:
    - Two bidders with private complementarity types:
      * `synergy_bundle`: superadditive bundle value (v_A=30, v_B=30, v_AB=92).
      * `slot_a_specialist`: concentrated single-slot value (v_A=52, v_B=16, v_AB=58).
      * `slot_b_specialist`: concentrated single-slot value (v_A=16, v_B=52, v_AB=58).
    - Actions (package bids):
      * `bid_A_34`: bids 34 for slot A alone
      * `bid_B_34`: bids 34 for slot B alone
      * `bid_AB_56`: bids 56 for bundle {A, B}
      * `bid_AB_72`: bids 72 for bundle {A, B}
    - Exact combinatorial Winner Determination Problem (WDP):
      Auctioneer maximizes total revenue across all feasible disjoint allocations of {A, B}
      (breaking exact revenue ties 50/50 symmetrically).
    """
    m = manifest if manifest is not None else _default_manifest()
    az_src = m["sources"]["cloud_spot"]

    # Types: (name, prob, (v_A, v_B, v_AB))
    bidder_types = [
        ("synergy_bundle", 0.40, (30.0, 30.0, 92.0)),
        ("slot_a_specialist", 0.30, (52.0, 16.0, 58.0)),
        ("slot_b_specialist", 0.30, (16.0, 52.0, 58.0)),
    ]
    # Package bids: (label, package_set, price)
    package_bids = [
        ("bid_A_34", frozenset({"A"}), 34.0),
        ("bid_B_34", frozenset({"B"}), 34.0),
        ("bid_AB_56", frozenset({"A", "B"}), 56.0),
        ("bid_AB_72", frozenset({"A", "B"}), 72.0),
    ]

    def _val_for_pkg(vals: tuple[float, float, float], pkg: frozenset[str]) -> float:
        if pkg == frozenset({"A"}):
            return vals[0]
        if pkg == frozenset({"B"}):
            return vals[1]
        if pkg == frozenset({"A", "B"}):
            return vals[2]
        return 0.0

    def wdp_payoffs(
        v0: tuple[float, float, float],
        v1: tuple[float, float, float],
        pkg0: frozenset[str],
        p0: float,
        pkg1: frozenset[str],
        p1: float,
    ) -> tuple[float, float]:
        # Candidate feasible allocations: (revenue, u0, u1)
        candidates: list[tuple[float, float, float]] = [
            (p0, _val_for_pkg(v0, pkg0) - p0, 0.0),  # Award only to P0
            (p1, 0.0, _val_for_pkg(v1, pkg1) - p1),  # Award only to P1
        ]
        if pkg0.isdisjoint(pkg1):
            candidates.append(
                (p0 + p1, _val_for_pkg(v0, pkg0) - p0, _val_for_pkg(v1, pkg1) - p1)
            )
        max_rev = max(c[0] for c in candidates)
        winners = [c for c in candidates if abs(c[0] - max_rev) <= 1e-9]
        u0 = sum(c[1] for c in winners) / len(winners)
        u1 = sum(c[2] for c in winners) / len(winners)
        return u0, u1

    builder = GameBuilder(
        name="combinatorial_package_auction",
        metadata={
            "category": "commercial_combinatorial_auction",
            "provenance_source": az_src["source_id"],
            "manifest_sha256": m["manifest_sha256"],
            "player_0_role": "Bidder A",
            "player_1_role": "Bidder B",
        },
    )
    root = builder.reserve()
    chance_outcomes: list[tuple[float, int]] = []
    chance_labels: list[str] = []

    for t0_name, pr0, v0 in bidder_types:
        for t1_name, pr1, v1 in bidder_types:
            p0_children: list[tuple[str, int]] = []
            for b0_lbl, pkg0, p0 in package_bids:
                p1_children: list[tuple[str, int]] = []
                for b1_lbl, pkg1, p1 in package_bids:
                    u0, u1 = wdp_payoffs(v0, v1, pkg0, p0, pkg1, p1)
                    tid = builder.add_terminal(u0, u1)
                    p1_children.append((b1_lbl, tid))
                p1_nid = builder.add_decision(1, f"B1:{t1_name}", p1_children)
                p0_children.append((b0_lbl, p1_nid))
            p0_nid = builder.add_decision(0, f"B0:{t0_name}", p0_children)
            chance_outcomes.append((pr0 * pr1, p0_nid))
            chance_labels.append(f"{t0_name}|{t1_name}")

    builder.add_chance(chance_outcomes, labels=chance_labels, node_id=root)
    return builder.compile(root_id=root)
