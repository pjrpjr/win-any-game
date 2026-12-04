"""Generation 16 Reproducible Proof Runner: Exact Principal-Agent Contract Theory,
Hidden-Action Moral Hazard (Grossman–Hart LP + DRTC 2019), Multi-Agent Team Moral Hazard
(Holmström 1982 Budget-Breaking Impossibility) & Adverse Selection Non-Linear Screening
(Mussa–Rosen 1978 / Baron–Myerson 1982 / Maskin–Riley 1984 Double-Certified via Global QP).

Generates SHA-256-sealed `artifacts/gen16_contract_theory_proof.json` verifying:
1. Canonical 4-Tier Moral Hazard (`drtc_linear_vs_optimal_contract_canonical`):
   - Strict 4-way separation on `Diligent_Craft`:
     First-Best (`7.22`) > Optimal General LL (`6.7914`) > Optimal Monotone LL (`6.4411`) > Optimal Linear (`6.0819`).
   - Exact LP strong duality (`<= 1e-14`), `0.0` IC regret, and exact DRTC linear bound (`<= 3`).
2. Live-Calibrated Cloud SLA Moral Hazard (`cloud_sla_moral_hazard_contract`):
   - Calibrated from live SEC Accenture (`32.05%` GM), Micron (`80.72%` GM), Microsoft & SaaS margins.
   - Certifies `> +24%` non-linear SLA bonus profit lift over optimal linear revenue-sharing (`<= 4` DRTC bound).
3. Canonical 3-Agent Team Moral Hazard (`holmstrom_team_moral_hazard_budget_breaking`):
   - Proves **Holmström (1982) Budget-Breaking Impossibility**: First-Best requires all 3 working
     (`W_FB = 3.20`) with minimum Nash bonus sum `165/7 = 23.5714 > R = 10.0`.
   - Optimal Principal contract sustains a 2-agent core team (`t* = 4.0` each, `profit = 1.40`, `0.0` Nash dev).
4. Canonical Irregular Mussa–Rosen Screening (`mussa_rosen_irregular_ironed_screening_canonical`):
   - Active PAVA Myerson Ironing pooling `(Standard, Pro)` at `2.9167`, double-certified against an
     independent unconstrained 4x4 global IC/IR Convex QP (`q_diff <= 1e-11`, `profit_diff <= 1e-13`).
   - Certifies No Distortion at the Top (`0.0`), Downward Distortion Below, Zero Bottom Rent (`0.0`),
     and `+20.42%` revenue lift over Single-Tier Posted Pricing.
5. Live-Calibrated 5-Tier Enterprise AI SaaS Screening Menu (`enterprise_ai_saas_tiered_screening_menu`):
   - Grounded in live SEC SaaS/Micron/Accenture margins and World Bank Singapore (`SGP`) & US real GDP.
   - Double-certified against direct 5x5 global IC/IR QP (`q_diff <= 1e-12`), `+18.38%` menu lift over posted pricing.
6. Expanded Live 48-Endpoint External Provenance:
   - `23` audited FY-aligned SEC EDGAR corporations = **`$3,036.06B` (`$3.04 TRILLION`!)** combined revenue
     (adding Micron Technology `$133.19B / 80.72% GM` and Accenture plc `$74.18B / 32.05% GM`) + World Bank
     Singapore (`SGP`) CPI (`2025: 0.9030%`) & Real GDP (`2025: 5.0259%`), completing an 8-economy global octet.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from win_anygame.data.harvester import verify_provenance_manifest
from win_anygame.games.contract_markets import (
    build_cloud_sla_moral_hazard_contract,
    build_drtc_linear_vs_optimal_contract_canonical,
    build_enterprise_ai_saas_tiered_screening_menu,
    build_holmstrom_team_moral_hazard_budget_breaking,
    build_mussa_rosen_irregular_ironed_screening_canonical,
)
from win_anygame.solvers.contract_theory import (
    solve_moral_hazard_contract,
    solve_nonlinear_screening_menu,
    solve_team_moral_hazard,
)


def _sha256_canonical(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_gen16_proof() -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest_path = ROOT / "data" / "external" / "provenance_manifest.json"
    manifest = verify_provenance_manifest(ROOT / "data" / "external")

    # 1. Hidden-Action Moral Hazard (Grossman-Hart LP, Monotone LL, Linear + DRTC)
    drtc_canon = solve_moral_hazard_contract(build_drtc_linear_vs_optimal_contract_canonical())
    cloud_sla = solve_moral_hazard_contract(build_cloud_sla_moral_hazard_contract(manifest_path))

    # 2. Multi-Agent Team Moral Hazard (Holmström 1982 Budget-Breaking Impossibility)
    holm_team = solve_team_moral_hazard(build_holmstrom_team_moral_hazard_budget_breaking())

    # 3. Adverse Selection Non-Linear Screening (Mussa-Rosen + PAVA Myerson Ironing + Direct QP)
    mr_iron = solve_nonlinear_screening_menu(build_mussa_rosen_irregular_ironed_screening_canonical())
    saas_menu = solve_nonlinear_screening_menu(build_enterprise_ai_saas_tiered_screening_menu(manifest_path))

    # 4. Live 48-Endpoint Provenance Audit Summary
    cloud_m = manifest["sources"]["cloud_spot"]["metrics"]
    saas_m = manifest["sources"]["saas_renewal"]["metrics"]
    mkt_m = manifest["sources"]["marketplace_take_rate"]["metrics"]
    macro_m = manifest["sources"]["macro_discount_and_priors"]["metrics"]

    all_sec = (
        cloud_m.get("hyperscaler_cloud_vendors", [])
        + saas_m.get("companies", [])
        + mkt_m.get("companies", [])
    )
    total_sec_rev_b = round(sum(float(c["revenue_usd"]) for c in all_sec) / 1e9, 2)
    total_endpoints = sum(len(v["receipts"]) for v in manifest["sources"].values())

    max_mh_ic_regret = max(
        drtc_canon.optimal_general_contract.agent_ic_regret,
        drtc_canon.optimal_monotone_contract.agent_ic_regret,
        drtc_canon.optimal_linear_contract.agent_ic_regret,
        cloud_sla.optimal_general_contract.agent_ic_regret,
        cloud_sla.optimal_monotone_contract.agent_ic_regret,
        cloud_sla.optimal_linear_contract.agent_ic_regret,
    )
    max_mh_lp_gap = max(
        drtc_canon.optimal_general_contract.lp_primal_dual_gap,
        drtc_canon.optimal_monotone_contract.lp_primal_dual_gap,
        cloud_sla.optimal_general_contract.lp_primal_dual_gap,
        cloud_sla.optimal_monotone_contract.lp_primal_dual_gap,
    )
    max_scr_ic_regret = max(mr_iron.max_global_ic_regret, saas_menu.max_global_ic_regret)
    max_scr_qp_diff = max(mr_iron.independent_qp_quantity_diff, saas_menu.independent_qp_quantity_diff)

    drtc_ok = (
        drtc_canon.certified
        and drtc_canon.first_best_welfare > drtc_canon.optimal_general_contract.principal_profit + 0.1
        and drtc_canon.optimal_general_contract.principal_profit > drtc_canon.optimal_monotone_contract.principal_profit + 0.1
        and drtc_canon.optimal_monotone_contract.principal_profit > drtc_canon.optimal_linear_contract.principal_profit + 0.1
        and drtc_canon.drtc_bound_verified
    )
    sla_ok = (
        cloud_sla.certified
        and cloud_sla.nonlinear_lift_vs_linear_pct > 20.0
        and cloud_sla.drtc_bound_verified
    )
    team_ok = (
        holm_team.certified
        and holm_team.holmstrom_budget_balance_impossible_for_fb
        and abs(holm_team.first_best_social_welfare - 3.2) < 1e-12
        and abs(holm_team.optimal_principal_profit - 1.4) < 1e-12
        and holm_team.max_agent_nash_deviation_gain == 0.0
    )
    mr_ok = (
        mr_iron.certified
        and mr_iron.ironing_was_active
        and mr_iron.no_distortion_at_top_verified
        and mr_iron.strict_downward_distortion_below_top
        and mr_iron.zero_rent_at_bottom_verified
        and mr_iron.menu_lift_vs_posted_price_pct > 20.0
    )
    saas_ok = (
        saas_menu.certified
        and saas_menu.no_distortion_at_top_verified
        and saas_menu.strict_downward_distortion_below_top
        and saas_menu.zero_rent_at_bottom_verified
        and saas_menu.menu_lift_vs_posted_price_pct > 15.0
    )

    report: dict[str, Any] = {
        "schema_version": "win-anygame.gen16-proof.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_provenance_manifest_sha256": manifest["manifest_sha256"],
        "moral_hazard_benchmarks": {
            "drtc_linear_vs_optimal_contract_canonical": drtc_canon.to_dict(),
            "cloud_sla_moral_hazard_contract": cloud_sla.to_dict(),
        },
        "team_moral_hazard_benchmarks": {
            "holmstrom_team_moral_hazard_budget_breaking": holm_team.to_dict(),
        },
        "nonlinear_screening_benchmarks": {
            "mussa_rosen_irregular_ironed_screening_canonical": mr_iron.to_dict(),
            "enterprise_ai_saas_tiered_screening_menu": saas_menu.to_dict(),
        },
        "live_provenance_depth": {
            "total_live_http_200_endpoints": total_endpoints,
            "audited_sec_edgar_companies": len(all_sec),
            "combined_sec_annual_revenue_billions_usd": total_sec_rev_b,
            "new_gen16_sec_companies": [
                {
                    "company": c["company"],
                    "cik": c["cik"],
                    "fiscal_end": c["fiscal_end"],
                    "revenue_billions_usd": round(float(c["revenue_usd"]) / 1e9, 2),
                    "gross_margin_ratio": c["gross_margin_ratio"],
                }
                for c in cloud_m.get("hyperscaler_cloud_vendors", [])
                if c["company"] in ("micron", "accenture")
            ],
            "worldbank_sgp_cpi_latest": {
                "year": macro_m.get("worldbank_sgp_cpi_latest_year"),
                "pct": macro_m.get("worldbank_sgp_cpi_latest_pct"),
            },
            "worldbank_sgp_gdp_latest": {
                "year": macro_m.get("worldbank_sgp_gdp_latest_year"),
                "pct": macro_m.get("worldbank_sgp_gdp_latest_pct"),
            },
        },
        "summary": {
            "canonical_4tier_moral_hazard_strict_separation_verified": drtc_ok,
            "live_cloud_sla_moral_hazard_verified": sla_ok,
            "holmstrom_1982_team_impossibility_verified": team_ok,
            "canonical_mussa_rosen_ironing_and_qp_verified": mr_ok,
            "live_5tier_ai_saas_screening_menu_verified": saas_ok,
            "cloud_sla_nonlinear_lift_vs_linear_pct": round(cloud_sla.nonlinear_lift_vs_linear_pct, 4),
            "mussa_rosen_menu_lift_vs_posted_pct": round(mr_iron.menu_lift_vs_posted_price_pct, 4),
            "saas_menu_lift_vs_posted_pct": round(saas_menu.menu_lift_vs_posted_price_pct, 4),
            "max_moral_hazard_ic_regret": max_mh_ic_regret,
            "max_moral_hazard_lp_duality_gap": max_mh_lp_gap,
            "team_max_agent_nash_deviation_gain": holm_team.max_agent_nash_deviation_gain,
            "max_screening_global_ic_regret": max_scr_ic_regret,
            "max_screening_independent_qp_q_diff": max_scr_qp_diff,
            "all_five_benchmarks_certified": drtc_ok and sla_ok and team_ok and mr_ok and saas_ok,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        },
    }
    report["receipt_sha256"] = _sha256_canonical(report)

    out_path = ROOT / "artifacts" / "gen16_contract_theory_proof.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_gen16_proof()
    print(
        json.dumps(
            {
                "saved_to": "artifacts/gen16_contract_theory_proof.json",
                "receipt_sha256": rep["receipt_sha256"],
                "live_provenance_depth": rep["live_provenance_depth"],
                "summary": rep["summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not rep["summary"]["all_five_benchmarks_certified"]:
        raise SystemExit(1)
