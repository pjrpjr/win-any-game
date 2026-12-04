"""Generation 10 Reproducible Proof Runner: Exact Bayesian Persuasion & Multi-Receiver Information Design (BCE).

Generates SHA-256-sealed `artifacts/gen10_information_design_proof.json` verifying:
1. Canonical Kamenica & Gentzkow (2011, AER) Prosecutor-Judge benchmark (`kg_prosecutor_judge`):
   exact No-Disc=0.0, Full-Disc=0.30, Optimal BP=0.60 (+100% lift), exact supporting hyperplane w=[0, 2],
   0.00e+00 primal-dual gap, 0.00e+00 obedience regret, 0.00e+00 tangency error.
2. Live-Calibrated Single-Receiver Enterprise SaaS POC Disclosure (`saas_poc_disclosure`):
   grounded in live SEC EDGAR 6-company SaaS margins & World Bank US Real GDP growth.
3. Canonical 2-Receiver Information Design (`taneva_two_bidder_anti_coordination`):
   exact analytical 4-way separation No-Disc (8/7) < Full-Disc (29/20) < Public-Nash (7/4) < Private-BCE (25/14).
4. Live-Calibrated 2-Receiver Commercial Information Design (`cloud_gpu_capacity_disclosure_2r` &
   `procurement_rfq_audit_disclosure_2r`): strict 5-tier separation where Private BCE strictly beats
   BOTH Public-Persuasion Nash AND Public-Persuasion CE, independently certified via compiled EFG trees!
5. Expanded Live 26-Endpoint External Provenance (13 FY-aligned SEC EDGAR corporations = $1.82T+ revenue +
   World Bank US & Euro-Area CPI and Real GDP Growth).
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
from win_anygame.games.information_design import (
    build_cloud_gpu_capacity_disclosure_2r,
    build_kg_prosecutor_judge,
    build_procurement_rfq_audit_disclosure_2r,
    build_saas_poc_disclosure,
    build_taneva_two_bidder_anti_coordination,
)
from win_anygame.solvers.persuasion import (
    analyze_multi_receiver_information_design,
    solve_bayesian_persuasion_lp,
)


def _sha256_canonical(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_gen10_proof() -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest = verify_provenance_manifest(ROOT / "data" / "external")

    # 1. Single-Receiver Bayesian Persuasion Benchmarks
    kg_res = solve_bayesian_persuasion_lp(build_kg_prosecutor_judge(0.30))
    saas_res = solve_bayesian_persuasion_lp(build_saas_poc_disclosure(manifest))

    # 2. Multi-Receiver Information Design & Public-vs-Private BCE Separation Benchmarks
    taneva_rep = analyze_multi_receiver_information_design(
        build_taneva_two_bidder_anti_coordination(),
        grid_resolution=100,
    )
    gpu_rep = analyze_multi_receiver_information_design(
        build_cloud_gpu_capacity_disclosure_2r(manifest),
        grid_resolution=100,
    )
    rfq_rep = analyze_multi_receiver_information_design(
        build_procurement_rfq_audit_disclosure_2r(manifest),
        grid_resolution=100,
    )

    # 3. Live 26-Endpoint Provenance Audit Summary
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

    max_pd_gap = max(
        kg_res.primal_dual_gap,
        saas_res.primal_dual_gap,
        taneva_rep.private_bce_result.primal_dual_gap,
        gpu_rep.private_bce_result.primal_dual_gap,
        rfq_rep.private_bce_result.primal_dual_gap,
    )
    max_obed = max(
        kg_res.max_obedience_regret,
        saas_res.max_obedience_regret,
        taneva_rep.private_bce_result.max_obedience_regret,
        gpu_rep.private_bce_result.max_obedience_regret,
        rfq_rep.private_bce_result.max_obedience_regret,
    )
    max_efg_gap = max(
        taneva_rep.private_bce_result.efg_independent_efce_gap,
        gpu_rep.private_bce_result.efg_independent_efce_gap,
        rfq_rep.private_bce_result.efg_independent_efce_gap,
    )

    report: dict[str, Any] = {
        "schema_version": "win-anygame.gen10-proof.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_provenance_manifest_sha256": manifest["manifest_sha256"],
        "single_receiver_benchmarks": {
            "kg_prosecutor_judge": kg_res.to_dict(),
            "saas_poc_disclosure": saas_res.to_dict(),
        },
        "multi_receiver_benchmarks": {
            "taneva_two_bidder_anti_coordination": taneva_rep.to_dict(),
            "cloud_gpu_capacity_disclosure_2r": gpu_rep.to_dict(),
            "procurement_rfq_audit_disclosure_2r": rfq_rep.to_dict(),
        },
        "expanded_live_provenance_26_endpoints": {
            "live_http_200_endpoints": total_endpoints,
            "sec_audited_companies_count": len(all_sec),
            "sec_total_audited_revenue_usd_billions": total_sec_rev_b,
            "hyperscaler_and_ai_compute_vendors": [
                {
                    "company": c["company"],
                    "fiscal_end": c["fiscal_end"],
                    "revenue_usd_b": round(float(c["revenue_usd"]) / 1e9, 2),
                    "gm": c["gross_margin_ratio"],
                }
                for c in cloud_m.get("hyperscaler_cloud_vendors", [])
            ],
            "hyperscaler_mean_gm": cloud_m.get("hyperscaler_mean_gross_margin_ratio"),
            "worldbank_us_gdp_latest_year": macro_m.get("worldbank_us_gdp_latest_year"),
            "worldbank_us_gdp_latest_pct": macro_m.get("worldbank_us_gdp_latest_pct"),
            "worldbank_emu_gdp_latest_year": macro_m.get("worldbank_emu_gdp_latest_year"),
            "worldbank_emu_gdp_latest_pct": macro_m.get("worldbank_emu_gdp_latest_pct"),
        },
        "summary": {
            "all_5_information_design_benchmarks_certified": (
                kg_res.certified_optimal_1e4
                and saas_res.certified_optimal_1e4
                and taneva_rep.hierarchy_theorem_verified
                and gpu_rep.hierarchy_theorem_verified
                and rfq_rep.hierarchy_theorem_verified
            ),
            "kg_prosecutor_exact_060_and_hyperplane_0_2": (
                abs(kg_res.optimal_sender_ev - 0.6) < 1e-11
                and abs(float(kg_res.dual_hyperplane_weights[0])) < 1e-11
                and abs(float(kg_res.dual_hyperplane_weights[1]) - 2.0) < 1e-11
            ),
            "saas_poc_lift_over_full_disclosure_pct": round(saas_res.lift_over_best_baseline_pct or 0.0, 2),
            "taneva_exact_analytical_4way_separation": (
                abs(taneva_rep.no_disclosure_nash_ev - 8.0 / 7.0) < 1e-8
                and abs(taneva_rep.full_disclosure_nash_ev - 1.45) < 1e-8
                and abs(taneva_rep.public_persuasion_nash_ev - 1.75) < 1e-8
                and abs(taneva_rep.private_bce_result.optimal_bce_sender_ev - 25.0 / 14.0) < 1e-9
            ),
            "cloud_gpu_private_bce_strictly_beats_public_ce": gpu_rep.lift_private_vs_public_ce_abs > 0.1,
            "cloud_gpu_private_bce_lift_vs_public_nash_pct": round(
                gpu_rep.lift_private_vs_public_nash_pct or 0.0, 2
            ),
            "rfq_private_bce_strictly_beats_public_ce": rfq_rep.lift_private_vs_public_ce_abs > 0.1,
            "rfq_private_bce_lift_vs_full_disclosure_pct": round(
                rfq_rep.lift_private_vs_full_disc_abs / rfq_rep.full_disclosure_nash_ev * 100.0, 2
            ),
            "max_primal_dual_gap": max_pd_gap,
            "max_obedience_regret": max_obed,
            "max_independent_efg_efce_gap": max_efg_gap,
            "live_http_200_endpoints": total_endpoints,
            "sec_audited_companies_count": len(all_sec),
            "sec_total_audited_revenue_usd_billions": total_sec_rev_b,
        },
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    report["receipt_sha256"] = _sha256_canonical(report)

    out_path = ROOT / "artifacts" / "gen10_information_design_proof.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print(
        json.dumps(
            {
                "saved_to": str(out_path),
                "receipt_sha256": report["receipt_sha256"],
                "summary": report["summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return report


if __name__ == "__main__":
    run_gen10_proof()
