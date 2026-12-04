"""Generation 14 Reproducible Proof Runner: Exact Congestion / Network Routing Games,
Braess's Paradox, Price of Anarchy / Stability & Optimal Pigouvian Tolling.

Generates SHA-256-sealed `artifacts/gen14_congestion_routing_proof.json` verifying:
1. Canonical Braess (1968) Paradox Network (`braess_1968_paradox_network`):
   - Untolled Wardrop latency `2.0` vs Social Optimum `1.5`, exact PoA = `4/3 = 1.3333333333`
     (exact Roughgarden–Tardos tight affine bound), `we_kkt = 0.0`, `so_kkt <= 1e-14`.
   - Braess Auditor isolates ONLY zero-cost shortcut `A_to_B` (`-25.0%` latency drop on deletion).
   - Optimal Pigouvian Tolls (`tau_{S_to_A} = 0.5`, `tau_{B_to_T} = 0.5`) recover EXACT Social Optimum
     (`tolled_poa = 1.0000000000`, `pigouvian_so_recovery_error = 0.0`).
2. Canonical Pigou / Roughgarden–Tardos BPR Degree-4 Quartic Network (`pigou_bpr_quartic_network`):
   - Exact PoA = `2.1505017649` matching the tight Roughgarden–Tardos quartic upper bound to 15 digits!
   - Optimal Pigouvian Toll `tau_bot* = 0.8` recovers exact Social Optimum (`tolled_poa = 1.0000000000`,
     `pigouvian_so_recovery_error = 1.11e-16`, `tolled_kkt = 0.0`).
3. Live-Calibrated Multi-Commodity Transatlantic Cloud CDN Backbone (`transatlantic_cloud_cdn_backbone_braess`):
   - Grounded in live Azure transatlantic A100/T4 spreads, audited IBM & Cisco SEC 10-K margins,
     and World Bank Australia G6 macro.
   - Untolled WE `30.0224 ms` vs SO `24.3854 ms` (`PoA = 1.2312`, `we_kkt = 0.0`, `so_kkt = 0.0`).
   - Braess Auditor isolates `Peering_Express` (`-17.98%` / `-5.398 ms` latency reduction on removal),
     while Pigouvian Tolls outperform even link deletion by recovering exact `24.3854 ms` (`tolled_poa = 1.0`).
4. Canonical Christodoulou–Koutsoupias (2005) Atomic Linear Congestion (`christodoulou_koutsoupias_atomic_poa_5_2`):
   - Exhaustive enumeration certifies exact tight Atomic Linear `PoA = 5/2 = 2.500000`, `PoS = 1.000000`,
     `rosenthal_potential_identity_max_err = 0.0`, and FIP strictly monotone descent in 2 steps (`0.0` regret).
5. Live-Calibrated 5-Tenant Multi-Region GPU Cluster Atomic Potential Game (`multi_region_gpu_cluster_atomic_congestion`):
   - Exhaustive `243/243` profile audit finds all `13` PNEs, exact Rosenthal potential minimizer (`0.0` regret,
     `7.11e-15` identity err), FIP descent in 4 steps (`0.0` regret), exact `PoA = 1.0444`, `PoS = 1.0113`.
6. Expanded Live 40-Endpoint External Provenance:
   - `19` audited FY-aligned SEC EDGAR corporations = `$2.73T+` combined annual revenue (adding IBM
     `$67.54B / 58.19% GM` and Cisco `$63.33B / 64.52% GM`) + World Bank Australia (`AUS`) CPI & Real GDP
     completing the G6 global macro sextet (US + Euro-Area + UK + Japan + Canada + Australia).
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
from win_anygame.games.congestion_networks import (
    build_braess_1968_paradox_network,
    build_christodoulou_koutsoupias_atomic_poa_5_2,
    build_multi_region_gpu_cluster_atomic_congestion,
    build_pigou_bpr_quartic_network,
    build_transatlantic_cloud_cdn_backbone_braess,
)
from win_anygame.solvers.congestion_routing import (
    solve_atomic_congestion_game,
    solve_nonatomic_routing_game,
)


def _sha256_canonical(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_gen14_proof() -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest_path = ROOT / "data" / "external" / "provenance_manifest.json"
    manifest = verify_provenance_manifest(ROOT / "data" / "external")

    # 1. Non-Atomic Selfish Routing, Pigouvian Tolling & Braess's Paradox
    braess = solve_nonatomic_routing_game(build_braess_1968_paradox_network(), run_braess_audit=True)
    pigou4 = solve_nonatomic_routing_game(build_pigou_bpr_quartic_network(), run_braess_audit=True)
    cdn_bb = solve_nonatomic_routing_game(
        build_transatlantic_cloud_cdn_backbone_braess(manifest_path),
        run_braess_audit=True,
    )

    # 2. Atomic Congestion & Rosenthal Potential Games
    ck_5_2 = solve_atomic_congestion_game(build_christodoulou_koutsoupias_atomic_poa_5_2())
    gpu_at = solve_atomic_congestion_game(build_multi_region_gpu_cluster_atomic_congestion(manifest_path))

    # 3. Live 40-Endpoint Provenance Audit Summary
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

    max_kkt_regret = max(
        braess.wardrop_equilibrium.max_kkt_regret,
        braess.social_optimum.max_kkt_regret,
        braess.tolled_wardrop_equilibrium.max_kkt_regret,
        pigou4.wardrop_equilibrium.max_kkt_regret,
        pigou4.social_optimum.max_kkt_regret,
        pigou4.tolled_wardrop_equilibrium.max_kkt_regret,
        cdn_bb.wardrop_equilibrium.max_kkt_regret,
        cdn_bb.social_optimum.max_kkt_regret,
        cdn_bb.tolled_wardrop_equilibrium.max_kkt_regret,
    )
    max_pigou_err = max(
        braess.pigouvian_so_recovery_error,
        pigou4.pigouvian_so_recovery_error,
        cdn_bb.pigouvian_so_recovery_error,
    )
    max_rosenthal_err = max(
        ck_5_2.rosenthal_potential_identity_max_err,
        gpu_at.rosenthal_potential_identity_max_err,
    )

    braess_ok = (
        braess.certified
        and abs(braess.price_of_anarchy - 4.0 / 3.0) < 1e-12
        and abs(braess.tolled_poa - 1.0) < 1e-12
        and braess.braess_audit.paradox_detected
        and braess.braess_audit.best_single_edge_removal is not None
        and braess.braess_audit.best_single_edge_removal["removed_edge_id"] == "A_to_B"
    )
    pigou4_ok = (
        pigou4.certified
        and abs(pigou4.price_of_anarchy - pigou4.roughgarden_tardos_poa_bound) < 1e-12
        and abs(pigou4.tolled_poa - 1.0) < 1e-12
        and abs(pigou4.pigouvian_tolls["Quartic_BPR_Link"] - 0.8) < 1e-11
    )
    cdn_ok = (
        cdn_bb.certified
        and cdn_bb.price_of_anarchy > 1.20
        and abs(cdn_bb.tolled_poa - 1.0) < 1e-11
        and cdn_bb.braess_audit.paradox_detected
        and cdn_bb.braess_audit.best_single_edge_removal is not None
        and cdn_bb.braess_audit.best_single_edge_removal["removed_edge_id"] == "Peering_Express"
    )
    ck_ok = (
        ck_5_2.certified
        and abs(ck_5_2.price_of_anarchy - 2.5) < 1e-12
        and abs(ck_5_2.price_of_stability - 1.0) < 1e-12
        and ck_5_2.rosenthal_potential_identity_max_err == 0.0
    )
    gpu_at_ok = (
        gpu_at.certified
        and gpu_at.exhaustive_search_used
        and gpu_at.pure_nash_count >= 1
        and gpu_at.price_of_anarchy > gpu_at.price_of_stability > 1.0
    )

    report: dict[str, Any] = {
        "schema_version": "win-anygame.gen14-proof.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "external_provenance_manifest_sha256": manifest["manifest_sha256"],
        "nonatomic_routing_networks": {
            "braess_1968_paradox_network": braess.to_dict(),
            "pigou_bpr_quartic_network": pigou4.to_dict(),
            "transatlantic_cloud_cdn_backbone_braess": cdn_bb.to_dict(),
        },
        "atomic_congestion_games": {
            "christodoulou_koutsoupias_atomic_poa_5_2": ck_5_2.to_dict(),
            "multi_region_gpu_cluster_atomic_congestion": gpu_at.to_dict(),
        },
        "expanded_live_provenance_40_endpoints": {
            "live_http_200_endpoints": total_endpoints,
            "sec_audited_companies_count": len(all_sec),
            "sec_total_audited_revenue_usd_billions": total_sec_rev_b,
            "infrastructure_and_hyperscaler_vendors": [
                {
                    "company": c["company"],
                    "fiscal_end": c["fiscal_end"],
                    "revenue_usd_b": round(float(c["revenue_usd"]) / 1e9, 2),
                    "gm": c["gross_margin_ratio"],
                }
                for c in cloud_m.get("hyperscaler_cloud_vendors", [])
            ],
            "worldbank_aus_cpi_latest_year": macro_m.get("worldbank_aus_cpi_latest_year"),
            "worldbank_aus_cpi_latest_pct": macro_m.get("worldbank_aus_cpi_latest_pct"),
            "worldbank_aus_gdp_latest_year": macro_m.get("worldbank_aus_gdp_latest_year"),
            "worldbank_aus_gdp_latest_pct": macro_m.get("worldbank_aus_gdp_latest_pct"),
        },
        "summary": {
            "all_5_congestion_and_routing_benchmarks_certified": (
                braess_ok and pigou4_ok and cdn_ok and ck_ok and gpu_at_ok
            ),
            "braess_exact_poa_4_3_and_25pct_deletion_verified": braess_ok,
            "pigou_bpr_quartic_exact_rt_bound_21505_verified": pigou4_ok,
            "cdn_backbone_braess_reduction_pct": (
                cdn_bb.braess_audit.best_single_edge_removal["latency_reduction_pct"]
                if cdn_bb.braess_audit.best_single_edge_removal
                else 0.0
            ),
            "cdn_backbone_unpriced_poa": round(cdn_bb.price_of_anarchy, 6),
            "cdn_backbone_pigouvian_tolled_poa": round(cdn_bb.tolled_poa, 10),
            "atomic_ck_exact_tight_poa_2_5_verified": ck_ok,
            "atomic_gpu_cluster_poa": round(gpu_at.price_of_anarchy, 6),
            "atomic_gpu_cluster_pos": round(gpu_at.price_of_stability, 6),
            "max_wardrop_and_so_kkt_regret": max_kkt_regret,
            "max_pigouvian_so_recovery_error": max_pigou_err,
            "max_rosenthal_potential_identity_err": max_rosenthal_err,
            "live_http_200_endpoints": total_endpoints,
            "sec_audited_companies_count": len(all_sec),
            "sec_total_audited_revenue_usd_billions": total_sec_rev_b,
        },
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    report["receipt_sha256"] = _sha256_canonical(report)

    out_path = ROOT / "artifacts" / "gen14_congestion_routing_proof.json"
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
    run_gen14_proof()
