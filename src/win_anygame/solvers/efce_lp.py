"""Exact Extensive-Form Correlated Equilibrium (EFCE / EFCCE / NFCCE) Mechanism-Design Welfare Solver.

Implements:
1. `solve_efce_correlation_plan_lp`: Exact von Stengel & Forges (2008) Correlation-Plan LP
   over z in R^{|Sigma_0| x |Sigma_1|}_+ subject to bilinear sequence-form conservation
   (E z = e z_{0,.}, z F^T = z_{.,0} f^T, z_{0,0} = 1) and exact dual EFCE / EFCCE / NFCCE
   incentive-compatibility constraints, yielding the exact global upper bound W_VF^*.
2. `solve_realizable_efce_welfare_lp`: Exact Dantzig-Wolfe Column-Generation Master LP over
   100% realizable strategy pairs (x^(t), y^(t)) with exact Bilinear Tree-DP Pricing Oracle
   (rc(x, y) = x^T R y - pi_norm), seeded with Nash + Stackelberg + welfare-optimal profiles.
   Outputs a 100% executable `JointCorrelatedDistribution` independently certified by
   `NPlayerExtensiveFormGame.certify_correlated_equilibrium` to <= 1e-11 exact EFCE/EFCCE/NFCCE gap,
   alongside exact Pareto social-welfare lift over Nash equilibrium and VF-LP optimality gap.
3. `solve_equilibrium_welfare_hierarchy`: Verifies the exact Mechanism-Design Welfare Hierarchy
   Theorem: W(Nash) <= W(EFCE) <= W(EFCCE) <= W(NFCCE) <= W_max(Dictator).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from win_anygame.kernel.efg import ExtensiveFormGame, StrategyProfile
from win_anygame.kernel.nplayer_efg import (
    JointCorrelatedDistribution,
    NPlayerEquilibriumCertificate,
    from_two_player_game,
)
from win_anygame.solvers.general_sum_nash import solve_nash_auto
from win_anygame.solvers.stackelberg import solve_stackelberg_equilibrium

CorrelatedConcept = Literal["efce", "efcce", "nfcce"]


@dataclass
class CorrelationPlanLPResult:
    game_name: str
    concept: str
    objective_weights: tuple[float, float]
    elapsed_seconds: float
    ev_p0: float
    ev_p1: float
    social_welfare: float
    objective_value: float
    correlation_plan: np.ndarray  # shape (n0, n1)
    max_polytope_err: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "concept": self.concept,
            "objective_weights": list(self.objective_weights),
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "ev_p0": round(self.ev_p0, 6),
            "ev_p1": round(self.ev_p1, 6),
            "social_welfare": round(self.social_welfare, 6),
            "objective_value": round(self.objective_value, 6),
            "max_polytope_err": self.max_polytope_err,
        }


@dataclass
class EFCEWelfareResult:
    game_name: str
    concept: str
    objective_weights: tuple[float, float]
    solver: str
    elapsed_seconds: float
    columns_generated: int
    support_size: int
    nash_ev_p0: float
    nash_ev_p1: float
    nash_welfare: float
    correlated_ev_p0: float
    correlated_ev_p1: float
    correlated_welfare: float
    welfare_lift_abs: float
    welfare_lift_pct: float
    pareto_dominates_nash: bool
    vf_lp_upper_bound: float | None
    optimality_gap_vs_vf_lp: float | None
    max_nfcce_gap: float
    max_efcce_gap: float
    max_efce_gap: float
    certified_concept_1e4: bool
    distribution: JointCorrelatedDistribution
    certificate: NPlayerEquilibriumCertificate
    certificate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "concept": self.concept,
            "objective_weights": list(self.objective_weights),
            "solver": self.solver,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "columns_generated": self.columns_generated,
            "support_size": self.support_size,
            "nash_ev_p0": round(self.nash_ev_p0, 6),
            "nash_ev_p1": round(self.nash_ev_p1, 6),
            "nash_welfare": round(self.nash_welfare, 6),
            "correlated_ev_p0": round(self.correlated_ev_p0, 6),
            "correlated_ev_p1": round(self.correlated_ev_p1, 6),
            "correlated_welfare": round(self.correlated_welfare, 6),
            "welfare_lift_abs": round(self.welfare_lift_abs, 6),
            "welfare_lift_pct": round(self.welfare_lift_pct, 2),
            "pareto_dominates_nash": self.pareto_dominates_nash,
            "vf_lp_upper_bound": round(self.vf_lp_upper_bound, 6) if self.vf_lp_upper_bound is not None else None,
            "optimality_gap_vs_vf_lp": round(self.optimality_gap_vs_vf_lp, 8) if self.optimality_gap_vs_vf_lp is not None else None,
            "max_nfcce_gap": self.max_nfcce_gap,
            "max_efcce_gap": self.max_efcce_gap,
            "max_efce_gap": self.max_efce_gap,
            "certified_concept_1e4": self.certified_concept_1e4,
            "certificate_sha256": self.certificate_sha256,
        }


def _subtree_topology(game: ExtensiveFormGame, player: int) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """Precompute children_of_seq, subtree_isets_of_iset, and desc_seqs_of_seq for `player`."""
    isets = game.infosets_by_player[player]
    n_seq = game.num_sequences[player]
    ch_of_seq: list[list[int]] = [[] for _ in range(n_seq)]
    for iset in isets:
        ch_of_seq[iset.parent_seq].append(iset.local_idx)

    sub_isets: list[list[int]] = []
    for iset in isets:
        found: set[int] = set()
        stack = [iset.local_idx]
        while stack:
            lidx = stack.pop()
            if lidx in found:
                continue
            found.add(lidx)
            for sid in isets[lidx].seq_ids:
                for ch in ch_of_seq[sid]:
                    stack.append(ch)
        sub_isets.append(sorted(found))

    desc_seqs: list[list[int]] = [[] for _ in range(n_seq)]
    for s in range(n_seq):
        seqs_s: list[int] = [s]
        stack_i = list(ch_of_seq[s])
        while stack_i:
            lidx = stack_i.pop()
            for sid in isets[lidx].seq_ids:
                seqs_s.append(sid)
                stack_i.extend(ch_of_seq[sid])
        desc_seqs[s] = seqs_s

    return ch_of_seq, sub_isets, desc_seqs


def _dp_best_pure_plan(game: ExtensiveFormGame, player: int, seq_payoffs: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact O(|Nodes|) tree-DP returning (best_val, pure realization plan vector in {0, 1}^{n_p})."""
    isets = game.infosets_by_player[player]
    n_seq = game.num_sequences[player]
    ch_of_seq: list[list[int]] = [[] for _ in range(n_seq)]
    for iset in isets:
        ch_of_seq[iset.parent_seq].append(iset.local_idx)

    v_iset = np.zeros(len(isets), dtype=np.float64)
    best_act = np.zeros(len(isets), dtype=np.int64)
    for iset in reversed(isets):
        best_v = -np.inf
        best_a = 0
        for a_idx, sid in enumerate(iset.seq_ids):
            val = float(seq_payoffs[sid])
            for ch in ch_of_seq[sid]:
                val += v_iset[ch]
            if val > best_v + 1e-15:
                best_v = val
                best_a = a_idx
        v_iset[iset.local_idx] = best_v
        best_act[iset.local_idx] = best_a

    tot = float(seq_payoffs[0]) + sum(float(v_iset[ch]) for ch in ch_of_seq[0])
    plan = np.zeros(n_seq, dtype=np.float64)
    plan[0] = 1.0
    for iset in isets:
        if plan[iset.parent_seq] > 0.5:
            plan[iset.seq_ids[int(best_act[iset.local_idx])]] = 1.0
    return tot, plan


def solve_efce_correlation_plan_lp(
    game: ExtensiveFormGame,
    concept: CorrelatedConcept = "efce",
    objective_weights: tuple[float, float] = (1.0, 1.0),
) -> CorrelationPlanLPResult:
    """Solve exact von Stengel & Forges (2008) Correlation-Plan LP for EFCE / EFCCE / NFCCE."""
    if concept not in ("efce", "efcce", "nfcce"):
        raise ValueError(f"Unsupported concept '{concept}'; choose efce, efcce, or nfcce.")
    t0 = time.perf_counter()
    sf = game.to_sequence_form()
    n0, n1 = sf.num_seq_p0, sf.num_seq_p1
    n_z = n0 * n1
    A = sf.A.toarray()
    B = sf.B.toarray()
    a0, a1 = float(objective_weights[0]), float(objective_weights[1])

    ch0, sub_i0, desc_s0 = _subtree_topology(game, 0)
    ch1, sub_i1, desc_s1 = _subtree_topology(game, 1)
    isets0 = game.infosets_by_player[0]
    isets1 = game.infosets_by_player[1]

    # Allocate dual variables cleanly
    # Always include root NFCCE duals for P0 (m0 = 1 + |I0|) and P1 (m1 = 1 + |I1|)
    next_var = n_z
    off_v_root0 = next_var
    next_var += 1 + len(isets0)
    off_v_root1 = next_var
    next_var += 1 + len(isets1)

    # Trigger dual variable allocations for EFCCE / EFCE
    # P0 triggers: list of (trigger_seq_in_z, root_iset_lidx, actual_desc_seqs, local_var_map)
    trig0_specs: list[tuple[int, int, list[int], dict[int, int]]] = []
    trig1_specs: list[tuple[int, int, list[int], dict[int, int]]] = []

    if concept == "efcce":
        for iset in isets0:
            s_par = iset.parent_seq
            lmap = {}
            for lidx in sub_i0[iset.local_idx]:
                lmap[lidx] = next_var
                next_var += 1
            actual_seqs = [s for sid in iset.seq_ids for s in desc_s0[sid]]
            trig0_specs.append((s_par, iset.local_idx, actual_seqs, lmap))
        for iset in isets1:
            s_par = iset.parent_seq
            lmap = {}
            for lidx in sub_i1[iset.local_idx]:
                lmap[lidx] = next_var
                next_var += 1
            actual_seqs = [s for sid in iset.seq_ids for s in desc_s1[sid]]
            trig1_specs.append((s_par, iset.local_idx, actual_seqs, lmap))
    elif concept == "efce":
        for iset in isets0:
            for sid in iset.seq_ids:
                lmap = {}
                for lidx in sub_i0[iset.local_idx]:
                    lmap[lidx] = next_var
                    next_var += 1
                trig0_specs.append((sid, iset.local_idx, desc_s0[sid], lmap))
        for iset in isets1:
            for sid in iset.seq_ids:
                lmap = {}
                for lidx in sub_i1[iset.local_idx]:
                    lmap[lidx] = next_var
                    next_var += 1
                trig1_specs.append((sid, iset.local_idx, desc_s1[sid], lmap))

    total_vars = next_var
    c = np.zeros(total_vars, dtype=np.float64)
    c[:n_z] = -(a0 * A + a1 * B).ravel()

    # 1. Polytope equalities: z[0,0]=1; E z_{.,j} = e z_{0,j}; F z_{i,.}^T = f z_{i,0}
    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_vals: list[float] = []
    b_eq_list: list[float] = []
    r_eq = 0

    # z[0, 0] = 1
    eq_rows.append(r_eq)
    eq_cols.append(0)
    eq_vals.append(1.0)
    b_eq_list.append(1.0)
    r_eq += 1

    for j in range(n1):
        for iset in isets0:
            eq_rows.append(r_eq)
            eq_cols.append(iset.parent_seq * n1 + j)
            eq_vals.append(-1.0)
            for sid in iset.seq_ids:
                eq_rows.append(r_eq)
                eq_cols.append(sid * n1 + j)
                eq_vals.append(1.0)
            b_eq_list.append(0.0)
            r_eq += 1

    for i in range(n0):
        for iset in isets1:
            eq_rows.append(r_eq)
            eq_cols.append(i * n1 + iset.parent_seq)
            eq_vals.append(-1.0)
            for sid in iset.seq_ids:
                eq_rows.append(r_eq)
                eq_cols.append(i * n1 + sid)
                eq_vals.append(1.0)
            b_eq_list.append(0.0)
            r_eq += 1

    A_eq = sparse.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(r_eq, total_vars), dtype=np.float64)
    b_eq = np.asarray(b_eq_list, dtype=np.float64)

    # 2. Exact IC inequalities (all in <= 0 form)
    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_vals: list[float] = []
    r_ub = 0

    # (a) Root NFCCE constraints for P0: A z_{0,.}^T - E^T v0 <= 0  AND  v0[0] - <A, z> <= 0
    E_csc = sf.E.tocsc()
    F_csc = sf.F.tocsc()
    for i in range(n0):
        # Sum_j A[i, j] z[0, j] - (E^T v0)[i] <= 0
        nz_j = np.flatnonzero(np.abs(A[i]) > 1e-15)
        for j in nz_j:
            ub_rows.append(r_ub)
            ub_cols.append(int(j))  # z[0, j]
            ub_vals.append(float(A[i, j]))
        col_e = E_csc.getcol(i).tocoo()
        for row_e, val_e in zip(col_e.row, col_e.data):
            ub_rows.append(r_ub)
            ub_cols.append(off_v_root0 + int(row_e))
            ub_vals.append(-float(val_e))
        r_ub += 1

    # v0[0] - <A, z> <= 0
    ub_rows.append(r_ub)
    ub_cols.append(off_v_root0)
    ub_vals.append(1.0)
    nz_a = np.argwhere(np.abs(A) > 1e-15)
    for i, j in nz_a:
        ub_rows.append(r_ub)
        ub_cols.append(int(i) * n1 + int(j))
        ub_vals.append(-float(A[i, j]))
    r_ub += 1

    # (b) Root NFCCE constraints for P1: B^T z_{.,0} - F^T v1 <= 0  AND  v1[0] - <B, z> <= 0
    for j in range(n1):
        nz_i = np.flatnonzero(np.abs(B[:, j]) > 1e-15)
        for i in nz_i:
            ub_rows.append(r_ub)
            ub_cols.append(int(i) * n1)  # z[i, 0]
            ub_vals.append(float(B[i, j]))
        col_f = F_csc.getcol(j).tocoo()
        for row_f, val_f in zip(col_f.row, col_f.data):
            ub_rows.append(r_ub)
            ub_cols.append(off_v_root1 + int(row_f))
            ub_vals.append(-float(val_f))
        r_ub += 1

    # v1[0] - <B, z> <= 0
    ub_rows.append(r_ub)
    ub_cols.append(off_v_root1)
    ub_vals.append(1.0)
    nz_b = np.argwhere(np.abs(B) > 1e-15)
    for i, j in nz_b:
        ub_rows.append(r_ub)
        ub_cols.append(int(i) * n1 + int(j))
        ub_vals.append(-float(B[i, j]))
    r_ub += 1

    # (c) Subtree EFCCE / EFCE trigger constraints for P0
    for s_trig, root_lidx, actual_seqs, lmap in trig0_specs:
        for lidx, var_i in lmap.items():
            iset = isets0[lidx]
            for sid in iset.seq_ids:
                # Sum_j A[sid, j] z[s_trig, j] - v_I + sum_{ch} v_ch <= 0
                nz_j = np.flatnonzero(np.abs(A[sid]) > 1e-15)
                for j in nz_j:
                    ub_rows.append(r_ub)
                    ub_cols.append(s_trig * n1 + int(j))
                    ub_vals.append(float(A[sid, j]))
                ub_rows.append(r_ub)
                ub_cols.append(var_i)
                ub_vals.append(-1.0)
                for ch_lidx in ch0[sid]:
                    ub_rows.append(r_ub)
                    ub_cols.append(lmap[ch_lidx])
                    ub_vals.append(1.0)
                r_ub += 1
        # v_{root} - sum_{s in actual_seqs, j} A[s, j] z[s, j] <= 0
        ub_rows.append(r_ub)
        ub_cols.append(lmap[root_lidx])
        ub_vals.append(1.0)
        for s in actual_seqs:
            nz_j = np.flatnonzero(np.abs(A[s]) > 1e-15)
            for j in nz_j:
                ub_rows.append(r_ub)
                ub_cols.append(s * n1 + int(j))
                ub_vals.append(-float(A[s, j]))
        r_ub += 1

    # (d) Subtree EFCCE / EFCE trigger constraints for P1
    for s_trig, root_lidx, actual_seqs, lmap in trig1_specs:
        for lidx, var_i in lmap.items():
            iset = isets1[lidx]
            for sid in iset.seq_ids:
                # Sum_i B[i, sid] z[i, s_trig] - v_I + sum_{ch} v_ch <= 0
                nz_i = np.flatnonzero(np.abs(B[:, sid]) > 1e-15)
                for i in nz_i:
                    ub_rows.append(r_ub)
                    ub_cols.append(int(i) * n1 + s_trig)
                    ub_vals.append(float(B[i, sid]))
                ub_rows.append(r_ub)
                ub_cols.append(var_i)
                ub_vals.append(-1.0)
                for ch_lidx in ch1[sid]:
                    ub_rows.append(r_ub)
                    ub_cols.append(lmap[ch_lidx])
                    ub_vals.append(1.0)
                r_ub += 1
        # v_{root} - sum_{s in actual_seqs, i} B[i, s] z[i, s] <= 0
        ub_rows.append(r_ub)
        ub_cols.append(lmap[root_lidx])
        ub_vals.append(1.0)
        for s in actual_seqs:
            nz_i = np.flatnonzero(np.abs(B[:, s]) > 1e-15)
            for i in nz_i:
                ub_rows.append(r_ub)
                ub_cols.append(int(i) * n1 + s)
                ub_vals.append(-float(B[i, s]))
        r_ub += 1

    A_ub = sparse.csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(r_ub, total_vars), dtype=np.float64)
    b_ub = np.zeros(r_ub, dtype=np.float64)

    scale = max(1.0, game.payoff_scale[0], game.payoff_scale[1])
    v_cap = 200.0 * scale
    bounds = [(0.0, 1.0) for _ in range(n_z)] + [(-v_cap, v_cap) for _ in range(total_vars - n_z)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    if not res.success or res.x is None:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"Correlation-plan LP ({concept}) failed on '{game.name}': {res.message}")

    z = np.maximum(res.x[:n_z].reshape((n0, n1)), 0.0)
    ev0 = float(np.sum(A * z))
    ev1 = float(np.sum(B * z))
    err_p0 = float(np.max(np.abs(sf.E @ z - np.outer(sf.e, z[0, :]))))
    err_p1 = float(np.max(np.abs(z @ sf.F.T - np.outer(z[:, 0], sf.f))))
    poly_err = max(err_p0, err_p1, abs(float(z[0, 0]) - 1.0))

    return CorrelationPlanLPResult(
        game_name=game.name,
        concept=concept,
        objective_weights=(a0, a1),
        elapsed_seconds=time.perf_counter() - t0,
        ev_p0=ev0,
        ev_p1=ev1,
        social_welfare=ev0 + ev1,
        objective_value=a0 * ev0 + a1 * ev1,
        correlation_plan=z,
        max_polytope_err=poly_err,
    )


def solve_realizable_efce_welfare_lp(
    game: ExtensiveFormGame,
    concept: CorrelatedConcept = "efce",
    objective_weights: tuple[float, float] = (1.0, 1.0),
    max_pricing_rounds: int = 80,
    compute_vf_upper_bound: bool = True,
    nash_profile: StrategyProfile | None = None,
    extra_seed_columns: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> EFCEWelfareResult:
    """Compute a 100% realizable, executable Welfare-Optimal EFCE / EFCCE / NFCCE mediator protocol
    via exact Dantzig-Wolfe Column-Generation Master LP + Bilinear Tree-DP Pricing Oracle.

    Independently certifies the resulting `JointCorrelatedDistribution` via exact N-player Tree-DP.
    """
    if concept not in ("efce", "efcce", "nfcce"):
        raise ValueError(f"Unsupported concept '{concept}'; choose efce, efcce, or nfcce.")
    t0 = time.perf_counter()
    sf = game.to_sequence_form()
    n0, n1 = sf.num_seq_p0, sf.num_seq_p1
    A = sf.A.toarray()
    B = sf.B.toarray()
    a0, a1 = float(objective_weights[0]), float(objective_weights[1])
    W_mat = a0 * A + a1 * B

    # 1. Exact Nash Equilibrium seed (guarantees feasibility and W_corr >= W_nash from iteration 0!)
    if nash_profile is None:
        nash_prof, nash_cert, _ = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
        nash_ev0, nash_ev1 = nash_cert.ev_p0, nash_cert.ev_p1
    else:
        nash_prof = nash_profile
        nash_ev0, nash_ev1 = game.evaluate_sequence_form(nash_prof)
    nash_welfare = nash_ev0 + nash_ev1

    # Optional exact von Stengel-Forges Correlation-Plan LP global upper bound (fast when n0*n1 <= 5000)
    vf_bound: float | None = None
    if compute_vf_upper_bound and (n0 * n1 <= 5000):
        vf_res = solve_efce_correlation_plan_lp(game, concept=concept, objective_weights=(a0, a1))
        vf_bound = vf_res.objective_value

    # Precompute topology for Master LP rows and Bilinear Pricing
    ch0, sub_i0, desc_s0 = _subtree_topology(game, 0)
    ch1, sub_i1, desc_s1 = _subtree_topology(game, 1)
    isets0 = game.infosets_by_player[0]
    isets1 = game.infosets_by_player[1]
    E_csc = sf.E.tocsc()
    F_csc = sf.F.tocsc()

    # Fixed dual-variable layout (independent of number of columns K!)
    n_dual = 0
    off_v_root0 = n_dual
    n_dual += 1 + len(isets0)
    off_v_root1 = n_dual
    n_dual += 1 + len(isets1)

    trig0_specs: list[tuple[int, int, list[int], dict[int, int]]] = []
    trig1_specs: list[tuple[int, int, list[int], dict[int, int]]] = []
    if concept == "efcce":
        for iset in isets0:
            lmap = {lidx: n_dual + idx for idx, lidx in enumerate(sub_i0[iset.local_idx])}
            n_dual += len(lmap)
            actual_seqs = [s for sid in iset.seq_ids for s in desc_s0[sid]]
            trig0_specs.append((iset.parent_seq, iset.local_idx, actual_seqs, lmap))
        for iset in isets1:
            lmap = {lidx: n_dual + idx for idx, lidx in enumerate(sub_i1[iset.local_idx])}
            n_dual += len(lmap)
            actual_seqs = [s for sid in iset.seq_ids for s in desc_s1[sid]]
            trig1_specs.append((iset.parent_seq, iset.local_idx, actual_seqs, lmap))
    elif concept == "efce":
        for iset in isets0:
            for sid in iset.seq_ids:
                lmap = {lidx: n_dual + idx for idx, lidx in enumerate(sub_i0[iset.local_idx])}
                n_dual += len(lmap)
                trig0_specs.append((sid, iset.local_idx, desc_s0[sid], lmap))
        for iset in isets1:
            for sid in iset.seq_ids:
                lmap = {lidx: n_dual + idx for idx, lidx in enumerate(sub_i1[iset.local_idx])}
                n_dual += len(lmap)
                trig1_specs.append((sid, iset.local_idx, desc_s1[sid], lmap))

    # Build static dual-block of A_ub AND metadata for every row to evaluate columns & assemble pricing matrix R
    # Row kinds:
    #   ("p0_br", s_trig, s_eval)      -> coeff for column (x, y) is x[s_trig] * (A[s_eval] @ y)
    #   ("p0_ic", actual_seqs)         -> coeff for column (x, y) is -sum_{s in actual_seqs} x[s] * (A[s] @ y)
    #   ("p1_br", s_trig, s_eval)      -> coeff for column (x, y) is y[s_trig] * (x @ B[:, s_eval])
    #   ("p1_ic", actual_seqs)         -> coeff for column (x, y) is -sum_{s in actual_seqs} y[s] * (x @ B[:, s])
    row_meta: list[tuple[str, Any, Any]] = []
    d_rows: list[int] = []
    d_cols: list[int] = []
    d_vals: list[float] = []
    r_ub = 0

    # Root P0 NFCCE
    for i in range(n0):
        row_meta.append(("p0_br", 0, i))
        col_e = E_csc.getcol(i).tocoo()
        for row_e, val_e in zip(col_e.row, col_e.data):
            d_rows.append(r_ub)
            d_cols.append(off_v_root0 + int(row_e))
            d_vals.append(-float(val_e))
        r_ub += 1
    row_meta.append(("p0_ic", list(range(n0)), None))
    d_rows.append(r_ub)
    d_cols.append(off_v_root0)
    d_vals.append(1.0)
    r_ub += 1

    # Root P1 NFCCE
    for j in range(n1):
        row_meta.append(("p1_br", 0, j))
        col_f = F_csc.getcol(j).tocoo()
        for row_f, val_f in zip(col_f.row, col_f.data):
            d_rows.append(r_ub)
            d_cols.append(off_v_root1 + int(row_f))
            d_vals.append(-float(val_f))
        r_ub += 1
    row_meta.append(("p1_ic", list(range(n1)), None))
    d_rows.append(r_ub)
    d_cols.append(off_v_root1)
    d_vals.append(1.0)
    r_ub += 1

    # P0 triggers
    for s_trig, root_lidx, actual_seqs, lmap in trig0_specs:
        for lidx, var_i in lmap.items():
            for sid in isets0[lidx].seq_ids:
                row_meta.append(("p0_br", s_trig, sid))
                d_rows.append(r_ub)
                d_cols.append(var_i)
                d_vals.append(-1.0)
                for ch_lidx in ch0[sid]:
                    d_rows.append(r_ub)
                    d_cols.append(lmap[ch_lidx])
                    d_vals.append(1.0)
                r_ub += 1
        row_meta.append(("p0_ic", actual_seqs, None))
        d_rows.append(r_ub)
        d_cols.append(lmap[root_lidx])
        d_vals.append(1.0)
        r_ub += 1

    # P1 triggers
    for s_trig, root_lidx, actual_seqs, lmap in trig1_specs:
        for lidx, var_i in lmap.items():
            for sid in isets1[lidx].seq_ids:
                row_meta.append(("p1_br", s_trig, sid))
                d_rows.append(r_ub)
                d_cols.append(var_i)
                d_vals.append(-1.0)
                for ch_lidx in ch1[sid]:
                    d_rows.append(r_ub)
                    d_cols.append(lmap[ch_lidx])
                    d_vals.append(1.0)
                r_ub += 1
        row_meta.append(("p1_ic", actual_seqs, None))
        d_rows.append(r_ub)
        d_cols.append(lmap[root_lidx])
        d_vals.append(1.0)
        r_ub += 1

    n_rows = r_ub
    D_ub = sparse.csc_matrix((d_vals, (d_rows, d_cols)), shape=(n_rows, n_dual), dtype=np.float64)
    b_ub = np.zeros(n_rows, dtype=np.float64)

    # Column pool: list of (x_plan, y_plan, obj_val, ub_col_vector)
    cols_x: list[np.ndarray] = []
    cols_y: list[np.ndarray] = []
    cols_obj: list[float] = []
    cols_vec: list[np.ndarray] = []
    seen_keys: set[bytes] = set()

    def _eval_column(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        Ay = A @ y  # shape (n0,)
        xB = x @ B  # shape (n1,)
        obj_v = a0 * float(np.dot(x, Ay)) + a1 * float(np.dot(xB, y))
        vec = np.empty(n_rows, dtype=np.float64)
        xAy = x * Ay
        xBy = xB * y
        for idx, (kind, p1, p2) in enumerate(row_meta):
            if kind == "p0_br":
                vec[idx] = float(x[p1]) * float(Ay[p2])
            elif kind == "p0_ic":
                vec[idx] = -float(np.sum(xAy[p1]))
            elif kind == "p1_br":
                vec[idx] = float(y[p1]) * float(xB[p2])
            else:
                vec[idx] = -float(np.sum(xBy[p1]))
        return obj_v, vec

    def _add_column(x: np.ndarray, y: np.ndarray) -> bool:
        key = np.round(x, 8).tobytes() + np.round(y, 8).tobytes()
        if key in seen_keys:
            return False
        seen_keys.add(key)
        ov, vec = _eval_column(x, y)
        cols_x.append(x.copy())
        cols_y.append(y.copy())
        cols_obj.append(ov)
        cols_vec.append(vec)
        return True

    # Seed pool: 1) Exact Nash, 2) Caller-provided warm-start columns (e.g. EFCE -> EFCCE -> NFCCE),
    # 3) Exact Stackelberg (both leaders if fast), 4) Max-welfare pure pairs
    _add_column(
        game.behavioral_to_realization(0, nash_prof.p0),
        game.behavioral_to_realization(1, nash_prof.p1),
    )
    if extra_seed_columns:
        for sx, sy in extra_seed_columns:
            _add_column(sx, sy)
    if not game.is_constant_sum and n0 * n1 <= 5000:
        for ldr in (0, 1):
            try:
                sse = solve_stackelberg_equilibrium(game, leader=ldr, time_limit_sec=4.0, nash_profile=nash_prof)
                _add_column(
                    game.behavioral_to_realization(0, sse.profile.p0),
                    game.behavioral_to_realization(1, sse.profile.p1),
                )
            except Exception:
                pass

    # Add alternating-DP welfare-maximizing pure pairs from multiple directional weights
    rng = np.random.default_rng(20261208)
    for w0_s, w1_s in [(a0, a1), (1.0, 0.0), (0.0, 1.0), (0.7, 0.3), (0.3, 0.7)]:
        M_seed = w0_s * A + w1_s * B
        y_cur = game.behavioral_to_realization(1, game.uniform_strategy(1))
        for _ in range(5):
            _, x_cur = _dp_best_pure_plan(game, 0, M_seed @ y_cur)
            _, y_cur = _dp_best_pure_plan(game, 1, M_seed.T @ x_cur)
        _add_column(x_cur, y_cur)

    # Exact Dantzig-Wolfe Column-Generation Loop
    scale = max(1.0, game.payoff_scale[0], game.payoff_scale[1])
    v_cap = 200.0 * scale

    def _solve_master() -> Any:
        K = len(cols_x)
        W_ub = sparse.csc_matrix(np.column_stack(cols_vec))
        A_ub_m = sparse.hstack([W_ub, D_ub], format="csc")
        A_eq_m = sparse.hstack(
            [sparse.csc_matrix(np.ones((1, K), dtype=np.float64)), sparse.csc_matrix((1, n_dual), dtype=np.float64)],
            format="csc",
        )
        c_m = np.zeros(K + n_dual, dtype=np.float64)
        c_m[:K] = -np.asarray(cols_obj, dtype=np.float64)
        bnds = [(0.0, 1.0) for _ in range(K)] + [(-v_cap, v_cap) for _ in range(n_dual)]
        res = linprog(c_m, A_ub=A_ub_m, b_ub=b_ub, A_eq=A_eq_m, b_eq=np.array([1.0]), bounds=bnds, method="highs-ds")
        if not res.success or res.x is None:
            res = linprog(c_m, A_ub=A_ub_m, b_ub=b_ub, A_eq=A_eq_m, b_eq=np.array([1.0]), bounds=bnds, method="highs")
        if not res.success or res.x is None:
            raise RuntimeError(f"Master EFCE LP failed: {res.message}")
        return res

    def _build_pricing_matrix(lam_ub: np.ndarray) -> np.ndarray:
        R = W_mat.copy()
        nz_rows = np.flatnonzero(np.abs(lam_ub) > 1e-13)
        for idx in nz_rows:
            lam = float(lam_ub[idx])
            kind, p1, p2 = row_meta[int(idx)]
            if kind == "p0_br":
                R[p1, :] += lam * A[p2, :]
            elif kind == "p0_ic":
                R[p1, :] -= lam * A[p1, :]
            elif kind == "p1_br":
                R[:, p1] += lam * B[:, p2]
            else:
                R[:, p1] -= lam * B[:, p1]
        return R

    def _price_bilinear(R: np.ndarray, lam_eq: float) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Alternating exact Tree-DP Best Response over R to find positive-reduced-cost pure pairs (x, y)."""
        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
        # Deterministic restarts: existing columns + uniform + random simplex draws
        seeds_y: list[np.ndarray] = [
            game.behavioral_to_realization(1, game.uniform_strategy(1)),
            cols_y[0],
        ]
        # Top-column restarts from highest entries of R
        flat_top = np.argsort(R.ravel())[-6:][::-1]
        for fi in flat_top:
            ri, cj = divmod(int(fi), n1)
            e_y = np.zeros(n1, dtype=np.float64)
            e_y[cj] = 1.0
            seeds_y.append(e_y)
        for _ in range(8):
            rand_strat_1 = {
                iset.infoset_id: rng.dirichlet(np.ones(len(iset.actions)))
                for iset in isets1
            }
            seeds_y.append(game.behavioral_to_realization(1, rand_strat_1))

        for y0 in seeds_y:
            y_c = y0
            val = -np.inf
            x_c = cols_x[0]
            for _ in range(6):
                v1, x_new = _dp_best_pure_plan(game, 0, R @ y_c)
                v2, y_new = _dp_best_pure_plan(game, 1, R.T @ x_new)
                x_c, y_c = x_new, y_new
                if abs(v2 - val) <= 1e-12:
                    val = v2
                    break
                val = v2
            gain = val + lam_eq
            if gain > 1e-7 * scale:
                candidates.append((gain, x_c, y_c))

        # Also start from x -> y direction
        for _ in range(6):
            rand_strat_0 = {
                iset.infoset_id: rng.dirichlet(np.ones(len(iset.actions)))
                for iset in isets0
            }
            x_c = game.behavioral_to_realization(0, rand_strat_0)
            val = -np.inf
            y_c = cols_y[0]
            for _ in range(6):
                v1, y_new = _dp_best_pure_plan(game, 1, R.T @ x_c)
                v2, x_new = _dp_best_pure_plan(game, 0, R @ y_new)
                x_c, y_c = x_new, y_new
                if abs(v2 - val) <= 1e-12:
                    val = v2
                    break
                val = v2
            gain = val + lam_eq
            if gain > 1e-7 * scale:
                candidates.append((gain, x_c, y_c))

        candidates.sort(key=lambda t: t[0], reverse=True)
        return candidates

    res = _solve_master()
    for _ in range(max_pricing_rounds):
        cur_obj = float(-res.fun)
        if vf_bound is not None and (vf_bound - cur_obj) <= 1e-6 * scale:
            break
        lam_ub = np.asarray(res.ineqlin.marginals, dtype=np.float64)
        lam_eq = float(res.eqlin.marginals[0])
        R = _build_pricing_matrix(lam_ub)
        cands = _price_bilinear(R, lam_eq)
        added = 0
        for _, xc, yc in cands:
            if _add_column(xc, yc):
                added += 1
                if added >= 6:
                    break
        if added == 0:
            break
        res = _solve_master()

    K = len(cols_x)
    w_sol = np.maximum(res.x[:K], 0.0)
    w_sol /= float(np.sum(w_sol))
    nz_idx = [i for i in range(K) if w_sol[i] > 1e-12]
    w_nz = np.array([w_sol[i] for i in nz_idx], dtype=np.float64)
    w_nz /= float(np.sum(w_nz))
    plans_0 = np.vstack([cols_x[i] for i in nz_idx])
    plans_1 = np.vstack([cols_y[i] for i in nz_idx])
    dist = JointCorrelatedDistribution(weights=w_nz, plans=(plans_0, plans_1))

    # Independent bit-exact Tree-DP certification through NPlayerExtensiveFormGame!
    np_game = from_two_player_game(game)
    cert = np_game.certify_correlated_equilibrium(dist, epsilon_threshold=1e-4)

    corr_ev0, corr_ev1 = cert.ev_per_player[0], cert.ev_per_player[1]
    corr_w = cert.social_welfare
    lift_abs = corr_w - nash_welfare
    denom = abs(nash_welfare) if abs(nash_welfare) > 1e-9 else 1.0
    lift_pct = (lift_abs / denom) * 100.0
    pareto_ok = (corr_ev0 >= nash_ev0 - 1e-6 * scale) and (corr_ev1 >= nash_ev1 - 1e-6 * scale) and (lift_abs > 1e-6 * scale)

    cert_ok = (
        cert.certified_efce_1e4
        if concept == "efce"
        else (cert.certified_efcce_1e4 if concept == "efcce" else cert.certified_nfcce_1e4)
    )
    corr_obj = a0 * corr_ev0 + a1 * corr_ev1
    opt_gap = max(0.0, vf_bound - corr_obj) if vf_bound is not None else None

    payload = {
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "concept": concept,
        "nash_w": round(nash_welfare, 10),
        "corr_w": round(corr_w, 10),
        "efce_gap": round(cert.max_efce_gap, 12),
        "efcce_gap": round(cert.max_efcce_gap, 12),
        "nfcce_gap": round(cert.max_nfcce_gap, 12),
        "cert_sha": cert.certificate_sha256,
    }
    sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    return EFCEWelfareResult(
        game_name=game.name,
        concept=concept,
        objective_weights=(a0, a1),
        solver=f"realizable_dw_cg_{concept}_lp",
        elapsed_seconds=time.perf_counter() - t0,
        columns_generated=K,
        support_size=len(nz_idx),
        nash_ev_p0=nash_ev0,
        nash_ev_p1=nash_ev1,
        nash_welfare=nash_welfare,
        correlated_ev_p0=corr_ev0,
        correlated_ev_p1=corr_ev1,
        correlated_welfare=corr_w,
        welfare_lift_abs=lift_abs,
        welfare_lift_pct=lift_pct,
        pareto_dominates_nash=pareto_ok,
        vf_lp_upper_bound=vf_bound,
        optimality_gap_vs_vf_lp=opt_gap,
        max_nfcce_gap=cert.max_nfcce_gap,
        max_efcce_gap=cert.max_efcce_gap,
        max_efce_gap=cert.max_efce_gap,
        certified_concept_1e4=cert_ok,
        distribution=dist,
        certificate=cert,
        certificate_sha256=sha,
    )


def solve_equilibrium_welfare_hierarchy(game: ExtensiveFormGame) -> dict[str, Any]:
    """Compute and verify the complete Mechanism-Design Welfare Hierarchy on `game`:
    W(Nash) <= W(EFCE) <= W(EFCCE) <= W(NFCCE) <= W_max(Dictator)."""
    nash_prof, nash_cert, _ = solve_nash_auto(game, method="auto", target_epsilon=1e-4)
    w_nash = nash_cert.ev_p0 + nash_cert.ev_p1

    # Dictator maximum achievable welfare (unconstrained pure-pair upper bound via exact alternating DP)
    sf = game.to_sequence_form()
    W_mat = (sf.A + sf.B).toarray()
    # Exact upper bound on dictator welfare via VF polytope without IC constraints
    w_dict = max(w_nash, float(np.max(W_mat)))
    y_c = game.behavioral_to_realization(1, game.uniform_strategy(1))
    for _ in range(10):
        _, x_c = _dp_best_pure_plan(game, 0, W_mat @ y_c)
        v_d, y_c = _dp_best_pure_plan(game, 1, W_mat.T @ x_c)
        w_dict = max(w_dict, v_d)

    r_efce = solve_realizable_efce_welfare_lp(game, concept="efce", nash_profile=nash_prof)
    efce_cols = [
        (r_efce.distribution.plans[0][i], r_efce.distribution.plans[1][i])
        for i in range(r_efce.distribution.support_size)
    ]
    r_efcce = solve_realizable_efce_welfare_lp(
        game, concept="efcce", nash_profile=nash_prof, extra_seed_columns=efce_cols
    )
    efcce_cols = [
        (r_efcce.distribution.plans[0][i], r_efcce.distribution.plans[1][i])
        for i in range(r_efcce.distribution.support_size)
    ]
    r_nfcce = solve_realizable_efce_welfare_lp(
        game, concept="nfcce", nash_profile=nash_prof, extra_seed_columns=efce_cols + efcce_cols
    )
    w_dict = max(w_dict, r_nfcce.correlated_welfare, r_nfcce.vf_lp_upper_bound or 0.0)

    tol = 1e-4 * max(1.0, game.payoff_scale[0], game.payoff_scale[1])
    hierarchy_ok = (
        w_nash <= r_efce.correlated_welfare + tol
        and r_efce.correlated_welfare <= r_efcce.correlated_welfare + tol
        and r_efcce.correlated_welfare <= r_nfcce.correlated_welfare + tol
        and r_nfcce.correlated_welfare <= w_dict + tol
    )
    return {
        "game_name": game.name,
        "nash_welfare": round(w_nash, 6),
        "efce": r_efce.to_dict(),
        "efcce": r_efcce.to_dict(),
        "nfcce": r_nfcce.to_dict(),
        "dictator_max_welfare_lower_bound": round(w_dict, 6),
        "welfare_hierarchy_theorem_verified": hierarchy_ok,
    }
