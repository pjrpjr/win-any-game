"""Real-Time Safe Nested Subgame Solving (Burch-Johanson-Bowling 2014; Moravcik et al. 2016; Brown & Sandholm 2017).

Implements exact imperfect-information public subgame extraction, perfect-recall closedness verification,
and exact Sequence-Form LP subgame re-solving:
  1. `unsafe`: Naive Bayesian subgame re-solving (hostile baseline demonstrating catastrophic exploitability blowup).
  2. `resolve`: Burch-Johanson-Bowling (2014) Gadget Game Sequence-Form LP (`Take_Alt` vs `Enter`).
  3. `maxmargin`: Moravcik et al. (2016) Exact Maxmargin Sequence-Form LP maximizing minimum safety margin
     subject to v_opp^BR,sub(k; x) <= v^*(k) for every opponent entry class k.
  4. `reach_maxmargin`: Brown & Sandholm (2017, NeurIPS) Reach-Adjusted Maxmargin LP adding provably safe
     non-double-counted trunk best-response gifts g(k) >= 0 so v_reach^*(k) = v^*(k) + g(k), strictly
     slashing full-game exploitability while guaranteeing zero exploitability increase mathematically.
  5. `general_sum_safe`: Commercial general-sum safe subgame refinement preserving opponent trunk stability
     (delta_opp never increases) while maximizing focal-player subgame EV.
  6. `solve_refined_action_subgame`: Nested fine-action subgame solving (refining a coarse-action blueprint
     inside a deep subgame with newly unlocked fine-grained actions, guaranteed <= coarse-blueprint exploitability).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from win_anygame.kernel.compiler import GameBuilder
from win_anygame.kernel.efg import ExtensiveFormGame, InfoSet, NodeType, StrategyProfile
from win_anygame.solvers.general_sum_nash import solve_nash_auto
from win_anygame.solvers.sequence_lp import solve_zero_sum_lp

SubgameMethod = Literal["unsafe", "resolve", "maxmargin", "reach_maxmargin", "general_sum_safe"]


class SubgameValidationError(ValueError):
    """Raised when candidate subgame entry nodes violate imperfect-information closedness."""


@dataclass
class PublicSubgame:
    """Validated closed imperfect-information subgame of an ExtensiveFormGame."""

    game_name: str
    subgame_id: str
    entry_nodes: tuple[int, ...]
    subgame_nodes: frozenset[int]
    infosets_p0: tuple[str, ...]
    infosets_p1: tuple[str, ...]
    num_terminals: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "subgame_id": self.subgame_id,
            "num_entry_nodes": len(self.entry_nodes),
            "num_subgame_nodes": len(self.subgame_nodes),
            "num_infosets_p0": len(self.infosets_p0),
            "num_infosets_p1": len(self.infosets_p1),
            "num_terminals": self.num_terminals,
        }


@dataclass
class SubgameResolveResult:
    """Mathematically certified result of solving an imperfect-information subgame."""

    game_name: str
    subgame_id: str
    player: int
    method: str
    elapsed_seconds: float
    num_subgame_nodes: int
    num_opponent_entry_classes: int
    blueprint_opp_br_ev: float
    resolved_opp_br_ev: float
    blueprint_player_exploitability: float
    resolved_player_exploitability: float
    exploitability_delta: float
    exploitability_reduction_pct: float
    blueprint_player_ev_vs_bp: float
    resolved_player_ev_vs_bp: float
    min_safety_margin: float
    total_gift_margin: float
    total_trunk_reach_gifts: float
    safety_theorem_verified: bool
    spliced_profile: StrategyProfile
    subgame_strategy: dict[str, np.ndarray]
    certificate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "subgame_id": self.subgame_id,
            "player": self.player,
            "method": self.method,
            "elapsed_seconds": round(self.elapsed_seconds, 5),
            "num_subgame_nodes": self.num_subgame_nodes,
            "num_opponent_entry_classes": self.num_opponent_entry_classes,
            "blueprint_opp_br_ev": round(self.blueprint_opp_br_ev, 8),
            "resolved_opp_br_ev": round(self.resolved_opp_br_ev, 8),
            "blueprint_player_exploitability": round(self.blueprint_player_exploitability, 8),
            "resolved_player_exploitability": round(self.resolved_player_exploitability, 8),
            "exploitability_delta": round(self.exploitability_delta, 8),
            "exploitability_reduction_pct": round(self.exploitability_reduction_pct, 2),
            "blueprint_player_ev_vs_bp": round(self.blueprint_player_ev_vs_bp, 8),
            "resolved_player_ev_vs_bp": round(self.resolved_player_ev_vs_bp, 8),
            "min_safety_margin": round(self.min_safety_margin, 8),
            "total_gift_margin": round(self.total_gift_margin, 8),
            "total_trunk_reach_gifts": round(self.total_trunk_reach_gifts, 8),
            "safety_theorem_verified": self.safety_theorem_verified,
            "certificate_sha256": self.certificate_sha256,
        }


def _build_parent_map(game: ExtensiveFormGame) -> dict[int, int | None]:
    parent: dict[int, int | None] = {game.root_id: None}
    stack = [game.root_id]
    while stack:
        nid = stack.pop()
        for c in game.nodes[nid].children:
            parent[c] = nid
            stack.append(c)
    return parent


def _collect_descendants(game: ExtensiveFormGame, roots: list[int]) -> set[int]:
    out: set[int] = set()
    stack = list(roots)
    while stack:
        nid = stack.pop()
        if nid in out:
            continue
        out.add(nid)
        for c in game.nodes[nid].children:
            stack.append(c)
    return out


def extract_public_subgame(
    game: ExtensiveFormGame,
    entry_nodes: list[int] | None = None,
    infoset_predicate: Callable[[InfoSet], bool] | None = None,
    public_tag: str | None = None,
    subgame_id: str | None = None,
    auto_close: bool = False,
) -> PublicSubgame:
    """Extract and validate a closed imperfect-information subgame from `game`.

    Exactly one of `entry_nodes`, `infoset_predicate`, or `public_tag` must be provided.
    When `auto_close=False` (default for explicit `entry_nodes`), raises `SubgameValidationError`
    if any information set straddles the boundary between the subgame and the trunk.
    When `auto_close=True` (or when discovering from `public_tag`/`infoset_predicate`), computes
    the unique minimal closed imperfect-information subgame containing the seed nodes.
    """
    modes = sum(x is not None for x in (entry_nodes, infoset_predicate, public_tag))
    if modes != 1:
        raise SubgameValidationError(
            "Provide exactly one of entry_nodes, infoset_predicate, or public_tag."
        )

    parent = _build_parent_map(game)

    if entry_nodes is not None:
        if not entry_nodes:
            raise SubgameValidationError("entry_nodes must be non-empty.")
        for nid in entry_nodes:
            if not (0 <= nid < game.num_nodes):
                raise SubgameValidationError(f"Invalid entry node id: {nid}.")
        seeds = list(dict.fromkeys(entry_nodes))
        # Verify antichain when explicit entry_nodes provided
        if not auto_close:
            seed_set = set(seeds)
            for nid in seeds:
                cur = parent[nid]
                while cur is not None:
                    if cur in seed_set:
                        raise SubgameValidationError(
                            f"Entry node {nid} is a descendant of another entry node {cur}; must be an antichain."
                        )
                    cur = parent[cur]
    else:
        matched_nodes: list[int] = []
        for p in (0, 1):
            for iset in game.infosets_by_player[p]:
                if infoset_predicate is not None:
                    hit = bool(infoset_predicate(iset))
                else:
                    assert public_tag is not None
                    hit = public_tag in iset.infoset_id
                if hit:
                    matched_nodes.extend(iset.node_ids)
        if not matched_nodes:
            raise SubgameValidationError(f"No infosets matched selector (public_tag={public_tag!r}).")
        seeds = list(dict.fromkeys(matched_nodes))
        auto_close = True

    sub_nodes = _collect_descendants(game, seeds)

    if auto_close:
        # Minimal closed imperfect-information subgame closure:
        # include all infoset siblings and their descendants until fixed point.
        changed = True
        while changed:
            changed = False
            to_add: list[int] = []
            for nid in list(sub_nodes):
                nd = game.nodes[nid]
                if nd.node_type == NodeType.DECISION and nd.infoset_id is not None:
                    iset = game.infoset_map[nd.infoset_id]
                    for sib in iset.node_ids:
                        if sib not in sub_nodes:
                            to_add.append(sib)
            if to_add:
                sub_nodes.update(_collect_descendants(game, to_add))
                changed = True
    else:
        # Strict validation: every infoset must be either 100% inside or 0% inside sub_nodes
        for p in (0, 1):
            for iset in game.infosets_by_player[p]:
                in_count = sum(1 for nid in iset.node_ids if nid in sub_nodes)
                if 0 < in_count < len(iset.node_ids):
                    raise SubgameValidationError(
                        f"Subgame is NOT closed under infoset '{iset.infoset_id}': "
                        f"{in_count}/{len(iset.node_ids)} nodes inside subgame."
                    )

    # Canonical antichain of minimal entry nodes
    canon_entries = tuple(sorted(nid for nid in sub_nodes if parent[nid] not in sub_nodes))
    if not canon_entries:
        raise SubgameValidationError("Resolved subgame has no entry nodes.")

    # Re-verify strict closedness invariant
    isets_p0: list[str] = []
    isets_p1: list[str] = []
    for iset in game.infosets_by_player[0]:
        in_c = sum(1 for nid in iset.node_ids if nid in sub_nodes)
        if in_c == len(iset.node_ids):
            isets_p0.append(iset.infoset_id)
        elif in_c > 0:
            raise SubgameValidationError(f"Internal error: P0 infoset '{iset.infoset_id}' split across boundary.")
    for iset in game.infosets_by_player[1]:
        in_c = sum(1 for nid in iset.node_ids if nid in sub_nodes)
        if in_c == len(iset.node_ids):
            isets_p1.append(iset.infoset_id)
        elif in_c > 0:
            raise SubgameValidationError(f"Internal error: P1 infoset '{iset.infoset_id}' split across boundary.")

    if not isets_p0 and not isets_p1:
        raise SubgameValidationError("Subgame contains zero decision information sets.")

    n_term = sum(1 for nid in sub_nodes if game.nodes[nid].node_type == NodeType.TERMINAL)
    sid = subgame_id if subgame_id is not None else (
        public_tag if public_tag is not None else f"subgame_entries_{canon_entries[0]}_{len(canon_entries)}"
    )
    return PublicSubgame(
        game_name=game.name,
        subgame_id=sid,
        entry_nodes=canon_entries,
        subgame_nodes=frozenset(sub_nodes),
        infosets_p0=tuple(isets_p0),
        infosets_p1=tuple(isets_p1),
        num_terminals=n_term,
    )


def discover_public_subgames(game: ExtensiveFormGame, exclude_full_game: bool = True) -> list[PublicSubgame]:
    """Automatically discover all distinct proper closed public subgames of `game`."""
    seen: set[tuple[int, ...]] = set()
    found: list[PublicSubgame] = []
    for p in (0, 1):
        for iset in game.infosets_by_player[p]:
            sg = extract_public_subgame(
                game,
                entry_nodes=list(iset.node_ids),
                subgame_id=f"sub:{iset.infoset_id}",
                auto_close=True,
            )
            if exclude_full_game and len(sg.subgame_nodes) >= game.num_nodes - 1:
                continue
            if sg.entry_nodes not in seen:
                seen.add(sg.entry_nodes)
                found.append(sg)
    found.sort(key=lambda s: (len(s.subgame_nodes), s.entry_nodes), reverse=True)
    return found


def _compute_entry_metadata_and_gifts(
    game: ExtensiveFormGame,
    subgame: PublicSubgame,
    player: int,
    blueprint: StrategyProfile,
) -> dict[str, Any]:
    """Compute exact reach weights, opponent entry classes, alternative values v*(k), and safe trunk gifts g(k)."""
    opp = 1 - player
    entry_set = set(subgame.entry_nodes)

    # 1. Exact path traversal from root to entry nodes
    entry_info: dict[int, dict[str, Any]] = {}

    def dfs_paths(nid: int, cp: float, r0: float, r1: float, s0: int, s1: int) -> None:
        if nid in entry_set:
            entry_info[nid] = {
                "chance_reach": cp,
                "bp_reach_p0": r0,
                "bp_reach_p1": r1,
                "seq_p0": s0,
                "seq_p1": s1,
            }
            return
        nd = game.nodes[nid]
        if nd.node_type == NodeType.TERMINAL:
            return
        if nd.node_type == NodeType.CHANCE:
            for c, pr in zip(nd.children, nd.chance_probs):
                dfs_paths(c, cp * float(pr), r0, r1, s0, s1)
            return
        iset = game.infoset_map[nd.infoset_id]  # type: ignore[index]
        probs = blueprint.p0[iset.infoset_id] if nd.player == 0 else blueprint.p1[iset.infoset_id]
        for a_idx, c in enumerate(nd.children):
            sid = iset.seq_ids[a_idx]
            pr = float(probs[a_idx])
            if nd.player == 0:
                dfs_paths(c, cp, r0 * pr, r1, sid, s1)
            else:
                dfs_paths(c, cp, r0, r1 * pr, s0, sid)

    dfs_paths(game.root_id, 1.0, 1.0, 1.0, 0, 0)

    # 2. Group entry nodes by opponent entry sequence k in K_opp
    classes: dict[int, list[int]] = {}
    for r in subgame.entry_nodes:
        k = entry_info[r]["seq_p1"] if opp == 1 else entry_info[r]["seq_p0"]
        classes.setdefault(k, []).append(r)

    class_weights: dict[int, float] = {}
    class_opp_bp_reach: dict[int, float] = {}
    for k, r_list in classes.items():
        w = 0.0
        for r in r_list:
            info = entry_info[r]
            rp = info["bp_reach_p0"] if player == 0 else info["bp_reach_p1"]
            w += info["chance_reach"] * rp
        class_weights[k] = w
        first_info = entry_info[r_list[0]]
        class_opp_bp_reach[k] = first_info["bp_reach_p1"] if opp == 1 else first_info["bp_reach_p0"]

    # 3. Exact full-game opponent best-response DP against blueprint_p
    sf = game.to_sequence_form()
    bp_p_strat = blueprint.p0 if player == 0 else blueprint.p1
    bp_p_plan = game.behavioral_to_realization(player, bp_p_strat)
    c_opp = np.asarray((sf.B.T @ bp_p_plan) if opp == 1 else (sf.A @ bp_p_plan), dtype=np.float64).ravel()

    opp_isets = game.infosets_by_player[opp]
    children_of_seq: dict[int, list[InfoSet]] = {}
    parent_of_seq: dict[int, tuple[InfoSet, int]] = {}
    for iset in opp_isets:
        children_of_seq.setdefault(iset.parent_seq, []).append(iset)
        for sid in iset.seq_ids:
            parent_of_seq[sid] = (iset, iset.parent_seq)

    v_iset: dict[int, float] = {}
    v_seq: dict[int, float] = {}
    for iset in reversed(opp_isets):
        best_v = -np.inf
        for sid in iset.seq_ids:
            val = float(c_opp[sid]) + sum(v_iset[ch.local_idx] for ch in children_of_seq.get(sid, ()))
            v_seq[sid] = val
            if val > best_v:
                best_v = val
        v_iset[iset.local_idx] = best_v
    v_seq[0] = float(c_opp[0]) + sum(v_iset[ch.local_idx] for ch in children_of_seq.get(0, ()))

    # 4. Exact counterfactual opponent subgame BR value v^*(k) INSIDE subgame S for each k in K_opp
    opp_sub_isets = set(subgame.infosets_p1 if opp == 1 else subgame.infosets_p0)
    # Collect direct terminal payoffs inside subgame S ending at entry sequence k (before any subgame opp decision)
    sub_term_by_seq: dict[int, float] = {}
    for tid, cp_t, s0_t, s1_t, u0_t, u1_t in game.terminal_records:
        if tid in subgame.subgame_nodes:
            sp_t = s0_t if player == 0 else s1_t
            so_t = s1_t if opp == 1 else s0_t
            uo_t = u1_t if opp == 1 else u0_t
            sub_term_by_seq[so_t] = sub_term_by_seq.get(so_t, 0.0) + cp_t * float(bp_p_plan[sp_t]) * uo_t

    v_alt_sub: dict[int, float] = {}
    for k in classes:
        # Subgame value from entry sequence k = direct terminals in S at seq k + child opp infosets inside S
        val_k = sub_term_by_seq.get(k, 0.0)
        for ch in children_of_seq.get(k, ()):
            if ch.infoset_id in opp_sub_isets:
                val_k += v_iset[ch.local_idx]
        v_alt_sub[k] = val_k

    # 5. Brown & Sandholm (2017) Provably Safe Non-Double-Counted Trunk Reach Gifts g(k) >= 0:
    # Walk each k's ancestor sequence chain in the trunk; divide each ancestor suboptimality gap
    # Delta(I_j, a_j) = v_iset[I_j] - v_seq[s_j] across all entry classes descending from s_j.
    ancestors_of_k: dict[int, list[int]] = {}
    classes_under_seq: dict[int, int] = {}
    for k in classes:
        chain: list[int] = []
        cur = k
        while cur != 0 and cur in parent_of_seq:
            chain.append(cur)
            classes_under_seq[cur] = classes_under_seq.get(cur, 0) + 1
            _, cur = parent_of_seq[cur]
        ancestors_of_k[k] = chain

    trunk_gifts: dict[int, float] = {}
    for k in classes:
        gift = 0.0
        for s_anc in ancestors_of_k[k]:
            iset_anc, _ = parent_of_seq[s_anc]
            gap = max(0.0, v_iset[iset_anc.local_idx] - v_seq[s_anc])
            gift += gap / float(classes_under_seq[s_anc])
        trunk_gifts[k] = gift

    return {
        "entry_info": entry_info,
        "classes": classes,
        "class_weights": class_weights,
        "class_opp_bp_reach": class_opp_bp_reach,
        "v_alt_sub": v_alt_sub,
        "trunk_gifts": trunk_gifts,
        "full_opp_br_ev": v_seq[0],
    }


def _clone_subtree(game: ExtensiveFormGame, builder: GameBuilder, nid: int) -> int:
    nd = game.nodes[nid]
    if nd.node_type == NodeType.TERMINAL:
        return builder.add_terminal(nd.payoffs[0], nd.payoffs[1])
    if nd.node_type == NodeType.CHANCE:
        branches = [(pr, _clone_subtree(game, builder, c)) for c, pr in zip(nd.children, nd.chance_probs)]
        return builder.add_chance(branches)
    actions = [(act, _clone_subtree(game, builder, c)) for act, c in zip(nd.actions, nd.children)]
    return builder.add_decision(nd.player, nd.infoset_id, actions)  # type: ignore[arg-type]


def _build_subgame_efg(
    game: ExtensiveFormGame,
    subgame: PublicSubgame,
    player: int,
    meta: dict[str, Any],
    mode: Literal["entry_wrapped", "gadget", "bayesian_unsafe"],
    alt_values: dict[int, float] | None = None,
) -> tuple[ExtensiveFormGame, list[int], float, dict[int, str], bool]:
    """Build exact Kuhn perfect-recall subgame EFG for LP solving."""
    opp = 1 - player
    entry_info = meta["entry_info"]
    classes: dict[int, list[int]] = meta["classes"]
    class_weights: dict[int, float] = meta["class_weights"]

    if mode == "bayesian_unsafe":
        # Weight entry nodes by FULL Bayesian posterior pi_c(r) * pi_0^bp(r) * pi_1^bp(r)
        raw_w: list[tuple[int, float]] = []
        for r in subgame.entry_nodes:
            info = entry_info[r]
            w = info["chance_reach"] * info["bp_reach_p0"] * info["bp_reach_p1"]
            if w > 1e-15:
                raw_w.append((r, w))
        if not raw_w:
            raw_w = [(r, entry_info[r]["chance_reach"]) for r in subgame.entry_nodes if entry_info[r]["chance_reach"] > 0.0]
        Z = sum(w for _, w in raw_w)
        builder = GameBuilder(name=f"{game.name}__unsafe_subgame")
        root = builder.reserve()
        branches = [(w / Z, _clone_subtree(game, builder, r)) for r, w in raw_w]
        builder.add_chance(branches, node_id=root)
        return builder.compile(root_id=root), [], Z, {}, False

    # Safe modes: weight entry nodes ONLY by pi_c(r) * pi_p^bp(r) (independent of opponent's trunk actions!)
    active_k = sorted(k for k, w in class_weights.items() if w > 1e-15)
    fallback_unreached = False
    if not active_k:
        # Entire subgame has 0 blueprint reach from player p: fall back to pure chance weights
        fallback_unreached = True
        active_k = sorted(classes.keys())

    eff_w_node: dict[int, float] = {}
    eff_w_k: dict[int, float] = {}
    for k in active_k:
        wk = 0.0
        for r in classes[k]:
            info = entry_info[r]
            rp = 1.0 if fallback_unreached else (info["bp_reach_p0"] if player == 0 else info["bp_reach_p1"])
            wr = info["chance_reach"] * rp
            eff_w_node[r] = wr
            wk += wr
        eff_w_k[k] = wk

    active_k = [k for k in active_k if eff_w_k[k] > 1e-15]
    Z = sum(eff_w_k[k] for k in active_k)

    builder = GameBuilder(name=f"{game.name}__{mode}_subgame")
    root = builder.reserve()
    root_branches: list[tuple[float, int]] = []
    entry_iset_names: dict[int, str] = {}

    for k in active_k:
        wk = eff_w_k[k]
        # Build inner chance node over entry nodes r in R_S(k)
        r_branches = [(eff_w_node[r] / wk, _clone_subtree(game, builder, r)) for r in classes[k] if eff_w_node[r] > 1e-15]
        if len(r_branches) == 1:
            enter_nid = r_branches[0][1]
        else:
            enter_nid = builder.add_chance(r_branches)

        iset_name = f"__ENTRY_OPP__:{k}" if mode == "entry_wrapped" else f"__GADGET_OPP__:{k}"
        entry_iset_names[k] = iset_name

        if mode == "gadget":
            assert alt_values is not None
            v_alt_cond = alt_values[k] / wk
            if player == 0:
                # Zero/constant-sum gadget alternative terminal
                u0_alt = (game.constant_sum_value - v_alt_cond) if game.constant_sum_value is not None else -v_alt_cond
                alt_term = builder.add_terminal(u0_alt, v_alt_cond)
            else:
                u1_alt = (game.constant_sum_value - v_alt_cond) if game.constant_sum_value is not None else -v_alt_cond
                alt_term = builder.add_terminal(v_alt_cond, u1_alt)
            dec_nid = builder.add_decision(opp, iset_name, [("Take_Alt", alt_term), ("Enter", enter_nid)])
        else:
            dec_nid = builder.add_decision(opp, iset_name, [("Enter", enter_nid)])

        root_branches.append((wk / Z, dec_nid))

    if len(root_branches) == 1:
        # Single chance branch wrapped cleanly with prob 1.0
        builder.add_chance(root_branches, node_id=root)
    else:
        builder.add_chance(root_branches, node_id=root)

    return builder.compile(root_id=root), active_k, Z, entry_iset_names, fallback_unreached


def _solve_maxmargin_lp(
    sub_efg: ExtensiveFormGame,
    player: int,
    active_k: list[int],
    Z: float,
    entry_iset_names: dict[int, str],
    alt_values: dict[int, float],
    class_weights: dict[int, float],
    class_opp_bp_reach: dict[int, float],
    mode: Literal["maxmargin", "reach_maxmargin", "general_sum_safe"],
    opp_bp_sub_plan: np.ndarray | None = None,
    trunk_gifts: dict[int, float] | None = None,
) -> tuple[dict[str, np.ndarray], float, float]:
    """Solve exact sparse Sequence-Form Maxmargin / Reach-Maxmargin / General-Sum Safe LP."""
    opp = 1 - player
    sf = sub_efg.to_sequence_form()
    if player == 0:
        E_p, e_p = sf.E, sf.e
        F_o = sf.F
        A_p = sf.A.tocsc()
        B_o = sf.B.tocsc()
        n_p, n_o = sf.num_seq_p0, sf.num_seq_p1
        m_p, m_o = E_p.shape[0], F_o.shape[0]
    else:
        E_p, e_p = sf.F, sf.f
        F_o = sf.E
        A_p = sf.B.T.tocsc()
        B_o = sf.A.T.tocsc()
        n_p, n_o = sf.num_seq_p1, sf.num_seq_p0
        m_p, m_o = E_p.shape[0], F_o.shape[0]

    # Map active_k -> dual row index in q
    row_of_k: dict[int, int] = {}
    for k in active_k:
        iset = sub_efg.infoset_map[entry_iset_names[k]]
        row_of_k[k] = 1 + iset.local_idx

    b_k = {k: alt_values[k] / Z for k in active_k}
    w_k = {k: max(class_weights[k] / Z, 1e-12) for k in active_k}

    # Variables: [x (n_p), q (m_o), M (1)]
    off_x = 0
    off_q = n_p
    off_M = n_p + m_o
    n_vars = n_p + m_o + 1

    scale = max(1.0, sub_efg.payoff_scale[opp], sub_efg.payoff_scale[player])
    q_cap = 200.0 * scale
    tol_cap = 1e-11 * scale

    # Objective (minimize c^T var):
    # For reach_maxmargin: active BR-entering classes (trunk_gift == 0) drive full-game exploitability
    # directly, so push M strictly on active BR classes while keeping hard safety caps on all classes
    # (and minimizing weighted sum of active-BR q_entry_k).
    br_entering_k: list[int] = active_k
    if mode == "reach_maxmargin" and trunk_gifts is not None:
        zero_gift = [k for k in active_k if trunk_gifts.get(k, 0.0) <= 1e-12 * scale]
        if zero_gift:
            br_entering_k = zero_gift

    c = np.zeros(n_vars, dtype=np.float64)
    if mode == "maxmargin":
        c[off_M] = -1.0
        for k in active_k:
            c[off_q + row_of_k[k]] = 1e-3  # minimize q_entry_k => maximize sum of gifts
    elif mode == "reach_maxmargin":
        # Exact full-game exploitability descent over active BR-entering classes:
        # sum_{k in BR} Z * q_entry_k IS the exact full-game BR contribution of this subgame!
        # Secondary terms maximize minimum margin M and gently push down non-BR classes too.
        c[off_M] = -0.05
        br_set = set(br_entering_k)
        for k in active_k:
            if k in br_set:
                c[off_q + row_of_k[k]] = 1.0
            else:
                c[off_q + row_of_k[k]] = 0.05
    else:
        # general_sum_safe: maximize player's own subgame EV against opponent blueprint + safety tie-break
        assert opp_bp_sub_plan is not None
        own_ev_vec = np.asarray(A_p @ opp_bp_sub_plan, dtype=np.float64).ravel()
        c[off_x : off_x + n_p] = -own_ev_vec
        c[off_M] = -1e-4
        for k in active_k:
            c[off_q + row_of_k[k]] = 1e-5

    # Equalities: E_p x = e_p
    A_eq = sparse.hstack(
        [E_p, sparse.csc_matrix((m_p, m_o + 1), dtype=np.float64)],
        format="csc",
    )
    b_eq = e_p

    # Inequalities:
    # 1. Dual BR feasibility for opponent inside subgame: B_o^T x - F_o^T q <= 0
    A_ub_dual = sparse.hstack(
        [B_o.T.tocsc(), -F_o.T.tocsc(), sparse.csc_matrix((n_o, 1), dtype=np.float64)],
        format="csc",
    )
    b_ub_dual = np.zeros(n_o, dtype=np.float64)

    # 2. Margin inequalities: q[row_k] + w_k * M <= b_k   for each k in br_entering_k
    # 3. Hard safety cap:     q[row_k] <= b_k + tol_cap   for EVERY active k
    nm = len(br_entering_k)
    nk = len(active_k)
    rows_m: list[int] = []
    cols_m: list[int] = []
    vals_m: list[float] = []
    b_ub_m = np.zeros(nm, dtype=np.float64)
    for idx, k in enumerate(br_entering_k):
        rk = row_of_k[k]
        rows_m.extend([idx, idx])
        cols_m.extend([off_q + rk, off_M])
        vals_m.extend([1.0, w_k[k]])
        b_ub_m[idx] = b_k[k]

    rows_c: list[int] = []
    cols_c: list[int] = []
    vals_c: list[float] = []
    b_ub_c = np.zeros(nk, dtype=np.float64)
    for idx, k in enumerate(active_k):
        rk = row_of_k[k]
        rows_c.append(idx)
        cols_c.append(off_q + rk)
        vals_c.append(1.0)
        b_ub_c[idx] = b_k[k] + tol_cap

    A_ub_m = sparse.csc_matrix((vals_m, (rows_m, cols_m)), shape=(nm, n_vars), dtype=np.float64)
    A_ub_c = sparse.csc_matrix((vals_c, (rows_c, cols_c)), shape=(nk, n_vars), dtype=np.float64)

    A_ub = sparse.vstack([A_ub_dual, A_ub_m, A_ub_c], format="csc")
    b_ub = np.concatenate([b_ub_dual, b_ub_m, b_ub_c])

    bounds = (
        [(0.0, 1.0) for _ in range(n_p)]
        + [(-q_cap, q_cap) for _ in range(m_o)]
        + [(-q_cap, q_cap)]
    )

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    if not res.success or res.x is None:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"Safe subgame LP ({mode}) failed: {res.message}")

    x_sol = np.maximum(res.x[off_x : off_x + n_p], 0.0)
    q_sol = res.x[off_q : off_q + m_o]
    min_margin = float(res.x[off_M])
    total_gift = sum(Z * (b_k[k] - float(q_sol[row_of_k[k]])) for k in active_k)

    sub_strat = sub_efg.realization_to_behavioral(player, x_sol)
    return sub_strat, min_margin, total_gift


def solve_subgame(
    game: ExtensiveFormGame,
    subgame: PublicSubgame,
    blueprint: StrategyProfile,
    player: int = 0,
    method: SubgameMethod = "reach_maxmargin",
) -> SubgameResolveResult:
    """Solve an imperfect-information public subgame and certify full-game safety mathematically."""
    if player not in (0, 1):
        raise ValueError(f"player must be 0 or 1, got {player!r}.")
    if method not in ("unsafe", "resolve", "maxmargin", "reach_maxmargin", "general_sum_safe"):
        raise ValueError(f"Unsupported subgame method: {method!r}.")

    t0 = time.perf_counter()
    opp = 1 - player

    # Pre-resolve full-game blueprint certification
    bp_cert = game.certify_exploitability(blueprint)
    bp_opp_br = bp_cert.br_ev_p1 if opp == 1 else bp_cert.br_ev_p0
    bp_p_ev = bp_cert.ev_p0 if player == 0 else bp_cert.ev_p1
    bp_p_exp = _player_exploitability(game, player, bp_opp_br, bp_cert)

    meta = _compute_entry_metadata_and_gifts(game, subgame, player, blueprint)
    v_alt_sub: dict[int, float] = meta["v_alt_sub"]
    trunk_gifts: dict[int, float] = meta["trunk_gifts"]
    total_trunk_gifts = float(sum(trunk_gifts.values()))

    min_margin = 0.0
    total_gift = 0.0

    if method == "unsafe":
        sub_efg, active_k, _, _, _ = _build_subgame_efg(game, subgame, player, meta, mode="bayesian_unsafe")
        if game.is_constant_sum:
            lp_res = solve_zero_sum_lp(sub_efg)
            sub_strat = lp_res.profile.p0 if player == 0 else lp_res.profile.p1
        else:
            prof_u, _, _ = solve_nash_auto(sub_efg, method="auto")
            sub_strat = prof_u.p0 if player == 0 else prof_u.p1
        num_classes = len(meta["classes"])

    elif method == "resolve":
        sub_efg, active_k, _, _, is_unreached = _build_subgame_efg(
            game, subgame, player, meta, mode="gadget", alt_values=v_alt_sub
        )
        if is_unreached:
            sub_efg_u, active_k, _, _, _ = _build_subgame_efg(
                game, subgame, player, meta, mode="entry_wrapped"
            )
            if game.is_constant_sum:
                lp_res = solve_zero_sum_lp(sub_efg_u)
                sub_strat = lp_res.profile.p0 if player == 0 else lp_res.profile.p1
            else:
                prof_u, _, _ = solve_nash_auto(sub_efg_u, method="auto")
                sub_strat = prof_u.p0 if player == 0 else prof_u.p1
        else:
            lp_res = solve_zero_sum_lp(sub_efg)
            sub_strat = lp_res.profile.p0 if player == 0 else lp_res.profile.p1
        num_classes = len(active_k)

    elif method in ("maxmargin", "reach_maxmargin", "general_sum_safe"):
        if method == "reach_maxmargin":
            eff_alt = {k: v_alt_sub[k] + trunk_gifts[k] for k in v_alt_sub}
        else:
            eff_alt = dict(v_alt_sub)

        sub_efg, active_k, Z, entry_names, is_unreached = _build_subgame_efg(
            game, subgame, player, meta, mode="entry_wrapped"
        )
        if is_unreached:
            if game.is_constant_sum:
                lp_res = solve_zero_sum_lp(sub_efg)
                sub_strat = lp_res.profile.p0 if player == 0 else lp_res.profile.p1
            else:
                prof_u, _, _ = solve_nash_auto(sub_efg, method="auto")
                sub_strat = prof_u.p0 if player == 0 else prof_u.p1
        else:
            opp_bp_sub_plan = None
            if method == "general_sum_safe":
                opp_bp_full = blueprint.p1 if opp == 1 else blueprint.p0
                opp_sub_strat: dict[str, np.ndarray] = {}
                for iset in sub_efg.infosets_by_player[opp]:
                    if iset.infoset_id.startswith("__ENTRY_OPP__:"):
                        opp_sub_strat[iset.infoset_id] = np.array([1.0], dtype=np.float64)
                    else:
                        opp_sub_strat[iset.infoset_id] = np.asarray(opp_bp_full[iset.infoset_id], dtype=np.float64)
                opp_bp_sub_plan = sub_efg.behavioral_to_realization(opp, opp_sub_strat)

            sub_strat, min_margin, total_gift = _solve_maxmargin_lp(
                sub_efg=sub_efg,
                player=player,
                active_k=active_k,
                Z=Z,
                entry_iset_names=entry_names,
                alt_values=eff_alt,
                class_weights=meta["class_weights"],
                class_opp_bp_reach=meta["class_opp_bp_reach"],
                mode=method,
                opp_bp_sub_plan=opp_bp_sub_plan,
                trunk_gifts=trunk_gifts,
            )
        num_classes = len(active_k)

    else:
        raise ValueError(f"Unhandled method {method!r}.")

    # Splice ONLY player's subgame infosets into a fresh copy of the full blueprint
    target_isets = set(subgame.infosets_p0 if player == 0 else subgame.infosets_p1)
    p0_new = {k: np.array(v, copy=True) for k, v in blueprint.p0.items()}
    p1_new = {k: np.array(v, copy=True) for k, v in blueprint.p1.items()}
    sub_strat_clean: dict[str, np.ndarray] = {}
    for iid in target_isets:
        if iid in sub_strat:
            arr = np.array(sub_strat[iid], dtype=np.float64, copy=True)
            sub_strat_clean[iid] = arr
            if player == 0:
                p0_new[iid] = arr
            else:
                p1_new[iid] = arr

    spliced = StrategyProfile(p0=p0_new, p1=p1_new)
    res_cert = game.certify_exploitability(spliced)
    res_opp_br = res_cert.br_ev_p1 if opp == 1 else res_cert.br_ev_p0
    res_p_ev = res_cert.ev_p0 if player == 0 else res_cert.ev_p1
    res_p_exp = _player_exploitability(game, player, res_opp_br, res_cert)

    exp_delta = res_p_exp - bp_p_exp
    denom = bp_p_exp if bp_p_exp > 1e-12 else 1.0
    red_pct = ((bp_p_exp - res_p_exp) / denom) * 100.0 if bp_p_exp > 1e-12 else 0.0
    scale = max(1.0, game.payoff_scale[opp], game.payoff_scale[player])
    safety_ok = bool(res_opp_br <= bp_opp_br + 1e-7 * scale)

    payload = {
        "game_name": game.name,
        "game_sha256": game.game_sha256,
        "subgame_id": subgame.subgame_id,
        "player": player,
        "method": method,
        "bp_opp_br": round(bp_opp_br, 10),
        "res_opp_br": round(res_opp_br, 10),
        "bp_exp": round(bp_p_exp, 10),
        "res_exp": round(res_p_exp, 10),
        "safety_ok": safety_ok,
    }
    sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    return SubgameResolveResult(
        game_name=game.name,
        subgame_id=subgame.subgame_id,
        player=player,
        method=method,
        elapsed_seconds=time.perf_counter() - t0,
        num_subgame_nodes=len(subgame.subgame_nodes),
        num_opponent_entry_classes=num_classes,
        blueprint_opp_br_ev=bp_opp_br,
        resolved_opp_br_ev=res_opp_br,
        blueprint_player_exploitability=bp_p_exp,
        resolved_player_exploitability=res_p_exp,
        exploitability_delta=exp_delta,
        exploitability_reduction_pct=red_pct,
        blueprint_player_ev_vs_bp=bp_p_ev,
        resolved_player_ev_vs_bp=res_p_ev,
        min_safety_margin=min_margin,
        total_gift_margin=total_gift,
        total_trunk_reach_gifts=total_trunk_gifts,
        safety_theorem_verified=safety_ok,
        spliced_profile=spliced,
        subgame_strategy=sub_strat_clean,
        certificate_sha256=sha,
    )


def _player_exploitability(
    game: ExtensiveFormGame,
    player: int,
    opp_br_ev: float,
    cert: Any,
) -> float:
    """In constant-sum games, exact player exploitability = opp_br_ev - v_opp^* (or delta_opp if exact NE);
    in general-sum games, opponent best-response deviation delta_opp."""
    opp = 1 - player
    if game.is_constant_sum:
        # Compute exact game value once on demand? Use cert.delta_opp if opp is Nash,
        # or better: for zero/constant-sum, delta_opp = opp_br_ev - ev_opp >= 0.
        # Notice: exact minimax exploitability of player p alone is opp_br_ev - v_opp^*,
        # which for an arbitrary strategy profile equals max(0, opp_br_ev - v_opp^*).
        if not hasattr(game, "_cached_minimax_values"):
            lp = solve_zero_sum_lp(game)
            setattr(game, "_cached_minimax_values", (lp.game_value_p0, lp.game_value_p1))
        v0_star, v1_star = getattr(game, "_cached_minimax_values")
        v_opp_star = v1_star if opp == 1 else v0_star
        return max(0.0, float(opp_br_ev - v_opp_star))
    return float(cert.delta_p1 if opp == 1 else cert.delta_p0)


def lift_coarse_strategy_to_fine_game(
    coarse_game: ExtensiveFormGame,
    fine_game: ExtensiveFormGame,
    coarse_profile: StrategyProfile,
) -> StrategyProfile:
    """Lift a coarse-action blueprint StrategyProfile into a finer-action game (0 prob on new actions)."""
    def _lift_player(p: int, c_strat: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        c_map = {iset.infoset_id: iset for iset in coarse_game.infosets_by_player[p]}
        for f_iset in fine_game.infosets_by_player[p]:
            iid = f_iset.infoset_id
            if iid in c_map:
                c_iset = c_map[iid]
                c_probs = c_strat[iid]
                act_to_p = {a: float(c_probs[i]) for i, a in enumerate(c_iset.actions)}
                arr = np.array([act_to_p.get(a, 0.0) for a in f_iset.actions], dtype=np.float64)
                s = float(arr.sum())
                out[iid] = (arr / s) if s > 1e-12 else np.full(len(f_iset.actions), 1.0 / len(f_iset.actions))
            else:
                out[iid] = np.full(len(f_iset.actions), 1.0 / len(f_iset.actions), dtype=np.float64)
        return out

    return StrategyProfile(
        p0=_lift_player(0, coarse_profile.p0),
        p1=_lift_player(1, coarse_profile.p1),
    )


def solve_refined_action_subgame(
    coarse_game: ExtensiveFormGame,
    fine_game: ExtensiveFormGame,
    coarse_blueprint: StrategyProfile,
    fine_subgame: PublicSubgame,
    player: int = 0,
    method: SubgameMethod = "reach_maxmargin",
) -> SubgameResolveResult:
    """Nested Fine-Action Subgame Solving: lift a coarse-action blueprint into `fine_game` and
    safely re-solve `fine_subgame` with newly unlocked fine-grained actions."""
    lifted = lift_coarse_strategy_to_fine_game(coarse_game, fine_game, coarse_blueprint)
    return solve_subgame(fine_game, fine_subgame, lifted, player=player, method=method)


def build_burch_unsafe_subgame_counterexample() -> tuple[ExtensiveFormGame, StrategyProfile, PublicSubgame]:
    """Canonical Burch-Johanson-Bowling (2014) / Brown-Sandholm (2017) Unsafe-vs-Safe Subgame Counterexample.

    Structure:
      - Chance deals Opponent (P1) private state t in {L, R} (50/50).
      - Trunk: P1 sees t and chooses `Opt_Out` (payoffs (-1, +1)) or `Enter` (enters Subgame S).
      - Subgame S: P0 does NOT know t (single infoset `P0:sub`) and chooses `Guess_L` or `Guess_R`:
          * t=L: Guess_L -> (+2, -2), Guess_R -> (-4, +4)
          * t=R: Guess_L -> (-4, +4), Guess_R -> (+2, -2)
      - Exact Nash equilibrium value: v0* = -1.0, v1* = +1.0 (P0 plays 50/50 Guess_L/Guess_R).
      - Imperfect Blueprint: P0 plays (0.60 Guess_L, 0.40 Guess_R), P1 plays (L -> Opt_Out, R -> Enter).
        * Blueprint P0 exploitability = 0.30.
        * Unsafe Bayesian Subgame Solving sees only t=R entering -> picks 100% Guess_R ->
          P0 exploitability EXPLODES 0.30 -> 1.50 (+400% worse!).
        * Unadjusted Maxmargin preserves 0.30 (safe, zero increase).
        * Brown-Sandholm Reach-Maxmargin unlocks trunk gift g(L)=0.30 -> recovers EXACT 0.000000 Nash!
    """
    b = GameBuilder(
        name="burch_unsafe_subgame_counterexample",
        metadata={
            "reference": "Burch, Johanson & Bowling (2014); Brown & Sandholm (2017, NeurIPS)",
            "exact_value_p0": -1.0,
        },
    )
    root = b.reserve()

    # Subgame nodes for t=L and t=R
    l_gl = b.add_terminal(2.0, -2.0)
    l_gr = b.add_terminal(-4.0, 4.0)
    sub_l = b.add_decision(0, "P0:sub", [("Guess_L", l_gl), ("Guess_R", l_gr)])

    r_gl = b.add_terminal(-4.0, 4.0)
    r_gr = b.add_terminal(2.0, -2.0)
    sub_r = b.add_decision(0, "P0:sub", [("Guess_L", r_gl), ("Guess_R", r_gr)])

    opt_l = b.add_terminal(-1.0, 1.0)
    opt_r = b.add_terminal(-1.0, 1.0)
    p1_l = b.add_decision(1, "P1:L", [("Opt_Out", opt_l), ("Enter", sub_l)])
    p1_r = b.add_decision(1, "P1:R", [("Opt_Out", opt_r), ("Enter", sub_r)])

    b.add_chance([(0.5, p1_l), (0.5, p1_r)], labels=["L", "R"], node_id=root)
    game = b.compile(root_id=root)

    # Imperfect blueprint where t=L opts out (+1 > +0.4) and t=R enters (+1.6 > +1)
    blueprint = StrategyProfile(
        p0={"P0:sub": np.array([0.60, 0.40], dtype=np.float64)},
        p1={
            "P1:L": np.array([1.0, 0.0], dtype=np.float64),
            "P1:R": np.array([0.0, 1.0], dtype=np.float64),
        },
    )
    subgame = extract_public_subgame(game, entry_nodes=[sub_l, sub_r], subgame_id="burch_subgame_S")
    return game, blueprint, subgame
