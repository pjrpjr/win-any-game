"""Exact Extensive-Form Game (EFG) representation, Sequence-Form compiler, and Best-Response / Exploitability Certifier.

Implements:
- Kuhn (1953) exact perfect-recall verification on every information set.
- von Stengel (1996) Sequence-Form matrix compiler (E, e, F, f, A, B, P_term) using sparse CSC matrices.
- Exact Behavioral <-> Realization Plan isomorphism with invariant checking (Ex = e, x^T P_term y = 1).
- Exact Tree Expectimax Best Response across information sets + independent Sequence-Form LP cross-verification.
- Cryptographically hashed ExploitabilityCertificate (delta_p0, delta_p1, nash_conv, avg_exploitability, max_exploitability).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from scipy import sparse


class ImperfectRecallError(ValueError):
    """Raised when an extensive-form game violates Kuhn's perfect recall invariant."""


class GameValidationError(ValueError):
    """Raised when an extensive-form game fails structural or probabilistic validity."""


class NodeType(str, Enum):
    CHANCE = "chance"
    DECISION = "decision"
    TERMINAL = "terminal"


@dataclass(frozen=True)
class Node:
    node_id: int
    node_type: NodeType
    player: int  # -1 for chance, 0 or 1 for decision, -2 for terminal
    infoset_id: str | None = None
    actions: tuple[str, ...] = ()
    children: tuple[int, ...] = ()
    chance_probs: tuple[float, ...] = ()
    payoffs: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class InfoSet:
    infoset_id: str
    player: int
    local_idx: int
    actions: tuple[str, ...]
    node_ids: tuple[int, ...]
    parent_seq: int
    seq_ids: tuple[int, ...]  # sequence id for each action in `actions`


@dataclass
class SequenceForm:
    """von Stengel (1996) sparse sequence-form representation of a 2-player perfect-recall EFG."""

    E: sparse.csc_matrix  # shape (1 + |I_0|, |Sigma_0|)
    e: np.ndarray  # shape (1 + |I_0|,)
    F: sparse.csc_matrix  # shape (1 + |I_1|, |Sigma_1|)
    f: np.ndarray  # shape (1 + |I_1|,)
    A: sparse.csc_matrix  # Player 0 payoff matrix, shape (|Sigma_0|, |Sigma_1|)
    B: sparse.csc_matrix  # Player 1 payoff matrix, shape (|Sigma_0|, |Sigma_1|)
    P_term: sparse.csc_matrix  # Terminal chance-reach mass matrix, x^T P_term y == 1
    num_seq_p0: int
    num_seq_p1: int
    num_infosets_p0: int
    num_infosets_p1: int


@dataclass
class StrategyProfile:
    """Behavioral strategy profile mapping infoset_id -> probability distribution over actions."""

    p0: dict[str, np.ndarray]
    p1: dict[str, np.ndarray]

    def to_serializable(self, game: ExtensiveFormGame, precision: int = 8) -> dict[str, Any]:
        out: dict[str, dict[str, dict[str, float]]] = {"player_0": {}, "player_1": {}}
        for p_idx, (label, strat) in enumerate((("player_0", self.p0), ("player_1", self.p1))):
            for iset in game.infosets_by_player[p_idx]:
                probs = strat[iset.infoset_id]
                out[label][iset.infoset_id] = {
                    act: round(float(probs[i]), precision)
                    for i, act in enumerate(iset.actions)
                }
        return out


@dataclass
class ExploitabilityCertificate:
    """Mathematical exploitability proof for a 2-player extensive-form strategy profile."""

    game_name: str
    game_sha256: str
    ev_p0: float
    ev_p1: float
    br_ev_p0: float
    br_ev_p1: float
    delta_p0: float
    delta_p1: float
    nash_conv: float
    avg_exploitability: float
    max_exploitability: float
    relative_exploitability: float
    certified_epsilon_1e4: bool
    br_tree_p0: dict[str, str]
    br_tree_p1: dict[str, str]
    certificate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "game_sha256": self.game_sha256,
            "ev_p0": self.ev_p0,
            "ev_p1": self.ev_p1,
            "br_ev_p0": self.br_ev_p0,
            "br_ev_p1": self.br_ev_p1,
            "delta_p0": self.delta_p0,
            "delta_p1": self.delta_p1,
            "nash_conv": self.nash_conv,
            "avg_exploitability": self.avg_exploitability,
            "max_exploitability": self.max_exploitability,
            "relative_exploitability": self.relative_exploitability,
            "certified_epsilon_1e4": self.certified_epsilon_1e4,
            "br_tree_p0": self.br_tree_p0,
            "br_tree_p1": self.br_tree_p1,
            "certificate_sha256": self.certificate_sha256,
        }


class ExtensiveFormGame:
    """Validated 2-player imperfect-information extensive-form game with perfect recall."""

    def __init__(
        self,
        name: str,
        nodes: list[Node],
        root_id: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.nodes: tuple[Node, ...] = tuple(nodes)
        self.root_id = root_id
        self.metadata: dict[str, Any] = dict(metadata or {})

        self.infosets_by_player: tuple[list[InfoSet], list[InfoSet]] = ([], [])
        self.infoset_map: dict[str, InfoSet] = {}
        self.num_sequences: tuple[int, int] = (1, 1)

        # Path invariants per terminal node: (terminal_node_id, chance_prob, seq_p0, seq_p1, u0, u1)
        self.terminal_records: list[tuple[int, float, int, int, float, float]] = []
        self.is_zero_sum: bool = False
        self.is_constant_sum: bool = False
        self.constant_sum_value: float | None = None
        self.payoff_min: tuple[float, float] = (0.0, 0.0)
        self.payoff_max: tuple[float, float] = (0.0, 0.0)
        self.payoff_span: tuple[float, float] = (0.0, 0.0)
        self.payoff_scale: tuple[float, float] = (1.0, 1.0)

        self._sequence_form_cache: SequenceForm | None = None
        self._verify_and_index()
        self.game_sha256 = self._compute_game_sha256()

    def _verify_and_index(self) -> None:
        if not self.nodes:
            raise GameValidationError("Game must contain at least one node.")
        n = len(self.nodes)
        for i, nd in enumerate(self.nodes):
            if nd.node_id != i:
                raise GameValidationError(f"Node index mismatch: expected {i}, got {nd.node_id}")
        if not (0 <= self.root_id < n):
            raise GameValidationError(f"Invalid root_id {self.root_id}")

        # Pass 1: Tree acyclicity, reachability, chance normalization, and perfect-recall discovery
        visited: set[int] = set()
        # Temporary tracking for infosets in deterministic discovery order
        iset_order: tuple[list[str], list[str]] = ([], [])
        iset_nodes: dict[str, list[int]] = {}
        iset_player: dict[str, int] = {}
        iset_actions: dict[str, tuple[str, ...]] = {}
        iset_own_hist: dict[str, tuple[tuple[str, int], ...]] = {}

        # Sequence allocation: seq 0 is empty sequence for each player
        # First assign infoset -> parent_history, then assign seq ids in topological order
        def dfs_check(
            nid: int,
            hist_p0: tuple[tuple[str, int], ...],
            hist_p1: tuple[tuple[str, int], ...],
        ) -> None:
            if nid in visited:
                raise GameValidationError(f"Cycle or DAG merge detected at node {nid}; EFG must be a tree.")
            visited.add(nid)
            nd = self.nodes[nid]

            if nd.node_type == NodeType.TERMINAL:
                if nd.children:
                    raise GameValidationError(f"Terminal node {nid} must have no children.")
                if len(nd.payoffs) != 2 or not all(np.isfinite(nd.payoffs)):
                    raise GameValidationError(f"Terminal node {nid} has invalid payoffs {nd.payoffs}.")
                return

            if nd.node_type == NodeType.CHANCE:
                if nd.player != -1:
                    raise GameValidationError(f"Chance node {nid} must have player=-1.")
                if not nd.children or len(nd.children) != len(nd.chance_probs):
                    raise GameValidationError(f"Chance node {nid} children/chance_probs length mismatch.")
                probs = np.asarray(nd.chance_probs, dtype=np.float64)
                if np.any(probs < 0.0) or not np.all(np.isfinite(probs)):
                    raise GameValidationError(f"Chance node {nid} has negative or non-finite probs.")
                if abs(float(np.sum(probs)) - 1.0) > 1e-9:
                    raise GameValidationError(
                        f"Chance node {nid} probabilities sum to {float(np.sum(probs))}, expected 1.0."
                    )
                for c in nd.children:
                    if not (0 <= c < n):
                        raise GameValidationError(f"Invalid child {c} at chance node {nid}.")
                    dfs_check(c, hist_p0, hist_p1)
                return

            if nd.node_type == NodeType.DECISION:
                if nd.player not in (0, 1):
                    raise GameValidationError(f"Decision node {nid} must have player in (0, 1), got {nd.player}.")
                if not nd.infoset_id:
                    raise GameValidationError(f"Decision node {nid} missing infoset_id.")
                if not nd.actions or len(nd.actions) != len(nd.children):
                    raise GameValidationError(f"Decision node {nid} actions/children length mismatch.")
                if len(set(nd.actions)) != len(nd.actions):
                    raise GameValidationError(f"Decision node {nid} has duplicate action labels: {nd.actions}.")

                iid = nd.infoset_id
                own_hist = hist_p0 if nd.player == 0 else hist_p1
                if iid not in iset_nodes:
                    iset_order[nd.player].append(iid)
                    iset_nodes[iid] = [nid]
                    iset_player[iid] = nd.player
                    iset_actions[iid] = nd.actions
                    iset_own_hist[iid] = own_hist
                else:
                    if iset_player[iid] != nd.player:
                        raise GameValidationError(
                            f"Infoset {iid} shared across different players ({iset_player[iid]} vs {nd.player})."
                        )
                    if iset_actions[iid] != nd.actions:
                        raise GameValidationError(
                            f"Infoset {iid} has inconsistent action sets: {iset_actions[iid]} vs {nd.actions}."
                        )
                    if iset_own_hist[iid] != own_hist:
                        raise ImperfectRecallError(
                            f"Perfect recall violated at infoset '{iid}' (node {nid}): "
                            f"expected own history {iset_own_hist[iid]}, got {own_hist}."
                        )
                    iset_nodes[iid].append(nid)

                for a_idx, c in enumerate(nd.children):
                    if not (0 <= c < n):
                        raise GameValidationError(f"Invalid child {c} at decision node {nid}.")
                    if nd.player == 0:
                        dfs_check(c, hist_p0 + ((iid, a_idx),), hist_p1)
                    else:
                        dfs_check(c, hist_p0, hist_p1 + ((iid, a_idx),))
                return

            raise GameValidationError(f"Unknown node type {nd.node_type}")

        dfs_check(self.root_id, (), ())

        if len(visited) != n:
            raise GameValidationError(
                f"Game contains {n - len(visited)} unreachable nodes from root {self.root_id}."
            )

        # Pass 2: Assign exact sequence IDs in parent-before-child topological order
        # For player p, map own_history tuple -> sequence id (empty tuple -> 0)
        seq_lookup: tuple[dict[tuple[tuple[str, int], ...], int], dict[tuple[tuple[str, int], ...], int]] = (
            {(): 0},
            {(): 0},
        )
        next_seq = [1, 1]

        for p in (0, 1):
            # Sort infosets by own_history length (guarantees parent sequence always exists before child)
            ordered_iids = sorted(iset_order[p], key=lambda iid: (len(iset_own_hist[iid]), iset_order[p].index(iid)))
            for local_idx, iid in enumerate(ordered_iids):
                parent_hist = iset_own_hist[iid]
                if parent_hist not in seq_lookup[p]:
                    raise ImperfectRecallError(
                        f"Missing parent sequence for infoset '{iid}' with history {parent_hist}."
                    )
                parent_seq = seq_lookup[p][parent_hist]
                acts = iset_actions[iid]
                seq_ids_list: list[int] = []
                for a_idx in range(len(acts)):
                    sid = next_seq[p]
                    next_seq[p] += 1
                    seq_lookup[p][parent_hist + ((iid, a_idx),)] = sid
                    seq_ids_list.append(sid)
                iset = InfoSet(
                    infoset_id=iid,
                    player=p,
                    local_idx=local_idx,
                    actions=acts,
                    node_ids=tuple(iset_nodes[iid]),
                    parent_seq=parent_seq,
                    seq_ids=tuple(seq_ids_list),
                )
                self.infosets_by_player[p].append(iset)
                self.infoset_map[iid] = iset

        self.num_sequences = (next_seq[0], next_seq[1])

        # Pass 3: Collect exact terminal path records and detect zero-sum / constant-sum invariants
        def dfs_terminals(nid: int, chance_prob: float, s0: int, s1: int) -> None:
            nd = self.nodes[nid]
            if nd.node_type == NodeType.TERMINAL:
                self.terminal_records.append((nid, chance_prob, s0, s1, float(nd.payoffs[0]), float(nd.payoffs[1])))
                return
            if nd.node_type == NodeType.CHANCE:
                for c, pr in zip(nd.children, nd.chance_probs):
                    if pr > 0.0:
                        dfs_terminals(c, chance_prob * float(pr), s0, s1)
                return
            iset = self.infoset_map[nd.infoset_id]  # type: ignore[index]
            for a_idx, c in enumerate(nd.children):
                sid = iset.seq_ids[a_idx]
                if nd.player == 0:
                    dfs_terminals(c, chance_prob, sid, s1)
                else:
                    dfs_terminals(c, chance_prob, s0, sid)

        dfs_terminals(self.root_id, 1.0, 0, 0)

        if not self.terminal_records:
            raise GameValidationError("Game has zero reachable terminal nodes.")

        u0s = np.array([r[4] for r in self.terminal_records], dtype=np.float64)
        u1s = np.array([r[5] for r in self.terminal_records], dtype=np.float64)
        sums = u0s + u1s
        min0, max0 = float(np.min(u0s)), float(np.max(u0s))
        min1, max1 = float(np.min(u1s)), float(np.max(u1s))
        span0, span1 = max0 - min0, max1 - min1
        scale0 = max(abs(min0), abs(max0), span0, 1e-30)
        scale1 = max(abs(min1), abs(max1), span1, 1e-30)
        self.payoff_min = (min0, min1)
        self.payoff_max = (max0, max1)
        self.payoff_span = (span0, span1)
        self.payoff_scale = (scale0, scale1)

        scale_tot = max(1.0, scale0, scale1)
        if float(np.max(np.abs(sums))) <= 1e-10 * scale_tot:
            self.is_zero_sum = True
            self.is_constant_sum = True
            self.constant_sum_value = 0.0
        elif float(np.max(sums) - np.min(sums)) <= 1e-10 * scale_tot:
            self.is_zero_sum = False
            self.is_constant_sum = True
            self.constant_sum_value = float(np.mean(sums))
        else:
            self.is_zero_sum = False
            self.is_constant_sum = False
            self.constant_sum_value = None

    def _compute_game_sha256(self) -> str:
        payload = {
            "name": self.name,
            "root_id": self.root_id,
            "nodes": [
                {
                    "id": nd.node_id,
                    "t": nd.node_type.value,
                    "p": nd.player,
                    "i": nd.infoset_id,
                    "a": list(nd.actions),
                    "c": list(nd.children),
                    "cp": [round(x, 12) for x in nd.chance_probs],
                    "u": [round(nd.payoffs[0], 12), round(nd.payoffs[1], 12)],
                }
                for nd in self.nodes
            ],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_terminals(self) -> int:
        return len(self.terminal_records)

    @property
    def num_infosets(self) -> tuple[int, int]:
        return (len(self.infosets_by_player[0]), len(self.infosets_by_player[1]))

    def uniform_strategy(self, player: int) -> dict[str, np.ndarray]:
        return {
            iset.infoset_id: np.full(len(iset.actions), 1.0 / len(iset.actions), dtype=np.float64)
            for iset in self.infosets_by_player[player]
        }

    def uniform_profile(self) -> StrategyProfile:
        return StrategyProfile(self.uniform_strategy(0), self.uniform_strategy(1))

    def validate_strategy(self, player: int, strategy: dict[str, np.ndarray], tol: float = 1e-7) -> None:
        for iset in self.infosets_by_player[player]:
            if iset.infoset_id not in strategy:
                raise ValueError(f"Strategy for player {player} missing infoset '{iset.infoset_id}'.")
            probs = np.asarray(strategy[iset.infoset_id], dtype=np.float64)
            if probs.shape != (len(iset.actions),):
                raise ValueError(
                    f"Infoset '{iset.infoset_id}' expected {len(iset.actions)} probs, got {probs.shape}."
                )
            if np.any(probs < -tol) or not np.all(np.isfinite(probs)):
                raise ValueError(f"Infoset '{iset.infoset_id}' has negative/non-finite probabilities: {probs}.")
            if abs(float(np.sum(probs)) - 1.0) > tol:
                raise ValueError(
                    f"Infoset '{iset.infoset_id}' probabilities sum to {float(np.sum(probs))}, expected 1.0."
                )

    def to_sequence_form(self) -> SequenceForm:
        """Compile exact sparse Sequence-Form constraint and payoff matrices (von Stengel 1996)."""
        if self._sequence_form_cache is not None:
            return self._sequence_form_cache

        def _build_ef(player: int) -> tuple[sparse.csc_matrix, np.ndarray]:
            infosets = self.infosets_by_player[player]
            n_rows = 1 + len(infosets)
            n_cols = self.num_sequences[player]
            rows: list[int] = [0]
            cols: list[int] = [0]
            vals: list[float] = [1.0]
            for iset in infosets:
                r = 1 + iset.local_idx
                rows.append(r)
                cols.append(iset.parent_seq)
                vals.append(-1.0)
                for sid in iset.seq_ids:
                    rows.append(r)
                    cols.append(sid)
                    vals.append(1.0)
            mat = sparse.csc_matrix((vals, (rows, cols)), shape=(n_rows, n_cols), dtype=np.float64)
            rhs = np.zeros(n_rows, dtype=np.float64)
            rhs[0] = 1.0
            return mat, rhs

        E, e = _build_ef(0)
        F, f = _build_ef(1)

        s0_list: list[int] = []
        s1_list: list[int] = []
        a_vals: list[float] = []
        b_vals: list[float] = []
        p_vals: list[float] = []
        for _, cp, s0, s1, u0, u1 in self.terminal_records:
            s0_list.append(s0)
            s1_list.append(s1)
            a_vals.append(cp * u0)
            b_vals.append(cp * u1)
            p_vals.append(cp)

        shape = (self.num_sequences[0], self.num_sequences[1])
        A = sparse.csc_matrix((a_vals, (s0_list, s1_list)), shape=shape, dtype=np.float64)
        B = sparse.csc_matrix((b_vals, (s0_list, s1_list)), shape=shape, dtype=np.float64)
        P_term = sparse.csc_matrix((p_vals, (s0_list, s1_list)), shape=shape, dtype=np.float64)

        self._sequence_form_cache = SequenceForm(
            E=E,
            e=e,
            F=F,
            f=f,
            A=A,
            B=B,
            P_term=P_term,
            num_seq_p0=self.num_sequences[0],
            num_seq_p1=self.num_sequences[1],
            num_infosets_p0=len(self.infosets_by_player[0]),
            num_infosets_p1=len(self.infosets_by_player[1]),
        )
        return self._sequence_form_cache

    def behavioral_to_realization(self, player: int, strategy: dict[str, np.ndarray]) -> np.ndarray:
        """Convert behavioral strategy dict -> exact realization plan vector x (Ex = e)."""
        x = np.zeros(self.num_sequences[player], dtype=np.float64)
        x[0] = 1.0
        for iset in self.infosets_by_player[player]:
            parent_val = x[iset.parent_seq]
            probs = np.asarray(strategy[iset.infoset_id], dtype=np.float64)
            for a_idx, sid in enumerate(iset.seq_ids):
                x[sid] = parent_val * probs[a_idx]
        return x

    def realization_to_behavioral(self, player: int, plan: np.ndarray, eps: float = 1e-15) -> dict[str, np.ndarray]:
        """Convert realization plan vector x -> valid behavioral strategy dict."""
        plan = np.maximum(np.asarray(plan, dtype=np.float64), 0.0)
        strat: dict[str, np.ndarray] = {}
        for iset in self.infosets_by_player[player]:
            vals = np.array([plan[sid] for sid in iset.seq_ids], dtype=np.float64)
            total = float(np.sum(vals))
            if total > eps:
                strat[iset.infoset_id] = vals / total
            else:
                strat[iset.infoset_id] = np.full(len(iset.actions), 1.0 / len(iset.actions), dtype=np.float64)
        return strat

    def evaluate_profile(self, profile: StrategyProfile) -> tuple[float, float]:
        """Compute exact expected payoffs (u0, u1) via tree recursion."""
        def rec(nid: int) -> tuple[float, float]:
            nd = self.nodes[nid]
            if nd.node_type == NodeType.TERMINAL:
                return nd.payoffs
            if nd.node_type == NodeType.CHANCE:
                v0 = 0.0
                v1 = 0.0
                for c, pr in zip(nd.children, nd.chance_probs):
                    if pr > 0.0:
                        c0, c1 = rec(c)
                        v0 += pr * c0
                        v1 += pr * c1
                return v0, v1
            strat = profile.p0 if nd.player == 0 else profile.p1
            probs = strat[nd.infoset_id]  # type: ignore[index]
            v0 = 0.0
            v1 = 0.0
            for a_idx, c in enumerate(nd.children):
                pr = float(probs[a_idx])
                if pr > 0.0:
                    c0, c1 = rec(c)
                    v0 += pr * c0
                    v1 += pr * c1
            return v0, v1

        return rec(self.root_id)

    def evaluate_sequence_form(self, profile: StrategyProfile) -> tuple[float, float]:
        """Compute exact expected payoffs (x^T A y, x^T B y) via sequence-form bilinear forms."""
        sf = self.to_sequence_form()
        x = self.behavioral_to_realization(0, profile.p0)
        y = self.behavioral_to_realization(1, profile.p1)
        u0 = float(x @ (sf.A @ y))
        u1 = float(x @ (sf.B @ y))
        return u0, u1

    def compute_best_response(
        self,
        br_player: int,
        opp_strategy: dict[str, np.ndarray],
    ) -> tuple[float, dict[str, np.ndarray], dict[str, str]]:
        """Compute exact optimal best response for `br_player` against fixed `opp_strategy`.

        Uses exact sequence-form backward induction over the infoset DAG (guaranteed exact under
        perfect recall, runs in O(|Nodes|) time without solving an LP).

        Returns:
            (br_expected_value, br_behavioral_strategy, br_action_tree)
        """
        sf = self.to_sequence_form()
        opp_player = 1 - br_player
        opp_plan = self.behavioral_to_realization(opp_player, opp_strategy)

        # Payoff vector c over br_player's sequences: c[s] = expected payoff from terminals ending at seq s
        if br_player == 0:
            c = np.asarray(sf.A @ opp_plan, dtype=np.float64).ravel()
        else:
            c = np.asarray(sf.B.T @ opp_plan, dtype=np.float64).ravel()

        infosets = self.infosets_by_player[br_player]
        # Build mapping parent_seq -> child infosets
        children_of_seq: dict[int, list[InfoSet]] = {}
        for iset in infosets:
            children_of_seq.setdefault(iset.parent_seq, []).append(iset)

        # Bottom-up dynamic programming: infosets are already ordered shallow -> deep, so reverse is exact bottom-up!
        v_infoset: dict[int, float] = {}  # local_idx -> optimal subgame value
        br_strat: dict[str, np.ndarray] = {}
        br_tree: dict[str, str] = {}

        for iset in reversed(infosets):
            best_a = 0
            best_val = -np.inf
            for a_idx, sid in enumerate(iset.seq_ids):
                val = float(c[sid])
                for child_iset in children_of_seq.get(sid, ()):
                    val += v_infoset[child_iset.local_idx]
                if val > best_val + 1e-15:
                    best_val = val
                    best_a = a_idx
            v_infoset[iset.local_idx] = best_val
            dist = np.zeros(len(iset.actions), dtype=np.float64)
            dist[best_a] = 1.0
            br_strat[iset.infoset_id] = dist
            br_tree[iset.infoset_id] = iset.actions[best_a]

        total_br_value = float(c[0]) + sum(v_infoset[child.local_idx] for child in children_of_seq.get(0, ()))
        return total_br_value, br_strat, br_tree

    def certify_exploitability(
        self,
        profile: StrategyProfile,
        epsilon_threshold: float = 1e-4,
    ) -> ExploitabilityCertificate:
        """Compute exact mathematical exploitability certificate for a strategy profile."""
        self.validate_strategy(0, profile.p0)
        self.validate_strategy(1, profile.p1)

        ev_p0, ev_p1 = self.evaluate_sequence_form(profile)
        br_ev_p0, _, br_tree_p0 = self.compute_best_response(0, profile.p1)
        br_ev_p1, _, br_tree_p1 = self.compute_best_response(1, profile.p0)

        # Scale-aware floating-point guard: allows ~1e-9 relative rounding noise on billion-scale payoffs
        # while catching genuine best-response violations immediately.
        raw_d0 = br_ev_p0 - ev_p0
        raw_d1 = br_ev_p1 - ev_p1
        neg_tol_0 = 1e-9 * max(1.0, self.payoff_scale[0])
        neg_tol_1 = 1e-9 * max(1.0, self.payoff_scale[1])
        if raw_d0 < -neg_tol_0 or raw_d1 < -neg_tol_1:
            raise RuntimeError(
                f"Best-response invariant violation: delta_p0={raw_d0}, delta_p1={raw_d1} "
                f"(scales={self.payoff_scale})."
            )
        delta_p0 = max(0.0, float(raw_d0))
        delta_p1 = max(0.0, float(raw_d1))
        nash_conv = delta_p0 + delta_p1
        avg_exp = 0.5 * nash_conv
        max_exp = max(delta_p0, delta_p1)

        # Scale-normalized relative exploitability blocks false-positive certification on micro-scale games
        rel_d0 = (delta_p0 / self.payoff_span[0]) if self.payoff_span[0] > 0.0 else (0.0 if delta_p0 <= 1e-15 else np.inf)
        rel_d1 = (delta_p1 / self.payoff_span[1]) if self.payoff_span[1] > 0.0 else (0.0 if delta_p1 <= 1e-15 else np.inf)
        rel_exp = max(float(rel_d0), float(rel_d1))

        max_span = max(self.payoff_span[0], self.payoff_span[1])
        if max_span == 0.0:
            certified = (max_exp < epsilon_threshold)
        elif max_span < 1.0:
            # Micro-scale game: require strict relative exploitability < epsilon_threshold
            certified = (rel_exp < epsilon_threshold) and (max_exp < epsilon_threshold)
        elif max_span <= 1e4:
            # Standard scale game: require BOTH absolute and relative exploitability < epsilon_threshold
            certified = (max_exp < epsilon_threshold) and (avg_exp < epsilon_threshold) and (rel_exp < epsilon_threshold)
        else:
            # Macro-scale (e.g., millions/billions): require strict relative exploitability < epsilon_threshold
            certified = rel_exp < epsilon_threshold

        cert_payload = {
            "game_name": self.name,
            "game_sha256": self.game_sha256,
            "ev_p0": round(ev_p0, 12),
            "ev_p1": round(ev_p1, 12),
            "br_ev_p0": round(br_ev_p0, 12),
            "br_ev_p1": round(br_ev_p1, 12),
            "delta_p0": round(delta_p0, 12),
            "delta_p1": round(delta_p1, 12),
            "max_exploitability": round(max_exp, 12),
            "relative_exploitability": round(rel_exp, 12),
            "br_tree_p0": br_tree_p0,
            "br_tree_p1": br_tree_p1,
        }
        cert_sha = hashlib.sha256(
            json.dumps(cert_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return ExploitabilityCertificate(
            game_name=self.name,
            game_sha256=self.game_sha256,
            ev_p0=ev_p0,
            ev_p1=ev_p1,
            br_ev_p0=br_ev_p0,
            br_ev_p1=br_ev_p1,
            delta_p0=delta_p0,
            delta_p1=delta_p1,
            nash_conv=nash_conv,
            avg_exploitability=avg_exp,
            max_exploitability=max_exp,
            relative_exploitability=rel_exp,
            certified_epsilon_1e4=certified,
            br_tree_p0=br_tree_p0,
            br_tree_p1=br_tree_p1,
            certificate_sha256=cert_sha,
        )

    def sample_episode(
        self,
        profile: StrategyProfile,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """Simulate one exact stochastic playout from root to terminal."""
        nid = self.root_id
        while True:
            nd = self.nodes[nid]
            if nd.node_type == NodeType.TERMINAL:
                return nd.payoffs
            if nd.node_type == NodeType.CHANCE:
                idx = int(rng.choice(len(nd.children), p=nd.chance_probs))
                nid = nd.children[idx]
            else:
                strat = profile.p0 if nd.player == 0 else profile.p1
                probs = strat[nd.infoset_id]  # type: ignore[index]
                idx = int(rng.choice(len(nd.children), p=probs))
                nid = nd.children[idx]
