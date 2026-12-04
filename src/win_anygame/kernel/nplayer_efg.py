"""Exact N-Player (N >= 2) Perfect-Recall Extensive-Form Game Compiler & Correlated Equilibrium Certifier.

Implements:
- Kuhn (1953) exact perfect-recall verification across ALL N players (`ImperfectRecallError`).
- Deterministic topological Sequence-ID allocation per player p in {0, ..., N-1}.
- Vectorized exact evaluation of both product strategy profiles and arbitrary correlated
  joint behavioral distributions mu = sum_t w_t * prod_p sigma_p^(t) with ZERO sampling variance.
- Exact Tree-DP verification of the full correlated equilibrium hierarchy (von Stengel & Forges 2008;
  Farina, Celli, Marchesi & Gatti 2019; Celli et al. 2020):
    * NFCCE gap (Normal-Form Coarse Correlated Equilibrium: root unilateral deviation)
    * EFCCE gap (Extensive-Form Coarse Correlated Equilibrium: trigger-before-recommendation at any I)
    * EFCE gap  (Extensive-Form Correlated Equilibrium: trigger-after-recommendation at any (I, a))
    * Nash gap  (for product profiles T=1: exact NashConv = sum_p delta_p)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from win_anygame.kernel.efg import GameValidationError, ImperfectRecallError, NodeType


@dataclass(frozen=True)
class NPlayerNode:
    node_id: int
    node_type: NodeType
    player: int  # -1 chance, 0..N-1 decision, -2 terminal
    infoset_id: str | None = None
    actions: tuple[str, ...] = ()
    children: tuple[int, ...] = ()
    chance_probs: tuple[float, ...] = ()
    payoffs: tuple[float, ...] = ()


@dataclass(frozen=True)
class NPlayerInfoSet:
    infoset_id: str
    player: int
    local_idx: int
    actions: tuple[str, ...]
    node_ids: tuple[int, ...]
    parent_seq: int
    seq_ids: tuple[int, ...]


@dataclass
class NPlayerStrategyProfile:
    """Product behavioral strategy profile: strategies[p][infoset_id] -> prob vector."""

    strategies: tuple[dict[str, np.ndarray], ...]

    @property
    def num_players(self) -> int:
        return len(self.strategies)

    def to_serializable(self, game: NPlayerExtensiveFormGame, precision: int = 8) -> dict[str, Any]:
        out: dict[str, dict[str, dict[str, float]]] = {}
        for p in range(game.num_players):
            p_out: dict[str, dict[str, float]] = {}
            for iset in game.infosets_by_player[p]:
                probs = self.strategies[p][iset.infoset_id]
                p_out[iset.infoset_id] = {
                    act: round(float(probs[i]), precision)
                    for i, act in enumerate(iset.actions)
                }
            out[f"player_{p}"] = p_out
        return out


@dataclass
class JointCorrelatedDistribution:
    """Exact finite-support correlated joint distribution over N-player behavioral plans.

    Stored compactly as weights `weights` (shape (T,), sum=1) and per-player realization-plan
    matrices `plans[p]` (shape (T, |Sigma_p|)), enabling bit-exact O(T * |Terminals|) NFCCE,
    EFCCE, and EFCE certification with zero Monte Carlo variance.
    """

    weights: np.ndarray  # shape (T,), positive, sum == 1
    plans: tuple[np.ndarray, ...]  # plans[p] has shape (T, num_sequences[p])

    @property
    def num_players(self) -> int:
        return len(self.plans)

    @property
    def support_size(self) -> int:
        return int(self.weights.shape[0])

    @classmethod
    def from_profile(
        cls,
        game: NPlayerExtensiveFormGame,
        profile: NPlayerStrategyProfile,
    ) -> JointCorrelatedDistribution:
        plans = tuple(
            game.behavioral_to_realization(p, profile.strategies[p])[None, :]
            for p in range(game.num_players)
        )
        return cls(weights=np.array([1.0], dtype=np.float64), plans=plans)

    def marginal_average_profile(self, game: NPlayerExtensiveFormGame) -> NPlayerStrategyProfile:
        """Compute marginal time-averaged behavioral profile for each player independently."""
        strats: list[dict[str, np.ndarray]] = []
        for p in range(game.num_players):
            avg_plan = self.weights @ self.plans[p]
            strats.append(game.realization_to_behavioral(p, avg_plan))
        return NPlayerStrategyProfile(strategies=tuple(strats))


@dataclass
class NPlayerEquilibriumCertificate:
    """Bit-exact mathematical certificate for N-player NFCCE / EFCCE / EFCE / Nash equilibria."""

    game_name: str
    game_sha256: str
    num_players: int
    support_size: int
    ev_per_player: tuple[float, ...]
    social_welfare: float
    nfcce_gap_per_player: tuple[float, ...]
    efcce_gap_per_player: tuple[float, ...]
    efce_gap_per_player: tuple[float, ...]
    max_nfcce_gap: float
    max_efcce_gap: float
    max_efce_gap: float
    certified_nfcce_1e4: bool
    certified_efcce_1e4: bool
    certified_efce_1e4: bool
    certificate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_name": self.game_name,
            "game_sha256": self.game_sha256,
            "num_players": self.num_players,
            "support_size": self.support_size,
            "ev_per_player": [round(x, 8) for x in self.ev_per_player],
            "social_welfare": round(self.social_welfare, 8),
            "nfcce_gap_per_player": [round(x, 10) for x in self.nfcce_gap_per_player],
            "efcce_gap_per_player": [round(x, 10) for x in self.efcce_gap_per_player],
            "efce_gap_per_player": [round(x, 10) for x in self.efce_gap_per_player],
            "max_nfcce_gap": self.max_nfcce_gap,
            "max_efcce_gap": self.max_efcce_gap,
            "max_efce_gap": self.max_efce_gap,
            "certified_nfcce_1e4": self.certified_nfcce_1e4,
            "certified_efcce_1e4": self.certified_efcce_1e4,
            "certified_efce_1e4": self.certified_efce_1e4,
            "certificate_sha256": self.certificate_sha256,
        }


class NPlayerGameBuilder:
    """Ergonomic builder for validated N-player (N >= 2) perfect-recall extensive-form games."""

    def __init__(self, name: str, num_players: int, metadata: dict[str, Any] | None = None) -> None:
        if num_players < 2:
            raise GameValidationError(f"num_players must be >= 2, got {num_players}.")
        self.name = name
        self.num_players = num_players
        self.metadata = dict(metadata or {})
        self._nodes: list[NPlayerNode | None] = []

    def reserve(self) -> int:
        nid = len(self._nodes)
        self._nodes.append(None)
        return nid

    def _place(self, node: NPlayerNode, node_id: int | None) -> int:
        if node_id is None:
            nid = len(self._nodes)
            self._nodes.append(
                NPlayerNode(
                    node_id=nid,
                    node_type=node.node_type,
                    player=node.player,
                    infoset_id=node.infoset_id,
                    actions=node.actions,
                    children=node.children,
                    chance_probs=node.chance_probs,
                    payoffs=node.payoffs,
                )
            )
            return nid
        self._nodes[node_id] = NPlayerNode(
            node_id=node_id,
            node_type=node.node_type,
            player=node.player,
            infoset_id=node.infoset_id,
            actions=node.actions,
            children=node.children,
            chance_probs=node.chance_probs,
            payoffs=node.payoffs,
        )
        return node_id

    def add_terminal(self, payoffs: tuple[float, ...] | list[float], node_id: int | None = None) -> int:
        if len(payoffs) != self.num_players:
            raise GameValidationError(
                f"Expected {self.num_players} payoffs at terminal, got {len(payoffs)}."
            )
        nd = NPlayerNode(
            node_id=-1,
            node_type=NodeType.TERMINAL,
            player=-2,
            payoffs=tuple(float(v) for v in payoffs),
        )
        return self._place(nd, node_id)

    def add_chance(
        self,
        outcomes: list[tuple[float, int]],
        labels: list[str] | None = None,
        node_id: int | None = None,
    ) -> int:
        probs = tuple(float(p) for p, _ in outcomes)
        children = tuple(int(c) for _, c in outcomes)
        acts = tuple(labels) if labels is not None else tuple(f"c{i}" for i in range(len(outcomes)))
        nd = NPlayerNode(
            node_id=-1,
            node_type=NodeType.CHANCE,
            player=-1,
            actions=acts,
            children=children,
            chance_probs=probs,
        )
        return self._place(nd, node_id)

    def add_decision(
        self,
        player: int,
        infoset_id: str,
        actions_children: list[tuple[str, int]],
        node_id: int | None = None,
    ) -> int:
        acts = tuple(str(a) for a, _ in actions_children)
        children = tuple(int(c) for _, c in actions_children)
        nd = NPlayerNode(
            node_id=-1,
            node_type=NodeType.DECISION,
            player=int(player),
            infoset_id=str(infoset_id),
            actions=acts,
            children=children,
        )
        return self._place(nd, node_id)

    def compile(self, root_id: int = 0) -> NPlayerExtensiveFormGame:
        if any(nd is None for nd in self._nodes):
            missing = [i for i, nd in enumerate(self._nodes) if nd is None]
            raise GameValidationError(f"Unfilled reserved node IDs: {missing}")
        nodes = [nd for nd in self._nodes if nd is not None]
        return NPlayerExtensiveFormGame(
            name=self.name,
            num_players=self.num_players,
            nodes=nodes,
            root_id=root_id,
            metadata=self.metadata,
        )


class NPlayerExtensiveFormGame:
    """Validated N-player (N >= 2) imperfect-information extensive-form game with exact Kuhn perfect recall."""

    def __init__(
        self,
        name: str,
        num_players: int,
        nodes: list[NPlayerNode],
        root_id: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if num_players < 2:
            raise GameValidationError(f"num_players must be >= 2, got {num_players}.")
        self.name = name
        self.num_players = num_players
        self.nodes: tuple[NPlayerNode, ...] = tuple(nodes)
        self.root_id = root_id
        self.metadata: dict[str, Any] = dict(metadata or {})

        self.infosets_by_player: tuple[list[NPlayerInfoSet], ...] = tuple([] for _ in range(num_players))
        self.infoset_map: dict[str, NPlayerInfoSet] = {}
        self.num_sequences: tuple[int, ...] = tuple(1 for _ in range(num_players))

        # Pre-indexed sequence topology per player
        self.children_of_seq: tuple[list[list[int]], ...] = ()
        self.parent_iset_of_seq: tuple[dict[int, tuple[int, int]], ...] = ()  # seq -> (iset_local_idx, action_idx)
        self.ancestor_seqs_of_iset: tuple[list[tuple[int, ...]], ...] = ()
        self.desc_term_indices_of_iset: tuple[list[np.ndarray], ...] = ()
        self.desc_term_indices_of_seq: tuple[list[np.ndarray], ...] = ()

        # Vectorized terminal arrays
        self.terminal_records: list[tuple[int, float, tuple[int, ...], tuple[float, ...]]] = []
        self.term_cp: np.ndarray = np.empty(0, dtype=np.float64)
        self.term_seqs: np.ndarray = np.empty((num_players, 0), dtype=np.int64)
        self.term_u: np.ndarray = np.empty((num_players, 0), dtype=np.float64)

        self.is_zero_sum: bool = False
        self.payoff_min: tuple[float, ...] = ()
        self.payoff_max: tuple[float, ...] = ()
        self.payoff_span: tuple[float, ...] = ()
        self.payoff_scale: tuple[float, ...] = ()

        self._verify_and_index()
        self.game_sha256 = self._compute_game_sha256()

    def _verify_and_index(self) -> None:
        if not self.nodes:
            raise GameValidationError("Game must contain at least one node.")
        n = len(self.nodes)
        N = self.num_players
        for i, nd in enumerate(self.nodes):
            if nd.node_id != i:
                raise GameValidationError(f"Node index mismatch: expected {i}, got {nd.node_id}")
        if not (0 <= self.root_id < n):
            raise GameValidationError(f"Invalid root_id {self.root_id}")

        visited: set[int] = set()
        iset_order: list[list[str]] = [[] for _ in range(N)]
        iset_nodes: dict[str, list[int]] = {}
        iset_player: dict[str, int] = {}
        iset_actions: dict[str, tuple[str, ...]] = {}
        iset_own_hist: dict[str, tuple[tuple[str, int], ...]] = {}

        def dfs_check(nid: int, hists: tuple[tuple[tuple[str, int], ...], ...]) -> None:
            if nid in visited:
                raise GameValidationError(f"Cycle or DAG merge detected at node {nid}; EFG must be a tree.")
            visited.add(nid)
            nd = self.nodes[nid]

            if nd.node_type == NodeType.TERMINAL:
                if nd.children:
                    raise GameValidationError(f"Terminal node {nid} must have no children.")
                if len(nd.payoffs) != N or not all(np.isfinite(nd.payoffs)):
                    raise GameValidationError(f"Terminal node {nid} has invalid payoffs {nd.payoffs}.")
                return

            if nd.node_type == NodeType.CHANCE:
                if nd.player != -1:
                    raise GameValidationError(f"Chance node {nid} must have player=-1.")
                if not nd.children or len(nd.children) != len(nd.chance_probs):
                    raise GameValidationError(f"Chance node {nid} children/chance_probs mismatch.")
                probs = np.asarray(nd.chance_probs, dtype=np.float64)
                if np.any(probs < 0.0) or not np.all(np.isfinite(probs)):
                    raise GameValidationError(f"Chance node {nid} has negative/non-finite probs.")
                if abs(float(np.sum(probs)) - 1.0) > 1e-9:
                    raise GameValidationError(
                        f"Chance node {nid} probabilities sum to {float(np.sum(probs))}, expected 1.0."
                    )
                for c in nd.children:
                    if not (0 <= c < n):
                        raise GameValidationError(f"Invalid child {c} at chance node {nid}.")
                    dfs_check(c, hists)
                return

            if nd.node_type == NodeType.DECISION:
                if not (0 <= nd.player < N):
                    raise GameValidationError(f"Decision node {nid} has invalid player {nd.player} for N={N}.")
                if not nd.infoset_id:
                    raise GameValidationError(f"Decision node {nid} missing infoset_id.")
                if not nd.actions or len(nd.actions) != len(nd.children):
                    raise GameValidationError(f"Decision node {nid} actions/children mismatch.")
                if len(set(nd.actions)) != len(nd.actions):
                    raise GameValidationError(f"Decision node {nid} has duplicate action labels: {nd.actions}.")

                iid = nd.infoset_id
                p = nd.player
                own_hist = hists[p]
                if iid not in iset_nodes:
                    iset_order[p].append(iid)
                    iset_nodes[iid] = [nid]
                    iset_player[iid] = p
                    iset_actions[iid] = nd.actions
                    iset_own_hist[iid] = own_hist
                else:
                    if iset_player[iid] != p:
                        raise GameValidationError(
                            f"Infoset {iid} shared across different players ({iset_player[iid]} vs {p})."
                        )
                    if iset_actions[iid] != nd.actions:
                        raise GameValidationError(
                            f"Infoset {iid} has inconsistent actions: {iset_actions[iid]} vs {nd.actions}."
                        )
                    if iset_own_hist[iid] != own_hist:
                        raise ImperfectRecallError(
                            f"Perfect recall violated for player {p} at infoset '{iid}' (node {nid}): "
                            f"expected own history {iset_own_hist[iid]}, got {own_hist}."
                        )
                    iset_nodes[iid].append(nid)

                for a_idx, c in enumerate(nd.children):
                    if not (0 <= c < n):
                        raise GameValidationError(f"Invalid child {c} at decision node {nid}.")
                    new_hists = list(hists)
                    new_hists[p] = own_hist + ((iid, a_idx),)
                    dfs_check(c, tuple(new_hists))
                return

            raise GameValidationError(f"Unknown node type {nd.node_type}")

        dfs_check(self.root_id, tuple(() for _ in range(N)))

        if len(visited) != n:
            raise GameValidationError(f"Game contains {n - len(visited)} unreachable nodes from root {self.root_id}.")

        # Pass 2: Topological sequence-ID allocation per player
        seq_lookups: list[dict[tuple[tuple[str, int], ...], int]] = [{(): 0} for _ in range(N)]
        next_seqs = [1 for _ in range(N)]
        for p in range(N):
            ordered_iids = sorted(iset_order[p], key=lambda iid: (len(iset_own_hist[iid]), iset_order[p].index(iid)))
            for local_idx, iid in enumerate(ordered_iids):
                parent_hist = iset_own_hist[iid]
                if parent_hist not in seq_lookups[p]:
                    raise ImperfectRecallError(f"Missing parent sequence for infoset '{iid}'.")
                parent_seq = seq_lookups[p][parent_hist]
                acts = iset_actions[iid]
                sids: list[int] = []
                for a_idx in range(len(acts)):
                    sid = next_seqs[p]
                    next_seqs[p] += 1
                    seq_lookups[p][parent_hist + ((iid, a_idx),)] = sid
                    sids.append(sid)
                iset = NPlayerInfoSet(
                    infoset_id=iid,
                    player=p,
                    local_idx=local_idx,
                    actions=acts,
                    node_ids=tuple(iset_nodes[iid]),
                    parent_seq=parent_seq,
                    seq_ids=tuple(sids),
                )
                self.infosets_by_player[p].append(iset)
                self.infoset_map[iid] = iset

        self.num_sequences = tuple(next_seqs)

        # Pre-index sequence parent/child relationships
        ch_of_seq: list[list[list[int]]] = [[[] for _ in range(next_seqs[p])] for p in range(N)]
        par_iset_of_seq: list[dict[int, tuple[int, int]]] = [{} for _ in range(N)]
        anc_seqs: list[list[tuple[int, ...]]] = [[] for _ in range(N)]

        for p in range(N):
            for iset in self.infosets_by_player[p]:
                ch_of_seq[p][iset.parent_seq].append(iset.local_idx)
                for a_idx, sid in enumerate(iset.seq_ids):
                    par_iset_of_seq[p][sid] = (iset.local_idx, a_idx)
            for iset in self.infosets_by_player[p]:
                chain: list[int] = []
                cur = iset.parent_seq
                while cur != 0:
                    chain.append(cur)
                    p_lidx, _ = par_iset_of_seq[p][cur]
                    cur = self.infosets_by_player[p][p_lidx].parent_seq
                chain.append(0)
                chain.reverse()
                anc_seqs[p].append(tuple(chain))

        self.children_of_seq = tuple(ch_of_seq)
        self.parent_iset_of_seq = tuple(par_iset_of_seq)
        self.ancestor_seqs_of_iset = tuple(anc_seqs)

        # Pass 3: Collect terminal records & vectorized arrays
        def dfs_terminals(nid: int, cp: float, seqs: list[int]) -> None:
            nd = self.nodes[nid]
            if nd.node_type == NodeType.TERMINAL:
                self.terminal_records.append((nid, cp, tuple(seqs), nd.payoffs))
                return
            if nd.node_type == NodeType.CHANCE:
                for c, pr in zip(nd.children, nd.chance_probs):
                    if pr > 0.0:
                        dfs_terminals(c, cp * float(pr), seqs)
                return
            iset = self.infoset_map[nd.infoset_id]  # type: ignore[index]
            p = nd.player
            old_s = seqs[p]
            for a_idx, c in enumerate(nd.children):
                seqs[p] = iset.seq_ids[a_idx]
                dfs_terminals(c, cp, seqs)
            seqs[p] = old_s

        dfs_terminals(self.root_id, 1.0, [0] * N)
        if not self.terminal_records:
            raise GameValidationError("Game has zero reachable terminal nodes.")

        M = len(self.terminal_records)
        self.term_cp = np.array([r[1] for r in self.terminal_records], dtype=np.float64)
        self.term_seqs = np.zeros((N, M), dtype=np.int64)
        self.term_u = np.zeros((N, M), dtype=np.float64)
        for m, (_, _, seqs_t, u_t) in enumerate(self.terminal_records):
            for p in range(N):
                self.term_seqs[p, m] = seqs_t[p]
                self.term_u[p, m] = u_t[p]

        # Pre-index descendant terminal indices for every sequence and every infoset (fast trigger DP!)
        desc_term_seq: list[list[np.ndarray]] = []
        desc_term_iset: list[list[np.ndarray]] = []
        for p in range(N):
            # Map each terminal to its sequence and all ancestor sequences of that sequence
            seq_to_terms: list[list[int]] = [[] for _ in range(next_seqs[p])]
            for m in range(M):
                cur = int(self.term_seqs[p, m])
                while True:
                    seq_to_terms[cur].append(m)
                    if cur == 0:
                        break
                    lidx, _ = par_iset_of_seq[p][cur]
                    cur = self.infosets_by_player[p][lidx].parent_seq
            seq_arrs = [np.array(lst, dtype=np.int64) for lst in seq_to_terms]
            desc_term_seq.append(seq_arrs)
            iset_arrs: list[np.ndarray] = []
            for iset in self.infosets_by_player[p]:
                parts = [seq_arrs[sid] for sid in iset.seq_ids if seq_arrs[sid].size > 0]
                iset_arrs.append(np.concatenate(parts) if parts else np.empty(0, dtype=np.int64))
            desc_term_iset.append(iset_arrs)

        self.desc_term_indices_of_seq = tuple(desc_term_seq)
        self.desc_term_indices_of_iset = tuple(desc_term_iset)

        # Payoff statistics & zero-sum detection
        pmin: list[float] = []
        pmax: list[float] = []
        pspan: list[float] = []
        pscale: list[float] = []
        for p in range(N):
            mn = float(np.min(self.term_u[p]))
            mx = float(np.max(self.term_u[p]))
            sp = mx - mn
            sc = max(abs(mn), abs(mx), sp, 1e-30)
            pmin.append(mn)
            pmax.append(mx)
            pspan.append(sp)
            pscale.append(sc)
        self.payoff_min = tuple(pmin)
        self.payoff_max = tuple(pmax)
        self.payoff_span = tuple(pspan)
        self.payoff_scale = tuple(pscale)

        sums = np.sum(self.term_u, axis=0)
        scale_tot = max(1.0, max(pscale))
        self.is_zero_sum = bool(float(np.max(np.abs(sums))) <= 1e-10 * scale_tot)

    def _compute_game_sha256(self) -> str:
        payload = {
            "name": self.name,
            "num_players": self.num_players,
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
                    "u": [round(v, 12) for v in nd.payoffs],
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
    def num_infosets(self) -> tuple[int, ...]:
        return tuple(len(self.infosets_by_player[p]) for p in range(self.num_players))

    def uniform_strategy(self, player: int) -> dict[str, np.ndarray]:
        return {
            iset.infoset_id: np.full(len(iset.actions), 1.0 / len(iset.actions), dtype=np.float64)
            for iset in self.infosets_by_player[player]
        }

    def uniform_profile(self) -> NPlayerStrategyProfile:
        return NPlayerStrategyProfile(tuple(self.uniform_strategy(p) for p in range(self.num_players)))

    def behavioral_to_realization(self, player: int, strategy: dict[str, np.ndarray]) -> np.ndarray:
        x = np.zeros(self.num_sequences[player], dtype=np.float64)
        x[0] = 1.0
        for iset in self.infosets_by_player[player]:
            par_v = x[iset.parent_seq]
            probs = np.asarray(strategy[iset.infoset_id], dtype=np.float64)
            for a_idx, sid in enumerate(iset.seq_ids):
                x[sid] = par_v * probs[a_idx]
        return x

    def realization_to_behavioral(
        self,
        player: int,
        plan: np.ndarray,
        eps: float = 1e-15,
    ) -> dict[str, np.ndarray]:
        plan = np.maximum(np.asarray(plan, dtype=np.float64), 0.0)
        strat: dict[str, np.ndarray] = {}
        for iset in self.infosets_by_player[player]:
            vals = np.array([plan[sid] for sid in iset.seq_ids], dtype=np.float64)
            tot = float(np.sum(vals))
            if tot > eps:
                strat[iset.infoset_id] = vals / tot
            else:
                strat[iset.infoset_id] = np.full(len(iset.actions), 1.0 / len(iset.actions), dtype=np.float64)
        return strat

    def evaluate_profile(self, profile: NPlayerStrategyProfile) -> tuple[float, ...]:
        plans = [self.behavioral_to_realization(p, profile.strategies[p]) for p in range(self.num_players)]
        reach = self.term_cp.copy()
        for p in range(self.num_players):
            reach *= plans[p][self.term_seqs[p]]
        return tuple(float(np.dot(reach, self.term_u[p])) for p in range(self.num_players))

    def _dp_best_response_all(self, player: int, seq_payoffs: np.ndarray) -> tuple[float, np.ndarray]:
        """Exact bottom-up infoset DP returning (total_br_value, v_iset array)."""
        isets = self.infosets_by_player[player]
        v_iset = np.zeros(len(isets), dtype=np.float64)
        ch_map = self.children_of_seq[player]
        for iset in reversed(isets):
            best = -np.inf
            for sid in iset.seq_ids:
                val = float(seq_payoffs[sid])
                for ch_idx in ch_map[sid]:
                    val += v_iset[ch_idx]
                if val > best:
                    best = val
            v_iset[iset.local_idx] = best
        tot = float(seq_payoffs[0]) + sum(float(v_iset[ch_idx]) for ch_idx in ch_map[0])
        return tot, v_iset

    def _dp_best_response_subtree(
        self,
        player: int,
        root_iset_idx: int,
        seq_payoffs: np.ndarray,
    ) -> float:
        """Exact bottom-up subtree DP rooted at infoset `root_iset_idx`."""
        isets = self.infosets_by_player[player]
        ch_map = self.children_of_seq[player]
        memo: dict[int, float] = {}

        def solve_iset(lidx: int) -> float:
            if lidx in memo:
                return memo[lidx]
            iset = isets[lidx]
            best = -np.inf
            for sid in iset.seq_ids:
                val = float(seq_payoffs[sid])
                for ch_idx in ch_map[sid]:
                    val += solve_iset(ch_idx)
                if val > best:
                    best = val
            memo[lidx] = best
            return best

        return solve_iset(root_iset_idx)

    def certify_correlated_equilibrium(
        self,
        dist: JointCorrelatedDistribution,
        epsilon_threshold: float = 1e-4,
    ) -> NPlayerEquilibriumCertificate:
        """Independently compute bit-exact NFCCE, EFCCE, and EFCE gaps for all N players."""
        N = self.num_players
        T = dist.support_size
        w = np.asarray(dist.weights, dtype=np.float64)
        if abs(float(np.sum(w)) - 1.0) > 1e-7 or np.any(w < -1e-12):
            raise ValueError(f"Correlated distribution weights invalid: sum={float(np.sum(w))}.")

        # Precompute per-component terminal reach product for each player: R[p, t, m] = plan_p[t, seq_p[m]]
        M = self.num_terminals
        # term_reach_p[p] has shape (T, M)
        term_reach_p = [dist.plans[p][:, self.term_seqs[p]] for p in range(N)]

        # Joint reach across all players + chance: shape (T, M)
        joint_all = np.broadcast_to(self.term_cp[None, :], (T, M)).copy()
        for p in range(N):
            joint_all *= term_reach_p[p]
        weighted_joint = w[:, None] * joint_all  # shape (T, M)
        marginal_term_prob = np.sum(weighted_joint, axis=0)  # shape (M,)

        ev_list: list[float] = []
        nfcce_gaps: list[float] = []
        efcce_gaps: list[float] = []
        efce_gaps: list[float] = []

        for p in range(N):
            u_p = self.term_u[p]
            ev_p = float(np.dot(marginal_term_prob, u_p))
            ev_list.append(ev_p)

            # Opponent + chance reach per component t and terminal m: shape (T, M)
            opp_reach = np.broadcast_to(self.term_cp[None, :], (T, M)).copy()
            for q in range(N):
                if q != p:
                    opp_reach *= term_reach_p[q]
            w_opp_u = (w[:, None] * opp_reach) * u_p[None, :]  # shape (T, M)

            # 1. Exact NFCCE gap (root unilateral deviation against marginal opponent mixture)
            c_root = np.zeros(self.num_sequences[p], dtype=np.float64)
            np.add.at(c_root, self.term_seqs[p], np.sum(w_opp_u, axis=0))
            br_root, _ = self._dp_best_response_all(p, c_root)
            nfcce_p = max(0.0, float(br_root - ev_p))
            nfcce_gaps.append(nfcce_p)

            # 2. Exact EFCCE (trigger-before-rec at I*) & EFCE (trigger-after-rec at (I*, a*))
            max_efcce_p = nfcce_p
            max_efce_p = nfcce_p
            plans_p = dist.plans[p]  # shape (T, num_seq_p)
            term_ev_p = marginal_term_prob * u_p  # shape (M,)

            for iset in self.infosets_by_player[p]:
                t_idx = self.desc_term_indices_of_iset[p][iset.local_idx]
                if t_idx.size == 0:
                    continue
                seqs_sub = self.term_seqs[p, t_idx]
                w_opp_u_sub = w_opp_u[:, t_idx]  # shape (T, M_sub)

                # (a) EFCCE trigger at I* (weight component t by plan_p[t, parent_seq])
                par_reach = plans_p[:, iset.parent_seq]  # shape (T,)
                trig_term_pay = par_reach @ w_opp_u_sub  # shape (M_sub,)
                c_trig = np.zeros(self.num_sequences[p], dtype=np.float64)
                np.add.at(c_trig, seqs_sub, trig_term_pay)
                v_opt_iset = self._dp_best_response_subtree(p, iset.local_idx, c_trig)
                v_med_iset = float(np.sum(term_ev_p[t_idx]))
                efcce_gain = max(0.0, float(v_opt_iset - v_med_iset))
                if efcce_gain > max_efcce_p:
                    max_efcce_p = efcce_gain

                # (b) EFCE trigger at each (I*, a*) -> s* (weight component t by plan_p[t, s*])
                sum_swap_gains = 0.0
                for sid in iset.seq_ids:
                    s_reach = plans_p[:, sid]  # shape (T,)
                    if float(np.max(s_reach)) <= 1e-15:
                        continue
                    trig_s_pay = s_reach @ w_opp_u_sub  # shape (M_sub,)
                    c_s = np.zeros(self.num_sequences[p], dtype=np.float64)
                    np.add.at(c_s, seqs_sub, trig_s_pay)
                    v_opt_s = self._dp_best_response_subtree(p, iset.local_idx, c_s)
                    s_t_idx = self.desc_term_indices_of_seq[p][sid]
                    v_med_s = float(np.sum(term_ev_p[s_t_idx])) if s_t_idx.size > 0 else 0.0
                    s_gain = max(0.0, float(v_opt_s - v_med_s))
                    sum_swap_gains += s_gain
                    if s_gain > max_efce_p:
                        max_efce_p = s_gain
                if sum_swap_gains > max_efce_p:
                    max_efce_p = sum_swap_gains

            max_efce_p = max(max_efce_p, max_efcce_p)
            efcce_gaps.append(max_efcce_p)
            efce_gaps.append(max_efce_p)

        max_nfcce = max(nfcce_gaps)
        max_efcce = max(efcce_gaps)
        max_efce = max(efce_gaps)
        welfare = sum(ev_list)

        payload = {
            "game_name": self.name,
            "game_sha256": self.game_sha256,
            "num_players": N,
            "support_size": T,
            "ev": [round(x, 10) for x in ev_list],
            "nfcce": [round(x, 10) for x in nfcce_gaps],
            "efcce": [round(x, 10) for x in efcce_gaps],
            "efce": [round(x, 10) for x in efce_gaps],
        }
        sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

        return NPlayerEquilibriumCertificate(
            game_name=self.name,
            game_sha256=self.game_sha256,
            num_players=N,
            support_size=T,
            ev_per_player=tuple(ev_list),
            social_welfare=welfare,
            nfcce_gap_per_player=tuple(nfcce_gaps),
            efcce_gap_per_player=tuple(efcce_gaps),
            efce_gap_per_player=tuple(efce_gaps),
            max_nfcce_gap=max_nfcce,
            max_efcce_gap=max_efcce,
            max_efce_gap=max_efce,
            certified_nfcce_1e4=(max_nfcce < epsilon_threshold),
            certified_efcce_1e4=(max_efcce < epsilon_threshold),
            certified_efce_1e4=(max_efce < epsilon_threshold),
            certificate_sha256=sha,
        )

    def certify_product_nash(
        self,
        profile: NPlayerStrategyProfile,
        epsilon_threshold: float = 1e-4,
    ) -> NPlayerEquilibriumCertificate:
        """Certify an N-player product strategy profile (for T=1, NFCCE gap == exact Nash gap)."""
        dist = JointCorrelatedDistribution.from_profile(self, profile)
        return self.certify_correlated_equilibrium(dist, epsilon_threshold=epsilon_threshold)


def from_two_player_game(game: Any) -> NPlayerExtensiveFormGame:
    """Bit-exact bridge converting any 2-player ExtensiveFormGame into an NPlayerExtensiveFormGame."""
    nodes = [
        NPlayerNode(
            node_id=nd.node_id,
            node_type=nd.node_type,
            player=nd.player,
            infoset_id=nd.infoset_id,
            actions=nd.actions,
            children=nd.children,
            chance_probs=nd.chance_probs,
            payoffs=(float(nd.payoffs[0]), float(nd.payoffs[1])) if nd.node_type == NodeType.TERMINAL else (),
        )
        for nd in game.nodes
    ]
    return NPlayerExtensiveFormGame(
        name=game.name,
        num_players=2,
        nodes=nodes,
        root_id=game.root_id,
        metadata=dict(game.metadata),
    )


def compile_nplayer_game_spec_ir(game_spec_ir: dict[str, Any]) -> NPlayerExtensiveFormGame:
    """Compile a declarative N-player (N >= 2) `game_spec_ir` into a validated NPlayerExtensiveFormGame.

    Supported `kind` values:
      - `"extensive_tree"`: requires `num_players >= 2` and recursive `root` dict with nodes of
        type `"terminal"` (payoffs list of length N), `"chance"` (outcomes list of {prob, next}),
        or `"decision"` (player in 0..N-1, infoset, actions dict {label: child}).
      - `"normal_form"`: requires `num_players >= 2`, `actions_per_player` (list of N action-label lists),
        and `payoff_tensor` (nested list of shape (|A_0|, ..., |A_{N-1}|, N)).
      - `"builtin"`: looks up `game_id` in NPLAYER_GAME_REGISTRY or converts a 2-player GAME_REGISTRY game.
    """
    if not isinstance(game_spec_ir, dict):
        raise GameValidationError("game_spec_ir must be a dict.")
    kind = str(game_spec_ir.get("kind", "extensive_tree"))
    name = str(game_spec_ir.get("name", "custom_nplayer_game"))
    metadata = dict(game_spec_ir.get("metadata", {}))

    if kind == "builtin":
        from win_anygame.games.nplayer_games import NPLAYER_GAME_REGISTRY
        from win_anygame.games.registry import GAME_REGISTRY, build_builtin_game

        gid = str(game_spec_ir.get("game_id", ""))
        if gid in NPLAYER_GAME_REGISTRY:
            return NPLAYER_GAME_REGISTRY[gid]()
        if gid in GAME_REGISTRY:
            return from_two_player_game(build_builtin_game(gid))
        raise GameValidationError(
            f"Unknown builtin game_id '{gid}'. Available N-player: {sorted(NPLAYER_GAME_REGISTRY)}, "
            f"2-player: {sorted(GAME_REGISTRY)}."
        )

    num_players = int(game_spec_ir.get("num_players", 0))
    if num_players < 2:
        raise GameValidationError(f"num_players must be >= 2, got {num_players!r}.")

    if kind == "extensive_tree":
        root_spec = game_spec_ir.get("root")
        if not isinstance(root_spec, dict):
            raise GameValidationError("extensive_tree requires a dict 'root'.")
        builder = NPlayerGameBuilder(name=name, num_players=num_players, metadata=metadata)

        def _build_node(spec: dict[str, Any]) -> int:
            ntype = str(spec.get("type", ""))
            if ntype == "terminal":
                pays = spec.get("payoffs")
                if not isinstance(pays, (list, tuple)) or len(pays) != num_players:
                    raise GameValidationError(f"Terminal payoffs must be list of length {num_players}, got {pays!r}.")
                return builder.add_terminal([float(v) for v in pays])
            if ntype == "chance":
                outcomes = spec.get("outcomes")
                if not isinstance(outcomes, list) or not outcomes:
                    raise GameValidationError("Chance node requires non-empty 'outcomes' list.")
                branches: list[tuple[float, int]] = []
                labels: list[str] = []
                for idx, item in enumerate(outcomes):
                    pr = float(item["prob"])
                    cid = _build_node(item["next"])
                    branches.append((pr, cid))
                    labels.append(str(item.get("label", f"c{idx}")))
                return builder.add_chance(branches, labels=labels)
            if ntype == "decision":
                player = int(spec["player"])
                iid = str(spec["infoset"])
                actions_obj = spec.get("actions")
                if not isinstance(actions_obj, dict) or not actions_obj:
                    raise GameValidationError(f"Decision node '{iid}' requires non-empty 'actions' dict.")
                ac = [(str(lbl), _build_node(child_spec)) for lbl, child_spec in actions_obj.items()]
                return builder.add_decision(player, iid, ac)
            raise GameValidationError(f"Unsupported node type '{ntype}'.")

        root_id = _build_node(root_spec)
        return builder.compile(root_id=root_id)

    if kind == "normal_form":
        acts_per_p = game_spec_ir.get("actions_per_player")
        tensor = game_spec_ir.get("payoff_tensor")
        if not isinstance(acts_per_p, list) or len(acts_per_p) != num_players:
            raise GameValidationError(f"normal_form requires actions_per_player of length {num_players}.")
        arr = np.asarray(tensor, dtype=np.float64)
        expected_shape = tuple(len(a) for a in acts_per_p) + (num_players,)
        if arr.shape != expected_shape:
            raise GameValidationError(f"payoff_tensor shape {arr.shape} != expected {expected_shape}.")
        builder = NPlayerGameBuilder(name=name, num_players=num_players, metadata=metadata)

        def _build_nf(p: int, idxs: tuple[int, ...]) -> int:
            if p == num_players:
                return builder.add_terminal(tuple(float(arr[idxs + (q,)]) for q in range(num_players)))
            iid = f"P{p}:root"
            children = [(str(lbl), _build_nf(p + 1, idxs + (a_i,))) for a_i, lbl in enumerate(acts_per_p[p])]
            return builder.add_decision(p, iid, children)

        root_id = _build_nf(0, ())
        return builder.compile(root_id=root_id)

    raise GameValidationError(f"Unsupported N-player game_spec_ir kind '{kind}'.")
