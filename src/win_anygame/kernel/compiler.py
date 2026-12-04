"""Extensive-Form Game Compiler & Declarative GameSpecIR parser.

Compiles:
1. Programmatic trees via `GameBuilder`.
2. Declarative JSON `game_spec_ir` specifications (`extensive_tree`, `bayesian_normal_form`,
   `normal_form`, or `builtin` calibrated commercial/canonical games).
"""

from __future__ import annotations

from typing import Any

from .efg import ExtensiveFormGame, GameValidationError, Node, NodeType


class GameBuilder:
    """Ergonomic bottom-up or top-down builder for exact extensive-form game trees."""

    def __init__(self, name: str, metadata: dict[str, Any] | None = None) -> None:
        self.name = name
        self.metadata = dict(metadata or {})
        self._nodes: list[Node | None] = []

    def reserve(self) -> int:
        nid = len(self._nodes)
        self._nodes.append(None)
        return nid

    def add_terminal(self, u0: float, u1: float | None = None, node_id: int | None = None) -> int:
        pay1 = -float(u0) if u1 is None else float(u1)
        nid = self.reserve() if node_id is None else node_id
        self._nodes[nid] = Node(
            node_id=nid,
            node_type=NodeType.TERMINAL,
            player=-2,
            payoffs=(float(u0), pay1),
        )
        return nid

    def add_chance(
        self,
        outcomes: list[tuple[float, int]],
        labels: list[str] | None = None,
        node_id: int | None = None,
    ) -> int:
        nid = self.reserve() if node_id is None else node_id
        probs = tuple(float(p) for p, _ in outcomes)
        children = tuple(int(c) for _, c in outcomes)
        acts = tuple(labels) if labels is not None else tuple(f"c{i}" for i in range(len(outcomes)))
        self._nodes[nid] = Node(
            node_id=nid,
            node_type=NodeType.CHANCE,
            player=-1,
            actions=acts,
            children=children,
            chance_probs=probs,
        )
        return nid

    def add_decision(
        self,
        player: int,
        infoset_id: str,
        action_children: list[tuple[str, int]],
        node_id: int | None = None,
    ) -> int:
        nid = self.reserve() if node_id is None else node_id
        actions = tuple(str(a) for a, _ in action_children)
        children = tuple(int(c) for _, c in action_children)
        self._nodes[nid] = Node(
            node_id=nid,
            node_type=NodeType.DECISION,
            player=int(player),
            infoset_id=str(infoset_id),
            actions=actions,
            children=children,
        )
        return nid

    def compile(self, root_id: int = 0) -> ExtensiveFormGame:
        finalized: list[Node] = []
        for i, nd in enumerate(self._nodes):
            if nd is None:
                raise GameValidationError(f"Reserved node {i} was never populated.")
            finalized.append(nd)
        return ExtensiveFormGame(
            name=self.name,
            nodes=finalized,
            root_id=root_id,
            metadata=self.metadata,
        )


def compile_game_spec_ir(
    game_spec_ir: dict[str, Any],
    information_sets: dict[str, Any] | None = None,
    payoff_matrix: Any | None = None,
) -> ExtensiveFormGame:
    """Compile a declarative `game_spec_ir` payload into a verified ExtensiveFormGame."""
    kind = str(game_spec_ir.get("kind", "extensive_tree"))
    name = str(game_spec_ir.get("name", "custom_game"))
    metadata = dict(game_spec_ir.get("metadata", {}))
    if information_sets:
        metadata["information_sets_spec"] = information_sets

    if kind == "extensive_tree":
        return _compile_recursive_tree(name, game_spec_ir["root"], metadata)

    if kind == "normal_form":
        mat_p0 = payoff_matrix if payoff_matrix is not None else game_spec_ir.get("payoff_matrix")
        if mat_p0 is None:
            raise GameValidationError("normal_form game requires payoff_matrix.")
        mat_p1 = game_spec_ir.get("payoff_matrix_p1")
        actions_p0 = list(game_spec_ir.get("actions_p0", [f"a{i}" for i in range(len(mat_p0))]))
        actions_p1 = list(game_spec_ir.get("actions_p1", [f"b{j}" for j in range(len(mat_p0[0]))]))
        return _compile_normal_form(name, actions_p0, actions_p1, mat_p0, mat_p1, metadata)

    if kind == "bayesian_normal_form":
        return _compile_bayesian_normal_form(name, game_spec_ir, payoff_matrix, metadata)

    if kind == "builtin":
        from win_anygame.games.registry import build_builtin_game

        game_id = str(game_spec_ir["game_id"])
        params = dict(game_spec_ir.get("params", {}))
        return build_builtin_game(game_id, **params)

    raise GameValidationError(f"Unsupported game_spec_ir kind: '{kind}'.")


def _compile_recursive_tree(name: str, root_spec: dict[str, Any], metadata: dict[str, Any]) -> ExtensiveFormGame:
    builder = GameBuilder(name=name, metadata=metadata)

    def build_node(spec: dict[str, Any]) -> int:
        ntype = str(spec["type"])
        nid = builder.reserve()
        if ntype == "terminal":
            payoffs = spec["payoffs"]
            if isinstance(payoffs, (int, float)):
                return builder.add_terminal(float(payoffs), -float(payoffs), node_id=nid)
            return builder.add_terminal(float(payoffs[0]), float(payoffs[1]), node_id=nid)
        if ntype == "chance":
            outcomes = []
            labels = []
            for branch in spec["branches"]:
                cid = build_node(branch["child"])
                outcomes.append((float(branch["prob"]), cid))
                labels.append(str(branch.get("label", f"c{len(labels)}")))
            return builder.add_chance(outcomes, labels=labels, node_id=nid)
        if ntype == "decision":
            player = int(spec["player"])
            infoset = str(spec["infoset"])
            act_children = []
            for act, child_spec in spec["actions"].items():
                cid = build_node(child_spec)
                act_children.append((str(act), cid))
            return builder.add_decision(player, infoset, act_children, node_id=nid)
        raise GameValidationError(f"Unknown node spec type: '{ntype}'.")

    root_id = build_node(root_spec)
    return builder.compile(root_id=root_id)


def _compile_normal_form(
    name: str,
    actions_p0: list[str],
    actions_p1: list[str],
    mat_p0: list[list[float]],
    mat_p1: list[list[float]] | None,
    metadata: dict[str, Any],
) -> ExtensiveFormGame:
    builder = GameBuilder(name=name, metadata=metadata)
    root = builder.reserve()
    p0_children: list[tuple[str, int]] = []
    for i, a0 in enumerate(actions_p0):
        p1_nid = builder.reserve()
        p1_children: list[tuple[str, int]] = []
        for j, a1 in enumerate(actions_p1):
            u0 = float(mat_p0[i][j])
            u1 = -u0 if mat_p1 is None else float(mat_p1[i][j])
            tid = builder.add_terminal(u0, u1)
            p1_children.append((a1, tid))
        # All P1 nodes share one single infoset ("P1:root") -> simultaneous move!
        builder.add_decision(1, "P1:root", p1_children, node_id=p1_nid)
        p0_children.append((a0, p1_nid))
    builder.add_decision(0, "P0:root", p0_children, node_id=root)
    return builder.compile(root_id=root)


def _compile_bayesian_normal_form(
    name: str,
    spec: dict[str, Any],
    payoff_override: Any | None,
    metadata: dict[str, Any],
) -> ExtensiveFormGame:
    """Compile a 2-player Bayesian game with private types into an extensive-form tree."""
    types_p0: list[str] = [str(t) for t in spec["types_p0"]]
    types_p1: list[str] = [str(t) for t in spec["types_p1"]]
    prior_joint: list[list[float]] = spec["prior_joint"]
    actions_p0: list[str] = [str(a) for a in spec["actions_p0"]]
    actions_p1: list[str] = [str(a) for a in spec["actions_p1"]]
    # payoffs[t0_idx][t1_idx][a0_idx][a1_idx] -> [u0, u1] or u0 (zero-sum)
    payoffs = payoff_override if payoff_override is not None else spec["payoffs"]

    if len(payoffs) != len(types_p0):
        raise GameValidationError(f"bayesian_normal_form payoffs dim 0 mismatch: expected {len(types_p0)}, got {len(payoffs)}.")

    builder = GameBuilder(name=name, metadata=metadata)
    root = builder.reserve()
    chance_outcomes: list[tuple[float, int]] = []
    chance_labels: list[str] = []

    for i0, t0 in enumerate(types_p0):
        if len(payoffs[i0]) != len(types_p1):
            raise GameValidationError(f"bayesian_normal_form payoffs[{i0}] dim 1 mismatch: expected {len(types_p1)}.")
        for i1, t1 in enumerate(types_p1):
            pr = float(prior_joint[i0][i1])
            if pr <= 0.0:
                continue
            grid = payoffs[i0][i1]
            if len(grid) != len(actions_p0):
                raise GameValidationError(f"bayesian_normal_form payoffs[{i0}][{i1}] dim 2 mismatch: expected {len(actions_p0)}.")
            p0_nid = builder.reserve()
            p0_children: list[tuple[str, int]] = []
            for ia0, a0 in enumerate(actions_p0):
                row = grid[ia0]
                if len(row) != len(actions_p1):
                    raise GameValidationError(
                        f"bayesian_normal_form payoffs[{i0}][{i1}][{ia0}] dim 3 mismatch: expected {len(actions_p1)}."
                    )
                p1_nid = builder.reserve()
                p1_children: list[tuple[str, int]] = []
                for ia1, a1 in enumerate(actions_p1):
                    cell = row[ia1]
                    if isinstance(cell, (int, float)):
                        tid = builder.add_terminal(float(cell), -float(cell))
                    elif isinstance(cell, (list, tuple)) and len(cell) == 2:
                        tid = builder.add_terminal(float(cell[0]), float(cell[1]))
                    else:
                        raise GameValidationError(
                            f"Invalid payoff cell at [{i0}][{i1}][{ia0}][{ia1}]: expected float or [u0, u1], got {cell!r}."
                        )
                    p1_children.append((a1, tid))
                builder.add_decision(1, f"P1:type={t1}", p1_children, node_id=p1_nid)
                p0_children.append((a0, p1_nid))
            builder.add_decision(0, f"P0:type={t0}", p0_children, node_id=p0_nid)
            chance_outcomes.append((pr, p0_nid))
            chance_labels.append(f"{t0}|{t1}")

    builder.add_chance(chance_outcomes, labels=chance_labels, node_id=root)
    return builder.compile(root_id=root)
