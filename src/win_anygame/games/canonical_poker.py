"""Canonical Imperfect-Information Extensive-Form Games: Kuhn Poker & Full Leduc Hold'em.

Used for exact mathematical Nash validation against analytical/literature ground truth:
- Kuhn Poker (1950): exact Nash value v_0* = -1/18 (-0.055555555556), 12 infosets, 55 nodes.
- Full Leduc Hold'em (Southey et al. 2005): 6-card deck (J, Q, K x 2 suits), 2 rounds (bets 2, 4;
  max 2 bets/round), exact Nash value v_0* = -0.085606424..., 288 infosets, 9,457 nodes.
"""

from __future__ import annotations

from win_anygame.kernel.compiler import GameBuilder
from win_anygame.kernel.efg import ExtensiveFormGame


def build_kuhn_poker() -> ExtensiveFormGame:
    """Compile exact 3-card Kuhn Poker (J < Q < K, ante=1, bet=1)."""
    ranks = ("J", "Q", "K")
    rank_val = {"J": 0, "Q": 1, "K": 2}
    builder = GameBuilder(
        name="kuhn_poker",
        metadata={
            "category": "canonical_exact_nash",
            "known_exact_value_p0": -1.0 / 18.0,
            "reference": "Kuhn (1950), Simplified Two-Person Poker",
        },
    )
    root = builder.reserve()
    deals = [(c0, c1) for c0 in ranks for c1 in ranks if c0 != c1]
    prob = 1.0 / len(deals)

    def showdown(c0: str, c1: str, pot_each: float) -> int:
        u0 = pot_each if rank_val[c0] > rank_val[c1] else -pot_each
        return builder.add_terminal(u0, -u0)

    chance_branches: list[tuple[float, int]] = []
    labels: list[str] = []

    for c0, c1 in deals:
        # After P0 checks: P1 acts with history 'c'
        p1_after_c_check = showdown(c0, c1, 1.0)
        # After P0 checks, P1 bets: P0 acts with history 'cb'
        p0_cb_fold = builder.add_terminal(-1.0, 1.0)
        p0_cb_call = showdown(c0, c1, 2.0)
        p0_cb = builder.add_decision(
            0,
            f"P0:{c0}:cb",
            [("fold", p0_cb_fold), ("call", p0_cb_call)],
        )
        p1_c = builder.add_decision(
            1,
            f"P1:{c1}:c",
            [("check", p1_after_c_check), ("bet", p0_cb)],
        )

        # After P0 bets: P1 acts with history 'b'
        p1_b_fold = builder.add_terminal(1.0, -1.0)
        p1_b_call = showdown(c0, c1, 2.0)
        p1_b = builder.add_decision(
            1,
            f"P1:{c1}:b",
            [("fold", p1_b_fold), ("call", p1_b_call)],
        )

        p0_root = builder.add_decision(
            0,
            f"P0:{c0}:",
            [("check", p1_c), ("bet", p1_b)],
        )
        chance_branches.append((prob, p0_root))
        labels.append(f"{c0}{c1}")

    builder.add_chance(chance_branches, labels=labels, node_id=root)
    return builder.compile(root_id=root)


def build_leduc_holdem(flop_max_raises: int = 2) -> ExtensiveFormGame:
    """Compile exact Full Leduc Hold'em (Southey et al. 2005).

    Deck: 6 cards = 2xJ, 2xQ, 2xK (rank-equivalent suits).
    We collapse suit isomorphism strictly at chance deals (preserving exact probability weights:
    different-rank pairs have weight 4/30 each; same-rank pairs have weight 2/30 each; community
    card given private ranks has exact conditional probabilities over remaining 4 cards).
    Result: exact 288 information sets (144 per player), exact Nash value v_0* = -0.085606424...
    """
    ranks = ("J", "Q", "K")
    rank_val = {"J": 0, "Q": 1, "K": 2}
    bet_sizes = (2.0, 4.0)  # round 0 (preflop), round 1 (flop)

    builder = GameBuilder(
        name="leduc_holdem",
        metadata={
            "category": "canonical_exact_nash",
            "known_exact_value_p0": -0.085606424,
            "reference": "Southey et al. (2005), Bayes' Bluff: Opponent Modelling in Poker",
        },
    )

    def hand_strength(priv: str, board: str) -> tuple[int, int]:
        # Pair with board beats any non-pair; higher rank breaks ties
        if priv == board:
            return (1, rank_val[priv])
        return (0, rank_val[priv])

    def build_betting(
        c0: str,
        c1: str,
        board: str | None,
        rnd: int,
        hist: str,
        player: int,
        contrib0: float,
        contrib1: float,
        raises_in_round: int,
        last_was_bet: bool,
        first_action_in_round: bool,
    ) -> int:
        bet_sz = bet_sizes[rnd]
        priv = c0 if player == 0 else c1
        b_tag = board if board is not None else "-"
        infoset_id = f"P{player}:{priv}|{b_tag}|{hist}"

        if last_was_bet:
            # Facing a bet/raise: fold, call, or (raise if raises_in_round < 2)
            # 1) Fold: acting player loses their contribution
            if player == 0:
                fold_nid = builder.add_terminal(-contrib0, contrib0)
            else:
                fold_nid = builder.add_terminal(contrib1, -contrib1)

            # 2) Call: match opponent's contribution -> ends current round
            eq_contrib = max(contrib0, contrib1)
            next_hist_c = hist + "c"
            if rnd == 0:
                call_nid = build_board_chance(c0, c1, next_hist_c + "/", eq_contrib)
            else:
                call_nid = build_showdown(c0, c1, board, eq_contrib)  # type: ignore[arg-type]

            actions: list[tuple[str, int]] = [("fold", fold_nid), ("call", call_nid)]

            # 3) Raise (max 2 bets/raises per round in full Leduc; configurable on flop for coarse abstraction)
            max_r = 2 if rnd == 0 else flop_max_raises
            if raises_in_round < max_r:
                if player == 0:
                    nc0, nc1 = eq_contrib + bet_sz, contrib1
                else:
                    nc0, nc1 = contrib0, eq_contrib + bet_sz
                raise_nid = build_betting(
                    c0,
                    c1,
                    board,
                    rnd,
                    hist + "r",
                    1 - player,
                    nc0,
                    nc1,
                    raises_in_round + 1,
                    last_was_bet=True,
                    first_action_in_round=False,
                )
                actions.append(("raise", raise_nid))

            return builder.add_decision(player, infoset_id, actions)

        # Not facing a bet: check or bet
        # 1) Check
        if first_action_in_round:
            check_nid = build_betting(
                c0,
                c1,
                board,
                rnd,
                hist + "k",
                1 - player,
                contrib0,
                contrib1,
                raises_in_round,
                last_was_bet=False,
                first_action_in_round=False,
            )
        else:
            # Second check ends round
            next_hist_k = hist + "k"
            if rnd == 0:
                check_nid = build_board_chance(c0, c1, next_hist_k + "/", contrib0)
            else:
                check_nid = build_showdown(c0, c1, board, contrib0)  # type: ignore[arg-type]

        # 2) Bet
        if player == 0:
            nc0, nc1 = contrib0 + bet_sz, contrib1
        else:
            nc0, nc1 = contrib0, contrib1 + bet_sz
        bet_nid = build_betting(
            c0,
            c1,
            board,
            rnd,
            hist + "b",
            1 - player,
            nc0,
            nc1,
            raises_in_round + 1,
            last_was_bet=True,
            first_action_in_round=False,
        )
        return builder.add_decision(player, infoset_id, [("check", check_nid), ("bet", bet_nid)])

    def build_board_chance(c0: str, c1: str, hist: str, contrib: float) -> int:
        # Remaining 4 cards out of 6 (2 of each rank)
        counts = {"J": 2, "Q": 2, "K": 2}
        counts[c0] -= 1
        counts[c1] -= 1
        outcomes: list[tuple[float, int]] = []
        labels: list[str] = []
        for r in ranks:
            if counts[r] > 0:
                pr = counts[r] / 4.0
                child = build_betting(
                    c0,
                    c1,
                    r,
                    rnd=1,
                    hist=hist,
                    player=0,
                    contrib0=contrib,
                    contrib1=contrib,
                    raises_in_round=0,
                    last_was_bet=False,
                    first_action_in_round=True,
                )
                outcomes.append((pr, child))
                labels.append(r)
        return builder.add_chance(outcomes, labels=labels)

    def build_showdown(c0: str, c1: str, board: str, contrib: float) -> int:
        s0 = hand_strength(c0, board)
        s1 = hand_strength(c1, board)
        if s0 > s1:
            return builder.add_terminal(contrib, -contrib)
        if s1 > s0:
            return builder.add_terminal(-contrib, contrib)
        return builder.add_terminal(0.0, 0.0)

    root = builder.reserve()
    deal_outcomes: list[tuple[float, int]] = []
    deal_labels: list[str] = []
    # Exact probability over ordered pairs of 6 cards (6 * 5 = 30 ordered deals)
    for c0 in ranks:
        for c1 in ranks:
            ways = 2 if c0 == c1 else 4
            pr = ways / 30.0
            child = build_betting(
                c0,
                c1,
                board=None,
                rnd=0,
                hist="",
                player=0,
                contrib0=1.0,
                contrib1=1.0,
                raises_in_round=0,
                last_was_bet=False,
                first_action_in_round=True,
            )
            deal_outcomes.append((pr, child))
            deal_labels.append(f"{c0}{c1}")

    builder.add_chance(deal_outcomes, labels=deal_labels, node_id=root)
    return builder.compile(root_id=root)
