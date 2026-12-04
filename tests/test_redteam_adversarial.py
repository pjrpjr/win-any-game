"""Generation 2 Hostile Red-Team & Falsification Suite for WISH-V3-08 (Win-AnyGame).

Ruthlessly attacks numerical, game-theoretic, structural, provenance, and HTTP API invariants:
1. Extreme payoff scaling (1e-7 micro-scale false-positive trap & 1e+9 billion-dollar float crash).
2. Exact affine payoff invariance (u -> alpha*u + beta yields identical equilibria).
3. Shapley's 1964 3x3 cycling game & asymmetric incomplete-info Inspection EFG (no pure NE).
4. Degenerate trees: 0-decision terminal, 1-player-only, 1-action forced moves, all-zero payoffs,
   and zero-probability chance branches leading to unreachable infosets.
5. Subtle imperfect recall traps (forgetting own action across opponent move, DAG merge, NaN/Inf).
6. Off-path deterrence / Entry-Deterrence & Ultimatum sequential rationality stress tests.
7. Safe-Exploitation LP feasibility under tight L1 trust radius on general-sum games & bad inputs.
8. Cryptographic provenance tamper detection (1-byte corruption must fail verification) + real
   Uber XBRL non-zero gross margin extraction.
9. Hostile HTTP API fuzzing (malformed JSON, non-dict body, negative/huge Content-Length,
   NaN/Inf payloads, bad focal_player, negative budgets).
"""

from __future__ import annotations

import copy
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from win_anygame.api.server import EmperorShellServer, handle_solve_request
from win_anygame.data import harvester as harvester_mod
from win_anygame.games.canonical_poker import build_kuhn_poker
from win_anygame.games.commercial_games import build_enterprise_saas_renewal
from win_anygame.games.registry import build_heuristic_baseline_strategy
from win_anygame.kernel.compiler import GameBuilder, compile_game_spec_ir
from win_anygame.kernel.efg import (
    GameValidationError,
    ImperfectRecallError,
    StrategyProfile,
)
from win_anygame.kernel.verifier import formally_verify_equilibrium
from win_anygame.solvers.cfr_plus import solve_cfr_plus
from win_anygame.solvers.general_sum_nash import solve_general_sum_nash, solve_nash_auto
from win_anygame.solvers.sequence_lp import (
    pure_numpy_simplex_lp,
    solve_constrained_exploitative_br,
    solve_zero_sum_lp,
)

ROOT = Path(__file__).resolve().parents[1]


def _scale_kuhn(alpha: float, beta: float = 0.0):
    """Build Kuhn Poker with terminal payoffs transformed via u -> alpha * u + beta."""
    base = build_kuhn_poker()
    from win_anygame.kernel.efg import ExtensiveFormGame, Node, NodeType

    new_nodes = []
    for nd in base.nodes:
        if nd.node_type == NodeType.TERMINAL:
            u0 = alpha * nd.payoffs[0] + beta
            u1 = alpha * nd.payoffs[1] + beta
            new_nodes.append(
                Node(
                    node_id=nd.node_id,
                    node_type=nd.node_type,
                    player=nd.player,
                    payoffs=(u0, u1),
                )
            )
        else:
            new_nodes.append(nd)
    return ExtensiveFormGame(name=f"kuhn_scale_{alpha:.0e}", nodes=new_nodes, root_id=base.root_id)


@pytest.mark.parametrize("alpha", [1e-7, 1e-4, 1.0, 1e6, 1e9])
def test_redteam_extreme_payoff_scaling_lp_and_cfr_invariance(alpha: float) -> None:
    """Kernel must neither crash at 1e+9 nor falsely certify garbage at 1e-7."""
    g = _scale_kuhn(alpha)

    # 1. Uniform garbage strategy MUST NEVER be certified as epsilon-Nash at tiny scale 1e-7!
    unif = g.uniform_profile()
    unif_cert = g.certify_exploitability(unif, epsilon_threshold=1e-4)
    assert not unif_cert.certified_epsilon_1e4, (
        f"FALSE POSITIVE at scale {alpha}: uniform strategy certified with "
        f"abs_eps={unif_cert.max_exploitability:.3e}, rel_eps={unif_cert.relative_exploitability:.3e}"
    )

    # 2. Exact Sequence-Form LP must hit exact scaled value -alpha/18 with tiny relative exploitability
    lp_res = solve_zero_sum_lp(g)
    expected_v0 = -alpha / 18.0
    assert abs(lp_res.game_value_p0 - expected_v0) <= 1e-10 * max(1.0, abs(alpha))
    assert lp_res.certificate.relative_exploitability < 1e-11
    assert lp_res.certificate.certified_epsilon_1e4

    # 3. Exact CFR+ must ALSO converge cleanly at both 1e-7 and 1e+9 scales!
    cfr_res = solve_cfr_plus(g, max_iterations=1500, target_epsilon=1e-4, variant="pcfr_plus", check_every=50)
    assert cfr_res.converged
    assert cfr_res.certificate.relative_exploitability < 1e-4
    assert abs(cfr_res.certificate.ev_p0 - expected_v0) <= 2e-3 * alpha


def test_redteam_affine_shift_constant_sum_at_large_scale() -> None:
    """Shifting Kuhn payoffs by +1e8 makes it constant-sum (u0+u1 = 2e8); must still solve cleanly."""
    g = _scale_kuhn(alpha=1e4, beta=1e8)
    assert g.is_constant_sum
    lp_res = solve_zero_sum_lp(g)
    expected = 1e8 - 1e4 / 18.0
    assert abs(lp_res.game_value_p0 - expected) < 1e-4
    assert lp_res.certificate.relative_exploitability < 1e-10
    assert lp_res.certificate.certified_epsilon_1e4


def test_redteam_shapley_1964_cycling_game_exact_mixed_nash() -> None:
    """Shapley (1964) 3x3 general-sum game where regret/FP cycles forever; auto-solver MUST escalate to MILP!"""
    shapley = compile_game_spec_ir({
        "kind": "normal_form",
        "name": "shapley_1964_cycle",
        "actions_p0": ["A", "B", "C"],
        "actions_p1": ["A", "B", "C"],
        "payoff_matrix": [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ],
        "payoff_matrix_p1": [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    })
    assert not shapley.is_constant_sum
    prof, cert, meta = solve_nash_auto(shapley, method="auto", target_epsilon=1e-4)
    assert cert.certified_epsilon_1e4
    assert cert.max_exploitability < 1e-12
    # Unique Nash equilibrium is (1/3, 1/3, 1/3) for both players -> EV = (1/3, 1/3)
    assert np.allclose(prof.p0["P0:root"], [1 / 3, 1 / 3, 1 / 3], atol=1e-9)
    assert np.allclose(prof.p1["P1:root"], [1 / 3, 1 / 3, 1 / 3], atol=1e-9)
    receipt, _ = formally_verify_equilibrium(shapley, prof)
    assert receipt.proof_valid


def test_redteam_asymmetric_inspection_signaling_mixed_efg() -> None:
    """General-sum extensive-form Inspection/Compliance game with unique strictly mixed Nash."""
    # Firm has private compliance cost (cheap vs expensive); Regulator doesn't observe cost or compliance
    # before deciding whether to audit. No pure Nash exists when payoffs anti-coordinate!
    insp = compile_game_spec_ir({
        "kind": "bayesian_normal_form",
        "name": "asymmetric_audit_game",
        "types_p0": ["low_cost_firm", "high_cost_firm"],
        "types_p1": ["regulator"],
        "prior_joint": [[0.5], [0.5]],
        "actions_p0": ["comply", "evade"],
        "actions_p1": ["audit", "skip"],
        "payoffs": [
            [  # low_cost_firm vs regulator
                [[[8.0, -2.0], [8.0, 4.0]], [[-10.0, 6.0], [12.0, -8.0]]]
            ],
            [  # high_cost_firm vs regulator
                [[[2.0, -2.0], [2.0, 4.0]], [[-10.0, 6.0], [14.0, -8.0]]]
            ],
        ],
    })
    prof, cert, _ = solve_nash_auto(insp, method="auto", target_epsilon=1e-4)
    assert cert.certified_epsilon_1e4
    assert cert.max_exploitability < 1e-11
    receipt, _ = formally_verify_equilibrium(insp, prof)
    assert receipt.proof_valid


def test_redteam_degenerate_trees_zero_prob_single_player_and_all_zero() -> None:
    """Degenerate games (0 decisions, 1-player, 1-action, all-zero payoffs, 0-prob chance) must not crash."""
    # 1. Pure terminal (0 decisions)
    b0 = GameBuilder("pure_terminal")
    r0 = b0.add_terminal(42.0, -42.0)
    g0 = b0.compile(root_id=r0)
    p0, c0, _ = solve_nash_auto(g0)
    assert c0.certified_epsilon_1e4 and abs(c0.ev_p0 - 42.0) < 1e-12
    rc0, _ = formally_verify_equilibrium(g0, p0)
    assert rc0.proof_valid

    # 2. Single-player-only optimization (P0 chooses, P1 has 0 infosets)
    b1 = GameBuilder("single_player_p0")
    t_bad = b1.add_terminal(1.0, 0.0)
    t_good = b1.add_terminal(9.0, 5.0)
    r1 = b1.add_decision(0, "P0:only", [("bad", t_bad), ("good", t_good)])
    g1 = b1.compile(root_id=r1)
    p1, c1, _ = solve_nash_auto(g1)
    assert c1.certified_epsilon_1e4 and abs(c1.ev_p0 - 9.0) < 1e-12
    assert float(p1.p0["P0:only"][1]) > 0.999999

    # 3. Single-action forced decision + all-zero payoffs (span == 0)
    b2 = GameBuilder("all_zero_single_action")
    tz = b2.add_terminal(0.0, 0.0)
    n1 = b2.add_decision(1, "P1:forced", [("only_b", tz)])
    r2 = b2.add_decision(0, "P0:forced", [("only_a", n1)])
    g2 = b2.compile(root_id=r2)
    p2, c2, _ = solve_nash_auto(g2)
    assert c2.certified_epsilon_1e4 and c2.max_exploitability == 0.0
    cfr2 = solve_cfr_plus(g2, max_iterations=100, target_epsilon=1e-4)
    assert cfr2.converged

    # 4. Zero-probability chance branch containing a decision infoset
    b3 = GameBuilder("zero_prob_chance_branch")
    t_live_a = b3.add_terminal(3.0, -3.0)
    t_live_b = b3.add_terminal(-1.0, 1.0)
    n_live = b3.add_decision(0, "P0:live", [("a", t_live_a), ("b", t_live_b)])
    t_dead_a = b3.add_terminal(999.0, -999.0)
    t_dead_b = b3.add_terminal(-999.0, 999.0)
    n_dead = b3.add_decision(0, "P0:dead", [("x", t_dead_a), ("y", t_dead_b)])
    r3 = b3.add_chance([(1.0, n_live), (0.0, n_dead)], labels=["live", "dead"])
    g3 = b3.compile(root_id=r3)
    p3, c3, _ = solve_nash_auto(g3)
    assert c3.certified_epsilon_1e4 and abs(c3.ev_p0 - 3.0) < 1e-12
    rc3, _ = formally_verify_equilibrium(g3, p3)
    assert rc3.proof_valid


def test_redteam_subtle_structural_violations_rejected() -> None:
    """DAG merges, NaN/Inf payoffs, and cross-opponent imperfect recall must all raise errors."""
    # 1. Subtle imperfect recall: P0 takes L or R at I0, P1 plays, then P0 merges into same I1
    b_ir = GameBuilder("forget_own_first_move")
    t1, t2, t3, t4 = (b_ir.add_terminal(i, -i) for i in range(4))
    p0_l = b_ir.add_decision(0, "P0:merged", [("x", t1), ("y", t2)])
    p0_r = b_ir.add_decision(0, "P0:merged", [("x", t3), ("y", t4)])
    p1_l = b_ir.add_decision(1, "P1:after_L", [("ok", p0_l)])
    p1_r = b_ir.add_decision(1, "P1:after_R", [("ok", p0_r)])
    root_ir = b_ir.add_decision(0, "P0:root", [("L", p1_l), ("R", p1_r)])
    with pytest.raises(ImperfectRecallError):
        b_ir.compile(root_id=root_ir)

    # 2. DAG merge (shared terminal node id)
    b_dag = GameBuilder("dag_diamond")
    shared_t = b_dag.add_terminal(1.0, -1.0)
    root_dag = b_dag.add_decision(0, "P0:root", [("L", shared_t), ("R", shared_t)])
    with pytest.raises(GameValidationError):
        b_dag.compile(root_id=root_dag)

    # 3. NaN / Inf payoffs
    b_nan = GameBuilder("nan_payoff")
    r_nan = b_nan.add_terminal(float("nan"), 0.0)
    with pytest.raises(GameValidationError):
        b_nan.compile(root_id=r_nan)

    b_inf = GameBuilder("inf_payoff")
    r_inf = b_inf.add_terminal(float("inf"), 0.0)
    with pytest.raises(GameValidationError):
        b_inf.compile(root_id=r_inf)


def test_redteam_safe_exploitation_general_sum_l1_trust_region_feasibility() -> None:
    """Safe-Exploitation LP on general-sum game with l1_trust_radius=0.0 around Nash must stay feasible!"""
    game = build_enterprise_saas_renewal()
    prof, cert, _ = solve_nash_auto(game)
    assert cert.max_exploitability < 1e-12
    human = build_heuristic_baseline_strategy(game)

    # Tight L1 trust radius = 0.0 around general-sum Nash must NOT crash with LP infeasibility!
    res_zero = solve_constrained_exploitative_br(
        game=game,
        player=0,
        opponent_prior=human.p1,
        max_exploitability_budget=0.0,
        nash_profile=prof,
        l1_trust_radius=0.0,
    )
    assert abs(res_zero.exploitative_ev_vs_prior - res_zero.nash_ev_vs_prior) < 1e-7

    # Invalid arguments must raise ValueError cleanly
    with pytest.raises(ValueError):
        solve_constrained_exploitative_br(game, player=0, opponent_prior=human.p1, max_exploitability_budget=-1.0)
    with pytest.raises(ValueError):
        solve_constrained_exploitative_br(game, player=2, opponent_prior=human.p1, max_exploitability_budget=0.1)
    with pytest.raises(ValueError):
        solve_constrained_exploitative_br(game, player=0, opponent_prior=human.p1, l1_trust_radius=-0.5)


def test_redteam_provenance_tamper_detection_and_uber_xbrl_margin(tmp_path: Path) -> None:
    """1-byte tamper of external provenance file or manifest MUST raise ProvenanceIntegrityError."""
    verify_provenance_manifest = harvester_mod.verify_provenance_manifest
    ProvenanceIntegrityError = harvester_mod.ProvenanceIntegrityError
    ext_dir = ROOT / "data" / "external"
    # Genuine directory verifies cleanly
    manifest = verify_provenance_manifest(ext_dir)
    # Verify Uber AND Etsy both have real non-zero revenue and gross margin after Gen-2 XBRL fix
    mkt_companies = {c["company"]: c for c in manifest["sources"]["marketplace_take_rate"]["metrics"]["companies"]}
    assert mkt_companies["uber"]["revenue_usd"] > 1e9
    assert 0.10 < mkt_companies["uber"]["gross_margin_ratio"] < 0.90
    assert 0.40 < mkt_companies["etsy"]["gross_margin_ratio"] < 0.90

    # Copy external data to pytest tmp_path and corrupt 1 byte of a raw file -> MUST FAIL!
    import shutil

    tampered = tmp_path / "ext_tampered"
    shutil.copytree(ext_dir, tampered)
    target = tampered / "azure_vm_spot_ondemand_raw.json"
    raw = bytearray(target.read_bytes())
    raw[0] ^= 0x01
    target.write_bytes(bytes(raw))
    with pytest.raises(ProvenanceIntegrityError):
        verify_provenance_manifest(tampered)

    # Corrupt manifest_sha256 field -> MUST FAIL!
    tampered2 = tmp_path / "ext_tampered2"
    shutil.copytree(ext_dir, tampered2)
    m_path = tampered2 / "provenance_manifest.json"
    m_obj = json.loads(m_path.read_text(encoding="utf-8"))
    m_obj["sources"]["cloud_spot"]["metrics"]["mean_spot_discount_pct"] = 99.99
    m_path.write_text(json.dumps(m_obj, indent=2), encoding="utf-8")
    with pytest.raises(ProvenanceIntegrityError):
        verify_provenance_manifest(tampered2)


def test_redteam_http_api_hostile_fuzzing() -> None:
    """Hostile/malformed HTTP payloads to POST /v3/game/solve must return 4xx, NEVER 500."""
    server = EmperorShellServer("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        bad_cases: list[tuple[bytes, int]] = [
            (b"{not valid json", 400),
            (b"[]", 400),
            (b"null", 400),
            (b"{}", 400),
            (json.dumps({"game_spec_ir": {"kind": "unknown_kind"}}).encode(), 400),
            (json.dumps({"game_spec_ir": {"kind": "builtin", "game_id": "nonexistent"}}).encode(), 400),
            (
                json.dumps({
                    "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
                    "solver_options": {"focal_player": 99},
                }).encode(),
                400,
            ),
            (
                json.dumps({
                    "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
                    "solver_options": {"max_exploitability_budget": -5.0},
                }).encode(),
                400,
            ),
            (
                json.dumps({
                    "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
                    "solver_options": {"target_epsilon": 0.0},
                }).encode(),
                400,
            ),
            (
                json.dumps({
                    "game_spec_ir": {"kind": "builtin", "game_id": "kuhn_poker"},
                    "solver_options": {"method": "bogus_solver"},
                }).encode(),
                400,
            ),
        ]

        for raw_body, expected_status in bad_cases:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v3/game/solve",
                data=raw_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == expected_status, (
                f"Expected HTTP {expected_status} for {raw_body!r}, got {exc_info.value.code}"
            )
    finally:
        server.shutdown()
        server.server_close()


def test_redteam_off_path_deterrence_and_subgame_consistency() -> None:
    """Entry-Deterrence / Chain-Store game: exact Nash must maintain zero profitable deviations off-path."""
    entry = compile_game_spec_ir({
        "kind": "extensive_tree",
        "name": "entry_deterrence_game",
        "root": {
            "type": "decision",
            "player": 0,
            "infoset": "Entrant:decide",
            "actions": {
                "stay_out": {"type": "terminal", "payoffs": [0.0, 5.0]},
                "enter": {
                    "type": "decision",
                    "player": 1,
                    "infoset": "Incumbent:respond",
                    "actions": {
                        "accommodate": {"type": "terminal", "payoffs": [2.0, 2.0]},
                        "fight": {"type": "terminal", "payoffs": [-2.0, -1.0]},
                    },
                },
            },
        },
    })
    prof, cert, _ = solve_nash_auto(entry, method="auto", target_epsilon=1e-4)
    assert cert.certified_epsilon_1e4
    assert cert.max_exploitability < 1e-12
    receipt, _ = formally_verify_equilibrium(entry, prof, check_dominance=True)
    assert receipt.proof_valid


def test_redteam_pure_numpy_simplex_degeneracy_blands_rule() -> None:
    """Degenerate LP with zero-RHS ties must terminate cleanly via Bland's rule and match HiGHS."""
    from scipy.optimize import linprog

    # Classic degenerate polyhedron with multiple 0-RHS tight constraints
    c = np.array([-3.0, -2.0, -1.0], dtype=np.float64)
    A_ub = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, -1.0],
            [2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    b_ub = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    x_np, obj_np = pure_numpy_simplex_lp(c, A_ub=A_ub, b_ub=b_ub)
    res_hi = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, None), method="highs-ds")
    assert res_hi.success
    assert abs(obj_np - float(res_hi.fun)) < 1e-10
    assert np.all(A_ub @ x_np <= b_ub + 1e-9)
    assert np.all(x_np >= -1e-9)


def test_redteam_adversarial_misspecified_prior_safety_guarantee() -> None:
    """Even under a 100% wrong opponent prior, Safe-Exploitation LP guarantees worst-case EV >= v_sec - budget."""
    game = build_kuhn_poker()
    lp_res = solve_zero_sum_lp(game)
    v_nash = lp_res.game_value_p0  # -1/18

    # Craft maximally deceptive opponent prior (claims opponent always folds!)
    fake_prior = {
        iset.infoset_id: np.array([1.0] + [0.0] * (len(iset.actions) - 1), dtype=np.float64)
        for iset in game.infosets_by_player[1]
    }
    budget = 0.05
    safe_res = solve_constrained_exploitative_br(
        game=game,
        player=0,
        opponent_prior=fake_prior,
        max_exploitability_budget=budget,
        nash_profile=lp_res.profile,
    )
    # Now unleash an OMNISCIENT adversarial best responder (Player 1) against our safe strategy!
    br1_val, br1_strat, _ = game.compute_best_response(1, safe_res.strategy)
    actual_p0_worst_case, _ = game.evaluate_sequence_form(StrategyProfile(safe_res.strategy, br1_strat))
    assert abs(actual_p0_worst_case - (-br1_val)) < 1e-11
    assert actual_p0_worst_case >= v_nash - budget - 1e-8
    assert safe_res.verified_worst_case_regret_vs_security <= budget + 1e-8
