# WISH-V3-08 — `Win-AnyGame`

**Exact Extensive-Form Game Compiler & CFR+ / Sequence-Form LP / MILP Nash Equilibrium Solver**

`Win-AnyGame` compiles real-world multi-round incomplete-information strategic interactions into Kuhn (1953) perfect-recall extensive-form game trees and sparse von Stengel (1996) Sequence-Form matrices, solves for exact Nash equilibria (`max_eps <= 3.55e-15`, 11+ orders of magnitude below `1e-4`) and constrained safe-exploitative best responses, and emits SHA-256-sealed independent formal proof receipts.

## 1mm Diamond Kernel Architecture

- **Compiler & Sequence Form** (`src/win_anygame/kernel/efg.py`, `compiler.py`):
  - Enforces Kuhn perfect recall (`ImperfectRecallError`), acyclicity, chance normalization, and exact realization-plan invariants ($Ex = e$, $Fy = f$, $x^T P_{\text{term}} y = 1$).
  - Compiles declarative `game_spec_ir` (`extensive_tree`, `bayesian_normal_form`, `normal_form`, `builtin`).
- **Exact Solvers** (`src/win_anygame/solvers/`):
  - **Sequence-Form Alternating CFR+ / PCFR+ / DCFR + Behavioral-Space $\eta$-Perturbed CFR+** (`cfr_plus.py`) with affine payoff centering and Farina-Kroer-Sandholm (2017) $\eta$-trembled simplex projection for deep-tree off-path refinement.
  - **Sequence-Form LP** (`sequence_lp.py`): HiGHS dual-simplex + independent Pure-NumPy Two-Phase Simplex (Bland's anti-cycling rule) + Constrained Safe-Exploitation LP (provable worst-case safety floor + optional $L_1$ trust radius).
  - **General-Sum Exact Nash** (`general_sum_nash.py`): Sandholm-Gilpin-Conitzer Sequence-Form MILP + Decoupled Exact Support-LP Polish (`<= 8.88e-16`).
  - **Exact Extensive-Form Strong Stackelberg Equilibrium (EF-SSE)** (`stackelberg.py`): Sparse McCormick-exact Sequence-Form MILP certifying von Stengel-Zamir Leadership Value ($u_L(\text{SSE}) \ge u_L(\text{Nash})$) and exact tree-DP follower best-response rationality (`f_gap < 1e-11`).
  - **Real-Time Safe Nested Subgame Solving** (`subgame.py`): Exact public-subgame closedness verifier + Burch-Johanson-Bowling (2014) Gadget LP, Moravcik et al. (2016) Maxmargin LP, Brown-Sandholm (2017) Reach-Maxmargin LP (non-double-counted trunk reach gifts), General-Sum Safe Subgame Refinement, and Nested Fine-Action Subgame Refinement with provable zero-exploitability-increase guarantees.
  - **Exact $N$-Player ($N \ge 3$) EFG Compiler & EFCE/EFCCE/Welfare-CE Solvers** (`kernel/nplayer_efg.py`, `solvers/nplayer_efcce.py`, `solvers/efce_lp.py`, `games/nplayer_games.py`): Kuhn perfect recall + declarative `compile_nplayer_game_spec_ir` for arbitrary $N \ge 2$, vectorized exact tree-DP certification of NFCCE/EFCCE/EFCE/Nash gaps, Celli-Marchesi-Farina-Gatti (2020) / Anagnostides et al. (2022) Optimistic `ICFR-EFCE` + `PCFR+-NFCCE`, Social-Welfare-Optimal $N$-Player CE LP, and exact von Stengel-Forges (2008) Correlation-Plan LP + Realizable Dantzig-Wolfe Column-Generation Welfare Mechanism LP (`EFCE`/`EFCCE`/`NFCCE`).
  - **Exact Adversarial Team-Maxmin Equilibrium with Correlation (`TMECor`) & 3-Tier Team Hierarchy** (`solvers/tmecor.py`): Column-Generation Master LP + Exact Sparse MILP Team Best-Response Pricing Oracle (directional McCormick linearization + infoset-aggregate cuts) certifying `TME_uncorr <= TMECor <= Team-Comm-Causal` to machine-precision primal-dual gap (`<= 1e-12`), reproducing exact published 3-Player Kuhn Poker 2v1 values (`-1/24`, `+7/264`, `+5/132`) and transatlantic dual-division enterprise cloud defense (`enterprise_dual_buyer_defense_2v1`).
  - **Exact Bayesian Persuasion & Multi-Receiver Information Design (BCE) Optimizer** (`solvers/persuasion.py`, `games/information_design.py`): Kamenica-Gentzkow (2011) Concavification LP + constructive dual supporting hyperplane proof (`h(mu_0) == V*`, pointwise dual feasibility, posterior tangency) + Bergemann-Morris (2016) Multi-Receiver Private BCE LP vs exact Public-Persuasion Concavification LP (`No-Disc / Full-Disc <= Public-Nash <= Public-CE <= Private-BCE`) + Closed-Loop Extensive-Form Signaling Tree Compiler & Independent EFG Equilibrium Certification (`max_efce_gap <= 1e-13`).
  - **Exact Optimal Mechanism & Automated Auction Design Solver** (`solvers/mechanism_design.py`, `games/auction_mechanisms.py`): Discrete Myerson (1981) PAVA-Ironed Virtual Valuation Optimal Auction + Exact DSIC/BIC LP equivalence verification (`VCG < Anon-Reserve < Myerson == DSIC-LP == BIC-LP`) + Exact 4-Tier Multi-Item Mechanism Hierarchy (`Separate < Grand-Bundle < Deterministic-Menu-MILP < Randomized-Lottery-LP`, Conitzer-Sandholm 2002 / Rochet-Chone 1998) + 2x2 Combinatorial VCG vs Optimal DSIC MILP/LP + Closed-Loop Direct-Revelation EFG Truthfulness Certification (`max_efce_gap <= 1e-12`).
  - **Exact Cooperative TU-Game Theory & Two-Sided Matching Market Design Kernel** (`solvers/cooperative_matching.py`, `games/cooperative_markets.py`): Least-Core LP + constructive Bondareva–Shapley (1963/1967) Dual Balanced Collection emptiness proof, degeneracy-proof Sequential LP Nucleolus (`<= n-1` rounds) + independent Kohlberg (1971) Strict-Balancedness Necessary & Sufficient LP Certifier, Exact Shapley Value + non-convex Core-violation auditing, Many-to-One Gale–Shapley Deferred Acceptance (`DA-Proposer` vs `DA-Receiver` verifying 0 blocking pairs, IR, Rural Hospitals Theorem, Lattice separation, exhaustive Proposer Strategy-Proofness, and Roth Impossibility), and Shapley–Scarf Top Trading Cycles (`TTC`) with exhaustive `2^n - 1` Strict Core & Strategy-Proofness certification.
  - **Exact Infinite-Horizon Discounted Stochastic / Markov Games & Repeated-Game Folk Theorem Kernel** (`solvers/stochastic_games.py`, `games/stochastic_markets.py`): Exact Zero-Sum Shapley Bellman Contraction & **Hoffman–Karp (1966) Policy Iteration** (`48x–587x` iteration speedup at live US Treasury $\gamma = 0.961409$, reproducing Blackwell–Ferguson "The Big Match" closed-form $V^* = 1/(2(1-\gamma))$ to `<= 1e-13`), Independent **Puterman MDP Dual LP** Bellman Exploitability Certifier across all states, General-Sum Stationary **Markov Perfect Equilibrium (`MPE`)** with Filar–Schultz–Thuijsman–Vrieze Bilinear NLP + Support-Locked Square KKT-Newton Polish (`<= 1e-12`), Welfare-Optimal Stationary **Correlated Markov Equilibrium (`CMPE`)** (`+30.89%` strict welfare lift over all MPEs), and Infinite-Horizon Repeated-Game **Folk Theorem & Grim-Trigger SPE** critical-discount engine ($\gamma_{\text{minimax}}^* < \gamma_{\text{grim}}^* < \gamma_{\text{Treasury}}$).
  - **Exact Atomic & Non-Atomic Congestion / Network Routing, Braess's Paradox & Optimal Pigouvian Tolling Kernel** (`solvers/congestion_routing.py`, `games/congestion_networks.py`): Multi-commodity Beckmann Wardrop Equilibrium & Social Optimum via exact safeguarded 1D Newton-Bisection Pairwise Frank-Wolfe polish (`max_kkt_regret <= 3.33e-15`), exact Roughgarden–Tardos degree-$p$ PoA auditing (`4/3` Braess affine, `2.1505` BPR quartic), closed-loop Optimal Pigouvian Marginal-Cost Tolling (`tolled_poa = 1.0000000000`), systematic single-edge Braess Paradox Auditor, and exact Atomic Congestion / Rosenthal Potential Games (ALL PNE enumeration, Monderer–Shapley `0.0` potential identity, Finite Improvement Property monotone descent, exact `PoA = 5/2` tight Christodoulou–Koutsoupias bound & `PoS`).
  - **Exact Algorithmic Bargaining Theory, Strategic Rubinstein Alternating-Offers & Competitive Fisher Market / CEEI Fair Division Kernel** (`solvers/bargaining_and_markets.py`, `games/bargaining_markets.py`): Exact Weighted Nash Bargaining (`NBS`, Pairwise Frank-Wolfe + analytical 1D Newton-Bisection certifying Supporting Hyperplane / Pareto gap `<= 1.9e-14`, Affine Scale Covariance, and IIA) & Kalai–Smorodinsky (`KSBS`, exact Utopia LPs + proportional-gain LP), Strategic Rubinstein (1982) + Binmore–Shaked–Sutton (1989) Alternating-Offers SPE (`0.0` one-shot deviation gain, Outside-Option Principle, Binmore–Rubinstein–Wolinsky continuous-time limit to asymmetric NBS), and Competitive Linear Fisher Markets / Varian (1974) CEEI Fair Division (Proportional Response + Dual Eisenberg–Gale + Devanur–Papadimitriou–Saberi–Vazirani MBB Component Polish + MBB Recovery LP certifying `0.0` Duality Gap, `0.0` Market Clearing error, `<= 1e-14` MBB Regret, `0.0` Pareto gap, exact Envy-Freeness, and Proportionality `>= 1.0`).
  - **Exact Principal-Agent Contract Theory, Team Moral Hazard & Adverse Selection / Non-Linear Screening Kernel** (`solvers/contract_theory.py`, `games/contract_markets.py`): Hidden-Action Moral Hazard via exact Min-Cost-Per-Action Limited-Liability LPs (`Holmström 1979`, `Grossman–Hart 1983`) certifying strict 4-tier hierarchy `First-Best > Optimal General LL > Optimal Monotone LL > Optimal Linear` with LP strong duality and exact **Dütting–Roughgarden–Talgam-Cohen (2019)** tight linear approximation bound (`V_Opt / V_Linear <= n`), Multi-Agent Team Moral Hazard (`Holmström 1982` Budget-Breaking Impossibility + `Babaioff–Feldman–Nisan 2006` exact $2^K$ Nash-implementable team contract search), and Adverse Selection Non-Linear Screening (`Mussa–Rosen 1978`, `Baron–Myerson 1982`, `Maskin–Riley 1984`) via exact PAVA-Ironed Virtual Valuations independently double-certified against an unconstrained $T \times T$ global IC/IR Convex QP (`<= 1e-11`), certifying No Distortion at the Top, Downward Distortion Below, Zero Bottom Rent, `0.0` Global IC Regret, and strict Menu Lift over Posted Pricing.
  - **Quasi-Perfect / Trembling-Hand Refinement** (`refinement.py`): Selten (1975) / Miltersen-Sørensen (2010) two-sided trembling-hand LP/MILP + off-path sequential rationality certifier (`singleton_subgame_max_regret == 0.0` across all 8 games, eliminating non-credible threats).
  - **Online Dirichlet-Bayesian Safe-Exploitation** (`online_bayesian.py`): Zero-knowledge online opponent adaptation with hard per-step worst-case safety bounds verified against bait-and-switch adversaries.
- **Independent Formal Verifier** (`src/win_anygame/kernel/verifier.py`):
  - Re-audits primal feasibility, terminal probability mass conservation, LP-vs-DP best-response equality, and Sequence-Form LP strict-dominance compliance (`FormalProofReceipt`).

## Verified Benchmarks & Quickstart

- **Exact Equilibria**: Nash / Sequence-Form LP (`max_eps <= 3.55e-15`), Strong Stackelberg (`f_gap < 1e-11`), EFCE/EFCCE (`<= 1e-13`), MPE KKT-Newton (`<= 1e-12`), Fisher Market / CEEI (`0.0` duality gap & market-clearing error).
- **Live External Provenance (`data/external/provenance_manifest.json`)**: `48` SHA-256-sealed endpoints across `23` SEC EDGAR XBRL companies, Azure CPU/GPU spot pricing, GSA CALC+, UK FTS, EU TED v3, US Treasury yields, ECB FX, and World Bank macro indicators.
- **Automated Test Suite**: `pytest -v` -> **162 / 162 tests PASS** (`numpy` + `scipy`, zero failures).

### Python API

```python
from win_anygame.games.registry import build_builtin_game
from win_anygame.solvers.sequence_lp import solve_zero_sum_lp

game = build_builtin_game("kuhn_poker")
result = solve_zero_sum_lp(game)
print("game_value_p0=", result.game_value_p0, "duality_gap=", result.duality_gap)
```

### CLI

```bash
# Run full automated invariant + adversarial + protocol test suite
pytest -v

# List all 8 compiled canonical & live-data-calibrated games
python3 -m win_anygame.cli list-games

# Verify live SHA-256 external data provenance
python3 -m win_anygame.cli verify-provenance

# Solve any builtin game or declarative GameSpecIR JSON and emit a SHA-256 receipt
python3 -m win_anygame.cli solve --game enterprise_saas_renewal --output artifacts/saas_solve.json
python3 -m win_anygame.cli verify-receipt artifacts/saas_solve.json

# Compute exact Extensive-Form Strong Stackelberg Equilibrium (EF-SSE) commitment strategy
python3 -m win_anygame.cli stackelberg --game enterprise_saas_renewal --leader 0 --output artifacts/saas_sse.json

# Real-time Safe Nested Subgame Solving (Reach-Maxmargin / Maxmargin / Gadget LP / General-Sum Safe)
python3 -m win_anygame.cli resolve-subgame --game leduc_holdem --public-tag "|K|kk/" --method reach_maxmargin --blueprint-cfr-iters 20 --output artifacts/leduc_subgame.json

# Solve N-player (N >= 2) builtin or declarative JSON games for exact EFCE/EFCCE/NFCCE or Welfare CE LP
python3 -m win_anygame.cli solve-nplayer --game kuhn_poker_3p --method icfr_efce --output artifacts/kuhn3p_efce.json
python3 -m win_anygame.cli solve-nplayer --game congestion_chicken_3p --method welfare_ce_lp --output artifacts/chicken3p_ce.json

# Compute exact realizable Welfare-Optimal EFCE / EFCCE / NFCCE mediator mechanism (von Stengel-Forges + Dantzig-Wolfe CG)
python3 -m win_anygame.cli efce-welfare --game two_sided_marketplace_take_rate_duel --concept efce --output artifacts/mkt_efce.json

# Compute exact Adversarial Team-Maxmin Equilibrium with Correlation (TMECor) & 3-tier hierarchy (TME <= TMECor <= Omniscient)
python3 -m win_anygame.cli tmecor --game kuhn_poker_3p --team 0,2 --adversary 1 --output artifacts/kuhn3p_tmecor.json
python3 -m win_anygame.cli tmecor --game enterprise_dual_buyer_defense_2v1 --team 0,1 --adversary 2 --output artifacts/ent_tmecor.json

# Exact Bayesian Persuasion & Multi-Receiver BCE Information Design (Kamenica-Gentzkow + Bergemann-Morris)
python3 -m win_anygame.cli persuasion --scenario kg_prosecutor_judge --output artifacts/kg_bp.json
python3 -m win_anygame.cli persuasion --scenario cloud_gpu_capacity_disclosure_2r --output artifacts/gpu_bce.json

# Exact Optimal Mechanism & Automated Auction Design (Myerson, Multi-Item MILP/Lottery LP, Combinatorial VCG/DSIC)
python3 -m win_anygame.cli mechanism-design --scenario myerson_asymmetric_irregular_auction --output artifacts/myerson.json
python3 -m win_anygame.cli mechanism-design --scenario hart_nisan_lottery_menu_2item --output artifacts/lottery.json
python3 -m win_anygame.cli mechanism-design --scenario cloud_gpu_combinatorial_2x2 --output artifacts/gpu_comb.json

# Exact Cooperative TU Games (Core, Bondareva-Shapley, Nucleolus/Kohlberg, Shapley) & Matching Markets (Gale-Shapley DA, TTC)
python3 -m win_anygame.cli cooperative-matching --scenario aumann_maschler_talmud_bankruptcy --output artifacts/talmud.json
python3 -m win_anygame.cli cooperative-matching --scenario cloud_consortium_gpu_pooling_coop --output artifacts/gpu_coop.json
python3 -m win_anygame.cli cooperative-matching --scenario enterprise_saas_vendor_matching_da --output artifacts/saas_da.json
python3 -m win_anygame.cli cooperative-matching --scenario multi_tenant_gpu_slot_exchange_ttc --output artifacts/gpu_ttc.json

# Exact Infinite-Horizon Discounted Stochastic / Markov Games (Hoffman-Karp, MPE, CMPE) & Repeated-Game Folk Theorem SPE
python3 -m win_anygame.cli stochastic-game --scenario blackwell_ferguson_big_match --output artifacts/big_match.json
python3 -m win_anygame.cli stochastic-game --scenario cyclic_cloud_grid_cmpe --output artifacts/grid_cmpe.json
python3 -m win_anygame.cli stochastic-game --scenario saas_oligopoly_repeated_folk_theorem --output artifacts/saas_folk.json

# Exact Congestion / Network Routing Games (Wardrop, Pigouvian Tolling, Braess Audit) & Atomic Rosenthal Potential Games
python3 -m win_anygame.cli congestion-routing --scenario braess_1968_paradox_network --output artifacts/braess.json
python3 -m win_anygame.cli congestion-routing --scenario transatlantic_cloud_cdn_backbone_braess --output artifacts/cdn_braess.json
python3 -m win_anygame.cli congestion-routing --scenario christodoulou_koutsoupias_atomic_poa_5_2 --output artifacts/atomic_poa.json

# Exact Axiomatic Bargaining (NBS & KSBS), Rubinstein Outside-Option SPE & Competitive Fisher / CEEI Markets
python3 -m win_anygame.cli bargaining-markets --scenario nash_vs_kalai_smorodinsky_asymmetric_frontier --output artifacts/nbs_ksbs.json
python3 -m win_anygame.cli bargaining-markets --scenario rubinstein_outside_option_saas_renewal --output artifacts/rubinstein.json
python3 -m win_anygame.cli bargaining-markets --scenario fisher_market_ceei_equal_incomes_canonical --output artifacts/ceei.json
python3 -m win_anygame.cli bargaining-markets --scenario multi_tenant_cloud_gpu_fisher_market --output artifacts/gpu_fisher.json

# Exact Principal-Agent Moral Hazard (General/Monotone/Linear + DRTC), Team Moral Hazard & Non-Linear Screening Menus
python3 -m win_anygame.cli contract-theory --scenario drtc_linear_vs_optimal_contract_canonical --output artifacts/drtc_contract.json
python3 -m win_anygame.cli contract-theory --scenario holmstrom_team_moral_hazard_budget_breaking --output artifacts/holmstrom_team.json
python3 -m win_anygame.cli contract-theory --scenario mussa_rosen_irregular_ironed_screening_canonical --output artifacts/mussa_rosen.json
python3 -m win_anygame.cli contract-theory --scenario enterprise_ai_saas_tiered_screening_menu --output artifacts/saas_menu.json

# Run full 8-game reproducible benchmark
python3 -m win_anygame.cli benchmark --trials 10000 --seed 20261204 --output artifacts/gen3_benchmark_proof.json
python3 -m win_anygame.cli verify-receipt artifacts/gen3_benchmark_proof.json

# Run Emperor Shell HTTP server & stdio MCP server
python3 -m win_anygame.cli serve --host 127.0.0.1 --port 8088
python3 -m win_anygame.cli mcp

# Run static & cryptographic guardrail / zero-secret-leak audit
python3 scripts/verify_guardrails.py
```

## License

[MIT](LICENSE)
