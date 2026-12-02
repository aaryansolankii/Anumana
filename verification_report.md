# CARMA structural verification

`carma-tiny` | torch 2.15.0+cpu | 2026-12-02 20:44:20

**230 of 230 checks passed.**

Every check is weight-independent: it follows from the architecture, not from
training. The model is untrained, so nothing here speaks to reasoning quality.
Section M checks the TASKS, not the model: whether each target is a function of
the tokens the model is given.

## A. Shapes, dtypes, finiteness

| check | result | measured | expected | note |
|---|---|---|---|---|
| A1_logits_shape | PASS | (2, 24, 4096) | (2, 24, 4096) |  |
| A2_slots_shape | PASS | (2, 24, 8, 128) | (2, 24, 8, 128) | per-position slot states (causal workspace) |
| A3_adjacency_shape | PASS | (2, 8, 8) | (2, 8, 8) |  |
| A4_all_outputs_finite | PASS | 0 non-finite tensors | 0 | [] |
| A5_adjacency_in_unit_interval | PASS | [0.000, 0.000] | [0, 1] |  |
| A6_no_self_loops | PASS | 0.0 | 0.0 |  |
| A7_attention_sink_column_present | PASS | 11 | 11 | T+1 keys: one position-free sink plus the sequence |
| A8_causal_mask_still_holds_with_sink | PASS | 0.0 | 0.0 | position 0 attends only to the sink and itself |
| A9_rows_sum_to_one | PASS | 2.384e-07 | < 1e-5 |  |
| A10_loop_index_embedding_present | PASS | 4 | 4 | a weight-tied loop without an iteration index carries an approximation-rate penalty |

## B. Determinism

| check | result | measured | expected | note |
|---|---|---|---|---|
| B1_bitwise_reproducible | PASS | 0.0 | 0.0 (identical) |  |
| B2_default_init_is_deterministic | PASS | 0.0 | 0.0 across RNG seeds | state_init_std=0: the latent state comes from the prelude, not from noise |
| B3_stochastic_arm_is_stochastic | PASS | 4.9707 | > 0 | the state_init_std>0 ablation arm remains available and does vary |

## C. Halting distribution

| check | result | measured | expected | note |
|---|---|---|---|---|
| C1_distribution_normalised | PASS | 1.192e-07 | < 1e-6 | checked R = 1..4 |
| C2_nonnegative | PASS | 0.00014658707368653268 | >= 0 |  |
| C3_normalised_random_lambdas | PASS | 5.960e-08 | < 1e-6 |  |
| C4_lambda_to_1_halts_first | PASS | 0.9999989867210388 | > 0.999 |  |
| C5_lambda_to_0_runs_full | PASS | 0.9999969601631165 | > 0.999 |  |
| C6_kl_finite_nonneg | PASS | [0.0260, 0.9664] | finite, >= 0 |  |
| C7_adaptive_depth_in_range | PASS | 4 | [1, 4] |  |

## D. Causal engine

| check | result | measured | expected | note |
|---|---|---|---|---|
| D0_no_supplied_graph_no_edges | PASS | 0.0 | 0 | the structure head still proposes a graph, but it does not drive the mechanism |
| D1_P1_null_intervention_identity_hard | PASS | 2.384e-07 | < 1e-5 | relative to |z|max = 3.335 |
| D2_P1_null_intervention_identity_soft | PASS | 2.682e-07 | < 1e-5 |  |
| D3_P1_on_chain_0-1-2-3 | PASS | 2.384e-07 | < 1e-5 |  |
| D3_P1_on_fork_0-{1,2} | PASS | 1.192e-07 | < 1e-5 |  |
| D3_P1_on_collider_{0,1}-2 | PASS | 1.192e-07 | < 1e-5 |  |
| D3_P1_on_diamond | PASS | 2.384e-07 | < 1e-5 |  |
| D4_P2_nondescendants_exactly_zero | PASS | 0.0 for every non-descendant | exactly 0.0 | 4 planted graphs, every node intervened |
| D5_P2_descendants_strictly_move | PASS | all > 0 | > 0 | sensitive to init scale; see D9 |
| D6_h_zero_on_dag | PASS | 0.000e+00 | 0 | log-det form |
| D7_h_zero_on_dag_expm | PASS | 0.000e+00 | 0 | matrix-exp form |
| D8_h_positive_on_cycle | PASS | 1.0862 | > 0 | log-det leaves its domain and falls back to matrix-exp |
| D9_induced_hard_graph_is_acyclic | PASS | 0.000e+00 | 0 | 18 edges from the top-3 readout |
| D10_graph_surgery_cuts_parents | PASS | 0.0 | 0.0 |  |
| D11_per_hop_gain_fan_in | PASS | 1.705e-01 | > 1e-2 | flat_0.02 scheme gives 2.61e-04 -- 2-hop horizon in fp32 |

## E. Global workspace

| check | result | measured | expected | note |
|---|---|---|---|---|
| E1_slot_count_independent_of_T8 | PASS | 8 | 8 | capacity per position does not grow with input length (state is (B,T,S,D)) |
| E2_competition_normalised_over_slots_T8 | PASS | 1.192e-07 | < 1e-5 | softmax runs over the slot axis: tokens compete for a fixed budget |
| E1_slot_count_independent_of_T64 | PASS | 8 | 8 | capacity per position does not grow with input length (state is (B,T,S,D)) |
| E2_competition_normalised_over_slots_T64 | PASS | 2.384e-07 | < 1e-5 | softmax runs over the slot axis: tokens compete for a fixed budget |
| E3_no_slot_collapse_at_init | PASS | 1.057 | < 3.0 | entropy 2.078 of max 2.079 |
| E4_slot_update_permutation_equivariant | PASS | 9.537e-07 | < 1e-5 | slots carry no positional identity; only the learned mu does |
| E5_broadcast_gate_starts_closed | PASS | 0.1192 | < 0.2 | broadcast is reported to amplify internal noise; the model must pay to open it |
| E6_cumulative_write_matches_prefix_formula | PASS | 8.941e-07 | < 1e-5 | slots_t = cumsum(w v) / cumsum(w) over tokens <= t, then write_mlp |
| E7_noncausal_module_gated_off_for_decoders | PASS | encoder build ok, decoder build refused | refused | only the audit of pre-v8 checkpoints may pass allow_noncausal_legacy |
| E9_folded_broadcast_equals_direct | PASS | 3.539e-08 | < 1e-5 | Wk/Wv folded around the slot mix: O(T D^2) instead of O(T S D^2), same function |
| E8_gru_and_iterations_absent_in_causal_mode | PASS | gru=absent | absent | one write iteration, position-independent queries (see carma/workspace.py) |

## F. Episodic memory

| check | result | measured | expected | note |
|---|---|---|---|---|
| F1_starts_empty | PASS | 0 | 0 |  |
| F2_empty_read_is_finite | PASS | 0.0 | 0.0 and finite |  |
| F3_read_after_write | PASS | 0.0000 | < 0.3 | top-1 cosine 1.0000; top-2 softmax blends neighbours |
| F4_read_after_write_top1_exact | PASS | 0.000e+00 | < 1e-5 | with top_k=1 retrieval is exact |
| F5_capacity_bounded | PASS | 16/16 | 16/16 | 43 writes into 16 slots; LRU eviction, no growth |
| F6_reset_clears | PASS | 0 | 0 |  |

## G. Mixture of experts

| check | result | measured | expected | note |
|---|---|---|---|---|
| G1_output_shape | PASS | (2, 32, 128) | (2, 32, 128) |  |
| G2_load_fractions_sum_to_one | PASS | 1.000000 | 1.0 |  |
| G3_exactly_k_experts_per_token | PASS | 2 | 2 | and distinct |
| G4_combine_weights_normalised | PASS | 1.192e-07 | < 1e-5 |  |
| G5_bias_rule_flattens_ema_load | PASS | with rule 1.013 vs without 1.982 | with < without | 400 steps, router deliberately collapsed onto one expert; max/mean of the EMA load |
| G6_instantaneous_load_stays_lumpy | PASS | 2.000 | > 1.5 (still lumpy) | expected: tied router scores make the per-step assignment oscillate between experts rather than spread within a step. The rule balances the average, not the step. |

## H. World model

| check | result | measured | expected | note |
|---|---|---|---|---|
| H1_rollout_shape | PASS | (4, 2, 64) | (4, 2, 64) |  |
| H2_ema_target_starts_as_copy | PASS | 0.0 | 0.0 |  |
| H3_target_has_no_grad | PASS | all requires_grad=False | True |  |
| H4_ema_moves_target_toward_online | PASS | 0.39046 -> 0.38889 | decreasing |  |
| H5_latents_not_collapsed_at_init | PASS | 28.69 | > 2.0 | min per-dim std 0.1166; collapse would drive rank to 1 |
| H6_predictor_is_not_identity | PASS | 0.0684 | > 1e-3 relative change | a predictor that returns its input predicts nothing |
| H7_no_gradient_into_target_branch | PASS | 0 target tensors with .grad | 0 | stop-gradient, not the EMA, is the operative anti-collapse ingredient |

## I. Gradient flow

| check | result | measured | expected | note |
|---|---|---|---|---|
| I1_every_parameter_reached | PASS | 0 unreached of 159 | 0 | causal graph supplied;  |
| I1b_mechanisms_inert_without_a_graph | PASS | 5 of 10 mechanism tensors receive no gradient | > 0 | no graph means no edges means no messages: the SCM has nothing to compute |
| I2_no_nonfinite_gradients | PASS | 0 | 0 |  |
| I3_global_grad_norm_finite | PASS | 57.303 | finite, > 0 |  |
| I4_interventional_terms_conditional | PASS | present with supervision, absent without | conditional | Pearl layer-2/3 terms cannot be synthesised from observational data |
| I5_memory_arm_fully_trainable | PASS | 0 unreached of 170 | 0 | memory on, induced graph, all supervised terms active;  |

## J. Compute/parameter decoupling

| check | result | measured | expected | note |
|---|---|---|---|---|
| J1_meta_count_matches_real | PASS | 1,880,990 vs 1,880,990 | equal |  |
| J2_flops_grow_with_depth | PASS | 0.551 -> 1.449 GFLOP | increasing | R = 1 -> 4; parameter count unchanged at 1,880,990 |
| J3_walltime_grows_with_depth | PASS | 34 ms -> 88 ms | increasing |  |
| J4_config_roundtrip | PASS | identical | identical |  |

## K. Depth extrapolation and initialisation

| check | result | measured | expected | note |
|---|---|---|---|---|
| K1_learned_table_clamps_depth | PASS | asked 12, ran 4 | 4 | a learned loop-index table has r_max rows; deeper inference is undefined and must not be faked |
| K2_sinusoidal_runs_past_r_max | PASS | ran 12 loops, 12 distinct loop codes | 12 and 12 | the 2R / 3R evaluations need every loop index defined and distinguishable |
| K3_init_n_res_override_sets_residual_scale | PASS | res_scale 0.1581, measured 0.1587, params 1,880,990 | 0.1581, params 1,880,990 | the override changes the init scale and nothing else |
| K4_zero_init_out_projections | PASS | 0 of 17 non-zero at init; 17 receive gradient | 0 of 17; > 0 | --out-init zero: every residual branch starts at exactly 0 and is still trainable |

## L. Causality of every arm on every task (v8; v9 adds sudoku, arith and both edge formats; v9.1 adds looped_clean_ws)

| check | result | measured | expected | note |
|---|---|---|---|---|
| L1_toy_grounded | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_ablated | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_params | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_flops | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_cot | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..46 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_workspace | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_looped_stripped | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_toy_looped_untied | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_looped_clean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_toy_dense_perceiver | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_registers | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_looped_clean_ws | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_toy_looped_clean_sum | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_toy_looped_clean_mean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_maze_grounded | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_maze_ablated | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_maze_dense_params | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_maze_dense_flops | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_maze_dense_cot | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_maze_dense_workspace | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_maze_looped_stripped | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_maze_looped_untied | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_maze_looped_clean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_maze_dense_perceiver | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_maze_dense_registers | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_maze_looped_clean_ws | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_maze_looped_clean_sum | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_maze_looped_clean_mean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..34 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_sudoku_grounded | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_sudoku_ablated | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_sudoku_dense_params | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_sudoku_dense_flops | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_sudoku_dense_cot | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_sudoku_dense_workspace | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_sudoku_looped_stripped | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_sudoku_looped_untied | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_sudoku_looped_clean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_sudoku_dense_perceiver | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_sudoku_dense_registers | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_sudoku_looped_clean_ws | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_sudoku_looped_clean_sum | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_sudoku_looped_clean_mean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..33 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_arith_grounded | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_arith_ablated | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_arith_dense_params | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_arith_dense_flops | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_arith_dense_cot | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_arith_dense_workspace | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_arith_looped_stripped | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_arith_looped_untied | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_arith_looped_clean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_arith_dense_perceiver | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_arith_dense_registers | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_arith_looped_clean_ws | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_arith_looped_clean_sum | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_arith_looped_clean_mean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..12 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L7_toy_hidden_format_grounded | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_ablated | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_dense_params | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_dense_flops | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_dense_cot | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..40 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_dense_workspace | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_looped_stripped | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_looped_untied | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_looped_clean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_dense_perceiver | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_dense_registers | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_looped_clean_ws | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_looped_clean_sum | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L7_toy_hidden_format_looped_clean_mean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | v8 edge format (hidden / unit) |
| L8_toy_unit_format_looped_clean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | --edge-weights unit (phase W) |
| L8_toy_unit_format_looped_clean_ws | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | --edge-weights unit (phase W) |
| L8_toy_unit_format_looped_clean_sum | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | --edge-weights unit (phase W) |
| L8_toy_unit_format_looped_clean_mean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | --edge-weights unit (phase W) |
| L6_sparse_moe_path_rounding_bounded | PASS | max 0.0e+00; nonzero in 0 of 45 MoE arm-task pairs | < 1e-4 | NOT exact: routed-token GEMM row sets depend on other tokens; --moe-compute exact is bitwise |
| L2_detects_legacy_leak_dense_workspace | PASS | max|dlogit| 1.599e+00 | > 0 (leak detected) | pre-v8 non-causal workspace rebuilt via allow_noncausal_legacy |
| L2_detects_legacy_leak_grounded | PASS | max|dlogit| 9.627e-01 | > 0 (leak detected) | pre-v8 non-causal workspace rebuilt via allow_noncausal_legacy |
| L2_detects_legacy_leak_looped_untied | PASS | max|dlogit| 8.891e-01 | > 0 (leak detected) | pre-v8 non-causal workspace rebuilt via allow_noncausal_legacy |
| L9_detects_noncausal_workspace_in_looped_clean_ws | PASS | max|dlogit| 2.474e-01 | > 0 (leak detected) | the arm's workspace replaced by the pre-v8 global write |
| L3_guard_refuses_noncausal_maze_run | PASS | [causal] dense_workspace on --task maze is NOT causal (max |d logit| 1 | SystemExit | hard error before the first step, not a warning |
| L4_answer_token_never_in_toy_input | PASS | shown/plain: len 93 (=ans_pos); shown/cot: len 118; unit/plain: len 69 (=ans_pos); unit/cot: len 94; hidden/plain: len 69 (=ans_pos); hidden/cot: len 94 | absent | inputs are truncated at the ANS cue (CoT: blanked after each example's own cue) |
| L5_hop3plus_reaches_200_at_N12 | PASS | v8 205 (21,504 draws); v7 rule 135 (14,336 draws) | >= 200 | v7 stopped at the first batch with no example of an under-filled stratum |

## M. Identifiability: a token-only oracle scores 1.0 on every stratum (v9)

| check | result | measured | expected | note |
|---|---|---|---|---|
| M1_oracle_shown_default_N12_K5_E24 | PASS | nondesc 1.000 (n=398) self 1.000 (n=231) hop1 1.000 (n=214) hop2 1.000 (n=210) hop3plus 1.000 (n=205) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_shown_hide_order | PASS | nondesc 1.000 (n=398) self 1.000 (n=117) hop1 1.000 (n=108) hop2 1.000 (n=110) hop3plus 1.000 (n=102) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_shown_topological_edges | PASS | nondesc 1.000 (n=398) self 1.000 (n=122) hop1 1.000 (n=141) hop2 1.000 (n=108) hop3plus 1.000 (n=101) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_shown_ood_N20_E40 | PASS | nondesc 1.000 (n=441) self 1.000 (n=112) hop1 1.000 (n=103) hop2 1.000 (n=110) hop3plus 1.000 (n=100) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_shown_K8 | PASS | nondesc 1.000 (n=398) self 1.000 (n=134) hop1 1.000 (n=138) hop2 1.000 (n=111) hop3plus 1.000 (n=101) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_shown_cot_compact | PASS | nondesc 1.000 (n=398) self 1.000 (n=134) hop1 1.000 (n=138) hop2 1.000 (n=111) hop3plus 1.000 (n=101) | 1.0 on every stratum | free-running input (through CHAIN); gold chain reproduced 1.000 |
| M1_oracle_unit_default_N12_K5_E24 | PASS | nondesc 1.000 (n=398) self 1.000 (n=231) hop1 1.000 (n=214) hop2 1.000 (n=210) hop3plus 1.000 (n=205) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_unit_hide_order | PASS | nondesc 1.000 (n=398) self 1.000 (n=117) hop1 1.000 (n=108) hop2 1.000 (n=110) hop3plus 1.000 (n=102) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_unit_topological_edges | PASS | nondesc 1.000 (n=398) self 1.000 (n=122) hop1 1.000 (n=141) hop2 1.000 (n=108) hop3plus 1.000 (n=101) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_unit_ood_N20_E40 | PASS | nondesc 1.000 (n=441) self 1.000 (n=112) hop1 1.000 (n=103) hop2 1.000 (n=110) hop3plus 1.000 (n=100) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_unit_K8 | PASS | nondesc 1.000 (n=398) self 1.000 (n=134) hop1 1.000 (n=138) hop2 1.000 (n=111) hop3plus 1.000 (n=101) | 1.0 on every stratum | oracle reads the input truncated at the ANS cue |
| M1_oracle_unit_cot_compact | PASS | nondesc 1.000 (n=398) self 1.000 (n=134) hop1 1.000 (n=138) hop2 1.000 (n=111) hop3plus 1.000 (n=101) | 1.0 on every stratum | free-running input (through CHAIN); gold chain reproduced 1.000 |
| M2_hidden_weights_unidentifiable | PASS | nondesc 1.000 (n=398) self 1.000 (n=231) hop1 0.379 (n=214) hop2 0.390 (n=210) hop3plus 0.361 (n=205) | nondesc/self 1.0; every hop stratum in (1/K, 0.6) | Monte Carlo Bayes ceiling: W resampled from the prior (64 draws), U re-abducted |
| M2b_hidden_ceiling_near_single_path_closed_form | PASS | hop1 0.379 hop2 0.390 hop3plus 0.361 | each within 0.08 of 0.40 | single-path closed form at K=5: P(null do) + P(not null)/(K-1) = 0.2 + 0.8/4 = 0.40 |
| M3_overwriting_weight_tokens_breaks_the_oracle | PASS | nondesc 1.000 (n=398) self 1.000 (n=231) hop1 0.341 (n=214) hop2 0.386 (n=210) hop3plus 0.351 (n=205) | hop strata < 0.6, nondesc/self 1.0 | all WGT tokens rewritten to WGT_1 in the input: the answer follows the tokens, not the generator |
| M4_oracle_reads_only_model_input_tokens | PASS | predictions unchanged with every generator array randomised: True; input len 93 (= ans_pos, answer absent); CoT input len 93 (ends at CHAIN) | token-only | toy_oracle(spec, list[int]); spec is a tuple of token ids |
| M5_shown_is_hidden_plus_one_weight_token_per_edge | PASS | default: T 71->95, vocab 26->30; {'hide_order': True}: T 71->95, vocab 26->30; {'edge_order': 'topological'}: T 71->95, vocab 26->30; {'cot': True}: T 96->120, vocab 26->30; {'vocab_vars': 20}: T 71->95, vocab 34->38 | T + E, vocab + (K-1), same worlds | shown with its weight column deleted equals hidden token for token; one seed, same graphs/answers |
| M6_parity_decodes_weights_from_tokens | PASS | 12 mode x format combinations decode A and W exactly; one altered weight token caught: True; hidden has nothing to parse: True | exact decode, tamper detected |  |
| M7_sample_strata_and_rebalanced_identifiable | PASS | hop1-only batch all hop 1: True; rebalanced mix null=0.25 hop1=0.25 hop2=0.25 hop3plus=0.25; oracle 1.0 on both | parity + oracle 1.0 |  |
| M8a_hidden_refused_without_allow_flag | PASS | [identifiability] --edge-weights hidden: the SCM's edge weig... | SystemExit; passes with --allow-unidentifiable | raised in main() before any model is built; no checkpoint written |
| M8b_cot_with_hidden_order_refused | PASS | answer ceiling 1.000, gold-chain ceiling 0.425 | answer 1.0, chain < 1.0, SystemExit | the chain is emitted in TRUE topological order, which relabelled tokens do not determine |
| M8c_oracle_guard_catches_a_world_that_hides_its_weights | PASS | [identifiability] dense_flops on --task toy --edge-weights unit: an or... | SystemExit before step 0 | v8's defect re-created under a `unit` label: weights sampled, not in the tokens |
| M8d_oracle_guard_covers_procedural_tasks | PASS | [identifiability] --task arith: a prompt-only oracle does not reach 1.... | SystemExit before step 0 | an arithmetic task whose last answer digit is random is refused |
| M9_oracle_arith_4digit | PASS | carry0 1.000 (n=168) carry1 1.000 (n=512) carry2 1.000 (n=732) carry3plus 1.000 (n=636) | 1.0 on every stratum | prompt-only solver (tokens before the first scored position); no hidden parameter |
| M9_oracle_maze_7x7 | PASS | len1-3 1.000 (n=799) len4-6 1.000 (n=645) len7-10 1.000 (n=490) len11plus 1.000 (n=114) | 1.0 on every stratum | prompt-only solver (tokens before the first scored position); no hidden parameter |
| M9_oracle_sudoku_4x4 | PASS | blanks_q1 1.000 (n=389) blanks_q2 1.000 (n=432) blanks_q3 1.000 (n=368) blanks_q4 1.000 (n=859) | 1.0 on every stratum | prompt-only solver (tokens before the first scored position); no hidden parameter |
| M9_oracle_sudoku_9x9 | PASS | blanks_q1 1.000 (n=136) blanks_q2 1.000 (n=98) blanks_q3 1.000 (n=158) blanks_q4 1.000 (n=120) | 1.0 on every stratum | prompt-only solver (tokens before the first scored position); no hidden parameter |
| M9b_oracles_count_solutions_not_assume_one | PASS | maze with two shortest paths -> None; empty sudoku -> None | None, None | an ambiguous prompt scores as a miss, so a non-unique target cannot pass M9 |
| M10a_v8_checkpoint_audits_as_hidden | PASS | 12 audit rows, harness v8, edge_weights hidden, hop1 oracle ceiling 0.42 | loads; ceiling reported | a checkpoint whose saved args predate --edge-weights |
| M10b_v8_checkpoint_resumes_only_as_hidden | PASS | shown run refused: True; hidden run continued 4 -> 6 steps | refused under shown; continues under hidden --allow-unidentifiable |  |
| M11_eval_csv_carries_oracle_ceiling | PASS | 57 answer rows with edge_weights + oracle_ceiling; old-header file -> eval_x_v9.3.csv | columns present; older CSVs never appended to |  |
| M12_gate_flag | PASS | 0.995 -> pass; 0.42 -> FAILED; unknown stratum rejected: True | pass / FAILED | main() exits with status 3 when a gated run fails |

## N. looped_clean_ws = looped_clean + the causal slot workspace, one variable (v9.1)

| check | result | measured | expected | note |
|---|---|---|---|---|
| N1_same_seed_shared_parameters_bit_identical | PASS | max |d param| 0.0e+00 over 58 shared tensors; 15 extra tensors, all workspace.* | 0.0; extra keys only under workspace. | shown and unit, --out-init zero and scaled |
| N2_global_rng_state_after_build_identical | PASS | torch global RNG state equal after build_model | equal | the workspace is initialised from a private generator; later global draws coincide |
| N3_write_gate_zero_reproduces_looped_clean_logits | PASS | max |d logit| 0.0e+00, max broadcast RMS 0.0e+00 over 8 cases | <= 1e-5 (and broadcast 0) | shown and unit; init and noise-perturbed weights; 1 and R loops; gate = workspace.bcast_gate, the module's only path into the token stream |
| N4_gate_open_changes_the_logits | PASS | min over the same 8 cases: |d logit| 0.248, broadcast RMS 0.0323 | > 1e-3 and > 0 | positive control: the workspace is wired into the forward, so N3 is not vacuous |
| N5_workspace_is_dense_workspaces_module_default_8_slots | PASS | GlobalWorkspace, causal True, write_mode competition, 8 slots with a preset default of 16 (4 with --n-slots 4); 15 tensors, shapes equal to dense_workspace's | same class, config and parameter shapes; 8 slots | dense_workspace built with --n-slots 8 |
| N6_one_visit_per_loop_pass_slots_carried_with_gradient | PASS | visits {loops: (calls, diagnostics, executed)} = {1: (1, 1, 1), 2: (2, 2, 2)}; visit 2 input is visit 1 output: True; per-position slots (3, 29, 8, 64); max |d slots_2 / d slots_1| 2.70e+00 | calls == loops; carried; gradient > 0 | full BPTT: the slot state is not detached between passes |
| N7_plain_ce_reaches_every_workspace_parameter | PASS | loss terms ['lm', 'total']; total is lm: True; |lm - CE| 0.0e+00; workspace parameters without gradient: none | lm == total == CE; none | --out-init scaled (under zero, out_proj starts at 0 and gates the rest at step 0) |
| N8_arm_definition_differs_only_in_the_workspace | PASS | meta keys that differ: ['arm', 'params', 'trainable', 'workspace']; added: ['n_slots', 'workspace_causal', 'workspace_params', 'workspace_visits', 'write_mode', 'ws_mlp']; forward/loss/init are LoopedClean's own functions: True; MoE modules: False; params 261,888 = 216,000 + 45,888 | arm, params, trainable, workspace | not a CARMA arm: no auxiliary loss, PonderNet or halting path in run_one |
| N9_workspace_init_follows_the_dense_rule | PASS | std / (fan-in rule, out_proj x res_scale): min 0.989 max 1.016 over 9 Linear layers; --out-init zero: out_proj max 0.0e+00, |d logit| vs looped_clean at init 0.0e+00, core wo/w2 non-zero: True | ratios in (0.9, 1.1); out_proj 0; 0.0 | under the default --out-init zero the arm starts as looped_clean's function |
| N10_tag_always_carries_the_slot_count | PASS | toy_looped_clean_ws_seed0_S8_w-unit (default) = toy_looped_clean_ws_seed0_S8_w-unit (--n-slots 8); toy_looped_clean_seed0_w-unit | equal; looped_clean's v9 tag unchanged | the default and an explicit --n-slots 8 are one run |
| N11a_copy_gate_applies | PASS | copy strata 0.40 -> FAILED ('REPORT AS A FAILED RUN' printed: True); 0.95 -> pass | FAILED / pass | a workspace run that cannot copy is a failed run, not evidence about the workspace |
| N11b_oracle_guard_applies | PASS | [identifiability] looped_clean_ws on --task toy --edge-weights unit: a... | SystemExit before step 0 | a `unit` world that hides its weights is refused for this arm too |
| N11c_causality_guard_applies_no_legacy_form | PASS | [causal] looped_clean_ws on --task toy is NOT causal (max |d... | legacy build: looped_clean_ws (v9.1) has no pre-v8 for... | SystemExit before step 0; legacy build refused | non-causal workspace swapped in; the arm cannot be built non-causal |
| N12_cpu_run_prints_budget_and_resumes | PASS | toy_looped_clean_ws_seed0_S8_w-unit: 4 -> 6 steps (resumed with --n-slots 8); causal probe 0.0e+00; oracle ceiling 1.000; copy gate FAILED (expected at 6 steps); params 261,888 vs looped_clean 216,000; MFLOP/ex 35.80 vs 18.58 (x1.93, tiny preset) | runs, resumes, twin budget = an independent looped_clean build | tiny preset on CPU; no accuracy is claimed |
| N13_report_reads_v9_and_v9_1_rows_together | PASS | v9 run listed: True; v9.1 run listed: True; v8 run listed: False | True, True, False | phase W reads the existing v9 looped_clean seed 0 beside the new runs; v8 rows (another task) stay out |

## O. Per-example path statistics, the multi-path set and --rescore (v9.2; v9.2.1 controls)

| check | result | measured | expected | note |
|---|---|---|---|---|
| O1_path_sum_identity_reproduces_every_answer | PASS | 0 mismatches (answer or shortest path) in 12000 examples over 8 worlds | 0 | answer = z_y + S(x->y) * (v - z_x) mod K, S = path count under unit weights; computed from the model-input tokens in label space; unit/N6, unit/N12, unit/N12/hidden-order, unit/N20, shown/N6, shown/N12, shown/N12/hidden-order, shown/N20 |
| O2_token_path_counts_equal_matrix_power_counts | PASS | 0 of 800 examples differ in (P, L, delta, copy, single shift, P<=k); 23 have P >= 2 | 0 | independent count from the generator's adjacency; N=12, unit |
| O3_self_nondescendant_and_truncation_structure | PASS | self: P=1, L=0, single shift = answer: True; non-descendant: P=0, L=-1, single shift = copy = answer: True; paths<=k answer exact whenever k >= L: True; P<=k non-decreasing in k: True | all True | P counts the empty path, so one identity covers every stratum |
| O4_path_stats_read_nothing_after_the_query | PASS | identical for the model input, the full sequence and 200 sequences with every later token randomised | identical | the statistics cannot carry the answer token |
| O5_p_strata_and_single_shift_are_rows_header_unchanged | PASS | header = v9.1 header: True; metrics ['answer', 'answer_multipath', 'single_shift', 'single_shift_multipath']; P-strata n sum 521 = all 521; n(P=0) = n(nondesc) = 367; single shift on nondesc/self 1.0000/1.0000; baseline rows constant across steps: True | v9.1 header; 4 metrics; counts consistent | --eval-multipath training run on CPU; v9.2 appends to v9/v9.1 files |
| O6_single_shift_baseline_on_the_standard_set | PASS | single shift nondesc 1.000 (n=398)  self 1.000 (n=231)  hop1 0.818 (n=214)  hop2 0.690 (n=210)  hop3plus 0.722 (n=205); P strata {'P=0': 398, 'P=1': 657, 'P=2': 113, 'P>=3': 90} | equal to an independent computation from the generator's arrays | N=12, unit, --eval-seed 12345: 'reachable, so shift once' already scores this without counting paths |
| O7_multipath_set_400_per_hop_stratum_fixed_seed | PASS | 1215 examples, {'hop1': 406, 'hop2': 407, 'hop3plus': 402} (129,536 draws, seed 92000001); P min 2, max 17; oracle 1.000; single shift hop1 0.241  hop2 0.246  hop3plus 0.187; rebuilt identically: True; examples shared with the standard set: 0 | >= 400 each, P >= 2, oracle 1.0, deterministic, disjoint | N=12, unit weights |
| O8_rescore_reproduces_the_final_eval_and_trains_nothing | PASS | looped_clean: 38 final-eval rows reproduced: True; run directory and checkpoint untouched: True; 1597 per-example rows = set sizes: True; per-example 'correct' matches the eval rows: True; --rescore's own check against the run log: 19 of 19 rows | dense_flops: 38 final-eval rows reproduced: True; run directory and checkpoint untouched: True; 1597 per-example rows = set sizes: True; per-example 'correct' matches the eval rows: True; --rescore's own check against the run log: 19 of 19 rows | reproduced; untouched; consistent | default output directory = beside checkpoints/; CPU, tiny preset |
| O9_per_pass_readout_is_the_model_at_the_last_pass_and_causal | PASS | last-pass readout logits - model logits 0.0e+00 on 4 sets (0.0e+00 on noise-perturbed weights; strict bound 0.0001, strict fp32 against a separate eager forward); last-pass readout = model answer on 1.0000; requesting the readout changes the logits by 0.0e+00; pass-1 readout vs a 1-pass run differ by 1.68e+00 (1/R against 1/1 branch scale); max |d pass-logit| at <= p after perturbing tokens > p: 0.0e+00; models ['checkpoint', 'untrained']; 10 targets | <= bound; 0.0; > 0; 0.0 | coda + final norm + head on the state after each pass of the R-pass forward; untrained-model control rows present (its values are a measurement, not an invariant) |
| O10_smaller_world_rescored_larger_than_vocabulary_refused | PASS | N=4 world rescored with a model trained at N=6 (vocabulary for 8): 520 examples, largest variable index 3; N=10: [rescore] --eval-vars [10]: the checkpoint's vocabulary has ... | N=4 scored; N=10 SystemExit | --eval-vars 8 on a model trained at 12 is this case: no unseen token, every offset moved |
| O11_rescore_takes_the_model_from_the_checkpoint | PASS | explicit options of an empty command line: {}; --toy-values 7 --preset small ignored: ['preset', 'toy_values']; params 216,000 = the run's; default sizes [6, 8] = the run's; exit 0 | ignored; identical model | main(['--rescore', ...]) path; --multipath-per-stratum 0 and --no-untrained-control honoured |
| O12_rescore_guards_and_report | PASS | non-causal model failed: True after every file was written: True, failure in the JSON: '[causal]'; pre-v8 checkpoint refused: True; report has single-shift row: True, multi-path table: True, no baseline-only table: True | written then failed, refused, True, True, True | v9.2.1: the causality probe still fails the rescore, but only after the files are written; a pre-v8 checkpoint is refused before scoring |
| O13_readout_control_tiers_and_files_before_failure | PASS | tiers (0,-) (1e-4,-) (2.8e-3,1.0) (2.8e-3,0.999) (1e-2,1.0) (1.1e-2,1.0): [True, True, True, False, True, False]; strict_fp32 sets TF32 (False, False) and restores (True, True); strict bound forced below the gap: exit 0, verdicts ['pass (relaxed)']; both bounds forced below: exit 4, 10 of 10 files written for both checkpoints, 2 failures in the looped JSON, dense JSON passed: True; WARNING after the files: True | T T T F T F; (False, False); restored; 0 relaxed; 4, all files, failures recorded | strict <= 1e-4; relaxed <= 1e-2 only with last-pass = model answer on 1.0; controls never stop a rescore before its files exist |

## P. Key-addressed memory arms looped_clean_sum / looped_clean_mean (v9.3)

| check | result | measured | expected | note |
|---|---|---|---|---|
| P1_gamma_zero_reproduces_looped_clean_logits_exactly | PASS | unit/zero/sum: closed 0.0e+00, noisy closed 0.0e+00 (open 2.09); unit/zero/mean: closed 0.0e+00, noisy closed 0.0e+00 (open 1.70); unit/scaled/sum: closed 0.0e+00, noisy closed 0.0e+00 (open 3.24); unit/scaled/mean: closed 0.0e+00, noisy closed 0.0e+00 (open 2.15); shown/zero/sum: closed 0.0e+00, noisy closed 0.0e+00 (open 2.79); shown/zero/mean: closed 0.0e+00, noisy closed 0.0e+00 (open 1.62); shown/scaled/sum: closed 0.0e+00, noisy closed 0.0e+00 (open 4.97); shown/scaled/mean: closed 0.0e+00, noisy closed 0.0e+00 (open 2.36) | 0.0 (required <= 1e-5) | close_memory_() sets gamma = 0; also on noise-perturbed weights (memory and shared), against looped_clean with the same shared weights |
| P2_shared_parameters_rng_and_initial_function_are_looped_clean | PASS | unit/zero/sum: shared True, rng True, init diff 0; unit/zero/mean: shared True, rng True, init diff 0; unit/scaled/sum: shared True, rng True, init diff 2.6; unit/scaled/mean: shared True, rng True, init diff 2.3; shown/zero/sum: shared True, rng True, init diff 0; shown/zero/mean: shared True, rng True, init diff 0; shown/scaled/sum: shared True, rng True, init diff 3.3; shown/scaled/mean: shared True, rng True, init diff 3 | bit-identical; zero init: 0.0; scaled: differs | memory drawn from a private generator; W_o = 0 under --out-init zero; sum and mean draw identical memory weights |
| P3_memory_is_the_D2_formula_and_the_arms_differ_in_one_line | PASS | rel. error vs float64 recurrence F_t = sum beta v k^T, o = F q: sum 1.8e-07, mean 1.6e-07, output 9.8e-07; lines of KeyMemory.forward reading the flag: 1 (o = o / (self.eps + S.abs().sum(-1, keepdim=True)) if self.n...); d_k, d_v = 32, 64 | < 1e-5; 1 line | the reference is an explicit loop over t in float64 with the cumulative outer product; the mean read divides by eps + sum_{j<=t} beta_j |k_j . q_t| |
| P4_sum_read_counts_writes_mean_read_does_not | PASS | n identical writes, n = 1..5: sum read / (n x single) - 1 max 6.2e-07; mean read change 3.1e-06 | sum linear in n; mean constant | the property D2 tests: a normalised read is count-blind |
| P5_memory_causal_and_unmasked_memory_detected | PASS | module: max |d out| at <= p after perturbing h > p: 0.0e+00; the arm's causality probe on an unmasked memory: sum 2.38e+00, mean 8.97e-01 | 0.0; > 0 (leak detected) | section L probes both arms on toy (shown, hidden format, unit), maze, sudoku and arith; this is the negative control that the probe has power on these arms |
| P6_gradient_reaches_W_o_from_zero_init | PASS | sum: max |grad W_o| 2.47e-01, max |W_o| 0.0, gamma 1.0, visits 2; mean: max |grad W_o| 1.95e-01, max |W_o| 0.0, gamma 1.0, visits 2 | > 0 with W_o = 0; gamma 1; R visits | gamma starts at 1 so W_o is not stuck at its zero init |
| P7_budget_against_looped_clean_printed | PASS | sum: exit 0, memory 12,354 params (formula 12,354); vs looped_clean: params 228,354 vs 216,000 (+12,354, x1.057) | GFLOP/ex 0.020 vs 0.019 (+0.002, x1.087) | key memory, sum read, d_k 32 d_v 64, 2 visit | mean: exit 0, memory 12,354 params (formula 12,354); vs looped_clean: params 228,354 vs 216,000 (+12,354, x1.057) | GFLOP/ex 0.020 vs 0.019 (+0.002, x1.087) | key memory, mean read, d_k 32 d_v 64, 2 visi | one 'vs looped_clean' line per run; memory params = D(1+2 d_k+d_v) + d_v D + 2 | real small-preset figures: verification/flops_v93.json |
| P8_args_from_reproduces_the_run_flags | PASS | 79 options taken; never taken: ['args_from', 'arms', 'audit', 'audit_out']...; explicit --lr kept: True; taken values equal the saved ones: True; step-0 loss: looped_clean 3.483601, looped_clean_sum 3.483601, looped_clean_mean 3.483601 | taken = saved; skip list never taken; one step-0 loss | zero-init memory + same seed + same flags => same first batch and same initial function, so the step-0 loss of a D2 run must equal the source run's: a launch check |
| P9_rescore_works_on_the_memory_arms | PASS | sum: files 5/5, controls passed True, own eval 19/19 rows, 3 multipath L-strata cells (delta!=0) and the headline cells consistent with the per-example CSV: True | mean: files 5/5, controls passed True, own eval 19/19 rows, 3 multipath L-strata cells (delta!=0) and the headline cells consistent with the per-example CSV: True | all files; controls pass; own eval reproduced; L-strata cells consistent | per-pass readout and --eval-loops need nothing new: the memory carries no state between passes |
