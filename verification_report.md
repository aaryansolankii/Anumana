# CARMA structural verification

`carma-tiny` | torch 2.15.0+cpu | 2026-11-11 16:57:01

**108 of 108 checks passed.**

Every check is weight-independent: it follows from the architecture, not from
training. The model is untrained, so nothing here speaks to reasoning quality.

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
| J3_walltime_grows_with_depth | PASS | 32 ms -> 96 ms | increasing |  |
| J4_config_roundtrip | PASS | identical | identical |  |

## K. Depth extrapolation and initialisation

| check | result | measured | expected | note |
|---|---|---|---|---|
| K1_learned_table_clamps_depth | PASS | asked 12, ran 4 | 4 | a learned loop-index table has r_max rows; deeper inference is undefined and must not be faked |
| K2_sinusoidal_runs_past_r_max | PASS | ran 12 loops, 12 distinct loop codes | 12 and 12 | the 2R / 3R evaluations need every loop index defined and distinguishable |
| K3_init_n_res_override_sets_residual_scale | PASS | res_scale 0.1581, measured 0.1587, params 1,880,990 | 0.1581, params 1,880,990 | the override changes the init scale and nothing else |
| K4_zero_init_out_projections | PASS | 0 of 17 non-zero at init; 17 receive gradient | 0 of 17; > 0 | --out-init zero: every residual branch starts at exactly 0 and is still trainable |

## L. Causality of every arm (v8)

| check | result | measured | expected | note |
|---|---|---|---|---|
| L1_toy_grounded | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_ablated | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_params | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_flops | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_cot | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..40 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_workspace | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_looped_stripped | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_toy_looped_untied | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_looped_clean | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights |
| L1_toy_dense_perceiver | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
| L1_toy_dense_registers | PASS | max|dlogit| 0.0e+00, max|dp_halt| 0.0e+00 over p=0..27 | 0.0 and 0.0 | fp32, noise-perturbed weights, MoE exact path |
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
| L6_sparse_moe_path_rounding_bounded | PASS | max 0.0e+00; nonzero in 0 of 18 MoE arm-task pairs | < 1e-4 | NOT exact: routed-token GEMM row sets depend on other tokens; --moe-compute exact is bitwise |
| L2_detects_legacy_leak_dense_workspace | PASS | max|dlogit| 2.262e+00 | > 0 (leak detected) | pre-v8 non-causal workspace rebuilt via allow_noncausal_legacy |
| L2_detects_legacy_leak_grounded | PASS | max|dlogit| 8.892e-01 | > 0 (leak detected) | pre-v8 non-causal workspace rebuilt via allow_noncausal_legacy |
| L2_detects_legacy_leak_looped_untied | PASS | max|dlogit| 6.184e-01 | > 0 (leak detected) | pre-v8 non-causal workspace rebuilt via allow_noncausal_legacy |
| L3_guard_refuses_noncausal_maze_run | PASS | [causal] dense_workspace on --task maze is NOT causal (max |d logit| 1 | SystemExit | hard error before the first step, not a warning |
| L4_answer_token_never_in_toy_input | PASS | plain: len 69 (=ans_pos); cot: len 94 | absent | inputs are truncated at the ANS cue (CoT: blanked after each example's own cue) |
| L5_hop3plus_reaches_200_at_N12 | PASS | v8 205 (21,504 draws); v7 rule 135 (14,336 draws) | >= 200 | v7 stopped at the first batch with no example of an under-filled stratum |
