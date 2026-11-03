# CARMA structural verification

`carma-tiny` | torch 2.12.0+cpu | 2026-11-03 19:24:34

**74 of 74 checks passed.**

Every check is weight-independent: it follows from the architecture, not from
training. The model is untrained, so nothing here speaks to reasoning quality.

## A. Shapes, dtypes, finiteness

| check | result | measured | expected | note |
|---|---|---|---|---|
| A1_logits_shape | PASS | (2, 24, 4096) | (2, 24, 4096) |  |
| A2_slots_shape | PASS | (2, 8, 128) | (2, 8, 128) |  |
| A3_adjacency_shape | PASS | (2, 8, 8) | (2, 8, 8) |  |
| A4_all_outputs_finite | PASS | 0 non-finite tensors | 0 | [] |
| A5_adjacency_in_unit_interval | PASS | [0.000, 0.000] | [0, 1] |  |
| A6_no_self_loops | PASS | 0.0 | 0.0 |  |
| A7_attention_sink_column_present | PASS | 11 | 11 | T+1 keys: one position-free sink plus the sequence |
| A8_causal_mask_still_holds_with_sink | PASS | 0.0 | 0.0 | position 0 attends only to the sink and itself |
| A9_rows_sum_to_one | PASS | 1.192e-07 | < 1e-5 |  |
| A10_loop_index_embedding_present | PASS | 4 | 4 | a weight-tied loop without an iteration index carries an approximation-rate penalty |

## B. Determinism

| check | result | measured | expected | note |
|---|---|---|---|---|
| B1_bitwise_reproducible | PASS | 0.0 | 0.0 (identical) |  |
| B2_default_init_is_deterministic | PASS | 0.0 | 0.0 across RNG seeds | state_init_std=0: the latent state comes from the prelude, not from noise |
| B3_stochastic_arm_is_stochastic | PASS | 5.7901 | > 0 | the state_init_std>0 ablation arm remains available and does vary |

## C. Halting distribution

| check | result | measured | expected | note |
|---|---|---|---|---|
| C1_distribution_normalised | PASS | 5.960e-08 | < 1e-6 | checked R = 1..4 |
| C2_nonnegative | PASS | 0.00020832223526667804 | >= 0 |  |
| C3_normalised_random_lambdas | PASS | 5.960e-08 | < 1e-6 |  |
| C4_lambda_to_1_halts_first | PASS | 0.9999989867210388 | > 0.999 |  |
| C5_lambda_to_0_runs_full | PASS | 0.9999969601631165 | > 0.999 |  |
| C6_kl_finite_nonneg | PASS | [0.0398, 0.9409] | finite, >= 0 |  |
| C7_adaptive_depth_in_range | PASS | 4 | [1, 4] |  |

## D. Causal engine

| check | result | measured | expected | note |
|---|---|---|---|---|
| D0_no_supplied_graph_no_edges | PASS | 0.0 | 0 | the structure head still proposes a graph, but it does not drive the mechanism |
| D1_P1_null_intervention_identity_hard | PASS | 2.980e-07 | < 1e-5 | relative to |z|max = 1.567 |
| D2_P1_null_intervention_identity_soft | PASS | 2.980e-07 | < 1e-5 |  |
| D3_P1_on_chain_0-1-2-3 | PASS | 3.576e-07 | < 1e-5 |  |
| D3_P1_on_fork_0-{1,2} | PASS | 2.384e-07 | < 1e-5 |  |
| D3_P1_on_collider_{0,1}-2 | PASS | 5.960e-08 | < 1e-5 |  |
| D3_P1_on_diamond | PASS | 3.278e-07 | < 1e-5 |  |
| D4_P2_nondescendants_exactly_zero | PASS | 0.0 for every non-descendant | exactly 0.0 | 4 planted graphs, every node intervened |
| D5_P2_descendants_strictly_move | PASS | all > 0 | > 0 | sensitive to init scale; see D9 |
| D6_h_zero_on_dag | PASS | 0.000e+00 | 0 | log-det form |
| D7_h_zero_on_dag_expm | PASS | 0.000e+00 | 0 | matrix-exp form |
| D8_h_positive_on_cycle | PASS | 1.0862 | > 0 | log-det leaves its domain and falls back to matrix-exp |
| D9_induced_hard_graph_is_acyclic | PASS | 0.000e+00 | 0 | 18 edges from the top-3 readout |
| D10_graph_surgery_cuts_parents | PASS | 0.0 | 0.0 |  |
| D11_per_hop_gain_fan_in | PASS | 5.261e-01 | > 1e-2 | flat_0.02 scheme gives 2.62e-05 -- 2-hop horizon in fp32 |

## E. Global workspace

| check | result | measured | expected | note |
|---|---|---|---|---|
| E1_slot_count_independent_of_T8 | PASS | 8 | 8 | capacity does not grow with input length |
| E2_competition_normalised_over_slots_T8 | PASS | 1.192e-07 | < 1e-5 | softmax runs over the slot axis: tokens compete for a fixed budget |
| E1_slot_count_independent_of_T64 | PASS | 8 | 8 | capacity does not grow with input length |
| E2_competition_normalised_over_slots_T64 | PASS | 1.788e-07 | < 1e-5 | softmax runs over the slot axis: tokens compete for a fixed budget |
| E3_no_slot_collapse_at_init | PASS | 1.089 | < 3.0 | entropy 2.077 of max 2.079 |
| E4_slot_update_permutation_equivariant | PASS | 9.537e-07 | < 1e-5 | slots carry no positional identity; only the learned mu does |
| E5_broadcast_gate_starts_closed | PASS | 0.1192 | < 0.2 | broadcast is reported to amplify internal noise; the model must pay to open it |

## F. Episodic memory

| check | result | measured | expected | note |
|---|---|---|---|---|
| F1_starts_empty | PASS | 0 | 0 |  |
| F2_empty_read_is_finite | PASS | 0.0 | 0.0 and finite |  |
| F3_read_after_write | PASS | 0.0003 | < 0.3 | top-1 cosine 1.0000; top-2 softmax blends neighbours |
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
| I1_every_parameter_reached | PASS | 0 unreached of 163 | 0 | causal graph supplied;  |
| I1b_mechanisms_inert_without_a_graph | PASS | 5 of 10 mechanism tensors receive no gradient | > 0 | no graph means no edges means no messages: the SCM has nothing to compute |
| I2_no_nonfinite_gradients | PASS | 0 | 0 |  |
| I3_global_grad_norm_finite | PASS | 91.167 | finite, > 0 |  |
| I4_interventional_terms_conditional | PASS | present with supervision, absent without | conditional | Pearl layer-2/3 terms cannot be synthesised from observational data |
| I5_memory_arm_fully_trainable | PASS | 0 unreached of 174 | 0 | memory on, induced graph, all supervised terms active;  |

## J. Compute/parameter decoupling

| check | result | measured | expected | note |
|---|---|---|---|---|
| J1_meta_count_matches_real | PASS | 1,980,062 vs 1,980,062 | equal |  |
| J2_flops_grow_with_depth | PASS | 0.403 -> 0.855 GFLOP | increasing | R = 1 -> 4; parameter count unchanged at 1,980,062 |
| J3_walltime_grows_with_depth | PASS | 16 ms -> 51 ms | increasing |  |
| J4_config_roundtrip | PASS | identical | identical |  |
