#!/usr/bin/env bash
set -euo pipefail
lean -DwarningAsError=true verification/numerics/Gather.lean
(
    cd verification/pair-index
    pin=$(cat lean-toolchain)
    version=$(lean --version)
    echo "$version"
    [[ "$pin" == "leanprover/lean4:v4.36.0" && "$version" == "Lean (version 4.36.0,"* ]] \
        || { echo "Lean 4.36.0 required" >&2; exit 1; }
    # Check the declarations too: an empty Lean file is a valid program.
    { cat PairIndex.lean; printf '\n#check PairIndex.%s\n' encode_lt_iff unique_coord pair_spec; } \
        | lean -DwarningAsError=true --stdin PairIndex.lean
    { cat ../heterogeneous-plan-source/CircuitOrderSpec.lean Fusion.lean FusionContractCheck.lean;
      printf '\n#check %s\n' Fusion.same_target Fusion.different_targets Fusion.cnot_boundary Fusion.diagonal_cnot_boundary Fusion.shared_ry Unitary.phase_and_position Unitary.variable_phase_and_position; } \
        | lean -DwarningAsError=true --stdin Fusion.lean
    overlap=$(python3 -B extract_overlap.py ../../python/qulomb_quri/estimator.py)
    { cat ScalarAngle.lean; printf '\n#check ScalarAngle.%s\n' phase_scaled_columns_unitary phase_product_norm real_product_error;
      printf '%s\n' "$overlap"; cat ../overlap-handoff/Overlap.lean;
      printf '\n#check Overlap.%s\n' accepted_iff single swap self no_truncation weighted first_error_or_weighted weighted_step; } \
        | lean -DwarningAsError=true --stdin Overlap.lean
    { cat Reusable.lean; printf '\n#check Reusable.%s\n' bound accepted_fixed; } \
        | lean -DwarningAsError=true --stdin Reusable.lean
    ownership=$(python3 -B extract_prepared_ownership.py ../../python/qulomb_quri/estimator.py ../..)
    { printf '%s\n' "$ownership"; cat PreparedOwnership.lean;
      printf '\n#check PreparedOwnership.%s\n' coherent_trace same_identity_reuses different_identity_replaces failed_release_detaches failed_prepare_leaves_empty detach_is_idempotent closed_owner_is_not_released_twice failed_execution_detaches successful_borrow_keeps_handle failed_borrow_keeps_primary context_exit_keeps_primary normal_context_exit_reports_close; } \
        | lean -DwarningAsError=true --stdin PreparedOwnership.lean
    accounting=$(python3 -B extract_accounting.py)
    { cat PreparedAccounting.lean; printf '%s\n' "$accounting";
      printf '\n#check PreparedAccounting.%s\n' source_charge success_charge overflow_does_not_charge f32_five_values f64_five_values;
      printf '\n#check PreparedAccounting.%s\n' prefix_charges_only_results failed_backend_does_not_charge rejected_reduction_does_not_charge unsuccessful_native_reduction_does_not_charge sync_does_not_charge dispose_closes_even_on_failure; } \
        | lean -DwarningAsError=true --stdin PreparedAccounting.lean
    reductions=$(python3 -B extract_reductions.py ../..)
    { cat ScalarAngle.lean; printf '%s\n' "$reductions"; cat ../pauli-egress/PauliReduction.lean WeightedReduction.lean Measurement.lean ../device-admission/SequentialShots.lean PreparedAccounting.lean Marginal.lean QuriBasis.lean;
      printf '\n#check QuriBasis.%s\n' control_hit control_miss partial_bin empty_mass;
      printf '\n#check PauliReduction.%s\n' actions_agree cpu_contraction gpu_contraction raw_identity contribution_roundoff compensated_total lane_cover;
      printf '\n#check WeightedReduction.%s\n' source_matches unequal fold_error;
      printf '\n#check SequentialShots.%s\n' packed_projection after_writes;
      printf '\n#check Measurement.%s\n' full_basis_bit paired_bit unwritten classical_last_write_wins classical_word_capacity terminal_sampler;
      printf '\n#check Marginal.%s\n' source_each_bin scan_matches pack_lt outcome_bit scatter_gather reference_reindex partition_total next_basis selected_iff_pack shared_sweep shared_result gpu_single_block gpu_bin_from_source gpu_roundoff;
      printf '\n#check Marginal.%s\n' accepted_subset_keeps_positions prepared_success_same_owner prepared_error_preserves_counters prepared_failure_same_owner prepared_empty_outcome; } \
        | lean -DwarningAsError=true --stdin Reductions.lean
    # Compile the general model as a module so the fixture's actual import is checked.
    (
        fixture_dir=$(mktemp -d)
        trap 'rm -rf -- "$fixture_dir"' EXIT
        lean -DwarningAsError=true -o "$fixture_dir/Measurement.olean" Measurement.lean
        export LEAN_PATH="$fixture_dir${LEAN_PATH:+:$LEAN_PATH}"
        { cat ../measurement-source/fixtures/MeasurementExamples.lean;
          printf '\n#check Measurement.%s\n' grouped_pauli_order half_open_boundary collapse_phase collapse_target_order metal_sparse_counts shot_phase; } \
            | lean -DwarningAsError=true --stdin MeasurementExamples.lean
    )
    { cat MeasurementProbability.lean; printf '\n#check %s\n' CDF.weighted CDF.grid_count_error MeasurementRoundoff.firstExceed_refines MeasurementProjection.unique_support_after_projection; } \
        | lean -DwarningAsError=true --stdin MeasurementProbability.lean
    { cat MeasurementSeed.lean; printf '\n#check %s\n' MeasurementSeed.grid_seed MeasurementSeed.all_seeds_for_tick; } \
        | lean -DwarningAsError=true --stdin MeasurementSeed.lean
    python3 -B ../noise-source/extract.py ../../python/qulomb_quri/_density_noise.py \
        | { cat; printf '\n#check Schedule.%s\n' placement pauli_filter pauli_order; } \
        | lean -DwarningAsError=true --stdin Schedule.lean
    { cat ../noise-source/Kraus.lean; printf '\n#check Kraus.%s\n' sequence_mix observe_mix weighted_outer trace_preserved trace_scaled_sequence; } \
        | lean -DwarningAsError=true --stdin Kraus.lean
    { cat ../noise-source/ConditionalPath.lean; printf '\n#check ConditionalPath.%s\n' conditional_telescope zero_terminal; } \
        | lean -DwarningAsError=true --stdin ConditionalPath.lean
    branch_mass=$(python3 -B ../noise-source/branch_roundoff_probe.py --lean)
    { head -n 1 ../noise-source/BranchRoundoff.lean; printf '%s\n' "$branch_mass";
      tail -n +2 ../noise-source/BranchRoundoff.lean;
      printf '\n#check BranchRoundoff.%s\n' square_error source_leaf_error source_pair_error reduction_error fixed_draw_error score_error margin_select scale_mass_error; } \
        | lean -DwarningAsError=true --stdin BranchRoundoff.lean
    { cat ../noise-source/MixedUnitary.lean; printf '\n#check MixedUnitary.%s\n' exact_completion residual_nonnegative composed_expectation composed_preservation local_pauli_twirl depolarizing_isotropic; } \
        | lean -DwarningAsError=true --stdin MixedUnitary.lean
    key_source=$(python3 -B extract_shot_boundary.py ../../python/qulomb/simulator.py)
    metal_wire=$(python3 -B ../measurement-source/lower_metal_wire.py ../..)
    { head -n 1 ShotCountKey.lean; printf '%s\n' "$key_source"; tail -n +2 ShotCountKey.lean;
      printf '\n#check %s\n' python_count_key_eq_positional python_count_key_injective_of_same_width python_count_key_testBit ShotHistogram.count_shots ShotHistogram.all_shots python_histogram_keys_unique ShotInput.normalize_result_iff ShotInput.handoff_values_iff;
      printf '%s\n' "$metal_wire"; cat ../measurement-source/MetalWire.lean;
      printf '\n#check MetalWire.%s\n' actual_words_to_public_key destination_matches_logical_bit validated_destination_does_not_escape_shot;
      cat ../shot-batch/ShotBatch.lean;
      printf '\n#check ShotBatch.%s\n' fits_iff reject_iff budget_bounds unknown_memory aligned_limit partition issued_fits exact_indices rng_index merged_counts count_bound merge_unique merge_result mask_row xor_row pair_row;
      cat ../distribution/ShotStorage.lean;
      printf '\n#check ShotStorage.%s\n' storage_bound live_row active_prefix first_failure inactive_tail preflight_before_plan stop cuda_status_precedes_payload first_allocation; } \
        | lean -DwarningAsError=true --stdin ShotCountKey.lean
    { cat ../compact-boundary/CompactCounts.lean; printf '\n#check CompactCounts.%s\n' bounds maximum metal_capacity; } \
        | lean -DwarningAsError=true --stdin CompactCounts.lean
    { cat ../compact-boundary/FrameRows.lean; printf '\n#check FrameRows.%s\n' scan_spec last_is_max row_in_table dense_recovers_rows; } \
        | lean -DwarningAsError=true --stdin FrameRows.lean
    { cat ../compact-boundary/FrameCRC.lean; printf '\n#check FrameCRC.%s\n' reflects_byte reflects_stream reflected_crc; } \
        | lean -DwarningAsError=true --stdin FrameCRC.lean
    { cat ../reference-examples/Pauli.lean; printf '\n#check Pauli.%s\n' initial_norm_brackets z_error z_cancellation rotation_phase independent_rotations bell_phase_flip plus_phase_flip density_trace global_phase kraus_adjoint kraus_transpose kraus_branch_phase kraus_mixture kraus_representation correlated_pauli plus_amplitude_damping repeated_amplitude_damping bell_reset bell_reset_h; } \
        | lean -DwarningAsError=true --stdin Pauli.lean
)
