#pragma once

#include "morok/g3/neural/gru_backend.hpp"
#include "morok/g3/training/dataset.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <random>
#include <span>
#include <vector>

namespace morok::g3::rl { struct SequenceGradient; }

namespace morok::g3::training {

struct PerturbationConfig final {
    double probability{0.45};
    double swap_adjacent_weight{0.20};
    double omission_weight{0.20};
    double nearby_key_weight{0.20};
    double accent_case_punctuation_weight{0.25};
    double repetition_spacing_weight{0.15};
};

// Align the first supervised BPTT window to the end of the prompt. Without
// this offset, fixed chunks starting at token zero can waste most of the
// gradient window when the prompt ends just after a chunk boundary.
[[nodiscard]] constexpr std::size_t bptt_context_window_start(
    std::size_t context_tokens, std::size_t bptt_steps) noexcept {
    return context_tokens > bptt_steps ? context_tokens - bptt_steps : 0U;
}

struct TrainingConfig final {
    std::size_t epochs{10};
    std::size_t bptt_steps{128};
    std::size_t maximum_variants_per_example{4};
    double learning_rate{1.0e-3};
    double minimum_learning_rate{1.0e-5};
    double warmup_fraction{0.03};
    double weight_decay{1.0e-3};
    double beta1{0.9};
    double beta2{0.999};
    double adam_epsilon{1.0e-8};
    double label_smoothing{0.05};
    double variational_dropout{0.10};
    double maximum_gradient_norm{1.0};
    std::uint64_t seed{42U};
    bool allow_sensitive_examples{false};
    PerturbationConfig perturbation{};
    // Maximum per-character corruption rate for a 40% clean / 30% mild / 30% moderate
    // question mixture. Zero preserves the legacy single-operation perturbation path.
    double question_corruption_rate{0.0};
    std::filesystem::path metrics_jsonl;
    std::filesystem::path checkpoint_path;
    std::filesystem::path resume_from_checkpoint;
    // Zero runs all remaining epochs; non-zero permits bounded, resumable invocations.
    std::size_t max_epochs_this_run{0U};
    // Early stopping is based only on validation loss. Zero disables it.
    std::size_t early_stopping_patience{5U};
    double early_stopping_min_delta{1.0e-4};
    // Stop when training loss improves while validation loss worsens for N epochs.
    std::size_t overfit_patience{2U};
    double overfit_min_delta{1.0e-4};
    std::filesystem::path best_checkpoint_path;
    // Load only model weights from an earlier phase; optimizer state starts fresh.
    std::filesystem::path initial_weights_checkpoint;
};

struct EpochMetrics final {
    std::size_t epoch{0};
    double training_loss{0.0};
    double validation_loss{0.0};
    std::size_t training_examples{0};
    std::size_t validation_examples{0};
    std::size_t optimizer_steps{0};
    double last_gradient_norm{0.0};
    double maximum_gradient_norm{0.0};
};

struct ReinforceOptimizerState final {
    std::vector<float> first_moment;
    std::vector<float> second_moment;
    std::uint64_t step{0};
};

struct TrainingReport final {
    std::string run_id;
    std::string dataset_fingerprint;
    DatasetSplits splits;
    std::vector<EpochMetrics> epochs;
    std::size_t examples_seen{0};
    std::size_t augmented_examples{0};
    std::size_t optimizer_steps{0};
    std::size_t completed_epochs{0};
    bool resumed{false};
    bool early_stopped{false};
    bool overfit_stopped{false};
    std::size_t best_epoch{0U};
};

[[nodiscard]] std::string perturb_question(
    const std::string& question, const PerturbationConfig& config,
    std::mt19937_64& random);

[[nodiscard]] double causal_cross_entropy(
    const std::vector<float>& logits, std::uint16_t target,
    double label_smoothing, std::vector<float>* gradient = nullptr);

[[nodiscard]] TrainingReport train(
    neural::G3Backend& backend, const Dataset& dataset,
    const TrainingConfig& config = {});

// Full truncated-BPTT policy-gradient update for sampled REINFORCE sequences.
// Uses the shared FP32 AdamW kernel; no SFT model or optimizer state is loaded.
[[nodiscard]] double apply_reinforce_gradients(
    neural::G3Backend& backend,
    std::span<const rl::SequenceGradient> sequences,
    ReinforceOptimizerState& optimizer_state,
    const TrainingConfig& config = {});

} // namespace morok::g3::training
