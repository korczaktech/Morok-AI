#pragma once

#include "morok/g3/neural/gru_backend.hpp"
#include "morok/g3/training/dataset.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace morok::g3::training {

enum class PracticalPhase { denoising, conversation, refinement };

struct PracticalCaseResult final {
    std::string case_id;
    std::string category;
    std::string question;
    std::string expected;
    std::string generated;
    double lexical_similarity{0.0};
    double keyword_recall{0.0};
    double corruption_ratio{0.0};
    double baseline_lexical_similarity{0.0};
    bool empty_response{false};
    bool repetition_detected{false};
    bool invalid_utf8{false};
    bool output_limit_reached{false};
    bool corruption_rate_valid{true};
    bool regressed{false};
    bool improved{false};
};

struct PracticalAcceptanceConfig final {
    std::size_t maximum_output_bytes{512U};
    double lexical_threshold{80.0};
    double keyword_recall_threshold{0.85};
    double regression_tolerance{0.01};
    std::size_t minimum_conversation_passes{27U};
    std::size_t minimum_difficult_improvements{18U};
};

struct PracticalAcceptanceReport final {
    std::string phase;
    std::string dataset_fingerprint;
    std::size_t expected_cases{0U};
    std::size_t evaluated_cases{0U};
    std::size_t passing_cases{0U};
    std::size_t basic_cases{0U};
    std::size_t basic_regressions{0U};
    std::size_t difficult_cases{0U};
    std::size_t difficult_improvements{0U};
    double mean_lexical_similarity{0.0};
    double mean_keyword_recall{0.0};
    double baseline_difficult_mean{0.0};
    double candidate_difficult_mean{0.0};
    bool automatic_pass{false};
    bool human_review_complete{false};
    bool human_review_pass{false};
    bool approved{false};
    std::string approval_reason;
    std::vector<PracticalCaseResult> cases;
};

[[nodiscard]] std::string practical_phase_name(PracticalPhase phase);
[[nodiscard]] PracticalAcceptanceReport evaluate_practical(
    const neural::G3Backend& candidate, const Dataset& acceptance_dataset,
    PracticalPhase phase, const neural::G3Backend* baseline = nullptr,
    const PracticalAcceptanceConfig& config = {});
void apply_human_review_manifest(
    PracticalAcceptanceReport& report, const std::filesystem::path& manifest_path);
void write_practical_acceptance_report(
    const std::filesystem::path& path, const PracticalAcceptanceReport& report);

} // namespace morok::g3::training
