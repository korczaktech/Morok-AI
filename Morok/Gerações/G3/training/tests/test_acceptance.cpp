#include "morok/g3/training/acceptance.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

using namespace morok::g3::training;

namespace {

Dataset make_dataset(std::size_t count, const std::string& category) {
    Dataset dataset;
    dataset.fingerprint = "fnv1a64:acceptance-test";
    for (std::size_t i = 0; i < count; ++i) {
        DatasetExample item;
        item.example_id = category + "-" + std::to_string(i);
        item.group_id = item.example_id;
        item.category = category;
        item.question = "Qual e a resposta " + std::to_string(i) + "?";
        item.answer = "A resposta e " + std::to_string(i) + ".";
        item.source = "acceptance-test";
        item.language = "pt-BR";
        item.dataset_version = "acceptance-test-v1";
        dataset.examples.push_back(std::move(item));
    }
    return dataset;
}

std::filesystem::path temporary(const std::string& name) {
    return std::filesystem::temp_directory_path() /
        ("morok-g3-acceptance-" + name);
}

void test_phase_case_counts_and_model_comparison() {
    morok::g3::neural::G3Backend backend(
        morok::g3::neural::G3Config{91U, 1.0e-5F});
    PracticalAcceptanceConfig config;
    config.maximum_output_bytes = 4U;

    auto denoising = make_dataset(20U, "phase1_denoising");
    for (auto& item : denoising.examples) {
        item.question = "abXdeYgZij";
        item.answer = "abcdefghij";
    }
    const auto phase1 = evaluate_practical(
        backend, denoising, PracticalPhase::denoising, nullptr, config);
    assert(phase1.expected_cases == 20U);
    assert(phase1.evaluated_cases == 20U);
    assert(phase1.phase == "phase1_denoising");
    for (const auto& item : phase1.cases) {
        assert(item.corruption_rate_valid);
        assert(item.corruption_ratio >= 0.20 && item.corruption_ratio <= 0.30);
    }

    const auto conversation = make_dataset(30U, "phase2_mixed");
    const auto phase2 = evaluate_practical(
        backend, conversation, PracticalPhase::conversation, nullptr, config);
    assert(phase2.expected_cases == 30U);
    assert(phase2.evaluated_cases == 30U);

    auto refinement = make_dataset(30U, "phase3_basic");
    auto difficult = make_dataset(20U, "phase3_difficult");
    refinement.examples.insert(refinement.examples.end(),
        difficult.examples.begin(), difficult.examples.end());
    const auto phase3 = evaluate_practical(
        backend, refinement, PracticalPhase::refinement, &backend, config);
    assert(phase3.expected_cases == 50U);
    assert(phase3.evaluated_cases == 50U);
    assert(phase3.basic_cases == 30U);
    assert(phase3.difficult_cases == 20U);
    assert(phase3.basic_regressions == 0U);
    assert(phase3.difficult_improvements == 0U);
    assert(phase3.baseline_difficult_mean == phase3.candidate_difficult_mean);
}

void test_human_review_manifest_is_mandatory_and_exact() {
    PracticalAcceptanceReport report;
    report.phase = "phase2_conversation";
    report.automatic_pass = true;
    for (std::size_t i = 0; i < 30U; ++i) {
        PracticalCaseResult item;
        item.case_id = "review-" + std::to_string(i);
        report.cases.push_back(std::move(item));
    }
    const auto manifest = temporary("review.tsv");
    {
        std::ofstream out(manifest);
        for (std::size_t i = 0; i < 27U; ++i)
            out << "review-" << i << "\tapproved\n";
        for (std::size_t i = 27U; i < 30U; ++i)
            out << "review-" << i << "\trejected\n";
    }
    apply_human_review_manifest(report, manifest);
    assert(report.human_review_complete);
    assert(report.human_review_pass);
    assert(report.approved);
    std::filesystem::remove(manifest);
}

void test_report_contains_gate_and_case_records() {
    PracticalAcceptanceReport report;
    report.phase = "phase1_denoising";
    report.expected_cases = 20U;
    report.evaluated_cases = 20U;
    report.automatic_pass = true;
    report.human_review_complete = true;
    report.human_review_pass = true;
    report.approved = true;
    report.approval_reason = "approved";
    PracticalCaseResult item;
    item.case_id = "sample";
    item.category = "phase1_denoising";
    item.question = "texto corrompido";
    item.expected = "texto limpo";
    item.generated = "texto limpo";
    item.lexical_similarity = 100.0;
    item.keyword_recall = 1.0;
    report.cases.push_back(item);

    const auto path = temporary("report.jsonl");
    write_practical_acceptance_report(path, report);
    std::ifstream in(path);
    const std::string contents((std::istreambuf_iterator<char>(in)), {});
    assert(contents.find("\"approved\":true") != std::string::npos);
    assert(contents.find("\"case_id\":\"sample\"") != std::string::npos);
    std::filesystem::remove(path);
}

} // namespace

int main() {
    test_phase_case_counts_and_model_comparison();
    test_human_review_manifest_is_mandatory_and_exact();
    test_report_contains_gate_and_case_records();
    return 0;
}
