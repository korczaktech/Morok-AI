#include "morok/g3/training/acceptance.hpp"

#include "morok/g3/inference/generator.hpp"
#include "morok/g3/training/evaluation.hpp"

#include <unicode/uchar.h>
#include <unicode/utf16.h>
#include <unicode/unistr.h>
#include <unicode/utf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace morok::g3::training {
namespace {

using icu::UnicodeString;

std::string utf8(const UnicodeString& value) {
    std::string result;
    value.toUTF8String(result);
    return result;
}

std::vector<std::string> words(const std::string& value) {
    UnicodeString text = UnicodeString::fromUTF8(value);
    text.foldCase();
    std::vector<std::string> result;
    UnicodeString current;
    for (int32_t i = 0; i < text.length();) {
        const UChar32 cp = text.char32At(i);
        i += U16_LENGTH(cp);
        if (u_isalnum(cp)) {
            current.append(cp);
        } else if (!current.isEmpty()) {
            result.push_back(utf8(current));
            current.remove();
        }
    }
    if (!current.isEmpty()) result.push_back(utf8(current));
    return result;
}

const std::unordered_set<std::string>& stop_words() {
    static const std::unordered_set<std::string> values{
        "a","o","as","os","um","uma","uns","umas","de","do","da","dos","das",
        "em","no","na","nos","nas","por","para","com","sem","e","ou","mas",
        "que","se","ao","aos","à","às","é","ser","foi","são","era","estar",
        "está","estão","eu","tu","ele","ela","nós","vocês","eles","elas",
        "me","te","lhe","isso","isto","aquele","aquela","como","quando",
        "onde","qual","quais","quem","porque","pois","já","não","sim",
        "mais","menos","muito","muita","muitos","muitas","também","até"
    };
    return values;
}

double lexical_similarity(const std::string& expected, const std::string& actual) {
    const auto lhs = words(expected);
    const auto rhs = words(actual);
    if (lhs.empty() && rhs.empty()) return 100.0;
    if (lhs.empty() || rhs.empty()) return 0.0;
    std::vector<std::size_t> previous(rhs.size() + 1U), current(rhs.size() + 1U);
    for (std::size_t j = 0; j <= rhs.size(); ++j) previous[j] = j;
    for (std::size_t i = 1; i <= lhs.size(); ++i) {
        current[0] = i;
        for (std::size_t j = 1; j <= rhs.size(); ++j) {
            current[j] = std::min({
                previous[j] + 1U, current[j - 1U] + 1U,
                previous[j - 1U] + (lhs[i - 1U] == rhs[j - 1U] ? 0U : 1U)});
        }
        previous.swap(current);
    }
    const auto denominator = std::max(lhs.size(), rhs.size());
    return std::clamp(1.0 - static_cast<double>(previous.back()) /
        static_cast<double>(denominator), 0.0, 1.0) * 100.0;
}

std::vector<UChar32> codepoints(const std::string& value) {
    const UnicodeString text = UnicodeString::fromUTF8(value);
    std::vector<UChar32> result;
    result.reserve(static_cast<std::size_t>(text.countChar32()));
    for (int32_t i = 0; i < text.length();) {
        const UChar32 cp = text.char32At(i);
        result.push_back(cp);
        i += U16_LENGTH(cp);
    }
    return result;
}

double character_edit_ratio(const std::string& input, const std::string& target) {
    const auto lhs = codepoints(input);
    const auto rhs = codepoints(target);
    const auto denominator = std::max(lhs.size(), rhs.size());
    if (denominator == 0U) return 0.0;
    std::vector<std::size_t> previous(rhs.size() + 1U), current(rhs.size() + 1U);
    for (std::size_t j = 0; j <= rhs.size(); ++j) previous[j] = j;
    for (std::size_t i = 1; i <= lhs.size(); ++i) {
        current[0] = i;
        for (std::size_t j = 1; j <= rhs.size(); ++j) {
            current[j] = std::min({
                previous[j] + 1U, current[j - 1U] + 1U,
                previous[j - 1U] + (lhs[i - 1U] == rhs[j - 1U] ? 0U : 1U)});
        }
        previous.swap(current);
    }
    return static_cast<double>(previous.back()) / static_cast<double>(denominator);
}

double keyword_recall(const std::string& expected, const std::string& actual) {
    std::set<std::string> keywords;
    for (const auto& word : words(expected))
        if (word.size() > 1U && !stop_words().contains(word)) keywords.insert(word);
    if (keywords.empty())
        for (const auto& word : words(expected)) keywords.insert(word);
    if (keywords.empty()) return 1.0;
    const auto generated_words = words(actual);
    const std::unordered_set<std::string> generated(
        generated_words.begin(), generated_words.end());
    std::size_t found = 0U;
    for (const auto& keyword : keywords)
        if (generated.contains(keyword)) ++found;
    return static_cast<double>(found) / static_cast<double>(keywords.size());
}

std::string json_escape(const std::string& value) {
    std::string result;
    result.reserve(value.size() + 8U);
    for (const unsigned char c : value) {
        switch (c) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\b': result += "\\b"; break;
            case '\f': result += "\\f"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default:
                if (c < 0x20U) result += ' ';
                else result.push_back(static_cast<char>(c));
        }
    }
    return result;
}

struct GeneratedAnswer {
    std::string text;
    bool repetition{false};
    bool invalid_utf8{false};
    bool output_limit{false};
};

GeneratedAnswer generate_answer(const neural::G3Backend& backend,
                                std::span<std::byte> state,
                                const std::string& question,
                                std::size_t maximum_output_bytes,
                                std::mt19937_64& random) {
    inference::GenerationConfig config;
    config.temperature = 0.0;
    config.top_k = 1U;
    config.max_input_bytes = 4096U;
    config.max_output_bytes = maximum_output_bytes;
    config.empty_response = inference::EmptyResponsePolicy::allow;
    const auto generated = inference::generate(
        backend, state, question, config, random);
    if (!generated)
        throw std::runtime_error("G3 practical evaluator inference failed: " +
                                 generated.error_if()->message);
    return {generated.value_if()->text,
            generated.value_if()->repetition_detected,
            generated.value_if()->replaced_invalid_utf8,
            generated.value_if()->reached_output_limit};
}

std::size_t required_count(PracticalPhase phase) {
    switch (phase) {
        case PracticalPhase::denoising: return 20U;
        case PracticalPhase::conversation: return 30U;
        case PracticalPhase::refinement: return 50U;
    }
    throw std::invalid_argument("unknown G3 practical evaluation phase");
}

std::string expected_category(PracticalPhase phase) {
    switch (phase) {
        case PracticalPhase::denoising: return "phase1_denoising";
        case PracticalPhase::conversation: return "phase2_mixed";
        case PracticalPhase::refinement: return "phase3_";
    }
    throw std::invalid_argument("unknown G3 practical evaluation phase");
}

bool invalid_result(const PracticalCaseResult& item) {
    return item.empty_response || item.repetition_detected ||
           item.invalid_utf8 || item.output_limit_reached;
}

} // namespace

std::string practical_phase_name(PracticalPhase phase) {
    switch (phase) {
        case PracticalPhase::denoising: return "phase1_denoising";
        case PracticalPhase::conversation: return "phase2_conversation";
        case PracticalPhase::refinement: return "phase3_refinement";
    }
    throw std::invalid_argument("unknown G3 practical evaluation phase");
}

PracticalAcceptanceReport evaluate_practical(
    const neural::G3Backend& candidate, const Dataset& dataset,
    PracticalPhase phase, const neural::G3Backend* baseline,
    const PracticalAcceptanceConfig& config) {
    if (candidate.parameter_count() != neural::kTargetParameterCount)
        throw std::invalid_argument("G3 acceptance requires the exact 100000-parameter backend");
    if (phase == PracticalPhase::refinement &&
        (baseline == nullptr || baseline->parameter_count() != neural::kTargetParameterCount))
        throw std::invalid_argument("G3 refinement acceptance requires the approved phase-2 baseline");
    if (phase != PracticalPhase::refinement && baseline != nullptr)
        throw std::invalid_argument("baseline model is only valid for phase-3 regression checks");
    if (config.maximum_output_bytes == 0U || config.maximum_output_bytes > 4096U ||
        !std::isfinite(config.lexical_threshold) || config.lexical_threshold < 0.0 ||
        config.lexical_threshold > 100.0 ||
        !std::isfinite(config.keyword_recall_threshold) ||
        config.keyword_recall_threshold < 0.0 || config.keyword_recall_threshold > 1.0 ||
        !std::isfinite(config.regression_tolerance) || config.regression_tolerance < 0.0 ||
        config.minimum_conversation_passes > 30U ||
        config.minimum_difficult_improvements > 20U)
        throw std::invalid_argument("invalid G3 practical acceptance configuration");

    PracticalAcceptanceReport report;
    report.phase = practical_phase_name(phase);
    report.dataset_fingerprint = dataset.fingerprint;
    report.expected_cases = required_count(phase);

    std::vector<std::size_t> selected;
    for (std::size_t i = 0; i < dataset.examples.size(); ++i) {
        const auto& category = dataset.examples[i].category;
        const bool match = phase == PracticalPhase::refinement
            ? category == "phase3_basic" || category == "phase3_difficult"
            : category == expected_category(phase);
        if (match) selected.push_back(i);
    }
    if (selected.size() != report.expected_cases)
        throw std::invalid_argument("G3 practical acceptance dataset must contain exactly " +
            std::to_string(report.expected_cases) + " cases for " + report.phase);
    if (phase == PracticalPhase::refinement) {
        const auto basic = std::count_if(selected.begin(), selected.end(),
            [&](std::size_t i) { return dataset.examples[i].category == "phase3_basic"; });
        if (static_cast<std::size_t>(basic) != 30U)
            throw std::invalid_argument("phase 3 acceptance requires exactly 30 phase3_basic cases");
        if (selected.size() - static_cast<std::size_t>(basic) != 20U)
            throw std::invalid_argument("phase 3 acceptance requires exactly 20 phase3_difficult cases");
    }

    const auto candidate_descriptor = candidate.descriptor();
    std::vector<std::byte> candidate_state(candidate_descriptor.state_size_bytes);
    std::vector<std::byte> baseline_state;
    if (baseline != nullptr)
        baseline_state.resize(baseline->descriptor().state_size_bytes);
    std::mt19937_64 candidate_rng(0xA11CEU), baseline_rng(0xB4531U);
    double lexical_sum = 0.0, keyword_sum = 0.0, difficult_baseline_sum = 0.0;
    double difficult_candidate_sum = 0.0;
    std::size_t difficult_improvements = 0U, basic_regressions = 0U;
    std::size_t passing = 0U;

    for (const auto index : selected) {
        const auto& example = dataset.examples[index];
        if (example.sensitive || example.quality < 1.0)
            throw std::invalid_argument("G3 acceptance cases must be non-sensitive and fully reviewed");
        if (example.example_id.find_first_of("\\t\\r\\n") != std::string::npos)
            throw std::invalid_argument("G3 acceptance example_id cannot contain TSV control characters");
        PracticalCaseResult item;
        item.case_id = example.example_id;
        item.category = example.category;
        item.question = example.question;
        item.expected = example.answer;
        const auto generated = generate_answer(candidate, candidate_state,
            example.question, config.maximum_output_bytes, candidate_rng);
        item.generated = generated.text;
        item.empty_response = item.generated.empty();
        item.repetition_detected = generated.repetition;
        item.invalid_utf8 = generated.invalid_utf8;
        item.output_limit_reached = generated.output_limit;
        item.lexical_similarity = lexical_similarity(item.expected, item.generated);
        item.keyword_recall = keyword_recall(item.expected, item.generated);
        if (phase == PracticalPhase::denoising) {
            item.corruption_ratio = character_edit_ratio(item.question, item.expected);
            item.corruption_rate_valid = item.corruption_ratio >= 0.20 &&
                                         item.corruption_ratio <= 0.30;
        }

        if (phase == PracticalPhase::refinement) {
            const auto baseline_generated = generate_answer(*baseline, baseline_state,
                example.question, config.maximum_output_bytes, baseline_rng);
            item.baseline_lexical_similarity =
                lexical_similarity(item.expected, baseline_generated.text);
            if (item.category == "phase3_basic") {
                const bool baseline_invalid = baseline_generated.text.empty() ||
                    baseline_generated.repetition || baseline_generated.invalid_utf8 ||
                    baseline_generated.output_limit;
                item.regressed = item.lexical_similarity + config.regression_tolerance <
                                 item.baseline_lexical_similarity ||
                                 (invalid_result(item) && !baseline_invalid);
                if (item.regressed) ++basic_regressions;
                ++report.basic_cases;
            } else {
                item.improved = item.lexical_similarity >
                    item.baseline_lexical_similarity + config.regression_tolerance;
                difficult_baseline_sum += item.baseline_lexical_similarity;
                difficult_candidate_sum += item.lexical_similarity;
                if (item.improved) ++difficult_improvements;
                ++report.difficult_cases;
            }
        }

        const bool valid = !invalid_result(item);
        bool case_pass = valid;
        if (phase == PracticalPhase::denoising)
            case_pass = case_pass && item.corruption_rate_valid &&
                        item.keyword_recall >= config.keyword_recall_threshold;
        else if (phase == PracticalPhase::conversation)
            case_pass = case_pass && item.lexical_similarity >= config.lexical_threshold;
        else if (item.category == "phase3_basic")
            case_pass = case_pass && !item.regressed;
        else
            case_pass = case_pass && item.improved;
        if (case_pass) ++passing;
        lexical_sum += item.lexical_similarity;
        keyword_sum += item.keyword_recall;
        report.cases.push_back(std::move(item));
    }

    report.evaluated_cases = report.cases.size();
    report.passing_cases = passing;
    report.mean_lexical_similarity = lexical_sum /
        static_cast<double>(report.evaluated_cases);
    report.mean_keyword_recall = keyword_sum /
        static_cast<double>(report.evaluated_cases);
    report.basic_regressions = basic_regressions;
    report.difficult_improvements = difficult_improvements;
    if (report.difficult_cases != 0U) {
        report.baseline_difficult_mean = difficult_baseline_sum /
            static_cast<double>(report.difficult_cases);
        report.candidate_difficult_mean = difficult_candidate_sum /
            static_cast<double>(report.difficult_cases);
    }

    const bool no_invalid = std::none_of(report.cases.begin(), report.cases.end(),
        [](const PracticalCaseResult& item) { return invalid_result(item); });
    switch (phase) {
        case PracticalPhase::denoising:
            report.automatic_pass = no_invalid &&
                std::all_of(report.cases.begin(), report.cases.end(),
                    [](const PracticalCaseResult& item) { return item.corruption_rate_valid; }) &&
                report.mean_keyword_recall >= config.keyword_recall_threshold;
            break;
        case PracticalPhase::conversation:
            report.automatic_pass = no_invalid &&
                report.passing_cases >= config.minimum_conversation_passes;
            break;
        case PracticalPhase::refinement:
            report.automatic_pass = no_invalid && report.basic_regressions == 0U &&
                report.difficult_improvements >= config.minimum_difficult_improvements &&
                report.candidate_difficult_mean > report.baseline_difficult_mean;
            break;
    }
    report.approval_reason = report.automatic_pass
        ? "automatic checks passed; human review is still required"
        : "one or more automatic acceptance criteria failed";
    return report;
}

void apply_human_review_manifest(PracticalAcceptanceReport& report,
                                 const std::filesystem::path& path) {
    if (path.empty()) throw std::invalid_argument("G3 human review manifest path is empty");
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot open G3 human review manifest");
    std::unordered_map<std::string, std::string> reviews;
    std::string line;
    std::size_t line_number = 0U;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty() || line.front() == '#') continue;
        const auto separator = line.find('\t');
        if (separator == std::string::npos || separator == 0U ||
            separator + 1U == line.size() ||
            line.find('\t', separator + 1U) != std::string::npos)
            throw std::runtime_error("invalid review manifest line " + std::to_string(line_number));
        const auto id = line.substr(0U, separator);
        const auto status = line.substr(separator + 1U);
        if (!reviews.emplace(id, status).second)
            throw std::runtime_error("duplicate review case id: " + id);
    }
    if (!input.eof()) throw std::runtime_error("failed reading G3 review manifest");
    if (reviews.size() != report.cases.size())
        throw std::invalid_argument("review manifest must contain exactly one decision per acceptance case");

    std::size_t approved = 0U, difficult_improved = 0U, basic_approved = 0U;
    for (const auto& item : report.cases) {
        const auto found = reviews.find(item.case_id);
        if (found == reviews.end())
            throw std::invalid_argument("review manifest is missing case: " + item.case_id);
        const auto& status = found->second;
        if (report.phase == "phase3_refinement") {
            if (item.category == "phase3_basic") {
                if (status != "approved" && status != "regressed")
                    throw std::invalid_argument("basic phase-3 review status must be approved or regressed");
                if (status == "approved") ++basic_approved;
            } else {
                if (status != "improved" && status != "not_improved")
                    throw std::invalid_argument("difficult phase-3 review status must be improved or not_improved");
                if (status == "improved") ++difficult_improved;
            }
        } else {
            if (status != "approved" && status != "rejected")
                throw std::invalid_argument("review status must be approved or rejected");
            if (status == "approved") ++approved;
        }
    }
    report.human_review_complete = true;
    if (report.phase == "phase1_denoising")
        report.human_review_pass = approved >= 17U;
    else if (report.phase == "phase2_conversation")
        report.human_review_pass = approved >= 27U;
    else
        report.human_review_pass = basic_approved == 30U && difficult_improved >= 18U;

    report.approved = report.automatic_pass && report.human_review_complete &&
                      report.human_review_pass;
    report.approval_reason = report.approved
        ? "automatic checks and human review passed"
        : (report.automatic_pass
            ? "automatic checks passed but human review did not meet its threshold"
            : "automatic acceptance checks failed");
}

void write_practical_acceptance_report(const std::filesystem::path& path,
                                       const PracticalAcceptanceReport& report) {
    if (path.empty()) throw std::invalid_argument("G3 acceptance report path is empty");
    if (!path.parent_path().empty())
        std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create G3 acceptance report");
    out << std::setprecision(10)
        << "{\"type\":\"summary\",\"phase\":\"" << json_escape(report.phase)
        << "\",\"dataset_fingerprint\":\"" << json_escape(report.dataset_fingerprint)
        << "\",\"expected_cases\":" << report.expected_cases
        << ",\"evaluated_cases\":" << report.evaluated_cases
        << ",\"passing_cases\":" << report.passing_cases
        << ",\"mean_lexical_similarity\":" << report.mean_lexical_similarity
        << ",\"mean_keyword_recall\":" << report.mean_keyword_recall
        << ",\"basic_regressions\":" << report.basic_regressions
        << ",\"difficult_improvements\":" << report.difficult_improvements
        << ",\"baseline_difficult_mean\":" << report.baseline_difficult_mean
        << ",\"candidate_difficult_mean\":" << report.candidate_difficult_mean
        << ",\"automatic_pass\":" << (report.automatic_pass ? "true" : "false")
        << ",\"human_review_complete\":" << (report.human_review_complete ? "true" : "false")
        << ",\"human_review_pass\":" << (report.human_review_pass ? "true" : "false")
        << ",\"approved\":" << (report.approved ? "true" : "false")
        << ",\"approval_reason\":\"" << json_escape(report.approval_reason) << "\"}\n";
    for (const auto& item : report.cases) {
        out << "{\"type\":\"case\",\"case_id\":\"" << json_escape(item.case_id)
            << "\",\"category\":\"" << json_escape(item.category)
            << "\",\"question\":\"" << json_escape(item.question)
            << "\",\"expected\":\"" << json_escape(item.expected)
            << "\",\"generated\":\"" << json_escape(item.generated)
            << "\",\"lexical_similarity\":" << item.lexical_similarity
            << ",\"keyword_recall\":" << item.keyword_recall
            << ",\"corruption_ratio\":" << item.corruption_ratio
            << ",\"corruption_rate_valid\":" << (item.corruption_rate_valid ? "true" : "false")
            << ",\"baseline_lexical_similarity\":" << item.baseline_lexical_similarity
            << ",\"empty_response\":" << (item.empty_response ? "true" : "false")
            << ",\"repetition_detected\":" << (item.repetition_detected ? "true" : "false")
            << ",\"invalid_utf8\":" << (item.invalid_utf8 ? "true" : "false")
            << ",\"output_limit_reached\":" << (item.output_limit_reached ? "true" : "false")
            << ",\"regressed\":" << (item.regressed ? "true" : "false")
            << ",\"improved\":" << (item.improved ? "true" : "false") << "}\n";
    }
    out.flush();
    if (!out) throw std::runtime_error("failed writing G3 acceptance report");
}

} // namespace morok::g3::training
