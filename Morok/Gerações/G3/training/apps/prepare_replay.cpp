#include "morok/g3/training/checkpoint.hpp"
#include "morok/g3/training/dataset.hpp"
#include "morok/g3/neural/gru_backend.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

std::string escape_json(const std::string& value) {
    std::string result;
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

} // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "Uso: morok-g3-prepare-replay <phase2-dataset.jsonl> "
                     "<phase2-approved.g3ckpt> <replay-output.jsonl> "
                     "[fraction=1.0] [seed=42]\n";
        return 2;
    }
    try {
        const double fraction = argc >= 5 ? std::stod(argv[4]) : 1.0;
        const std::uint64_t seed = argc >= 6 ? std::stoull(argv[5]) : 42U;
        if (!std::isfinite(fraction) || fraction <= 0.0 || fraction > 1.0)
            throw std::invalid_argument("fraction must be in (0,1]");

        const auto dataset = morok::g3::training::load_jsonl(argv[1]);
        const auto checkpoint = morok::g3::training::read_training_checkpoint(argv[2]);
        if (!checkpoint)
            throw std::runtime_error("phase-2 approved checkpoint is invalid or corrupt");
        const auto& state = *checkpoint.value_if();
        if (state.compatibility.generation_id != 3U ||
            state.compatibility.architecture_id != morok::g3::neural::kArchitectureId ||
            state.compatibility.code_version != "g3-sft-4" ||
            state.compatibility.dataset_fingerprint != dataset.fingerprint ||
            state.train_split.empty())
            throw std::invalid_argument(
                "checkpoint does not match the supplied phase-2 dataset and architecture");

        std::unordered_map<std::string, std::vector<std::size_t>> members;
        for (const auto raw_index : state.train_split) {
            if (raw_index >= dataset.examples.size())
                throw std::runtime_error("phase-2 checkpoint contains an invalid train index");
            const auto index = static_cast<std::size_t>(raw_index);
            members[dataset.examples[index].group_id].push_back(index);
        }
        if (members.empty())
            throw std::runtime_error("phase-2 checkpoint has no replayable training groups");

        std::vector<std::string> groups;
        groups.reserve(members.size());
        for (const auto& entry : members) groups.push_back(entry.first);
        std::sort(groups.begin(), groups.end());
        std::mt19937_64 random(seed);
        std::shuffle(groups.begin(), groups.end(), random);
        const auto selected_count = std::max<std::size_t>(1U,
            static_cast<std::size_t>(std::ceil(fraction * static_cast<double>(groups.size()))));
        groups.resize(std::min(selected_count, groups.size()));

        const std::filesystem::path output_path(argv[3]);
        if (!output_path.parent_path().empty())
            std::filesystem::create_directories(output_path.parent_path());
        std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot create phase-2 replay dataset");

        std::size_t written = 0U;
        for (const auto& group : groups) {
            for (const auto index : members.at(group)) {
                const auto& item = dataset.examples[index];
                output << "{\"example_id\":\"replay-" << escape_json(item.example_id)
                       << "\",\"group_id\":\"replay-" << escape_json(item.group_id)
                       << "\",\"category\":\"" << escape_json(item.category)
                       << "\",\"question\":\"" << escape_json(item.question)
                       << "\",\"answer\":\"" << escape_json(item.answer)
                       << "\",\"source\":\"phase2-replay:" << escape_json(item.source)
                       << "\",\"language\":\"" << escape_json(item.language)
                       << "\",\"dataset_version\":\"g3-phase2-replay-v1\""
                       << ",\"quality\":" << std::setprecision(17) << item.quality
                       << ",\"sensitive\":" << (item.sensitive ? "true" : "false")
                       << "}\n";
                if (!output) throw std::runtime_error("failed writing replay JSONL");
                ++written;
            }
        }
        output.flush();
        if (!output) throw std::runtime_error("failed flushing replay JSONL");
        const auto verified = morok::g3::training::load_jsonl(output_path);
        if (verified.examples.size() != written)
            throw std::runtime_error("replay JSONL verification count mismatch");
        std::cout << "{\"source_groups\":" << members.size()
                  << ",\"selected_groups\":" << groups.size()
                  << ",\"examples_written\":" << written
                  << ",\"source_dataset\":\"" << dataset.fingerprint << "\"}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Falha ao extrair replay da Fase 2: " << error.what() << '\n';
        return 1;
    }
}
