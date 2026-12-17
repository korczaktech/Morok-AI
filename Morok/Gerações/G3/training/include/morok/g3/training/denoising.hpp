#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
namespace morok::g3::training {
struct DenoisingConfig final {
    std::size_t variants_per_sentence{3U};
    double corruption_rate{0.25};
    std::uint64_t seed{42U};
    std::size_t maximum_sentence_bytes{1024U};
};
[[nodiscard]] std::string corrupt_text(
    const std::string& clean, double corruption_rate, std::mt19937_64& rng);
struct DenoisingReport final {
    std::size_t sentences_read{0U}, sentences_accepted{0U};
    std::size_t duplicate_sentences{0U}, examples_written{0U};
};
[[nodiscard]] DenoisingReport prepare_denoising_dataset(
    const std::filesystem::path& corpus_path,
    const std::filesystem::path& output_jsonl,
    const DenoisingConfig& config = {});
} // namespace morok::g3::training
