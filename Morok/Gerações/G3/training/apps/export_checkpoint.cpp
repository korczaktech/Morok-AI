#include "morok/g3/neural/gru_backend.hpp"
#include "morok/g3/training/checkpoint.hpp"
#include "morok/g3/inference/model_artifact.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void append_tensor(const std::vector<float>& tensor,
                   std::vector<std::byte>& payload) {
    for (const float value : tensor) {
        if (!std::isfinite(value))
            throw std::runtime_error("checkpoint contains non-finite model weights");
        const auto bits = std::bit_cast<std::uint32_t>(value);
        for (unsigned shift = 0; shift < 32U; shift += 8U)
            payload.push_back(static_cast<std::byte>((bits >> shift) & 0xffU));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Uso: morok-g3-export-checkpoint <checkpoint.g3ckpt> <modelo.morok>\n";
        return 2;
    }
    try {
        const auto loaded = morok::g3::training::read_training_checkpoint(argv[1]);
        if (!loaded) throw std::runtime_error("checkpoint is invalid or corrupt");
        const auto& checkpoint = *loaded.value_if();
        if (checkpoint.compatibility.generation_id != 3U ||
            checkpoint.compatibility.architecture_id != morok::g3::neural::kArchitectureId ||
            checkpoint.compatibility.code_version != "g3-sft-4" ||
            checkpoint.model_weights.size() != morok::g3::neural::kTargetParameterCount)
            throw std::invalid_argument("checkpoint is incompatible with the current G3 architecture");

        morok::g3::neural::G3Backend backend;
        const auto restored = morok::g3::training::restore_g3_model_weights(
            checkpoint.model_weights, backend);
        if (!restored) throw std::runtime_error("could not restore checkpoint weights");

        morok::g3::inference::ModelArtifact artifact;
        artifact.metadata.generation_id = 3U;
        artifact.metadata.architecture_id = morok::g3::neural::kArchitectureId;
        artifact.metadata.embedding_dim = static_cast<std::uint16_t>(
            morok::g3::neural::kEmbeddingDim);
        artifact.metadata.hidden_dim = static_cast<std::uint16_t>(
            morok::g3::neural::kLayer1HiddenDim);
        artifact.metadata.hidden_dim_second = static_cast<std::uint16_t>(
            morok::g3::neural::kLayer2HiddenDim);
        artifact.metadata.recurrent_layers = 2U;
        artifact.metadata.vocabulary_size = static_cast<std::uint32_t>(
            morok::g3::neural::kVocabularySize);
        artifact.metadata.state_size_bytes = backend.descriptor().state_size_bytes;
        artifact.metadata.parameter_count = backend.parameter_count();
        artifact.metadata.precision = morok::g3::inference::PrecisionMode::fp32;
        artifact.metadata.scale_count = 0U;
        const auto& weights = backend.weights();
        artifact.payload.reserve(static_cast<std::size_t>(backend.parameter_count()) *
                                 sizeof(float));
        append_tensor(weights.embedding, artifact.payload);
        append_tensor(weights.layer1_input, artifact.payload);
        append_tensor(weights.layer1_recurrent, artifact.payload);
        append_tensor(weights.layer1_bias, artifact.payload);
        append_tensor(weights.layer2_input, artifact.payload);
        append_tensor(weights.layer2_recurrent, artifact.payload);
        append_tensor(weights.layer2_bias, artifact.payload);
        append_tensor(weights.rms_scale, artifact.payload);
        append_tensor(weights.projection, artifact.payload);
        append_tensor(weights.projection_bias, artifact.payload);
        append_tensor(weights.output_bias, artifact.payload);
        const auto saved = morok::g3::inference::save_model_artifact_atomic(
            argv[2], artifact);
        if (!saved) throw std::runtime_error("could not write FP32 G3 model artifact");
        std::cout << "Modelo exportado do checkpoint aprovado: " << argv[2] << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Falha ao exportar checkpoint G3: " << error.what() << '\n';
        return 1;
    }
}
