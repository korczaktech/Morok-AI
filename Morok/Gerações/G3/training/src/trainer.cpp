#include "morok/g3/training/trainer.hpp"
#include "morok/g3/training/denoising.hpp"
#include "morok/g3/training/checkpoint.hpp"
#include "morok/g3/training/system_prompt.hpp"
#include "morok/g3/rl/reinforce.hpp"

#include <unicode/unistr.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <numbers>
#include <sstream>
#include <random>
#include <stdexcept>
#include <string_view>

namespace morok::g3::training {
namespace {

using neural::G3Weights;
using neural::G3MutableWeightsView;
constexpr std::size_t V = neural::kVocabularySize;
constexpr std::size_t E = neural::kEmbeddingDim;
constexpr std::size_t H1 = neural::kLayer1HiddenDim;
constexpr std::size_t H2 = neural::kLayer2HiddenDim;
constexpr std::uint16_t PAD = 256U, BOS = 257U, EOS = 258U, USR = 259U, BOT = 260U;

struct Gradients {
    G3Weights w;
    explicit Gradients(const G3Weights& source) {
        auto zero = [](std::vector<float>& out, const std::vector<float>& in) {
            out.assign(in.size(), 0.0F);
        };
        zero(w.embedding, source.embedding);
        zero(w.layer1_input, source.layer1_input);
        zero(w.layer1_recurrent, source.layer1_recurrent);
        zero(w.layer1_bias, source.layer1_bias);
        zero(w.layer2_input, source.layer2_input);
        zero(w.layer2_recurrent, source.layer2_recurrent);
        zero(w.layer2_bias, source.layer2_bias);
        zero(w.rms_scale, source.rms_scale);
        zero(w.projection, source.projection);
        zero(w.projection_bias, source.projection_bias);
        zero(w.output_bias, source.output_bias);
    }
    double norm() const {
        double result = 0.0;
        auto add = [&result](const std::vector<float>& values) {
            for (float value : values) result = std::hypot(result, value);
        };
        add(w.embedding); add(w.layer1_input); add(w.layer1_recurrent);
        add(w.layer1_bias); add(w.layer2_input); add(w.layer2_recurrent);
        add(w.layer2_bias); add(w.rms_scale); add(w.projection);
        add(w.projection_bias); add(w.output_bias);
        return result;
    }
};

struct GruTape {
    std::vector<float> input, previous, z, r, candidate, output;
};

struct StepTape {
    std::uint16_t input_token{0}, target{0};
    bool supervised{false};
    std::vector<float> input_mask, second_mask;
    GruTape first, second;
    std::vector<float> first_raw, normalized, logits;
    float inverse_rms{1.0F};
};

struct AdamState {
    std::vector<float> first, second;
    std::uint64_t step{0};
};

std::array<std::span<float>, 11> mutable_spans(G3MutableWeightsView v) {
    return {v.embedding, v.layer1_input, v.layer1_recurrent, v.layer1_bias,
            v.layer2_input, v.layer2_recurrent, v.layer2_bias, v.rms_scale,
            v.projection, v.projection_bias, v.output_bias};
}
std::array<const std::vector<float>*, 11> const_tensors(const G3Weights& w) {
    return {&w.embedding, &w.layer1_input, &w.layer1_recurrent, &w.layer1_bias,
            &w.layer2_input, &w.layer2_recurrent, &w.layer2_bias, &w.rms_scale,
            &w.projection, &w.projection_bias, &w.output_bias};
}

std::size_t total_parameters(const G3Weights& w) {
    return static_cast<std::size_t>(neural::count_parameters(w));
}

void flatten_gradients(const G3Weights& w, std::vector<float>& out) {
    out.clear(); out.reserve(total_parameters(w));
    for (const auto* tensor : const_tensors(w))
        out.insert(out.end(), tensor->begin(), tensor->end());
}

std::vector<bool> decay_mask(const G3Weights& w) {
    std::vector<bool> mask;
    mask.reserve(total_parameters(w));
    auto add = [&mask](const std::vector<float>& tensor, bool decay) {
        mask.insert(mask.end(), tensor.size(), decay);
    };
    add(w.embedding, true);
    add(w.layer1_input, true); add(w.layer1_recurrent, true);
    add(w.layer1_bias, false);
    add(w.layer2_input, true); add(w.layer2_recurrent, true);
    add(w.layer2_bias, false);
    add(w.rms_scale, false);
    add(w.projection, true);
    add(w.projection_bias, false);
    add(w.output_bias, false);
    return mask;
}

std::vector<float> dropout_mask(std::size_t size, double probability,
                               std::mt19937_64& rng) {
    std::vector<float> mask(size, 1.0F);
    if (probability <= 0.0) return mask;
    std::bernoulli_distribution keep(1.0 - probability);
    const float scale = static_cast<float>(1.0 / (1.0 - probability));
    for (float& value : mask) value = keep(rng) ? scale : 0.0F;
    return mask;
}

float sigmoid(float x) {
    if (x >= 0.0F) { const float e = std::exp(-x); return 1.0F / (1.0F + e); }
    const float e = std::exp(x); return e / (1.0F + e);
}

GruTape gru_forward(std::span<const float> input, std::span<const float> previous,
                    const std::vector<float>& wx, const std::vector<float>& wh,
                    const std::vector<float>& bias, std::size_t hidden) {
    const std::size_t in = input.size();
    GruTape tape;
    tape.input.assign(input.begin(), input.end());
    tape.previous.assign(previous.begin(), previous.end());
    tape.z.resize(hidden); tape.r.resize(hidden);
    tape.candidate.resize(hidden); tape.output.resize(hidden);
    for (std::size_t gate = 0; gate < 2U; ++gate) {
        auto& target = gate == 0U ? tape.z : tape.r;
        for (std::size_t row = 0; row < hidden; ++row) {
            double sum = bias[gate * hidden + row];
            const auto xo = (gate * hidden + row) * in;
            const auto ho = (gate * hidden + row) * hidden;
            for (std::size_t col = 0; col < in; ++col) sum += wx[xo + col] * input[col];
            for (std::size_t col = 0; col < hidden; ++col) sum += wh[ho + col] * previous[col];
            target[row] = sigmoid(static_cast<float>(sum));
        }
    }
    for (std::size_t row = 0; row < hidden; ++row) {
        double sum = bias[2U * hidden + row];
        const auto xo = (2U * hidden + row) * in;
        const auto ho = (2U * hidden + row) * hidden;
        for (std::size_t col = 0; col < in; ++col) sum += wx[xo + col] * input[col];
        for (std::size_t col = 0; col < hidden; ++col)
            sum += wh[ho + col] * tape.r[col] * previous[col];
        tape.candidate[row] = std::tanh(static_cast<float>(sum));
        tape.output[row] = (1.0F - tape.z[row]) * tape.candidate[row] +
                           tape.z[row] * previous[row];
    }
    return tape;
}

void gru_backward(const GruTape& t, std::size_t hidden,
                  const std::vector<float>& wx, const std::vector<float>& wh,
                  std::vector<float>& gwx, std::vector<float>& gwh,
                  std::vector<float>& gb, std::span<const float> dh,
                  std::vector<float>& dinput, std::vector<float>& dprevious) {
    const std::size_t in = t.input.size();
    dinput.assign(in, 0.0F);
    dprevious.assign(hidden, 0.0F);
    std::vector<float> dz(hidden), dr(hidden), dn(hidden), dq(hidden, 0.0F);
    for (std::size_t row = 0; row < hidden; ++row) {
        const float z = t.z[row], n = t.candidate[row];
        const float hp = t.previous[row];
        const float dn_pre = dh[row] * (1.0F - z) * (1.0F - n * n);
        const float dz_pre = dh[row] * (hp - n) * z * (1.0F - z);
        dprevious[row] += dh[row] * z;
        dz[row] = dz_pre;
        dn[row] = dn_pre;
        gb[2U * hidden + row] += dn_pre;
        gb[row] += dz_pre;
        const std::size_t xoff = (2U * hidden + row) * in;
        const std::size_t hoff = (2U * hidden + row) * hidden;
        for (std::size_t col = 0; col < in; ++col) {
            gwx[xoff + col] += dn_pre * t.input[col];
            dinput[col] += wx[xoff + col] * dn_pre;
        }
        for (std::size_t col = 0; col < hidden; ++col) {
            const float gated_previous = t.r[col] * t.previous[col];
            gwh[hoff + col] += dn_pre * gated_previous;
            dq[col] += wh[hoff + col] * dn_pre;
        }
    }
    for (std::size_t col = 0; col < hidden; ++col) {
        const float dr_pre = dq[col] * t.previous[col] *
                             t.r[col] * (1.0F - t.r[col]);
        dprevious[col] += dq[col] * t.r[col];
        dr[col] = dr_pre;
        gb[hidden + col] += dr_pre;
    }
    for (std::size_t row = 0; row < hidden; ++row) {
        const std::size_t xz = row * in, hz = row * hidden;
        const std::size_t xr = (hidden + row) * in;
        const std::size_t hr = (hidden + row) * hidden;
        for (std::size_t col = 0; col < in; ++col) {
            gwx[xz + col] += dz[row] * t.input[col];
            gwx[xr + col] += dr[row] * t.input[col];
            dinput[col] += wx[xz + col] * dz[row] + wx[xr + col] * dr[row];
        }
        for (std::size_t col = 0; col < hidden; ++col) {
            gwh[hz + col] += dz[row] * t.previous[col];
            gwh[hr + col] += dr[row] * t.previous[col];
            dprevious[col] += wh[hz + col] * dz[row] + wh[hr + col] * dr[row];
        }
    }
}

void normalize_forward(std::span<const float> input, const std::vector<float>& scale,
                       float epsilon, std::vector<float>& output, float& inverse_rms) {
    double sum = 0.0;
    for (float x : input) sum += static_cast<double>(x) * x;
    inverse_rms = static_cast<float>(1.0 / std::sqrt(
        sum / static_cast<double>(input.size()) + epsilon));
    output.resize(input.size());
    for (std::size_t i = 0; i < input.size(); ++i)
        output[i] = input[i] * inverse_rms * scale[i];
}

void normalize_backward(std::span<const float> input,
                        const std::vector<float>& scale, float inverse_rms,
                        std::span<const float> dy, std::vector<float>& dinput,
                        std::vector<float>& dscale) {
    double projection = 0.0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        projection += static_cast<double>(dy[i]) * scale[i] * input[i];
        dscale[i] += dy[i] * input[i] * inverse_rms;
    }
    const double correction = projection * inverse_rms * inverse_rms *
                              inverse_rms / static_cast<double>(input.size());
    dinput.resize(input.size());
    for (std::size_t i = 0; i < input.size(); ++i)
        dinput[i] = dy[i] * scale[i] * inverse_rms -
                    static_cast<float>(correction * input[i]);
}

std::vector<float> output_logits(const G3Weights& w, std::span<const float> h2,
                                 std::vector<float>* projected_out = nullptr) {
    std::vector<float> projected(E);
    for (std::size_t row = 0; row < E; ++row) {
        double value = w.projection_bias[row];
        for (std::size_t col = 0; col < H2; ++col)
            value += w.projection[row * H2 + col] * h2[col];
        projected[row] = static_cast<float>(value);
    }
    std::vector<float> logits(V);
    for (std::size_t token = 0; token < V; ++token) {
        double value = w.output_bias[token];
        for (std::size_t dim = 0; dim < E; ++dim)
            value += w.embedding[token * E + dim] * projected[dim];
        logits[token] = static_cast<float>(value);
    }
    if (projected_out) *projected_out = std::move(projected);
    return logits;
}

std::vector<std::uint16_t> sequence_for(const DatasetExample& example,
                                        std::size_t& answer_start,
                                        std::size_t& eos_index) {
    std::vector<std::uint16_t> sequence;
    sequence.reserve(example.question.size() + example.answer.size() +
                      kMasterSystemPrompt.size() + 5U);
    sequence.push_back(BOS);
    append_master_system_prompt(sequence);
    sequence.push_back(USR);
    for (const char raw_byte : example.question)
        sequence.push_back(static_cast<unsigned char>(raw_byte));
    sequence.push_back(BOT);
    answer_start = sequence.size();
    for (const char raw_byte : example.answer)
        sequence.push_back(static_cast<unsigned char>(raw_byte));
    sequence.push_back(EOS);
    eos_index = sequence.size() - 1U;
    return sequence;
}

double example_forward_backward(neural::G3Backend& backend,
                                const DatasetExample& example,
                                const TrainingConfig& config,
                                std::mt19937_64& rng, Gradients* gradients,
                                double& gradient_norm, bool training) {
    const auto& w = backend.weights();
    std::size_t answer_start = 0, eos_index = 0;
    const auto sequence = sequence_for(example, answer_start, eos_index);
    std::vector<float> h1(H1, 0.0F), h2(H2, 0.0F);
    double total_loss = 0.0;
    std::size_t supervised_targets = 0U;
    const std::size_t steps = sequence.size() - 1U;
    const std::size_t gradient_start = gradients == nullptr ? 0U :
        bptt_context_window_start(answer_start, config.bptt_steps);
    for (std::size_t begin = 0; begin < steps;) {
        const std::size_t segment_limit = begin < gradient_start ? gradient_start : steps;
        const std::size_t end = begin +
            std::min(config.bptt_steps, segment_limit - begin);
        const auto mask1 = dropout_mask(E, training ? config.variational_dropout : 0.0, rng);
        const auto mask2 = dropout_mask(H1, training ? config.variational_dropout : 0.0, rng);
        std::vector<StepTape> tape;
        tape.reserve(end - begin);
        for (std::size_t t = begin; t < end; ++t) {
            StepTape step;
            step.input_token = sequence[t];
            step.target = sequence[t + 1U];
            step.supervised = t + 1U >= answer_start && t + 1U <= eos_index &&
                              step.target != PAD;
            step.input_mask = mask1;
            step.second_mask = mask2;
            std::vector<float> embedded(E);
            const std::size_t embedding_offset = static_cast<std::size_t>(step.input_token) * E;
            for (std::size_t i = 0; i < E; ++i)
                embedded[i] = w.embedding[embedding_offset + i] * mask1[i];
            step.first = gru_forward(embedded, h1, w.layer1_input,
                                     w.layer1_recurrent, w.layer1_bias, H1);
            step.first_raw = step.first.output;
            normalize_forward(step.first_raw, w.rms_scale, backend.rms_epsilon(),
                              step.normalized, step.inverse_rms);
            for (std::size_t i = 0; i < H1; ++i) step.normalized[i] *= mask2[i];
            step.second = gru_forward(step.normalized, h2, w.layer2_input,
                                      w.layer2_recurrent, w.layer2_bias, H2);
            step.logits = output_logits(w, step.second.output);
            h1 = step.first.output;
            h2 = step.second.output;
            if (step.supervised) {
                total_loss += causal_cross_entropy(step.logits, step.target,
                                                    config.label_smoothing);
                ++supervised_targets;
            }
            tape.push_back(std::move(step));
        }
        if (gradients == nullptr || end <= gradient_start) {
            begin = end;
            continue;
        }
        std::vector<float> dh1_future(H1, 0.0F), dh2_future(H2, 0.0F);
        for (std::size_t reverse = tape.size(); reverse-- > 0U;) {
            const auto& step = tape[reverse];
            std::vector<float> dh2(H2, 0.0F);
            if (step.supervised) {
                std::vector<float> dlogits;
                (void)causal_cross_entropy(step.logits, step.target,
                                           config.label_smoothing, &dlogits);
                std::vector<float> projected;
                (void)output_logits(w, step.second.output, &projected);
                std::vector<float> dprojected(E, 0.0F);
                for (std::size_t token = 0; token < V; ++token) {
                    const float dl = dlogits[token];
                    gradients->w.output_bias[token] += dl;
                    for (std::size_t dim = 0; dim < E; ++dim) {
                        gradients->w.embedding[token * E + dim] += dl * projected[dim];
                        dprojected[dim] += dl * w.embedding[token * E + dim];
                    }
                }
                for (std::size_t row = 0; row < E; ++row) {
                    gradients->w.projection_bias[row] += dprojected[row];
                    for (std::size_t col = 0; col < H2; ++col) {
                        gradients->w.projection[row * H2 + col] +=
                            dprojected[row] * step.second.output[col];
                        dh2[col] += w.projection[row * H2 + col] * dprojected[row];
                    }
                }
            }
            for (std::size_t i = 0; i < H2; ++i) dh2[i] += dh2_future[i];
            std::vector<float> dnorm, dprev2;
            gru_backward(step.second, H2, w.layer2_input, w.layer2_recurrent,
                         gradients->w.layer2_input, gradients->w.layer2_recurrent,
                         gradients->w.layer2_bias, dh2, dnorm, dprev2);
            for (std::size_t i = 0; i < H1; ++i) dnorm[i] *= step.second_mask[i];
            std::vector<float> dfirst, dscale(H1, 0.0F);
            normalize_backward(step.first_raw, w.rms_scale, step.inverse_rms,
                               dnorm, dfirst, dscale);
            for (std::size_t i = 0; i < H1; ++i) {
                dfirst[i] += dh1_future[i];
                gradients->w.rms_scale[i] += dscale[i];
            }
            std::vector<float> dembedded, dprev1;
            gru_backward(step.first, H1, w.layer1_input, w.layer1_recurrent,
                         gradients->w.layer1_input, gradients->w.layer1_recurrent,
                         gradients->w.layer1_bias, dfirst, dembedded, dprev1);
            const std::size_t emb_offset = static_cast<std::size_t>(step.input_token) * E;
            for (std::size_t i = 0; i < E; ++i)
                gradients->w.embedding[emb_offset + i] += dembedded[i] * step.input_mask[i];
            dh1_future = std::move(dprev1);
            dh2_future = std::move(dprev2);
        }
        begin = end;
    }
    if (supervised_targets == 0U)
        throw std::runtime_error("example has no supervised response targets");
    if (gradients != nullptr) {
        const float inverse = 1.0F / static_cast<float>(supervised_targets);
        for (auto* tensor : {&gradients->w.embedding, &gradients->w.layer1_input,
             &gradients->w.layer1_recurrent, &gradients->w.layer1_bias,
             &gradients->w.layer2_input, &gradients->w.layer2_recurrent,
             &gradients->w.layer2_bias, &gradients->w.rms_scale,
             &gradients->w.projection, &gradients->w.projection_bias,
             &gradients->w.output_bias})
            for (float& value : *tensor) value *= inverse;
        gradient_norm = gradients->norm();
    }
    return total_loss / static_cast<double>(supervised_targets);
}

double adamw_update(neural::G3Backend& backend, const Gradients& gradients,
                  AdamState& state, const TrainingConfig& config,
                  std::uint64_t total_steps, std::size_t step_index,
                  double& clipped_norm) {
    if (total_steps == 0U || step_index == 0U ||
        !std::isfinite(config.learning_rate) || config.learning_rate <= 0.0 ||
        !std::isfinite(config.minimum_learning_rate) ||
        config.minimum_learning_rate <= 0.0 ||
        config.minimum_learning_rate > config.learning_rate ||
        !std::isfinite(config.warmup_fraction) ||
        config.warmup_fraction < 0.0 || config.warmup_fraction > 1.0 ||
        !std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0 ||
        !std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0 ||
        !std::isfinite(config.adam_epsilon) || config.adam_epsilon <= 0.0 ||
        !std::isfinite(config.weight_decay) || config.weight_decay < 0.0 ||
        !std::isfinite(config.maximum_gradient_norm) ||
        config.maximum_gradient_norm <= 0.0) {
        throw std::invalid_argument("Invalid AdamW configuration");
    }

    std::vector<float> grad;
    flatten_gradients(gradients.w, grad);
    const std::size_t count = grad.size();
    if (count != backend.parameter_count())
        throw std::logic_error("AdamW gradient size does not match G3 parameter count");
    const double norm = gradients.norm();
    if (!std::isfinite(norm))
        throw std::runtime_error("AdamW received a non-finite gradient norm");
    const double scale = norm > config.maximum_gradient_norm
        ? config.maximum_gradient_norm / norm : 1.0;
    if (!std::isfinite(scale) || scale <= 0.0)
        throw std::runtime_error("AdamW gradient clipping produced an invalid scale");
    clipped_norm = norm * scale;

    if (state.first.empty() != state.second.empty())
        throw std::logic_error("AdamW first and second moments must be initialized together");
    if (state.first.empty()) {
        if (state.step != 0U)
            throw std::logic_error("AdamW cannot initialize empty moments after prior steps");
        state.first.assign(count, 0.0F);
        state.second.assign(count, 0.0F);
    }
    if (state.first.size() != count || state.second.size() != count)
        throw std::logic_error("AdamW state shape does not match G3 parameter count");
    if (state.step == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("AdamW step counter overflow");

    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(grad[i]) || !std::isfinite(state.first[i]) ||
            !std::isfinite(state.second[i]) || state.second[i] < 0.0F) {
            throw std::runtime_error("AdamW received non-finite gradients or invalid moments");
        }
    }

    const std::uint64_t next_step = state.step + 1U;
    double lr = config.learning_rate;
    const std::size_t warmup = static_cast<std::size_t>(
        std::ceil(config.warmup_fraction * static_cast<double>(total_steps)));
    if (warmup > 0U && step_index <= warmup) {
        lr *= static_cast<double>(step_index) / static_cast<double>(warmup);
    } else {
        const auto decay_steps = std::max<std::size_t>(
            1U, total_steps > warmup ? total_steps - warmup : 1U);
        const double progress = std::clamp(
            static_cast<double>(step_index > warmup ? step_index - warmup : 0U) /
            static_cast<double>(decay_steps), 0.0, 1.0);
        lr = config.minimum_learning_rate + 0.5 *
            (config.learning_rate - config.minimum_learning_rate) *
            (1.0 + std::cos(std::numbers::pi * progress));
    }
    if (!std::isfinite(lr) || lr <= 0.0)
        throw std::runtime_error("AdamW learning-rate schedule produced an invalid value");

    const double correction1 =
        1.0 - std::pow(config.beta1, static_cast<double>(next_step));
    const double correction2 =
        1.0 - std::pow(config.beta2, static_cast<double>(next_step));
    if (!std::isfinite(correction1) || !std::isfinite(correction2) ||
        correction1 <= 0.0 || correction2 <= 0.0)
        throw std::runtime_error("AdamW bias correction is invalid");

    const auto mask = decay_mask(backend.weights());
    if (mask.size() != count)
        throw std::logic_error("AdamW decay mask does not match G3 parameter count");
    const auto spans = mutable_spans(backend.mutable_weights());
    std::vector<float> next_parameters(count);
    std::vector<float> next_first(count);
    std::vector<float> next_second(count);
    std::size_t offset = 0U;
    const double maximum_float =
        static_cast<double>(std::numeric_limits<float>::max());

    // Calculate the complete update before mutating model weights or optimizer
    // state. A single invalid value therefore cannot leave a partial AdamW step.
    for (const auto span : spans) {
        for (const float parameter : span) {
            if (offset >= count || !std::isfinite(parameter))
                throw std::runtime_error("AdamW encountered invalid model parameters");
            const double g = static_cast<double>(grad[offset]) * scale;
            const double m = config.beta1 * state.first[offset] +
                             (1.0 - config.beta1) * g;
            const double v = config.beta2 * state.second[offset] +
                             (1.0 - config.beta2) * g * g;
            double updated = parameter;
            if (mask[offset]) updated *= (1.0 - lr * config.weight_decay);
            updated -= lr * (m / correction1) /
                       (std::sqrt(v / correction2) + config.adam_epsilon);
            if (!std::isfinite(g) || !std::isfinite(m) || !std::isfinite(v) ||
                !std::isfinite(updated) || std::abs(m) > maximum_float ||
                v > maximum_float || std::abs(updated) > maximum_float) {
                throw std::runtime_error("AdamW generated a non-finite or out-of-range update");
            }
            next_parameters[offset] = static_cast<float>(updated);
            next_first[offset] = static_cast<float>(m);
            next_second[offset] = static_cast<float>(v);
            ++offset;
        }
    }
    if (offset != count)
        throw std::logic_error("AdamW parameter span size does not match G3 parameter count");

    offset = 0U;
    for (const auto span : spans) {
        for (float& parameter : span) parameter = next_parameters[offset++];
    }
    state.first = std::move(next_first);
    state.second = std::move(next_second);
    state.step = next_step;
    return lr;
}

std::string json_escape(std::string_view input) {
    std::string out;
    for (const char raw_byte : input) {
        const auto c = static_cast<unsigned char>(raw_byte);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20U) out += '?';
                else out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

void append_jsonl(const std::filesystem::path& path, const std::string& line) {
    if (path.empty()) return;
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("cannot open G3 metrics JSONL: " + path.string());
    out << line << '\n';
    if (!out) throw std::runtime_error("failed writing G3 metrics JSONL");
}

std::string to_utf8(const icu::UnicodeString& value) {
    std::string out; value.toUTF8String(out); return out;
}

std::vector<UChar32> codepoints(const std::string& text) {
    const auto u = icu::UnicodeString::fromUTF8(text);
    std::vector<UChar32> result;
    for (int32_t i = 0; i < u.length();) {
        const UChar32 cp = u.char32At(i);
        result.push_back(cp); i += U16_LENGTH(cp);
    }
    return result;
}

std::string from_codepoints(const std::vector<UChar32>& cps) {
    icu::UnicodeString value;
    for (auto cp : cps) value.append(cp);
    return to_utf8(value);
}

UChar32 strip_accent(UChar32 cp) {
    switch (cp) {
        case 0x00E1: case 0x00E0: case 0x00E2: case 0x00E3: case 0x00E4: return 'a';
        case 0x00C1: case 0x00C0: case 0x00C2: case 0x00C3: case 0x00C4: return 'A';
        case 0x00E9: case 0x00EA: case 0x00E8: case 0x00EB: return 'e';
        case 0x00C9: case 0x00CA: case 0x00C8: case 0x00CB: return 'E';
        case 0x00ED: case 0x00EC: case 0x00EE: case 0x00EF: return 'i';
        case 0x00CD: case 0x00CC: case 0x00CE: case 0x00CF: return 'I';
        case 0x00F3: case 0x00F2: case 0x00F4: case 0x00F5: case 0x00F6: return 'o';
        case 0x00D3: case 0x00D2: case 0x00D4: case 0x00D5: case 0x00D6: return 'O';
        case 0x00FA: case 0x00F9: case 0x00FB: case 0x00FC: return 'u';
        case 0x00DA: case 0x00D9: case 0x00DB: case 0x00DC: return 'U';
        case 0x00E7: return 'c'; case 0x00C7: return 'C';
        default: return cp;
    }
}

std::vector<UChar32> keyboard_substitute(std::vector<UChar32> cps,
                                         std::mt19937_64& rng) {
    static const std::array<std::pair<char, char>, 22> neighbors{{
        {'a','s'},{'s','d'},{'d','f'},{'f','g'},{'g','h'},{'h','j'},
        {'j','k'},{'k','l'},{'q','w'},{'w','e'},{'e','r'},{'r','t'},
        {'t','y'},{'y','u'},{'u','i'},{'i','o'},{'o','p'},{'z','x'},
        {'x','c'},{'c','v'},{'v','b'},{'b','n'}}};
    std::vector<std::size_t> eligible;
    for (std::size_t i = 0; i < cps.size(); ++i)
        if (cps[i] < 128 && std::isalpha(static_cast<unsigned char>(cps[i])))
            eligible.push_back(i);
    if (eligible.empty()) return cps;
    std::uniform_int_distribution<std::size_t> pick(0U, eligible.size() - 1U);
    const auto index = eligible[pick(rng)];
    const char current = static_cast<char>(std::tolower(static_cast<unsigned char>(cps[index])));
    for (const auto& pair : neighbors) {
        if (pair.first == current) { cps[index] = pair.second; return cps; }
        if (pair.second == current) { cps[index] = pair.first; return cps; }
    }
    cps[index] = current == 'm' ? 'n' : 'm';
    return cps;
}

std::string training_config_snapshot(const TrainingConfig& c) {
    std::ostringstream out;
    out << std::setprecision(17)
        << c.epochs << '|' << c.bptt_steps << '|' << c.maximum_variants_per_example
        << '|' << c.learning_rate << '|' << c.minimum_learning_rate
        << '|' << c.warmup_fraction << '|' << c.weight_decay << '|' << c.beta1
        << '|' << c.beta2 << '|' << c.adam_epsilon << '|' << c.label_smoothing
        << '|' << c.variational_dropout << '|' << c.maximum_gradient_norm
        << '|' << c.seed << '|' << c.allow_sensitive_examples
        << '|' << c.perturbation.probability
        << '|' << c.perturbation.swap_adjacent_weight
        << '|' << c.perturbation.omission_weight
        << '|' << c.perturbation.nearby_key_weight
        << '|' << c.perturbation.accent_case_punctuation_weight
        << '|' << c.perturbation.repetition_spacing_weight
        << '|' << c.question_corruption_rate
        << '|' << c.early_stopping_patience << '|' << c.early_stopping_min_delta
        << '|' << c.overfit_patience << '|' << c.overfit_min_delta
        << '|' << c.initial_weights_checkpoint.generic_string()
        << '|' << kMasterSystemPromptVersion << '|' << kMasterSystemPrompt;
    return out.str();
}

std::string fingerprint_text(std::string_view value) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char raw_byte : value) {
        const auto byte = static_cast<unsigned char>(raw_byte);
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    std::ostringstream out;
    out << std::hex << hash;
    return out.str();
}

std::vector<std::uint64_t> widen_indices(const std::vector<std::size_t>& indices) {
    std::vector<std::uint64_t> result;
    result.reserve(indices.size());
    for (const auto index : indices) result.push_back(static_cast<std::uint64_t>(index));
    return result;
}

std::string serialize_rng(const std::mt19937_64& rng) {
    std::ostringstream out;
    out << rng;
    return out.str();
}

bool restore_rng(std::string_view state, std::mt19937_64& rng) {
    std::istringstream in{std::string(state)};
    in >> rng;
    return !in.fail();
}

std::vector<std::byte> serialize_early_stopping_state(
    double best_loss, std::size_t stale_epochs, std::size_t best_epoch,
    bool stopped, std::size_t overfit_stale_epochs,
    bool has_previous_metrics, double previous_training_loss,
    double previous_validation_loss, bool stopped_by_overfit) {
    std::ostringstream out;
    out << std::setprecision(17) << "g3-early-stop-v2 " << best_loss << ' '
        << stale_epochs << ' ' << best_epoch << ' ' << (stopped ? 1 : 0) << ' '
        << overfit_stale_epochs << ' ' << (has_previous_metrics ? 1 : 0) << ' '
        << previous_training_loss << ' ' << previous_validation_loss << ' '
        << (stopped_by_overfit ? 1 : 0);
    const auto value = out.str();
    std::vector<std::byte> bytes;
    bytes.reserve(value.size());
    for (const unsigned char c : value) bytes.push_back(static_cast<std::byte>(c));
    return bytes;
}

bool restore_early_stopping_state(
    const std::vector<std::byte>& bytes, double& best_loss,
    std::size_t& stale_epochs, std::size_t& best_epoch, bool& stopped,
    std::size_t& overfit_stale_epochs, bool& has_previous_metrics,
    double& previous_training_loss, double& previous_validation_loss,
    bool& stopped_by_overfit) {
    if (bytes.empty()) return false;
    std::string value;
    value.reserve(bytes.size());
    for (const auto byte : bytes)
        value.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
    std::istringstream in(value);
    std::string version;
    int stopped_value = 0;
    if (!(in >> version >> best_loss >> stale_epochs >> best_epoch >> stopped_value) ||
        !std::isfinite(best_loss) || best_loss < 0.0 ||
        stopped_value < 0 || stopped_value > 1)
        return false;
    stopped = stopped_value != 0;
    if (version == "g3-early-stop-v1") {
        overfit_stale_epochs = 0U;
        has_previous_metrics = false;
        previous_training_loss = 0.0;
        previous_validation_loss = 0.0;
        stopped_by_overfit = false;
        return true;
    }
    int has_previous_value = 0, overfit_stopped_value = 0;
    if (version != "g3-early-stop-v2" ||
        !(in >> overfit_stale_epochs >> has_previous_value >>
          previous_training_loss >> previous_validation_loss >> overfit_stopped_value) ||
        has_previous_value < 0 || has_previous_value > 1 ||
        overfit_stopped_value < 0 || overfit_stopped_value > 1 ||
        !std::isfinite(previous_training_loss) ||
        !std::isfinite(previous_validation_loss) ||
        previous_training_loss < 0.0 || previous_validation_loss < 0.0)
        return false;
    has_previous_metrics = has_previous_value != 0;
    stopped_by_overfit = overfit_stopped_value != 0;
    return true;
}

} // namespace

double causal_cross_entropy(const std::vector<float>& logits, std::uint16_t target,
                            double smoothing, std::vector<float>* gradient) {
    if (logits.size() != V || target >= V ||
        !std::isfinite(smoothing) || smoothing < 0.0 || smoothing >= 1.0)
        throw std::invalid_argument("invalid causal Cross-Entropy arguments");
    if (target == PAD) {
        if (gradient) gradient->assign(V, 0.0F);
        return 0.0;
    }
    float maximum = -std::numeric_limits<float>::infinity();
    for (float x : logits) {
        if (!std::isfinite(x)) throw std::domain_error("non-finite logit");
        maximum = std::max(maximum, x);
    }
    double denominator = 0.0;
    for (float x : logits) denominator += std::exp(static_cast<double>(x - maximum));
    const double logz = static_cast<double>(maximum) + std::log(denominator);
    std::vector<float> probabilities(V);
    for (std::size_t i = 0; i < V; ++i)
        probabilities[i] = static_cast<float>(std::exp(static_cast<double>(logits[i]) - logz));
    double loss = 0.0;
    if (target < 256U && smoothing > 0.0) {
        const double smooth_mass = smoothing / 256.0;
        for (std::size_t i = 0; i < 256U; ++i) {
            const double q = smooth_mass + (i == target ? 1.0 - smoothing : 0.0);
            if (q > 0.0) loss -= q * std::log(std::max<double>(probabilities[i], 1.0e-30));
            probabilities[i] -= static_cast<float>(q);
        }
    } else {
        loss = -std::log(std::max<double>(probabilities[target], 1.0e-30));
        probabilities[target] -= 1.0F;
    }
    if (gradient) *gradient = std::move(probabilities);
    return loss;
}

std::string perturb_question(const std::string& question,
                             const PerturbationConfig& config,
                             std::mt19937_64& random) {
    const double weights_sum = config.swap_adjacent_weight + config.omission_weight +
        config.nearby_key_weight + config.accent_case_punctuation_weight +
        config.repetition_spacing_weight;
    if (!std::isfinite(config.probability) || config.probability < 0.0 ||
        config.probability > 1.0 || std::abs(weights_sum - 1.0) > 1.0e-9)
        throw std::invalid_argument("perturbation probabilities must be valid and weights sum to one");
    std::bernoulli_distribution apply(config.probability);
    if (!apply(random)) return question;
    auto cps = codepoints(question);
    if (cps.size() < 2U) return question;
    std::discrete_distribution<int> operation{
        config.swap_adjacent_weight, config.omission_weight,
        config.nearby_key_weight, config.accent_case_punctuation_weight,
        config.repetition_spacing_weight};
    switch (operation(random)) {
        case 0: {
            std::uniform_int_distribution<std::size_t> pick(0U, cps.size() - 2U);
            const auto i = pick(random); std::swap(cps[i], cps[i + 1U]); break;
        }
        case 1: {
            std::uniform_int_distribution<std::size_t> pick(0U, cps.size() - 1U);
            cps.erase(cps.begin() + static_cast<std::ptrdiff_t>(pick(random)));
            break;
        }
        case 2: cps = keyboard_substitute(std::move(cps), random); break;
        case 3: {
            std::uniform_int_distribution<int> kind(0, 2);
            if (kind(random) == 0) {
                std::uniform_int_distribution<std::size_t> pick(0U, cps.size() - 1U);
                auto& cp = cps[pick(random)];
                const auto plain = strip_accent(cp);
                cp = plain == cp ? (cp >= 'a' && cp <= 'z' ? cp - 32 :
                                    (cp >= 'A' && cp <= 'Z' ? cp + 32 : plain)) : plain;
            } else if (kind(random) == 1) {
                std::uniform_int_distribution<std::size_t> pick(0U, cps.size() - 1U);
                auto& cp = cps[pick(random)];
                cp = cp >= 'a' && cp <= 'z' ? cp - 32 :
                     (cp >= 'A' && cp <= 'Z' ? cp + 32 : strip_accent(cp));
            } else {
                const auto punctuation = std::find_if(cps.begin(), cps.end(),
                    [](UChar32 cp) { return cp == '?' || cp == '!' || cp == '.' || cp == ','; });
                if (punctuation != cps.end()) cps.erase(punctuation);
                else cps.push_back('?');
            }
            break;
        }
        default: {
            std::uniform_int_distribution<std::size_t> pick(0U, cps.size() - 1U);
            const auto i = pick(random);
            if (cps[i] == ' ') cps.insert(cps.begin() + static_cast<std::ptrdiff_t>(i), ' ');
            else cps.insert(cps.begin() + static_cast<std::ptrdiff_t>(i), cps[i]);
            break;
        }
    }
    if (cps.empty()) return question;
    return from_codepoints(cps);
}

TrainingReport train(neural::G3Backend& backend, const Dataset& dataset,
                     const TrainingConfig& config) {
    if (backend.parameter_count() != neural::kTargetParameterCount)
        throw std::invalid_argument("G3 trainer requires the exact 100000-parameter backend");
    if (config.epochs == 0U || config.bptt_steps == 0U || config.bptt_steps > 512U ||
        config.maximum_variants_per_example == 0U ||
        config.learning_rate <= 0.0 || config.minimum_learning_rate <= 0.0 ||
        config.minimum_learning_rate > config.learning_rate ||
        config.weight_decay < 0.0 || config.beta1 <= 0.0 || config.beta1 >= 1.0 ||
        config.beta2 <= 0.0 || config.beta2 >= 1.0 ||
        config.adam_epsilon <= 0.0 || config.label_smoothing < 0.0 ||
        config.label_smoothing >= 1.0 || config.variational_dropout < 0.0 ||
        config.variational_dropout >= 1.0 || config.maximum_gradient_norm <= 0.0 ||
        config.warmup_fraction < 0.0 || config.warmup_fraction >= 1.0 ||
        !std::isfinite(config.question_corruption_rate) ||
        config.question_corruption_rate < 0.0 || config.question_corruption_rate > 0.50 ||
        (config.question_corruption_rate > 0.0 &&
         config.question_corruption_rate < 0.05) ||
        !std::isfinite(config.early_stopping_min_delta) ||
        config.early_stopping_min_delta < 0.0 ||
        !std::isfinite(config.overfit_min_delta) ||
        config.overfit_min_delta < 0.0)
        throw std::invalid_argument("invalid G3 training configuration");
    if (dataset.examples.empty()) throw std::invalid_argument("G3 dataset is empty");
    if (config.resume_from_checkpoint.empty() &&
        !config.initial_weights_checkpoint.empty()) {
        const auto initial = read_training_checkpoint(config.initial_weights_checkpoint);
        if (!initial)
            throw std::runtime_error("cannot read G3 initialization checkpoint");
        const auto& source = *initial.value_if();
        if (source.compatibility.generation_id != 3U ||
            source.compatibility.architecture_id != neural::kArchitectureId ||
            source.compatibility.code_version != "g3-sft-4" ||
            source.model_weights.size() != neural::kTargetParameterCount)
            throw std::invalid_argument("initial checkpoint is not a compatible G3 supervised checkpoint");
        const auto restored = restore_g3_model_weights(source.model_weights, backend);
        if (!restored)
            throw std::runtime_error("failed to initialize G3 weights from previous phase");
    }
    if (!config.allow_sensitive_examples &&
        std::any_of(dataset.examples.begin(), dataset.examples.end(),
                    [](const DatasetExample& item) { return item.sensitive; }))
        throw std::invalid_argument(
            "dataset contains sensitive examples; explicit training opt-in is required");

    TrainingReport report;
    report.dataset_fingerprint = dataset.fingerprint;
    report.splits = split_by_group_id(dataset, SplitConfig{0.85, 0.10, 0.05, config.seed});

    // Expansion has its own deterministic stream so reconstructing the same
    // expanded corpus does not consume the resumed training RNG.
    std::mt19937_64 expansion_rng(config.seed);
    std::mt19937_64 rng(config.seed);
    std::vector<DatasetExample> train_examples;
    for (const auto index : report.splits.train) {
        const auto expanded = expand_controlled(dataset.examples[index],
            config.maximum_variants_per_example, expansion_rng());
        for (auto item : expanded) {
            // Denoising examples already contain controlled corruption. Applying
            // the conversational perturbation again would shift the noise rate
            // and make the clean target unnecessarily ambiguous.
            if (item.category != "denoising") {
                if (config.question_corruption_rate > 0.0) {
                    std::uniform_real_distribution<double> corruption_choice(0.0, 1.0);
                    const double choice = corruption_choice(expansion_rng);
                    if (choice >= 0.40) {
                        const double mild_rate = std::max(
                            0.05, config.question_corruption_rate * 0.40);
                        const double selected_rate = choice < 0.70
                            ? mild_rate : config.question_corruption_rate;
                        item.question = corrupt_text(item.question, selected_rate, expansion_rng);
                    }
                } else {
                    item.question = perturb_question(
                        item.question, config.perturbation, expansion_rng);
                }
            }
            train_examples.push_back(std::move(item));
        }
    }
    report.augmented_examples = train_examples.size();
    if (train_examples.empty())
        throw std::runtime_error("group split produced an empty training set");
    if (train_examples.size() > std::numeric_limits<std::size_t>::max() / config.epochs)
        throw std::overflow_error("planned G3 optimizer step count overflow");
    const std::size_t planned_steps = config.epochs * train_examples.size();

    AdamState optimizer;
    std::size_t global_step = 0U;
    std::size_t first_epoch = 1U;
    double best_validation_loss = std::numeric_limits<double>::infinity();
    std::size_t epochs_without_improvement = 0U;
    std::size_t best_epoch = 0U;
    std::size_t overfit_stale_epochs = 0U;
    bool has_previous_metrics = false;
    double previous_training_loss = 0.0;
    double previous_validation_loss = 0.0;
    bool stopped_by_overfit = false;
    bool stopped_in_checkpoint = false;
    bool has_best_model_weights = false;
    std::vector<float> best_model_weights;
    G3TrainingCheckpoint best_checkpoint;
    const auto config_snapshot = training_config_snapshot(config);
    const auto checkpoint_destination = !config.checkpoint_path.empty()
        ? config.checkpoint_path : config.resume_from_checkpoint;
    const auto best_checkpoint_destination = !config.best_checkpoint_path.empty()
        ? config.best_checkpoint_path
        : (checkpoint_destination.empty() ? std::filesystem::path{}
            : std::filesystem::path(checkpoint_destination.string() + ".best"));
    const auto config_fingerprint = fingerprint_text(config_snapshot);

    if (!config.resume_from_checkpoint.empty()) {
        CheckpointCompatibility expected;
        expected.code_version = "g3-sft-4";
        expected.dataset_fingerprint = dataset.fingerprint;
        expected.optimizer_id = "AdamW";
        expected.configuration_fingerprint = config_fingerprint;
        const auto loaded = read_training_checkpoint(config.resume_from_checkpoint, &expected);
        if (!loaded)
            throw std::runtime_error("G3 checkpoint is incompatible or corrupt");
        const auto& checkpoint = *loaded.value_if();
        if (checkpoint.configuration_snapshot != config_snapshot ||
            checkpoint.train_split != widen_indices(report.splits.train) ||
            checkpoint.validation_split != widen_indices(report.splits.validation) ||
            checkpoint.test_split != widen_indices(report.splits.test) ||
            checkpoint.completed_epochs > config.epochs ||
            checkpoint.optimizer_first_moment.size() != neural::kTargetParameterCount ||
            checkpoint.optimizer_second_moment.size() != neural::kTargetParameterCount ||
            checkpoint.optimizer_step != checkpoint.scheduler_step ||
            !restore_rng(checkpoint.cpp_rng_state, rng) ||
            !restore_early_stopping_state(checkpoint.training_history,
                best_validation_loss, epochs_without_improvement, best_epoch,
                stopped_in_checkpoint, overfit_stale_epochs, has_previous_metrics,
                previous_training_loss, previous_validation_loss, stopped_by_overfit))
            throw std::runtime_error("G3 checkpoint resume state does not match this training run");
        const auto restored = restore_g3_model_weights(checkpoint.model_weights, backend);
        if (!restored) throw std::runtime_error("G3 checkpoint model weights could not be restored");
        optimizer.first = checkpoint.optimizer_first_moment;
        optimizer.second = checkpoint.optimizer_second_moment;
        optimizer.step = checkpoint.optimizer_step;
        global_step = static_cast<std::size_t>(checkpoint.optimizer_step);
        first_epoch = static_cast<std::size_t>(checkpoint.completed_epochs + 1U);
        report.run_id = checkpoint.run_id;
        report.resumed = true;
        report.completed_epochs = static_cast<std::size_t>(checkpoint.completed_epochs);
        if (!best_checkpoint_destination.empty()) {
            const auto best_loaded = read_training_checkpoint(best_checkpoint_destination, &expected);
            if (!best_loaded)
                throw std::runtime_error("G3 resume requires its matching best-validation checkpoint");
            best_checkpoint = *best_loaded.value_if();
            best_model_weights = best_checkpoint.model_weights;
            has_best_model_weights = !best_model_weights.empty();
        }
        if (stopped_in_checkpoint || checkpoint.completed_epochs == config.epochs) {
            if (!has_best_model_weights)
                throw std::runtime_error("completed G3 checkpoint has no recoverable best weights");
            const auto best_restored = restore_g3_model_weights(best_model_weights, backend);
            if (!best_restored)
                throw std::runtime_error("completed G3 checkpoint best weights could not be restored");
            report.early_stopped = stopped_in_checkpoint;
            report.overfit_stopped = stopped_by_overfit;
            report.best_epoch = best_epoch;
            return report;
        }
    } else {
        report.run_id = "g3-sft-" + std::to_string(config.seed) + "-" +
            std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
    }

    const std::size_t remaining_epochs = config.epochs - first_epoch + 1U;
    const std::size_t epochs_this_run = config.max_epochs_this_run == 0U
        ? remaining_epochs : std::min(remaining_epochs, config.max_epochs_this_run);
    const std::size_t last_epoch = first_epoch + epochs_this_run - 1U;
    for (std::size_t epoch = first_epoch; epoch <= last_epoch; ++epoch) {
        std::vector<std::size_t> sampler_order(train_examples.size());
        std::iota(sampler_order.begin(), sampler_order.end(), 0U);
        std::shuffle(sampler_order.begin(), sampler_order.end(), rng);
        double train_loss = 0.0, last_norm = 0.0, max_norm = 0.0, last_lr = config.learning_rate;
        std::size_t seen = 0U;
        for (const auto example_index : sampler_order) {
            const auto& example = train_examples[example_index];
            Gradients gradients(backend.weights());
            double raw_norm = 0.0;
            const double loss = example_forward_backward(
                backend, example, config, rng, &gradients, raw_norm, true);
            ++global_step;
            double clipped_norm = 0.0;
            last_lr = adamw_update(backend, gradients, optimizer, config,
                                         planned_steps, global_step, clipped_norm);
            train_loss += loss;
            ++seen; ++report.examples_seen; ++report.optimizer_steps;
            last_norm = clipped_norm;
            max_norm = std::max(max_norm, raw_norm);
            std::ostringstream event;
            event << std::setprecision(12)
                  << "{\"event\":\"example_loss\",\"run_id\":\"" << report.run_id
                  << "\",\"code_version\":\"g3-sft-4\",\"config_version\":\"g3-sft-config-2\""
                  << ",\"dataset_version\":\"" << json_escape(example.dataset_version)
                  << "\",\"seed\":" << config.seed
                  << ",\"epoch\":" << epoch
                  << ",\"example_id\":\"" << json_escape(example.example_id)
                  << "\",\"group_id\":\"" << json_escape(example.group_id)
                  << "\",\"question_loss\":" << loss
                  << ",\"example_loss\":" << loss
                  << ",\"gradient_norm\":" << raw_norm
                  << ",\"clipped_gradient_norm\":" << clipped_norm
                  << ",\"learning_rate\":" << last_lr << "}";
            append_jsonl(config.metrics_jsonl, event.str());
        }
        train_loss /= static_cast<double>(std::max<std::size_t>(1U, seen));
        double validation_loss = 0.0;
        std::size_t validation_seen = 0U;
        for (const auto index : report.splits.validation) {
            double ignored_norm = 0.0;
            validation_loss += example_forward_backward(
                backend, dataset.examples[index], config, rng, nullptr,
                ignored_norm, false);
            ++validation_seen;
        }
        if (validation_seen == 0U)
            throw std::runtime_error("group split produced an empty validation set");
        validation_loss /= static_cast<double>(validation_seen);
        const bool overfit_signal = has_previous_metrics &&
            train_loss + config.overfit_min_delta < previous_training_loss &&
            validation_loss > previous_validation_loss + config.overfit_min_delta;
        if (overfit_signal) ++overfit_stale_epochs;
        else overfit_stale_epochs = 0U;
        const bool improved = !std::isfinite(best_validation_loss) ||
            validation_loss + config.early_stopping_min_delta < best_validation_loss;
        if (improved) {
            best_validation_loss = validation_loss;
            epochs_without_improvement = 0U;
            best_epoch = epoch;
            best_model_weights = capture_g3_model_weights(backend);
            has_best_model_weights = true;
        } else if (config.early_stopping_patience > 0U) {
            ++epochs_without_improvement;
        }
        const bool overfit_stop = config.overfit_patience > 0U &&
            overfit_stale_epochs >= config.overfit_patience;
        const bool should_stop = (config.early_stopping_patience > 0U &&
            epochs_without_improvement >= config.early_stopping_patience) || overfit_stop;
        if (overfit_stop) {
            stopped_by_overfit = true;
            report.overfit_stopped = true;
        }
        EpochMetrics metrics{epoch, train_loss, validation_loss, seen,
                             validation_seen, seen, last_norm, max_norm};
        report.epochs.push_back(metrics);
        std::ostringstream event;
        event << std::setprecision(12)
              << "{\"event\":\"epoch\",\"run_id\":\"" << report.run_id
              << "\",\"dataset_fingerprint\":\"" << report.dataset_fingerprint
              << "\",\"epoch\":" << epoch
              << ",\"training_loss\":" << train_loss
              << ",\"validation_loss\":" << validation_loss
              << ",\"training_examples\":" << seen
              << ",\"validation_examples\":" << validation_seen
              << ",\"optimizer_steps\":" << seen
              << ",\"learning_rate_last\":" << last_lr
              << ",\"code_version\":\"g3-sft-4\",\"config_version\":\"g3-sft-config-2\""
              << ",\"gradient_norm_last\":" << last_norm
              << ",\"gradient_norm_max\":" << max_norm
              << ",\"seed\":" << config.seed << "}";
        append_jsonl(config.metrics_jsonl, event.str());

        report.completed_epochs = epoch;
        if (!checkpoint_destination.empty()) {
            G3TrainingCheckpoint checkpoint;
            checkpoint.compatibility.code_version = "g3-sft-4";
            checkpoint.compatibility.dataset_fingerprint = dataset.fingerprint;
            checkpoint.compatibility.optimizer_id = "AdamW";
            checkpoint.compatibility.configuration_fingerprint = config_fingerprint;
            checkpoint.run_id = report.run_id;
            checkpoint.configuration_snapshot = config_snapshot;
            checkpoint.model_weights = capture_g3_model_weights(backend);
            checkpoint.optimizer_first_moment = optimizer.first;
            checkpoint.optimizer_second_moment = optimizer.second;
            checkpoint.optimizer_step = optimizer.step;
            checkpoint.scheduler_step = global_step;
            checkpoint.scheduler_learning_rate = std::max(last_lr, config.minimum_learning_rate);
            checkpoint.completed_epochs = epoch;
            checkpoint.sampler_order.reserve(sampler_order.size());
            for (const auto index : sampler_order)
                checkpoint.sampler_order.push_back(static_cast<std::uint64_t>(index));
            checkpoint.sampler_position = 0U;
            checkpoint.train_split = widen_indices(report.splits.train);
            checkpoint.validation_split = widen_indices(report.splits.validation);
            checkpoint.test_split = widen_indices(report.splits.test);
            checkpoint.cpp_rng_state = serialize_rng(rng);
            checkpoint.training_history = serialize_early_stopping_state(
                best_validation_loss, epochs_without_improvement, best_epoch, should_stop,
                overfit_stale_epochs, true, train_loss, validation_loss, overfit_stop);
            if (improved) {
                best_checkpoint = checkpoint;
                if (!best_checkpoint_destination.empty()) {
                    const auto best_saved = save_training_checkpoint_atomic(
                        best_checkpoint_destination, best_checkpoint);
                    if (!best_saved)
                        throw std::runtime_error("failed to persist G3 best-validation checkpoint");
                }
            }
            const auto saved = save_training_checkpoint_atomic(checkpoint_destination, checkpoint);
            if (!saved) throw std::runtime_error("failed to persist G3 epoch checkpoint");
        }
        previous_training_loss = train_loss;
        previous_validation_loss = validation_loss;
        has_previous_metrics = true;
        if (should_stop) {
            report.early_stopped = true;
            break;
        }
    }
    report.best_epoch = best_epoch;
    const bool training_finished = report.early_stopped || report.completed_epochs >= config.epochs;
    if (training_finished && has_best_model_weights) {
        const auto restored = restore_g3_model_weights(best_model_weights, backend);
        if (!restored)
            throw std::runtime_error("G3 best-validation model weights could not be restored");
    }
    return report;
}


double apply_reinforce_gradients(
    neural::G3Backend& backend,
    std::span<const rl::SequenceGradient> sequences,
    ReinforceOptimizerState& optimizer_state,
    const TrainingConfig& config) {
    if (sequences.empty() || config.bptt_steps == 0U ||
        !std::isfinite(config.learning_rate) || config.learning_rate <= 0.0 ||
        !std::isfinite(config.minimum_learning_rate) ||
        config.minimum_learning_rate <= 0.0 ||
        !std::isfinite(config.weight_decay) || config.weight_decay < 0.0) {
        throw std::invalid_argument("Invalid G3 REINFORCE optimizer input");
    }
    Gradients accumulated(backend.weights());
    const auto& weights = backend.weights();
    for (const auto& sequence : sequences) {
        if (sequence.context.empty() || sequence.context.size() > 16384U ||
            sequence.response.empty() ||
            sequence.response.size() > 4096U ||
            sequence.response.size() > std::numeric_limits<std::size_t>::max() / V ||
            sequence.logit_gradients.size() !=
                sequence.response.size() * V) {
            throw std::invalid_argument("Invalid G3 REINFORCE sequence gradient shape");
        }
        for (const auto token : sequence.context)
            if (token >= V) throw std::invalid_argument("Invalid token in G3 RL context");
        for (const auto token : sequence.response)
            if (token >= V || (token >= 256U && token != EOS))
                throw std::invalid_argument("Invalid token in G3 RL sampled response");

        std::vector<std::uint16_t> inputs = sequence.context;
        for (std::size_t i = 0; i + 1U < sequence.response.size(); ++i)
            inputs.push_back(sequence.response[i]);
        std::vector<float> h1(H1, 0.0F), h2(H2, 0.0F);
        const std::size_t gradient_start =
            bptt_context_window_start(sequence.context.size(), config.bptt_steps);
        for (std::size_t begin = 0; begin < inputs.size();) {
            const std::size_t segment_limit = begin < gradient_start
                ? gradient_start : inputs.size();
            const std::size_t end = begin +
                std::min(config.bptt_steps, segment_limit - begin);
            std::vector<StepTape> tape;
            tape.reserve(end - begin);
            for (std::size_t t = begin; t < end; ++t) {
                StepTape step;
                step.input_token = inputs[t];
                step.input_mask.assign(E, 1.0F);
                step.second_mask.assign(H1, 1.0F);
                const std::size_t response_index =
                    t >= sequence.context.size() - 1U
                        ? t - (sequence.context.size() - 1U)
                        : 0U;
                step.supervised = t >= sequence.context.size() - 1U &&
                                  response_index < sequence.response.size();
                step.target = step.supervised ? sequence.response[response_index] :
                    (t + 1U < sequence.context.size() ? sequence.context[t + 1U] : EOS);
                std::vector<float> embedded(E);
                const std::size_t embedding_offset =
                    static_cast<std::size_t>(step.input_token) * E;
                for (std::size_t i = 0; i < E; ++i)
                    embedded[i] = weights.embedding[embedding_offset + i];
                step.first = gru_forward(embedded, h1, weights.layer1_input,
                    weights.layer1_recurrent, weights.layer1_bias, H1);
                step.first_raw = step.first.output;
                normalize_forward(step.first_raw, weights.rms_scale,
                    backend.rms_epsilon(), step.normalized, step.inverse_rms);
                step.second = gru_forward(step.normalized, h2,
                    weights.layer2_input, weights.layer2_recurrent,
                    weights.layer2_bias, H2);
                step.logits = output_logits(weights, step.second.output);
                h1 = step.first.output;
                h2 = step.second.output;
                tape.push_back(std::move(step));
            }

            if (end <= gradient_start) {
                begin = end;
                continue;
            }
            std::vector<float> dh1_future(H1, 0.0F), dh2_future(H2, 0.0F);
            for (std::size_t reverse = tape.size(); reverse-- > 0U;) {
                const auto& step = tape[reverse];
                const std::size_t absolute_t = begin + reverse;
                std::vector<float> dh2(H2, 0.0F);
                if (step.supervised) {
                    const std::size_t response_index =
                        absolute_t - (sequence.context.size() - 1U);
                    const std::size_t gradient_offset = response_index * V;
                    std::vector<float> projected;
                    (void)output_logits(weights, step.second.output, &projected);
                    std::vector<float> dprojected(E, 0.0F);
                    for (std::size_t token = 0; token < V; ++token) {
                        const float dl = sequence.logit_gradients[gradient_offset + token];
                        accumulated.w.output_bias[token] += dl;
                        for (std::size_t dim = 0; dim < E; ++dim) {
                            accumulated.w.embedding[token * E + dim] +=
                                dl * projected[dim];
                            dprojected[dim] +=
                                dl * weights.embedding[token * E + dim];
                        }
                    }
                    for (std::size_t row = 0; row < E; ++row) {
                        accumulated.w.projection_bias[row] += dprojected[row];
                        for (std::size_t col = 0; col < H2; ++col) {
                            accumulated.w.projection[row * H2 + col] +=
                                dprojected[row] * step.second.output[col];
                            dh2[col] += weights.projection[row * H2 + col] *
                                        dprojected[row];
                        }
                    }
                }
                for (std::size_t i = 0; i < H2; ++i)
                    dh2[i] += dh2_future[i];
                std::vector<float> dnorm, dprev2;
                gru_backward(step.second, H2, weights.layer2_input,
                    weights.layer2_recurrent, accumulated.w.layer2_input,
                    accumulated.w.layer2_recurrent, accumulated.w.layer2_bias,
                    dh2, dnorm, dprev2);
                std::vector<float> dfirst, dscale(H1, 0.0F);
                normalize_backward(step.first_raw, weights.rms_scale,
                    step.inverse_rms, dnorm, dfirst, dscale);
                for (std::size_t i = 0; i < H1; ++i) {
                    dfirst[i] += dh1_future[i];
                    accumulated.w.rms_scale[i] += dscale[i];
                }
                std::vector<float> dembedded, dprev1;
                gru_backward(step.first, H1, weights.layer1_input,
                    weights.layer1_recurrent, accumulated.w.layer1_input,
                    accumulated.w.layer1_recurrent, accumulated.w.layer1_bias,
                    dfirst, dembedded, dprev1);
                const std::size_t emb_offset =
                    static_cast<std::size_t>(step.input_token) * E;
                for (std::size_t i = 0; i < E; ++i)
                    accumulated.w.embedding[emb_offset + i] += dembedded[i];
                dh1_future = std::move(dprev1);
                dh2_future = std::move(dprev2);
            }
            begin = end;
        }
    }
    AdamState state{optimizer_state.first_moment,
                    optimizer_state.second_moment, optimizer_state.step};
    TrainingConfig optimizer_config = config;
    optimizer_config.warmup_fraction = 0.0;
    optimizer_config.minimum_learning_rate = config.learning_rate;
    double clipped_norm = 0.0;
    (void)adamw_update(backend, accumulated, state, optimizer_config, 1U, 1U,
                       clipped_norm);
    optimizer_state.first_moment = std::move(state.first);
    optimizer_state.second_moment = std::move(state.second);
    optimizer_state.step = state.step;
    return clipped_norm;
}

} // namespace morok::g3::training
