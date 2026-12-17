#include "morok/g3/training/acceptance.hpp"
#include "morok/g3/training/evaluation.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc < 5 || argc > 7) {
        std::cerr << "Uso: morok-g3-accept <phase1|phase2|phase3> "
                     "<acceptance.jsonl> <modelo-candidato.morok> "
                     "<relatorio.jsonl> [modelo-base.morok] [review.tsv]\n";
        return 2;
    }
    try {
        const std::string phase_arg(argv[1]);
        morok::g3::training::PracticalPhase phase;
        if (phase_arg == "phase1") phase = morok::g3::training::PracticalPhase::denoising;
        else if (phase_arg == "phase2") phase = morok::g3::training::PracticalPhase::conversation;
        else if (phase_arg == "phase3") phase = morok::g3::training::PracticalPhase::refinement;
        else throw std::invalid_argument("fase deve ser phase1, phase2 ou phase3");

        const auto dataset = morok::g3::training::load_jsonl(argv[2]);
        morok::g3::neural::G3Backend candidate;
        if (!morok::g3::training::load_fp32_model_weights(argv[3], candidate))
            throw std::runtime_error("candidate FP32 G3 model artifact is invalid");
        morok::g3::neural::G3Backend baseline;
        const morok::g3::neural::G3Backend* baseline_ptr = nullptr;
        if (phase == morok::g3::training::PracticalPhase::refinement) {
            if (argc < 6)
                throw std::invalid_argument("phase3 requires the approved phase-2 baseline model");
            if (!morok::g3::training::load_fp32_model_weights(argv[5], baseline))
                throw std::runtime_error("approved phase-2 baseline artifact is invalid");
            baseline_ptr = &baseline;
        } else if (argc > 6) {
            throw std::invalid_argument("phase1/phase2 accept at most one review manifest");
        }

        auto report = morok::g3::training::evaluate_practical(
            candidate, dataset, phase, baseline_ptr);
        const int review_index = phase == morok::g3::training::PracticalPhase::refinement ? 6 : 5;
        if (argc > review_index)
            morok::g3::training::apply_human_review_manifest(report, argv[review_index]);
        morok::g3::training::write_practical_acceptance_report(argv[4], report);
        std::cout << "Fase: " << report.phase << '\n'
                  << "Casos: " << report.evaluated_cases << '/' << report.expected_cases << '\n'
                  << "Aprovacao automatica: " << (report.automatic_pass ? "sim" : "nao") << '\n'
                  << "Revisao humana: " << (report.human_review_complete
                      ? (report.human_review_pass ? "aprovada" : "reprovada") : "pendente") << '\n'
                  << "Aprovado para proxima fase: " << (report.approved ? "sim" : "nao") << '\n'
                  << "Motivo: " << report.approval_reason << '\n';
        return report.approved ? 0 : 3;
    } catch (const std::exception& error) {
        std::cerr << "Falha na avaliacao pratica G3: " << error.what() << '\n';
        return 1;
    }
}
