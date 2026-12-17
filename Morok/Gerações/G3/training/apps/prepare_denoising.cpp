#include "morok/g3/training/denoising.hpp"
#include <iostream>
#include <stdexcept>
int main(int argc,char** argv) {
    if(argc<3||argc>6){std::cerr<<"Uso: morok-g3-prepare-denoising <corpus.txt> <dataset.jsonl> [variantes] [seed] [taxa-ruido-0.05-0.50]\n";return 2;}
    try {
        morok::g3::training::DenoisingConfig c;
        if(argc>=4)c.variants_per_sentence=static_cast<std::size_t>(std::stoull(argv[3]));
        if(argc>=5)c.seed=std::stoull(argv[4]);
        if(argc>=6)c.corruption_rate=std::stod(argv[5]);
        const auto r=morok::g3::training::prepare_denoising_dataset(argv[1],argv[2],c);
        std::cout<<"{\"sentences_read\":"<<r.sentences_read<<",\"sentences_accepted\":"<<r.sentences_accepted
                 <<",\"duplicate_sentences\":"<<r.duplicate_sentences<<",\"examples_written\":"<<r.examples_written<<"}\n";
        return 0;
    } catch(const std::exception& e){std::cerr<<"Falha ao preparar dataset de denoising: "<<e.what()<<'\n';return 1;}
}
