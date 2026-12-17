#include "morok/g3/training/denoising.hpp"
#include "morok/g3/training/dataset.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <set>
#include <random>
int main() {
    using namespace morok::g3::training;
    const auto base=std::filesystem::temp_directory_path();
    const auto corpus=base/"morok-g3-denoising-source.txt";
    const auto output=base/"morok-g3-denoising-output.jsonl";
    {std::ofstream out(corpus,std::ios::binary|std::ios::trunc);
     out<<"O português possui palavras com acentos e cedilha. A rede aprende relações entre caracteres e palavras!\n"
          "Esta frase contém informação suficiente para ser reconstruída.\n"
          "O português possui palavras com acentos e cedilha.\n";}
    std::filesystem::remove(output);
    DenoisingConfig c;c.variants_per_sentence=3;c.corruption_rate=0.30;c.seed=12345;
    const auto report=prepare_denoising_dataset(corpus,output,c);
    assert(report.sentences_read==4&&report.sentences_accepted==3&&report.duplicate_sentences==1);
    assert(report.examples_written==9);
    const auto data=load_jsonl(output);assert(data.examples.size()==9);
    std::set<std::string> groups;
    for(const auto& e:data.examples){
        assert(e.category=="denoising"&&e.language=="pt-BR");
        assert(e.dataset_version=="g3-denoising-v1"&&e.question!=e.answer);
        groups.insert(e.group_id);
    }
    assert(groups.size()==3);
    std::mt19937_64 rng_a(77U),rng_b(77U);
    const auto corrupted_a=corrupt_text(data.examples.front().answer,0.25,rng_a);
    const auto corrupted_b=corrupt_text(data.examples.front().answer,0.25,rng_b);
    assert(corrupted_a==corrupted_b&&corrupted_a!=data.examples.front().answer);
    const std::string long_clean =
        "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"
        "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz";
    std::mt19937_64 rate_rng(991U);
    const auto rate_corrupted = corrupt_text(long_clean, 0.25, rate_rng);
    assert(rate_corrupted.size() == long_clean.size());
    std::size_t changed = 0U;
    for (std::size_t i = 0; i < long_clean.size(); ++i)
        if (long_clean[i] != rate_corrupted[i]) ++changed;
    const double observed_rate = static_cast<double>(changed) /
                                 static_cast<double>(long_clean.size());
    assert(observed_rate >= 0.20 && observed_rate <= 0.30);
    const auto splits=split_by_group_id(data,SplitConfig{0.60,0.20,0.20,19});
    std::set<std::string> train,valid,test;
    for(auto i:splits.train)train.insert(data.examples[i].group_id);
    for(auto i:splits.validation)valid.insert(data.examples[i].group_id);
    for(auto i:splits.test)test.insert(data.examples[i].group_id);
    for(const auto& g:train){assert(!valid.contains(g));assert(!test.contains(g));}
    for(const auto& g:valid)assert(!test.contains(g));
    std::filesystem::remove(corpus);std::filesystem::remove(output);
}
