#include "morok/g3/training/denoising.hpp"
#include "morok/g3/training/dataset.hpp"
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
namespace morok::g3::training {
namespace {
std::uint64_t stable_hash(std::string_view s) noexcept {
    std::uint64_t h=14695981039346656037ULL;
    for (const unsigned char c:s) { h^=c; h*=1099511628211ULL; }
    return h;
}
std::string hex_hash(std::string_view s) {
    std::ostringstream o; o<<std::hex<<std::setfill('0')<<std::setw(16)<<stable_hash(s); return o.str();
}
std::string escape(std::string_view s) {
    std::string o; o.reserve(s.size()+8);
    for (const unsigned char c:s) switch(c) {
        case '"':o+="\\\"";break; case '\\':o+="\\\\";break;
        case '\b':o+="\\b";break; case '\f':o+="\\f";break;
        case '\n':o+="\\n";break; case '\r':o+="\\r";break; case '\t':o+="\\t";break;
        default:
            if(c<0x20U){constexpr char d[]="0123456789abcdef";o+="\\u00";o.push_back(d[c>>4U]);o.push_back(d[c&15U]);}
            else o.push_back(static_cast<char>(c));
    }
    return o;
}
std::string trim(std::string s) {
    auto t=icu::UnicodeString::fromUTF8(s); int32_t a=0,b=t.length();
    while(a<b){const auto cp=t.char32At(a);if(!u_isUWhiteSpace(cp))break;a+=U16_LENGTH(cp);}
    while(b>a){const auto p=t.moveIndex32(b,-1);if(!u_isUWhiteSpace(t.char32At(p)))break;b=p;}
    std::string r;t.tempSubStringBetween(a,b).toUTF8String(r);return r;
}
std::vector<std::string> split(std::string_view s) {
    auto t=icu::UnicodeString::fromUTF8(std::string(s));
    std::vector<std::string> out;int32_t start=0;
    for(int32_t i=0;i<t.length();){const auto cp=t.char32At(i);i+=U16_LENGTH(cp);
        if(cp=='.'||cp=='!'||cp=='?'||cp==0x2026){std::string v;t.tempSubStringBetween(start,i).toUTF8String(v);v=trim(std::move(v));if(!v.empty())out.push_back(std::move(v));start=i;}}
    if(start<t.length()){std::string v;t.tempSubStringBetween(start,t.length()).toUTF8String(v);v=trim(std::move(v));if(!v.empty())out.push_back(std::move(v));}
    return out;
}
char nearby(char c,std::mt19937_64& rng) {
    constexpr std::array<std::string_view,3> rows{"qwertyuiop","asdfghjkl","zxcvbnm"};
    const bool upper=c>='A'&&c<='Z';const char l=upper?static_cast<char>(c-'A'+'a'):c;
    for(const auto row:rows){const auto p=row.find(l);if(p==std::string_view::npos)continue;
        std::array<char,2> v{};std::size_t n=0;if(p>0)v[n++]=row[p-1];if(p+1<row.size())v[n++]=row[p+1];
        if(n==0)break;std::uniform_int_distribution<std::size_t>d(0,n-1);char r=v[d(rng)];
        return upper?static_cast<char>(r-'a'+'A'):r;}
    return c;
}
char ascii_base(UChar32 cp) {
    const auto lower = u_tolower(cp);
    switch (lower) {
        case 0x00e0: case 0x00e1: case 0x00e2: case 0x00e3: case 0x00e4:
        case 0x00e5: return 'a';
        case 0x00e8: case 0x00e9: case 0x00ea: case 0x00eb: return 'e';
        case 0x00ec: case 0x00ed: case 0x00ee: case 0x00ef: return 'i';
        case 0x00f2: case 0x00f3: case 0x00f4: case 0x00f5: case 0x00f6:
        case 0x00f8: return 'o';
        case 0x00f9: case 0x00fa: case 0x00fb: case 0x00fc: return 'u';
        case 0x00e7: return 'c';
        case 0x00f1: return 'n';
        case 0x00fd: case 0x00ff: return 'y';
        default:
            if (lower >= 'a' && lower <= 'z') return static_cast<char>(lower);
            return 'e';
    }
}

std::string corrupt(const std::string& clean,double rate,std::mt19937_64& rng) {
    auto text = icu::UnicodeString::fromUTF8(clean);
    std::vector<UChar32> characters;
    characters.reserve(static_cast<std::size_t>(text.countChar32()));
    std::vector<std::size_t> letters;
    for (int32_t i = 0; i < text.length();) {
        const auto cp = text.char32At(i);
        i += U16_LENGTH(cp);
        if (u_isalpha(cp)) letters.push_back(characters.size());
        characters.push_back(cp);
    }
    if (characters.size() < 4U || letters.empty()) return clean;

    const auto requested = std::max<std::size_t>(1U,
        static_cast<std::size_t>(std::llround(rate * static_cast<double>(characters.size()))));
    const auto edits = std::min(requested, letters.size());
    std::shuffle(letters.begin(), letters.end(), rng);
    for (std::size_t i = 0; i < edits; ++i) {
        const auto index = letters[i];
        const auto original = characters[index];
        char base = ascii_base(original);
        if (u_isupper(original)) base = static_cast<char>(base - 'a' + 'A');
        char changed = nearby(base, rng);
        if (changed == base) changed = base == 'a' ? 's' : 'a';
        characters[index] = static_cast<UChar32>(changed);
    }

    icu::UnicodeString result;
    for (const auto cp : characters) result.append(cp);
    std::string output;
    result.toUTF8String(output);
    return output.empty() ? clean : output;
}
void write(std::ofstream& out,const std::string& id,const std::string& group,
           const std::string& noisy,const std::string& clean,const std::string& source) {
    out<<"{\"example_id\":\""<<escape(id)<<"\",\"group_id\":\""<<escape(group)
       <<"\",\"category\":\"denoising\",\"question\":\""<<escape(noisy)
       <<"\",\"answer\":\""<<escape(clean)<<"\",\"source\":\""<<escape(source)
       <<"\",\"language\":\"pt-BR\",\"dataset_version\":\"g3-denoising-v1\"}\n";
    if(!out)throw std::runtime_error("failed while writing denoising JSONL");
}
}
std::string corrupt_text(const std::string& clean, double rate, std::mt19937_64& rng) {
    if (!std::isfinite(rate) || rate < 0.05 || rate > 0.50)
        throw std::invalid_argument("corruption rate must be between 0.05 and 0.50");
    return corrupt(clean, rate, rng);
}

DenoisingReport prepare_denoising_dataset(const std::filesystem::path& corpus,
 const std::filesystem::path& output,const DenoisingConfig& cfg) {
    if(corpus.empty()||output.empty()||corpus.lexically_normal()==output.lexically_normal()||
       cfg.variants_per_sentence==0||cfg.variants_per_sentence>32||
       !std::isfinite(cfg.corruption_rate)||cfg.corruption_rate<0.05||cfg.corruption_rate>0.50||
       cfg.maximum_sentence_bytes<8||cfg.maximum_sentence_bytes>16384)
        throw std::invalid_argument("invalid G3 denoising dataset configuration");
    std::ifstream in(corpus,std::ios::binary);if(!in)throw std::runtime_error("cannot open denoising corpus");
    if(std::filesystem::exists(output)&&std::filesystem::equivalent(corpus,output))
        throw std::invalid_argument("denoising output cannot overwrite source corpus");
    if(!output.parent_path().empty())std::filesystem::create_directories(output.parent_path());
    std::ofstream out(output,std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("cannot create denoising JSONL");
    DenoisingReport report;std::unordered_set<std::string> seen;std::mt19937_64 rng(cfg.seed);
    std::string line;
    while(std::getline(in,line))for(const auto& sentence:split(line)){
        ++report.sentences_read;
        if(sentence.size()<8||sentence.size()>cfg.maximum_sentence_bytes)continue;
        const auto group=hex_hash(sentence);
        if(!seen.insert(group).second){++report.duplicate_sentences;continue;}
        ++report.sentences_accepted;
        for(std::size_t i=0;i<cfg.variants_per_sentence;++i){
            auto noisy=corrupt(sentence,cfg.corruption_rate,rng);if(noisy==sentence)continue;
            write(out,group+"-"+std::to_string(i),group,noisy,sentence,corpus.filename().string());
            ++report.examples_written;
        }
    }
    if(!in.eof())throw std::runtime_error("failed reading denoising corpus");
    out.flush();if(!out)throw std::runtime_error("failed flushing denoising JSONL");
    if(report.examples_written==0)throw std::runtime_error("denoising corpus produced no usable examples");
    const auto verified=load_jsonl(output);
    if(verified.examples.size()!=report.examples_written)throw std::runtime_error("denoising JSONL verification count mismatch");
    return report;
}
} // namespace morok::g3::training
