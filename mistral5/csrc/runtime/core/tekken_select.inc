namespace {
struct CodeRange {
    uint32_t first,last;
};
#include "tekken_unicode.inc"

template<size_t N>
bool in_ranges(uint32_t cp,const CodeRange (&ranges)[N]) {
    auto it=std::lower_bound(ranges,ranges+N,cp,
        [](const CodeRange& r,uint32_t ch){return r.last<ch;});
    return it!=ranges+N && it->first<=cp;
}
enum Script { Controls, Kana, Han, Symbols, Other, Digits, Spaces, Operators,
              Lead, Bare, Code, Fragment };
bool ascii_digit(char c) {return c>='0' && c<='9';}
bool ascii_word(char c) {
    return ascii_digit(c) || (c>='A' && c<='Z') || (c>='a' && c<='z');
}
Script token_script(std::string_view text) {
    require(!text.empty(),"empty tokenizer entry");
    if (std::all_of(text.begin(),text.end(),[](char c){return uint8_t(c)<128;})) {
        const auto ws=[](char c){return in_ranges(uint8_t(c),space);};
        if (std::all_of(text.begin(),text.end(),ascii_digit)) return Digits;
        if (std::all_of(text.begin(),text.end(),ws)) return Spaces;
        if (std::none_of(text.begin(),text.end(),ascii_word)) return Operators;
        return ws(text.front())?Lead:ascii_word(text.front())?Bare:Code;
    }
    bool ideograph=false, only_symbols=true;
    // The strict JSON reader has already validated this UTF-8 string.
    for (size_t i=0;i<text.size();) {
        uint32_t cp=uint8_t(text[i++]);
        if (cp>=0x80) {
            int tail=cp<0xe0?1:cp<0xf0?2:3;
            cp&=0x7fu>>(tail+1);
            while (tail-->0) cp=(cp<<6)|(uint8_t(text.at(i++))&63u);
        }
        if (in_ranges(cp,kana)) return Kana;
        ideograph|=in_ranges(cp,han);
        if (only_symbols && !in_ranges(cp,space)) {
            only_symbols=in_ranges(cp,symbol);
        }
    }
    return ideograph ? Han : only_symbols ? Symbols : Other;
}

bool unpack_b64(std::string_view src,std::string& raw) {
    if (src.empty() || src.size()%4 || src.size()>5464) return false;
    unsigned acc=0;
    int bits=0;
    const size_t pad=(src.back()=='=')+(src[src.size()-2]=='=');
    if (pad && src.back()!='=') return false;
    raw.clear();
    raw.reserve(src.size()/4*3-pad);
    for (size_t i=0;i<src.size()-pad;++i) {
        unsigned char c=src[i];
        unsigned value;
        if (c>='A' && c<='Z') value=c-'A';
        else if (c>='a' && c<='z') value=c-'a'+26;
        else if (c>='0' && c<='9') value=c-'0'+52;
        else if (c=='+') value=62;
        else if (c=='/') value=63;
        else return false;
        acc=(acc<<6)|value;
        bits+=6;
        if (bits>=8) {
            bits-=8;
            raw.push_back(char((acc>>bits)&255));
        }
    }
    return bits==int(pad*2) && (acc&((1u<<bits)-1))==0;
}

// Stream the tokenizer so the merge pass can reuse the decoded byte strings.
struct TekkenRanks final : nlohmann::json_sax<Json> {
    enum Field : unsigned { OtherField=0, Config=1, Vocab=2, Version=4, Size=8, Controls=16,
                            Rank=32, Text=64, Bytes=128 };
    static constexpr int controls=1000;
    Field pending=OtherField;
    unsigned seen=0;
    int depth=0, next=0;
    bool in_config=false,in_vocab=false;
    std::vector<Script> groups=std::vector<Script>(vocabulary,Script::Controls);
    std::vector<std::string> raw=std::vector<std::string>(vocabulary);
    std::string literal;
    Script category=Fragment;

    bool field(Field value) {
        if (seen&value) return false;
        pending=value;
        seen|=value;
        return true;
    }
    bool consume() {pending=OtherField;return true;}
    bool ignored() const {
        return pending==OtherField && depth>0 && !(in_vocab && depth==2);
    }
    bool key(string_t& name) override {
        if (depth==1) {
            if (name=="config") return field(Config);
            if (name=="vocab") return field(Vocab);
        } else if (depth==2 && in_config) {
            if (name=="version") return field(Version);
            if (name=="num_vocab_tokens") return field(Size);
            if (name=="default_num_special_tokens") return field(Controls);
        } else if (depth==3 && in_vocab) {
            if (name=="rank") return field(Rank);
            if (name=="token_str") return field(Text);
            if (name=="token_bytes") return field(Bytes);
        }
        return consume();
    }
    bool start_object(size_t) override {
        if (depth==1 && pending==Config) in_config=true;
        else if (depth==2 && in_vocab) {
            if (next>=vocabulary-controls) return false;
            seen&=~unsigned(Rank|Text|Bytes);
            category=Fragment;
            literal.clear();
        } else if (depth && !ignored()) return false;
        return ++depth<=32 && consume();
    }
    bool end_object() override {
        if (depth==3 && in_vocab) {
            if ((seen&(Rank|Text|Bytes))!=(Rank|Text|Bytes)) return false;
            const int id=controls+next++;
            if (raw[id].empty() || raw[id].size()>4096) return false;
            if (category!=Fragment && raw[id]!=literal) return false;
            if (id<controls+256 && (raw[id].size()!=1 || uint8_t(raw[id][0])!=id-controls))
                return false;
            groups[id]=category;
        } else if (depth==2 && in_config) in_config=false;
        return --depth>=0;
    }
    bool start_array(size_t) override {
        if (depth==1 && pending==Vocab) in_vocab=true;
        else if (!ignored()) return false;
        return ++depth<=32 && consume();
    }
    bool end_array() override {
        if (depth==2 && in_vocab) in_vocab=false;
        return --depth>=0;
    }
    bool number_unsigned(number_unsigned_t n) override {
        if (pending==Rank) return n==unsigned(next) && consume();
        if (pending==Size) return n==vocabulary && consume();
        if (pending==Controls) return n==controls && consume();
        return ignored();
    }
    bool string(string_t& text) override {
        if (pending==Text) {
            literal=text;
            category=token_script(text);
            return consume();
        }
        if (pending==Bytes) return unpack_b64(text,raw[controls+next]) && consume();
        if (pending==Version) return text=="v15" && consume();
        return ignored();
    }
    bool null() override {return pending==Text ? consume() : ignored();}
    bool boolean(bool) override {return ignored();}
    bool number_integer(number_integer_t) override {return ignored();}
    bool number_float(number_float_t,const string_t&) override {return ignored();}
    bool binary(binary_t&) override {return ignored();}
    bool parse_error(size_t,const std::string&,const nlohmann::detail::exception&) override {
        return false;
    }
    bool complete() const {
        constexpr unsigned schema=Config|Vocab|Version|Size|Controls;
        return !depth && (seen&schema)==schema && next==vocabulary-controls;
    }
};
using Values=std::vector<double>;
struct Frequency {
    Values desc=Values(vocab,1),code=Values(vocab),kana=Values(vocab);
    explicit Frequency(const TekkenRanks& ranks) {
        constexpr int first=TekkenRanks::controls;
        std::unordered_map<std::string_view,int> id;
        id.reserve(vocab-first);
        std::vector<std::pair<int,int>> children(vocab);
        std::vector<int> cuts;
        for (int i=first;i<vocab;++i) {
            code[i]=ranks.groups[i]==Code;
            kana[i]=ranks.groups[i]==Kana;
            const std::string_view bytes=ranks.raw[i];
            if (i>=first+256) {
                cuts.resize(bytes.size()+1);
                std::iota(cuts.begin(),cuts.end(),0);
                // Stop one merge early. Tie order is the first adjacent pair.
                while (cuts.size()>3) {
                    int best=vocab;
                    size_t edge=0;
                    for (size_t k=1;k+1<cuts.size();++k) {
                        auto span=bytes.substr(cuts[k-1],cuts[k+1]-cuts[k-1]);
                        auto at=id.find(span);
                        if (at!=id.end() && at->second<best) {best=at->second;edge=k;}
                    }
                    if (!edge) throw std::runtime_error("missing Tekken submerge");
                    cuts.erase(cuts.begin()+edge);
                }
                if (cuts.size()!=3) throw std::runtime_error("invalid Tekken byte merge");
                children[i]={id.at(bytes.substr(0,cuts[1])),id.at(bytes.substr(cuts[1]))};
            }
            if (!id.emplace(bytes,i).second) throw std::runtime_error("duplicate Tekken entry");
        }
        for (int i=vocab-1;i>=first+256;--i) {
            auto [left,right]=children[i];
            for (int child:{left,right}) {
                desc[child]+=desc[i];
                code[child]+=code[i];
                kana[child]+=kana[i];
            }
        }
    }
};

float source_value(const uint8_t* row,int k) {
    uint16_t raw;
    std::memcpy(&raw,row+2*k,sizeof(raw));
    return std::bit_cast<float>(uint32_t(raw)<<16);
}
using Axis=std::array<double,width>;
void add_vector(Axis& dst,const uint8_t* row) {
    for (int k=0;k<width;++k) dst[k]+=source_value(row,k);
}
Values project_centroid(const Checkpoint& ck,const TekkenRanks& ranks,bool script) {
    constexpr int begin=2048;
    const auto& tensor=ck.tensors.at(script?"tok_embeddings.weight":"output.weight");
    require(tensor.type==DType::BF16 && tensor.shape==std::vector<size_t>{vocab,width} &&
            tensor.data && tensor.bytes==size_t(vocab)*width*2,"incorrect draft selection tensor");
    Axis total{},early{},phonetic{},ideographic{};
    int nk=0,nh=0;
    for (int i=0;i<vocab;++i) {
        const uint8_t* row=tensor.data+size_t(i)*width*2;
        if (i>=begin) {
            add_vector(total,row);
            if (i<shortlist) add_vector(early,row);
        }
        if (script && ranks.groups[i]==Kana) {++nk;add_vector(phonetic,row);}
        if (script && ranks.groups[i]==Han) {++nh;add_vector(ideographic,row);}
    }
    Axis axis{};
    for (int k=0;k<width;++k)
        axis[k]=early[k]/(shortlist-begin)-total[k]/(vocab-begin);
    if (script) {
        require(nk>0 && nh>0,"missing script class");
        double dot=0.,square=0.;
        for (int k=0;k<width;++k) {
            phonetic[k]=phonetic[k]/nk-ideographic[k]/nh;
            dot+=phonetic[k]*axis[k];
            square+=axis[k]*axis[k];
        }
        require(square>0 && std::isfinite(square),"invalid embedding contrast");
        for (int k=0;k<width;++k) axis[k]=phonetic[k]-axis[k]*(dot/square);
    }
    Values score(vocab);
    for (int i=0;i<vocab;++i) {
        const uint8_t* row=tensor.data+size_t(i)*width*2;
        double partial[8]{};
        for (int k=0;k<width;k+=8)
            for (int j=0;j<8;++j) partial[j]+=source_value(row,k+j)*axis[k+j];
        for (double value:partial) score[i]+=value;
        if (!std::isfinite(score[i])) throw std::runtime_error("nonfinite draft contrast");
    }
    return score;
}

struct ScoreWeight { int coefficient; const Values& feature; };
// Doubled midranks are exact integers and assign equal cost to tied values.
void select_ranked(Script type,int count,const std::vector<Script>& categories,
                   std::vector<uint8_t>& selected,std::vector<int>& cost,
                   std::initializer_list<ScoreWeight> terms) {
    std::vector<int> pool;
    for (int i=draft_common;i<vocab;++i)
        if (!selected[i] && categories[i]==type) pool.push_back(i);
    require(count>0 && size_t(count)<=pool.size(),"undersized Tekken category");
    for (const auto& term:terms) {
        const auto& value=term.feature;
        std::sort(pool.begin(),pool.end(),[&](int a,int b){return value[a]>value[b];});
        for (size_t i=0;i<pool.size();) {
            size_t j=i+1;
            while (j<pool.size() && value[pool[i]]==value[pool[j]]) ++j;
            const int increment=term.coefficient*int(i+j+1);
            for (;i<j;++i) cost[pool[i]]+=increment;
        }
    }
    std::sort(pool.begin(),pool.end(),[&](int a,int b) {
        return cost[a]<cost[b] || (cost[a]==cost[b] && a<b);
    });
    for (int i=0;i<count;++i) selected[pool[i]]=1;
}
} // namespace

void load_model_shortlist(const std::filesystem::path& root,const Checkpoint& ck,
                          int32_t* ids,DraftLookup* inverse) {
    static_assert(vocab==vocabulary && draft_common==4096 && shortlist==32768 && width%8==0);
    require(ids && inverse,"missing draft map storage");
    TekkenRanks ranks;
    {
        auto doc=read_text(root/"tekken.json");
        require(Json::sax_parse(doc.begin(),doc.end(),&ranks) && ranks.complete(),
                "incomplete, duplicate or invalid Tekken data");
    }
    Frequency frequency(ranks);
    auto common=project_centroid(ck,ranks,false);
    auto japanese=project_centroid(ck,ranks,true);
    Values rank(vocab);
    std::vector<uint8_t> selected(vocab);
    std::vector<int> cost(vocab);
    for (int i=0;i<vocab;++i) {
        rank[i]=-i;
        const auto type=ranks.groups[i];
        selected[i]=i<draft_common || type==Kana || type==Digits || type==Spaces;
    }
    auto take=[&](Script type,int count,std::initializer_list<ScoreWeight> terms) {
        select_ranked(type,count,ranks.groups,selected,cost,terms);
    };
    take(Han,4096,{{2,japanese},{2,frequency.desc},{2,rank},{1,frequency.kana},{1,common}});
    take(Symbols,512,{{3,common},{2,japanese},{2,rank}});
    take(Operators,1536,{{4,common},{2,rank},{1,frequency.code}});
    take(Code,2048,{{4,common},{2,rank},{1,frequency.desc}});
    take(Other,768,{{4,common},{2,rank},{1,frequency.desc}});
    take(Fragment,256,{{1,rank}});
    int remaining=shortlist-std::accumulate(selected.begin(),selected.end(),0);
    int lead=remaining*3/5;
    take(Lead,lead,{{4,common},{2,rank},{1,frequency.desc}});
    take(Bare,remaining-lead,{{4,common},{2,rank},{1,frequency.code}});
    for (int i=0;i<draft_common;++i) ids[i]=i;
    int count=draft_common;
    for (int j=0;j<draft_groups;++j) {
        DraftLookup block{0,count};
        for (int bit=0;bit<32;++bit) {
            const int id=draft_common+32*j+bit;
            if (selected[id]) {
                if (count>=shortlist) throw std::runtime_error("overflowing draft map");
                block.mask|=1u<<bit;
                ids[count++]=id;
            }
        }
        inverse[j]=block;
    }
    require(count==shortlist,"incomplete draft map");
}
