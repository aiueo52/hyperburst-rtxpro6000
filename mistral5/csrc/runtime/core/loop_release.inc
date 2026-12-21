// Shares the checkpoint parser, including duplicate-key and payload coverage checks.
LoopRelease::LoopRelease(const Path& dir,int tail) {
    require(tail>=1 && tail<=int(pattern.size()),"loop tail out of range");
    const auto manifest=strict(read_text(dir/"manifest.json"));
    require(manifest.at("format")=="hyperburst-mistral5-loop-v1" &&
            manifest.at("model")=="NemoChonk-Nano-95B-A7B-Preview" &&
            natural(manifest.at("loop_tail"))==size_t(tail),"incompatible loop manifest");
    const size_t r=natural(manifest.at("rank"));
    require(r>=1 && r<=256,"loop rank must be 1..256");
    Mapping file(dir/"loop_bridge.safetensors");
    require(file.bytes().size()<=32*MiB && manifest.at("sha256")==g4_hash(file.bytes()),
            "loop tensor size or digest mismatch");
    std::unordered_map<std::string,Tensor> table;
    parse_safetensors(file.bytes(),0,table);
    using Shape=std::vector<size_t>;
    auto take=[&](const char* key,const Shape& shape,DType type,bool mixed=false) {
        auto it=table.find(key);
        require(it!=table.end() && it->second.shape==shape &&
                (it->second.type==type || (mixed && it->second.type==DType::BF16)),
                std::string("invalid loop tensor ")+key);
        auto t=it->second;
        table.erase(it);
        return t;
    };
    auto matrix=[&](const char* key,Shape shape) {
        auto t=take(key,shape,DType::BF16);
        std::vector<uint16_t> v(t.bytes/2);
        std::memcpy(v.data(),t.data,t.bytes);
        for (auto x:v) require((x&0x7f80)!=0x7f80,"nonfinite BF16 loop tensor");
        return v;
    };
    auto floats=[&](const char* key,Shape shape,bool mixed) {
        auto t=take(key,shape,DType::F32,mixed);
        std::vector<float> v(t.bytes/(t.type==DType::F32?4:2));
        if (t.type==DType::F32) std::memcpy(v.data(),t.data,t.bytes);
        else for (size_t i=0;i<v.size();++i) {
            uint16_t x;
            std::memcpy(&x,t.data+i*2,2);
            v[i]=std::bit_cast<float>(uint32_t(x)<<16);
        }
        for (auto x:v) require(std::isfinite(x),"nonfinite loop tensor");
        return v;
    };
    constexpr size_t channels=streams*width;
    norm=matrix("w_norm",{streams,width});
    a=matrix("A",{channels,r});
    b=matrix("B",{r,channels});
    gate=floats("gate",{streams,width},true);
    if (std::any_of(gate.begin(),gate.end(),[](float x){return x!=0;})) rank=int(r);
    if (table.contains("step_scale")) {
        scale=floats("step_scale",{size_t(tail),streams},true);
        if (std::all_of(scale.begin(),scale.end(),[](float x){return x==1;})) scale.clear();
    }
    if (table.contains("router_bias_delta")) {
        size_t count=std::count(pattern.end()-tail,pattern.end(),'E');
        bias=floats("router_bias_delta",{count,expert_count},false);
        if (std::all_of(bias.begin(),bias.end(),[](float x){return x==0;})) bias.clear();
    }
    require(table.empty(),"unexpected loop tensor");
    require(rank || (scale.empty() && bias.empty()),"zero gate requires identity step_scale and zero router delta");
}
