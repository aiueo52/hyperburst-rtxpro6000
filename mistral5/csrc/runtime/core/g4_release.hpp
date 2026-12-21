#pragma once
#include "checkpoint.hpp"
#include "sampling.hpp"

namespace hbm5::native {
// Keep validated bytes alive through all async device uploads. Only the
// selected drafter is installed. The frozen checkpoint never changes.
struct G4Release {
    static constexpr size_t adapter_bytes=21356544, lite_bytes=49729536;
    static constexpr size_t tensor_bytes=adapter_bytes+lite_bytes+shortlist*sizeof(int32_t);
    using Tree=std::array<std::array<int,3>,8>;
    using WideTree=std::array<std::array<int,3>,16>;
    std::array<std::vector<uint8_t>,7> files;
    std::unordered_map<std::string,Tensor> base,d8_think;
    bool has_think_adapters=false;
    int columns=shortlist;
    bool v2=false,refined=false;
    WideTree wide{};
    Tree small{};
    std::unordered_map<std::string,Tensor> tensors;
    std::array<Tree,2> plans{};
    std::array<WideTree,2> wide_plans{};
    explicit G4Release(const std::filesystem::path& dir,const std::filesystem::path& model=default_model_path(),int mode=1);
    void load_v2(const std::filesystem::path&,const std::filesystem::path&,int);
    void replace_base(Layout&) const;
    G4Release(const G4Release&)=delete;
    G4Release& operator=(const G4Release&)=delete;
    void shortlist_map(int32_t* forward,DraftLookup* inverse) const;
};
} // namespace hbm5::native
