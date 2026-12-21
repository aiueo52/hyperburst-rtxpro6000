#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hbm5::native {
inline std::filesystem::path default_model_path() {
    for (const char* key : {"HBM5_MODEL_PATH", "TARGET_MODEL"}) {
        if (const char* v = std::getenv(key); v && *v)
            return std::filesystem::path(v);
    }
    throw std::runtime_error(
        "Set HBM5_MODEL_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview (or pass --model-path)");
}
inline constexpr std::string_view pattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
inline constexpr int width = 3072, vocab = 262144, streams = 3;
inline constexpr int gdp_layers = 32, dsa_layers = 8, block_count = 40;
inline constexpr int routed_layers = 28, expert_count = 512, active_experts = 10;
inline constexpr int depth = 3, max_batch = 64, max_length = 1048576, page = 64;
inline constexpr size_t MiB = 1ull << 20, GiB = 1ull << 30;
inline constexpr size_t checkpoint_bytes = 63283851710ull;
inline constexpr size_t aligned(size_t n, size_t a=16) { return (n+a-1) & ~(a-1); }
static_assert(pattern.size() == 72);

enum class DType : uint8_t { BF16, F32, U8, I32, E4M3 };
struct Tensor {
    const uint8_t* data{};
    size_t bytes{};
    std::vector<size_t> shape;
    DType type{};
    int shard{};
    size_t offset{};
};

struct LoopRelease {
    int rank{};
    std::vector<uint16_t> norm, a, b;
    std::vector<float> gate, scale, bias;
    explicit LoopRelease(const std::filesystem::path&,int tail);
};

struct Layer {
    int index;             // zero-based index in 72-character pattern
    int cache;             // independent GDP or DSA cache ordinal
    char mixer;            // M or *
    char ffn;              // -, E, or 0 if no FFN
    std::string prefix;
    std::string ffn_prefix;
};

class Mapping {
    void* address_ = nullptr;
    size_t length_ = 0;
public:
    explicit Mapping(const std::filesystem::path&);
    ~Mapping();
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    std::span<const uint8_t> bytes() const { return {static_cast<const uint8_t*>(address_),length_}; }
};

struct Checkpoint {
    std::array<std::unique_ptr<Mapping>,4> files;
    std::unordered_map<std::string,Tensor> tensors;
    std::vector<Layer> layers;
    size_t bytes = 0;
    explicit Checkpoint(const std::filesystem::path& dir=default_model_path());
};

enum class Conversion { Raw, FloatFromBf16 };
struct Copy {
    const Tensor* tensor;
    size_t destination;
    size_t bytes;
    Conversion conversion;
    // The reservation stays aligned. Contiguous GDP matrices move together
    // inside their group to preserve the original payload pointer alignment.
    size_t shift = 0;
};
struct Pack {
    const Tensor* weight;
    const Tensor* scale;
    size_t weight_offset;
    size_t scale_offset;
};

// Offsets are relative to a single device allocation. Hot projection weights
// and norms are first, then large immutable matrices, then native expert tables.
struct Layout {
    std::map<std::string,size_t,std::less<>> addresses;
    std::vector<Copy> copies;
    std::vector<Pack> packs;
    std::vector<std::string> expert_prefixes;
    std::vector<Layer> layers;
    size_t hot_bytes = 0, bytes = 0, source_bytes = 0, source_count = 0;
    // Reproduction tools may still inspect historical payload residues.
    // Native HMMA projections use aligned BF16 rows regardless of shard offsets.
    explicit Layout(const Checkpoint&, bool align_projections=false);
    size_t at(std::string_view key) const;
};

void check_config(std::string_view json);
void parse_safetensors(std::span<const uint8_t> bytes, int shard,
                       std::unordered_map<std::string,Tensor>& out,bool shortlist_file=false,bool packed_overlay=false);
} // namespace hbm5::native
