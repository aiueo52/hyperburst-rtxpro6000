#pragma once
#include "sampling.hpp"
#include "checkpoint.hpp"
namespace hbm5::native {
// Null inverse maps keep the contiguous rank prefix. The other arm is
// determined solely by the actual tokenizer and mapped checkpoint rows.
void load_model_shortlist(const std::filesystem::path&,const Checkpoint&,int32_t*,DraftLookup*);
}
