#pragma once
// WO per-channel lane codes for the sparse FP8 finishing pass. Contract
// the same high/low E4M3 significands and UE8M0 exponents. Store each
// exponent at its output lane, each factor pair at its QMMA input lane.
namespace lane_cache {
using tier::Launch;
using tier::columns;
using coupled::Tables;
struct Views {uint16_t* half;};
__device__ __forceinline__ unsigned expand(unsigned tag) {
    unsigned hi=(tag&128u)|((tag>>4)&7u)|0x38;
    uint2 z=d4::l4_digits<true>(hi,tag&15u,0);
    return (z.x&255u)|((z.y&255u)<<8);
}
template<bool Compact>
__device__ __forceinline__ uint2 operand(Views q,int at) {
    if constexpr(Compact){
        unsigned code=q.half[at];
        return {__byte_perm(expand(code),0,0x1100u),code>>8};
    }
    static_assert(Compact);
}
template<bool Compact>
__device__ __forceinline__ float2 product(Views q,int ia,int ib,Tables table,int at,int lane) {
    const int g=lane>>2,p=lane&3;
    auto a0=operand<Compact>(q,ia+lane),a1=operand<Compact>(q,ib+lane);
    unsigned pair=table.code[at+lane],e=table.exp[at+lane];
    unsigned d=pair?pair*0x00010001u+0xe0000020u:0;
    bool highB=(g&1)^int((g>>1)!=0&&(p==0||p==(g>>1)));
    BFrag b{highB?0:d,highB?d:0,127};
    bool highA=(g&1)^int(p==(g>>1));
    AFrag a{highA?0:a0.x,highA?0:a1.x,highA?a0.x:0,highA?a1.x:0,123};
    float4 val{};
    mx_mma<false>(val,a,b);
    bool odd=coupled::odd_column(g,p);
    return {coupled::scale(odd?val.y:val.x,a0.y,e),coupled::scale(odd?val.w:val.z,a1.y,e)};
}
} // namespace lane_cache
