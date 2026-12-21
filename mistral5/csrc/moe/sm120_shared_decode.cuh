#pragma once
// The shared W1 estimate is consumed only as an MX8 activation. Compare
// the complete E4M3 block and UE8M0 scale at both interval endpoints.
// A differing result selects the source-order kernel for that block.
// The down projection still resolves every ambiguous BF16 value.
namespace guard_input {
template<int Pack,int Segment>
__device__ __forceinline__ void center_codes(shared_center::Launch a,int job) {
    constexpr int W=width;
    const short_mx::Call sink{a.x,a.w,a.sh,a.ss,nullptr,a.mask,a.n,a.radius};
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3;
    const int panels=(a.n+7)/8,groups=(panels+Pack-1)/Pack;
    const int unit=job/groups,t8=(job%groups)*Pack;
    const auto* weights=reinterpret_cast<const uint4*>(a.w.data)+2*unit*W+lane;
    const auto* exponents=reinterpret_cast<const unsigned*>(a.w.scale)+2*unit*(W/8)+2*g+(p&1);
    float4 center[Pack][2]={},energy[Pack][2]={};
    static_assert(!(W%(32*Segment)));
    #pragma unroll 1
    for(int j=0;j<W/32;j+=Segment) {
        float4 dot[Pack][2]={};
        #pragma unroll
        for(int step=0;step<Segment;++step) {
            const int k=j+step;
            BFrag b[Pack];
            #pragma unroll
            for(int m=0;m<Pack;++m)
                b[m]=load_mx_b(a.x,W,min((t8+m)*8+g,a.n-1),k);
            #pragma unroll
            for(int i=0;i<2;++i) {
                uint4 value=weights[i*W+k*32];
                unsigned scale=exponents[i*(W/8)+(k/4)*16]>>(8*(k&3));
                const AFrag frag{value.x,value.y,value.z,value.w,scale};
                #pragma unroll
                for(int m=0;m<Pack;++m)mx_mma<false>(dot[m][i],frag,b[m]);
            }
        }
        #pragma unroll
        for(int m=0;m<Pack;++m) {
            #pragma unroll
            for(int i=0;i<2;++i)shared_center::merge(center[m][i],energy[m][i],dot[m][i]);
        }
    }
    #pragma unroll
    for(int m=0;m<Pack;++m)if(t8+m<panels){
        auto lo=center[m][0],hi=center[m][1],el=energy[m][0],eh=energy[m][1];
        int row=(t8+m)*8+2*p;
        unsigned even=short_mx::store<true>(sink,row,unit*32,{lo.x,lo.z,hi.x,hi.z},{el.x,el.z,eh.x,eh.z});
        unsigned odd=short_mx::store<true>(sink,row+1,unit*32,{lo.y,lo.w,hi.y,hi.w},{el.y,el.w,eh.y,eh.w});
        if(!lane)a.mask[unit*panels+t8+m]=uint8_t(even|(odd<<4));
    }
}
__global__ void coded_input(const bf* shortcut,const float* gate,const bf* down,
        float* logits,bf* latent,uint8_t* q,uint8_t* sq,const void* prepared,shared_center::Launch a) {
    const int inputs=(a.n+7)/8*(experts/16),tile=blockIdx.x;
    if(tile<inputs){
        bf_panel<8,true>(shortcut,gate,down,tile%(experts/16),tile/(experts/16)*8,
                         a.n,logits,latent,q,sq,prepared);
        return;
    }
    center_codes<2,4>(a,(tile-inputs)*8+threadIdx.x/32);
}
// The selection mask in shared_early is consumed before either W2 writes.
inline cudaError_t project(const void* shortcut,const Hbm5MoeWeights& w,Hbm5Mx8 input,
                       const Layout& a,bool capture,int rows,const void* prepared,cudaStream_t s) {
    auto op=shared_center::args(w,input,a,rows);
    {
        const int blocks=(rows+7)/8*(experts/16)+(rows+15)/16*(hidden_dim/32)/8;
        coded_input<<<blocks,256,0,s>>>(static_cast<const bf*>(shortcut),w.gate,static_cast<const bf*>(w.down),
            a.logits,capture?a.latent:nullptr,a.x,a.sx,prepared,op);
        if(auto err=cudaGetLastError();err!=cudaSuccess)return err;
    }
    shared_center::choose<<<rows+rows*(hidden_dim/32)/8,256,0,s>>>(a.logits,w.router_bias,a.ids,a.weights,op);
    return cudaGetLastError();
}
} // namespace guard_input
