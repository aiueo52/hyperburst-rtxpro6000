namespace short_shared {
// Row-major inputs, physically tiled shared W2. Each group of K32
// fragments is loaded by exactly one warp for the whole N=8 panel.
template<int Warps,int Unroll>
__device__ __forceinline__ void center(mxwide::Call a,int unit) {
    static_assert(Warps==2 || Warps==4);
    const int lane=threadIdx.x&31,g=lane/4,p=lane&3,warp=threadIdx.x/32;
    constexpr int K=4096;
    const auto* w=reinterpret_cast<const uint4*>(a.w.data)+unit*K+lane;
    const auto* sw=reinterpret_cast<const unsigned*>(a.w.scale)+unit*(K/8)+2*g+(p&1);
    float4 v={},e={};
    #pragma unroll Unroll
    for(int j=warp;j<K/32;j+=Warps) {
        const auto b=load_mx_b(a.x,K,min(g,a.rows-1),j);
        const uint4 u=w[j*32];
        const unsigned s=sw[j/4*16]>>(8*(j&3));
        float4 q{};
        mx_mma<false>(q,AFrag{u.x,u.y,u.z,u.w,s},b);
        mxwide::merge(v,e,q);
    }
    __shared__ float4 temp[Warps-1][2][32];
    if(warp){temp[warp-1][0][lane]=v;temp[warp-1][1][lane]=e;}
    __syncthreads();
    if(!warp) {
        #pragma unroll
        for(int i=0;i<Warps-1;++i){
            mx_append(v,temp[i][0][lane]);mx_append(e,temp[i][1][lane]);
        }
        mxwide::send<false,false>(a,p*2,unit*16,{v.x,v.z,0,0},{e.x,e.z,0,0});
        mxwide::send<false,false>(a,p*2+1,unit*16,{v.y,v.w,0,0},{e.y,e.w,0,0});
    }
}
template<int Warps,int Unroll=4>
__device__ __forceinline__ void complete(mxwide::Call a,int unit) {
    if constexpr(Warps==8) centeroct::panel<4096,false,16>(a,unit);
    else center<Warps,Unroll>(a,unit);
    __syncthreads();
    for(int r=threadIdx.x/32;r<a.rows;r+=Warps) {
        mxwide::mx_selected<4096,false,16>(a,unit*a.rows+r);
    }
}
} // namespace short_shared
