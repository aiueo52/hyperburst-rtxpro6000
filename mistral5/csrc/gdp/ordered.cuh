// Included within the GDP prefill translation unit, after prepare_vectors.
// Keep the phase-1 Tile size. Only Q and K are permuted. BF16 convolution,
// normalization, decay, beta and the final gate use the same device helpers.
struct alignas(16) OrderedTile {
    float4 q[T][K/4], k[U][K/4];
    float v[U][V], alpha[T], beta[U];
};
static_assert(sizeof(OrderedTile)==sizeof(Tile) && sizeof(OrderedTile)==22656);

__global__ void __launch_bounds__(256) organize(Args a,OrderedTile* tiles) {
    __shared__ Tile s;
    begin(a);
    Piece p;
    const int id=blockIdx.x/H, h=blockIdx.x%H, tid=threadIdx.x;
    if (!p.locate(a,id) || p.row.slot==HBM5_GDP_PAD) return;
    prepare_vectors(a,p,h,s);
    auto& tile=tiles[blockIdx.x];
    #pragma unroll
    for (int i=tid;i<(T+U)*K/4;i+=256) {
        int r=i/(K/4), j=i%(K/4);
        const float* x=r<T ? s.q[r] : s.k[r-T];
        int c=candidate::source_col(j*4);
        const float4 v=make_float4(x[c],x[c+8],x[c+16],x[c+24]);
        if (r<T) tile.q[r][j]=v;
        else tile.k[r-T][j]=v;
    }
    for (int i=tid;i<U*V/4;i+=256) {
        constexpr int width=V/4;
        reinterpret_cast<float4*>(tile.v[i/width])[i%width]=
            reinterpret_cast<const float4*>(s.v[i/width])[i%width];
    }
    if (tid<T) tile.alpha[tid]=s.alpha[tid];
    if (tid<U) tile.beta[tid]=s.beta[tid];
}

struct LaneVector {
    float4 x[4];
    __device__ __forceinline__ void read(const float4* src) {
        #pragma unroll
        for (int j=0;j<4;++j) x[j]=src[(threadIdx.x&7)+8*j];
    }
    __device__ __forceinline__ float dot(const DecodeRow& state) const {
        float a=0.f;
        #pragma unroll
        for (int j=0;j<4;++j) {
            a=fmaf(state.z[4*j+0],x[j].x,a);
            a=fmaf(state.z[4*j+1],x[j].y,a);
            a=fmaf(state.z[4*j+2],x[j].z,a);
            a=fmaf(state.z[4*j+3],x[j].w,a);
        }
        return sum<8>(a);
    }
    __device__ __forceinline__ void update(DecodeRow &state,float factor) const {
        #pragma unroll
        for (int j=0;j<4;++j) {
            state.z[4*j+0]=fmaf(factor,x[j].x,state.z[4*j+0]);
            state.z[4*j+1]=fmaf(factor,x[j].y,state.z[4*j+1]);
            state.z[4*j+2]=fmaf(factor,x[j].z,state.z[4*j+2]);
            state.z[4*j+3]=fmaf(factor,x[j].w,state.z[4*j+3]);
        }
    }
};

// Four independent V rows share a warp and keep all carried FP32 state
// in registers for the full chunk. The ordered K-chain and XOR tree are
// exactly DecodeRow's. No lookahead transform, join, replay or CTA relay.
__global__ void __launch_bounds__(32) ordered(Args a,const OrderedTile* tiles) {
    begin(a);
    const int b=blockIdx.x/H, h=blockIdx.x%H;
    const int v=blockIdx.y*4+threadIdx.x/8;
    Row row;
    if (!row.init(a,b,a.tokens) || row.slot==HBM5_GDP_PAD) return;
    const int pos=a.positions ? a.positions[b] : 0;
    if (pos<0 || pos>1048576-(row.end-row.first)) {
        if (!threadIdx.x) error(a,HBM5_GDP_BAD_RANGE);
        return;
    }
    DecodeRow state;
    state.load(a,row.slot,h,v);
    int id=base(a,b);
    for (int start=row.first-pos%T;start<row.end;start+=T,++id) {
        const auto& tile=tiles[id*H+h];
        const int first=max(row.first,start), last=min(row.end,start+T);
        #pragma unroll 1
        for (int i=0;i<last-first;++i) {
            state.scale(tile.alpha[i]);
            #pragma unroll
            for (int j=0;j<R;++j) {
                const int q=i*R+j;
                LaneVector k;
                k.read(tile.k[q]);
                float prediction=k.dot(state);
                k.update(state,(tile.v[q][v]-prediction)*tile.beta[q]);
            }
            LaneVector q;
            q.read(tile.q[i]);
            float value=q.dot(state);
            if (!(threadIdx.x&7)) output(a,first+i,h)[v]=__float2bfloat16_rn(value);
        }
        int dst=row.dest(a,last-1);
        if (dst>=0) state.store(a,dst,h,v);
    }
}
