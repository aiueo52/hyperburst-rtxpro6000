namespace short_routing {
template<int L>
__device__ __forceinline__ void order(unsigned (&k)[L],int (&i)[L],int a,int b) {
    const bool swap=k[a]<k[b] || (k[a]==k[b] && i[a]>i[b]);
    const unsigned x=k[a];const int t=i[a];
    k[a]=swap?k[b]:k[a];i[a]=swap?i[b]:i[a];
    k[b]=swap?x:k[b];i[b]=swap?t:i[b];
}
// Partitions and lanes both own increasing consecutive expert IDs.
// Strictly smaller global ID breaks ties at both levels.
template<int Parts>
__device__ __forceinline__ void first10(const float* logits,const float* bias,
                       int2* winners,float* score) {
    constexpr int L=512/(Parts*32);
    static_assert(L==2 || L==4);
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const int base=tid*L,off=base&511;
    using V=typename std::conditional<L==2,float2,float4>::type;
    const V x=*reinterpret_cast<const V*>(logits+base);
    const V b=*reinterpret_cast<const V*>(bias+off);
    V y;
    int idx[L];unsigned k[L];
    #pragma unroll
    for(int j=0;j<L;++j){
        const float q=sigmoid(reinterpret_cast<const float*>(&x)[j]);
        reinterpret_cast<float*>(&y)[j]=q;
        k[j]=rank_key(q+reinterpret_cast<const float*>(&b)[j]);
        idx[j]=off+j;
    }
    *reinterpret_cast<V*>(score+base)=y;
    order(k,idx,0,1);
    if constexpr(L==4){
        order(k,idx,2,3);order(k,idx,0,2);order(k,idx,1,3);order(k,idx,1,2);
    }
    #pragma unroll
    for(int r=0;r<top;++r) {
        unsigned peak=k[0];int id=idx[0];
        const unsigned best=__reduce_max_sync(full,peak);
        const bool owns=lane+1==__ffs(__ballot_sync(full,peak==best));
        if(owns)winners[warp*top+r]=make_int2(int(best),id);
        #pragma unroll
        for(int j=0;j<L-1;++j){
            if(owns){k[j]=k[j+1];idx[j]=idx[j+1];}
        }
        if(owns)k[L-1]=0;
    }
}

// Three lanes for each sorted partition winner count how many other
// partitions put a winner before it. Equal keys from earlier partitions
// always precede the current one. Rank is unique, in [0, Parts*10).
template<int Parts>
__device__ __forceinline__ void rank_parts(const int2* w,int* dst) {
    const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    const int row=warp/Parts,part=warp%Parts;
    const int r=lane%top,team=lane/top;
    const int2 a=w[warp*top+r];
    int count=0;
    #pragma unroll
    for(int j=1;j<Parts;j+=3) {
        const int delta=j+team;
        const int other=(part+delta)%Parts;
        const int2* p=w+(row*Parts+other)*top;
        if(team<3 && delta<Parts){
            // The maximum rounded rank key is +inf. For finite and +inf
            // candidates this strict comparison also admits lower-ID ties.
            const unsigned threshold=unsigned(a.x)-unsigned(other<part);
            int n=0;
            #pragma unroll
            for(int step=8;step;step>>=1){
                const int k=n+step;
                if(k<=10 && unsigned(p[k-1].x)>threshold)n=k;
            }
            count+=n;
        }
    }
    const int b=__shfl_down_sync(full,count,10);
    const int c=__shfl_down_sync(full,count,20);
    const int rank=r+count+b+c;
    if(lane<top && rank<top)dst[row*top+rank]=a.y;
}

template<int Rows>
__global__ void short_route(const float* __restrict__ logits,const float* __restrict__ bias,
                    int* __restrict__ ids,float* __restrict__ weights,Groups g){
    static_assert(Rows==4 || Rows==8);
    constexpr int Parts=32/Rows;
    __shared__ int counts[512],total,longs,shorts;
    __shared__ int chosen[Rows*10];
    __shared__ int2 part[32*10];
    __shared__ __align__(16) float scores[Rows*512];
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    if(tid<512) counts[tid]=0;
    if(!tid)total=longs=shorts=0;
    first10<Parts>(logits,bias,part,scores);
    __syncthreads();
    rank_parts<Parts>(part,chosen);
    __syncthreads();
    if(warp<Rows){
        const float y=lane<10?scores[warp*512+chosen[warp*10+lane]]:0.f;
        const float sum=warp_sum(y);
        if(lane<10)weights[warp*10+lane]=__fdiv_rn(y,sum)*3.16f;
    }
    bool fresh=false;
    if(tid<Rows*top){
        const int e=chosen[tid];
        ids[tid]=e;
        const int n=atomicAdd(&counts[e],1);
        g.slots[e*Rows+n]=tid;
        fresh=!n;
    }
    const unsigned mask=__ballot_sync(full,fresh);
    if(lane==0 && mask)atomicAdd(&total,__popc(mask));
    __syncthreads();
    if(tid<512){
        const int n=counts[tid];
        g.counts[tid]=n;
        const unsigned a=__ballot_sync(full,n>2),b=__ballot_sync(full,n && n<=2);
        const unsigned lower=(1u<<lane)-1;
        int i=0,j=0;
        if(!lane){
            if(a)i=atomicAdd(&longs,__popc(a));
            if(b)j=atomicAdd(&shorts,__popc(b));
        }
        i=__shfl_sync(full,i,0)+__popc(lower&a);
        j=__shfl_sync(full,j,0)+__popc(lower&b);
        if(n)g.tiles[n>2?i:total-1-j]=make_int2(tid,0);
    }
    __syncthreads();
    if(!tid){g.counts[512]=total;g.counts[513]=longs;}
}
} // namespace short_routing
