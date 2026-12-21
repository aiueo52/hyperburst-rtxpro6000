#pragma once
// Each warp owns one row, one lane per biased Top-10 candidate. Preserve
// the router's original order for the expert sum. Compute retention ranks
// from the unbiased weights, with ties broken by the original rank.
namespace tree_routes {
inline bool active(const Hbm5RoutePlan& p) {
    return p.tree_width<0 || p.reuse || p.bias_delta || (p.k_root && p.tree_width>1);
}
constexpr int selected=512;
__device__ __forceinline__ void select(const float* scores,int chosen,int* ids,float* weights,
                     int first,int rows,Hbm5RoutePlan p) {
    __shared__ unsigned live[experts];
    const int warp=threadIdx.x/32,lane=threadIdx.x&31;
    const bool valid=warp<rows && lane<top;
    const bool active_row=warp<rows && (!p.positions || p.positions[first+warp]>=0);
    const int index=(first+warp)*top+lane;
    // Top-1 refers to the actual bias-corrected router choice, not the
    // heaviest unbiased weight. Fallback is independent per tree row.
    // Workspace is padded to eight rows. The saved route buffer is not.
    const bool live_id=valid && (p.tree_width>=0 || warp < -p.tree_width);
    const int saved=live_id && p.reuse>=2 ? p.reuse_ids[index] : 0;
    const bool reuse=p.reuse==3 || (p.reuse==2 &&
        __shfl_sync(full,chosen==(saved&(experts-1)),0));
    if(reuse)chosen=saved&(experts-1);
    const float q=valid?scores[warp*experts+chosen]:0.f;
    bool keep=valid;
    float sum=0.f;
    if(p.tree_width<0) {
        // Negative width denotes the live rows of a causal prefill tile.
        const int count=-p.tree_width;
        keep=valid && warp<count && lane<(warp==count-1?p.k_root:p.k_spec);
    } else if(p.tree_width==0 && p.k_root==6) {
        keep=valid && lane<6;
    } else if(p.k_root && p.tree_width>1) {
        if(threadIdx.x<experts)live[threadIdx.x]=0;
        const int row=warp%p.tree_width;
        sum=warp_sum(q);
        int rank=0;
        float before=0.f;
        #pragma unroll
        for(int j=0;j<top;++j) {
            const float other=__shfl_sync(full,q,j);
            const bool higher=other>q || (other==q && j<lane);
            rank+=higher;
            if(higher)before+=other;
        }
        const bool must=row==0 ? rank<p.k_root && (rank<4 || before<p.mass*sum) : rank<3;
        keep=valid && active_row && (reuse ? bool(saved&selected):must);
        // Resolve earlier rows' guaranteed picks in parallel. Each bit is
        // scoped to a physical row. Never use another request's experts.
        __syncthreads();
        if(keep)atomicOr(live+chosen,1u<<warp);
        __syncthreads();
        if(row && !reuse) {
            const unsigned prior=((1u<<row)-1)<<(warp-row);
            const bool hit=valid && (live[chosen]&prior);
            const bool eligible=valid && active_row && rank>=3 && (hit || q>=p.tau_cold*sum);
            // A lower key takes precedence. Eligible warm routes precede
            // all eligible cold routes, then sort by probability.
            const int key=eligible ? rank+(hit?0:top) : 2*top;
            int ahead=0;
            #pragma unroll
            for(int j=0;j<top;++j)ahead+=__shfl_sync(full,key,j)<key;
            keep|=eligible && ahead+3<(row>=3 && p.leaf_cap ? p.leaf_cap:p.k_spec);
        }
    }
    // This is the same FP32 normalization as the original route kernel
    // when no candidates are removed. Reused IDs get current-pass scores.
    const float retained=warp_sum(keep?q:0.f);
    // Use measured retained mass, including on a reused route. Leave the
    // original operation order intact for unpruned rows and beta one.
    float denominator=retained;
    if (p.k_root && p.tree_width>1 && p.beta!=1.f && retained>0.f && retained<sum) {
        denominator=p.beta==0.f ? sum : p.beta==0.5f ? sqrtf(sum*retained)
            : sum*powf(__fdiv_rn(retained,sum),p.beta);
    }
    if(valid) {
        if(live_id && p.reuse==1)p.reuse_ids[index]=chosen|(keep?selected:0);
        ids[index]=keep?chosen:-1;
        weights[index]=keep?__fdiv_rn(q,denominator)*3.16f:0.f;
    }
}
} // namespace tree_routes
