#include "model.hpp"
#include "p8.hpp"
#include "gdp_route.hpp"
cudaError_t p9_project(Hbm5Mx8,Hbm5Mx8,void*,int,int,cudaStream_t);
cudaError_t p9_moe(const void*,Hbm5Mx8,Hbm5MoeWeights,Hbm5WideWrite,void*,void*,int,void*,cudaStream_t,unsigned,bool,bool);
cudaError_t p8_dense(Hbm5Mx8,Hbm5FeedForward,void*,int,void*,size_t,cudaStream_t);
#include "../../dsa/prefix.h"
#include "g4_math.hpp"
#include <vector>
#include "prefill.hpp"
#include <algorithm>
#include <stdexcept>

namespace hbm5::native {
namespace {
constexpr int group_rows=128;
cudaError_t moe_entry(const Weights& w,const MoE& layer,const void* shortcut,
                      const Hbm5Mx8* input,void* routed,void* shared,const Hbm5WideWrite* write,
                      int rows,void* workspace,size_t bytes,cudaStream_t s,int decode) {
    if (w.fast_moe)
        return hbm5_moe_fused_bf8(shortcut,input,decode?&layer.tiled:&layer.w,
                                      routed,shared,write,rows,workspace,bytes,s,decode,layer.source_alignment);
    if (!decode && rows>256 && write)
        return hbm5_moe_fused_panels(shortcut,input,&layer.tiled,nullptr,{},routed,shared,write,
                                     rows,workspace,bytes,s,layer.source_alignment);
    if (decode && rows>=128 && rows<=256)
        return hbm5_moe_fused_guarded(shortcut,input,&layer.tiled,layer.packed_gate,routed,shared,
                                     write,rows,workspace,bytes,s,layer.source_alignment);
    if (decode)
        return hbm5_moe_fused_tiled(shortcut,input,&layer.tiled,nullptr,
                                    routed,shared,write,rows,workspace,bytes,s,decode,layer.source_alignment,
                                    layer.packed_gate);
    return hbm5_moe_fused_prepared(shortcut,input,&layer.w,layer.packed_gate,routed,shared,write,
                                   rows,workspace,bytes,s,decode,layer.source_alignment);
}
size_t residual_bytes(int rows,int length) {
    if (rows<1 || rows>4096 || length<1 || length>max_length)
        throw std::invalid_argument("invalid network shape");
    return size_t(rows)*streams*width*sizeof(BF);
}
size_t pool_bytes(int rows,int pages,int slots) {
    if (rows<1 || rows>max_batch || pages<1 || pages>page_columns*max_batch ||
        slots<1 || slots>8192)
        throw std::invalid_argument("invalid page or snapshot pool");
    return 16+size_t(rows)*page_columns*sizeof(int32_t)+size_t(pages)*page_bytes+
           size_t(slots)*snapshot_bytes;
}
void copy_trace(BF* out,const BF* src,size_t count,cudaStream_t s) {
    if (out) check(cudaMemcpyAsync(out,src,count*sizeof(BF),cudaMemcpyDeviceToDevice,s),"diagnostic capture");
}
void copy_mx(const MtpTrace::Packed& out,Hbm5Mx8 x,size_t count,cudaStream_t s) {
    check(cudaMemcpyAsync(out.values,x.data,count,cudaMemcpyDeviceToDevice,s),"diagnostic E4M3");
    check(cudaMemcpyAsync(out.scales,x.scale,count/32,cudaMemcpyDeviceToDevice,s),"diagnostic UE8M0");
}
void rms(const BF* src,const BF* norm,BF* dst,int n,cudaStream_t s,int decode_order) {
    check(hbm5_rms_norm_ordered(src,norm,dst,n,width,1e-5f,s,decode_order),"RMSNorm");
}
void mx(Hbm5Mx8 x,Hbm5Mx8 raw,Hbm5Mx8 tiles,BF* out,int n,int cols,int k,cudaStream_t s,int decode_order,
        const Hbm5PrefillRows* spans=nullptr,Hbm5Mx8 oct={},bool single=false,decltype(&hbm5_dsa_guarded16) output16=nullptr) {
    if (single && decode_order && !spans && n<=8) {
        check(hbm5_mx8_single8(x,tiles,out,n,cols,k,s),"single-tile MXFP8 projection");
        return;
    }
    if (single && decode_order && !spans && n<=256) {
        check(hbm5_mx8_wide8(x,tiles,out,n,cols,k,s),"multi-octet MXFP8 projection");
        return;
    }
    if (decode_order && !spans && oct.data && n<=16 && (n<=4 || !(n&3)) && cols==3072 && k==4096) {
        if (n==16 && output16) check(output16(x,tiles,out,s),"DSA width-sixteen output projection");
        else if (n==8) check(hbm5_dsa_guarded8(x,tiles,oct,out,s),"DSA width-eight output projection");
        else check(hbm5_dsa_octet(x,oct,out,n,s),"DSA output projection by K octet");
        return;
    }
    if (!decode_order && (spans || (n>=17 && n<=64)) &&
        ((cols==4096 && k==3072) || (cols==3072 && k==4096))) {
        check(hbm5_dsa_short_mx(&x,&tiles,out,n,cols,k,s,spans),"tiled short DSA projection");
        return;
    }
    const auto& w=decode_order ? tiles:raw;
    if (spans) {
        check(hbm5_mxfp8_linear_prefill(&x,&w,out,n,cols,k,s,spans),"segmented MXFP8 projection");
        return;
    }
    if (!decode_order && n>64 && ((cols==4096 && k==3072) || (cols==3072 && k==4096))) {
        check(hbm5_dsa_long_mx(&x,&tiles,out,n,cols,k,s),"tiled long DSA projection");
        return;
    }
    auto path=decode_order ? hbm5_mxfp8_linear_tiled:hbm5_mxfp8_linear_ordered;
    check(path(&x,&w,out,n,cols,k,0,s,decode_order),"MXFP8 projection");
}
} // namespace

Cache::Cache(int rows,int pages,int slots,cudaStream_t s):store(pool_bytes(rows,pages,slots)) {
    auto &d=device;
    d.table_rows=rows;
    d.pages=pages;
    d.slots=slots;
    Carver c{store.data(),store.size()};
    d.errors=c.take<int32_t>(1);
    d.table=c.take<int32_t>(rows*page_columns);
    const size_t t=size_t(pages)*page;
    for (int i=0;i<=dsa_layers;++i) {
        d.kv[i]=c.take<uint8_t>(t*(i==dsa_layers?HBM5_DSA_DRAFT_BYTES:HBM5_DSA_KV_BYTES));
        d.index[i]=c.take<uint8_t>(t*HBM5_DSA_INDEX_BYTES);
    }
    d.state=c.take<float>(slots*state_elements);
    d.history=c.take<BF>(slots*history_elements);
    if (c.cursor!=store.size()) throw std::logic_error("cache storage mismatch");
    check(cudaMemsetAsync(d.errors,0,4,s),"clear error channel");
    check(cudaMemsetAsync(d.table,0xff,rows*page_columns*sizeof(int32_t),s),"clear mapping");
    // No physical row or state is read until it has an owner and was initialized.
}

Hbm5DsaPages CacheView::layer(int ordinal,const Batch& b,int begin,int count) const {
    if (ordinal<0 || ordinal>dsa_layers || begin<0 || count<1 || begin>b.tokens-count)
        throw std::invalid_argument("invalid DSA slice");
    return {b.branch_table?b.branch_table:table,b.sequence+begin,b.position+begin,
            kv[ordinal],index[ordinal],errors,count,b.branch_table?b.branch_rows:table_rows,
            page_columns,pages,b.context,int(ordinal==dsa_layers),
            b.tree_ancestors?b.tree_ancestors+begin:nullptr,b.tree_page_base+begin/(b.tree_stride?b.tree_stride:ordinal==dsa_layers?2:tree_nodes),b.tree_stride};
}

Network::Network(int rows,int length,CacheView cache,bool turbo,bool model_draft,
                 int mode,const std::string& path,DecodeKernels kernels,bool draft_fp4,const Options& options)
    :limit_(rows),context_(length),kernels_(kernels),w_(residual_bytes(rows,length),turbo,model_draft,mode,path,draft_fp4,options,kernels.pack_mx),pool_(cache),
     vocab_counts_(sizeof(VocabStats)),options_(options) {
    if (options.precision=="hyper") gdp_counts_.hyper_planes=w_.decode_planes;
    if (!kernels_.complete() && (mode>=3 || options.loop_steps==2 || !kernels_.empty()))
        throw std::invalid_argument("incomplete native decode kernel table");
    // A bounded query slice keeps even the 1M-context selector below 550 MiB.
    // Earlier slices write their cache before later causal queries see it.
    if (!options.valid_execution()) throw std::invalid_argument("invalid execution policy");
    if (options.loop_steps==2) {
        const size_t start=pattern.size()-options.loop_tail;
        const bool ffn=pattern[start]=='-' || pattern[start]=='E';
        const auto suffix=pattern.substr(start);
        gdp_counts_.repeated_gdp=int(std::count(suffix.begin(),suffix.end(),'M'));
        const size_t experts=options.loop_reuse_experts=="off" ? 0 :
            size_t(std::count(suffix.begin(),suffix.end(),'E'))*rows*active_experts;
        const size_t work=w_.loop.rank ? rows*bridge_floats(w_.loop.rank):0;
        const size_t channels=size_t(rows)*width;
        const size_t bytes=channels*streams*sizeof(BF)+aligned(rows*sizeof(int))+
            aligned(experts*sizeof(int))+aligned(work*sizeof(float))+
            (ffn ? channels*sizeof(BF)+channels+channels/32 : 0);
        tail_.storage=DeviceBuffer(bytes);
        Carver c{tail_.storage.data(),bytes};
        tail_.entry=c.take<BF>(channels*streams);
        tail_.skip=c.take<int>(rows);
        if (experts) tail_.reuse=c.take<int>(experts);
        if (work) tail_.work=c.take<float>(work);
        if (ffn) {
            tail_.shortcut=c.take<BF>(channels);
            tail_.data=c.take<uint8_t>(channels);
            tail_.scale=c.take<uint8_t>(channels/32);
        }
        if (c.cursor!=bytes) throw std::logic_error("tail storage mismatch");
        check(cudaMemsetAsync(tail_.skip,0xff,rows*sizeof(int),nullptr),"freeze GDP writes");
    }
    if (w_.overlay.dual) step_bias_=DeviceBuffer(expert_count*sizeof(float));
    vocab_counts_.clear(nullptr);
    check(cudaStreamSynchronize(nullptr),"initialize vocabulary telemetry");
    size_t gdp=hbm5_gdp_layer_workspace_bytes(rows,std::min(rows,max_batch),1);
    size_t dsa=hbm5_dsa_workspace_bytes(std::min(rows,group_rows),length);
    if (dsa) dsa=std::max(dsa,hbm5_dsa_prefix_workspace_bytes(std::min(rows,16),std::min(length,int(HBM5_DSA_K))));
    if (dsa && length>HBM5_DSA_K) {
        const int capacity=std::min(rows,16);
        const int ceiling=std::min(length,3072);
        dsa=std::max(dsa,hbm5_dsa_selected_workspace_bytes(capacity,ceiling)+
                         size_t(capacity)*(528+HBM5_DSA_K*sizeof(int)));
    }
    size_t moe=hbm5_moe_workspace_bytes(rows);
    size_t dense=hbm5_ffn_workspace_bytes(rows,12288);
    if (!gdp || !dsa || !moe || !dense) throw std::logic_error("workspace sizing failed");
    const auto vocab_bytes=vocabulary_workspace_bytes(std::min(rows,max_batch*verify),turbo);
    compute_=DeviceBuffer(std::max({gdp,dsa,moe,dense,vocab_bytes,size_t(rows)*(2*width+width/32)}));
    const size_t t=rows;
    size_t activations=sizeof(BF)*t*(7*width + 2*4096+2*256+512+128+width)
                       +aligned(sizeof(BF)*t*4);
    scratch_=DeviceBuffer(activations+t*(2*width+2*width/32+HBM5_DSA_K*sizeof(int32_t)));
    Carver c{scratch_.data(),scratch_.size()};
    streams_=w_.storage.data<BF>();
    x_=c.take<BF>(t*width);
    pair_=c.take<BF>(t*2*width);
    residual_=c.take<BF>(t*width);
    routed_=c.take<BF>(t*width);
    shared_=c.take<BF>(t*width);
    shortcut_=c.take<BF>(t*width);
    data_=c.take<uint8_t>(t*2*width);
    scale_=c.take<uint8_t>(t*2*width/32);
    q_=c.take<BF>(t*4096);
    k_=c.take<BF>(t*256);
    v_=c.take<BF>(t*256);
    index_q_=c.take<BF>(t*512);
    index_k_=c.take<BF>(t*128);
    index_w_=c.take<BF>(t*4);
    index_in_=c.take<BF>(t*width);
    pre_wo_=c.take<BF>(t*4096);
    ids_=c.take<int32_t>(t*HBM5_DSA_K);
    if (c.cursor!=scratch_.size()) throw std::logic_error("activation storage mismatch");
    // For n <= K, compact() emits 0..n-1 then padding. Ordered attention
    // bounds every load by that row's causal length. Suffix slots here are
    // never visited. Reuse one table for all query slices and layers.
    std::vector<int32_t> order(size_t(std::min(group_rows,rows))*HBM5_DSA_K);
    for (size_t i=0;i<order.size();++i) order[i]=int(i%HBM5_DSA_K);
    causal_ids_=DeviceBuffer(order.size()*sizeof(int32_t));
    check(cudaMemcpy(causal_ids_.data(),order.data(),causal_ids_.size(),cudaMemcpyHostToDevice),
          "chronological DSA traversal");
}

void Network::validate(const Batch& b,bool target) const {
    const bool siblings=!target && (w_.overlay.mode==1 || w_.overlay.mode==3 || !w_.overlay.mode) && !b.prefill && !b.branch_table &&
        !b.offset && !b.parent_idx && b.tree_ancestors && b.sequences>0 &&
        b.sequences<=tree_clients && b.tokens==(b.tree_stride?b.tree_stride:2)*b.sequences &&
        b.tree_page_base>=1 && b.tree_page_base<=pool_.pages-b.sequences;
    if (b.tokens<1 || b.tokens>limit_ || b.sequences<1 || b.sequences>max_batch ||
        b.context<1 || b.context>context_ || !b.sequence || !b.position ||
        (b.branch_table && (b.branch_rows<1 || b.branch_rows>max_batch)) ||
        (!siblings && bool(b.parent_idx)!=bool(b.tree_ancestors)) ||
        (b.short_spans && (!b.prefill || b.context>64 || b.sequences<2 ||
           b.sequences!=b.short_spans->count || b.offset!=b.short_spans->device_offsets ||
           !b.short_spans->host_offsets || !b.offset)) ||
        (b.parent_idx && (!target || b.prefill || b.offset || b.branch_table ||
          b.tokens!=(b.tree_stride?wide_nodes:tree_nodes)*b.sequences || b.sequences>tree_clients ||
          b.tree_page_base<1 || b.tree_page_base>pool_.pages-b.sequences)) ||
        (target && (!b.read || !b.write || !b.start || (!b.offset && b.tokens%b.sequences) ||
                    (!b.prefill && b.tokens>b.sequences*16))))
        throw std::invalid_argument("invalid network batch");
}

Hbm5Mx8 Network::quant(const BF* x,int n,int k,cudaStream_t s) {
    check(hbm5_quantize(x,data_,scale_,n,k,s),"block-32 quantization");
    return {data_,scale_};
}

void Network::attention(const DSA& a,int ordinal,const Batch& b,bool cache_only,
                        Hbm5Mx8 input,cudaStream_t s) {
    const int n=b.tokens;
    const int decode_order=!b.prefill;
    const bool compact_prompt=b.prefill && !b.short_spans && b.sequences==1 && n<=64 &&
        options_.precision=="hyper" && w_.decode_planes>1;
    const bool fused_qkv=(decode_order || compact_prompt) && !cache_only;
    const bool joined_index=fused_qkv && n<64;
    if (joined_index) {
        auto five=!w_.fast_dsa ? hbm5_dsa_five_tiled :
                                     (n<=8 ? hbm5_dsa_five_single8:hbm5_dsa_five_wide8);
        check(five(input,a.tiled_q,a.tiled_k,a.tiled_v,q_,k_,v_,x_,a.index_k,
                                   a.index_weights,index_k_,index_w_,n,s),"DSA and indexer projections");
    } else if (fused_qkv) {
        auto qkv=(w_.fast_dsa && n<=256) ? hbm5_dsa_qkv_wide8:hbm5_dsa_qkv_tiled;
        check(qkv(input,a.tiled_q,a.tiled_k,a.tiled_v,q_,k_,v_,n,s),
              "tiled DSA query, key and value");
    } else {
        mx(input,a.k,a.tiled_k,k_,n,256,width,s,decode_order,b.short_spans,{},w_.fast_dsa);
        mx(input,a.v,a.tiled_v,v_,n,256,width,s,decode_order,b.short_spans,{},w_.fast_dsa);
    }
    if (b.short_spans) {
        check(hbm5_dsa_index_proj_short(x_,a.index_k,a.index_weights,index_k_,cache_only?nullptr:index_w_,
                                       n,a.index_k_alignment,s),"grouped short indexer projections");
    } else if (!joined_index) {
        check(hbm5_dsa_index_proj_ordered(x_,a.index_k,a.index_weights,index_k_,cache_only?nullptr:index_w_,
                                         n,a.index_k_alignment,s,decode_order),"fused indexer projections");
    }
    if (!cache_only) {
        if (!fused_qkv) mx(input,a.q,a.tiled_q,q_,n,4096,width,s,decode_order,b.short_spans,{},w_.fast_dsa);
        if (b.context>HBM5_DSA_K) {
            check(hbm5_dsa_q_norm(x_,a.q_norm,a.q_bias,index_in_,n,s),"indexer query LayerNorm");
            mx(quant(index_in_,n,width,s),a.index_q,a.tiled_index_q,index_q_,n,512,width,s,decode_order,b.short_spans,{},w_.fast_dsa);
        }
    }
    for (int i=0;i<n;i+=group_rows) {
        auto page_view=pool_.layer(ordinal,b,i,std::min(group_rows,n-i));
        Hbm5DsaInput in{};
        in.key=k_+i*256;
        in.value=v_+i*256;
        in.index_k=index_k_+i*128;
        in.k_norm_w=a.k_norm;
        in.k_norm_b=a.k_bias;
        if (cache_only) {
            check(hbm5_dsa_cache_write(&page_view,&in,s),"shifted MTP cache");
            continue;
        }
        in.query=q_+i*4096;
        if (b.context<=HBM5_DSA_K) {
            // Index Q and scores are ephemeral. Below the selection limit
            // there is no ranking. Independent of traversal, keys and index
            // keys must survive shifts, tree commits and later sparse rounds.
            in.weights=index_w_+i*4;
            check(hbm5_dsa_cache_write(&page_view,&in,s),"causal KV and index writes");
            if (kernels_.prefix && decode_order && ordinal<dsa_layers && b.sequences==1 && !b.branch_table &&
                !b.offset && !b.short_spans && (n==4 || n==8 || n==16))
                check(kernels_.prefix(&page_view,in.query,pre_wo_+i*4096,
                          compute_.data(),compute_.size(),s),"shared-prefix DSA attention");
            else if (const auto* spans=b.short_spans)
                check(hbm5_dsa_attend_short(&page_view,in.query,causal_ids_.data<int32_t>(),
                          pre_wo_+i*4096,compute_.data(),compute_.size(),s,
                          spans->host_offsets,spans->count,i),"packed causal DSA attention");
            else
                check(hbm5_dsa_attend_ordered(&page_view,in.query,causal_ids_.data<int32_t>(),
                          pre_wo_+i*4096,compute_.data(),compute_.size(),s,decode_order),
                      "causal DSA attention");
            continue;
        }
        in.index_q=index_q_+i*512;
        in.weights=index_w_+i*4;
        in.indices=ids_+i*HBM5_DSA_K;
        in.output=pre_wo_+i*4096;
        // Config validation enforces "full" at all eight target indices.
        const bool broadcast=kernels_.selected && decode_order && ordinal<dsa_layers && b.sequences==1 && !b.branch_table &&
            !b.offset && !b.short_spans && (n==4 || n==8 || n==16) &&
            page_view.max_context>HBM5_DSA_K && page_view.max_context<=(n==4?2112:n==8?2560:3072);
        const auto forward=broadcast?kernels_.selected:hbm5_dsa_forward_ordered;
        check(forward(&page_view,&in,compute_.data(),compute_.size(),s,decode_order),"sparse attention");
    }
    if(!cache_only && ((decode_order && n<=16) || (b.prefill && n<=64 && !b.short_spans)) && a.oct_o.scale==a.oct_o.data+p8::matrix/2)
        check(p9_project(quant(pre_wo_,n,4096,s),a.oct_o,routed_,n,4096,s),"compact WO");
    else if (!cache_only)
        mx(quant(pre_wo_,n,4096,s),a.o,a.tiled_o,routed_,n,width,4096,s,decode_order,b.short_spans,a.oct_o,w_.fast_dsa,kernels_.output16);
}

int Network::prefill(const PrefillPlan& plan,const PrefillMap& host,const PrefillMap& dev,
                     BF* h,cudaStream_t stream,BF* span_traces) {
    if (!h || plan.batch<1 || plan.batch>max_batch || plan.rows<1 || plan.rows>limit_ ||
        plan.context<1 || plan.context>context_)
        throw std::invalid_argument("invalid prefill turn");
    Images image{}, shifted{};
    if (plan.images) {
        image={dev.image,dev.features,plan.images};
        shifted={dev.next_image,dev.features,plan.images};
    }
    if (plan.collective(host)) {
        const Hbm5PrefillRows shape{host.offset,dev.offset,plan.batch};
        Batch b{plan.rows,plan.batch,plan.context,dev.seq,dev.position,
                dev.read,dev.write,dev.start,dev.offset,true};
        b.short_spans=&shape;
        target(b,dev.ids,h,stream,image,span_traces);
        b.position=dev.past;
        mtp(b,dev.shift,h,nullptr,stream,shifted);
        return 1;
    }
    // Reduction order in several projections depends on the matrix
    // width. A different neighbour must not change a prompt's width.
    // Keep page-table slot IDs and image indices in the shared layout.
    int calls=0;
    for (int i=0;i<plan.batch;++i) {
        const auto [at,count,context]=plan.span(host,i);
        Batch b{count,1,context,dev.seq+at,dev.position+at,
                dev.read+i,dev.write+at,dev.start+i,
                plan.batch==1 ? dev.offset : nullptr,true};
        auto visuals=[at](Images x) {
            if (x.map) x.map+=at;
            return x;
        };
        BF* local=h+size_t(at)*width;
        BF* trace=span_traces ? span_traces+size_t(at)*pattern.size()*streams*width : nullptr;
        target(b,dev.ids+at,local,stream,visuals(image),trace);
        b.position=dev.past+at;
        mtp(b,dev.shift+at,local,nullptr,stream,visuals(shifted));
        ++calls;
    }
    return calls;
}

void Network::target(const Batch& b,const int32_t* ids,BF* hidden,cudaStream_t s,
                     Images images,BF* trace) {
    validate(b,true);
    int single_count=0;
    const int n=b.tokens;
    const bool compact_prompt=b.prefill && !b.short_spans && b.sequences==1 && n<=64 &&
        options_.precision=="hyper" && w_.decode_planes>1;
    const auto routed_bytes=b.routed_workspace ? hbm5_moe_workspace_bytes(n) : size_t(0);
    if (b.routed_workspace) {
        const auto base=uintptr_t(b.routed_workspace);
        const size_t bytes=routed_bytes;
        auto conflict=[&](const DeviceBuffer& other) {
            const auto a=uintptr_t(other.data());
            return base>=a ? base-a<other.size() : a-base<bytes;
        };
        if (!b.explicit_pdl || b.prefill || b.sequences!=1 || b.offset || b.short_spans ||
            b.branch_table || trace || w_.fast_moe ||
            (n!=4 && n!=8 && n!=16) || (base&255) || !bytes ||
            bytes>size_t(n)*vocabulary*sizeof(float) || conflict(compute_) || conflict(scratch_) ||
            conflict(w_.storage) || conflict(w_.packed))
            throw std::invalid_argument("invalid singleton MoE scratch");
    }
    const size_t stride=size_t(n)*streams*width;
    check(embed_target(ids,w_.embedding,streams_,n,images,pool_.errors,s),"target embedding");
    const Hbm5Mx8 ffn_input{data_,scale_};
    const int start=int(pattern.size())-(options_.loop_steps==2 ? options_.loop_tail:0);
    const auto& bridge=w_.loop;
    auto copy=[&](void* dst,const void* src,size_t bytes) {
        check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,s),"tail residual copy");
    };
    // After the bridge the entry buffer is dead. Reuse it for the optional
    // per-stream update scale, including the mixer -> FFN hand-off.
    auto rescale=[&](int index) {
        check(kernels_.scale(tail_.entry,streams_,bridge.scale+streams*(index-start),n,pool_.errors,s),
              "tail stream scale");
    };
    for (int pass=1;pass<=options_.loop_steps;++pass) {
        const bool second_pass=pass==2;
        const bool scale=second_pass && bridge.scale;
        if (second_pass) {
            if (bridge.rank) {
                check(kernels_.bridge(tail_.entry,streams_,bridge.norm,bridge.a,bridge.b,bridge.gate,
                                  bridge.rank,tail_.work,n,pool_.errors,s),"tail bridge");
            } else copy(streams_,tail_.entry,stride*sizeof(BF));
        }
        int moe=0, ordinal=0;
        for (const Block& block:w_.blocks) {
            const auto& spec=block.layer;
            // Count the whole model on both passes, even before the tail.
            const bool early=spec.ffn=='E' && ordinal++<w_.early_layers;
            const int ffn=spec.index+1;
            const bool ffn_entry=spec.ffn && ffn==start;
            if (second_pass && spec.index<start && !ffn_entry) continue;
            auto next=block.ffn.input(nullptr,data_,scale_);
            Hbm5WideRead second{block.moe.shortcut,block.moe.norm,shortcut_,nullptr,nullptr};
            const auto* shortcut=spec.ffn=='E' ? &second : nullptr;
            const auto* post=spec.ffn ? &next : nullptr;
            if (!second_pass || !ffn_entry) {
                if (scale || (!second_pass && spec.index==start))
                    copy(tail_.entry,streams_,stride*sizeof(BF));
                // Shared-tree b.write slots are private speculative snapshots.
                // The commit kernel reads only the second pass. In-place linear
                // decode and prefill use the existing no-store recurrence mode.
                // DSA writes the same uncommitted positions on both passes.
                const bool frozen=!second_pass && spec.index>=start;
                const auto* writes=frozen && !b.parent_idx ? tail_.skip : b.write;
                if (spec.mixer=='M') {
                    auto a=block.gdp;
                    if(second_pass && a.wo_lanes) {
                        auto* q=static_cast<const uint8_t*>(a.wo_lanes);
                        auto* o=q+gdp_route::plane_bytes;
                        a.qkv_fp8={q,reinterpret_cast<const uint16_t*>(q+HBM5_GDP_PROJECTED*width)};
                        a.wo_fp8={o,reinterpret_cast<const uint16_t*>(o+width*HBM5_GDP_OUTPUT)};
                    }
                    const auto i=spec.cache;
                    const bool single=(!b.prefill || compact_prompt) && i>=gdp_layers-w_.decode_planes;
                    // Dispatch sees one WQ operand. In particular no decoder
                    // kernel can read BF16 WQ on a selected layer.
                    const bool mx=single && a.wo_fp8.data;
                    Hbm5GdpLayer layer{
                        streams_,single?nullptr:a.qkv_gate,a.decay_beta,mx?nullptr:a.output,block.mixer.input(x_),shortcut,
                        block.mixer.update(nullptr,streams_),post,
                        {nullptr,nullptr,a.conv,a.a_log,a.dt_bias,a.norm,nullptr,
                         pool_.state+i*HBM5_GDP_STATE_FLOATS,pool_.history+i*HBM5_GDP_HISTORY_BF16,
                         b.offset,b.read,writes,b.start,pool_.errors,n,b.sequences,pool_.slots,b.explicit_pdl?2:1,
                         state_elements,history_elements,b.parent_idx},nullptr,
                         single?a.qkv_fp8:Hbm5Fp8W{},mx?a.wo_fp8:Hbm5Fp8W{},mx?gdp::decode_mx32:single?gdp::decode_b32:1,
                         a.qkv_alignment,a.db_alignment,a.wo_alignment,uint8_t(!b.prefill || single)};
                    check(!b.prefill && (n==4 || n==8 || (n==16 && b.parent_idx && b.sequences==1)) && !single
                          ? gdp::layer_model_packet(&layer,a.packet,compute_.data(),compute_.size(),s,w_.turbo)
                          : b.short_spans ? hbm5_gdp_layer_grouped(&layer,compute_.data(),compute_.size(),s)
                          : hbm5_gdp_layer(&layer,b.prefill,compute_.data(),compute_.size(),s),"GDP mixer");
                    single_count+=int(layer.qkv_fp8.data!=nullptr);
                } else {
                    auto read=block.mixer.input(x_,data_,scale_);
                    check(b.routed_workspace && kernels_.residual ? kernels_.residual(streams_,nullptr,&read,shortcut,n,s)
                                             : hbm5_wide_ordered(streams_,nullptr,&read,shortcut,n,s,!b.prefill),"DSA input");
                    auto att=block.dsa;
                    if(p8::dsa() && p8::compact(options_.precision=="hyper" && w_.decode_planes>1,bridge.rank)) {
                        auto* d=att.tiled_index_q.scale+512*width/32;
                        att.oct_o={d,d+p8::matrix/2};
                    }
                    attention(att,spec.cache,b,false,{data_,scale_},s);
                    auto write=block.mixer.update(routed_,streams_);
                    check(b.routed_workspace && kernels_.residual ? kernels_.residual(streams_,&write,post,nullptr,n,s)
                                             : hbm5_wide_ordered(streams_,&write,post,nullptr,n,s,!b.prefill),"DSA writer");
                }
                if (scale) {
                    rescale(spec.index);
                    if (post) check(hbm5_wide_ordered(streams_,nullptr,post,nullptr,n,s,!b.prefill),
                                    "scaled FFN read");
                }
                if (trace) copy_trace(trace+spec.index*stride,streams_,stride,s);
            }
            if (!spec.ffn) continue;
            if (ffn_entry) {
                // An FFN-only boundary (e.g. suffix 60..71) crosses the
                // short MoE path. The router input comes from BEFORE the
                // preceding mixer. Preserve it independently of the residual.
                const size_t channels=size_t(n)*width;
                if (!second_pass) {
                    copy(tail_.entry,streams_,stride*sizeof(BF));
                    if (shortcut) copy(tail_.shortcut,shortcut_,channels*sizeof(BF));
                    if (!bridge.rank) {
                        copy(tail_.data,data_,channels);
                        copy(tail_.scale,scale_,channels/32);
                    }
                } else {
                    if (shortcut) copy(shortcut_,tail_.shortcut,channels*sizeof(BF));
                    if (bridge.rank)
                        check(hbm5_wide_ordered(streams_,nullptr,post,nullptr,n,s,!b.prefill),
                              "bridge FFN read");
                    else {
                        copy(data_,tail_.data,channels);
                        copy(scale_,tail_.scale,channels/32);
                    }
                }
            }
            if (scale) copy(tail_.entry,streams_,stride*sizeof(BF));
            if (spec.ffn=='E') {
                const bool tail=ffn>=start;
                const bool save=tail && tail_.reuse;
                const bool prune=options_.precision=="hyper";
                Hbm5RouteScope routing({
                    b.prefill ? 1:n/b.sequences,early ? 10 : prune ? options_.submoe_k_root:0,
                    early ? w_.early_spec : options_.submoe_k_spec,
                    early ? 1.f : options_.submoe_mass, early ? 0.f : options_.submoe_tau_cold,
                    second_pass && bridge.bias ? bridge.bias+moe*expert_count:nullptr,
                    save ? tail_.reuse+size_t(moe)*n*active_experts:nullptr,
                    !save ? 0 : !second_pass ? 1 : options_.loop_reuse_experts=="auto" ? 2:3,
                    prune && b.routed_workspace && b.parent_idx ? b.position : nullptr,
                    prune && !early && ordinal>=9 && n==8 && b.sequences==1 && options_.submoe_k_spec==5 &&
                        options_.loop_steps==1 && p8::leaf()?4:0,
                    options_.submoe_beta});
                if (tail) ++moe;
                auto write=block.ffn.update(nullptr,streams_);
                const bool short_input=b.short_spans || (b.prefill && n>=17 && n<=64);
                if(p8::compact(prune && w_.decode_planes>1,w_.loop.rank) && p8::shared(spec.index) &&
                   ((!b.prefill && n==8 && b.sequences==1) ||
                    (compact_prompt && ((n+7)&~7)<=limit_ && compute_.size()>=hbm5_moe_workspace_bytes(8)))) {
                    auto weights=block.moe.tiled;
                    auto* a=weights.shared.w2.scale+p8::matrix/32;
                    weights.shared={{a,a+p8::matrix/2},{a+p8::plane,a+p8::plane+p8::matrix/2}};
                    if(compact_prompt) {
                        // Only read initialized activations. The last output CTA
                        // and the router both mask the padded rows.
                        const int pad=(-n)&7;
                        if(pad) {
                            check(cudaMemsetAsync(shortcut_+n*width,0,pad*width*sizeof(BF),s),"shortcut tail");
                            check(cudaMemsetAsync(data_+n*width,0,pad*width,s),"shared tail");
                            check(cudaMemsetAsync(scale_+n*(width/32),127,pad*(width/32),s),"scale tail");
                        }
                        for(int i=0;i<n;i+=8) {
                            int rows=std::min(8,n-i);
                            auto plan=hbm5_route_plan;
                            plan.tree_width=-rows;
                            // Tail IDs use the unpadded prompt stride on both passes.
                            if(plan.reuse_ids) plan.reuse_ids+=size_t(i)*active_experts;
                            plan.k_spec=early ? 10:6;
                            plan.k_root=i+rows==n ? 10:plan.k_spec;
                            Hbm5RouteScope tile(plan);
                            auto dst=write;
                            dst.streams_out=streams_+i*streams*width;
                            Hbm5Mx8 in{data_+i*width,scale_+i*(width/32)};
                            check(p9_moe(shortcut_+i*width,in,weights,dst,nullptr,nullptr,8,compute_.data(),
                                         s,block.moe.source_alignment,options_.loop_steps==1,true),"short compact MoE");
                        }
                    } else if(p8::up())check(p9_moe(shortcut_,ffn_input,weights,write,nullptr,nullptr,n,
                          b.routed_workspace?b.routed_workspace:compute_.data(),s,block.moe.source_alignment,options_.loop_steps==1,true),"tensor router and latent projections");
                    else check(hbm5_moe_fused_split17(shortcut_,&ffn_input,&weights,block.moe.packed_gate,&write,n,
                          b.routed_workspace?b.routed_workspace:compute_.data(),b.routed_workspace?routed_bytes:compute_.size(),
                          s,block.moe.source_alignment),"compact shared FFN");
                } else check(b.routed_workspace ?
                        hbm5_moe_fused_split17(shortcut_,&ffn_input,&block.moe.tiled,
                              block.moe.packed_gate,&write,n,b.routed_workspace,
                              routed_bytes,s,block.moe.source_alignment)
                      : short_input && w_.fast_moe ?
                        hbm5_moe_fused_short_bf8(shortcut_,&ffn_input,&block.moe.tiled,&write,n,
                        compute_.data(),compute_.size(),s,block.moe.source_alignment,b.short_spans)
                      : short_input ? hbm5_moe_fused_short(shortcut_,&ffn_input,&block.moe.tiled,
                      nullptr,{},block.moe.w.shared.w1,&write,n,
                      compute_.data(),compute_.size(),s,block.moe.source_alignment,b.short_spans)
                      : moe_entry(w_,block.moe,shortcut_,&ffn_input,nullptr,nullptr,&write,n,
                      compute_.data(),compute_.size(),s,!b.prefill),"latent MoE and wide writer");
            } else {
                auto dense=b.prefill ? hbm5_dense_ffn_ordered:hbm5_dense_ffn_tiled;
                const bool compact=p8::compact(options_.precision=="hyper" && w_.decode_planes>1,w_.loop.rank);
                check(compact && ((!b.prefill && n<=16) || (b.prefill && n<=64 && !b.short_spans)) ?
                      p8_dense(ffn_input,block.oct_dense,routed_,n,compute_.data(),compute_.size(),s) :
                      b.short_spans || (b.prefill && n>=17 && n<=64) ?
                      hbm5_dense_short_mx(&ffn_input,&block.tiled_dense,routed_,n,
                      compute_.data(),compute_.size(),s,b.short_spans) :
                      b.prefill && n>64 ? hbm5_dense_long_mx(&ffn_input,&block.tiled_dense,routed_,n,
                      compute_.data(),compute_.size(),s) :
                      w_.fast_dense && !b.prefill && n<=8 ?
                          hbm5_dense_single8(ffn_input,block.tiled_dense,routed_,n,
                                             compute_.data(),compute_.size(),s) :
                      w_.fast_dense && !b.prefill && n<=256 ?
                          hbm5_dense_wide8(ffn_input,block.tiled_dense,routed_,n,
                                          compute_.data(),compute_.size(),s) :
                      !compact && !b.prefill && n<=48 && !(n&3) ?
                          hbm5_dense_octets(ffn_input,block.tiled_dense,block.oct_dense,routed_,n,
                                            compute_.data(),compute_.size(),s) :
                      dense(&ffn_input,b.prefill ? &block.dense:&block.tiled_dense,routed_,n,12288,
                      compute_.data(),compute_.size(),s,!b.prefill),"dense FFN");
                auto write=block.ffn.update(routed_,streams_);
                check(hbm5_wide_ordered(streams_,&write,nullptr,nullptr,n,s,!b.prefill),"dense FFN writer");
            }
            if (scale) rescale(ffn);
            if (trace) copy_trace(trace+ffn*stride,streams_,stride,s);
        }
    }
    Hbm5WideRead final{w_.final_read,w_.final_norm,hidden,nullptr,nullptr};
    check(hbm5_wide_ordered(streams_,nullptr,&final,nullptr,n,s,!b.prefill),"final read");
    if (!b.explicit_pdl) gdp_counts_.add(b.prefill,w_.turbo,single_count,n);
}

void Network::mtp(const Batch& b,const int32_t* ids,const BF* input,BF* output,
                  cudaStream_t s,Images images,const MtpTrace* trace,const int* last_rows,int depth,const uint8_t* use_think_step) {
    validate(b,false);
    if (last_rows && (trace || !output || b.prefill || b.branch_table))
        throw std::invalid_argument("invalid folded MTP tail");
    int n=b.tokens;
    const size_t elems=size_t(n)*width;
    const auto& overlay=w_.overlay;
    if (depth<0 || depth>=(overlay.mode==1?6:overlay.mode==3?8:1) ||
        (depth && (b.prefill || last_rows)) ||
        (b.tree_ancestors && ((!b.tree_stride && (depth<1 || depth>2)) || last_rows || !output)))
        throw std::invalid_argument("invalid MTP adapter depth");
    const auto* step=overlay.mode?&overlay.steps[depth]:nullptr;
    Draft d=w_.draft;
    if (step) {
        d.norm_e=step->norm_e;
        d.norm_h=step->norm_h;
        d.norm=step->norm_out;
        d.moe.w.router_bias=d.moe.tiled.router_bias=step->bias;
    }
    // The fused readers use the same BF16 rounding points and T=1 RMS order.
    // Keep the general path for prefill, image maps, traces and cache-only calls.
    const bool fused=!b.prefill && !trace && output &&
                     !images.map && !images.features && images.count==0;
    if (!overlay.dual || !fused) use_think_step=nullptr;
    float* bias=use_think_step?step_bias_.data<float>():nullptr;
    if (bias) d.moe.w.router_bias=d.moe.tiled.router_bias=bias;
    Hbm5Mx8 embedding{data_,scale_};
    if (fused) {
        check(step ? g4_pair_mx(ids,w_.embedding,input,d.norm_e,d.norm_h,pair_,data_,scale_,n,pool_.errors,s,use_think_step,step->bias,bias)
                   : mtp_pair_mx(ids,w_.embedding,input,d.norm_e,d.norm_h,data_,scale_,n,pool_.errors,s),
              "MTP pair norms and MXFP8");
    } else {
        check(embed_mtp(ids,w_.embedding,input,d.norm_e,d.norm_h,pair_,n,images,pool_.errors,s,!b.prefill),
              "MTP norms and concat");
        embedding=quant(pair_,n,2*width,s);
    }
    if (trace) copy_mx(trace->embed_mx,embedding,2*elems,s);
    const bool compressed=d.oct_linear.scale==d.oct_linear.data+width*width;
    if(compressed && !b.prefill) {
        check(p9_project(embedding,d.oct_linear,residual_,n,6144,s),"compact MTP");
    } else if (!b.prefill && w_.fast_dense && n<=8)
        check(hbm5_mx8_single8(embedding,d.tiled_linear,residual_,n,width,2*width,s),
              "single-tile MTP projection");
    else if (!b.prefill && w_.fast_dense && n<=256)
        check(hbm5_mx8_wide8(embedding,d.tiled_linear,residual_,n,width,2*width,s),
              "multi-octet MTP projection");
    else if (!b.prefill && (n<=8 || (n<=48 && !(n&1))))
        check(hbm5_mtp_octet(embedding,d.oct_linear,residual_,n,s),"MTP projection by K octet");
    else
        mx(embedding,d.linear,d.tiled_linear,residual_,n,width,2*width,s,!b.prefill,b.short_spans);
    if (step) {
        auto rc=overlay.mode>=3 ? kernels_.adapter(pair_,step->a,step->b,shared_,residual_,n,s,256,use_think_step)
                                : g4_lora(pair_,step->a,step->b,shared_,residual_,n,s);
        check(rc,"MTP step low-rank residual");
    }
    Hbm5Mx8 a{data_,scale_};
    if (fused) {
        check(mtp_norm_mx(residual_,d.attn_norm,x_,data_,scale_,n,s),"MTP attention RMS and MXFP8");
    } else {
        rms(residual_,d.attn_norm,x_,n,s,!b.prefill);
        a=quant(x_,n,width,s);
    }
    if (trace) {
        copy_trace(trace->norm_pair,pair_,2*elems,s);
        copy_trace(trace->linear,residual_,elems,s);
        copy_trace(trace->attention_input,x_,elems,s);
        copy_mx(trace->attention_mx,a,elems,s);
    }
    attention(d.attention,dsa_layers,b,!output,a,s);
    if (!output) return;
    if (trace) {
        copy_trace(trace->attention,routed_,elems,s);
        copy_trace(trace->q,q_,size_t(n)*4096,s);
        copy_trace(trace->k,k_,size_t(n)*256,s);
        copy_trace(trace->v,v_,size_t(n)*256,s);
        copy_trace(trace->pre_wo,pre_wo_,size_t(n)*4096,s);
        copy_mx(trace->wo_mx,{data_,scale_},size_t(n)*4096,s);
    }
    // Refresh every committed shifted K/V row, but only the final
    // query of each sequence feeds the next round's first MTP proposal.
    auto* residual=last_rows?pair_:residual_;
    Hbm5Mx8 shared{data_,scale_};
    if (fused) {
        n=last_rows?b.sequences:n;
        check(mtp_ffn_mx(last_rows,residual_,routed_,d.moe.norm,d.ffn_norm,residual,
                         shortcut_,data_,scale_,b.tokens,n,pool_.errors,s),"MTP FFN norms and MXFP8");
    } else {
        auto* attention_out=routed_;
        if (last_rows) {
            attention_out=pair_+b.sequences*width;
            check(gather_mtp_tail(last_rows,residual_,routed_,residual,attention_out,n,b.sequences,
                                  pool_.errors,s),"compact folded MTP rows");
            n=b.sequences;
        }
        rms(residual,d.moe.norm,shortcut_,n,s,!b.prefill);
        check(residual_add(residual,attention_out,nullptr,residual,n,s),"MTP attention residual");
        if (trace) copy_trace(trace->post,residual,elems,s);
        rms(residual,d.ffn_norm,x_,n,s,!b.prefill);
        shared=quant(x_,n,width,s);
    }
    if (trace) {
        copy_trace(trace->input,x_,elems,s);
        copy_trace(trace->shortcut,shortcut_,elems,s);
        copy_mx(trace->input_mx,shared,elems,s);
    }
    if(compressed && !b.prefill && (n==1 || n==2 || n==4 || n==8)) {
        if(compute_.size()<hbm5_moe_workspace_bytes(std::max(n,2)))throw std::logic_error("draft workspace");
        auto w=d.moe.tiled;
        auto* a=w.shared.w2.scale+p8::matrix/32;
        w.shared={{a,a+p8::matrix/2},{a+p8::plane,a+p8::plane+p8::matrix/2}};
        check(p9_moe(shortcut_,shared,w,{},routed_,shared_,n,compute_.data(),s,d.moe.source_alignment,false,false),"MTP top ten");
    } else check(moe_entry(w_,d.moe,shortcut_,&shared,
          routed_,shared_,nullptr,n,compute_.data(),compute_.size(),s,!b.prefill),"MTP latent MoE");
    if (trace) {
        copy_trace(trace->routed,routed_,elems,s);
        copy_trace(trace->shared,shared_,elems,s);
    }
    if (fused) {
        check(mtp_final_rms(residual,routed_,shared_,d.norm,output,n,s,use_think_step),"MTP FFN residual and RMS");
    } else {
        check(residual_add(residual,routed_,shared_,residual,n,s),"MTP FFN residual");
        rms(residual,d.norm,output,n,s,!b.prefill);
    }
}

void Network::remember(const int* ids,const BF* h,const int* slots,const int* positions,
                       BF* ring,int rows,cudaStream_t s,Images images) {
    const auto& v=w_.overlay;
    if (v.mode!=4 || rows>limit_) throw std::logic_error("invalid LiteTree ring update");
    check(lite_write(ids,w_.embedding,h,v.fuse,v.in,slots,positions,x_,shared_,ring,
                     rows,images,pool_.errors,s),"commit LiteTree features");
}
void Network::lite_anchor(const int* slots,const Sequence* seq,const BF* ring,
                          BF* context,int batch,cudaStream_t s) {
    const auto& v=w_.overlay;
    if (v.mode!=4 || batch>limit_) throw std::logic_error("invalid LiteTree context");
    check(lite_context(slots,seq,ring,v.conv,v.query,v.lag_bias,v.out,x_,shared_,shortcut_,
                       context,batch,s),"causal LiteTree context");
}

void Network::lite(const int32_t* ids,const BF* anchor,const BF* z0,const BF* parent,
                   BF* out,int rows,int depth,cudaStream_t s,const BF* context,int fan) {
    const auto& v=w_.overlay;
    if (v.mode==4) {
        if (rows<1 || rows>limit_ || depth<1 || depth>=wide_steps)
            throw std::invalid_argument("invalid LiteTree-v2 depth");
        const auto& step=v.lite[depth-1];
        check(kernels_.lite(ids,w_.embedding,anchor,z0,context,parent,step.mix,v.down,v.up,
                      step.gate,step.norm,x_,shared_,reinterpret_cast<float*>(pair_),
                      out,rows,fan,pool_.errors,s),"LiteTree-v2 residuals");
        return;
    }
    if (w_.overlay.mode!=2 || rows<1 || rows>limit_ || depth<1 || depth>5)
        throw std::invalid_argument("invalid LiteTree step");
    const auto& x=w_.overlay.lite[depth-1];
    // Reuse disjoint scratch. The unit parent has width FP32 values per row,
    // exactly the size of a BF16 MTP pair. No attention or MoE at d>0.
    check(g4_lite(ids,w_.embedding,anchor,z0,parent,x.mix,w_.overlay.trunk,x.up,x.gate,x.norm,
                  x_,shared_,reinterpret_cast<float*>(pair_),out,rows,pool_.errors,s),"LiteTree drafter");
}

void Network::logits(const BF* hidden,int n,float* out,cudaStream_t s) {
    if (n<1 || n>limit_) throw std::invalid_argument("logit shape");
    check(project_vocabulary(w_.vocabulary_head,hidden,n,out,compute_.data(),compute_.size(),
                             nullptr,1,nullptr,s),"full vocabulary projection");
}
void Network::draft_logits(const BF* hidden,int n,float* out,cudaStream_t s) {
    if (n<1 || n>limit_) throw std::invalid_argument("draft logit shape");
    const auto x=quant(hidden,n,width,s);
    const auto& v=w_.vocabulary_head;
    if (v.columns==shortlist)
        check(project_draft(x,v.draft,out,n,s),"tiled MXFP8 draft shortlist");
    else {
        if (!kernels_.head || v.columns!=wide_shortlist)
            throw std::logic_error("unsupported draft vocabulary");
        check(kernels_.head(x,v.draft,out,n,s,v.columns,v.packed4),"tiled wide draft shortlist");
    }
}
void Network::target_logits(const BF* hidden,int n,float* out,Sampling sampling,int stride,
                            cudaStream_t s) {
    if (n<1 || n>limit_ || n>max_batch*verify || n!=sampling.batch*sampling.branches*stride)
        throw std::invalid_argument("target logit shape");
    check(project_vocabulary(w_.vocabulary_head,hidden,n,out,compute_.data(),compute_.size(),
                             &sampling,stride,vocab_counts_.data<VocabStats>(),s),
          "target vocabulary projection");
}
} // namespace hbm5::native
