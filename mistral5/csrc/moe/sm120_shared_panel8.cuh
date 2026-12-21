#pragma once
// One eight-row QMMA center grid for the shared W1 projection.
// The other 32 or 64 CTAs compute the existing FP32 router and BF16 bottleneck.
namespace shared18 {
constexpr int P=8;
__global__ void input(const bf* shortcut,const float* gate,const bf* down,float* logits,bf* latent,
                      uint8_t* q,uint8_t* sq,mxwide::Call a) {
    const int inputs=(a.rows+P-1)/P*(experts/16);
    const int tile=blockIdx.x;
    if(tile<inputs){
        bf_panel<P,false>(shortcut,gate,down,tile%(experts/16),tile/(experts/16)*P,
                          a.rows,logits,latent,q,sq,nullptr);
        return;
    }
    const int unit=tile-inputs;
    centeroct::panel<width,true,16>(a,unit);
    {
        __syncthreads();
        const int t=threadIdx.x/32;
        if(t<a.rows) mxwide::mx_selected<width,true,16>(a,unit*a.rows+t);
    }
}
} // namespace shared18
