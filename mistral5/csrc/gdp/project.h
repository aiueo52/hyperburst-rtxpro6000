#pragma once
#include "layer.h"

namespace hbm5::gdp {
cudaError_t decode_fp8_tree(const Hbm5GdpArgs* a,cudaStream_t stream);
cudaError_t decode_packet_tree(const Hbm5GdpArgs* a,cudaStream_t stream);
cudaError_t project_input(const Hbm5GdpLayer& layer,const Hbm5GdpArgs& args,void* scratch,
                          unsigned* tickets,cudaStream_t stream,void* packet=nullptr,bool specialized=false);
cudaError_t project_output(const Hbm5GdpLayer& layer,const Hbm5GdpArgs& args,
                           unsigned* tickets,cudaStream_t stream,void* wo_lanes=nullptr);
cudaError_t grouped_input(const Hbm5GdpLayer& layer,const Hbm5GdpArgs& args,void* scratch,
                          unsigned* tickets,cudaStream_t stream);
cudaError_t grouped_output(const Hbm5GdpLayer& layer,const Hbm5GdpArgs& args,
                           unsigned* tickets,cudaStream_t stream);
cudaError_t grouped_core(const Hbm5GdpArgs& args,cudaStream_t stream);
} // namespace hbm5::gdp
