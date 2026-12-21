#pragma once
#include "gdp.h"

// Topological eight-node verify keeps one prefix for all node paths. After
// node j, at most min(j+1,7-j) old states are still parents of future nodes.
// Four register banks are therefore sufficient for every possible tree.
namespace hbm5::gdp {
struct TreePlan {
    int8_t source[8], save[8];
    int8_t taps[8][3];  // oldest first, -3..-1 refer to prefix history

    __host__ __device__ bool prepare(const int8_t* parent) {
        if (parent[0]!=-1) return false;
        unsigned last=0;
        for (int i=1;i<8;++i) {
            int p=parent[i];
            if (unsigned(p)>=unsigned(i)) return false;
            last=(last&~(15u<<(4*p))) | (unsigned(i)<<(4*p));
        }
        unsigned live=0;
        for (int i=0;i<8;++i) {
            int p=parent[i];
            int slot=i ? save[p] : 0;
            source[i]=int8_t(slot);
            if (i && int((last>>(4*p))&15u)==i) live&=~(1u<<slot);
            int bank=-1;
            if ((last>>(4*i))&15u) {
                bank=!(live&1) ? 0 : !(live&2) ? 1 : !(live&4) ? 2 : 3;
                if (live&(1u<<bank)) return false;
                live|=1u<<bank;
            }
            save[i]=int8_t(bank);
            taps[i][2]=int8_t(p);
            taps[i][1]=i ? taps[p][2] : int8_t(-2);
            taps[i][0]=i ? taps[p][1] : int8_t(-3);
        }
        return !live;
    }
};
} // namespace hbm5::gdp
