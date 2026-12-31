// SPDX-License-Identifier: MIT
#pragma once
#include "../../../common/tf_plan.h"

namespace tfturn {
// The v2 endpoint pads to 16 s. The GroupNorm statistics cover all 51,199
// frames, but the frames after the clip see only zeros and are equal. Compute
// one of them and count it once per silent frame. The later convolutions and
// the row-local encoder use a prefix. Attention sees valid keys only.
// Keep enough rows for BOTH lengths. E.g. 16,000 samples yield 49 encoder
// keys but 50 pooled queries, and 40,960 samples yield 127 keys and 128 queries.
constexpr int full = 799;
constexpr std::array<int, 8> widths{64, 128, 160, 192, 256, 320, 384, 448};

inline int width_for(float samples) {
    if (!(samples >= 400 && samples <= widths.back() * 320) ||
        samples != float(int(samples))) return 0;
    for (int rows : widths)
        if (samples <= rows * 320) return rows;
    return 0;
}

// A prefix stands for the whole input only if nothing follows the clip.
inline bool silent_after(const float* audio, int samples) {
    return std::all_of(audio + samples, audio + 256000, [](float x) { return x == 0; });
}

// Verify the original schedule before specializing a private copy. The
// caller then validates memory extents again using the shortened dimensions.
inline bool make_prefix(std::vector<v02::Dispatch>& ops, int width) {
    if (ops.size() != 184 ||
        std::find(widths.begin(), widths.end(), width) == widths.end()) return false;
    bool ok = true;
    std::unordered_map<uint32_t,int> writer{{0,-2}};
    int cursor = 0;
    auto node = [&](v02::Step original, std::initializer_list<int> inputs) -> v02::Step& {
        auto& d = ops.at(cursor);
        if (d.step.op != original.op || d.step.count != original.count ||
            !std::equal(d.step.p, d.step.p+16, original.p)) ok = false;
        int j = 0;
        for (int ref : inputs) {
            const auto s = d.sources[j++];
            auto it = writer.find(s.offset);
            if (ref == -1 ? !s.weight : s.weight || it == writer.end() || it->second != ref)
                ok = false;
        }
        writer[d.output] = cursor++;
        return d.step;
    };
    constexpr int eps = 925353388; // FP32 bits for 1e-5, as in the packer.
    node({12,256000,{1,256000,256001,0}}, {-2});
    node({12,1,{1,1,256001,256000}}, {-2});
    node({24,1,{1,0,10,3,3,3,3,2,2,5,2,2,2,2,2,2}}, {1});
    auto& first=node({7,51199*512,{1,256000,1,51199,1,512,1,10,1,5,0,0,1}}, {0,-1,-1});
    auto& time_norm=node({18,51199*512,{51199,512}}, {3,-1,-1});

    // Backpropagate the exact receptive field through the six stride-2 layers.
    int rows[7] = {};
    rows[6] = width;
    for (int i=5;i>=0;--i) rows[i]=2*rows[i+1]+(i<4);
    // The last of these frames starts after width * 320 samples.
    first.p[3]=rows[0];
    first.count=rows[0]*512;
    time_norm={18,rows[0]*512,{rows[0],512,51199}};
    int m=51199;
    node({6,m*512,{1}}, {4}).count=rows[0]*512;
    for (int i=0;i<6;++i) {
        const int k=i<4 ? 3 : 2;
        const int n=(m-k)/2+1;
        auto& conv=node({7,n*512,{1,m,1,n,512,512,1,k,1,2,0,0,1}}, {cursor-1,-1,-1});
        conv.p[1]=rows[i];
        // Preserve the original cuBLASLt M/N/K for every retained GEMM.
        // Using just rows[i+1] can introduce a new split-K tail. Keep the
        // complete last contributing chunk (see Engine::batch_rows).
        // im2col zero-extends beyond p[1]. The extra outputs are discarded
        // by the activation or the feature mask before any time mixing.
        const int chunk = ((1 << 20) / (k*512) / 16) * 16;
        const int retained = std::min(n, ((rows[i+1]+chunk-1)/chunk)*chunk);
        conv.p[3]=retained;
        conv.count=retained*512;
        // The last convolution is a single 799-row GEMM. Keep all its
        // rows for the 512 -> 768 projection. Norm here is row-local.
        node({6,n*512,{1}}, {cursor-1}).count=(i==5 ? n : rows[i+1])*512;
        m=n;
    }
    auto linear=[&](int from,int in,int out) {
        node({3,full*out,{full,in,out}}, {from,-1,-1})={3,width*out,{width,in,out}};
    };
    auto norm=[&](int d) {
        node({4,full*d,{full,d,0,0,eps}}, {cursor-1,-1,-1})={4,width*d,{width,d,0,0,eps}};
    };
    constexpr int D=768, F=full*D;
    const int P=width*D;
    auto residual=[&](int from) {
        node({5,F,{F}}, {from,cursor-1})={5,P,{P}};
        norm(D);
    };
    node({4,full*512,{full,512,0,0,eps}}, {17,-1,-1});
    node({3,F,{full,512,D}}, {18,-1,-1});
    node({25,F,{D,0}}, {19,2}).count=P;
    // Above valid length the input of the padded positional convolution is
    // identically zero. Implicit right padding therefore gives the same prefix.
    node({7,F+D,{1,full,1,full+1,D,D,1,128,1,1,0,64,16}}, {20,-1,-1})=
         {7,P+D,{1,width,1,width+1,D,D,1,128,1,1,0,64,16}};
    node({12,F,{1,F,F+D,0}}, {21})={12,P,{1,P,P+D,0}};
    node({6,F,{1}}, {22}).count=P;
    residual(20);
    for (int i=0;i<12;++i) {
        const int x=cursor-1;
        for (int j=0;j<3;++j) linear(x,D,D);
        node({9,F,{full,full,12,12,64,0,1}}, {x+1,x+2,x+3,2})=
             {9,P,{width,width,12,12,64,0,1}};
        linear(cursor-1,D,D);
        residual(x);
        const int y=cursor-1;
        linear(y,D,3072);
        node({6,full*3072,{1}}, {cursor-1}).count=width*3072;
        linear(cursor-1,3072,D);
        residual(y);
    }
    linear(169,D,256);
    node({6,full*256,{4}}, {170}).count=width*256;
    linear(171,256,1);
    // Pool in the original 799-row coordinate system.
    node({24,1,{0,256000,full}}, {1});
    node({25,full,{1,1}}, {172,173}).count=width;
    node({13,full,{full}}, {174})={13,width,{width}};
    node({14,D,{full,D,1}}, {169,175}).p[0]=width;
    node({3,256,{1,D,256}}, {176,-1,-1});
    node({4,256,{1,256,0,0,eps}}, {177,-1,-1});
    node({6,256,{1}}, {178});
    node({3,64,{1,256,64}}, {179,-1,-1});
    node({6,64,{1}}, {180});
    node({3,1,{1,64,1}}, {181,-1,-1});
    node({6,1,{5}}, {182});
    return ok && static_cast<std::size_t>(cursor)==ops.size();
}

inline bool matches(const v02::Plan& plan) {
    if (plan.input_bytes != 256001 * sizeof(float) || plan.output_bytes != sizeof(float) ||
        plan.dispatches.size() != 184 || plan.output_offset != plan.dispatches.back().output ||
        (plan.dispatches[4].sources[0].offset & 15)) return false;
    auto copy = plan.dispatches;
    return make_prefix(copy, widths.front());
}
} // namespace tfturn
