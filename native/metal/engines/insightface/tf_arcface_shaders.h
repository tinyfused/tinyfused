// SPDX-License-Identifier: MIT
// Buffalo L FP32 replay. The caller specializes each pass at pipeline creation.
#pragma once
namespace arcface {
constexpr const char* shaders = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int H [[function_constant(0)]];
constant int D [[function_constant(1)]];
constant int M [[function_constant(2)]];
constant int First [[function_constant(3)]];

kernel void rgb(device const float* x, device const float4* w, device const float4* b,
                device const float4* s, device float4* out, uint idx [[thread_position_in_grid]]) {
    int pixel=idx/16, c=idx%16;
    int y=pixel/112, col=pixel%112;
    float4 v=0;
    #pragma unroll
    for(int r=0;r<3;r++) {
        int i=y+r-1;
        #pragma unroll
        for(int p=0;p<3;p++) {
            int j=col+p-1;
            if(i>=0 && i<112 && j>=0 && j<112) {
                int src=(i*112+j)*3;
                #pragma unroll
                for(int l=0;l<3;l++)
                    v=fma(float4(x[src+l]),w[((r*3+p)*3+l)*16+c],v);
            }
        }
    }
    v+=b[c];
    out[idx]=select(v,v*s[c],v<0.f);
}

// Separable F(4,3) on the first two stages and F(2,3) on the smaller maps.
inline void forward(thread const float* b, thread float* a) {
    a[0]=4*b[0]-5*b[2]+b[4];
    a[1]=b[3]+b[4]-4*(b[1]+b[2]);
    a[2]=b[4]-b[3]+4*(b[1]-b[2]);
    a[3]=b[4]-b[2]+2*(b[3]-b[1]);
    a[4]=b[4]-b[2]+2*(b[1]-b[3]);
    a[5]=4*b[1]-5*b[3]+b[5];
}
inline void forward(thread const float4* b, thread float4* a) {
    a[0]=b[0]-b[2]; a[1]=b[1]+b[2]; a[2]=b[2]-b[1]; a[3]=b[1]-b[3];
}
inline void inverse(thread const float* b, thread float* a) {
    a[0]=b[0]+(b[1]+b[2])+(b[3]+b[4]);
    a[1]=b[1]-b[2]+2*(b[3]-b[4]);
    a[2]=b[1]+b[2]+4*(b[3]+b[4]);
    a[3]=b[1]-b[2]+8*(b[3]-b[4])+b[5];
}
inline void inverse(thread const float4* b, thread float4* a) {
    a[0]=b[0]+b[1]+b[2]; a[1]=b[1]-b[2]-b[3];
}

template<class T, int S>
kernel void enter(device const T* u, device const T* gain, device const T* bias,
                  device T* v, uint id [[thread_position_in_grid]]) {
    constexpr int L=S-2;
    int side=(H+L-1)/L, tile=id/D, c=id%D;
    int x=L*(tile%side), y=L*(tile/side);
    T a[S][S];
    #pragma unroll
    for(int i=0;i<S;i++) {
        T t[S];
        #pragma unroll
        for(int j=0;j<S;j++) {
            int r=y+i-1, s=x+j-1;
            T z=0;
            if(r>=0 && r<H && s>=0 && s<H) {
                z=u[(r*H+s)*D+c];
                if(First) z=fma(gain[c],z,bias[c]);
            }
            t[j]=z;
        }
        forward(t,a[i]);
    }
    #pragma unroll
    for(int j=0;j<S;j++) {
        T col[S], dest[S];
        #pragma unroll
        for(int i=0;i<S;i++) col[i]=a[i][j];
        forward(col,dest);
        #pragma unroll
        for(int i=0;i<S;i++) v[((i*S+j)*M+tile)*D+c]=dest[i];
    }
}
template<class T, int S>
kernel void leave(device const T* u, device const T* other, device const T* bias,
                  device T* v, uint id [[thread_position_in_grid]]) {
    constexpr int L=S-2;
    int side=(H+L-1)/L, tile=id/D, c=id%D;
    int x=L*(tile%side), y=L*(tile/side);
    T a[S][L];
    #pragma unroll
    for(int i=0;i<S;i++) {
        T t[S];
        #pragma unroll
        for(int j=0;j<S;j++) t[j]=u[((i*S+j)*M+tile)*D+c];
        inverse(t,a[i]);
    }
    #pragma unroll
    for(int j=0;j<L;j++) {
        T col[S], dest[L];
        #pragma unroll
        for(int i=0;i<S;i++) col[i]=a[i][j];
        inverse(col,dest);
        #pragma unroll
        for(int i=0;i<L;i++) {
            if(x+j>=H || y+i>=H) continue;
            int idx=((y+i)*H+x+j)*D+c;
            T z=dest[i]+bias[c];
            v[idx]=First ? select(z,z*other[c],z<0.f) : z+other[idx];
        }
    }
}
#define TRANSFORM(NAME,F,T,S) template [[host_name(NAME)]] kernel void F<T,S>(device const T*,device const T*,device const T*,device T*,uint);
TRANSFORM("enter4",enter,float,6)
TRANSFORM("leave4",leave,float,6)
TRANSFORM("enter2",enter,float4,4)
TRANSFORM("leave2",leave,float4,4)

// Each SIMD group owns R x C 8x8 tiles.
constant int Rows [[function_constant(4)]];
constant int N [[function_constant(5)]];
constant int K [[function_constant(6)]];
template<int R, int C>
kernel void product(device const float* x, device const float* w, device float* y,
                    uint3 gid [[threadgroup_position_in_grid]]) {
    uint col=gid.x*C*8, row=gid.y*R*8, group=gid.z;
    simdgroup_float8x8 acc[R][C];
    #pragma unroll
    for(uint i=0;i<R;i++)
        for(uint j=0;j<C;j++)
            acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    #pragma clang loop unroll_count(2)
    for(uint t=0;t<K;t+=8) {
        simdgroup_float8x8 a[R];
        simdgroup_float8x8 b[C];
        #pragma unroll
        for(uint i=0;i<R;i++) simdgroup_load(a[i],x+(group*Rows+row+8*i)*K+t,K);
        #pragma unroll
        for(uint j=0;j<C;j++) simdgroup_load(b[j],w+(group*N+col)*K+t*C*8+j*64,8);
        #pragma unroll
        for(uint i=0;i<R;i++)
            for(uint j=0;j<C;j++) simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
    }
    #pragma unroll
    for(uint i=0;i<R;i++)
        for(uint j=0;j<C;j++) simdgroup_store(acc[i][j],y+(group*Rows+row+8*i)*N+col+8*j,N);
}
#define PRODUCT(NAME,R,C) template [[host_name(NAME)]] kernel void product<R,C>(device const float*,device const float*,device float*,uint3);
PRODUCT("wide",2,4)
PRODUCT("small",1,4)
PRODUCT("panel",1,8)

// Stride two samples a 3x3 neighbourhood and a matching shortcut pixel.
// Both branches become one matrix multiplication along the joined K axis.
kernel void gather(device const float4* u, device const float4* skip, device float4* v,
                   uint id [[thread_position_in_grid]]) {
    int width=K/4, row=id/width, j=id%width;
    int y=row/H*2, x=row%H*2;
    int d=N/4, p=width-9*d;
    float4 t=0;
    if(j>=9*d) t=skip[(y*2*H+x)*p+j-9*d];
    else {
        y+=j/(3*d)-1;
        x+=j/d%3-1;
        if(y>=0 && x>=0) t=u[(y*2*H+x)*d+j%d];
    }
    v[id]=t;
}
kernel void down(device const float* x, device const float* w, device const float* b,
                 device float* y, uint2 gid [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]]) {
    int row=min(int(gid.y)*16,Rows-16), col=int(gid.x)*32;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for(int i=0;i<2;i++)
        for(int j=0;j<4;j++) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    #pragma clang loop unroll_count(2)
    for(int t=0;t<K;t+=8) {
        simdgroup_float8x8 a[2],d[4];
        #pragma unroll
        for(int i=0;i<2;i++) simdgroup_load(a[i],x+(row+i*8)*K+t,K);
        #pragma unroll
        for(int j=0;j<4;j++) simdgroup_load(d[j],w+col*K+t*32+j*64,8);
        #pragma unroll
        for(int i=0;i<2;i++)
            for(int j=0;j<4;j++) simdgroup_multiply_accumulate(acc[i][j],a[i],d[j],acc[i][j]);
    }
    // SIMD matrix fragments have no portable lane ordering. Materialize
    // this group's tile before applying the bias and masking the final rows.
    threadgroup float tile[16*32];
    #pragma unroll
    for(int i=0;i<2;i++)
        for(int j=0;j<4;j++) simdgroup_store(acc[i][j],tile+i*8*32+j*8,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(int i=0;i<16;i++) {
        int r=row+i;
        if(r>=int(gid.y)*16) y[r*N+col+lane]=tile[i*32+lane]+b[col+lane];
    }
}
kernel void affine(device const float* x, device const float* s, device const float* t,
                   device float* y, uint i [[thread_position_in_grid]]) {
    y[i]=x[i]*s[i%512]+t[i%512];
}
kernel void projection(device const float4* x, device const float4* w, device float* y,
                       uint row [[threadgroup_position_in_grid]],
                       uint group [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    float4 acc=0;
    for(uint j=group*32+lane;j<6272;j+=128) acc+=w[row*6272+j]*x[j];
    threadgroup float partial[4];
    float sum=simd_sum((acc.x+acc.y)+(acc.z+acc.w));
    if(lane==0) partial[group]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(group==0 && lane==0) y[row]=partial[0]+partial[1]+partial[2]+partial[3];
}
kernel void finish(device const float* x, device const float* b, device const float* s,
                   device const float* t, device float* y, uint i [[thread_position_in_grid]]) {
    y[i]=(x[i]+b[i])*s[i]+t[i];
}
)MSL";
}
