// Compare two independent requests against inline attention, then poison output and staging between replays.
// Build against each revision as for glimmer.cpp. Add -DPROFILE_PREFETCH only on the candidate.
#include "basalt/models/museglimmer/kernels.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace mg=basalt::models::museglimmer;
#define CHECK(x) do { if (!(x)){std::fprintf(stderr,"failed on line %d: %s\n",__LINE__,#x);std::exit(2);} }while(0)
#define CUDA(x) do {cudaError_t rc_=(x); if(rc_!=cudaSuccess){std::fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(rc_));std::exit(3);}}while(0)
template<class T>T* alloc(size_t n){T* p;CUDA(cudaMalloc(&p,n*sizeof(T)));return p;}
constexpr int K=2,H=32,D=128,F=H*D;
constexpr int cell=mg::kv_cell_bytes(mg::KvType::I8,K,D),expanded=K*D*2;
struct Request {
    mg::AttnPrompt a;
    cudaStream_t st{};
    cudaGraph_t g{};
    cudaGraphExec_t exec{};
    float *y=nullptr;
    unsigned char *sk=nullptr,*sv=nullptr;
    size_t plane=0,bytes=0;
    std::vector<float> ref;
    void create(const float* q,const float* gate,const unsigned char* k,const unsigned char* v,int p,int rows) {
        a.q=q;a.gate=gate;a.ld_gate=F;a.pos0=p;
        a.sh.n_head=H;a.sh.n_kv=K;a.sh.hd=D;a.sh.window=0;
        a.kv_type=mg::KvType::I8;a.kv.k=const_cast<unsigned char*>(k);a.kv.v=const_cast<unsigned char*>(v);
        a.kv.cap=p+rows;a.kv.cs=a.kv.vcs=cell;
        plane=size_t(p+rows)*expanded;
        sk=alloc<unsigned char>(plane+256);sv=alloc<unsigned char>(plane+256);
        bytes=size_t(rows)*F*sizeof(float);
        y=alloc<float>(rows*F+64);a.out=y;
        ref.resize(rows*F);
        CUDA(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        mg::attn_prompt(a,rows,st); CUDA(cudaStreamSynchronize(st));
        CUDA(cudaMemcpy(ref.data(),y,bytes,cudaMemcpyDeviceToHost));
        CHECK(std::all_of(ref.begin(),ref.end(),[](float v){return std::isfinite(v);}));
        a.stage_k=sk;a.stage_v=sv;a.stage_bytes=plane;
#ifdef PROFILE_PREFETCH
        a.prefetched=true;
#endif
        mg::attn_prompt(a,rows,st); CUDA(cudaStreamSynchronize(st));
        CUDA(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        mg::attn_prompt(a,rows,st); CUDA(cudaStreamEndCapture(st,&g));
        CUDA(cudaGraphInstantiate(&exec,g,0));
    }
    void replay(int seed) {
        CUDA(cudaMemsetAsync(y,0xff,bytes+256,st));
        CUDA(cudaMemsetAsync(sk,seed,plane+256,st));CUDA(cudaMemsetAsync(sv,seed,plane+256,st));
        CUDA(cudaGraphLaunch(exec,st));
    }
    void check(int seed) {
        CUDA(cudaStreamSynchronize(st));
        std::vector<float> got(ref.size());
        CUDA(cudaMemcpy(got.data(),y,bytes,cudaMemcpyDeviceToHost));
        CHECK(!std::memcmp(got.data(),ref.data(),bytes));
        auto guard=[&](const unsigned char* p,int pattern) {
            std::array<unsigned char,256> dst{};
            CUDA(cudaMemcpy(dst.data(),p,dst.size(),cudaMemcpyDeviceToHost));
            CHECK(std::all_of(dst.begin(),dst.end(),[&](int v){return v==pattern;}));
        };
        guard(reinterpret_cast<const unsigned char*>(y)+bytes,255);guard(sk+plane,seed);guard(sv+plane,seed);
    }
    void describe(int id,int count) {
        size_t nodes=0;CUDA(cudaGraphGetNodes(g,nullptr,&nodes));
        unsigned char bytes_out[EVP_MAX_MD_SIZE];unsigned len=0;
        CHECK(EVP_Digest(ref.data(),bytes,bytes_out,&len,EVP_sha256(),nullptr) && len==32);
        std::printf("%lld,%zu,%d,%zu,%d,%zu,",(long long)a.pos0,ref.size()/F,id,nodes,count,ref.size());
        for(unsigned i=0;i<len;++i)std::printf("%02x",bytes_out[i]);
        std::puts("");
    }
    void destroy() {
        CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(g));CUDA(cudaStreamDestroy(st));
        CUDA(cudaFree(y));CUDA(cudaFree(sk));CUDA(cudaFree(sv));
    }
};
int main() {
    constexpr int max_rows=172, max_len=503000+max_rows, repeats=4;
    std::mt19937 rng(17031);
    auto* k=alloc<unsigned char>(size_t(max_len)*cell);auto* v=alloc<unsigned char>(size_t(max_len)*cell);
    auto* q=alloc<float>(2*max_rows*F);auto* gate=alloc<float>(2*max_rows*F);
    std::vector<unsigned char> data(size_t(max_len)*cell);
    for(auto* p:{k,v}){
        for(int i=0;i<max_len;++i) {
            auto* dst=data.data()+size_t(i)*cell;
            for(int j=0;j<K*D;++j)dst[j]=static_cast<unsigned char>(rng());
            for(int j=0;j<K*D/mg::kKvGroup;++j){
                auto sc=__float2half_rn(.001f*(1+int(rng()%25)));
                std::memcpy(dst+K*D+j*2,&sc,2);
            }
        }
        CUDA(cudaMemcpy(p,data.data(),data.size(),cudaMemcpyHostToDevice));
    }
    for(auto* p:{q,gate}){
        std::vector<float> h(2*max_rows*F);for(float& f:h)f=(int(rng()%2001)-1000)*.00025f;
        CUDA(cudaMemcpy(p,h.data(),h.size()*4,cudaMemcpyHostToDevice));
    }
    std::puts("prefix,rows,request,nodes,replays,floats,sha256");
    for(int p:{4096,106497,503000})for(int n:{1,17,47,59,65,85,86,127,128,129,169,170,171,172}) {
        Request r[2];
        r[0].create(q,gate,k,v,p,n);
        r[1].create(q+max_rows*F,gate+max_rows*F,v,k,p-1,n);
        for(int j=0;j<repeats;++j){
            for(int t:{0,1})r[t].replay(40+37*j+t);
            for(int t:{1,0})r[t].check(40+37*j+t);
        }
        for(int t:{0,1}){r[t].describe(t,repeats);r[t].destroy();}
    }
    CUDA(cudaFree(q));CUDA(cudaFree(gate));CUDA(cudaFree(k));CUDA(cudaFree(v));
}
