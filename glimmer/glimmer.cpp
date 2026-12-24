// Standalone global INT8 prompt comparison. Usage: glimmer-bench REPEATS PREFIX1,PREFIX2,... ROWS1,ROWS2,...
// Iterations exclude one warm-up. Each call starts after a 256 MiB clear on the same stream.
#include "basalt/models/museglimmer/kernels.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <openssl/evp.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <random>
#include <vector>
#include <algorithm>
namespace mg=basalt::models::museglimmer;
#define MUST(expr) do { if(!(expr)){std::fprintf(stderr,"Line %d failed: %s\n",__LINE__,#expr);std::exit(2);} } while(0)
#define CK(expr) do {auto rc_=(expr); if(rc_!=cudaSuccess){fprintf(stderr,"Line %d: %s\n",__LINE__,cudaGetErrorString(rc_));std::exit(2);}}while(0)
template<class T>T* dev(size_t n){T* p;CK(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T>T* send(const std::vector<T>& v){auto p=dev<T>(v.size());CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
std::vector<int> list(const char* t) {
    std::vector<int> out;
    const char* e=t;
    while(e){out.push_back(std::atoi(e));e=std::strchr(e,',');if(e) ++e;}
    return out;
}
constexpr int H=32,K=2,D=128,G=16,F=H*D;
constexpr int cell=mg::kv_cell_bytes(mg::KvType::I8,K,D);
constexpr int expanded=K*D*2;
double decoded(const unsigned char* p,int i) {
    __half sc;std::memcpy(&sc,p+K*D+(i/mg::kKvGroup)*2,2);
    float z=float(int(p[i])-(p[i]>127?256:0))*__half2float(sc);
    return __half2float(__float2half_rn(z));
}
int main(int argc,char**argv) {
    MUST(argc==4);int reps=std::atoi(argv[1]);
    auto prefixes=list(argv[2]),sizes=list(argv[3]);
    const int largest=*std::max_element(sizes.begin(),sizes.end());
    const int cap=largest+*std::max_element(prefixes.begin(),prefixes.end());
    MUST(cap>0 && cap<=1100000 && largest<=2048 && reps>0);
    std::mt19937 rng(359);
    std::normal_distribution<float> nd(0,0.125f);
    std::vector<float> q(F*largest),gate(q.size()),ref(q.size()),out(q.size());
    for(float& v:q)v=nd(rng);
    for(float& v:gate)v=nd(rng)*8;
    std::vector<unsigned char> k(size_t(cap)*cell),v(k.size());
    for(auto* c:{k.data(),v.data()}) for(int i=0;i<cap;++i) {
        auto row=c+size_t(i)*cell;
        for(int j=0;j<D*K;++j)row[j]=static_cast<unsigned char>(rng()>>24);
        for(int j=0;j<D*K/mg::kKvGroup;++j) {
            auto scale=__float2half_rn((1+int(rng()%19))*0.001f);
            std::memcpy(row+K*D+2*j,&scale,2);
        }
    }
    auto dq=send(q),dg=send(gate),y=dev<float>(q.size());
    auto dk=send(k),dv=send(v),sk=dev<unsigned char>(size_t(cap)*expanded),sv=dev<unsigned char>(size_t(cap)*expanded);
    auto flush=dev<unsigned char>(256u<<20);
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t a,b;CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::puts("prefix,rows,repetition,us,tf_s,unique_read_GB_s,stage_used,bad,maxabs_cpu,maxrel_cpu,rms_rel_cpu,sha256");
    for(int prefix:prefixes) for(int n:sizes) {
        int cells=prefix+n;
        size_t bytes=size_t(n)*F*4,plane=size_t(cells)*expanded;
        mg::AttnPrompt p;
        p.sh.n_head=H;p.sh.n_kv=K;p.sh.hd=D;p.sh.window=0;
        p.q=dq;p.gate=dg;p.ld_gate=F;p.out=y;p.pos0=prefix;
        p.kv_type=mg::KvType::I8;p.kv.k=dk;p.kv.v=dv;p.kv.cap=cells;p.kv.cs=p.kv.vcs=cell;
        mg::attn_prompt(p,n,s); CK(cudaMemcpy(ref.data(),y,bytes,cudaMemcpyDeviceToHost));
        CK(cudaMemset(y,0xff,bytes)); CK(cudaMemset(sk,0x7f,plane)); CK(cudaMemset(sv,0x7f,plane));
        p.stage_k=sk;p.stage_v=sv;p.stage_bytes=plane;
#ifdef PROFILE_PREFETCH
        p.prefetched=true;
#endif
        mg::attn_prompt(p,n,s); CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(out.data(),y,bytes,cudaMemcpyDeviceToHost));
        int bad=0;
        for(int i=0;i<n*F;++i)bad+=!std::isfinite(out[i])||std::memcmp(&out[i],&ref[i],4)!=0;
        uint32_t seen[2]={};CK(cudaMemcpy(seen,sk,4,cudaMemcpyDeviceToHost));CK(cudaMemcpy(seen+1,sv,4,cudaMemcpyDeviceToHost));
        bool used=seen[0]!=0x7f7f7f7f && seen[1]!=0x7f7f7f7f;
        double abs=0,rel=0,ss=0,rr=0;
        if(cells<=8500) {
            for(int r:{0,n/2,n-1}) for(int h:{0,15,16,31}) {
                int at=(r*H+h)*D,m=r+prefix+1,offset=(h/G)*D;
                std::vector<double> dot(m,0);
                for(int j=0;j<m;++j)for(int i=0;i<D;++i)
                    dot[j]+=double(__half2float(__float2half_rn(q[at+i])))*decoded(&k[size_t(j)*cell],offset+i);
                double mx=*std::max_element(dot.begin(),dot.end()),den=0;
                for(double& z:dot)den+=(z=std::exp(z-mx));
                double acc[D]={};
                for(int j=0;j<m;++j)for(int i=0;i<D;++i)acc[i]+=dot[j]*decoded(&v[size_t(j)*cell],offset+i);
                for(int i=0;i<D;++i) {
                    const double target=(acc[i]/den)/(1+std::exp(-double(gate[at+i])));
                    const double error=std::fabs(out[at+i]-target);
                    abs=std::max(abs,error);rel=std::max(rel,error/std::max(std::fabs(target),1e-12));ss+=error*error;rr+=target*target;
                }
            }
        }
        unsigned char hash[EVP_MAX_MD_SIZE];unsigned len=0;MUST(EVP_Digest(out.data(),bytes,hash,&len,EVP_sha256(),nullptr) && len==32);
        std::string sha;
        for(unsigned i=0;i<len;++i){char text[3];snprintf(text,sizeof(text),"%02x",hash[i]);sha+=text;}
        const double flops=4.*H*D*n*(prefix+(n+1.)/2.);
        for(int rep=0;rep<reps;++rep) {
            CK(cudaMemsetAsync(flush,rep,256u<<20,s));
            CK(cudaEventRecord(a,s));mg::attn_prompt(p,n,s);CK(cudaEventRecord(b,s));
            CK(cudaEventSynchronize(b));float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
            std::printf("%d,%d,%d,%.4f,%.5f,%.5f,%d,%d,%.9g,%.9g,%.9g,%s\n",prefix,n,rep,ms*1000,flops/(ms*1e9),
                        2.*cells*cell/(ms*1e6),int(used),bad,abs,rel,rr?std::sqrt(ss/rr):0,sha.c_str());
        }
        fflush(stdout); MUST(!bad && (!rr||std::sqrt(ss/rr)<.002));
    }
    CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));CK(cudaStreamDestroy(s));
    for(auto p:{dq,dg,y})CK(cudaFree(p));
    for(auto p:{dk,dv,sk,sv,flush})CK(cudaFree(p));
}
