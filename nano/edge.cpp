// Build together with the unmodified Basalt objects. Usage: head PACK OUTPUT_BYTE_OFFSET QUERY_FILE|synthetic timing|check|stress
// QUERY_FILE repeats little-endian uint32 width, uint32 sample, then width*96 Q8_1 blocks of 36 bytes.
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <random>
#include <vector>
namespace k = basalt::kernels;
#define MUST(x) do { if(!(x)) { fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); std::exit(2); } } while(0)
#define CK(x) do { auto v_=(x); if(v_) {fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(v_));std::exit(2);} } while(0)
template<class T> T* device(size_t n) { T* ptr; CK(cudaMalloc(&ptr,n*sizeof(T))); return ptr; }
constexpr int K=3072, V=262144, Q=K/32*36, R=K/128*132;
struct Item {int n, sample, row;};
struct Stamp {
    int i, width, sample, depth;
    cudaEvent_t a,b,c;
    explicit Stamp(int index,int w,int s,int d):i(index),width(w),sample(s),depth(d) {
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaEventCreate(&c));
    }
    void show() {
        float ms=0, score=0;
        CK(cudaEventElapsedTime(&ms,b,c));
        CK(cudaEventElapsedTime(&score,a,b));
        printf("%d,%d,%d,%d,%.4f,%.4f\n",i,width,sample,depth,score*1e3,ms*1e3);
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); CK(cudaEventDestroy(c));
    }
};
int main(int argc,char** argv) {
    MUST(argc==5);
    auto mode=std::string(argv[4]);cudaStream_t stream; CK(cudaStreamCreate(&stream));
    MUST(mode=="timing"||mode=="check"||mode=="stress");
    auto* f=fopen(argv[1],"rb");
    MUST(f && fseeko(f,strtoll(argv[2],nullptr,10),SEEK_SET)==0);
    auto w=device<unsigned char>(V*R);
    std::vector<unsigned char> block(4096*R);
    for(int r=0;r<V;r+=4096) {
        MUST(fread(block.data(),block.size(),1,f)==1);
        CK(cudaMemcpy(w+r*R,block.data(),block.size(),cudaMemcpyHostToDevice));
    }
    fclose(f);
    int rows=0;
    std::vector<Item> jobs;
    std::vector<unsigned char> q;
    if(!strcmp(argv[3],"synthetic")) {
        for(int i=0;i<240;++i) { jobs.push_back({1+i%5,0,rows});rows+=1+i%5; }
        std::mt19937 g(1234);
        std::normal_distribution<float> gauss(0,1);
        std::vector<float> x(rows*K);
        for(auto& v:x) v=gauss(g);
        auto d=device<float>(x.size()); CK(cudaMemcpy(d,x.data(),x.size()*4,cudaMemcpyHostToDevice));
        auto t=device<unsigned char>(rows*Q);
        for(int i=0;i<rows;i+=64) k::native_quantize_q8_1(d+i*K,t+i*Q,K,std::min(rows-i,64),stream);
        q.resize(rows*Q); CK(cudaMemcpy(q.data(),t,q.size(),cudaMemcpyDeviceToHost));
        CK(cudaFree(d)); CK(cudaFree(t));
    } else {
        auto* input=fopen(argv[3],"rb"); MUST(input);
        int n,s;
        while(fread(&n,4,1,input)==1) {
            MUST(fread(&s,4,1,input)==1 && n>=1 && n<=5);
            jobs.push_back({n,s,rows}); q.resize((rows+n)*Q);
            MUST(fread(q.data()+rows*Q,Q,n,input)==size_t(n));
            rows+=n;
        }
        MUST(feof(input)); fclose(input);
    }
    MUST(rows>=5);
    auto x=device<unsigned char>(q.size()); CK(cudaMemcpy(x,q.data(),q.size(),cudaMemcpyHostToDevice));
    auto proxy=device<unsigned char>(k::mx_vproxy_bytes(K,V));
    auto scratch=device<unsigned char>(k::mx_vhead_scratch_bytes());
    auto y=device<float>(5*V), z=device<float>(5*V);
    auto flush=device<unsigned char>(256<<20);
    CK(cudaMemset(scratch,0,k::mx_vhead_scratch_bytes()));
    k::mx_vproxy_pack(w,K,V,proxy,stream);
    for(int n=1;n<=5;++n) k::mx_vhead(proxy,w,x,y,K,V,n,scratch,stream,nullptr,0,7);
    CK(cudaStreamSynchronize(stream));
    if(mode=="stress") {
        printf("rep,width,scenario,union_rows,selected,rescore_us\n");
        cudaEvent_t a,b; CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));
        CK(cudaMemset(scratch,0,k::mx_vhead_scratch_bytes()));
        for(int n:{1,2,3,4,5}) for(auto name:{"first1024","step8192","diagonal","diagonal4","tied16","last16","crowded","threshold"}) {
            std::string test=name; int count=0, picks=0;
            std::vector<float> seed(n*V,-1);
            std::mt19937 g(321);
            for(int r=0;r<V;++r) {
                int live=0;
                for(int c=0;c<n;c++) {
                    int block=(r/32-r/8192+256)%256;
                    bool value=(test=="step8192" && r%8192<32)
                        || (test=="first1024" && r<1024) || (test=="diagonal" && block==0)
                        || (test=="diagonal4" && block<4) || (test=="tied16" && (r%32)<16 && r<8192)
                        || (test=="last16" && r>=V-16) || (test=="crowded" && (g()%100<99))
                        || (test=="threshold" && (g()%2==0));
                    if(value) { seed[r+V*c]=test=="tied16"?0:1; ++live; ++picks; }
                }
                count+=(live!=0);
            }
            CK(cudaMemcpy(z,seed.data(),n*V*4,cudaMemcpyHostToDevice));
            for(int i=-1;i<21;++i) {
                CK(cudaMemcpyAsync(y,z,n*V*4,cudaMemcpyDeviceToDevice,stream));
                CK(cudaMemsetAsync(flush,i,256<<20,stream));
                CK(cudaEventRecord(a,stream));
                k::mx_vhead_rescore(w,x,y,K,V,n,scratch,stream);
                CK(cudaEventRecord(b,stream));
                CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms,a,b));
                if(i>=0) printf("%d,%d,%s,%d,%d,%.4f\n",i,n,name,count,picks,ms*1e3);
            }
        }
        CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
    } else if(mode=="timing") {
        std::vector<Stamp> events;
        for(int depth:{0,7}) for(int i=0;i<int(jobs.size());++i) {
            auto [n,s,r]=jobs[i]; auto xi=x+r*Q;
            events.emplace_back(i,n,s,depth);
            auto& t=events.back();
            CK(cudaEventRecord(t.a,stream));
            k::mx_vhead_score(proxy,xi,y,K,V,n,scratch,stream,nullptr,0,float(depth));
            CK(cudaEventRecord(t.b,stream));
            k::mx_vhead_rescore(w,xi,y,K,V,n,scratch,stream);
            CK(cudaEventRecord(t.c,stream));
        }
        CK(cudaStreamSynchronize(stream));
        printf("index,width,sample,depth,score_us,rescore_us\n");
        for(auto& e:events) e.show();
    } else {
        std::vector<float> native(5*V), before(5*V), after(5*V);
        printf("index,width,sample,depth,union_rows,accepted,rejected,bad,sha256\n");
        for(int depth:{0,7}) for(int i=0;i<int(jobs.size());++i) {
            auto [n,s,r]=jobs[i]; auto xi=x+r*Q;
            float cut[5];
            k::native_mxfp8_mmvq(w,xi,z,K,V,n,stream);
            k::mx_vhead_score(proxy,xi,y,K,V,n,scratch,stream,nullptr,0,float(depth));
            CK(cudaMemcpy(before.data(),y,n*V*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cut,k::mx_vhead_cutoffs(scratch),n*4,cudaMemcpyDeviceToHost));
            k::mx_vhead_rescore(w,xi,y,K,V,n,scratch,stream);
            CK(cudaMemcpy(after.data(),y,n*V*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(native.data(),z,n*V*4,cudaMemcpyDeviceToHost));
            int picks=0,bad=0,count=0;
            for(int id=0;id<V;++id) {
                int live=0;
                for(int c=0;c<n;++c) {
                    int j=c*V+id;
                    bool keep=before[j]>=cut[c]; live+=int(keep);
                    bad+=std::memcmp(&after[j],keep?&native[j]:&before[j],sizeof(float))!=0 || !std::isfinite(after[j]);
                }
                picks+=live; count+=int(live>0);
            }
            unsigned char hash[EVP_MAX_MD_SIZE]; unsigned size=0;
            MUST(EVP_Digest(after.data(),n*V*4,hash,&size,EVP_sha256(),nullptr) && size==32);
            printf("%d,%d,%d,%d,%d,%d,%d,%d,",i,n,s,depth,count,picks,n*V-picks,bad);
            for(unsigned j=0;j<size;++j) printf("%02x",hash[j]);
            printf("\n"); MUST(bad==0);
        }
    }
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(flush)); CK(cudaFree(proxy)); CK(cudaFree(w)); CK(cudaFree(scratch));
    CK(cudaFree(x)); CK(cudaFree(y)); CK(cudaFree(z));
}
