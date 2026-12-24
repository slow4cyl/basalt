// Diagnostic builds only. Record the dispatched kernels and graph ids, with no prompt or model data.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unistd.h>
static std::mutex guard;
static FILE* data;
static void CUPTIAPI allocate(uint8_t** ptr, size_t* n, size_t* records) {
    *n=8u<<20; *records=0;
    *ptr=static_cast<uint8_t*>(malloc(*n));
}
static void CUPTIAPI consume(CUcontext c, uint32_t st, uint8_t* ptr, size_t, size_t length) {
    std::lock_guard<std::mutex> lock(guard);
    CUpti_Activity* record=nullptr;
    while(length && cuptiActivityGetNextRecord(ptr,length,&record)==CUPTI_SUCCESS) {
        if(record->kind!=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto& k=*reinterpret_cast<CUpti_ActivityKernel13*>(record);
        const char* name=k.name?k.name:"?";
        if(!strstr(name,"mx_v") && !strstr(name,"Self") && !strstr(name,"_ws_kernel")
            && !strstr(name,"gemm_persist") && !strstr(name,"short_int8") && !strstr(name,"q8_gemm")
            && !strstr(name,"gemm_64") && !strstr(name,"attn_prompt") && !strstr(name,"native_mxfp8")) continue;
        fprintf(data,"%lu %lu %u %u %d %d %d %d %d %d %s\n",k.start,k.end,k.streamId,k.graphId,
            k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,name);
    }
    size_t dropped=0;
    if(cuptiActivityGetNumDroppedRecords(c,st,&dropped)==CUPTI_SUCCESS && dropped) fprintf(data,"# dropped %zu\n", dropped);
    fflush(data); free(ptr);
}
static void finish() {cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);}
extern "C" int InitializeInjection() {
    const char* dir=getenv("PROFILE_DIR");
    if(!dir) return 0;
    char path[2048]; snprintf(path,sizeof(path),"%s/kernels-%d.txt",dir,getpid());
    data=fopen(path,"w"); if(!data) return 0;
    auto status=cuptiActivityRegisterCallbacks(allocate,consume);
    auto enabled=cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    fprintf(data,"# status %d %d\n",int(status),int(enabled)); fflush(data);
    atexit(finish); return status==CUPTI_SUCCESS && enabled==CUPTI_SUCCESS;
}
