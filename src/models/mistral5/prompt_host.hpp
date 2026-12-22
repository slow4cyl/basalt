// One prompt's host products. The CPU pool owns only read-only weights and disjoint result rows.
#pragma once

#include "models/mistral5/prompt_cpu_plan.hpp"
#include "models/mistral5/prompt_mixed.hpp"
#include "models/mistral5/prompt_pass.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <new>
#include <stdexcept>

namespace basalt::models::mistral5 {

struct PromptHost {
    static constexpr int kLimit = kSelectiveRows;
    static constexpr int kWidth = 768;
    static constexpr int kAct = kWidth + kWidth / 32;
    struct Pinned {
        PromptCuts cuts;
        uint8_t act[kLimit * kAct];
        int32_t tokens[kLimit * 10], dest[kLimit * 10];
        float result[kHostRows][kWidth];
    };
    struct Job {
        const uint8_t* weights;
        unsigned expert, token, dest;
        bool ready;
    };
    using Pool = kernels::cpu::ExpertPool;
    Pinned* data = nullptr;
    Pool* pool = nullptr;
    std::array<Job, kHostRows> jobs{};
    PromptSet selected, rejected;
    int count = 0;
    int rows = 0;
    bool live = false;
    bool down_sectors = false;
    PromptBudget budget;
    std::chrono::steady_clock::time_point started;

    PromptHost() = default;
    PromptHost(const PromptHost&) = delete;
    PromptHost& operator=(const PromptHost&) = delete;

    ~PromptHost() {
        if (live) join();
        if (data) {
            data->~Pinned();
            cudaFreeHost(data);
        }
    }

    bool open(Pool* workers, float cap, cudaStream_t stream) {
#if defined(BASALT_ARCH_X86)
        if (!workers || workers->active_workers() != kPromptWorkers || !kernels::cpu::cpu_avx512_ok() || cap != 16.f)
            return false;
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess)
            throw std::runtime_error("cannot identify the prompt device");
        if (prop.major != 12 || prop.minor != 0 || !prop.canMapHostMemory) return false;
        // A selective pass keeps only one host mirror. Include all route indices
        // and results in the RAM check before asking the driver to pin it.
        if (platform::ram_budget() < sizeof(Pinned)) return false;
        void* raw = nullptr;
        cudaError_t status = cudaHostAlloc(&raw, sizeof(Pinned), cudaHostAllocMapped);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return false;
        }
        if (status != cudaSuccess) throw std::runtime_error("cannot pin host prompt rows");
        data = ::new (raw) Pinned;
        void* mapped = nullptr;
        if (cudaHostGetDevicePointer(&mapped, raw, 0) != cudaSuccess)
            throw std::runtime_error("cannot map host prompt rows");
        // The first layer's bounds synchronization also publishes these device rounding thresholds.
        prompt_cuts(&static_cast<Pinned*>(mapped)->cuts, cap, stream);
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("cannot form prompt activation thresholds");
        pool = workers;
        return true;
#else
        return false;
#endif
    }

    static void work(void* ctx, int i, int, const std::atomic<bool>& stop) {
#if defined(BASALT_ARCH_X86)
        auto& self = *static_cast<PromptHost*>(ctx);
        Job& job = self.jobs[i];
        if (stop.load(std::memory_order_relaxed)) return;
        const auto* codes = self.data->act;
        const auto* scales = codes + self.rows * kWidth;
        job.ready = prompt_pair(self.data->cuts, job.weights, codes + job.token * kWidth,
                                scales + job.token * (kWidth / 32), self.data->result[i], self.down_sectors);
#endif
    }

    template <class Slots>
    void launch(int n, const int32_t* bounds, const PromptSet& late, const Slots& slots, bool sectors, bool retain) {
        if (live || n <= 0 || n > kLimit) throw std::runtime_error("invalid host prompt batch");
        rows = n;
        down_sectors = sectors;
        selected = prompt_cpu_plan(bounds, late, sectors ? &budget : nullptr, data->tokens, retain ? n - 512 : -1);
        rejected.reset();
        count = 0;
        if (selected.none()) return;
        PromptSet missing = selected;
        for (const auto& slot : slots) {
            const int e = slot.expert;
            if (!selected[e]) continue;
            if (!slot.host || !missing[e]) throw std::runtime_error("invalid host prompt expert");
            missing.reset(e);
            for (int j = bounds[e]; j < bounds[e + 1]; ++j) {
                const unsigned tok = (unsigned) data->tokens[j], dst = (unsigned) data->dest[j];
                if (tok >= (unsigned) n || dst / 10 != tok || count >= kHostRows)
                    throw std::runtime_error("invalid host prompt pair");
                jobs[count++] = {static_cast<const uint8_t*>(slot.host), (unsigned) e, tok, dst, false};
            }
        }
        if (missing.any()) throw std::runtime_error("missing host prompt expert");
        if (down_sectors) started = std::chrono::steady_clock::now();
        pool->idle_start(work, this, count);
        live = true;
    }

    void join() {
        if (!live) return;
        const bool ran = pool->idle_finish(this);
        live = false;
        if (down_sectors && ran) {
            using namespace std::chrono;
            budget.observe(count, duration_cast<microseconds>(steady_clock::now() - started).count());
        }
        // The GPU runs complete expert groups. One unsupported row returns just its expert.
        // If another pool user interrupted the work, discard the entire batch.
        if (!ran) rejected = selected;
        else for (int i = 0; i < count; ++i)
            if (!jobs[i].ready) rejected.set(jobs[i].expert);
    }
};

}  // namespace basalt::models::mistral5
