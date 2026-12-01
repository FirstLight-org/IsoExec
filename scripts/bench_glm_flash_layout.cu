// Compile with -Iisoexec/ops/_vendor/deep_gemm/include. Times only GLM routed-row layout.
#include <deep_gemm/impls/sm100_glm_fp8_moe.cuh>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace deep_gemm::glm_fp8;
#define CUDA(call) do { auto err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); std::exit(1); } } while (0)
template <typename T> T* alloc(size_t n) {
    T* ptr = nullptr;
    CUDA(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}

void run(unsigned routes, unsigned groups, bool skew, bool explicit_tokens, bool smoke = false) {
    constexpr unsigned alignment = 128, threads = 256, chunk_size = 4 * threads;
    const unsigned chunks = (routes + chunk_size - 1) / chunk_size;
    const unsigned capacity = ((routes + std::min(routes, groups) * (alignment - 1) + alignment - 1) / alignment) * alignment;
    std::vector<int64_t> ids(routes), tokens(routes);
    std::vector<int> source(capacity), dest(routes), layout(groups), counts(groups), starts(groups);
    auto d_ids = alloc<int64_t>(routes), d_tokens = alloc<int64_t>(routes);
    auto d_source = alloc<int>(capacity), d_dest = alloc<int>(routes), d_layout = alloc<int>(groups);
    auto offsets = alloc<int>(size_t(chunks) * groups);
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto launch = [&](int plan) {
        auto map = explicit_tokens ? d_tokens : nullptr;
        if (plan == 0) {
            glm_fp8_layout<1024><<<1, 1024, 3 * groups * sizeof(int), stream>>>(
                d_ids, map, routes, groups, alignment, capacity, d_layout, d_source, d_dest);
        } else {
            glm_layout_count<threads><<<chunks, threads, groups * sizeof(int), stream>>>(
                d_ids, routes, groups, capacity, d_source, offsets);
            glm_layout_prefix<threads><<<1, threads, groups * sizeof(int), stream>>>(
                chunks, groups, alignment, offsets, d_layout);
            glm_layout_scatter<threads><<<chunks, threads, groups * sizeof(int), stream>>>(
                d_ids, map, routes, groups, offsets, d_source, d_dest);
        }
        CUDA(cudaGetLastError());
    };
    cudaGraph_t graph[2];
    cudaGraphExec_t exec[2];
    // Both graphs depend only on fixed buffers. In each replay round change the route map.
    for (int plan = 0; plan < 2; ++plan) {
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(plan);
        CUDA(cudaStreamEndCapture(stream, &graph[plan]));
        CUDA(cudaGraphInstantiate(&exec[plan], graph[plan], 0));
    }
    std::mt19937 rng(31);
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    std::vector<float> times[2];
    const unsigned rounds = smoke ? 1 : 7;
    const int replays = smoke ? 1 : 10;
    for (unsigned round = 0; round < rounds; ++round) {
        std::fill(counts.begin(), counts.end(), 0);
        for (unsigned i = 0; i < routes; ++i) {
            ids[i] = skew && i % 11 != 0 ? 0 : rng() % groups;
            tokens[i] = rng() % (1 + routes / 8);
            counts[ids[i]]++;
        }
        for (unsigned g = 1; g < groups; ++g)
            starts[g] = starts[g - 1] + (counts[g - 1] + alignment - 1) / alignment * alignment;
        CUDA(cudaMemcpyAsync(d_ids, ids.data(), routes * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA(cudaMemcpyAsync(d_tokens, tokens.data(), routes * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        for (int order = 0; order < 2; ++order) {
            const int plan = (round + order) % 2;
            CUDA(cudaGraphLaunch(exec[plan], stream));
            CUDA(cudaEventRecord(start, stream));
            for (int i = 0; i < replays; ++i) CUDA(cudaGraphLaunch(exec[plan], stream));
            CUDA(cudaEventRecord(stop, stream));
            CUDA(cudaEventSynchronize(stop));
            float ms;
            CUDA(cudaEventElapsedTime(&ms, start, stop));
            times[plan].push_back(ms * 1000 / replays);
            CUDA(cudaMemcpy(source.data(), d_source, capacity * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(dest.data(), d_dest, routes * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(layout.data(), d_layout, groups * sizeof(int), cudaMemcpyDeviceToHost));
            for (unsigned g = 0; g < groups; ++g)
                if (layout[g] != starts[g] + counts[g]) std::exit(2);
            for (unsigned i = 0; i < routes; ++i) {
                const auto row = dest[i], g = int(ids[i]);
                if (row < starts[g] || row >= layout[g] || source[row] != (explicit_tokens ? tokens[i] : i))
                    std::exit(3);
                source[row] = -2; // a second route cannot claim the same destination
            }
            for (unsigned i = 0; i < capacity; ++i) if (source[i] != -1 && source[i] != -2) std::exit(4);
        }
    }
    for (auto& t : times) std::sort(t.begin(), t.end());
    printf("routes=%u groups=%u skew=%d token_map=%d old_us=%.3f parallel_us=%.3f ratio=%.3f verified=1\n",
           routes, groups, skew, explicit_tokens, times[0][rounds / 2], times[1][rounds / 2], times[1][rounds / 2] / times[0][rounds / 2]);
    for (int i = 0; i < 2; ++i) { CUDA(cudaGraphExecDestroy(exec[i])); CUDA(cudaGraphDestroy(graph[i])); }
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop)); CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(d_source)); CUDA(cudaFree(d_dest)); CUDA(cudaFree(d_layout)); CUDA(cudaFree(offsets));
    CUDA(cudaFree(d_ids)); CUDA(cudaFree(d_tokens));
}

int main(int argc, char** argv) {
    if (argc == 3 || argc == 4) {
        run(std::stoul(argv[1]), std::stoul(argv[2]), true, true, argc == 4 && std::string(argv[3]) == "--smoke");
        return 0;
    }
    for (auto n : {64u, 2048u, 8193u, 15360u, 15361u, 16384u, 32768u, 65536u, 98311u})
        for (auto g : {36u, 37u, 288u, 289u})
            for (bool skew : {false, true}) run(n, g, skew, skew);
}
