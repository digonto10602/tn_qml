#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cassert>
#include <cstdint>

#include <cuda_runtime.h>
#include <cutensornet.h>

#define CHECK_CUDA(call)                                                        \
do {                                                                            \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                 \
        fprintf(stderr, "CUDA error at %s:%d : %s\n",                           \
                __FILE__, __LINE__, cudaGetErrorString(err__));                 \
        std::exit(EXIT_FAILURE);                                                \
    }                                                                           \
} while (0)

#define CHECK_CTN(call)                                                         \
do {                                                                            \
    cutensornetStatus_t err__ = (call);                                         \
    if (err__ != CUTENSORNET_STATUS_SUCCESS) {                                  \
        fprintf(stderr, "cuTensorNet error at %s:%d : %s\n",                    \
                __FILE__, __LINE__, cutensornetGetErrorString(err__));          \
        std::exit(EXIT_FAILURE);                                                \
    }                                                                           \
} while (0)

struct MPSClassifierGPU {
    int L;              // number of sites/features
    int chi;            // bond dimension
    int d;              // physical dimension (=2 here)

    cudaDataType_t dataType = CUDA_R_32F;
    cutensornetComputeType_t computeType = CUTENSORNET_COMPUTE_32F;

    cudaStream_t stream = nullptr;
    cutensornetHandle_t handle = nullptr;
    cutensornetNetworkDescriptor_t network = nullptr;

    cutensornetContractionOptimizerConfig_t optConfig = nullptr;
    cutensornetContractionOptimizerInfo_t optInfo = nullptr;
    cutensornetWorkspaceDescriptor_t workDesc = nullptr;

    // Tensor IDs returned by cutensornetNetworkAppendTensor
    std::vector<int64_t> phiIDs;   // L feature vectors
    std::vector<int64_t> mpsIDs;   // L MPS tensors

    // Device pointers for the actual tensor data
    std::vector<float*> d_phi;     // each phi_i is shape (2,)
    std::vector<float*> d_mps;     // first (2,chi), middle (chi,2,chi), last (chi,2)
    float* d_out = nullptr;        // scalar output

    void* scratchWorkspace = nullptr;
    int64_t scratchSize = 0;

    void* cacheWorkspace = nullptr;
    int64_t cacheSize = 0;

    MPSClassifierGPU(int L_, int chi_, int d_=2)
        : L(L_), chi(chi_), d(d_) {
        assert(L >= 2);
        assert(d == 2);
        phiIDs.resize(L);
        mpsIDs.resize(L);
        d_phi.resize(L, nullptr);
        d_mps.resize(L, nullptr);
    }

    ~MPSClassifierGPU() {
        destroy();
    }

    // ------------------------------------------------------------
    // Helper: initialize host tensor with small random values
    // ------------------------------------------------------------
    static void fill_random(std::vector<float>& x, float scale=0.1f, unsigned seed=1234) {
        std::mt19937 gen(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (auto& v : x) v = scale * dist(gen);
    }

    // ------------------------------------------------------------
    // Build local feature map on host for one sample x in [0,1]^L
    // phi_i = [cos(pi x_i / 2), sin(pi x_i / 2)]
    // ------------------------------------------------------------
    static std::vector<float> build_feature_vector(float x) {
        const float pi = 3.14159265358979323846f;
        return {
            std::cos(0.5f * pi * x),
            std::sin(0.5f * pi * x)
        };
    }

    // ------------------------------------------------------------
    // Allocate and initialize model tensors + feature buffers
    // ------------------------------------------------------------
    void allocateTensorMemory() {
        // feature vectors: L tensors of shape (2,)
        for (int i = 0; i < L; ++i) {
            CHECK_CUDA(cudaMalloc((void**)&d_phi[i], d * sizeof(float)));
        }

        // first MPS tensor: (d, chi)
        CHECK_CUDA(cudaMalloc((void**)&d_mps[0], d * chi * sizeof(float)));

        // middle MPS tensors: (chi, d, chi)
        for (int i = 1; i < L - 1; ++i) {
            CHECK_CUDA(cudaMalloc((void**)&d_mps[i], chi * d * chi * sizeof(float)));
        }

        // last MPS tensor: (chi, d)
        CHECK_CUDA(cudaMalloc((void**)&d_mps[L - 1], chi * d * sizeof(float)));

        // scalar output
        CHECK_CUDA(cudaMalloc((void**)&d_out, sizeof(float)));

        // initialize MPS tensors on host and copy to GPU
        {
            std::vector<float> h_first(d * chi);
            fill_random(h_first, 0.1f, 100);
            CHECK_CUDA(cudaMemcpy(d_mps[0], h_first.data(),
                                  h_first.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }

        for (int i = 1; i < L - 1; ++i) {
            std::vector<float> h_mid(chi * d * chi);
            fill_random(h_mid, 0.1f, 100 + i);
            CHECK_CUDA(cudaMemcpy(d_mps[i], h_mid.data(),
                                  h_mid.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }

        {
            std::vector<float> h_last(chi * d);
            fill_random(h_last, 0.1f, 200);
            CHECK_CUDA(cudaMemcpy(d_mps[L - 1], h_last.data(),
                                  h_last.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
    }

    // ------------------------------------------------------------
    // Create cuTensorNet objects and describe the contraction
    // ------------------------------------------------------------
    void buildNetwork() {
        CHECK_CUDA(cudaStreamCreate(&stream));
        CHECK_CTN(cutensornetCreate(&handle));
        CHECK_CTN(cutensornetCreateNetwork(handle, &network));

        // set compute type on the network
        CHECK_CTN(cutensornetNetworkSetAttribute(
            handle,
            network,
            CUTENSORNET_NETWORK_COMPUTE_TYPE,
            &computeType,
            sizeof(computeType)));

        // Mode-label scheme:
        // physical labels: 1000 + i
        // bond labels:     2000 + i
        //
        // feature vector phi_i carries [s_i]
        // first MPS tensor A0 carries [s_0, a_0]
        // middle Ai carries [a_{i-1}, s_i, a_i]
        // last AL carries [a_{L-2}, s_{L-1}]

        // Append feature vectors
        for (int i = 0; i < L; ++i) {
            int32_t modes[1] = {1000 + i};
            int64_t extents[1] = {d};

            cutensornetTensorQualifiers_t q{};
            q.isConjugate = 0;
            q.isConstant = 0;
            q.requiresGradient = 0;

            CHECK_CTN(cutensornetNetworkAppendTensor(
                handle,
                network,
                1,
                extents,
                modes,
                &q,
                dataType,
                &phiIDs[i]));
        }

        // Append first MPS tensor: (d, chi)
        {
            int32_t modes[2] = {1000 + 0, 2000 + 0};
            int64_t extents[2] = {d, chi};

            cutensornetTensorQualifiers_t q{};
            q.isConjugate = 0;
            q.isConstant = 0;
            q.requiresGradient = 0;

            CHECK_CTN(cutensornetNetworkAppendTensor(
                handle,
                network,
                2,
                extents,
                modes,
                &q,
                dataType,
                &mpsIDs[0]));
        }

        // Append middle MPS tensors: (chi, d, chi)
        for (int i = 1; i < L - 1; ++i) {
            int32_t modes[3] = {2000 + (i - 1), 1000 + i, 2000 + i};
            int64_t extents[3] = {chi, d, chi};

            cutensornetTensorQualifiers_t q{};
            q.isConjugate = 0;
            q.isConstant = 0;
            q.requiresGradient = 0;

            CHECK_CTN(cutensornetNetworkAppendTensor(
                handle,
                network,
                3,
                extents,
                modes,
                &q,
                dataType,
                &mpsIDs[i]));
        }

        // Append last MPS tensor: (chi, d)
        {
            int32_t modes[2] = {2000 + (L - 2), 1000 + (L - 1)};
            int64_t extents[2] = {chi, d};

            cutensornetTensorQualifiers_t q{};
            q.isConjugate = 0;
            q.isConstant = 0;
            q.requiresGradient = 0;

            CHECK_CTN(cutensornetNetworkAppendTensor(
                handle,
                network,
                2,
                extents,
                modes,
                &q,
                dataType,
                &mpsIDs[L - 1]));
        }

        // Output is a scalar => zero modes
        CHECK_CTN(cutensornetNetworkSetOutputTensor(
            handle,
            network,
            0,
            nullptr,
            dataType));

        // Attach actual memory buffers for inputs
        for (int i = 0; i < L; ++i) {
            CHECK_CTN(cutensornetNetworkSetInputTensorMemory(
                handle,
                network,
                phiIDs[i],
                d_phi[i],
                nullptr)); // default column-major stride
        }

        for (int i = 0; i < L; ++i) {
            CHECK_CTN(cutensornetNetworkSetInputTensorMemory(
                handle,
                network,
                mpsIDs[i],
                d_mps[i],
                nullptr));
        }

        // Attach output buffer
        CHECK_CTN(cutensornetNetworkSetOutputTensorMemory(
            handle,
            network,
            d_out,
            nullptr));

        // Create optimizer objects
        CHECK_CTN(cutensornetCreateContractionOptimizerConfig(handle, &optConfig));
        CHECK_CTN(cutensornetCreateContractionOptimizerInfo(handle, network, &optInfo));

        // Let cuTensorNet choose a path under a workspace budget
        size_t freeMem = 0, totalMem = 0;
        CHECK_CUDA(cudaMemGetInfo(&freeMem, &totalMem));
        uint64_t workspaceLimit = static_cast<uint64_t>(0.8 * freeMem);

        CHECK_CTN(cutensornetContractionOptimize(
            handle,
            network,
            optConfig,
            workspaceLimit,
            optInfo));

        // In network-centric flow, if optimizer info is updated, attach it to network
        CHECK_CTN(cutensornetNetworkSetOptimizerInfo(
            handle,
            network,
            optInfo));

        // Create workspace descriptor
        CHECK_CTN(cutensornetCreateWorkspaceDescriptor(handle, &workDesc));

        // Compute required workspace sizes
        CHECK_CTN(cutensornetWorkspaceComputeContractionSizes(
            handle,
            network,
            optInfo,
            workDesc));

        // Scratch workspace: required
        CHECK_CTN(cutensornetWorkspaceGetMemorySize(
            handle,
            workDesc,
            CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
            CUTENSORNET_MEMSPACE_DEVICE,
            CUTENSORNET_WORKSPACE_SCRATCH,
            &scratchSize));

        if (scratchSize > 0) {
            CHECK_CUDA(cudaMalloc(&scratchWorkspace, scratchSize));
            CHECK_CTN(cutensornetWorkspaceSetMemory(
                handle,
                workDesc,
                CUTENSORNET_MEMSPACE_DEVICE,
                CUTENSORNET_WORKSPACE_SCRATCH,
                scratchWorkspace,
                scratchSize));
        }

        // Cache workspace: optional but useful
        CHECK_CTN(cutensornetWorkspaceGetMemorySize(
            handle,
            workDesc,
            CUTENSORNET_WORKSIZE_PREF_RECOMMENDED,
            CUTENSORNET_MEMSPACE_DEVICE,
            CUTENSORNET_WORKSPACE_CACHE,
            &cacheSize));

        if (cacheSize > 0) {
            CHECK_CUDA(cudaMalloc(&cacheWorkspace, cacheSize));
            CHECK_CTN(cutensornetWorkspaceSetMemory(
                handle,
                workDesc,
                CUTENSORNET_MEMSPACE_DEVICE,
                CUTENSORNET_WORKSPACE_CACHE,
                cacheWorkspace,
                cacheSize));
        }

        // Prepare the contraction
        CHECK_CTN(cutensornetNetworkPrepareContraction(
            handle,
            network,
            workDesc));
    }

    // ------------------------------------------------------------
    // Copy one sample x[0:L] into the feature vectors on device
    // ------------------------------------------------------------
    void setInputSample(const std::vector<float>& x) {
        assert((int)x.size() == L);
        for (int i = 0; i < L; ++i) {
            std::vector<float> phi = build_feature_vector(x[i]);
            CHECK_CUDA(cudaMemcpyAsync(
                d_phi[i],
                phi.data(),
                d * sizeof(float),
                cudaMemcpyHostToDevice,
                stream));
        }
    }

    // ------------------------------------------------------------
    // Run forward contraction for current sample
    // ------------------------------------------------------------
    float forward() {
        float zero = 0.0f;
        CHECK_CUDA(cudaMemcpyAsync(
            d_out, &zero, sizeof(float),
            cudaMemcpyHostToDevice, stream));

        CHECK_CTN(cutensornetNetworkContract(
            handle,
            network,
            /*accumulateOutput=*/0,
            workDesc,
            /*sliceGroup=*/nullptr,
            stream));

        float h_out = 0.0f;
        CHECK_CUDA(cudaMemcpyAsync(
            &h_out, d_out, sizeof(float),
            cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return h_out;
    }

    // ------------------------------------------------------------
    // Optional: if you change input data across samples and rely on
    // cache for repeated runs, purging cache is the safe pattern.
    // ------------------------------------------------------------
    void purgeCache() {
        if (workDesc) {
            CHECK_CTN(cutensornetWorkspacePurgeCache(
                handle,
                workDesc,
                CUTENSORNET_MEMSPACE_DEVICE));
        }
    }

    void destroy() {
        if (scratchWorkspace) { cudaFree(scratchWorkspace); scratchWorkspace = nullptr; }
        if (cacheWorkspace)   { cudaFree(cacheWorkspace);   cacheWorkspace = nullptr; }

        if (d_out) { cudaFree(d_out); d_out = nullptr; }

        for (auto& p : d_phi) {
            if (p) cudaFree(p);
            p = nullptr;
        }
        for (auto& p : d_mps) {
            if (p) cudaFree(p);
            p = nullptr;
        }

        if (workDesc) {
            cutensornetDestroyWorkspaceDescriptor(workDesc);
            workDesc = nullptr;
        }
        if (optInfo) {
            cutensornetDestroyContractionOptimizerInfo(optInfo);
            optInfo = nullptr;
        }
        if (optConfig) {
            cutensornetDestroyContractionOptimizerConfig(optConfig);
            optConfig = nullptr;
        }
        if (network) {
            cutensornetDestroyNetwork(network);
            network = nullptr;
        }
        if (handle) {
            cutensornetDestroy(handle);
            handle = nullptr;
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

int main() {
    const int L = 12;
    const int chi = 16;

    MPSClassifierGPU model(L, chi);
    model.allocateTensorMemory();
    model.buildNetwork();

    // Example input in [0,1]^L
    std::vector<float> x(L, 0.4f);
    x[3] = 0.8f;
    x[7] = 0.9f;

    model.setInputSample(x);
    float logit = model.forward();

    std::printf("Output logit = %.8f\n", logit);

    // If running a new sample and using cache, safest:
    model.purgeCache();

    return 0;
}