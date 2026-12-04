 #include <iostream>

#define CUDA_CHECK(err) { \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}

__global__ void myKernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) data[idx] = data[idx] * 2.0f;
}

int main() {
    const int nStreams = 4; // 4개의 스트림 사용
    const int N = 1 << 24; // 전체 데이터 크기
    const int chunkSize = N / nStreams; // 청크 크기
    const size_t totalBytes = N * sizeof(float);
    const size_t chunkBytes = chunkSize * sizeof(float);

    // 1. 고정 메모리 할당
    float *h_A, *d_A;
    cudaHostAlloc(&h_A, totalBytes, cudaHostAllocDefault);
    cudaMalloc(&d_A, totalBytes);

    // 데이터 초기화
    for (int i = 0; i < N; ++i) h_A[i] = (float)i;

    // 2. 스트림 생성
    cudaStream_t streams[nStreams];
    for (int i = 0; i < nStreams; ++i) cudaStreamCreate(&streams[i]);

    // 3. 파이프라인 실행
    for (int i = 0; i < nStreams; ++i) {
        int offset = i * chunkSize;
        // 스트림 i를 사용하여 비동기적으로 i번째 청크를 복사
        cudaMemcpyAsync(d_A + offset, h_A + offset, chunkBytes, cudaMemcpyHostToDevice, streams[i]);
        
        // 스트림 i를 사용하여 i번째 청크에 대한 커널 실행
        myKernel<<<(chunkSize + 255) / 256, 256, 0, streams[i]>>>(d_A + offset, chunkSize);

        // 스트림 i를 사용하여 비동기적으로 결과를 다시 복사
        cudaMemcpyAsync(h_A + offset, d_A + offset, chunkBytes, cudaMemcpyDeviceToHost, streams[i]);
    }

    // 4. 모든 스트림의 작업이 끝날 때까지 동기화
    cudaDeviceSynchronize();

        // 5. 결과 검증 (모든 원소가 초기값 i의 2배인 i * 2.0f가 되었는지 확인)
    bool isCorrect = true;
    for (int i = 0; i < N; ++i) {
        float expected = (float)i * 2.0f;
        float diff = h_A[i] - expected;
        if (diff > 1e-3f || diff < -1e-3f) {
            std::cerr << "Mismatch at index " << i << ": " << h_A[i] << " != " << expected << std::endl;
            isCorrect = false;
            break;
        }
    }

    if (isCorrect) {
        std::cout << "Success! All " << N << " elements processed asynchronously (Sample h_A[10] = " << h_A[10] << ")." << std::endl;
    }

    // 6. 스트림 및 메모리 해제
    for (int i = 0; i < nStreams; ++i) {
        cudaStreamDestroy(streams[i]);
    }
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFreeHost(h_A));
        
    std::cout << "Finished with streams." << std::endl;
    return 0;
}
