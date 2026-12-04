 #include <iostream>

 // CUDA API 에러 체크 매크로
#define CUDA_CHECK(err) { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
}

// 2D 행렬 덧셈을 위한 커널 함수
__global__ void matrixAdd(const float* A, const float* B, float* C, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height) {
        int idx = row * width + col;
        C[idx] = A[idx] + B[idx];
    }
}

int main() {
    // 행렬 크기 정의
    int width = 1024, height = 1024;
    int n = width * height;
    size_t size = n * sizeof(float);

    // 1. Host 메모리 할당 및 초기화
    float *h_A, *h_B, *h_C;
    h_A = (float*)malloc(size);
    h_B = (float*)malloc(size);
    h_C = (float*)malloc(size);

    for (int i = 0; i < n; i++) {
        h_A[i] = (float)i;
        h_B[i] = (float)i * 2.0f;
    }

    // 2. Device 메모리 할당
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size));
    CUDA_CHECK(cudaMalloc(&d_B, size));
    CUDA_CHECK(cudaMalloc(&d_C, size));

    // 3. Host -> Device 데이터 복사
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));

    // 4. 커널 실행 구성 (2D)
    dim3 threadsPerBlock(16, 16); // 16 X 16 = 256 스레드/블록
    dim3 blocksPerGrid(
        (width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    std::cout << "Launching matrixAdd kernel..." << std::endl;
    matrixAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, width, height);

    // 5. Device -> Host 결과 복사
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));


    // 6. 결과 확인 및 메모리 해제
    bool isCorrect = true;
    for (int i = 0; i < n; i++) {
        if (fabs(h_C[i] - (h_A[i] + h_B[i])) > 1e-5) {
            isCorrect = false;
            std::cerr << "Error at index " << i << ": " << h_C[i] << " != " << (h_A[i] + h_B[i]) << std::endl;
            break;
        }
    }

    if (isCorrect) {
        std::cout << "Success! All 1,048,576 elements match!" << std::endl;
    }
    std::cout << "Finished." << std::endl;

    return 0;
}