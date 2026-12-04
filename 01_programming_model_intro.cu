 #include <iostream>

// CUDA API 호출 결과를 체크하기 위한 에러 체크 매크로 (실무에서 필수)
#define CUDA_CHECK(err) { \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    } \
}

// GPU에서 실행될 커널 함수
__global__ void vecAdd(float* A, float* B, float* C, int n) {
    // 수많은 스레드 중 '나'의 고유한 ID를 계산한다.
    // blockIdx.x: 내가 속한 블록의 ID
    // blockDim.x: 한 블록에 있는 스레드의 총 개수
    // threadIdx.x: 블록 내에서 나의 ID
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // 내가 맡은 인덱스가 전체 데이터 크기를 벗어나지 않는 경우에만 연산 수행
    if (i < n) C[i] = A[i] + B[i];
}

int main() {
    int n = 1 << 20;
    size_t size = n * sizeof(float);

    // 1. Host(CPU) 메모리 할당 및 데이터 초기화
    float *h_A, *h_B, *h_C;
    h_A = (float*)malloc(size);
    h_B = (float*)malloc(size);
    h_C = (float*)malloc(size);

    for (int i = 0; i < n; i++) {
        h_A[i] = (float)i;
        h_B[i] = (float)i * 2.0f;
    }

    // 2. Device(GPU) 메모리 할당
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size));
    CUDA_CHECK(cudaMalloc(&d_B, size));
    CUDA_CHECK(cudaMalloc(&d_C, size));

    // 3. Host -> Device로 데이터 복사
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));

    // 4. 커널 실행을 위한 실행 구성(Execution Configuration) 설정
    int threadsPerBlock = 256;
    // 필요한 총 스레드 개수(n)를 블록 당 스레드 수로 나누어 필요한 블록 개수를 계산
    // (n + threadsPerBlock - 1)은 정수 나눗셈에서 올림(ceiling)을 구현하는 표준적인 기법
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    
    std::cout << "Kernel launch with " << blocksPerGrid << " blocks and " << threadsPerBlock << " threads per block." << std::endl;

    vecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, n);

    // 5. Device -> Host로 결과 복사
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));

    for (int i = 0; i < 5; i++) {
        std::cout << h_A[i] << " + " << h_B[i] << " = " << h_C[i] << std::endl;
    }

    // 6. 결과 확인 및 메모리 해제 (결과 출력 및 free, cudaFree 호출)
    free(h_A); free(h_B); free(h_C);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    
    std::cout << "Vector addition finished successfully." << std::endl;

    return 0;
}