 #include <iostream>

#define CUDA_CHECK(err) { \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}

#define TILE_WIDTH 16 // 타일의 너비. 16x16 또는 32x32가 일반적

// 타일링 기법을 적용한 최적화된 행렬 곱셈 커널
__global__ void matrixMul_tiled(const float* A, const float* B, float* C, int width) {
    // 1. 공유 메모리 선언: 블록 내 모든 스레드가 공유하는 빠른 캐시 공간
    // A와 B의 타일을 저장할 공간을 TILE_WIDTH x TILE_WIDTH 크기로 할당
    __shared__ float tile_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float tile_B[TILE_WIDTH][TILE_WIDTH];

    // 스레드의 블록 내 상대 좌표 (tx, ty)
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 스레드가 최종적으로 계산할 출력 C의 전역 좌표 (row, col)
    int row = blockIdx.y * TILE_WIDTH + ty;
    int col = blockIdx.x * TILE_WIDTH + tx;

    // 각 스레드가 계산할 부분 합을 저장할 private 레지스터 변수
    // 레지스터는 공유 메모리보다도 빠르며, 스레드 자신만 접근 가능
    float sum = 0.0f;

    // 2. 전체 행렬을 타일 단위로 순회하는 루프
    // t는 처리할 타일의 인덱스
    for (int t = 0; t < width / TILE_WIDTH; ++t) {
        // 3. 협력 로딩: 글로벌 메모리 -> 공유 메모리
        // 각 스레드가 A와 B 타일의 원소 하나씩을 담당하여 로딩
        
        // A에서는 자신의 행(row)과 현재 타일(t)에 해당하는 열의 데이터를 가져온다.
        const int a_row = row;
        const int a_col = t * TILE_WIDTH + tx;
        // B에서는 자신의 열(col)과 현재 타일(t)에 해당하는 행의 데이터를 가져온다.
        const int b_row = t * TILE_WIDTH + ty;
        const int b_col = col;

        // 경계 검사를 통해 유효한 데이터만 로딩 (행렬 크기가 TILE_WIDTH로 나누어 떨어지지 않을 경우 대비)
        if (a_row < width && a_col < width)
            tile_A[ty][tx] = A[a_row * width + a_col];
        else
            tile_A[ty][tx] = 0.0f;

        if (b_row < width && b_col < width)
            tile_B[ty][tx] = B[b_row * width + b_col];
        else
            tile_B[ty][tx] = 0.0f;
            
        // 4. 동기화: 블록 내 모든 스레드가 로딩을 마칠 때까지 대기한다.
        // 이 장벽이 없으면, 어떤 스레드는 아직 로딩이 끝나지 않은 데이터를 읽어서 계산한다.
        __syncthreads();

        // 5. 고속 계산: 공유 메모리에서 데이터를 읽어 부분 곱셈을 수행한다.
        // 모든 스레드가 루플를 돌며 공유 메모리에 있는 타일 데이터를 재사용한다.
        for (int k = 0; k < TILE_WIDTH; ++k) {
            sum += tile_A[ty][k] * tile_B[k][tx];
        }

        __syncthreads();

        // 6. 최종 결과를 글로벌 메모리에 한 번만 쓰기
        if (row < width && col < width) {
            C[row * width + col] = sum;
        }
    }
}

int main() {
    int width = 1024;
    int n = width * width;
    size_t size = n * sizeof(float);

    // 1. Host 메모리 할당 및 초기화 (A=1.0, B=2.0 -> 예상 결과 원소값 = 2048.0)
    float* h_A = (float*)malloc(size);
    float* h_B = (float*)malloc(size);
    float* h_C = (float*)malloc(size);

    for (int i = 0; i < n; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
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
    dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 blocksPerGrid(
        (width + TILE_WIDTH - 1) / TILE_WIDTH,
        (width + TILE_WIDTH - 1) / TILE_WIDTH
    );

    std::cout << "Launching matrixMul_tiled (" << width << "x" << width << ")..." << std::endl;
    matrixMul_tiled<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, width);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. Device -> Host 결과 복사
    CUDA_CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));

    // 6. 결과 검증 (모든 원소가 1.0 * 2.0 * 1024 = 2048.0인지 확인)
    float expected = (float)width * 2.0f;
    bool isCorrect = true;
    for (int i = 0; i < n; i++) {
        float diff = h_C[i] - expected;
        if (diff > 1e-3f || diff < -1e-3f) {
            std::cerr << "Mismatch at index " << i << ": " << h_C[i] << " != " << expected << std::endl;
            isCorrect = false;
            break;
        }
    }

    if (isCorrect) {
        std::cout << "Success! All elements match expected value (" << h_C[0] << ")." << std::endl;
    }

    // 7. 메모리 해제
    free(h_A); free(h_B); free(h_C);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

    return 0;
}