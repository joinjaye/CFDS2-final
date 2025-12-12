#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <math.h>
#include <time.h>
#include <string.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

typedef struct {
    float *x;
    float *y;
    int *labels;
    int N;
    int D; 
} Dataset;

typedef struct {
    float2 *xy;  
    int *labels;
    int N;
    int D; 
} DatasetAoS;

typedef struct {
    float *x;
    float *y;
    int K;
} Centroids;

static inline void* aligned_malloc(size_t bytes) {
    void *ptr = NULL;
    posix_memalign(&ptr, 128, bytes);
    return ptr;
}

static inline void aoassign(float2 *dst, int idx, float x, float y) {
    dst[idx].x = x;
    dst[idx].y = y;
}

// naive 
__global__ void naive_assign_kernel(const float *points_x, const float *points_y,
                                    const float *cent_x, const float *cent_y,
                                    int *labels, int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float px = points_x[idx];
    float py = points_y[idx];
    float min_dist = FLT_MAX;
    int best = 0;
    for (int k = 0; k < K; ++k) {
        float dx = px - cent_x[k];
        float dy = py - cent_y[k];
        float dist = dx * dx + dy * dy;
        if (dist < min_dist) { min_dist = dist; best = k; }
    }
    labels[idx] = best;
}

__global__ void naive_update_kernel(const float *points_x, const float *points_y,
                                    const int *labels,
                                    float *cent_x, float *cent_y, int *counts,
                                    int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    int c = labels[idx];
    atomicAdd(&cent_x[c], points_x[idx]);
    atomicAdd(&cent_y[c], points_y[idx]);
    atomicAdd(&counts[c], 1);
}

// naive aos 
__global__ void naive_aos_assign_kernel(const float2 *points,
                                        const float *cent_x, const float *cent_y,
                                        int *labels, int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float px = points[idx].x;
    float py = points[idx].y;
    float min_dist = FLT_MAX;
    int best = 0;
    for (int k = 0; k < K; ++k) {
        float dx = px - cent_x[k];
        float dy = py - cent_y[k];
        float dist = dx * dx + dy * dy;
        if (dist < min_dist) { min_dist = dist; best = k; }
    }
    labels[idx] = best;
}

__global__ void naive_aos_update_kernel(const float2 *points,
                                        const int *labels,
                                        float *cent_x, float *cent_y, int *counts,
                                        int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    int c = labels[idx];
    atomicAdd(&cent_x[c], points[idx].x);
    atomicAdd(&cent_y[c], points[idx].y);
    atomicAdd(&counts[c], 1);
}

// shared 
__global__ void shared_assign_kernel(const float *points_x, const float *points_y,
                                     const float *cent_x, const float *cent_y,
                                     int *labels, int N, int K) {
    extern __shared__ float s[];
    float *sx = s;
    float *sy = s + K;

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sx[k] = cent_x[k];
        sy[k] = cent_y[k];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float px = points_x[idx];
    float py = points_y[idx];
    float min_dist = FLT_MAX;
    int best = 0;
    for (int k = 0; k < K; ++k) {
        float dx = px - sx[k];
        float dy = py - sy[k];
        float dist = dx * dx + dy * dy;
        if (dist < min_dist) { min_dist = dist; best = k; }
    }
    labels[idx] = best;
}

// reduction
#define MAX_K_WARP 32

__global__ void reduction_stage1_kernel(const float *points_x, const float *points_y,
                                        const int *labels,
                                        float *partial_x, float *partial_y, int *partial_c,
                                        int N, int K) {
    extern __shared__ float smem[];
    float *sx = smem;
    float *sy = smem + K;
    int *sc = (int*)(smem + 2 * K);

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sx[k] = 0.f; sy[k] = 0.f; sc[k] = 0;
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N; i += stride) {
        int c = labels[i];
        atomicAdd(&sx[c], points_x[i]);
        atomicAdd(&sy[c], points_y[i]);
        atomicAdd(&sc[c], 1);
    }
    __syncthreads();

    int base = blockIdx.x * K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        partial_x[base + k] = sx[k];
        partial_y[base + k] = sy[k];
        partial_c[base + k] = sc[k];
    }
}

__global__ void reduction_stage2_kernel(const float *partial_x, const float *partial_y,
                                        const int *partial_c,
                                        float *cent_x, float *cent_y,
                                        int K, int num_blocks) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    float sumx = 0.f, sumy = 0.f;
    int cnt = 0;
    for (int b = 0; b < num_blocks; ++b) {
        int idx = b * K + k;
        sumx += partial_x[idx];
        sumy += partial_y[idx];
        cnt += partial_c[idx];
    }
    if (cnt > 0) {
        cent_x[k] = sumx / cnt;
        cent_y[k] = sumy / cnt;
    }
}

// reduction warp shuffle
__global__ void reduction_stage1_warp_shuffle(const float *points_x, const float *points_y,
                                              const int *labels,
                                              float *partial_x, float *partial_y, int *partial_c,
                                              int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float local_x[MAX_K_WARP] = {0};
    float local_y[MAX_K_WARP] = {0};
    int local_c[MAX_K_WARP] = {0};

    for (int i = idx; i < N; i += stride) {
        int c = labels[i];
        if (c < K) {
            local_x[c] += points_x[i];
            local_y[c] += points_y[i];
            local_c[c] += 1;
        }
    }

    unsigned mask = 0xffffffff;
    for (int c = 0; c < K; ++c) {
        float vx = local_x[c];
        float vy = local_y[c];
        int vc = local_c[c];
        for (int offset = 16; offset > 0; offset >>= 1) {
            vx += __shfl_down_sync(mask, vx, offset);
            vy += __shfl_down_sync(mask, vy, offset);
            vc += __shfl_down_sync(mask, vc, offset);
        }
        if ((threadIdx.x & 31) == 0) {
            int base = blockIdx.x * K + c;
            atomicAdd(&partial_x[base], vx);
            atomicAdd(&partial_y[base], vy);
            atomicAdd(&partial_c[base], vc);
        }
    }
}

// warp (thread coarsening + shared centroids)
__global__ void warp_assign_kernel(const float *points_x, const float *points_y,
                                   const float *cent_x, const float *cent_y,
                                   int *labels, int N, int K) {
    extern __shared__ float s[];
    float *sx = s;
    float *sy = s + K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sx[k] = cent_x[k];
        sy[k] = cent_y[k];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < N; i += stride) {
        float px = points_x[i];
        float py = points_y[i];
        float min_dist = FLT_MAX;
        int best = 0;
#pragma unroll 4
        for (int k = 0; k < K; ++k) {
            float dx = px - sx[k];
            float dy = py - sy[k];
            float dist = dx * dx + dy * dy;
            if (dist < min_dist) { min_dist = dist; best = k; }
        }
        labels[i] = best;
    }
}

// cpu 
void cpu_kmeans(Dataset *data, Centroids *cents, int max_iters, float tol) {
    int K = cents->K;
    int *counts = (int*)calloc(K, sizeof(int));
    float *sum_x = (float*)calloc(K, sizeof(float));
    float *sum_y = (float*)calloc(K, sizeof(float));

    for (int iter = 0; iter < max_iters; ++iter) {
        for (int i = 0; i < data->N; ++i) {
            float min_dist = FLT_MAX;
            int best = 0;
            for (int k = 0; k < K; ++k) {
                float dx = data->x[i] - cents->x[k];
                float dy = data->y[i] - cents->y[k];
                float dist = dx * dx + dy * dy;
                if (dist < min_dist) { min_dist = dist; best = k; }
            }
            data->labels[i] = best;
        }
        memset(counts, 0, K * sizeof(int));
        memset(sum_x, 0, K * sizeof(float));
        memset(sum_y, 0, K * sizeof(float));
        for (int i = 0; i < data->N; ++i) {
            int c = data->labels[i];
            sum_x[c] += data->x[i];
            sum_y[c] += data->y[i];
            counts[c]++;
        }
        float max_shift = 0.f;
        for (int k = 0; k < K; ++k) {
            if (counts[k] > 0) {
                float nx = sum_x[k] / counts[k];
                float ny = sum_y[k] / counts[k];
                float dx = nx - cents->x[k];
                float dy = ny - cents->y[k];
                max_shift = fmaxf(max_shift, sqrtf(dx * dx + dy * dy));
                cents->x[k] = nx;
                cents->y[k] = ny;
            }
        }
        if (max_shift < tol) break;
    }
    free(counts);
    free(sum_x);
    free(sum_y);
}

static float compute_centroid_shift(const float *old_x, const float *old_y,
                                    const float *new_x, const float *new_y, int K) {
    float max_shift = 0.f;
    for (int k = 0; k < K; ++k) {
        float dx = new_x[k] - old_x[k];
        float dy = new_y[k] - old_y[k];
        max_shift = fmaxf(max_shift, sqrtf(dx * dx + dy * dy));
    }
    return max_shift;
}

// gpu naive 
float gpu_kmeans_naive(Dataset *h_data, Centroids *h_cents, int max_iters, float tol) {
    float *d_px, *d_py, *d_cx, *d_cy;
    int *d_labels, *d_counts;
    CUDA_CHECK(cudaMalloc(&d_px, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_py, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cx, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cy, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels, h_data->N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counts, h_cents->K * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_px, h_data->x, h_data->N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_py, h_data->y, h_data->N * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (h_data->N + threads - 1) / threads;
    float *h_old_x = (float*)aligned_malloc(h_cents->K * sizeof(float));
    float *h_old_y = (float*)aligned_malloc(h_cents->K * sizeof(float));

    cudaEvent_t st, ed;
    cudaEventCreate(&st); cudaEventCreate(&ed); cudaEventRecord(st);

    for (int iter = 0; iter < max_iters; ++iter) {
        memcpy(h_old_x, h_cents->x, h_cents->K * sizeof(float));
        memcpy(h_old_y, h_cents->y, h_cents->K * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_cx, h_cents->x, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cy, h_cents->y, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));

        naive_assign_kernel<<<blocks, threads>>>(d_px, d_py, d_cx, d_cy, d_labels, h_data->N, h_cents->K);

        CUDA_CHECK(cudaMemset(d_cx, 0, h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_cy, 0, h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_counts, 0, h_cents->K * sizeof(int)));
        naive_update_kernel<<<blocks, threads>>>(d_px, d_py, d_labels, d_cx, d_cy, d_counts, h_data->N, h_cents->K);

        CUDA_CHECK(cudaMemcpy(h_cents->x, d_cx, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cents->y, d_cy, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));
        int *h_cnt = (int*)aligned_malloc(h_cents->K * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_cnt, d_counts, h_cents->K * sizeof(int), cudaMemcpyDeviceToHost));
        for (int k = 0; k < h_cents->K; ++k) {
            if (h_cnt[k] > 0) {
                h_cents->x[k] /= h_cnt[k];
                h_cents->y[k] /= h_cnt[k];
            } else {
                h_cents->x[k] = h_old_x[k];
                h_cents->y[k] = h_old_y[k];
            }
        }
        free(h_cnt);
        float shift = compute_centroid_shift(h_old_x, h_old_y, h_cents->x, h_cents->y, h_cents->K);
        if (shift < tol) break;
    }

    cudaEventRecord(ed); cudaEventSynchronize(ed);
    float ms = 0; cudaEventElapsedTime(&ms, st, ed);
    CUDA_CHECK(cudaMemcpy(h_data->labels, d_labels, h_data->N * sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_px); cudaFree(d_py); cudaFree(d_cx); cudaFree(d_cy); cudaFree(d_labels); cudaFree(d_counts);
    free(h_old_x); free(h_old_y);
    return ms;
}

// gpu shared 
float gpu_kmeans_shared(Dataset *h_data, Centroids *h_cents, int max_iters, float tol) {
    float *d_px, *d_py, *d_cx, *d_cy;
    int *d_labels, *d_counts;
    CUDA_CHECK(cudaMalloc(&d_px, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_py, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cx, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cy, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels, h_data->N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counts, h_cents->K * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_px, h_data->x, h_data->N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_py, h_data->y, h_data->N * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (h_data->N + threads - 1) / threads;
    size_t smem = 2 * h_cents->K * sizeof(float);
    float *h_old_x = (float*)aligned_malloc(h_cents->K * sizeof(float));
    float *h_old_y = (float*)aligned_malloc(h_cents->K * sizeof(float));

    cudaEvent_t st, ed; cudaEventCreate(&st); cudaEventCreate(&ed); cudaEventRecord(st);
    for (int iter = 0; iter < max_iters; ++iter) {
        memcpy(h_old_x, h_cents->x, h_cents->K * sizeof(float));
        memcpy(h_old_y, h_cents->y, h_cents->K * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_cx, h_cents->x, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cy, h_cents->y, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));

        shared_assign_kernel<<<blocks, threads, smem>>>(d_px, d_py, d_cx, d_cy, d_labels, h_data->N, h_cents->K);

        CUDA_CHECK(cudaMemset(d_cx, 0, h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_cy, 0, h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_counts, 0, h_cents->K * sizeof(int)));
        naive_update_kernel<<<blocks, threads>>>(d_px, d_py, d_labels, d_cx, d_cy, d_counts, h_data->N, h_cents->K);

        CUDA_CHECK(cudaMemcpy(h_cents->x, d_cx, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cents->y, d_cy, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));
        int *h_cnt = (int*)aligned_malloc(h_cents->K * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_cnt, d_counts, h_cents->K * sizeof(int), cudaMemcpyDeviceToHost));
        for (int k = 0; k < h_cents->K; ++k) {
            if (h_cnt[k] > 0) {
                h_cents->x[k] /= h_cnt[k];
                h_cents->y[k] /= h_cnt[k];
            } else {
                h_cents->x[k] = h_old_x[k];
                h_cents->y[k] = h_old_y[k];
            }
        }
        free(h_cnt);
        if (compute_centroid_shift(h_old_x, h_old_y, h_cents->x, h_cents->y, h_cents->K) < tol) break;
    }
    cudaEventRecord(ed); cudaEventSynchronize(ed);
    float ms = 0; cudaEventElapsedTime(&ms, st, ed);
    CUDA_CHECK(cudaMemcpy(h_data->labels, d_labels, h_data->N * sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_px); cudaFree(d_py); cudaFree(d_cx); cudaFree(d_cy); cudaFree(d_labels); cudaFree(d_counts);
    free(h_old_x); free(h_old_y);
    return ms;
}

// gpu reduction 
float gpu_kmeans_reduction(Dataset *h_data, Centroids *h_cents, int max_iters, float tol) {
    float *d_px, *d_py, *d_cx, *d_cy;
    float *d_partial_x, *d_partial_y;
    int *d_labels, *d_partial_c;

    CUDA_CHECK(cudaMalloc(&d_px, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_py, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cx, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cy, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels, h_data->N * sizeof(int)));

    int threads = 256;
    int blocks = (h_data->N + threads - 1) / threads;
    size_t smem_stage1 = 2 * h_cents->K * sizeof(float) + h_cents->K * sizeof(int);
    CUDA_CHECK(cudaMalloc(&d_partial_x, blocks * h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_y, blocks * h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_c, blocks * h_cents->K * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_px, h_data->x, h_data->N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_py, h_data->y, h_data->N * sizeof(float), cudaMemcpyHostToDevice));

    float *h_old_x = (float*)aligned_malloc(h_cents->K * sizeof(float));
    float *h_old_y = (float*)aligned_malloc(h_cents->K * sizeof(float));

    cudaEvent_t st, ed; cudaEventCreate(&st); cudaEventCreate(&ed); cudaEventRecord(st);
    for (int iter = 0; iter < max_iters; ++iter) {
        memcpy(h_old_x, h_cents->x, h_cents->K * sizeof(float));
        memcpy(h_old_y, h_cents->y, h_cents->K * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_cx, h_cents->x, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cy, h_cents->y, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));

        shared_assign_kernel<<<blocks, threads, 2 * h_cents->K * sizeof(float)>>>(d_px, d_py, d_cx, d_cy, d_labels, h_data->N, h_cents->K);

        CUDA_CHECK(cudaMemset(d_partial_x, 0, blocks * h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_partial_y, 0, blocks * h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_partial_c, 0, blocks * h_cents->K * sizeof(int)));
        reduction_stage1_kernel<<<blocks, threads, smem_stage1>>>(d_px, d_py, d_labels, d_partial_x, d_partial_y, d_partial_c, h_data->N, h_cents->K);

        int blocks_stage2 = (h_cents->K + threads - 1) / threads;
        reduction_stage2_kernel<<<blocks_stage2, threads>>>(d_partial_x, d_partial_y, d_partial_c, d_cx, d_cy, h_cents->K, blocks);
        CUDA_CHECK(cudaMemcpy(h_cents->x, d_cx, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cents->y, d_cy, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));

        if (compute_centroid_shift(h_old_x, h_old_y, h_cents->x, h_cents->y, h_cents->K) < tol) break;
    }
    cudaEventRecord(ed); cudaEventSynchronize(ed);
    float ms = 0; cudaEventElapsedTime(&ms, st, ed);
    CUDA_CHECK(cudaMemcpy(h_data->labels, d_labels, h_data->N * sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_px); cudaFree(d_py); cudaFree(d_cx); cudaFree(d_cy); cudaFree(d_labels);
    cudaFree(d_partial_x); cudaFree(d_partial_y); cudaFree(d_partial_c);
    free(h_old_x); free(h_old_y);
    return ms;
}

// gpu warp reduce 
float gpu_kmeans_warp_reduce(Dataset *h_data, Centroids *h_cents, int max_iters, float tol) {
    if (h_cents->K > MAX_K_WARP) {
        return gpu_kmeans_reduction(h_data, h_cents, max_iters, tol);
    }

    float *d_px, *d_py, *d_cx, *d_cy;
    float *d_partial_x, *d_partial_y;
    int *d_labels, *d_partial_c;

    CUDA_CHECK(cudaMalloc(&d_px, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_py, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cx, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cy, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels, h_data->N * sizeof(int)));

    int threads = 256;
    int blocks = (h_data->N + threads - 1) / threads;
    CUDA_CHECK(cudaMalloc(&d_partial_x, blocks * h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_y, blocks * h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_c, blocks * h_cents->K * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_px, h_data->x, h_data->N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_py, h_data->y, h_data->N * sizeof(float), cudaMemcpyHostToDevice));

    float *h_old_x = (float*)aligned_malloc(h_cents->K * sizeof(float));
    float *h_old_y = (float*)aligned_malloc(h_cents->K * sizeof(float));

    cudaEvent_t st, ed; cudaEventCreate(&st); cudaEventCreate(&ed); cudaEventRecord(st);
    for (int iter = 0; iter < max_iters; ++iter) {
        memcpy(h_old_x, h_cents->x, h_cents->K * sizeof(float));
        memcpy(h_old_y, h_cents->y, h_cents->K * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_cx, h_cents->x, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cy, h_cents->y, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));

        shared_assign_kernel<<<blocks, threads, 2 * h_cents->K * sizeof(float)>>>(d_px, d_py, d_cx, d_cy, d_labels, h_data->N, h_cents->K);

        CUDA_CHECK(cudaMemset(d_partial_x, 0, blocks * h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_partial_y, 0, blocks * h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_partial_c, 0, blocks * h_cents->K * sizeof(int)));
        reduction_stage1_warp_shuffle<<<blocks, threads>>>(d_px, d_py, d_labels, d_partial_x, d_partial_y, d_partial_c, h_data->N, h_cents->K);

        int blocks_stage2 = (h_cents->K + threads - 1) / threads;
        reduction_stage2_kernel<<<blocks_stage2, threads>>>(d_partial_x, d_partial_y, d_partial_c, d_cx, d_cy, h_cents->K, blocks);
        CUDA_CHECK(cudaMemcpy(h_cents->x, d_cx, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cents->y, d_cy, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));

        if (compute_centroid_shift(h_old_x, h_old_y, h_cents->x, h_cents->y, h_cents->K) < tol) break;
    }
    cudaEventRecord(ed); cudaEventSynchronize(ed);
    float ms = 0; cudaEventElapsedTime(&ms, st, ed);
    CUDA_CHECK(cudaMemcpy(h_data->labels, d_labels, h_data->N * sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_px); cudaFree(d_py); cudaFree(d_cx); cudaFree(d_cy); cudaFree(d_labels);
    cudaFree(d_partial_x); cudaFree(d_partial_y); cudaFree(d_partial_c);
    free(h_old_x); free(h_old_y);
    return ms;
}

// gpu warp 
float gpu_kmeans_warp(Dataset *h_data, Centroids *h_cents, int max_iters, float tol) {
    float *d_px, *d_py, *d_cx, *d_cy;
    float *d_partial_x, *d_partial_y;
    int *d_labels, *d_partial_c;

    CUDA_CHECK(cudaMalloc(&d_px, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_py, h_data->N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cx, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cy, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels, h_data->N * sizeof(int)));

    int threads = 256;
    int blocks = (h_data->N + threads - 1) / threads;
    size_t smem_assign = 2 * h_cents->K * sizeof(float);
    size_t smem_stage1 = 2 * h_cents->K * sizeof(float) + h_cents->K * sizeof(int);
    CUDA_CHECK(cudaMalloc(&d_partial_x, blocks * h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_y, blocks * h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_c, blocks * h_cents->K * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_px, h_data->x, h_data->N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_py, h_data->y, h_data->N * sizeof(float), cudaMemcpyHostToDevice));

    float *h_old_x = (float*)aligned_malloc(h_cents->K * sizeof(float));
    float *h_old_y = (float*)aligned_malloc(h_cents->K * sizeof(float));

    cudaEvent_t st, ed; cudaEventCreate(&st); cudaEventCreate(&ed); cudaEventRecord(st);
    for (int iter = 0; iter < max_iters; ++iter) {
        memcpy(h_old_x, h_cents->x, h_cents->K * sizeof(float));
        memcpy(h_old_y, h_cents->y, h_cents->K * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_cx, h_cents->x, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cy, h_cents->y, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));

        warp_assign_kernel<<<blocks, threads, smem_assign>>>(d_px, d_py, d_cx, d_cy, d_labels, h_data->N, h_cents->K);

        CUDA_CHECK(cudaMemset(d_partial_x, 0, blocks * h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_partial_y, 0, blocks * h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_partial_c, 0, blocks * h_cents->K * sizeof(int)));
        reduction_stage1_kernel<<<blocks, threads, smem_stage1>>>(d_px, d_py, d_labels, d_partial_x, d_partial_y, d_partial_c, h_data->N, h_cents->K);

        int blocks_stage2 = (h_cents->K + threads - 1) / threads;
        reduction_stage2_kernel<<<blocks_stage2, threads>>>(d_partial_x, d_partial_y, d_partial_c, d_cx, d_cy, h_cents->K, blocks);
        CUDA_CHECK(cudaMemcpy(h_cents->x, d_cx, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cents->y, d_cy, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));

        if (compute_centroid_shift(h_old_x, h_old_y, h_cents->x, h_cents->y, h_cents->K) < tol) break;
    }
    cudaEventRecord(ed); cudaEventSynchronize(ed);
    float ms = 0; cudaEventElapsedTime(&ms, st, ed);
    CUDA_CHECK(cudaMemcpy(h_data->labels, d_labels, h_data->N * sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_px); cudaFree(d_py); cudaFree(d_cx); cudaFree(d_cy); cudaFree(d_labels);
    cudaFree(d_partial_x); cudaFree(d_partial_y); cudaFree(d_partial_c);
    free(h_old_x); free(h_old_y);
    return ms;
}

// gpu aos naive 
float gpu_kmeans_aos_naive(DatasetAoS *h_data, Centroids *h_cents, int max_iters, float tol) {
    float2 *d_p;
    float *d_cx, *d_cy;
    int *d_labels, *d_counts;
    CUDA_CHECK(cudaMalloc(&d_p, h_data->N * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_cx, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cy, h_cents->K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels, h_data->N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counts, h_cents->K * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_p, h_data->xy, h_data->N * sizeof(float2), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (h_data->N + threads - 1) / threads;
    float *h_old_x = (float*)aligned_malloc(h_cents->K * sizeof(float));
    float *h_old_y = (float*)aligned_malloc(h_cents->K * sizeof(float));

    cudaEvent_t st, ed; cudaEventCreate(&st); cudaEventCreate(&ed); cudaEventRecord(st);
    for (int iter = 0; iter < max_iters; ++iter) {
        memcpy(h_old_x, h_cents->x, h_cents->K * sizeof(float));
        memcpy(h_old_y, h_cents->y, h_cents->K * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_cx, h_cents->x, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cy, h_cents->y, h_cents->K * sizeof(float), cudaMemcpyHostToDevice));

        naive_aos_assign_kernel<<<blocks, threads>>>(d_p, d_cx, d_cy, d_labels, h_data->N, h_cents->K);

        CUDA_CHECK(cudaMemset(d_cx, 0, h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_cy, 0, h_cents->K * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_counts, 0, h_cents->K * sizeof(int)));
        naive_aos_update_kernel<<<blocks, threads>>>(d_p, d_labels, d_cx, d_cy, d_counts, h_data->N, h_cents->K);

        CUDA_CHECK(cudaMemcpy(h_cents->x, d_cx, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cents->y, d_cy, h_cents->K * sizeof(float), cudaMemcpyDeviceToHost));
        int *h_cnt = (int*)aligned_malloc(h_cents->K * sizeof(int));
        CUDA_CHECK(cudaMemcpy(h_cnt, d_counts, h_cents->K * sizeof(int), cudaMemcpyDeviceToHost));
        for (int k = 0; k < h_cents->K; ++k) {
            if (h_cnt[k] > 0) {
                h_cents->x[k] /= h_cnt[k];
                h_cents->y[k] /= h_cnt[k];
            } else {
                h_cents->x[k] = h_old_x[k];
                h_cents->y[k] = h_old_y[k];
            }
        }
        free(h_cnt);
        if (compute_centroid_shift(h_old_x, h_old_y, h_cents->x, h_cents->y, h_cents->K) < tol) break;
    }
    cudaEventRecord(ed); cudaEventSynchronize(ed);
    float ms = 0; cudaEventElapsedTime(&ms, st, ed);
    CUDA_CHECK(cudaMemcpy(h_data->labels, d_labels, h_data->N * sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_p); cudaFree(d_cx); cudaFree(d_cy); cudaFree(d_labels); cudaFree(d_counts);
    free(h_old_x); free(h_old_y);
    return ms;
}

void generate_synthetic_data(Dataset *data, int N, int K) {
    data->N = N; data->D = 2;
    data->x = (float*)aligned_malloc(N * sizeof(float));
    data->y = (float*)aligned_malloc(N * sizeof(float));
    data->labels = (int*)aligned_malloc(N * sizeof(int));
    srand(42);
    for (int i = 0; i < N; ++i) {
        int c = i % K;
        data->x[i] = c * 10.0f + (rand() / (float)RAND_MAX) * 5.0f;
        data->y[i] = c * 10.0f + (rand() / (float)RAND_MAX) * 5.0f;
    }
}

void init_centroids(Centroids *c, int K) {
    c->K = K;
    c->x = (float*)aligned_malloc(K * sizeof(float));
    c->y = (float*)aligned_malloc(K * sizeof(float));
    srand(123);
    for (int k = 0; k < K; ++k) {
        c->x[k] = (rand() / (float)RAND_MAX) * 50.f;
        c->y[k] = (rand() / (float)RAND_MAX) * 50.f;
    }
}

void generate_aos_data(DatasetAoS *data, int N, int K) {
    data->N = N; data->D = 2;
    data->xy = (float2*)aligned_malloc(N * sizeof(float2));
    data->labels = (int*)aligned_malloc(N * sizeof(int));
    srand(24);
    for (int i = 0; i < N; ++i) {
        int c = i % K;
        float x = c * 10.0f + (rand() / (float)RAND_MAX) * 5.0f;
        float y = c * 10.0f + (rand() / (float)RAND_MAX) * 5.0f;
        aoassign(data->xy, i, x, y);
    }
}

void free_dataset(Dataset *d) {
    free(d->x); free(d->y); free(d->labels);
}

void free_dataset_aos(DatasetAoS *d) {
    free(d->xy); free(d->labels);
}
void free_centroids(Centroids *c) {
    free(c->x); free(c->y);
}

int main(int argc, char **argv) {
    int max_iters = 50;
    float tol = 1e-3f;
    int tests[][2] = {{10000, 5}, {100000, 10}, {1000000, 20}};
    int num_tests = sizeof(tests) / sizeof(tests[0]);

    printf("%-10s %-6s %-12s %-12s %-12s %-12s %-12s %-12s\n",
           "N", "K", "AoS(ms)", "SoA(ms)", "Shared(ms)", "Reduce(ms)", "WarpAsn(ms)", "WarpRed(ms)");
    for (int t = 0; t < num_tests; ++t) {
        int N = tests[t][0];
        int K = tests[t][1];
        Dataset data; generate_synthetic_data(&data, N, K);
        DatasetAoS data_aos; generate_aos_data(&data_aos, N, K);

        Centroids c_aos; init_centroids(&c_aos, K);
        float taos = gpu_kmeans_aos_naive(&data_aos, &c_aos, max_iters, tol);

        Centroids c1; init_centroids(&c1, K);
        float tn = gpu_kmeans_naive(&data, &c1, max_iters, tol);

        Centroids c2; init_centroids(&c2, K);
        float ts = gpu_kmeans_shared(&data, &c2, max_iters, tol);

        Centroids c3; init_centroids(&c3, K);
        float tr = gpu_kmeans_reduction(&data, &c3, max_iters, tol);

        Centroids c4; init_centroids(&c4, K);
        float tw = gpu_kmeans_warp(&data, &c4, max_iters, tol);

        Centroids c5; init_centroids(&c5, K);
        float twr = gpu_kmeans_warp_reduce(&data, &c5, max_iters, tol);

        printf("%-10d %-6d %-12.2f %-12.2f %-12.2f %-12.2f %-12.2f %-12.2f\n",
               N, K, taos, tn, ts, tr, tw, twr);
        free_centroids(&c_aos); free_centroids(&c1); free_centroids(&c2); free_centroids(&c3); free_centroids(&c4); free_centroids(&c5);
        free_dataset(&data); free_dataset_aos(&data_aos);
    }
    return 0;
}