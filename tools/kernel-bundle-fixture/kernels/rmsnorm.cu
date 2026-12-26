// RMSNorm scaled by its weight, one block per row, the partial sums in dynamic
// shared memory of one float a thread. The block of 256, the order of the sums
// and the expression are the built-in `rmsnorm_kernel`'s, for the same bits.
extern "C" __global__ void rmsnorm_f32(const float* input, const float* weight, float* out,
                                       int width, float epsilon) {
    extern __shared__ float sums[];
    const float* row = input + (long)blockIdx.x * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) sum += row[i] * row[i];
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) sums[threadIdx.x] += sums[threadIdx.x + half];
        __syncthreads();
    }
    float scale = 1.0f / sqrtf(sums[0] / (float)width + epsilon);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        out[(long)blockIdx.x * width + i] = row[i] * scale * weight[i];
    }
}
