// silu(gate) * up, element by element. The expression and its order are the
// built-in `silu_mul_kernel`'s, so the two give the same bits.
extern "C" __global__ void silu_mul_f32(const float* gate, const float* up, float* out, int n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = gate[i];
        float activated = v * (1.0f / (1.0f + expf(-v)));
        out[i] = activated * up[i];
    }
}
