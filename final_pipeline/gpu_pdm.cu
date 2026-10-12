// Origin-averaged Stellingwerf theta over many trial periods, one CUDA block
// per (curve, chunk of periods).  Reproduces `pdm.theta_grid` (n_b = 15,
// 1440/15 = 96 bin origins) cadence for cadence:
//
//   * phase is fmod(t, P) / P and the sub-bin floor(phase * 1440), the same
//     IEEE-exact operations numpy performs, so every cadence lands in the same
//     sub-bin as on the CPU;
//   * each origin a groups sub-bins {j*96 - a, ..., j*96 - a + 95} (mod 1440)
//     into bin j, so one histogram of 1440 cells serves all 96 origins;
//   * sum_j s2_j = S2 for any partition, so only (count, sum) are histogrammed
//     and  num = S2 - sum_j s1_j^2 / n_j,  dof = n - #occupied bins.
//     A bin holding one cadence contributes zero to both, as on the CPU;
//   * sums are accumulated in 64-bit fixed point (the host pre-scales the
//     centred magnitudes), so the histogram is exact and bit-reproducible
//     whatever order the atomics land in.
//
// theta_a = num_a / dof_a / var_tot, and the output is the mean over the
// origins with dof_a > 0 (nan if none), exactly as `_pooled_within_bin`.

#include <cuda_runtime.h>
#include <stdint.h>

#define M 1440
#define NB 15
#define NAL 96
#define BLOCK 256
#define WTH 240            // window threads, each owning M / WTH = 6 starts
#define WPER (M / WTH)

__device__ __forceinline__ double dnan() {
    return __longlong_as_double(0x7ff8000000000000ULL);
}

extern "C" __global__ __launch_bounds__(BLOCK)
void theta_avg_kernel(const double* __restrict__ tt,      // flat relative times
                      const long long* __restrict__ mq,   // flat fixed-point mags
                      const long long* __restrict__ cstart,
                      const int* __restrict__ cnpts,
                      const double* __restrict__ inv_scale,
                      const double* __restrict__ s2tot,   // sum of centred m^2
                      const double* __restrict__ vtot,    // m.var()
                      const double* __restrict__ periods, // flat trial periods
                      const int* __restrict__ task_curve,
                      const int* __restrict__ task_p0,
                      const int* __restrict__ task_np,
                      double* __restrict__ out)           // flat, per period
{
    __shared__ int cnt[M];
    __shared__ unsigned long long sm[M];
    __shared__ int wn[M];
    __shared__ double w1[M];
    __shared__ double tha[NAL];

    const int task = blockIdx.x;
    const int tid = threadIdx.x;
    const int c = task_curve[task];
    const long long a0 = cstart[c];
    const int n = cnpts[c];
    const double* __restrict__ T = tt + a0;
    const long long* __restrict__ Q = mq + a0;
    const double isc = inv_scale[c];
    const double S2 = s2tot[c];
    const double var = vtot[c];

    for (int r = 0; r < task_np[task]; ++r) {
        const int pi = task_p0[task] + r;
        const double P = periods[pi];

        for (int i = tid; i < M; i += BLOCK) { cnt[i] = 0; sm[i] = 0ULL; }
        __syncthreads();

        for (int i = tid; i < n; i += BLOCK) {
            const double ph = fmod(T[i], P) / P;
            long long s = (long long)(ph * (double)M);
            if (s > M - 1) s = M - 1;
            if (s < 0) s = 0;
            atomicAdd(&cnt[s], 1);
            atomicAdd(&sm[s], (unsigned long long)Q[i]);   // two's complement
        }
        __syncthreads();

        // window sums over NAL consecutive sub-bins, one per start, sliding
        if (tid < WTH) {
            const int s0 = tid * WPER;
            int cn = 0;
            long long cs = 0;
            for (int k = 0; k < NAL; ++k) {
                const int q = (s0 + k) % M;
                cn += cnt[q];
                cs += (long long)sm[q];
            }
            for (int j = 0; j < WPER; ++j) {
                const int s = s0 + j;
                wn[s] = cn;
                w1[s] = (double)cs * isc;
                const int out_q = s % M, in_q = (s + NAL) % M;
                cn += cnt[in_q] - cnt[out_q];
                cs += (long long)sm[in_q] - (long long)sm[out_q];
            }
        }
        __syncthreads();

        if (tid < NAL) {
            const int a = tid;
            double num = S2;
            int occ = 0;
            for (int j = 0; j < NB; ++j) {
                const int s = ((j * NAL - a) % M + M) % M;
                const int k = wn[s];
                if (k >= 1) { num -= w1[s] * w1[s] / (double)k; ++occ; }
            }
            const int dof = n - occ;
            tha[a] = (dof > 0) ? num / (double)dof : dnan();
        }
        __syncthreads();

        if (tid == 0) {
            double acc = 0.0;
            int k = 0;
            for (int a = 0; a < NAL; ++a) {
                const double v = tha[a];
                if (v == v) { acc += v; ++k; }
            }
            out[pi] = (k > 0 && var > 0.0) ? (acc / k) / var : dnan();
        }
        __syncthreads();
    }
}

extern "C" int theta_avg_launch(const double* tt, const long long* mq,
                                const long long* cstart, const int* cnpts,
                                const double* inv_scale, const double* s2tot,
                                const double* vtot, const double* periods,
                                const int* task_curve, const int* task_p0,
                                const int* task_np, double* out, int ntask,
                                void* stream)
{
    if (ntask <= 0) return 0;
    theta_avg_kernel<<<ntask, BLOCK, 0, (cudaStream_t)stream>>>(
        tt, mq, cstart, cnpts, inv_scale, s2tot, vtot, periods,
        task_curve, task_p0, task_np, out);
    return (int)cudaGetLastError();
}
