#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>

constexpr int B = 128;
constexpr int D = 64;

// Each CTA handles one query and one 128-key partition.
// Each thread owns a token; shared memory holds the previous scan level.
// Read/compute -> barrier -> write -> barrier implements Hillis-Steele,
// not an in-place asynchronous recurrence.
__global__ void hillis_steele_128(
    const float* q, const float* k, const float* v,
    float* m_out, float* z_out, float* s_out,
    int n, int start, int rows, int bh) {
  const int t = threadIdx.x;
  const int row = blockIdx.x;
  const int part = blockIdx.y;
  const int h = blockIdx.z;
  const int key = part * B + t;
  const int query = start + row;
  const long long base = (long long)h * n * D;
  __shared__ float sm[B], sz[B];
  // Transpose W so accesses by neighboring threads are contiguous.
  __shared__ float sw[D][B];
  __shared__ float sq[D];
  if (t < D) sq[t] = q[base + (long long)query * D + t];
  __syncthreads();
  float m = -CUDART_INF_F, z = 0.f;
  float w[D];
  if (key < n) {
    float score = 0.f;
    #pragma unroll
    for (int d=0; d<D; ++d)
      score = fmaf(sq[d], k[base + (long long)key * D + d], score);
    m = score * (0.125f * 1.4426950408889634f);
    z = 1.f;
    #pragma unroll
    for (int d=0; d<D; ++d) w[d] = v[base + (long long)key * D + d];
  } else {
    #pragma unroll
    for (int d=0; d<D; ++d) w[d] = 0.f;
  }
  sm[t]=m; sz[t]=z;
  #pragma unroll
  for (int d=0; d<D; ++d) sw[d][t]=w[d];
  __syncthreads();
  #pragma unroll
  for (int step=1; step<B; step*=2) {
    if (t>=step) {
      const float ml=sm[t-step], zl=sz[t-step];
      const float hi=fmaxf(m,ml);
      const float safe=(hi == -CUDART_INF_F) ? 0.f : hi;
      const float a=z>0.f ? exp2f(m-safe) : 0.f;
      const float b=zl>0.f ? exp2f(ml-safe) : 0.f;
      z=fmaf(b,zl,a*z);
      #pragma unroll
      for(int d=0; d<D; ++d) w[d]=fmaf(b,sw[d][t-step],a*w[d]);
      m=hi;
    }
    __syncthreads();
    sm[t]=m; sz[t]=z;
    #pragma unroll
    for(int d=0; d<D; ++d) sw[d][t]=w[d];
    __syncthreads();
  }
  // Last inclusive prefix is the entire partition, including padded identities.
  const long long idx=((long long)part*rows+row)*bh+h;
  if(t==0) { m_out[idx]=sm[B-1]; z_out[idx]=sz[B-1]; }
  if(t<D) s_out[idx*D+t]=sw[t][B-1];
}

void phase1(torch::Tensor q, torch::Tensor k, torch::Tensor v,
            torch::Tensor m, torch::Tensor z, torch::Tensor s,
            int start, int rows) {
  const c10::cuda::CUDAGuard guard(q.device());
  const int n=q.size(2), bh=q.size(0)*q.size(1);
  hillis_steele_128<<<dim3(rows,(n+B-1)/B,bh),B,0,at::cuda::getCurrentCUDAStream()>>>(
    q.data_ptr<float>(),k.data_ptr<float>(),v.data_ptr<float>(),
    m.data_ptr<float>(),z.data_ptr<float>(),s.data_ptr<float>(),n,start,rows,bh);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("phase1", &phase1);
}
