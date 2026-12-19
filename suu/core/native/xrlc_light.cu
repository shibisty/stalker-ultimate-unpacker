// xrLC's LightPoint on the GPU (CUDA): the same BVH and the same sums as native_rs/src/bvh.rs, one thread per ray.
// Built into xrlc_light.ptx by scripts/build_ptx.py (NVRTC, compute_75 and up); the driver compiles the PTX for the
// card when suu/core/cuda_light.py loads it, so no CUDA toolkit is needed to run it.
// Compiled as plain C++ (no __CUDACC__) the same kernels run on the CPU, one thread after another: tests/test_cuda_light.py
// builds it so and drives suu/core/cuda_light.py through a stand-in for the driver.

#ifndef __CUDACC__
#include <math.h>
#define __device__
#define __global__
#define __forceinline__ inline
#define LIGHT_HOST 1
#define ATOMIC_ADD(p, v) (*(p) += (v))
#else
#define ATOMIC_ADD(p, v) atomicAdd((p), (v))
#endif

extern "C" {

struct Node {
    float lo[3], hi[3];
    unsigned idx, n;  // leaf: faces [idx, idx + n); inner: n = 0, left child = this + 1, right = idx
};

__device__ __forceinline__ bool slab(const Node& nd, const float o[3], const float inv[3], float tmax, float* tin) {
    float t0 = 0.f, t1 = tmax;
    for (int k = 0; k < 3; k++) {
        float a = (nd.lo[k] - o[k]) * inv[k];
        float b = (nd.hi[k] - o[k]) * inv[k];
        if (a > b) { float c = a; a = b; b = c; }
        if (a > t0) t0 = a;  // NaN (0 * inf) keeps the bound
        if (b < t1) t1 = b;
    }
    *tin = t0;
    return t0 <= t1;
}

// face: a, b - a, c - a, pass. Returns t in (0, tmax) or -1.
__device__ __forceinline__ float hit(const float* t, const float o[3], const float d[3], float tmax) {
    float e1[3] = {t[3], t[4], t[5]}, e2[3] = {t[6], t[7], t[8]};
    float pv[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
    float det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
    if (fabsf(det) < 1e-12f) return -1.f;
    float inv = 1.f / det;
    float s[3] = {o[0] - t[0], o[1] - t[1], o[2] - t[2]};
    float u = (s[0] * pv[0] + s[1] * pv[1] + s[2] * pv[2]) * inv;
    if (!(u >= 0.f && u <= 1.f)) return -1.f;
    float q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
    float v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
    if (v < 0.f || u + v > 1.f) return -1.f;
    float tt = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    return (tt > 0.f && tt < tmax) ? tt : -1.f;
}

// How much light passes from o along d for t in (0, tmax): see-through faces multiply, an opaque one stops it.
__device__ float transmit(const Node* nodes, const float* faces, const float o[3], const float d[3], float tmax) {
    float inv[3] = {1.f / d[0], 1.f / d[1], 1.f / d[2]};
    float tin;
    if (!slab(nodes[0], o, inv, tmax, &tin)) return 1.f;
    unsigned stack[64];
    int sp = 1;
    stack[0] = 0;
    float scale = 1.f;
    float seen[16];
    int ns = 0;
    while (sp > 0) {
        unsigned ni = stack[--sp];
        const Node& nd = nodes[ni];
        if (nd.n > 0) {
            for (unsigned f = nd.idx; f < nd.idx + nd.n; f++) {
                const float* t = faces + (size_t)f * 10;
                float th = hit(t, o, d, tmax);
                if (th < 0.f) continue;
                float p = t[9];
                if (p <= 0.f) return 0.f;
                bool dup = false;  // the same crossing twice (a shared edge) passes once
                for (int j = 0; j < ns; j++)
                    if (fabsf(seen[j] - th) <= 1e-6f * (1.f + th)) { dup = true; break; }
                if (dup) continue;
                if (ns < 16) seen[ns++] = th;
                scale *= p;
                if (scale < 1e-3f) return 0.f;
            }
            continue;
        }
        unsigned l = ni + 1, r = nd.idx;
        float tl, tr;
        bool hl = slab(nodes[l], o, inv, tmax, &tl), hr = slab(nodes[r], o, inv, tmax, &tr);
        if (hl && hr) {
            if (sp + 2 > 64) continue;
            if (tl <= tr) { stack[sp++] = r; stack[sp++] = l; }
            else { stack[sp++] = l; stack[sp++] = r; }
        } else if (hl) {
            stack[sp++] = l;
        } else if (hr) {
            stack[sp++] = r;
        }
    }
    return scale;
}

// One ray of the sky or the sun: point i, direction k. pn: points lifted along their normals (P + N x lift).
__device__ float dir_ray(const Node* nodes, const float* faces, const float* pn, const float* nrm, const float* dirs,
                         unsigned i, unsigned k, float nudge, float reach) {
    const float* ld = dirs + k * 3;
    const float* nn = nrm + (size_t)i * 3;
    if (ld[0] * nn[0] + ld[1] * nn[1] + ld[2] * nn[2] <= 0.f) return 0.f;
    float o[3] = {pn[i * 3] + ld[0] * nudge, pn[i * 3 + 1] + ld[1] * nudge, pn[i * 3 + 2] + ld[2] * nudge};
    float d[3] = {ld[0] * reach, ld[1] * reach, ld[2] * reach};
    return transmit(nodes, faces, o, d, 1.f);
}

// One lamp for point i: its rgb (not yet x colour) = cos x visible x (1 / att - R x falloff). par: range a0 a1 a2 falloff
__device__ float lamp_ray(const Node* nodes, const float* faces, const float* p, const float* pn, const float* nrm,
                          const float* lpos, const float* par, unsigned i) {
    const float* q = p + (size_t)i * 3;
    float d[3] = {lpos[0] - q[0], lpos[1] - q[1], lpos[2] - q[2]};
    float sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if (sq > par[0] * par[0]) return 0.f;
    float r = fmaxf(sqrtf(sq), 1e-9f);
    const float* nn = nrm + (size_t)i * 3;
    float dd = (d[0] * nn[0] + d[1] * nn[1] + d[2] * nn[2]) / r;
    if (dd <= 0.f) return 0.f;
    float o[3] = {pn[i * 3], pn[i * 3 + 1], pn[i * 3 + 2]};
    float vis = transmit(nodes, faces, o, d, 1.f);
    if (vis <= 0.f) return 0.f;
    float inv = 1.f / fmaxf(par[1] + par[2] * r + par[3] * r * r, 1e-9f) - r * par[4];
    return dd * vis * inv;
}

// thread g of light_dirs: rays k0 .. k0 + nk of the directions for all n points, g = (direction, point) - the
// points come sorted by place, so a warp traces neighbours along one direction
__device__ __forceinline__ void dirs_one(unsigned long long g, const Node* nodes, const float* faces, const float* pn,
                                         const float* nrm, unsigned n, const float* dirs, unsigned k0, float nudge,
                                         float reach, float energy, float* out) {
    unsigned i = (unsigned)(g % n), k = k0 + (unsigned)(g / n);
    float v = dir_ray(nodes, faces, pn, nrm, dirs, i, k, nudge, reach);
    if (v > 0.f) ATOMIC_ADD(out + i, v * energy);
}

// thread g of light_lamps: lamps l0 .. l0 + nl for all n points; out n x 3
__device__ __forceinline__ void lamps_one(unsigned long long g, const Node* nodes, const float* faces, const float* p,
                                          const float* pn, const float* nrm, unsigned n, const float* lpos,
                                          const float* lcol, const float* lpar, unsigned l0, float* out) {
    unsigned i = (unsigned)(g % n), l = l0 + (unsigned)(g / n);
    float a = lamp_ray(nodes, faces, p, pn, nrm, lpos + l * 3, lpar + l * 5, i);
    if (a != 0.f) {
        ATOMIC_ADD(out + i * 3, a * lcol[l * 3]);
        ATOMIC_ADD(out + i * 3 + 1, a * lcol[l * 3 + 1]);
        ATOMIC_ADD(out + i * 3 + 2, a * lcol[l * 3 + 2]);
    }
}

#ifndef LIGHT_HOST
__global__ void light_dirs(const Node* nodes, const float* faces, const float* pn, const float* nrm, unsigned n,
                           const float* dirs, unsigned k0, unsigned nk, float nudge, float reach, float energy,
                           float* out) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g < (unsigned long long)n * nk) dirs_one(g, nodes, faces, pn, nrm, n, dirs, k0, nudge, reach, energy, out);
}

__global__ void light_lamps(const Node* nodes, const float* faces, const float* p, const float* pn, const float* nrm,
                            unsigned n, const float* lpos, const float* lcol, const float* lpar, unsigned l0,
                            unsigned nl, float* out) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g < (unsigned long long)n * nl) lamps_one(g, nodes, faces, p, pn, nrm, n, lpos, lcol, lpar, l0, out);
}
#else
// the kernels on the CPU, every thread in turn (tests: a stand-in driver runs these for cuLaunchKernel)
void light_dirs(const Node* nodes, const float* faces, const float* pn, const float* nrm, unsigned n,
                const float* dirs, unsigned k0, unsigned nk, float nudge, float reach, float energy, float* out) {
    for (unsigned long long g = 0; g < (unsigned long long)n * nk; g++)
        dirs_one(g, nodes, faces, pn, nrm, n, dirs, k0, nudge, reach, energy, out);
}

void light_lamps(const Node* nodes, const float* faces, const float* p, const float* pn, const float* nrm, unsigned n,
                 const float* lpos, const float* lcol, const float* lpar, unsigned l0, unsigned nl, float* out) {
    for (unsigned long long g = 0; g < (unsigned long long)n * nl; g++)
        lamps_one(g, nodes, faces, p, pn, nrm, n, lpos, lcol, lpar, l0, out);
}
#endif
}
