/* Ray casting against a level's collision mesh (level.cform) for the recomputation of AI nodes, covers and light.
   The triangles are binned into columns of a 2D grid laid over X-Z (levels are flat and wide: a 3D grid would be
   mostly empty); a ray walks the columns it crosses (2D DDA) and tests the triangles of each, nearest first.
   Plain C, loaded with ctypes (ctypes releases the GIL, so several Python threads cast in parallel). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

typedef struct {
    const float *v;        /* vertices, 3 floats each (owned by the caller, must stay alive) */
    const uint32_t *t;     /* triangles, 3 indices each */
    uint32_t nt;
    float x0, z0, cell;
    int nx, nz;
    uint32_t *start;       /* nx*nz+1 */
    uint32_t *items;       /* triangle ids by column */
    float *ylo, *yhi;      /* per column: lowest and highest point of its triangles */
    float ytop;
} Grid;

API void *geo_create(const float *v, const uint32_t *t, uint32_t nt, float x0, float z0, float cell, int nx, int nz)
{
    Grid *g = (Grid *)calloc(1, sizeof(Grid));
    uint32_t i, total = 0;
    uint32_t *count;
    if (!g) return 0;
    g->v = v; g->t = t; g->nt = nt; g->x0 = x0; g->z0 = z0; g->cell = cell; g->nx = nx; g->nz = nz;
    g->start = (uint32_t *)calloc((size_t)nx * nz + 1, sizeof(uint32_t));
    count = (uint32_t *)calloc((size_t)nx * nz, sizeof(uint32_t));
    if (!g->start || !count) { free(g->start); free(count); free(g); return 0; }
    for (int pass = 0; pass < 2; ++pass) {
        for (i = 0; i < nt; ++i) {
            const float *a = v + 3 * t[3 * i], *b = v + 3 * t[3 * i + 1], *c = v + 3 * t[3 * i + 2];
            float lx = fminf(a[0], fminf(b[0], c[0])), hx = fmaxf(a[0], fmaxf(b[0], c[0]));
            float lz = fminf(a[2], fminf(b[2], c[2])), hz = fmaxf(a[2], fmaxf(b[2], c[2]));
            int ix0 = (int)floorf((lx - x0) / cell), ix1 = (int)floorf((hx - x0) / cell);
            int iz0 = (int)floorf((lz - z0) / cell), iz1 = (int)floorf((hz - z0) / cell);
            if (ix0 < 0) ix0 = 0; if (iz0 < 0) iz0 = 0; if (ix1 >= nx) ix1 = nx - 1; if (iz1 >= nz) iz1 = nz - 1;
            for (int x = ix0; x <= ix1; ++x)
                for (int z = iz0; z <= iz1; ++z) {
                    size_t k = (size_t)z * nx + x;
                    if (pass == 0) count[k]++;
                    else g->items[g->start[k] + count[k]++] = i;
                }
        }
        if (pass == 0) {
            for (size_t k = 0; k < (size_t)nx * nz; ++k) { g->start[k] = total; total += count[k]; }
            g->start[(size_t)nx * nz] = total;
            g->items = (uint32_t *)malloc((size_t)(total ? total : 1) * sizeof(uint32_t));
            if (!g->items) { free(g->start); free(count); free(g); return 0; }
            memset(count, 0, (size_t)nx * nz * sizeof(uint32_t));
        }
    }
    free(count);
    g->ylo = (float *)malloc((size_t)nx * nz * sizeof(float));
    g->yhi = (float *)malloc((size_t)nx * nz * sizeof(float));
    g->ytop = -INFINITY;
    if (g->ylo && g->yhi) {
        for (size_t k = 0; k < (size_t)nx * nz; ++k) { g->ylo[k] = INFINITY; g->yhi[k] = -INFINITY; }
        for (i = 0; i < nt; ++i) {
            const float *a = v + 3 * t[3 * i], *b = v + 3 * t[3 * i + 1], *c = v + 3 * t[3 * i + 2];
            float lx = fminf(a[0], fminf(b[0], c[0])), hx = fmaxf(a[0], fmaxf(b[0], c[0]));
            float lz = fminf(a[2], fminf(b[2], c[2])), hz = fmaxf(a[2], fmaxf(b[2], c[2]));
            float ly = fminf(a[1], fminf(b[1], c[1])), hy = fmaxf(a[1], fmaxf(b[1], c[1]));
            int ix0 = (int)floorf((lx - x0) / cell), ix1 = (int)floorf((hx - x0) / cell);
            int iz0 = (int)floorf((lz - z0) / cell), iz1 = (int)floorf((hz - z0) / cell);
            if (ix0 < 0) ix0 = 0; if (iz0 < 0) iz0 = 0; if (ix1 >= nx) ix1 = nx - 1; if (iz1 >= nz) iz1 = nz - 1;
            if (hy > g->ytop) g->ytop = hy;
            for (int x = ix0; x <= ix1; ++x)
                for (int z = iz0; z <= iz1; ++z) {
                    size_t k = (size_t)z * nx + x;
                    if (ly < g->ylo[k]) g->ylo[k] = ly;
                    if (hy > g->yhi[k]) g->yhi[k] = hy;
                }
        }
    } else {
        free(g->ylo); free(g->yhi); g->ylo = g->yhi = 0;
    }
    return g;
}

API void geo_free(void *p)
{
    Grid *g = (Grid *)p;
    if (!g) return;
    free(g->start); free(g->items); free(g->ylo); free(g->yhi); free(g);
}

/* Moller-Trumbore; cull: only faces whose front looks at the ray (counter-clockwise in X-Ray's left-handed space
   is irrelevant here: 1 = skip back faces by the sign of the determinant, as CDB::TestRayTri with bCull). */
static int hit_tri(const Grid *g, uint32_t id, const float *o, const float *d, float tmax, int cull, float *t_out)
{
    const float *a = g->v + 3 * g->t[3 * id], *b = g->v + 3 * g->t[3 * id + 1], *c = g->v + 3 * g->t[3 * id + 2];
    float e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    float p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
    float det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (cull ? det < 1e-12f : fabsf(det) < 1e-12f) return 0;
    float inv = 1.f / det;
    float s[3] = {o[0] - a[0], o[1] - a[1], o[2] - a[2]};
    float u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
    if (u < 0.f || u > 1.f) return 0;
    float q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
    float v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
    if (v < 0.f || u + v > 1.f) return 0;
    float t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    if (t <= 0.f || t >= tmax) return 0;
    *t_out = t;
    return 1;
}

/* n rays: origins o, directions d (need not be unit: t is in units of |d|), limits tmax.
   mode: bit 0 = any hit is enough (shadow rays), bit 1 = cull back faces. ignore: a triangle id to skip or -1.
   out_t: hit distance or -1; out_id: triangle or -1. */
API void geo_cast(const void *p, int n, const float *o, const float *d, const float *tmax, int mode,
                  float *out_t, int32_t *out_id)
{
    const Grid *g = (const Grid *)p;
    int any = mode & 1, cull = (mode >> 1) & 1;
    for (int r = 0; r < n; ++r) {
        const float *O = o + 3 * r, *D = d + 3 * r;
        float best = tmax[r], th;
        int32_t best_id = -1;
        /* 2D DDA over the columns between t = 0 and t = tmax */
        float fx = (O[0] - g->x0) / g->cell, fz = (O[2] - g->z0) / g->cell;
        float dx = D[0] / g->cell, dz = D[2] / g->cell;
        /* clip the ray to the grid box in x-z */
        float t0 = 0.f, t1 = best;
        if (fabsf(dx) < 1e-12f) { if (fx < 0 || fx >= g->nx) goto done; }
        else {
            float a = (0 - fx) / dx, b = (g->nx - fx) / dx;
            if (a > b) { float s = a; a = b; b = s; }
            if (a > t0) t0 = a; if (b < t1) t1 = b;
        }
        if (fabsf(dz) < 1e-12f) { if (fz < 0 || fz >= g->nz) goto done; }
        else {
            float a = (0 - fz) / dz, b = (g->nz - fz) / dz;
            if (a > b) { float s = a; a = b; b = s; }
            if (a > t0) t0 = a; if (b < t1) t1 = b;
        }
        if (t0 > t1) goto done;
        {
            float sx = fx + dx * t0, sz = fz + dz * t0;
            int ix = (int)floorf(sx), iz = (int)floorf(sz);
            if (ix < 0) ix = 0; if (ix >= g->nx) ix = g->nx - 1;
            if (iz < 0) iz = 0; if (iz >= g->nz) iz = g->nz - 1;
            int stx = dx > 0 ? 1 : -1, stz = dz > 0 ? 1 : -1;
            float tdx = fabsf(dx) > 1e-12f ? fabsf(1.f / dx) : INFINITY;
            float tdz = fabsf(dz) > 1e-12f ? fabsf(1.f / dz) : INFINITY;
            float tnx = fabsf(dx) > 1e-12f ? ((dx > 0 ? (ix + 1 - fx) : (ix - fx)) / dx) : INFINITY;
            float tnz = fabsf(dz) > 1e-12f ? ((dz > 0 ? (iz + 1 - fz) : (iz - fz)) / dz) : INFINITY;
            float tcur = t0;
            for (;;) {
                size_t k = (size_t)iz * g->nx + ix;
                float tnext = tnx < tnz ? tnx : tnz;
                float ya = O[1] + D[1] * tcur, yb = O[1] + D[1] * (tnext < best ? tnext : best);
                float ylo = fminf(ya, yb) - 1e-3f, yhi = fmaxf(ya, yb) + 1e-3f;
                if (!g->ylo || (ylo <= g->yhi[k] && yhi >= g->ylo[k])) {
                    for (uint32_t j = g->start[k]; j < g->start[k + 1]; ++j) {
                        uint32_t id = g->items[j];
                        if (hit_tri(g, id, O, D, best, cull, &th)) {
                            best = th; best_id = (int32_t)id;
                            if (any) goto done;
                        }
                    }
                }
                if (best_id < 0 && D[1] > 0 && ylo > g->ytop) break;   /* going up above everything */
                tcur = tnext;
                if (best_id >= 0 && best <= tnext) break;     /* nothing nearer in the next columns */
                if (tnext > t1) break;
                if (tnx < tnz) { ix += stx; tnx += tdx; if (ix < 0 || ix >= g->nx) break; }
                else { iz += stz; tnz += tdz; if (iz < 0 || iz >= g->nz) break; }
            }
        }
    done:
        out_t[r] = best_id >= 0 ? best : -1.f;
        out_id[r] = best_id;
    }
}

/* Triangles of the columns touching the box [lx, lz] - [hx, hz], without repeats -> count (ids in out, up to cap). */
API int geo_box(const void *p, float lx, float lz, float hx, float hz, uint32_t *out, int cap, uint8_t *seen)
{
    const Grid *g = (const Grid *)p;
    int ix0 = (int)floorf((lx - g->x0) / g->cell), ix1 = (int)floorf((hx - g->x0) / g->cell);
    int iz0 = (int)floorf((lz - g->z0) / g->cell), iz1 = (int)floorf((hz - g->z0) / g->cell);
    int n = 0;
    if (ix0 < 0) ix0 = 0; if (iz0 < 0) iz0 = 0; if (ix1 >= g->nx) ix1 = g->nx - 1; if (iz1 >= g->nz) iz1 = g->nz - 1;
    for (int x = ix0; x <= ix1; ++x)
        for (int z = iz0; z <= iz1; ++z) {
            size_t k = (size_t)z * g->nx + x;
            for (uint32_t j = g->start[k]; j < g->start[k + 1]; ++j) {
                uint32_t id = g->items[j];
                if (seen[id]) continue;
                seen[id] = 1;
                if (n < cap) out[n] = id;
                ++n;
            }
        }
    for (int i = 0; i < (n < cap ? n : cap); ++i) seen[out[i]] = 0;
    return n;
}
