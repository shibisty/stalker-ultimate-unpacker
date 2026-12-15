/* LZHUF decoder (LZSS + adaptive Huffman, Okumura 1988) as used by xrCore: N = 4096, F = 60, the tree is rebuilt at
   root frequency 0x4000. A plain C library loaded with ctypes (suu/core/lzhuf.py); no Python API, so any C compiler
   builds it:  gcc -O2 -shared -fPIC -o lzhuf.so lzhuf.c   |   cl /O2 /LD lzhuf.c /Fe:lzhuf.dll
   Returns the number of bytes written. */
#include <stdint.h>
#include <string.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#define N 4096
#define F 60
#define THRESHOLD 2
#define N_CHAR (256 - THRESHOLD + F)
#define T (N_CHAR * 2 - 1)
#define R (T - 1)
#define MAX_FREQ 0x4000

static uint8_t d_code[256], d_len[256];
static int tables_ready = 0;

static void make_tables(void) {
    static const int lens[6][2] = {{3, 1}, {4, 3}, {5, 8}, {6, 12}, {7, 24}, {8, 16}};
    int i = 0, code = 0;
    for (int g = 0; g < 6; g++)
        for (int k = 0; k < lens[g][1]; k++, code++)
            for (int r = 0; r < (1 << (8 - lens[g][0])); r++) { d_code[i] = (uint8_t)code; d_len[i] = (uint8_t)lens[g][0]; i++; }
    tables_ready = 1;
}

typedef struct { const uint8_t *src; int64_t n, ip; uint32_t acc; int cnt; } bits_t;

static inline int next_byte(bits_t *b) { return b->ip < b->n ? b->src[b->ip++] : (b->ip++, 0); }
static inline int get_bit(bits_t *b) {
    if (b->cnt == 0) { b->acc = (uint32_t)next_byte(b); b->cnt = 8; }
    b->cnt--;
    return (b->acc >> b->cnt) & 1;
}
static inline int get_byte(bits_t *b) {
    while (b->cnt < 8) { b->acc = (b->acc << 8) | (uint32_t)next_byte(b); b->cnt += 8; }
    b->cnt -= 8;
    int v = (b->acc >> b->cnt) & 0xFF;
    b->acc &= (1u << b->cnt) - 1;
    return v;
}

EXPORT int64_t lzhuf_decode(const uint8_t *src, int64_t n, uint8_t *out, int64_t size) {
    /* all state is local: the function is reentrant (textures are read from several threads) */
    uint32_t freq[T + 1];
    int prnt[T + N_CHAR], son[T];
    uint8_t text[N];
    if (!tables_ready) make_tables();
    for (int i = 0; i < N_CHAR; i++) { freq[i] = 1; son[i] = i + T; prnt[i + T] = i; }
    for (int i = 0, j = N_CHAR; j <= R; i += 2, j++) { freq[j] = freq[i] + freq[i + 1]; son[j] = i; prnt[i] = prnt[i + 1] = j; }
    freq[T] = 0xFFFF; prnt[R] = 0;
    memset(text, ' ', N);
    bits_t b = {src, n, 0, 0, 0};
    int r = N - F;
    int64_t o = 0;
    while (o < size) {
        int c = son[R];
        while (c < T) c = son[c + get_bit(&b)];
        c -= T;
        /* update */
        if (freq[R] == MAX_FREQ) {
            int j = 0;
            for (int i = 0; i < T; i++) if (son[i] >= T) { freq[j] = (freq[i] + 1) >> 1; son[j] = son[i]; j++; }
            for (int i = 0, jj = N_CHAR; jj < T; i += 2, jj++) {
                uint32_t f = freq[jj] = freq[i] + freq[i + 1];
                int k = jj - 1;
                while (f < freq[k]) k--;
                k++;
                memmove(&freq[k + 1], &freq[k], (size_t)(jj - k) * sizeof(freq[0])); freq[k] = f;
                memmove(&son[k + 1], &son[k], (size_t)(jj - k) * sizeof(son[0])); son[k] = i;
            }
            for (int i = 0; i < T; i++) { int k = son[i]; if (k >= T) prnt[k] = i; else prnt[k] = prnt[k + 1] = i; }
        }
        int q = prnt[c + T];
        do {
            uint32_t k = ++freq[q];
            int l = q + 1;
            if (k > freq[l]) {
                while (k > freq[++l]);
                l--;
                freq[q] = freq[l]; freq[l] = k;
                int i = son[q];
                prnt[i] = l; if (i < T) prnt[i + 1] = l;
                int j = son[l];
                son[l] = i;
                prnt[j] = q; if (j < T) prnt[j + 1] = q;
                son[q] = j;
                q = l;
            }
        } while ((q = prnt[q]) != 0);
        if (c < 256) {
            out[o++] = (uint8_t)c; text[r] = (uint8_t)c; r = (r + 1) & (N - 1);
        } else {
            int i = get_byte(&b);
            int hi = d_code[i] << 6, j = d_len[i] - 2;
            while (j--) i = (i << 1) + get_bit(&b);
            int p = (r - (hi | (i & 0x3F)) - 1) & (N - 1);
            int len = c - 255 + THRESHOLD;
            for (int k = 0; k < len && o < size; k++) {
                uint8_t v = text[(p + k) & (N - 1)];
                out[o++] = v; text[r] = v; r = (r + 1) & (N - 1);
            }
        }
    }
    return o;
}
