#define _POSIX_C_SOURCE 200112L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define QK_VERSION 9
#define PAR_MIN_NORM_ELEMS ((int64_t)8 << 20)
#define PAR_MIN_GRAM_MACS ((int64_t)64 << 20)

int qk_version(void) { return QK_VERSION; }
int qk_max_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void qk_set_threads(int t)
{
#ifdef _OPENMP
    if (t > 0) omp_set_num_threads(t);
#else
    (void)t;
#endif
}

#define DEF_ROW_SQ(NAME, T)                                                                        \
    static inline T NAME(const T *r, int64_t n)                                                    \
    {                                                                                              \
        T s = 0;                                                                                   \
        _Pragma("omp simd reduction(+ : s)")                                                       \
        for (int64_t j = 0; j < n; j++) s += r[j] * r[j];                                          \
        return s;                                                                                  \
    }

DEF_ROW_SQ(qk_row_sq_f32, float)
DEF_ROW_SQ(qk_row_sq_f64, double)

#define NORM_CHUNK_ELEMS ((int64_t)1 << 19)
static inline int64_t qk_chunk_rows(int64_t n)
{
    const int64_t r = NORM_CHUNK_ELEMS / n;
    return r < 256 ? 256 : (r > 65536 ? 65536 : r);
}

#define DEF_NORMS(NAME, T, ROW_SQ)                                                                 \
    void NAME(const T *a, int64_t m, int64_t n, int64_t lda, double *out)                          \
    {                                                                                              \
        if (m < 1 || n < 1) return;                                                                \
        const int64_t rows = qk_chunk_rows(n), nch = (m + rows - 1) / rows;                        \
        _Pragma("omp parallel for schedule(dynamic, 1) if (m * n >= PAR_MIN_NORM_ELEMS)")          \
        for (int64_t c = 0; c < nch; c++) {                                                        \
            const int64_t i0 = c * rows, i1 = (i0 + rows < m) ? i0 + rows : m;                     \
            for (int64_t i = i0; i < i1; i++) out[i] = (double)ROW_SQ(a + i * lda, n);             \
        }                                                                                          \
    }

DEF_NORMS(qk_row_norms_f32, float, qk_row_sq_f32)
DEF_NORMS(qk_row_norms_f64, double, qk_row_sq_f64)

static inline void qk_cumsum_run(const double *x, int64_t i0, int64_t i1, double *acc, double *out)
{
    if (i0 == 0) {
        *acc = out[0] = x[0];
        i0 = 1;
    }
    double s = *acc;
    for (int64_t i = i0; i < i1; i++) {
        s += x[i];
        out[i] = s;
    }
    *acc = s;
}

void qk_cumsum_f64(const double *x, int64_t m, double *out)
{
    double acc;
    if (m >= 1) qk_cumsum_run(x, 0, m, &acc, out);
}

typedef struct {
    const double *norms;
    double *cdf;
    int64_t m, rows, nch;
    int64_t next;
    double acc;
    volatile unsigned char *done;
#ifdef _OPENMP
    omp_lock_t lock;
#endif
} CumState;

static volatile int qk_cum_test = 0;
void qk_cum_set_test(int flags) { qk_cum_test = flags; }
static void qk_cum_advance(CumState *s)
{
    while (s->next < s->nch) {
        _Pragma("omp flush")
        if (!s->done[s->next]) break;
        _Pragma("omp flush")
        const int64_t i0 = s->next * s->rows;
        const int64_t i1 = (i0 + s->rows < s->m) ? i0 + s->rows : s->m;
        qk_cumsum_run(s->norms, i0, i1, &s->acc, s->cdf);
        if (qk_cum_test & 2)
            for (volatile int64_t w = 0; w < 100000; w++) {
            }
        s->next++;
    }
}

#ifdef _OPENMP
#define QK_LOCK_INIT(s) omp_init_lock(&(s)->lock);
#define QK_LOCK_DESTROY(s) omp_destroy_lock(&(s)->lock);
#define QK_TRY_ADVANCE(s)                                       \
    if (!(qk_cum_test & 1) && omp_test_lock(&(s)->lock)) {      \
        qk_cum_advance(s);                                      \
        omp_unset_lock(&(s)->lock);                             \
    }
#else
#define QK_LOCK_INIT(s)
#define QK_LOCK_DESTROY(s)
#define QK_TRY_ADVANCE(s) \
    if (!(qk_cum_test & 1)) qk_cum_advance(s);
#endif
#define DEF_NORMS_CUM(NAME, T, ROW_SQ)                                                                           \
    int NAME(const T *a, int64_t m, int64_t n, int64_t lda, double *norms, double *cdf)                          \
    {                                                                                                            \
        if (m < 1 || n < 1) return -3;                                                                           \
        CumState s;                                                                                              \
        s.norms = norms;                                                                                         \
        s.cdf = cdf;                                                                                             \
        s.m = m;                                                                                                 \
        s.rows = qk_chunk_rows(n);                                                                               \
        s.nch = (m + s.rows - 1) / s.rows;                                                                       \
        s.next = 0;                                                                                              \
        s.acc = 0.0;                                                                                             \
        s.done = (volatile unsigned char *)calloc((size_t)s.nch, 1);                                             \
        if (!s.done) return -1;                                                                                  \
        QK_LOCK_INIT(&s)                                                                                         \
        _Pragma("omp parallel if (m * n >= PAR_MIN_NORM_ELEMS)")                                                 \
        {                                                                                                        \
            _Pragma("omp for schedule(dynamic, 1) nowait")                                                       \
            for (int64_t c = 0; c < s.nch; c++) {                                                                \
                const int64_t i0 = c * s.rows, i1 = (i0 + s.rows < m) ? i0 + s.rows : m;                         \
                for (int64_t i = i0; i < i1; i++) norms[i] = (double)ROW_SQ(a + i * lda, n);                     \
                _Pragma("omp flush")                                                                             \
                s.done[c] = 1;                                                                                   \
                _Pragma("omp flush")                                                                             \
                QK_TRY_ADVANCE(&s)                                                                               \
            }                                                                                                    \
        }                                                                                                        \
        qk_cum_advance(&s); \
        QK_LOCK_DESTROY(&s)                                                                                      \
        free((void *)s.done);                                                                                    \
        return 0;                                                                                                \
    }
DEF_NORMS_CUM(qk_row_norms_cumsum_f32, float, qk_row_sq_f32)
DEF_NORMS_CUM(qk_row_norms_cumsum_f64, double, qk_row_sq_f64)
#define DEF_GATHER(NAME, T)                                                                        \
    int NAME(const T *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r,         \
             const double *scale, double *out)                                                     \
    {                                                                                              \
        int bad = 0;                                                                               \
        for (int64_t i = 0; i < r; i++) {                                                          \
            int64_t k = idx[i];                                                                    \
            if (k < 0 || k >= m) {                                                                 \
                bad = 1;                                                                           \
                continue;                                                                          \
            }                                                                                      \
            const T *src = a + k * lda;                                                            \
            double *dst = out + i * n;                                                             \
            if (scale) {                                                                           \
                double sc = scale[i];                                                              \
                _Pragma("omp simd")                                                                \
                for (int64_t j = 0; j < n; j++) dst[j] = (double)src[j] * sc;                      \
            } else {                                                                               \
                _Pragma("omp simd")                                                                \
                for (int64_t j = 0; j < n; j++) dst[j] = (double)src[j];                           \
            }                                                                                      \
        }                                                                                          \
        return bad ? -1 : 0;                                                                       \
    }
DEF_GATHER(qk_gather_f32, float)
DEF_GATHER(qk_gather_f64, double)
#define CHUNK 512
static inline int64_t pad16(int64_t n) { return (n + 15) & ~(int64_t)15; }
static void *qk_alloc(size_t bytes)
{
    void *p = NULL;
    return posix_memalign(&p, 64, bytes ? bytes : 64) == 0 ? p : NULL;
}

static void gram_chunk(const float *buf, const float *bb, int64_t rows, int64_t n, int64_t ld, float *g, float *c)
{
    int64_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float *a0 = buf + r * ld, *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
        for (int64_t i = 0; i < n; i++) {
            const float x0 = a0[i], x1 = a1[i], x2 = a2[i], x3 = a3[i];
            float *gi = g + i * ld;
            const int64_t jm = (i | 15) + 1;
            _Pragma("omp simd")
            for (int64_t j = 0; j < jm; j++) gi[j] += x0 * a0[j] + x1 * a1[j] + x2 * a2[j] + x3 * a3[j];
        }
        const float y0 = bb[r], y1 = bb[r + 1], y2 = bb[r + 2], y3 = bb[r + 3];
        _Pragma("omp simd")
        for (int64_t j = 0; j < ld; j++) c[j] += y0 * a0[j] + y1 * a1[j] + y2 * a2[j] + y3 * a3[j];
    }
    for (; r < rows; r++) {
        const float *a0 = buf + r * ld;
        for (int64_t i = 0; i < n; i++) {
            const float x0 = a0[i];
            float *gi = g + i * ld;
            const int64_t jm = (i | 15) + 1;
            _Pragma("omp simd")
            for (int64_t j = 0; j < jm; j++) gi[j] += x0 * a0[j];
        }
        const float y0 = bb[r];
        _Pragma("omp simd")
        for (int64_t j = 0; j < ld; j++) c[j] += y0 * a0[j];
    }
}

#define DEF_GRAM(NAME, BT)                                                                                       \
    int NAME(const float *a, int64_t m, int64_t n, int64_t lda, const BT *b, int64_t sb, double *g_out,         \
             double *c_out)                                                                                      \
    {                                                                                                            \
        const int64_t ld = pad16(n);                                                                             \
        int fail = 0;                                                                                            \
        memset(g_out, 0, (size_t)(n * n) * sizeof(double));                                                      \
        memset(c_out, 0, (size_t)n * sizeof(double));                                                            \
        _Pragma("omp parallel if (m * n * n >= PAR_MIN_GRAM_MACS)")                                              \
        {                                                                                                        \
            float *buf = qk_alloc((size_t)(CHUNK * ld) * sizeof(float));                                \
            float *g = qk_alloc((size_t)(n * ld) * sizeof(float));                                      \
            float *c = qk_alloc((size_t)ld * sizeof(float));                                            \
            float *bb = qk_alloc((size_t)CHUNK * sizeof(float));                                        \
            double *gd = calloc((size_t)(n * ld), sizeof(double));                                               \
            double *cd = calloc((size_t)ld, sizeof(double));                                                     \
            if (!buf || !g || !c || !bb || !gd || !cd) {                                                         \
                _Pragma("omp atomic write")                                                                      \
                fail = 1;                                                                                        \
            } else {                                                                                             \
                const int64_t nchunks = (m + CHUNK - 1) / CHUNK;                                                 \
                _Pragma("omp for schedule(static)")                                                              \
                for (int64_t ch = 0; ch < nchunks; ch++) {                                                       \
                    const int64_t lo = ch * CHUNK;                                                               \
                    const int64_t rows = (m - lo < CHUNK) ? (m - lo) : CHUNK;                                    \
                    for (int64_t r = 0; r < rows; r++) {                                                         \
                        const float *src = a + (lo + r) * lda;                                                   \
                        float *dst = buf + r * ld;                                                               \
                        memcpy(dst, src, (size_t)n * sizeof(float));                                             \
                        for (int64_t j = n; j < ld; j++) dst[j] = 0.0f;                                          \
                        bb[r] = (float)b[(lo + r) * sb];                                                         \
                    }                                                                                            \
                    memset(g, 0, (size_t)(n * ld) * sizeof(float));                                              \
                    memset(c, 0, (size_t)ld * sizeof(float));                                                    \
                    gram_chunk(buf, bb, rows, n, ld, g, c);                                                      \
                    for (int64_t i = 0; i < n; i++)                                                              \
                        for (int64_t j = 0; j <= i; j++) gd[i * ld + j] += (double)g[i * ld + j];                \
                    for (int64_t j = 0; j < n; j++) cd[j] += (double)c[j];                                       \
                }                                                                                                \
                _Pragma("omp critical(qk_gram_reduce)")                                                          \
                {                                                                                                \
                    for (int64_t i = 0; i < n; i++)                                                              \
                        for (int64_t j = 0; j <= i; j++) g_out[i * n + j] += gd[i * ld + j];                     \
                    for (int64_t j = 0; j < n; j++) c_out[j] += cd[j];                                           \
                }                                                                                                \
            }                                                                                                    \
            free(buf); free(g); free(c); free(bb); free(gd); free(cd);                                           \
        }                                                                                                        \
        if (fail) return -1;                                                                                     \
        for (int64_t i = 0; i < n; i++)                                                                          \
            for (int64_t j = i + 1; j < n; j++) g_out[i * n + j] = g_out[j * n + i];                             \
        return 0;                                                                                                \
    }

DEF_GRAM(qk_gram_atb_f32_f32, float)
DEF_GRAM(qk_gram_atb_f32_f64, double)

#ifndef QK_QUERY_PAR
#define QK_QUERY_PAR 0
#endif
#define PAR_MIN_QUERY_MACS ((int64_t)1 << 20)
#ifndef PAR_MIN_LOOKUPS
#define PAR_MIN_LOOKUPS 4096
#endif
#ifndef PAR_MIN_DRAW_WARM
#define PAR_MIN_DRAW_WARM 250
#endif
#ifndef PAR_MIN_WEIGHTS
#define PAR_MIN_WEIGHTS 4096
#endif
#ifndef PAR_MIN_TARGETS
#define PAR_MIN_TARGETS 16384
#endif
#define MAX_GRP 16
#define PAGE 256
#define TILE 8
#define PF_AHEAD 8

static inline int64_t pad8(int64_t n) { return (n + 7) & ~(int64_t)7; }
static inline void prefetch_row(const void *p, size_t bytes)
{
#if defined(__GNUC__) || defined(__clang__)
    for (size_t o = 0; o < bytes; o += 64) __builtin_prefetch((const char *)p + o, 0, 1);
#else
    (void)p;
    (void)bytes;
#endif
}

#if (defined(__GNUC__) || defined(__clang__)) && !defined(QK_NO_VECTOR_EXT)
typedef double v8d __attribute__((vector_size(64), aligned(8), may_alias));
#ifndef MR
#ifdef __AVX512F__
#define MR 8
#else
#define MR 4
#endif
#endif
static inline void tile8(const double *b, int64_t sb, int64_t sq, const double *v, int64_t sv, int64_t len,
                         double *c, int64_t ldc)
{
    for (int q0 = 0; q0 < TILE; q0 += MR) {
        v8d acc[MR];
        for (int q = 0; q < MR; q++) acc[q] = (v8d){0, 0, 0, 0, 0, 0, 0, 0};
        const double *bq = b + (int64_t)q0 * sq;
        for (int64_t t = 0; t < len; t++) {
            const v8d vv = *(const v8d *)(v + t * sv);
            const double *bt = bq + t * sb;
            for (int q = 0; q < MR; q++) acc[q] += bt[q * sq] * vv;
        }
        for (int q = 0; q < MR; q++) {
            double tmp[TILE];
            memcpy(tmp, &acc[q], sizeof tmp);
            double *cq = c + (int64_t)(q0 + q) * ldc;
            for (int j = 0; j < TILE; j++) cq[j] += tmp[j];
        }
    }
}
#else
static inline void tile8(const double *b, int64_t sb, int64_t sq, const double *v, int64_t sv, int64_t len,
                         double *c, int64_t ldc)
{
    double acc[TILE][TILE];
    for (int q = 0; q < TILE; q++)
        for (int j = 0; j < TILE; j++) acc[q][j] = 0.0;
    for (int64_t t = 0; t < len; t++) {
        const double *bt = b + t * sb, *vt = v + t * sv;
        for (int q = 0; q < TILE; q++) {
            const double x = bt[q * sq];
            for (int j = 0; j < TILE; j++) acc[q][j] += x * vt[j];
        }
    }
    for (int q = 0; q < TILE; q++)
        for (int j = 0; j < TILE; j++) c[q * ldc + j] += acc[q][j];
}
#endif

static void gram_tiles(const double *buf, int64_t cnt, int64_t ld, double *g)
{
    const int64_t nb = ld / TILE;
    for (int64_t ib = 0; ib < nb; ib++)
        for (int64_t jb = 0; jb <= ib; jb++)
            tile8(buf + ib * TILE, ld, 1, buf + jb * TILE, ld, cnt, g + ib * TILE * ld + jb * TILE, ld);
}

static void project_tiles(const double *x, int64_t rows8, int64_t ldx, int64_t n, const double *v, int64_t kp, double *z)
{
    memset(z, 0, (size_t)(rows8 * kp) * sizeof(double));
    for (int64_t rb = 0; rb < rows8 / TILE; rb++)
        for (int64_t cb = 0; cb < kp / TILE; cb++)
            tile8(x + rb * TILE * ldx, 1, ldx, v + cb * TILE, kp, n, z + rb * TILE * kp + cb * TILE, kp);
}

static int check_rows(int64_t m, const int64_t *idx, int64_t r)
{
    for (int64_t i = 0; i < r; i++)
        if (idx[i] < 0 || idx[i] >= m) return -1;
    return 0;
}

#define FILL_ROW(dst, src, n, ld, scale)                                                                   \
    do {                                                                                                   \
        _Pragma("omp simd")                                                                                \
        for (int64_t t_ = 0; t_ < (n); t_++) (dst)[t_] = (double)(src)[t_] * (scale);                      \
        for (int64_t t_ = (n); t_ < (ld); t_++) (dst)[t_] = 0.0;                                           \
    } while (0)

static void mirror_lower(double *out, int64_t n, const double *parts, int64_t ld, int ngrp)
{
    for (int j = 0; j < ngrp; j++) {
        const double *gj = parts + (int64_t)j * ld * ld;
        double *o = out + (int64_t)j * n * n;
        for (int64_t i = 0; i < n; i++)
            for (int64_t t = 0; t <= i; t++) o[i * n + t] = o[t * n + i] = gj[i * ld + t];
    }
}

#define SUM_PARTIALS(parts, nu, len)                                                                       \
    _Pragma("omp for schedule(static)")                                                                    \
    for (int64_t e = 0; e < (len); e++) {                                                                  \
        double s = (parts)[e];                                                                             \
        for (int u = 1; u < (nu); u++) s += (parts)[(int64_t)u * (len) + e];                               \
        (parts)[e] = s;                                                                                    \
    }

static int64_t qk_par_min_macs = PAR_MIN_QUERY_MACS;
static int qk_par_force = 0;
static int64_t qk_par_regions = 0;
static int qk_par_last_slots = 0;
static int qk_par_last_team = 0;

int qk_query_par_last_slots(void)
{
    return __atomic_load_n(&qk_par_last_slots, __ATOMIC_RELAXED);
}

int64_t qk_query_par_regions(void)
{
    int64_t v;
    _Pragma("omp atomic read")
    v = qk_par_regions;
    return v;
}

void qk_query_par_test(int64_t min_macs, int force_nt)
{
    qk_par_min_macs = min_macs > 0 ? min_macs : PAR_MIN_QUERY_MACS;
    qk_par_force = force_nt > 0 ? force_nt : 0;
    __atomic_store_n(&qk_par_last_team, 0, __ATOMIC_RELAXED);
}

#ifndef QK_WARM_NS
#define QK_WARM_NS 2000000
#endif
static int qk_par_warm_mode = 0;
#if defined(_OPENMP) && QK_QUERY_PAR
static int64_t qk_par_last_ns = 0;

static int64_t par_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

void qk_par_mark(void)
{
    const int64_t t = par_now_ns();
    __atomic_store_n(&qk_par_last_ns, t, __ATOMIC_RELAXED);
}

int qk_par_warm(void)
{
    if (qk_par_warm_mode) return qk_par_warm_mode > 0;
    static int passive = -1;
    if (passive < 0) {
        const char *e = getenv("OMP_WAIT_POLICY");
        passive = (e && (e[0] == 'p' || e[0] == 'P')) ? 1 : 0;
    }
    if (passive) return 0;
    const int64_t last = __atomic_load_n(&qk_par_last_ns, __ATOMIC_RELAXED);
    return last > 0 && par_now_ns() - last < QK_WARM_NS;
}
#else
void qk_par_mark(void) {}
int qk_par_warm(void) { return 0; }
#endif

void qk_par_warm_test(int mode) { qk_par_warm_mode = mode > 0 ? 1 : mode < 0 ? -1 : 0; }

static int par_threads(int64_t work, int64_t min_work, int64_t units)
{
#if defined(_OPENMP) && QK_QUERY_PAR
    if (omp_in_parallel()) return 1;
    int64_t nt = qk_par_force > 0 ? qk_par_force : work / (min_work > 0 ? min_work : 1);
    const int64_t mt = omp_get_max_threads();
    if (qk_par_force <= 0 && nt > mt) nt = mt;
    if (nt > units) nt = units;
    if (nt > 1) {
        _Pragma("omp atomic")
        qk_par_regions++;
        __atomic_store_n(&qk_par_last_slots, (int)nt, __ATOMIC_RELAXED);
    }
    return nt < 1 ? 1 : (int)nt;
#else
    (void)work;
    (void)min_work;
    (void)units;
    return 1;
#endif
}

static int query_threads(int64_t macs, int64_t units) { return par_threads(macs, qk_par_min_macs, units); }

#ifndef QK_TEAM_FIXED
#define QK_TEAM_FIXED 1
#endif
int qk_team_width(int nt)
{
#if defined(_OPENMP) && QK_QUERY_PAR && QK_TEAM_FIXED
    if (nt > 1 && !omp_in_parallel()) {
        const int mt = omp_get_max_threads();
        if (mt > nt) return mt;
    }
#endif
    return nt;
}
int qk_query_par_last_team(void) { return __atomic_load_n(&qk_par_last_team, __ATOMIC_RELAXED); }
void qk_team_note(void)
{
#if defined(_OPENMP)
    if (omp_get_thread_num() == 0) __atomic_store_n(&qk_par_last_team, omp_get_num_threads(), __ATOMIC_RELAXED);
#endif
}

#if defined(_OPENMP) && QK_QUERY_PAR
#define qk_tid() omp_get_thread_num()
#else
#define qk_tid() 0
#endif

#ifndef QK_CHUNKS
#define QK_CHUNKS 16
#endif
#ifndef QK_CHUNK_BYTES
#define QK_CHUNK_BYTES (16 << 20)
#endif
#ifndef QK_MIN_CHUNK_PAGES
#define QK_MIN_CHUNK_PAGES 4
#endif

#ifndef QK_GRAM_CHUNK_BYTES
#define QK_GRAM_CHUNK_BYTES (48 << 10)
#endif
int qk_gram_is_chunked(int64_t n, int ngrp)
{
    if (n < 1 || ngrp < 1) return 0;
    const int64_t ld = pad8(n);
    return (int64_t)ngrp * ld * ld * (int64_t)sizeof(double) <= QK_GRAM_CHUNK_BYTES;
}
int qk_sum_chunks(int64_t npages, int64_t partial_doubles)
{
    int64_t c = npages / QK_MIN_CHUNK_PAGES < QK_CHUNKS ? npages / QK_MIN_CHUNK_PAGES : QK_CHUNKS;
    while (c > 1 && c * partial_doubles * (int64_t)sizeof(double) > QK_CHUNK_BYTES) c--;
    return c < 1 ? 1 : (int)c;
}

static void (*qk_chunk_probe)(int chunk, int tid) = NULL;
void qk_chunk_probe_set(void (*probe)(int chunk, int tid)) { qk_chunk_probe = probe; }
#define CHUNK_PROBE(c, tid)                                                                                            \
    do {                                                                                                               \
        if (qk_chunk_probe) qk_chunk_probe((int)(c), (tid));                                                           \
    } while (0)


static int draw_threads(int64_t elements, int64_t min_cold, int64_t min_warm, int64_t units)
{
    int64_t mn = (qk_par_warm() ? min_warm : min_cold) * qk_par_min_macs / PAR_MIN_QUERY_MACS;
    if (mn < 1) mn = 1;
    return par_threads(elements, mn, units);
}

#define DEF_GROUP_GRAMS_PAGES(NAME, T)                                                                     \
    static void NAME(const T *a, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *w,    \
                     const uint8_t *grp, int ngrp, int64_t ld, int64_t pg0, int64_t pg1, double *buf,      \
                     double *g)                                                                            \
    {                                                                                                      \
        for (int64_t pg = pg0; pg < pg1; pg++) {                                                           \
            const int64_t lo = pg * PAGE, hi = (lo + PAGE < r) ? lo + PAGE : r;                            \
            for (int64_t i = lo; i < hi && i + PF_AHEAD < r; i++)                                          \
                prefetch_row(a + idx[i + PF_AHEAD] * lda, (size_t)n * sizeof(T));                          \
            for (int j = 0; j < ngrp; j++) {                                                               \
                int64_t cnt = 0;                                                                           \
                for (int64_t i = lo; i < hi; i++) {                                                        \
                    if (grp[i] != j) continue;                                                             \
                    const T *src = a + idx[i] * lda;                                                       \
                    double *dst = buf + cnt * ld;                                                          \
                    const double wi = w[i];                                                                \
                    FILL_ROW(dst, src, n, ld, wi);                                                         \
                    cnt++;                                                                                 \
                }                                                                                          \
                gram_tiles(buf, cnt, ld, g + (int64_t)j * ld * ld);                                        \
            }                                                                                              \
        }                                                                                                  \
    }

DEF_GROUP_GRAMS_PAGES(gram_pages_f32, float)
DEF_GROUP_GRAMS_PAGES(gram_pages_f64, double)

#define DEF_GROUP_GRAMS_SLOTS(NAME, T, PAGES)                                                              \
    static int NAME(const T *a, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *w,    \
                    const uint8_t *grp, int ngrp, double *out)                                             \
    {                                                                                                      \
        const int64_t ld = pad8(n), gsz = (int64_t)ngrp * ld * ld;                                         \
        const int64_t npages = (r + PAGE - 1) / PAGE;                                                      \
        const int nt = query_threads(r * ld * ld / 2, npages);                                             \
        double *bufs = qk_alloc((size_t)nt * (size_t)(PAGE * ld) * sizeof(double));                        \
        double *parts = qk_alloc((size_t)nt * (size_t)gsz * sizeof(double));                               \
        if (!bufs || !parts) {                                                                             \
            free(bufs);                                                                                    \
            free(parts);                                                                                   \
            return -4;                                                                                     \
        }                                                                                                  \
        _Pragma("omp parallel num_threads(qk_team_width(nt)) if (nt > 1)")                                 \
        {                                                                                                  \
            qk_team_note();                                                                                \
            _Pragma("omp for schedule(static, 1)")                                                         \
            for (int sl = 0; sl < nt; sl++) {                                                              \
                double *g = parts + (int64_t)sl * gsz;                                                     \
                memset(g, 0, (size_t)gsz * sizeof(double));                                                \
                PAGES(a, n, lda, idx, r, w, grp, ngrp, ld, npages * sl / nt, npages * (sl + 1) / nt,      \
                      bufs + (int64_t)sl * PAGE * ld, g);                                                  \
            }                                                                                              \
            if (nt > 1) { \
                SUM_PARTIALS(parts, nt, gsz)                                                               \
            }                                                                                              \
        }                                                                                                  \
        if (nt > 1) qk_par_mark();                                                                         \
        mirror_lower(out, n, parts, ld, ngrp);                                                             \
        free(bufs);                                                                                        \
        free(parts);                                                                                       \
        return 0;                                                                                          \
    }

DEF_GROUP_GRAMS_SLOTS(gram_slots_f32, float, gram_pages_f32)
DEF_GROUP_GRAMS_SLOTS(gram_slots_f64, double, gram_pages_f64)

#define DEF_GROUP_GRAMS_CHUNKS(NAME, T, PAGES)                                                             \
    static int NAME(const T *a, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *w,    \
                    const uint8_t *grp, int ngrp, double *out)                                             \
    {                                                                                                      \
        const int64_t ld = pad8(n), gsz = (int64_t)ngrp * ld * ld;                                         \
        const int64_t npages = (r + PAGE - 1) / PAGE;                                                      \
        const int nt = query_threads(r * ld * ld / 2, npages);                                             \
        const int nw = qk_team_width(nt); \
        const int nc = qk_sum_chunks(npages, gsz); \
        double *bufs = qk_alloc((size_t)nw * (size_t)(PAGE * ld) * sizeof(double));                        \
        double *parts = qk_alloc((size_t)nc * (size_t)gsz * sizeof(double));                               \
        if (!bufs || !parts) {                                                                             \
            free(bufs);                                                                                    \
            free(parts);                                                                                   \
            return -4;                                                                                     \
        }                                                                                                  \
        _Pragma("omp parallel num_threads(nw) if (nt > 1)")                                                \
        {                                                                                                  \
            qk_team_note();                                                                                \
            const int tid = qk_tid();                                                                      \
            _Pragma("omp for schedule(dynamic, 1)")                                                        \
            for (int c = 0; c < nc; c++) {                                                                 \
                CHUNK_PROBE(c, tid);                                                                       \
                double *g = parts + (int64_t)c * gsz;                                                      \
                memset(g, 0, (size_t)gsz * sizeof(double));                                                \
                PAGES(a, n, lda, idx, r, w, grp, ngrp, ld, npages * c / nc, npages * (c + 1) / nc,        \
                      bufs + (int64_t)tid * PAGE * ld, g);                                                 \
            }                                                                                              \
            SUM_PARTIALS(parts, nc, gsz)                                                                   \
        }                                                                                                  \
        if (nt > 1) qk_par_mark();                                                                         \
        mirror_lower(out, n, parts, ld, ngrp);                                                             \
        free(bufs);                                                                                        \
        free(parts);                                                                                       \
        return 0;                                                                                          \
    }

DEF_GROUP_GRAMS_CHUNKS(gram_chunks_f32, float, gram_pages_f32)
DEF_GROUP_GRAMS_CHUNKS(gram_chunks_f64, double, gram_pages_f64)

#define DEF_GROUP_GRAMS(NAME, T, SLOTS, CHUNKS)                                                            \
    int NAME(const T *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r,                 \
             const double *w, const uint8_t *grp, int ngrp, double *out)                                   \
    {                                                                                                      \
        if (ngrp < 1 || ngrp > MAX_GRP || n < 1) return -3;                                                \
        int rc = check_rows(m, idx, r);                                                                    \
        if (rc) return rc;                                                                                 \
        for (int64_t i = 0; i < r; i++)                                                                    \
            if (grp[i] >= ngrp) return -2;                                                                 \
        return qk_gram_is_chunked(n, ngrp) ? CHUNKS(a, n, lda, idx, r, w, grp, ngrp, out)                  \
                                           : SLOTS(a, n, lda, idx, r, w, grp, ngrp, out);                  \
    }

DEF_GROUP_GRAMS(qk_group_grams_f32, float, gram_slots_f32, gram_chunks_f32)
DEF_GROUP_GRAMS(qk_group_grams_f64, double, gram_slots_f64, gram_chunks_f64)

#define DEF_PROJECT(NAME, T)                                                                               \
    int NAME(const T *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r,                 \
             const double *w, const double *bw, const uint8_t *grp, int nshare, const double *v,           \
             int64_t k, int64_t kp, double *ztz, double *ztb)                                               \
    {                                                                                                      \
        if (nshare < 0 || nshare > MAX_GRP || n < 1 || k < 1 || kp < k || kp < 8 || (kp & 7)) return -3;   \
        int rc = check_rows(m, idx, r);                                                                    \
        if (rc) return rc;                                                                                 \
        for (int64_t i = 0; i < r; i++)                                                                    \
            if (grp[i] >= MAX_GRP) return -2;                                                              \
        const int ns = 1 + nshare;                                                                         \
        const int64_t ldx = pad8(n);                                                                       \
        const int64_t npages = (r + PAGE - 1) / PAGE;                                                      \
        const int64_t asz = (int64_t)ns * kp * kp, psz = asz + (int64_t)ns * kp; \
        const int nt = query_threads(r * (int64_t)ns * ldx * kp / 2, npages);                              \
        const int nw = qk_team_width(nt); \
        const int nc = qk_sum_chunks(npages, psz); \
        const int64_t xsz = (PAGE + TILE) * ldx, zsz = (PAGE + TILE) * kp;                                 \
        double *xbuf = qk_alloc((size_t)nw * (size_t)xsz * sizeof(double));                                \
        double *zbuf = qk_alloc((size_t)nw * (size_t)zsz * sizeof(double));                                \
        double *wb = qk_alloc((size_t)nw * (size_t)(2 * PAGE) * sizeof(double));                           \
        double *cbuf = qk_alloc((size_t)nw * (size_t)xsz * sizeof(double));                                \
        double *parts = qk_alloc((size_t)nc * (size_t)psz * sizeof(double));                               \
        if (!xbuf || !zbuf || !wb || !cbuf || !parts) {                                                    \
            free(xbuf); free(zbuf); free(wb); free(cbuf); free(parts);                                     \
            return -4;                                                                                     \
        }                                                                                                  \
        _Pragma("omp parallel num_threads(nw) if (nt > 1)")                                                \
        {                                                                                                  \
            qk_team_note();                                                                                \
            const int tid = qk_tid();                                                                      \
            _Pragma("omp for schedule(dynamic, 1)")                                                        \
            for (int ch = 0; ch < nc; ch++) {                                                              \
                CHUNK_PROBE(ch, tid);                                                                      \
                double *xb = xbuf + (int64_t)tid * xsz, *zb_ = zbuf + (int64_t)tid * zsz;                  \
                double *cb = cbuf + (int64_t)tid * xsz;                                                    \
                double *wg = wb + (int64_t)tid * 2 * PAGE, *yg = wg + PAGE; \
                double *acc = parts + (int64_t)ch * psz, *zsum = acc + asz;                                \
                memset(acc, 0, (size_t)psz * sizeof(double));                                              \
                for (int64_t pg = npages * ch / nc; pg < npages * (ch + 1) / nc; pg++) {                   \
                    const int64_t lo = pg * PAGE, hi = (lo + PAGE < r) ? lo + PAGE : r;                    \
                    const int64_t cnt = hi - lo;                                                           \
                    for (int64_t i = lo; i < hi && i + PF_AHEAD < r; i++)                                  \
                        prefetch_row(a + idx[i + PF_AHEAD] * lda, (size_t)n * sizeof(T));                  \
                    for (int64_t i = 0; i < cnt; i++) {                                                    \
                        const T *src = a + idx[lo + i] * lda;                                              \
                        double *dst = xb + i * ldx;                                                        \
                        FILL_ROW(dst, src, n, ldx, 1.0);                                                   \
                    }                                                                                      \
                    for (int pass = 0; pass < ns; pass++) {                                                \
                        int64_t c = cnt;                                                                   \
                        double *xr = xb;                                                                   \
                        const double *wp = w + lo, *yp = bw + lo; \
                        if (pass > 0) {                                                                    \
                            c = 0;                                                                         \
                            for (int64_t i = 0; i < cnt; i++) {                                            \
                                if (grp[lo + i] != pass - 1) continue;                                     \
                                memcpy(cb + c * ldx, xb + i * ldx, (size_t)ldx * sizeof(double));          \
                                wg[c] = w[lo + i];                                                         \
                                yg[c] = bw[lo + i];                                                        \
                                c++;                                                                       \
                            }                                                                              \
                            xr = cb;                                                                       \
                            wp = wg;                                                                       \
                            yp = yg;                                                                       \
                        }                                                                                  \
                        if (c == 0) continue;                                                              \
                        const int64_t c8 = pad8(c);                                                        \
                        for (int64_t i = c; i < c8; i++) memset(xr + i * ldx, 0, (size_t)ldx * sizeof(double)); \
                        project_tiles(xr, c8, ldx, n, v + (int64_t)pass * n * kp, kp, zb_);                \
                        double *zs = zsum + (int64_t)pass * kp;                                            \
                        for (int64_t i = 0; i < c; i++) {                                                  \
                            double *zi = zb_ + i * kp;                                                     \
                            const double wi = wp[i], yi = wi * yp[i];                                      \
                            _Pragma("omp simd")                                                            \
                            for (int64_t q = 0; q < kp; q++) { zs[q] += yi * zi[q]; zi[q] *= wi; }         \
                        }                                                                                  \
                        gram_tiles(zb_, c, kp, acc + (int64_t)pass * kp * kp);                             \
                    }                                                                                      \
                }                                                                                          \
            }                                                                                              \
            SUM_PARTIALS(parts, nc, psz)                                                                   \
        }                                                                                                  \
        if (nt > 1) qk_par_mark();                                                                         \
        mirror_lower(ztz, kp, parts, kp, ns);                                                              \
        memcpy(ztb, parts + asz, (size_t)(ns * kp) * sizeof(double));                                      \
        free(xbuf); free(zbuf); free(wb); free(cbuf); free(parts);                                         \
        return 0;                                                                                          \
    }

DEF_PROJECT(qk_project_normal_f32, float)
DEF_PROJECT(qk_project_normal_f64, double)

#define DEF_PREDICT(NAME, T)                                                                               \
    int NAME(const T *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r,                 \
             const double *xt, int nx_, double *out)                                                       \
    {                                                                                                      \
        const int64_t nx = nx_;                                                                            \
        if (nx < 1 || n < 1) return -3;                                                                    \
        int rc = check_rows(m, idx, r);                                                                    \
        if (rc) return rc;                                                                                 \
        const int64_t ldx = pad8(n), nxp = pad8(nx);                                                       \
        const int64_t npages = (r + PAGE - 1) / PAGE;                                                      \
        const int nt = query_threads(r * ldx * nxp, npages);                                               \
        const int nw = qk_team_width(nt); \
        const int64_t xsz = (PAGE + TILE) * ldx, zsz = (PAGE + TILE) * nxp;                                \
        double *v = calloc((size_t)(ldx * nxp), sizeof(double)); \
        double *xbuf = qk_alloc((size_t)nw * (size_t)xsz * sizeof(double));                                \
        double *zbuf = qk_alloc((size_t)nw * (size_t)zsz * sizeof(double));                                \
        if (!v || !xbuf || !zbuf) {                                                                        \
            free(v); free(xbuf); free(zbuf);                                                               \
            return -4;                                                                                     \
        }                                                                                                  \
        for (int64_t j = 0; j < nx; j++)                                                                   \
            for (int64_t t = 0; t < n; t++) v[t * nxp + j] = xt[j * n + t];                                \
        _Pragma("omp parallel num_threads(nw) if (nt > 1)")                                                \
        {                                                                                                  \
            qk_team_note();                                                                                \
            const int tid = qk_tid();                                                                      \
            double *xb = xbuf + (int64_t)tid * xsz, *zb_ = zbuf + (int64_t)tid * zsz;                      \
            _Pragma("omp for schedule(dynamic, 2)")                                                        \
            for (int64_t pg = 0; pg < npages; pg++) {                                                      \
                CHUNK_PROBE(pg, tid);                                                                      \
                const int64_t lo = pg * PAGE, hi = (lo + PAGE < r) ? lo + PAGE : r;                        \
                const int64_t cnt = hi - lo, c8 = pad8(cnt);                                               \
                for (int64_t i = lo; i < hi && i + PF_AHEAD < r; i++)                                      \
                    prefetch_row(a + idx[i + PF_AHEAD] * lda, (size_t)n * sizeof(T));                      \
                for (int64_t i = 0; i < cnt; i++) {                                                        \
                    const T *src = a + idx[lo + i] * lda;                                                  \
                    double *dst = xb + i * ldx;                                                            \
                    FILL_ROW(dst, src, n, ldx, 1.0);                                                       \
                }                                                                                          \
                for (int64_t i = cnt; i < c8; i++) memset(xb + i * ldx, 0, (size_t)ldx * sizeof(double));  \
                project_tiles(xb, c8, ldx, n, v, nxp, zb_);                                                \
                for (int64_t i = 0; i < cnt; i++)                                                          \
                    memcpy(out + (lo + i) * nx, zb_ + i * nxp, (size_t)nx * sizeof(double));               \
            }                                                                                              \
        }                                                                                                  \
        if (nt > 1) qk_par_mark();                                                                         \
        free(v); free(xbuf); free(zbuf);                                                                   \
        return 0;                                                                                          \
    }

DEF_PREDICT(qk_predict_f32, float)
DEF_PREDICT(qk_predict_f64, double)

#define LANES 16
#define DRAW_UNIT 256

static void sample_rows_range(const double *cdf, const double *norms, int64_t m, const double *u, int64_t count,
                              double fro_sq, int64_t *idx, double *prob)
{
    for (int64_t i0 = 0; i0 < count; i0 += LANES) {
        const int lanes = (count - i0 < LANES) ? (int)(count - i0) : LANES;
        double uu[LANES];
        int64_t lo[LANES];
        for (int k = 0; k < LANES; k++) {
            uu[k] = u[i0 + (k < lanes ? k : lanes - 1)];
            lo[k] = 0;
        }
        for (int64_t n = m; n > 1;) {
            const int64_t half = n >> 1;
            for (int k = 0; k < LANES; k++) lo[k] += (cdf[lo[k] + half - 1] <= uu[k]) ? half : 0;
            n -= half;
        }
        for (int k = 0; k < lanes; k++) {
            int64_t r = lo[k] + (cdf[lo[k]] <= uu[k] ? 1 : 0);
            if (r > m - 1) r = m - 1;
            idx[i0 + k] = r;
            prob[i0 + k] = norms[r] / fro_sq;
        }
    }
}

#if defined(_OPENMP) && QK_QUERY_PAR
#define DRAW_SLOTS(UNIT, CALL)                                                                                 \
    do {                                                                                                       \
        _Pragma("omp parallel num_threads(qk_team_width(nt))")                                                 \
        {                                                                                                      \
            qk_team_note();                                                                                    \
            _Pragma("omp for schedule(static, 1)")                                                             \
            for (int sl = 0; sl < nt; sl++) {                                                                  \
                const int64_t i0 = (ng * sl / nt) * (UNIT);                                                    \
                int64_t i1 = (ng * (sl + 1) / nt) * (UNIT);                                                    \
                if (i1 > count) i1 = count;                                                                    \
                CALL;                                                                                          \
            }                                                                                                  \
        }                                                                                                      \
        qk_par_mark();                                                                                         \
    } while (0)
#else
#define DRAW_SLOTS(UNIT, CALL) (void)0
#endif

int qk_sample_rows(const double *cdf, const double *norms, int64_t m, const double *u, int64_t count,
                   double fro_sq, int64_t *idx, double *prob)
{
    if (m < 1 || count < 0) return -3;
    const int64_t ng = (count + LANES - 1) / LANES;
    const int nt = draw_threads(count, PAR_MIN_LOOKUPS, PAR_MIN_DRAW_WARM, ng);
    if (nt <= 1) sample_rows_range(cdf, norms, m, u, count, fro_sq, idx, prob);
    else DRAW_SLOTS(LANES, sample_rows_range(cdf, norms, m, u + i0, i1 - i0, fro_sq, idx + i0, prob + i0));
    return 0;
}

static inline int64_t qk_bucket(double x, double scale, int64_t nb)
{
    const double d = x * scale;
    return d >= (double)nb ? nb - 1 : (d > 0.0 ? (int64_t)d : 0);
}

#define PAR_MIN_BUCKET_ROWS ((int64_t)1 << 20)

int qk_build_buckets(const double *cdf, int64_t m, int64_t nb, double scale, uint32_t *start)
{
    if (m < 1 || nb < 1 || m >= ((int64_t)1 << 32)) return -3;
    _Pragma("omp parallel for schedule(static) if (m >= PAR_MIN_BUCKET_ROWS)")
    for (int64_t v = 0; v <= nb; v++) start[v] = 0;
    int used = 1;
    _Pragma("omp parallel if (m >= PAR_MIN_BUCKET_ROWS)")
    {
#ifdef _OPENMP
        const int t = omp_get_thread_num(), nt = omp_get_num_threads();
#else
        const int t = 0, nt = 1;
#endif
        if (t == 0) used = nt;
        const int64_t i0 = m * t / nt, i1 = m * (t + 1) / nt;
        for (int64_t i = i0; i < i1; i++) start[qk_bucket(cdf[i], scale, nb)] = (uint32_t)(i + 1);
    }
    for (int p = 0; p + 1 < used; p++) {
        const int64_t last = (int64_t)m * (p + 1) / used - 1;
        if (last < 0) continue;
        const int64_t s = qk_bucket(cdf[last], scale, nb);
        int64_t lo = 0, hi = m;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (qk_bucket(cdf[mid], scale, nb) <= s) lo = mid + 1;
            else hi = mid;
        }
        start[s] = (uint32_t)lo;
    }
    uint32_t run = 0;
    for (int64_t v = 0; v < nb; v++) {
        const uint32_t x = start[v];
        start[v] = run;
        run = x > run ? x : run;
    }
    start[nb] = (uint32_t)m;
    return 0;
}

static void sample_rows_bucketed_range(const double *cdf, const double *norms, int64_t m, const uint32_t *start,
                                       int64_t nb, double scale, const double *u, int64_t count, double fro_sq,
                                       int64_t *idx, double *prob)
{
    for (int64_t i0 = 0; i0 < count; i0 += LANES) {
        const int lanes = (count - i0 < LANES) ? (int)(count - i0) : LANES;
        double uu[LANES];
        int64_t pos[LANES];
        int64_t maxlen = 0;
        for (int k = 0; k < LANES; k++) {
            const double x = u[i0 + (k < lanes ? k : lanes - 1)];
            const int64_t b = qk_bucket(x, scale, nb);
            uu[k] = x;
            pos[k] = start[b];
            const int64_t len = (int64_t)start[b + 1] - pos[k];
            if (len > maxlen) maxlen = len;
        }
        int64_t step = 1;
        while (step * 2 <= maxlen) step <<= 1;
        for (; step > 0; step >>= 1) {
            for (int k = 0; k < LANES; k++) {
                const int64_t p = pos[k] + step;
                int64_t q = p - 1;
                q = q < m ? q : m - 1;
                pos[k] = (cdf[q] <= uu[k]) ? p : pos[k];
            }
        }
        for (int k = 0; k < lanes; k++) {
            int64_t r = (uu[k] == uu[k]) ? pos[k] : m;
            if (r > m - 1) r = m - 1;
            idx[i0 + k] = r;
            prob[i0 + k] = norms[r] / fro_sq;
        }
    }
}

int qk_sample_rows_bucketed(const double *cdf, const double *norms, int64_t m, const uint32_t *start, int64_t nb,
                            double scale, const double *u, int64_t count, double fro_sq, int64_t *idx, double *prob)
{
    if (m < 1 || nb < 1 || count < 0) return -3;
    const int64_t ng = (count + LANES - 1) / LANES;
    const int nt = draw_threads(count, PAR_MIN_LOOKUPS, PAR_MIN_DRAW_WARM, ng);
    if (nt <= 1) sample_rows_bucketed_range(cdf, norms, m, start, nb, scale, u, count, fro_sq, idx, prob);
    else DRAW_SLOTS(LANES, sample_rows_bucketed_range(cdf, norms, m, start, nb, scale, u + i0, i1 - i0, fro_sq, idx + i0, prob + i0));
    return 0;
}

static int gather_targets_range(const double *b, int64_t m, const int64_t *idx, int64_t count, const double *w,
                                double *b_s, double *bw_s)
{
    int bad = 0;
    for (int64_t i = 0; i < count; i++) {
        const int64_t k = idx[i];
        if (k < 0 || k >= m) {
            bad = 1;
            continue;
        }
        const double v = b[k];
        b_s[i] = v;
        if (bw_s) bw_s[i] = v * w[i];
    }
    return bad ? -1 : 0;
}

static void draw_weights_range(double *w, int64_t n, double c)
{
    for (int64_t i = 0; i < n; i++) w[i] = 1.0 / sqrt(c * w[i]);
}

void qk_draw_weights_n(double *w, int64_t count, int64_t draws)
{
    if (count <= 0 || draws <= 0) return;
    const double c = (double)draws;
    const int64_t ng = (count + DRAW_UNIT - 1) / DRAW_UNIT;
    const int nt = draw_threads(count, PAR_MIN_WEIGHTS, PAR_MIN_DRAW_WARM, ng);
    if (nt <= 1) draw_weights_range(w, count, c);
    else DRAW_SLOTS(DRAW_UNIT, draw_weights_range(w + i0, i1 - i0, c));
}

void qk_draw_weights(double *w, int64_t count) { qk_draw_weights_n(w, count, count); }

int qk_gather_targets(const double *b, int64_t m, const int64_t *idx, int64_t count, const double *w, double *b_s,
                      double *bw_s)
{
    if (m < 0 || count < 0) return -3;
    if (count == 0) return 0;
    const int64_t ng = (count + DRAW_UNIT - 1) / DRAW_UNIT;
    const int nt = draw_threads(count, PAR_MIN_TARGETS, PAR_MIN_DRAW_WARM, ng);
    if (nt <= 1) return gather_targets_range(b, m, idx, count, w, b_s, bw_s);
    int bad = 0;
    DRAW_SLOTS(DRAW_UNIT, if (gather_targets_range(b, m, idx + i0, i1 - i0, bw_s ? w + i0 : NULL, b_s + i0,
                                                   bw_s ? bw_s + i0 : NULL))
                              __atomic_store_n(&bad, 1, __ATOMIC_RELAXED));
    return bad ? -1 : 0;
}

#define CHK_BLOCK 256
#define CHK_Q (4 + MAX_GRP)

#ifndef PAR_MIN_CHECK_ROWS_WARM
#define PAR_MIN_CHECK_ROWS_WARM 1000
#endif
#ifndef PAR_MIN_CHECK_ROWS
#define PAR_MIN_CHECK_ROWS 24576
#endif

static inline double chk_sum8(const double *x, int n)
{
    double a[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) a[k] += x[i + k];
    for (int k = 0; i < n; i++, k++) a[k] += x[i];
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

static inline double chk_dev8(const double *x, int n, double mu)
{
    double a[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) {
            const double d = x[i + k] - mu;
            a[k] += d * d;
        }
    for (int k = 0; i < n; i++, k++) {
        const double d = x[i] - mu;
        a[k] += d * d;
    }
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

static void chk_block(const double *pred, const double *bv, int64_t i0, int n, int nx, double *s, double *m2)
{
    const int splits = nx - 1;
    double P[(MAX_GRP + 1) * CHK_BLOCK], b[CHK_BLOCK], full[CHK_BLOCK], c[CHK_BLOCK], d[CHK_BLOCK], acc[CHK_BLOCK], t[CHK_BLOCK];
    const double *src = pred + i0 * nx;
    for (int r = 0; r < n; r++)
        for (int j = 0; j < nx; j++) P[j * CHK_BLOCK + r] = src[(int64_t)r * nx + j];
    for (int r = 0; r < n; r++) {
        b[r] = bv[i0 + r];
        const double e = P[r] - b[r];
        full[r] = e * e;
        t[r] = b[r] * b[r];
        d[r] = 0.0;
        acc[r] = 0.0;
    }
    s[0] = chk_sum8(full, n);
    s[1] = chk_sum8(t, n);
    for (int j = 1; j <= splits; j++) {
        const double *pj = P + j * CHK_BLOCK;
        for (int r = 0; r < n; r++) {
            const double e = pj[r] - b[r];
            c[r] = e * e - full[r];
            d[r] += c[r];
        }
        s[3 + j] = chk_sum8(c, n);
        m2[3 + j] = chk_dev8(c, n, s[3 + j] / n);
    }
    for (int a = 1; a <= splits; a++)
        for (int q = a + 1; q <= splits; q++) {
            const double *pa = P + a * CHK_BLOCK, *pq = P + q * CHK_BLOCK;
            for (int r = 0; r < n; r++) {
                const double x = pa[r] - pq[r];
                acc[r] += x * x;
            }
        }
    s[2] = chk_sum8(d, n);
    m2[2] = chk_dev8(d, n, s[2] / n);
    s[3] = chk_sum8(acc, n);
    m2[3] = chk_dev8(acc, n, s[3] / n);
}

int qk_check_moments(const double *pred, const double *bv, int64_t g, int nx, int shrink, double *sums, double *devs)
{
    if (g < 1 || nx < 1 || nx > MAX_GRP + 1 || shrink < 1) return -3;
    const int splits = nx - 1, nq = 4 + splits;
    const int64_t nblocks = (g + CHK_BLOCK - 1) / CHK_BLOCK;
    double *part = malloc((size_t)(2 * nblocks) * CHK_Q * sizeof(double));
    if (!part) return -4;
    double *ps = part, *pm = part + nblocks * CHK_Q;
    const int nt = draw_threads(g, PAR_MIN_CHECK_ROWS, PAR_MIN_CHECK_ROWS_WARM, nblocks);
    if (nt <= 1) {
        for (int64_t blk = 0; blk < nblocks; blk++) {
            const int64_t i0 = blk * CHK_BLOCK;
            chk_block(pred, bv, i0, (int)(g - i0 < CHK_BLOCK ? g - i0 : CHK_BLOCK), nx, ps + blk * CHK_Q, pm + blk * CHK_Q);
        }
    }
#if defined(_OPENMP) && QK_QUERY_PAR
    else {
        _Pragma("omp parallel num_threads(qk_team_width(nt))")
        {
            qk_team_note();
            _Pragma("omp for schedule(static, 1)")
            for (int sl = 0; sl < nt; sl++)
                for (int64_t blk = nblocks * sl / nt; blk < nblocks * (sl + 1) / nt; blk++) {
                    const int64_t i0 = blk * CHK_BLOCK;
                    chk_block(pred, bv, i0, (int)(g - i0 < CHK_BLOCK ? g - i0 : CHK_BLOCK), nx, ps + blk * CHK_Q,
                              pm + blk * CHK_Q);
                }
        }
        qk_par_mark();
    }
#endif
    const double pair_div = splits >= 2 ? (double)(splits * (splits - 1) / 2) * (2.0 * shrink) : 0.0;
    for (int q = 0; q < CHK_Q; q++) sums[q] = devs[q] = 0.0;
    for (int q = 0; q < nq; q++) {
        double total = 0.0, mean = 0.0, m2 = 0.0, cnt = 0.0;
        for (int64_t blk = 0; blk < nblocks; blk++) {
            const int64_t i0 = blk * CHK_BLOCK;
            const double nb = (double)(g - i0 < CHK_BLOCK ? g - i0 : CHK_BLOCK);
            const double sb = ps[blk * CHK_Q + q];
            total += sb;
            if (q < 2) continue;
            const double mb = sb / nb;
            if (blk == 0) {
                cnt = nb;
                mean = mb;
                m2 = pm[q];
            } else {
                const double delta = mb - mean, nn = cnt + nb;
                mean += delta * nb / nn;
                m2 += pm[blk * CHK_Q + q] + delta * delta * cnt * nb / nn;
                cnt = nn;
            }
        }
        sums[q] = total;
        devs[q] = m2;
    }
    if (splits > 0) {
        sums[2] /= splits;
        devs[2] /= (double)splits * splits;
    }
    if (pair_div > 0.0) {
        sums[3] /= pair_div;
        devs[3] /= pair_div * pair_div;
    } else {
        sums[3] = devs[3] = 0.0;
    }
    free(part);
    return 0;
}

int qk_check_moments_draws(const double *pred, const double *bv, int64_t rows, const int64_t *starts, int64_t g, int nx,
                           int shrink, double *sums, double *devs, double *row_full)
{
    if (rows < 1 || g < 1 || g > rows || nx < 1 || nx > MAX_GRP + 1 || shrink < 1 || !starts || starts[0] != 0 ||
        starts[g] != rows)
        return -3;
    for (int64_t c = 0; c < g; c++)
        if (starts[c + 1] <= starts[c]) return -3;
    const int splits = nx - 1, nq = 4 + splits, npairs = splits * (splits - 1) / 2;
    double *val = malloc((size_t)g * CHK_Q * sizeof(double));
    if (!val) return -4;
    double bb = 0.0, rf = 0.0;
    for (int64_t c = 0; c < g; c++) {
        double sf = 0.0, sdiff = 0.0, sdis = 0.0, ssh[MAX_GRP];
        for (int j = 0; j < splits; j++) ssh[j] = 0.0;
        for (int64_t r = starts[c]; r < starts[c + 1]; r++) {
            const double *p = pred + r * nx;
            const double bq = bv[r], e0 = p[0] - bq, f = e0 * e0;
            double dsum = 0.0, acc = 0.0;
            for (int j = 1; j <= splits; j++) {
                const double e = p[j] - bq, sh = e * e - f;
                ssh[j - 1] += sh;
                dsum += sh;
            }
            for (int a = 1; a <= splits; a++)
                for (int q = a + 1; q <= splits; q++) {
                    const double x = p[a] - p[q];
                    acc += x * x;
                }
            sf += f;
            sdiff += dsum;
            sdis += acc;
            bb += bq * bq;
        }
        const double cnt = (double)(starts[c + 1] - starts[c]);
        double *v = val + c * CHK_Q;
        v[0] = sf / cnt;
        v[2] = splits > 0 ? sdiff / splits / cnt : 0.0;
        v[3] = npairs > 0 ? sdis / npairs / cnt / (2.0 * shrink) : 0.0;
        for (int j = 0; j < splits; j++) v[4 + j] = ssh[j] / cnt;
        rf += sf;
    }
    for (int q = 0; q < CHK_Q; q++) sums[q] = devs[q] = 0.0;
    for (int q = 0; q < nq; q++) {
        if (q == 1) continue;
        double total = 0.0;
        for (int64_t c = 0; c < g; c++) total += val[c * CHK_Q + q];
        sums[q] = total;
        if (q == 0) continue;
        const double mean = total / (double)g;
        double m2 = 0.0;
        for (int64_t c = 0; c < g; c++) {
            const double d = val[c * CHK_Q + q] - mean;
            m2 += d * d;
        }
        devs[q] = m2;
    }
    sums[1] = bb;
    *row_full = rf;
    free(val);
    return 0;
}
