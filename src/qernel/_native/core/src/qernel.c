#define _POSIX_C_SOURCE 200809L
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../include/qernel.h"
#include "qk.h"

int qn_version(void) { return QN_VERSION; }


extern void dsyevr_(const char *jobz, const char *range, const char *uplo, const int *n, double *a, const int *lda,
                    const double *vl, const double *vu, const int *il, const int *iu, const double *abstol, int *m,
                    double *w, double *z, const int *ldz, int *isuppz, double *work, const int *lwork, int *iwork,
                    const int *liwork, int *info);
extern void dgelsd_(const int *m, const int *n, const int *nrhs, double *a, const int *lda, double *b, const int *ldb,
                    double *s, const double *rcond, int *rank, double *work, const int *lwork, int *iwork, int *info);
extern void dgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k, const double *alpha,
                   const double *a, const int *lda, const double *b, const int *ldb, const double *beta, double *c,
                   const int *ldc);
extern void dsyrk_(const char *uplo, const char *trans, const int *n, const int *k, const double *alpha, const double *a,
                   const int *lda, const double *beta, double *c, const int *ldc);
extern void ssyrk_(const char *uplo, const char *trans, const int *n, const int *k, const float *alpha, const float *a,
                   const int *lda, const float *beta, float *c, const int *ldc);
extern void dgemv_(const char *trans, const int *m, const int *n, const double *alpha, const double *a, const int *lda,
                   const double *x, const int *incx, const double *beta, double *y, const int *incy);
extern void sgemv_(const char *trans, const int *m, const int *n, const float *alpha, const float *a, const int *lda,
                   const float *x, const int *incx, const float *beta, float *y, const int *incy);
extern void dgeqrf_(const int *m, const int *n, double *a, const int *lda, double *tau, double *work, const int *lwork,
                    int *info);
extern void dorgqr_(const int *m, const int *n, const int *k, double *a, const int *lda, const double *tau, double *work,
                    const int *lwork, int *info);
extern void dgesdd_(const char *jobz, const int *m, const int *n, double *a, const int *lda, double *s, double *u,
                    const int *ldu, double *vt, const int *ldvt, double *work, const int *lwork, int *iwork, int *info);

extern void openblas_set_num_threads(int) __attribute__((weak));
extern int openblas_get_num_threads(void) __attribute__((weak));

static int g_blas_depth = 0, g_blas_saved = 0;
static int64_t g_blas_enters = 0;
static int64_t g_eigh_par_runs = 0;
static void (*g_guard_enter)(void), (*g_guard_leave)(void);

static void blas_local_enter(void)
{
    if (!openblas_set_num_threads || !openblas_get_num_threads) return;
    _Pragma("omp critical(qn_blas_threads)")
    {
        g_blas_enters++;
        if (g_blas_depth++ == 0) {
            g_blas_saved = openblas_get_num_threads();
            openblas_set_num_threads(1);
        }
    }
}

static void blas_local_leave(void)
{
    if (!openblas_set_num_threads || !openblas_get_num_threads) return;
    _Pragma("omp critical(qn_blas_threads)")
    {
        if (--g_blas_depth == 0) openblas_set_num_threads(g_blas_saved);
    }
}

void qn_blas_enter(void)
{
    if (g_guard_enter) g_guard_enter();
    else blas_local_enter();
}

void qn_blas_leave(void)
{
    if (g_guard_leave) g_guard_leave();
    else blas_local_leave();
}

void qn_blas_share(void (*enter)(void), void (*leave)(void))
{
    g_guard_enter = enter;
    g_guard_leave = leave;
}

#define OVERSAMPLE 10
#define POWER 2
#define SWITCH_RATIO 8.0
#define BUCKET_AFTER_DRAWS ((int64_t)1 << 15)
#define BUCKET_MIN_ROWS ((int64_t)1 << 17)
#define BUCKET_ROWS 8
#ifndef PAR_MIN_EIGH_N
#define PAR_MIN_EIGH_N 40
#endif
#ifndef PAR_MIN_EIGH_N_MANY
#define PAR_MIN_EIGH_N_MANY 24
#endif
#ifndef PAR_MIN_EIGH_N_WARM
#define PAR_MIN_EIGH_N_WARM 16
#endif
#ifndef PAR_MANY_VECTORS
#define PAR_MANY_VECTORS 12
#endif

static inline double wall(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static inline int64_t imin64(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t imax64(int64_t a, int64_t b) { return a > b ? a : b; }

static void *xmalloc(size_t bytes)
{
    void *p = NULL;
    return posix_memalign(&p, 64, bytes ? bytes : 64) == 0 ? p : NULL;
}

#define HUGE_PAGE ((size_t)2 << 20)

void *qn_malloc_big(size_t bytes)
{
    if (bytes < 4 * HUGE_PAGE) return xmalloc(bytes);
    void *p = NULL;
    const size_t rounded = (bytes + HUGE_PAGE - 1) / HUGE_PAGE * HUGE_PAGE;
    if (posix_memalign(&p, HUGE_PAGE, rounded) != 0) return NULL;
#ifdef MADV_HUGEPAGE
    madvise(p, rounded, MADV_HUGEPAGE);
#endif
    return p;
}

void qn_free(void *p) { free(p); }

void qn_set_threads(int t) { qk_set_threads(t); }
int qn_max_threads(void) { return qk_max_threads(); }


static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void qn_rng_seed(qn_rng *r, uint64_t seed)
{
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
}

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t rng_next(qn_rng *r)
{
    uint64_t *s = r->s;
    const uint64_t res = rotl64(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return res;
}

static inline double rng_unif(qn_rng *r) { return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }

uint64_t qn_rng_u64(qn_rng *r) { return rng_next(r); }

double qn_rng_uniform(qn_rng *r) { return rng_unif(r); }

static inline uint64_t rng_below(qn_rng *r, uint64_t n)
{
    return (uint64_t)(((unsigned __int128)rng_next(r) * n) >> 64);
}

static double rng_normal(qn_rng *r, double *spare, int *have)
{
    if (*have) {
        *have = 0;
        return *spare;
    }
    double u, v, q;
    do {
        u = 2.0 * rng_unif(r) - 1.0;
        v = 2.0 * rng_unif(r) - 1.0;
        q = u * u + v * v;
    } while (q >= 1.0 || q == 0.0);
    const double f = sqrt(-2.0 * log(q) / q);
    *spare = v * f;
    *have = 1;
    return u * f;
}

#define SU_BLOCK 256

static void neg_log_block(const double *restrict x, double *restrict e)
{
    for (int i = 0; i < SU_BLOCK; i++) {
        uint64_t b;
        memcpy(&b, &x[i], sizeof b);
        const uint64_t eb = (b >> 52) | 0x4330000000000000ULL;
        const uint64_t mb = (b & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
        double m, ed;
        memcpy(&ed, &eb, sizeof ed);
        memcpy(&m, &mb, sizeof m);
        double kd = ed - 4503599627370496.0 - 1023.0;
        const int big = m > 1.4142135623730951;
        m = big ? m * 0.5 : m;
        kd = big ? kd + 1.0 : kd;
        const double f = m - 1.0, s = f / (2.0 + f), z = s * s, w = z * z;
        const double t1 = w * (3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
        const double t2 = z * (6.666666666666735130e-01 +
                               w * (2.857142874366239149e-01 + w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01)));
        const double hfsq = 0.5 * f * f;
        const double lg = kd * 6.93147180369123816490e-01 -
                          ((hfsq - (s * (hfsq + (t2 + t1)) + kd * 1.90821492927058770002e-10)) - f);
        e[i] = -lg;
    }
}

static void sorted_uniforms(qn_rng *r, int64_t count, double scale, double *u)
{
    double x[SU_BLOCK], e[SU_BLOCK], acc = 0.0;
    for (int64_t i0 = 0; i0 < count; i0 += SU_BLOCK) {
        const int n = (int)(count - i0 < SU_BLOCK ? count - i0 : SU_BLOCK);
        for (int i = 0; i < n; i++) x[i] = 1.0 - rng_unif(r);
        for (int i = n; i < SU_BLOCK; i++) x[i] = 1.0;
        neg_log_block(x, e);
        for (int i = 0; i < n; i++) {
            acc += e[i];
            u[i0 + i] = acc;
        }
    }
    x[0] = 1.0 - rng_unif(r);
    for (int i = 1; i < SU_BLOCK; i++) x[i] = 1.0;
    neg_log_block(x, e);
    const double total = acc + e[0];
    const double f = total > 0.0 ? scale / total : 0.0;
    for (int64_t i = 0; i < count; i++) u[i] *= f;
}

static void balanced_groups(uint8_t *g, int64_t count, int shrink, qn_rng *r)
{
    for (int64_t i = 0; i < count; i++) g[i] = (uint8_t)(i % shrink);
    for (int64_t i = count - 1; i > 0; i--) {
        const int64_t j = (int64_t)rng_below(r, (uint64_t)i + 1);
        const uint8_t t = g[i];
        g[i] = g[j];
        g[j] = t;
    }
}

static int sorted_cells(qn_rng *r, int64_t count, int64_t n, int64_t *cell)
{
    double *u = xmalloc((size_t)count * sizeof(double));
    if (!u) return QN_ERR_MEM;
    sorted_uniforms(r, count, (double)n, u);
    for (int64_t i = 0; i < count; i++) {
        const int64_t v = (int64_t)u[i];
        cell[i] = v < n ? v : n - 1;
    }
    free(u);
    return QN_OK;
}

void qn_uniform_rows(int64_t m, int64_t count, qn_rng *rng, int64_t *idx)
{
    if (count <= 0) return;
    if (sorted_cells(rng, count, m, idx) != QN_OK)
        for (int64_t i = 0; i < count; i++) idx[i] = (int64_t)rng_below(rng, (uint64_t)m);
}


typedef struct {
    int64_t b, nblk;
    double *norms, *cdf;
    double total;
} blk_table;

#define BLK_TABLES 4

struct qn_sampler {
    qn_matrix a;
    double *norms, *cdf;
    double fro_sq;
    uint32_t *buckets;
    int64_t nb;
    double bscale;
    int64_t draws_seen;
    int bucket_tried;
    blk_table tab[BLK_TABLES];
    int tab_next;
};

int qn_sampler_new(const qn_matrix *a, qn_sampler **out)
{
    if (!a || !out || !a->data || a->m < 1 || a->n < 1 || a->lda < a->n || (a->dtype != QN_F32 && a->dtype != QN_F64))
        return QN_ERR_ARG;
    qn_sampler *s = calloc(1, sizeof *s);
    if (!s) return QN_ERR_MEM;
    s->a = *a;
    s->norms = qn_malloc_big((size_t)a->m * sizeof(double));
    s->cdf = qn_malloc_big((size_t)a->m * sizeof(double));
    if (!s->norms || !s->cdf) {
        qn_sampler_free(s);
        return QN_ERR_MEM;
    }
    int rc = a->dtype == QN_F32 ? qk_row_norms_cumsum_f32(a->data, a->m, a->n, a->lda, s->norms, s->cdf)
                                : qk_row_norms_cumsum_f64(a->data, a->m, a->n, a->lda, s->norms, s->cdf);
    if (rc != 0) {
        qn_sampler_free(s);
        return QN_ERR_ARG;
    }
    s->fro_sq = s->cdf[a->m - 1];
    if (!(s->fro_sq > 0.0) || !isfinite(s->fro_sq)) {
        qn_sampler_free(s);
        return QN_ERR_ZERO;
    }
    s->bucket_tried = a->m < BUCKET_MIN_ROWS || a->m >= ((int64_t)1 << 32);
    *out = s;
    return QN_OK;
}

void qn_sampler_free(qn_sampler *s)
{
    if (!s) return;
    free(s->norms);
    free(s->cdf);
    free(s->buckets);
    for (int i = 0; i < BLK_TABLES; i++) {
        free(s->tab[i].norms);
        free(s->tab[i].cdf);
    }
    free(s);
}

double qn_sampler_fro_sq(const qn_sampler *s) { return s->fro_sq; }
const qn_matrix *qn_sampler_matrix(const qn_sampler *s) { return &s->a; }

int qn_sample_rows(qn_sampler *s, int64_t count, qn_rng *rng, int64_t *idx, double *prob)
{
    if (count < 0) return QN_ERR_ARG;
    if (count == 0) return QN_OK;
    if (!s->bucket_tried && s->draws_seen >= BUCKET_AFTER_DRAWS) {
        s->bucket_tried = 1;
        const int64_t m = s->a.m, nb = imax64(1, m / BUCKET_ROWS);
        const double scale = (double)nb / s->fro_sq;
        s->buckets = qn_malloc_big((size_t)(nb + 1) * sizeof(uint32_t));
        if (s->buckets && isfinite(scale) && scale > 0.0 && qk_build_buckets(s->cdf, m, nb, scale, s->buckets) == 0) {
            s->nb = nb;
            s->bscale = scale;
        } else {
            free(s->buckets);
            s->buckets = NULL;
        }
    }
    s->draws_seen += count;
    double *u = xmalloc((size_t)count * sizeof(double));
    if (!u) return QN_ERR_MEM;
    sorted_uniforms(rng, count, s->fro_sq, u);
    int rc = s->buckets ? qk_sample_rows_bucketed(s->cdf, s->norms, s->a.m, s->buckets, s->nb, s->bscale, u, count,
                                                  s->fro_sq, idx, prob)
                        : qk_sample_rows(s->cdf, s->norms, s->a.m, u, count, s->fro_sq, idx, prob);
    free(u);
    return rc == 0 ? QN_OK : QN_ERR_ARG;
}

static int draw_weighted(qn_sampler *s, int64_t count, qn_rng *rng, int64_t *idx, double *w)
{
    const int rc = qn_sample_rows(s, count, rng, idx, w);
    if (rc != QN_OK) return rc;
    qk_draw_weights(w, count);
    return QN_OK;
}


int64_t qn_io_block_rows(const qn_matrix *a)
{
    if (!a || a->lda < 1) return 1;
    const int64_t row_bytes = a->lda * (a->dtype == QN_F32 ? 4 : 8);
    return imax64(1, ((int64_t)64 << 10) / row_bytes);
}

int64_t qn_effective_block(int64_t block_rows, int64_t count, int64_t min_draws)
{
    if (block_rows <= 1) return 1;
    if (min_draws <= 0) min_draws = 64;
    const int64_t cap = count / min_draws;
    int64_t p = 1;
    while (p <= cap / 2) p *= 2;
    return imin64(block_rows, p);
}

static int64_t block_draws(int64_t count, int64_t b) { return imax64(1, (count + b - 1) / b); }

int64_t qn_block_capacity(int64_t count, int64_t block_rows, int64_t min_draws)
{
    const int64_t b = qn_effective_block(block_rows, count, min_draws);
    return block_draws(count, b) * b;
}

static const blk_table *block_table(qn_sampler *s, int64_t b)
{
    int slot = -1;
    for (int i = 0; i < BLK_TABLES; i++) {
        if (s->tab[i].b == b) return &s->tab[i];
        if (slot < 0 && s->tab[i].b == 0) slot = i;
    }
    if (slot < 0) {
        slot = s->tab_next;
        s->tab_next = (s->tab_next + 1) % BLK_TABLES;
        free(s->tab[slot].norms);
        free(s->tab[slot].cdf);
        memset(&s->tab[slot], 0, sizeof s->tab[slot]);
    }
    const int64_t m = s->a.m, nblk = (m + b - 1) / b;
    double *bn = xmalloc((size_t)nblk * sizeof(double)), *bc = xmalloc((size_t)nblk * sizeof(double));
    if (!bn || !bc) {
        free(bn);
        free(bc);
        return NULL;
    }
    double run = 0.0;
    for (int64_t k = 0; k < nblk; k++) {
        const int64_t lo = k * b, hi = imin64(m, lo + b);
        double t = 0.0;
        for (int64_t i = lo; i < hi; i++) t += s->norms[i];
        bn[k] = t;
        run += t;
        bc[k] = run;
    }
    blk_table *t = &s->tab[slot];
    t->b = b;
    t->nblk = nblk;
    t->norms = bn;
    t->cdf = bc;
    t->total = run;
    return t;
}

static int64_t expand_blocks(int64_t m, int64_t b, const int64_t *blk, const double *pb, int64_t draws, int64_t *idx, double *prob,
                             int64_t *starts)
{
    int64_t cur = 0;
    for (int64_t d = 0; d < draws; d++) {
        const int64_t lo = blk[d] * b, hi = imin64(m, lo + b);
        starts[d] = cur;
        for (int64_t r = lo; r < hi; r++) idx[cur++] = r;
        if (pb)
            for (int64_t r = starts[d]; r < cur; r++) prob[r] = pb[d];
    }
    starts[draws] = cur;
    return cur;
}

static int draw_blocks(qn_sampler *s, int64_t b, int64_t draws, qn_rng *rng, int64_t *idx, double *prob, int64_t *starts,
                       int64_t *rows_out)
{
    const blk_table *t = block_table(s, b);
    if (!t) return QN_ERR_MEM;
    if (!(t->total > 0.0) || !isfinite(t->total)) return QN_ERR_ZERO;
    double *u = xmalloc((size_t)draws * sizeof(double)), *pb = xmalloc((size_t)draws * sizeof(double));
    int64_t *blk = xmalloc((size_t)draws * sizeof(int64_t));
    int rc = QN_OK;
    if (!u || !pb || !blk) {
        rc = QN_ERR_MEM;
    } else {
        sorted_uniforms(rng, draws, t->total, u);
        if (qk_sample_rows(t->cdf, t->norms, t->nblk, u, draws, t->total, blk, pb) != 0) rc = QN_ERR_ARG;
        else *rows_out = expand_blocks(s->a.m, b, blk, pb, draws, idx, prob, starts);
    }
    free(u);
    free(pb);
    free(blk);
    return rc;
}

static int uniform_blocks(int64_t m, int64_t b, int64_t draws, qn_rng *rng, int64_t *idx, int64_t *starts, int64_t *rows_out)
{
    int64_t *blk = xmalloc((size_t)draws * sizeof(int64_t));
    if (!blk) return QN_ERR_MEM;
    const int rc = sorted_cells(rng, draws, (m + b - 1) / b, blk);
    if (rc == QN_OK) *rows_out = expand_blocks(m, b, blk, NULL, draws, idx, NULL, starts);
    free(blk);
    return rc;
}

int qn_sample_blocks(qn_sampler *s, int64_t count, int64_t block_rows, int64_t min_draws, qn_rng *rng, int64_t *idx, double *prob,
                     int64_t *starts, int64_t *rows, int64_t *draws)
{
    if (!s || !rng || !idx || !prob || !starts || !rows || !draws || count < 1) return QN_ERR_ARG;
    const int64_t b = qn_effective_block(block_rows, count, min_draws);
    if (b <= 1) {
        const int rc = qn_sample_rows(s, count, rng, idx, prob);
        if (rc != QN_OK) return rc;
        for (int64_t i = 0; i <= count; i++) starts[i] = i;
        *rows = *draws = count;
        return QN_OK;
    }
    *draws = block_draws(count, b);
    return draw_blocks(s, b, *draws, rng, idx, prob, starts, rows);
}

static void expand_groups(uint8_t *grp, const uint8_t *gd, const int64_t *starts, int64_t draws)
{
    for (int64_t d = 0; d < draws; d++) memset(grp + starts[d], gd[d], (size_t)(starts[d + 1] - starts[d]));
}

static int draw_sample(qn_sampler *s, int64_t b, int64_t dr, int64_t want, int shrink, qn_rng *rng, int64_t *idx, double *w,
                       uint8_t *grp, int64_t *starts, uint8_t *gd, int64_t *rows_out)
{
    int rc;
    if (b > 1) {
        if ((rc = draw_blocks(s, b, dr, rng, idx, w, starts, rows_out)) != QN_OK) return rc;
        qk_draw_weights_n(w, *rows_out, dr);
        balanced_groups(gd, dr, shrink, rng);
        expand_groups(grp, gd, starts, dr);
    } else {
        if ((rc = draw_weighted(s, want, rng, idx, w)) != QN_OK) return rc;
        balanced_groups(grp, want, shrink, rng);
        *rows_out = want;
    }
    return QN_OK;
}


static int gather_rows(const qn_matrix *a, const int64_t *idx, int64_t r, const double *scale, double *out)
{
    int rc = a->dtype == QN_F32 ? qk_gather_f32(a->data, a->m, a->n, a->lda, idx, r, scale, out)
                                : qk_gather_f64(a->data, a->m, a->n, a->lda, idx, r, scale, out);
    return rc == 0 ? QN_OK : (rc == -4 ? QN_ERR_MEM : QN_ERR_RANGE);
}


static int eigh_top(double *g, int n, int kk, double *vecs, double *ev)
{
    int il = n - kk + 1, iu = n, found = 0, info = 0, lwork = -1, liwork = -1, iwq = 0;
    const double zero = 0.0;
    double wq = 0.0;
    double *w = xmalloc((size_t)n * sizeof(double));
    double *z = xmalloc((size_t)n * (size_t)kk * sizeof(double));
    int *isuppz = xmalloc(2 * (size_t)kk * sizeof(int));
    if (!w || !z || !isuppz) {
        free(w); free(z); free(isuppz);
        return QN_ERR_MEM;
    }
    dsyevr_("V", "I", "L", &n, g, &n, &zero, &zero, &il, &iu, &zero, &found, w, z, &n, isuppz, &wq, &lwork, &iwq, &liwork,
            &info);
    lwork = (int)wq;
    liwork = iwq;
    double *work = xmalloc((size_t)lwork * sizeof(double));
    int *iwork = xmalloc((size_t)liwork * sizeof(int));
    int rc = QN_OK;
    if (!work || !iwork) {
        rc = QN_ERR_MEM;
    } else {
        dsyevr_("V", "I", "L", &n, g, &n, &zero, &zero, &il, &iu, &zero, &found, w, z, &n, isuppz, work, &lwork, iwork,
                &liwork, &info);
        if (info != 0 || found != kk) {
            rc = QN_ERR_LAPACK;
        } else {
            for (int c = 0; c < kk; c++) {
                memcpy(vecs + (size_t)c * n, z + (size_t)(kk - 1 - c) * n, (size_t)n * sizeof(double));
                ev[c] = w[kk - 1 - c];
            }
        }
    }
    free(w); free(z); free(isuppz); free(work); free(iwork);
    return rc;
}

static int eigh_all(double *gfull, double *grams, int n, int kk, int splits, double *vall, double *evs)
{
    const int ntask = 1 + splits;
    int rcs[QK_MAX_GROUPS + 1] = {0};
    int nth = 1;
#ifdef _OPENMP
    if ((n >= (qk_par_warm() ? PAR_MIN_EIGH_N_WARM : PAR_MIN_EIGH_N) || (n >= PAR_MIN_EIGH_N_MANY && kk >= PAR_MANY_VECTORS)) &&
        ntask > 1 && !omp_in_parallel()) {
        nth = omp_get_max_threads();
        if (nth > ntask) nth = ntask;
    }
#endif
    if (nth > 1) g_eigh_par_runs++;
    _Pragma("omp parallel num_threads(qk_team_width(nth)) if (nth > 1)")
    {
        qk_team_note();
        _Pragma("omp for schedule(dynamic, 1)")
        for (int t = 0; t < ntask; t++)
            rcs[t] = eigh_top(t == 0 ? gfull : grams + (size_t)(t - 1) * n * n, n, kk, vall + (size_t)t * kk * n,
                              evs + (size_t)t * kk);
    }
    if (nth > 1) qk_par_mark();
    for (int t = 0; t < ntask; t++)
        if (rcs[t] != QN_OK) return rcs[t];
    return QN_OK;
}

static int solve_normal(const double *ztz, const double *ztb, int k, double scale, double ridge, double *c)
{
    int one = 1, rank = 0, info = 0, lwork = -1;
    const double rcond = DBL_EPSILON * k;
    double wq = 0.0;
    double *a = xmalloc((size_t)k * k * sizeof(double));
    double *bb = xmalloc((size_t)k * sizeof(double));
    double *sv = xmalloc((size_t)k * sizeof(double));
    const int nlvl = 24;
    int *iwork = xmalloc(((size_t)3 * k * nlvl + (size_t)11 * k + 1) * sizeof(int));
    if (!a || !bb || !sv || !iwork) {
        free(a); free(bb); free(sv); free(iwork);
        return QN_ERR_MEM;
    }
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) a[(size_t)i * k + j] = scale * ztz[(size_t)i * k + j];
        a[(size_t)i * k + i] += ridge;
        bb[i] = scale * ztb[i];
    }
    dgelsd_(&k, &k, &one, a, &k, bb, &k, sv, &rcond, &rank, &wq, &lwork, iwork, &info);
    lwork = (int)wq;
    double *work = xmalloc((size_t)lwork * sizeof(double));
    int rc = QN_OK;
    if (!work) {
        rc = QN_ERR_MEM;
    } else {
        dgelsd_(&k, &k, &one, a, &k, bb, &k, sv, &rcond, &rank, work, &lwork, iwork, &info);
        if (info != 0) rc = QN_ERR_LAPACK;
        else memcpy(c, bb, (size_t)k * sizeof(double));
    }
    free(a); free(bb); free(sv); free(iwork); free(work);
    return rc;
}

static void mirror_upper(double *a, int n)
{
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) a[(size_t)j * n + i] = a[(size_t)i * n + j];
}

static void combine(const double *vecs, const double *coef, int kk, int n, double *x)
{
    for (int i = 0; i < n; i++) x[i] = 0.0;
    for (int c = 0; c < kk; c++) {
        const double *v = vecs + (size_t)c * n, f = coef[c];
        for (int i = 0; i < n; i++) x[i] += f * v[i];
    }
}

static double exact_flops(double r, double n)
{
    const double small = r < n ? r : n;
    return 2.0 * r * n * small + 10.0 * small * small * small;
}

static double randomized_flops(double r, double n, double k)
{
    double ell = k + OVERSAMPLE;
    if (r < ell) ell = r;
    if (n < ell) ell = n;
    return (2 * POWER + 2) * 2.0 * r * n * ell + 2.0 * ell * ell * (r * (POWER + 1) + n * POWER) + 4.0 * ell * ell * n;
}

static qn_method choose_method(int64_t r, int64_t n, int64_t k)
{
    if (k + OVERSAMPLE >= imin64(r, n)) return QN_METHOD_EXACT;
    return exact_flops((double)r, (double)n) >= SWITCH_RATIO * randomized_flops((double)r, (double)n, (double)k)
               ? QN_METHOD_ITERATIVE
               : QN_METHOD_EXACT;
}

static int top_subspace(const double *s, int r, int n, int k, qn_method method, qn_rng *rng, int *kk_out, double *vecs,
                        double *sig)
{
    const int kk = (int)imin64(k, imin64(r, n));
    *kk_out = kk;
    const double one = 1.0, zero = 0.0;
    int rc = QN_OK;
    if (method == QN_METHOD_EXACT) {
        if (n <= r) {
            double *g = xmalloc((size_t)n * n * sizeof(double));
            if (!g) return QN_ERR_MEM;
            dsyrk_("L", "N", &n, &r, &one, s, &n, &zero, g, &n);
            double *ev = xmalloc((size_t)kk * sizeof(double));
            rc = ev ? eigh_top(g, n, kk, vecs, ev) : QN_ERR_MEM;
            if (rc == QN_OK)
                for (int c = 0; c < kk; c++) sig[c] = sqrt(ev[c] > 0.0 ? ev[c] : 0.0);
            free(g); free(ev);
            return rc;
        }
        double *g = xmalloc((size_t)r * r * sizeof(double));
        double *u = xmalloc((size_t)kk * r * sizeof(double));
        double *ev = xmalloc((size_t)kk * sizeof(double));
        if (!g || !u || !ev) {
            free(g); free(u); free(ev);
            return QN_ERR_MEM;
        }
        dsyrk_("L", "T", &r, &n, &one, s, &n, &zero, g, &r);
        rc = eigh_top(g, r, kk, u, ev);
        if (rc == QN_OK) {
            for (int c = 0; c < kk; c++) sig[c] = sqrt(ev[c] > 0.0 ? ev[c] : 0.0);
            if (kk > 0 && sig[kk - 1] > 1e-7 * sig[0]) {
                dgemm_("N", "N", &n, &kk, &r, &one, s, &n, u, &r, &zero, vecs, &n);
                for (int c = 0; c < kk; c++)
                    for (int i = 0; i < n; i++) vecs[(size_t)c * n + i] /= sig[c];
                free(g); free(u); free(ev);
                return QN_OK;
            }
        }
        free(g); free(u); free(ev);
        if (rc != QN_OK) return rc;
        double *a = xmalloc((size_t)n * r * sizeof(double));
        double *ss = xmalloc((size_t)r * sizeof(double));
        double *uu = xmalloc((size_t)n * r * sizeof(double));
        double *vt = xmalloc((size_t)r * r * sizeof(double));
        int *iw = xmalloc((size_t)8 * r * sizeof(int));
        int info = 0, lwork = -1;
        double wq = 0.0;
        if (!a || !ss || !uu || !vt || !iw) {
            free(a); free(ss); free(uu); free(vt); free(iw);
            return QN_ERR_MEM;
        }
        memcpy(a, s, (size_t)n * r * sizeof(double));
        dgesdd_("S", &n, &r, a, &n, ss, uu, &n, vt, &r, &wq, &lwork, iw, &info);
        lwork = (int)wq;
        double *work = xmalloc((size_t)lwork * sizeof(double));
        if (!work) {
            rc = QN_ERR_MEM;
        } else {
            dgesdd_("S", &n, &r, a, &n, ss, uu, &n, vt, &r, work, &lwork, iw, &info);
            if (info != 0) rc = QN_ERR_LAPACK;
            else {
                memcpy(vecs, uu, (size_t)kk * n * sizeof(double));
                memcpy(sig, ss, (size_t)kk * sizeof(double));
            }
        }
        free(a); free(ss); free(uu); free(vt); free(iw); free(work);
        return rc;
    }

    const int ell = (int)imin64(kk + OVERSAMPLE, imin64(r, n));
    double *om = xmalloc((size_t)n * ell * sizeof(double));
    double *y = xmalloc((size_t)r * ell * sizeof(double));
    double *z = xmalloc((size_t)n * ell * sizeof(double));
    const int lmax = r > n ? r : n;
    double *tau = xmalloc((size_t)ell * sizeof(double));
    double *ss = xmalloc((size_t)ell * sizeof(double));
    double *uu = xmalloc((size_t)n * ell * sizeof(double));
    double *vt = xmalloc((size_t)ell * ell * sizeof(double));
    int *iw = xmalloc((size_t)8 * ell * sizeof(int));
    int lwork = 64 * lmax + 4096 + 8 * ell * ell + 4 * ell * lmax;
    double *work = xmalloc((size_t)lwork * sizeof(double));
    if (!om || !y || !z || !tau || !ss || !uu || !vt || !iw || !work) {
        rc = QN_ERR_MEM;
        goto it_done;
    }
    {
        double spare = 0.0;
        int have = 0, info = 0;
        for (size_t i = 0; i < (size_t)n * ell; i++) om[i] = rng_normal(rng, &spare, &have);
        dgemm_("T", "N", &r, &ell, &n, &one, s, &n, om, &n, &zero, y, &r);
#define QR_ORTHO(MAT, ROWS)                                                                                   \
    do {                                                                                                      \
        dgeqrf_(&(ROWS), &ell, MAT, &(ROWS), tau, work, &lwork, &info);                                       \
        if (info) { rc = QN_ERR_LAPACK; goto it_done; }                                                       \
        dorgqr_(&(ROWS), &ell, &ell, MAT, &(ROWS), tau, work, &lwork, &info);                                 \
        if (info) { rc = QN_ERR_LAPACK; goto it_done; }                                                       \
    } while (0)
        QR_ORTHO(y, r);
        for (int it = 0; it < POWER; it++) {
            dgemm_("N", "N", &n, &ell, &r, &one, s, &n, y, &r, &zero, z, &n);
            QR_ORTHO(z, n);
            dgemm_("T", "N", &r, &ell, &n, &one, s, &n, z, &n, &zero, y, &r);
            QR_ORTHO(y, r);
        }
#undef QR_ORTHO
        dgemm_("N", "N", &n, &ell, &r, &one, s, &n, y, &r, &zero, z, &n);
        int lw2 = -1;
        double wq = 0.0;
        dgesdd_("S", &n, &ell, z, &n, ss, uu, &n, vt, &ell, &wq, &lw2, iw, &info);
        lw2 = (int)wq;
        if (lw2 > lwork) {
            free(work);
            work = xmalloc((size_t)lw2 * sizeof(double));
            lwork = lw2;
            if (!work) { rc = QN_ERR_MEM; goto it_done; }
        }
        dgesdd_("S", &n, &ell, z, &n, ss, uu, &n, vt, &ell, work, &lwork, iw, &info);
        if (info) { rc = QN_ERR_LAPACK; goto it_done; }
        memcpy(vecs, uu, (size_t)kk * n * sizeof(double));
        memcpy(sig, ss, (size_t)kk * sizeof(double));
    }
it_done:
    free(om); free(y); free(z); free(tau); free(ss); free(uu); free(vt); free(iw); free(work);
    return rc;
}


static void check_init(qn_check *ck, int64_t g, int shrink, int splits, int route)
{
    memset(ck, 0, sizeof *ck);
    ck->shrink = shrink;
    ck->splits = splits;
    ck->val_draws = g;
    ck->route = route;
    ck->spread = ck->spread_se = INFINITY;
    ck->excess = NAN;
    ck->excess_se = INFINITY;
    ck->loss_sd = NAN;
}

static void check_from_moments(const double *sums, const double *devs, int64_t g, double row_full, int shrink, int splits,
                               qn_check *ck)
{
    const double gd = (double)g, fsum = sums[0], bb = sums[1];
    const double denom = fsum / gd;
    if (denom <= 0.0) return;
    const double sg = sqrt(gd);
    ck->excess = (sums[2] / gd) / denom;
    ck->excess_se = g > 1 ? sqrt(devs[2] / (gd - 1.0)) / sg / denom : INFINITY;
    ck->rel_residual = sqrt(row_full / (bb > DBL_MIN ? bb : DBL_MIN));
    if (splits >= 2) {
        ck->spread = (sums[3] / gd) / denom;
        ck->spread_se = g > 1 ? sqrt(devs[3] / (gd - 1.0)) / sg / denom : INFINITY;
    }
    if (splits >= 3 && g > 1) {
        double delta[QK_MAX_GROUPS], noise = 0.0;
        for (int j = 0; j < splits; j++) {
            delta[j] = (sums[4 + j] / gd) / denom;
            noise += (devs[4 + j] / (gd - 1.0)) / gd;
        }
        noise = noise / splits / (denom * denom);
        double var_delta = 0.0, mu = 0.0;
        for (int j = 0; j < splits; j++) mu += delta[j];
        mu /= splits;
        for (int j = 0; j < splits; j++) var_delta += (delta[j] - mu) * (delta[j] - mu);
        var_delta /= (splits - 1);
        const double v = var_delta - noise;
        ck->loss_sd = sqrt((v > 0.0 ? v : 0.0) / shrink);
    }
}

static void finish_check(const double *pred, const double *bv, int64_t g, int shrink, int splits, int route, qn_check *ck)
{
    check_init(ck, g, shrink, splits, route);
    double sums[QK_CHECK_Q], devs[QK_CHECK_Q];
    if (qk_check_moments(pred, bv, g, 1 + splits, shrink, sums, devs) == 0)
        check_from_moments(sums, devs, g, sums[0], shrink, splits, ck);
}

static void finish_check_draws(const double *pred, const double *bv, int64_t rows, const int64_t *starts, int64_t g, int shrink,
                               int splits, int route, qn_check *ck)
{
    check_init(ck, g, shrink, splits, route);
    double sums[QK_CHECK_Q], devs[QK_CHECK_Q], row_full;
    if (qk_check_moments_draws(pred, bv, rows, starts, g, 1 + splits, shrink, sums, devs, &row_full) == 0)
        check_from_moments(sums, devs, g, row_full, shrink, splits, ck);
}

double qn_check_loss_upper(const qn_check *c, double z)
{
    if (!(isfinite(c->spread) && isfinite(c->loss_sd))) return INFINITY;
    return c->spread + z * c->loss_sd;
}

int qn_check_trusted(const qn_check *c, double tol, double z, double loss_tol)
{
    int ok = isfinite(c->spread) && isfinite(c->spread_se) && c->spread + z * c->spread_se <= tol;
    if (ok && loss_tol >= 0.0) ok = qn_check_loss_upper(c, z) <= loss_tol;
    return ok;
}

int64_t qn_check_rows_needed(const qn_check *c, int64_t rows, double tol, double z, double margin, double loss_tol)
{
    if (!isfinite(c->spread) || !isfinite(c->spread_se)) return 2 * rows;
    double need = margin * (double)rows * (c->spread + z * c->spread_se) / tol;
    if (loss_tol >= 0.0) {
        if (!isfinite(c->loss_sd) || loss_tol <= 0.0) return 2 * rows;
        const double a = c->spread, bq = z * c->loss_sd;
        const double u = a <= 0.0 ? loss_tol / bq : (-bq + sqrt(bq * bq + 4.0 * a * loss_tol)) / (2.0 * a);
        const double alt = margin * (double)rows / fmax(u * u, 1e-12);
        if (alt > need) need = alt;
    }
    if (need > 1e15) need = 1e15;
    return (int64_t)ceil(need);
}


void qn_query_opts_default(qn_query_opts *o)
{
    memset(o, 0, sizeof *o);
    o->shrink = 4;
    o->splits = 4;
    o->method = QN_METHOD_AUTO;
    o->allow_fused = 1;
}

static void pack_padded(double *dst, const double *vecs, int n, int kk, int kp)
{
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < kk; c++) dst[(size_t)i * kp + c] = vecs[(size_t)c * n + i];
        for (int c = kk; c < kp; c++) dst[(size_t)i * kp + c] = 0.0;
    }
}

typedef struct {
    void *p[48];
    int np;
} arena_t;

static void *arena_alloc(arena_t *a, size_t bytes)
{
    void *p = a->np < 48 ? xmalloc(bytes) : NULL;
    if (p) a->p[a->np++] = p;
    return p;
}

static void arena_free(arena_t *a)
{
    for (int i = 0; i < a->np; i++) free(a->p[i]);
    a->np = 0;
}

static int plain_solution(const double *S, int64_t rows, const uint8_t *gk, const double *As, int64_t srows,
                          const uint8_t *gs, const double *wS, const double *bS, int n, int k, int grp, double scale,
                          double ridge, qn_method method, qn_rng *rng, double *x)
{
    int rc = QN_OK;
    const int whole = grp < 0 && scale == 1.0;
    int64_t rk = 0, rs = 0;
    for (int64_t i = 0; i < rows; i++) rk += (grp < 0 || gk[i] == grp);
    for (int64_t i = 0; i < srows; i++) rs += (grp < 0 || gs[i] == grp);
    if (rk < 1 || rs < 1) return QN_ERR_ARG;
    double *sub = whole ? NULL : xmalloc((size_t)rk * n * sizeof(double));
    double *asub = whole ? NULL : xmalloc((size_t)rs * n * sizeof(double));
    const double *sk = whole ? S : sub, *ak = whole ? As : asub;
    double *wsub = xmalloc((size_t)rs * sizeof(double));
    double *ysub = xmalloc((size_t)rs * sizeof(double));
    double *sig = xmalloc((size_t)(k < n ? k : n) * sizeof(double));
    double *vecs = xmalloc((size_t)(k < n ? k : n) * n * sizeof(double));
    double *z = NULL, *ztz = NULL, *ztb = NULL, *coef = NULL;
    int kk = 0;
    if (!sk || !ak || !wsub || !ysub || !sig || !vecs) { rc = QN_ERR_MEM; goto done; }
    {
        int64_t q = 0;
        if (!whole)
            for (int64_t i = 0; i < rows; i++)
                if (grp < 0 || gk[i] == grp) {
                    const double *src = S + i * n;
                    double *dst = sub + q * n;
                    for (int j = 0; j < n; j++) dst[j] = src[j] * scale;
                    q++;
                }
        q = 0;
        for (int64_t i = 0; i < srows; i++)
            if (grp < 0 || gs[i] == grp) {
                if (!whole) memcpy(asub + q * n, As + i * n, (size_t)n * sizeof(double));
                wsub[q] = wS[i] * scale;
                ysub[q] = bS[i] * wS[i] * scale;
                q++;
            }
    }
    rc = top_subspace(sk, (int)rk, n, k, method, rng, &kk, vecs, sig);
    if (rc != QN_OK) goto done;
    z = xmalloc((size_t)rs * kk * sizeof(double));
    ztz = xmalloc((size_t)kk * kk * sizeof(double));
    ztb = xmalloc((size_t)kk * sizeof(double));
    coef = xmalloc((size_t)kk * sizeof(double));
    if (!z || !ztz || !ztb || !coef) { rc = QN_ERR_MEM; goto done; }
    {
        const double one = 1.0, zero = 0.0;
        const int irs = (int)rs, ikk = kk, in = n;
        dgemm_("T", "N", &irs, &ikk, &in, &one, ak, &in, vecs, &in, &zero, z, &irs);
        for (int c = 0; c < kk; c++)
            for (int64_t i = 0; i < rs; i++) z[(size_t)c * rs + i] *= wsub[i];
        dsyrk_("L", "T", &ikk, &irs, &one, z, &irs, &zero, ztz, &ikk);
        mirror_upper(ztz, kk);
        for (int c = 0; c < kk; c++) {
            double acc = 0.0;
            for (int64_t i = 0; i < rs; i++) acc += z[(size_t)c * rs + i] * ysub[i];
            ztb[c] = acc;
        }
    }
    rc = solve_normal(ztz, ztb, kk, 1.0, ridge, coef);
    if (rc == QN_OK) combine(vecs, coef, kk, n, x);
done:
    free(sub); free(asub); free(wsub); free(ysub); free(sig); free(vecs); free(z); free(ztz); free(ztb); free(coef);
    return rc;
}

int qn_query(qn_sampler *s, const double *b, int64_t k, int64_t rows, const qn_query_opts *o_in, qn_rng *rng, double *x,
             qn_check *check)
{
    if (!s || !b || !rng || !x || !check || rows < 1) return QN_ERR_ARG;
    qn_query_opts o;
    if (o_in) o = *o_in; else qn_query_opts_default(&o);
    if (o.shrink <= 0) o.shrink = 4;
    if (o.splits <= 0) o.splits = 4;
    if (o.shrink < 2 || o.splits < 1 || o.splits > o.shrink || o.shrink > QK_MAX_GROUPS || k < 1) return QN_ERR_ARG;
    const qn_matrix *A = &s->a;
    const int64_t m = A->m;
    if (A->n > INT_MAX / 2 || rows > INT_MAX / 2) return QN_ERR_ARG;
    const int n = (int)A->n;
    if (k > n) k = n;
    const int shrink = o.shrink, splits = o.splits, nx = 1 + splits;
    const int64_t srows = o.solve_rows > 0 ? o.solve_rows : rows;
    const int64_t vrows = o.val_rows > 0 ? o.val_rows : imax64(512, rows);
    qn_method method = o.method == QN_METHOD_AUTO ? choose_method(rows, n, k) : o.method;
    const double root = sqrt((double)shrink);
    int rc = QN_OK, blas1 = 0;
    arena_t ar = {{0}, 0};

    int64_t min_draws = o.min_draws > 0 ? o.min_draws : 64;
    if (min_draws < shrink) min_draws = shrink;
    const int64_t bk = qn_effective_block(o.block_rows, rows, min_draws), bs = qn_effective_block(o.block_rows, srows, min_draws),
                  bv = qn_effective_block(o.block_rows, vrows, min_draws);
    const int64_t dk = block_draws(rows, bk), ds = block_draws(srows, bs), dv = block_draws(vrows, bv);
    const int64_t cap_k = dk * bk, cap_s = ds * bs, cap_v = dv * bv;
    int64_t rows_a = rows, srows_a = srows, vrows_a = vrows;

    int64_t *idx_k = arena_alloc(&ar, (size_t)cap_k * sizeof(int64_t));
    double *w_k = arena_alloc(&ar, (size_t)cap_k * sizeof(double));
    uint8_t *grp_k = arena_alloc(&ar, (size_t)cap_k);
    int64_t *idx_s = arena_alloc(&ar, (size_t)cap_s * sizeof(int64_t));
    double *w_s = arena_alloc(&ar, (size_t)cap_s * sizeof(double));
    double *b_s = arena_alloc(&ar, (size_t)cap_s * sizeof(double));
    double *bw_s = arena_alloc(&ar, (size_t)cap_s * sizeof(double));
    uint8_t *grp_s = arena_alloc(&ar, (size_t)cap_s);
    int64_t *idx_v = arena_alloc(&ar, (size_t)cap_v * sizeof(int64_t));
    double *b_v = arena_alloc(&ar, (size_t)cap_v * sizeof(double));
    double *pred = arena_alloc(&ar, (size_t)cap_v * nx * sizeof(double));
    double *xs = arena_alloc(&ar, (size_t)nx * n * sizeof(double));
    int64_t *st_k = bk > 1 ? arena_alloc(&ar, (size_t)(dk + 1) * sizeof(int64_t)) : NULL;
    int64_t *st_s = bs > 1 ? arena_alloc(&ar, (size_t)(ds + 1) * sizeof(int64_t)) : NULL;
    int64_t *st_v = bv > 1 ? arena_alloc(&ar, (size_t)(dv + 1) * sizeof(int64_t)) : NULL;
    uint8_t *gd_k = bk > 1 ? arena_alloc(&ar, (size_t)dk) : NULL;
    uint8_t *gd_s = bs > 1 ? arena_alloc(&ar, (size_t)ds) : NULL;
    if (!idx_k || !w_k || !grp_k || !idx_s || !w_s || !b_s || !bw_s || !grp_s || !idx_v || !b_v ||
        !pred || !xs || (bk > 1 && (!st_k || !gd_k)) || (bs > 1 && (!st_s || !gd_s)) || (bv > 1 && !st_v)) {
        rc = QN_ERR_MEM;
        goto done;
    }

    double *prof = o.profile, tmark = prof ? wall() : 0.0;
#define STAGE(i)                              \
    do {                                      \
        if (prof) {                           \
            const double t_ = wall();         \
            prof[i] += t_ - tmark;            \
            tmark = t_;                       \
        }                                     \
    } while (0)
    if (prof) memset(prof, 0, QN_STAGES * sizeof(double));

    if ((rc = draw_sample(s, bk, dk, rows, shrink, rng, idx_k, w_k, grp_k, st_k, gd_k, &rows_a)) != QN_OK) goto done;
    if ((rc = draw_sample(s, bs, ds, srows, shrink, rng, idx_s, w_s, grp_s, st_s, gd_s, &srows_a)) != QN_OK) goto done;
    if (qk_gather_targets(b, m, idx_s, srows_a, w_s, b_s, bw_s) != 0) {
        rc = QN_ERR_RANGE;
        goto done;
    }
    STAGE(QN_STAGE_DRAW);

    int64_t counts[QK_MAX_GROUPS] = {0};
    for (int64_t i = 0; i < rows_a; i++) counts[grp_k[i]]++;
    int64_t cmin = counts[0];
    for (int j = 1; j < shrink; j++) cmin = imin64(cmin, counts[j]);

    const int fused = o.allow_fused && method == QN_METHOD_EXACT && n <= QK_FUSED_MAX_N && rows_a >= n && cmin >= n;
    if (fused) {
        qn_blas_enter();
        blas1 = 1;
        const int kk = (int)k, kp = (kk + 7) / 8 * 8;
        double *grams = arena_alloc(&ar, (size_t)shrink * n * n * sizeof(double));
        double *gwork = arena_alloc(&ar, (size_t)n * n * sizeof(double));
        double *vall = arena_alloc(&ar, (size_t)nx * kk * n * sizeof(double));
        double *ev = arena_alloc(&ar, (size_t)nx * kk * sizeof(double));
        double *vpad = arena_alloc(&ar, (size_t)nx * n * kp * sizeof(double));
        double *ztz = arena_alloc(&ar, (size_t)nx * kp * kp * sizeof(double));
        double *ztb = arena_alloc(&ar, (size_t)nx * kp * sizeof(double));
        double *zk = arena_alloc(&ar, (size_t)kk * kk * sizeof(double));
        double *zb = arena_alloc(&ar, (size_t)kk * sizeof(double));
        double *coef = arena_alloc(&ar, (size_t)kk * sizeof(double));
        if (!grams || !gwork || !vall || !ev || !vpad || !ztz || !ztb || !zk || !zb || !coef) { rc = QN_ERR_MEM; goto done; }
        rc = A->dtype == QN_F32 ? qk_group_grams_f32(A->data, m, n, A->lda, idx_k, rows_a, w_k, grp_k, shrink, grams)
                                : qk_group_grams_f64(A->data, m, n, A->lda, idx_k, rows_a, w_k, grp_k, shrink, grams);
        if (rc != 0) { rc = QN_ERR_RANGE; goto done; }
        STAGE(QN_STAGE_GRAM);
        for (size_t i = 0; i < (size_t)n * n; i++) {
            double t = 0.0;
            for (int j = 0; j < shrink; j++) t += grams[(size_t)j * n * n + i];
            gwork[i] = t;
        }
        if ((rc = eigh_all(gwork, grams, n, kk, splits, vall, ev)) != QN_OK) goto done;
        STAGE(QN_STAGE_EIGH);
        for (int p = 0; p < nx; p++) pack_padded(vpad + (size_t)p * n * kp, vall + (size_t)p * kk * n, n, kk, kp);
        rc = A->dtype == QN_F32
                 ? qk_project_normal_f32(A->data, m, n, A->lda, idx_s, srows_a, w_s, bw_s, grp_s, splits, vpad, kk, kp, ztz, ztb)
                 : qk_project_normal_f64(A->data, m, n, A->lda, idx_s, srows_a, w_s, bw_s, grp_s, splits, vpad, kk, kp, ztz, ztb);
        if (rc != 0) { rc = QN_ERR_RANGE; goto done; }
        STAGE(QN_STAGE_PROJECT);
        for (int p = 0; p < nx; p++) {
            const double scale = p == 0 ? 1.0 : (double)shrink;
            for (int i = 0; i < kk; i++) {
                memcpy(zk + (size_t)i * kk, ztz + (size_t)p * kp * kp + (size_t)i * kp, (size_t)kk * sizeof(double));
                zb[i] = ztb[(size_t)p * kp + i];
            }
            if ((rc = solve_normal(zk, zb, kk, scale, o.ridge, coef)) != QN_OK) goto done;
            combine(vall + (size_t)p * kk * n, coef, kk, n, xs + (size_t)p * n);
        }
        STAGE(QN_STAGE_SOLVE);
    } else {
        double *S = arena_alloc(&ar, (size_t)rows_a * n * sizeof(double));
        double *As = arena_alloc(&ar, (size_t)srows_a * n * sizeof(double));
        if (!S || !As) { rc = QN_ERR_MEM; goto done; }
        if ((rc = gather_rows(A, idx_k, rows_a, w_k, S)) != QN_OK) goto done;
        if ((rc = gather_rows(A, idx_s, srows_a, NULL, As)) != QN_OK) goto done;
        rc = plain_solution(S, rows_a, grp_k, As, srows_a, grp_s, w_s, b_s, n, (int)k, -1, 1.0, o.ridge, method, rng, xs);
        if (rc != QN_OK) goto done;
        for (int j = 0; j < splits && rc == QN_OK; j++)
            rc = plain_solution(S, rows_a, grp_k, As, srows_a, grp_s, w_s, b_s, n, (int)k, j, root, o.ridge, method, rng,
                                xs + (size_t)(1 + j) * n);
        if (rc != QN_OK) goto done;
        STAGE(QN_STAGE_PLAIN);
    }

    if (bv > 1) {
        if ((rc = uniform_blocks(m, bv, dv, rng, idx_v, st_v, &vrows_a)) != QN_OK) goto done;
    } else {
        qn_uniform_rows(m, vrows, rng, idx_v);
    }
    if (qk_gather_targets(b, m, idx_v, vrows_a, NULL, b_v, NULL) != 0) {
        rc = QN_ERR_RANGE;
        goto done;
    }
    rc = A->dtype == QN_F32 ? qk_predict_f32(A->data, m, n, A->lda, idx_v, vrows_a, xs, nx, pred)
                            : qk_predict_f64(A->data, m, n, A->lda, idx_v, vrows_a, xs, nx, pred);
    if (rc != 0) { rc = QN_ERR_RANGE; goto done; }
    STAGE(QN_STAGE_VALIDATE);
    const int route = method == QN_METHOD_ITERATIVE ? QN_ROUTE_ITERATIVE : QN_ROUTE_EXACT;
    if (bv > 1) finish_check_draws(pred, b_v, vrows_a, st_v, dv, shrink, splits, route, check);
    else finish_check(pred, b_v, vrows, shrink, splits, route, check);
    memcpy(x, xs, (size_t)n * sizeof(double));
    STAGE(QN_STAGE_CHECK);
    rc = QN_OK;
done:
    if (blas1) qn_blas_leave();
    arena_free(&ar);
    return rc;
}


int qn_gram_atb(const qn_matrix *a, const double *b, double *gram, double *atb)
{
    if (!a || !b || !gram || !atb || a->m < 1 || a->n < 1 || a->lda < a->n) return QN_ERR_ARG;
    const int64_t m = a->m;
    const int n = (int)a->n, lda = (int)a->lda;
    if (a->n > INT_MAX / 2 || a->lda > INT_MAX) return QN_ERR_ARG;
    if (a->dtype == QN_F32 && n <= QK_GRAM_MAX_N) {
        if (qk_gram_atb_f32_f64(a->data, m, n, a->lda, b, 1, gram, atb) != 0) return QN_ERR_ARG;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) gram[(size_t)i * n + j] = gram[(size_t)j * n + i];
        return QN_OK;
    }
    const double one = 1.0, zero = 0.0;
    if (a->dtype == QN_F64) {
        if (m > INT_MAX) return QN_ERR_ARG;
        const int im = (int)m, inc = 1;
        dsyrk_("L", "N", &n, &im, &one, a->data, &lda, &zero, gram, &n);
        dgemv_("N", &n, &im, &one, a->data, &lda, b, &inc, &zero, atb, &inc);
    } else {
        const int64_t step = 32768;
        float *gf = xmalloc((size_t)n * n * sizeof(float));
        float *bf = xmalloc((size_t)step * sizeof(float));
        float *yf = xmalloc((size_t)n * sizeof(float));
        if (!gf || !bf || !yf) { free(gf); free(bf); free(yf); return QN_ERR_MEM; }
        memset(gram, 0, (size_t)n * n * sizeof(double));
        memset(atb, 0, (size_t)n * sizeof(double));
        const float fone = 1.0f, fzero = 0.0f;
        const int inc = 1;
        for (int64_t lo = 0; lo < m; lo += step) {
            const int rows = (int)imin64(step, m - lo);
            const float *chunk = (const float *)a->data + lo * a->lda;
            ssyrk_("L", "N", &n, &rows, &fone, chunk, &lda, &fzero, gf, &n);
            for (int j = 0; j < n; j++)
                for (int i = j; i < n; i++) gram[(size_t)j * n + i] += (double)gf[(size_t)j * n + i];
            for (int i = 0; i < rows; i++) bf[i] = (float)b[lo + i];
            sgemv_("N", &n, &rows, &fone, chunk, &lda, bf, &inc, &fzero, yf, &inc);
            for (int i = 0; i < n; i++) atb[i] += (double)yf[i];
        }
        free(gf); free(bf); free(yf);
    }
    mirror_upper(gram, n);
    return QN_OK;
}

int qn_solve_exact(const qn_matrix *a, const double *b, int64_t k, double ridge, double *x)
{
    if (!a || !b || !x || k < 1) return QN_ERR_ARG;
    const int n = (int)a->n;
    if (k > n) k = n;
    const int kk = (int)k;
    double *g = xmalloc((size_t)n * n * sizeof(double));
    double *atb = xmalloc((size_t)n * sizeof(double));
    double *vecs = xmalloc((size_t)kk * n * sizeof(double));
    double *ev = xmalloc((size_t)kk * sizeof(double));
    double *coef = xmalloc((size_t)kk * sizeof(double));
    int rc = QN_OK;
    if (!g || !atb || !vecs || !ev || !coef) { rc = QN_ERR_MEM; goto done; }
    if ((rc = qn_gram_atb(a, b, g, atb)) != QN_OK) goto done;
    if ((rc = eigh_top(g, n, kk, vecs, ev)) != QN_OK) goto done;
    {
        const double cutoff = n * DBL_EPSILON * (ev[0] > 0.0 ? ev[0] : 0.0);
        int keep = 0;
        while (keep < kk && ev[keep] > cutoff) keep++;
        for (int c = 0; c < keep; c++) {
            double dot = 0.0;
            for (int i = 0; i < n; i++) dot += vecs[(size_t)c * n + i] * atb[i];
            coef[c] = dot / (ev[c] + ridge);
        }
        combine(vecs, coef, keep, n, x);
    }
done:
    free(g); free(atb); free(vecs); free(ev); free(coef);
    return rc;
}
