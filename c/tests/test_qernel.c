#define _POSIX_C_SOURCE 200809L
#include <fenv.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int g_poison;
static int poison_memalign(void **p, size_t align, size_t bytes)
{
    const int rc = (posix_memalign)(p, align, bytes);
    if (rc == 0 && g_poison)
        for (size_t i = 0; i + sizeof(uint32_t) <= bytes; i += sizeof(uint32_t)) {
            const uint32_t snan = 0x7F800001u;
            memcpy((char *)*p + i, &snan, sizeof snan);
        }
    return rc;
}
#define posix_memalign poison_memalign

#include "../src/qernel.c"

#include <pthread.h>
#include <stdio.h>

#include "check_vectors.h"

static int g_checks = 0, g_fails = 0;
#define CHECK(cond, ...)                                                                  \
    do {                                                                                  \
        g_checks++;                                                                       \
        if (!(cond)) {                                                                    \
            g_fails++;                                                                    \
            printf("  FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond);                      \
            printf(__VA_ARGS__);                                                          \
            printf("\n");                                                                 \
        }                                                                                 \
    } while (0)

static double nrm(qn_rng *r)
{
    static double spare = 0.0;
    static int have = 0;
    (void)spare;
    (void)have;
    double sp = 0.0;
    int hv = 0;
    return rng_normal(r, &sp, &hv);
}

static int close_rel(double a, double b, double tol)
{
    if (isnan(a) || isnan(b)) return isnan(a) && isnan(b);
    if (isinf(a) || isinf(b)) return a == b;
    return fabs(a - b) <= tol * fmax(1.0, fmax(fabs(a), fabs(b)));
}


typedef struct {
    qn_matrix a;
    void *buf;
} mat_t;

static mat_t make_mat(int64_t m, int64_t n, int64_t pad, qn_dtype dt, double (*fill)(int64_t, int64_t, void *), void *ctx)
{
    mat_t t;
    const int64_t lda = n + pad;
    t.buf = calloc((size_t)(m * lda), dt == QN_F32 ? sizeof(float) : sizeof(double));
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++) {
            const double v = fill(i, j, ctx);
            if (dt == QN_F32) ((float *)t.buf)[i * lda + j] = (float)v;
            else ((double *)t.buf)[i * lda + j] = v;
        }
    t.a = (qn_matrix){t.buf, m, n, lda, dt};
    return t;
}

static double elem(const qn_matrix *a, int64_t i, int64_t j)
{
    return a->dtype == QN_F32 ? (double)((const float *)a->data)[i * a->lda + j] : ((const double *)a->data)[i * a->lda + j];
}

typedef struct {
    const double *d;
    int64_t n;
} dense_ctx;
static double fill_dense(int64_t i, int64_t j, void *c)
{
    const dense_ctx *x = c;
    return x->d[i * x->n + j];
}

static void orthonormal_columns(double *q, int64_t m, int64_t n, qn_rng *rng)
{
    for (int64_t j = 0; j < n; j++) {
        for (int64_t i = 0; i < m; i++) q[i * n + j] = nrm(rng);
        for (int64_t t = 0; t < j; t++) {
            double d = 0.0;
            for (int64_t i = 0; i < m; i++) d += q[i * n + t] * q[i * n + j];
            for (int64_t i = 0; i < m; i++) q[i * n + j] -= d * q[i * n + t];
        }
        double s = 0.0;
        for (int64_t i = 0; i < m; i++) s += q[i * n + j] * q[i * n + j];
        s = 1.0 / sqrt(s);
        for (int64_t i = 0; i < m; i++) q[i * n + j] *= s;
    }
}


static void test_rng(void)
{
    printf("rng\n");
    qn_rng a, b, c;
    qn_rng_seed(&a, 42);
    qn_rng_seed(&b, 42);
    qn_rng_seed(&c, 43);
    int same = 1, differs = 0;
    for (int i = 0; i < 1000; i++) {
        const uint64_t x = qn_rng_u64(&a), y = qn_rng_u64(&b), z = qn_rng_u64(&c);
        same &= x == y;
        differs |= x != z;
    }
    CHECK(same, "same seed must give the same stream");
    CHECK(differs, "different seeds must differ");
    double s = 0.0, s2 = 0.0, lo = 1.0, hi = 0.0;
    const int N = 400000;
    for (int i = 0; i < N; i++) {
        const double u = qn_rng_uniform(&a);
        s += u;
        s2 += u * u;
        lo = fmin(lo, u);
        hi = fmax(hi, u);
    }
    CHECK(lo >= 0.0 && hi < 1.0, "range [%g, %g]", lo, hi);
    CHECK(fabs(s / N - 0.5) < 0.003, "mean %g", s / N);
    CHECK(fabs(s2 / N - 1.0 / 3.0) < 0.003, "second moment %g", s2 / N);
    long hist[10] = {0};
    for (int i = 0; i < N; i++) hist[rng_below(&a, 10)]++;
    for (int i = 0; i < 10; i++) CHECK(labs(hist[i] - N / 10) < 700, "rng_below bucket %d has %ld", i, hist[i]);
    double ns = 0.0, ns2 = 0.0, sp = 0.0;
    int hv = 0;
    for (int i = 0; i < N; i++) {
        const double v = rng_normal(&a, &sp, &hv);
        ns += v;
        ns2 += v * v;
    }
    CHECK(fabs(ns / N) < 0.01 && fabs(ns2 / N - 1.0) < 0.01, "normal mean %g second moment %g", ns / N, ns2 / N);
}

static void test_sorted_uniforms(void)
{
    printf("sorted uniforms\n");
    qn_rng r;
    qn_rng_seed(&r, 7);
    const int64_t n = 1001;
    double u[1001], mean_mid = 0.0, mean_first = 0.0;
    int ok_sorted = 1, ok_range = 1;
    const int trials = 4000;
    for (int t = 0; t < trials; t++) {
        sorted_uniforms(&r, n, 5.0, u);
        for (int64_t i = 1; i < n; i++) ok_sorted &= u[i] >= u[i - 1];
        for (int64_t i = 0; i < n; i++) ok_range &= u[i] >= 0.0 && u[i] < 5.0;
        mean_mid += u[500] / 5.0;
        mean_first += u[0] / 5.0;
    }
    CHECK(ok_sorted && ok_range, "sorted %d range %d", ok_sorted, ok_range);
    CHECK(fabs(mean_mid / trials - 501.0 / 1002.0) < 0.002, "median order statistic mean %g", mean_mid / trials);
    CHECK(fabs(mean_first / trials - 1.0 / 1002.0) < 0.0005, "minimum mean %g", mean_first / trials);
    int64_t idx[50];
    qn_uniform_rows(100, 50, &r, idx);
    int ok = 1;
    for (int i = 0; i < 50; i++) ok &= idx[i] >= 0 && idx[i] < 100 && (i == 0 || idx[i] >= idx[i - 1]);
    CHECK(ok, "uniform rows sorted and in range");
    long hist[4] = {0};
    for (int t = 0; t < 2000; t++) {
        qn_uniform_rows(4, 25, &r, idx);
        for (int i = 0; i < 25; i++) hist[idx[i]]++;
    }
    for (int i = 0; i < 4; i++) CHECK(labs(hist[i] - 12500) < 450, "uniform row %d drawn %ld times", i, hist[i]);
}

static void test_groups(void)
{
    printf("balanced groups\n");
    qn_rng r;
    qn_rng_seed(&r, 3);
    uint8_t g[1003];
    for (int shrink = 2; shrink <= 16; shrink += 7) {
        for (int64_t count = 1; count <= 1003; count += 334) {
            balanced_groups(g, count, shrink, &r);
            int64_t c[16] = {0};
            for (int64_t i = 0; i < count; i++) c[g[i]]++;
            int64_t lo = c[0], hi = c[0];
            for (int j = 0; j < shrink; j++) lo = imin64(lo, c[j]), hi = imax64(hi, c[j]);
            CHECK(hi - lo <= 1, "shrink %d count %ld sizes %ld..%ld", shrink, (long)count, (long)lo, (long)hi);
        }
    }
    balanced_groups(g, 1000, 4, &r);
    int runs = 0;
    for (int i = 1; i < 1000; i++) runs += g[i] != g[i - 1];
    CHECK(runs > 600, "groups look unshuffled (%d changes)", runs);
    int period = 0;
    for (int i = 4; i < 1000; i++) period += g[i] == g[i - 4];
    CHECK(period > 150 && period < 350, "groups repeat with the unshuffled period 4 (%d of 996 equal)", period);
}

typedef struct {
    int64_t seed;
    double scale;
} rowctx;
static double fill_rows_scaled(int64_t i, int64_t j, void *c)
{
    (void)c;
    return (double)((i * 31 + j * 17) % 23 - 11) * (1.0 + (double)(i % 7));
}

static void test_sampler(qn_dtype dt)
{
    printf("sampler (%s)\n", dt == QN_F32 ? "float32" : "float64");
    const int64_t m = 700, n = 9;
    mat_t t = make_mat(m, n, 3, dt, fill_rows_scaled, NULL);
    qn_sampler *s;
    CHECK(qn_sampler_new(&t.a, &s) == QN_OK, "new");
    double cum = 0.0;
    int ok_norms = 1, ok_cdf = 1;
    for (int64_t i = 0; i < m; i++) {
        double nn = 0.0;
        for (int64_t j = 0; j < n; j++) nn += elem(&t.a, i, j) * elem(&t.a, i, j);
        cum += nn;
        ok_norms &= close_rel(s->norms[i], nn, 1e-6);
        ok_cdf &= close_rel(s->cdf[i], cum, 1e-6);
    }
    CHECK(ok_norms, "row norms");
    CHECK(ok_cdf, "running sum");
    CHECK(close_rel(qn_sampler_fro_sq(s), cum, 1e-6), "fro_sq");
    qn_rng r;
    qn_rng_seed(&r, 11);
    const int64_t N = 300000;
    int64_t *idx = malloc(N * sizeof(int64_t));
    double *prob = malloc(N * sizeof(double));
    CHECK(qn_sample_rows(s, N, &r, idx, prob) == QN_OK, "draw");
    long *hist = calloc(m, sizeof(long));
    int sorted = 1, probs_ok = 1;
    for (int64_t i = 0; i < N; i++) {
        hist[idx[i]]++;
        sorted &= i == 0 || idx[i] >= idx[i - 1];
        probs_ok &= close_rel(prob[i], s->norms[idx[i]] / s->fro_sq, 1e-12);
    }
    CHECK(sorted, "draws are in increasing order");
    CHECK(probs_ok, "returned probabilities are norm / fro_sq");
    double chi = 0.0;
    int bins = 0;
    for (int64_t i = 0; i < m; i++) {
        const double e = N * s->norms[i] / s->fro_sq;
        if (e >= 20) {
            chi += (hist[i] - e) * (hist[i] - e) / e;
            bins++;
        }
    }
    CHECK(chi < bins + 6.0 * sqrt(2.0 * bins), "chi-square %g on %d bins", chi, bins);
    free(idx); free(prob); free(hist);
    CHECK(qn_sample_rows(s, -1, &r, NULL, NULL) == QN_ERR_ARG, "negative count");
    qn_sampler_free(s);
    qn_matrix zero = t.a;
    mat_t z = make_mat(5, 3, 0, dt, fill_rows_scaled, NULL);
    memset(z.buf, 0, (size_t)(5 * 3) * (dt == QN_F32 ? 4 : 8));
    CHECK(qn_sampler_new(&z.a, &s) == QN_ERR_ZERO, "all-zero matrix");
    zero.n = 0;
    CHECK(qn_sampler_new(&zero, &s) == QN_ERR_ARG, "no columns");
    free(z.buf);
    free(t.buf);
}

static void test_buckets(void)
{
    printf("bucket table\n");
    const int64_t m = 200000, n = 3;
    mat_t t = make_mat(m, n, 0, QN_F32, fill_rows_scaled, NULL);
    qn_sampler *s;
    CHECK(qn_sampler_new(&t.a, &s) == QN_OK, "new");
    qn_rng r;
    qn_rng_seed(&r, 5);
    const int64_t N = 50000;
    double *u = malloc(N * sizeof(double));
    int64_t *i1 = malloc(N * sizeof(int64_t)), *i2 = malloc(N * sizeof(int64_t));
    double *p1 = malloc(N * sizeof(double)), *p2 = malloc(N * sizeof(double));
    sorted_uniforms(&r, N, s->fro_sq, u);
    const int64_t nb = m / 8;
    const double scale = (double)nb / s->fro_sq;
    uint32_t *tab = malloc((nb + 1) * sizeof(uint32_t));
    CHECK(qk_build_buckets(s->cdf, m, nb, scale, tab) == 0, "build");
    CHECK(qk_sample_rows(s->cdf, s->norms, m, u, N, s->fro_sq, i1, p1) == 0, "plain");
    CHECK(qk_sample_rows_bucketed(s->cdf, s->norms, m, tab, nb, scale, u, N, s->fro_sq, i2, p2) == 0, "bucketed");
    CHECK(memcmp(i1, i2, N * sizeof(int64_t)) == 0 && memcmp(p1, p2, N * sizeof(double)) == 0, "same rows and probabilities");
    CHECK(s->buckets == NULL, "no table before any draw");
    int64_t *ix = malloc(N * sizeof(int64_t));
    double *px = malloc(N * sizeof(double));
    CHECK(qn_sample_rows(s, N, &r, ix, px) == QN_OK, "draw 1");
    CHECK(s->buckets == NULL, "table is lazy");
    CHECK(qn_sample_rows(s, N, &r, ix, px) == QN_OK, "draw 2");
    CHECK(s->buckets != NULL, "table built after %ld draws", (long)s->draws_seen);
    int ok = 1;
    for (int64_t i = 0; i < N; i++) ok &= ix[i] >= 0 && ix[i] < m && close_rel(px[i], s->norms[ix[i]] / s->fro_sq, 1e-12);
    CHECK(ok, "draws through the table are valid");
    free(u); free(i1); free(i2); free(p1); free(p2); free(tab); free(ix); free(px);
    qn_sampler_free(s);
    free(t.buf);
}

static void known_sketch(double *s, int r, int n, int rank, const double *sig, double *vtrue, qn_rng *rng)
{
    double *q = malloc((size_t)r * rank * sizeof(double)), *v = malloc((size_t)n * rank * sizeof(double));
    orthonormal_columns(q, r, rank, rng);
    orthonormal_columns(v, n, rank, rng);
    for (int i = 0; i < r; i++)
        for (int j = 0; j < n; j++) {
            double a = 0.0;
            for (int t = 0; t < rank; t++) a += q[(size_t)i * rank + t] * sig[t] * v[(size_t)j * rank + t];
            s[(size_t)i * n + j] = a;
        }
    for (int t = 0; t < rank; t++)
        for (int j = 0; j < n; j++) vtrue[(size_t)t * n + j] = v[(size_t)j * rank + t];
    free(q); free(v);
}

static double subspace_sine(const double *est, const double *truth, int kk, int n)
{
    double worst = 0.0;
    for (int c = 0; c < kk; c++) {
        double *res = malloc((size_t)n * sizeof(double));
        memcpy(res, truth + (size_t)c * n, (size_t)n * sizeof(double));
        for (int e = 0; e < kk; e++) {
            double d = 0.0;
            for (int j = 0; j < n; j++) d += est[(size_t)e * n + j] * truth[(size_t)c * n + j];
            for (int j = 0; j < n; j++) res[j] -= d * est[(size_t)e * n + j];
        }
        double nn = 0.0;
        for (int j = 0; j < n; j++) nn += res[j] * res[j];
        worst = fmax(worst, sqrt(nn));
        free(res);
    }
    return worst;
}

static void test_top_subspace(void)
{
    printf("top subspace (exact tall, exact wide, rank-deficient wide, iterative)\n");
    qn_rng rng;
    qn_rng_seed(&rng, 21);
    double sig[40] = {50, 30, 18, 11, 6, 3.5, 2, 1};
    double slow[40];
    for (int i = 0; i < 40; i++) slow[i] = 100.0 * pow(0.9, i);
    struct { int r, n, rank, want; qn_method method; const char *name; double sine_tol; } cases[] = {
        {300, 40, 8, 4, QN_METHOD_EXACT, "tall exact", 1e-9},
        {40, 300, 8, 4, QN_METHOD_EXACT, "wide exact", 1e-8},
        {6, 120, 3, 4, QN_METHOD_EXACT, "wide rank-deficient (SVD fallback)", 1e-8},
        {500, 200, 8, 4, QN_METHOD_ITERATIVE, "tall iterative", 1e-3},
        {120, 400, 8, 4, QN_METHOD_ITERATIVE, "wide iterative", 1e-3},
        {400, 300, 40, 4, QN_METHOD_ITERATIVE, "slow spectrum, iterative", 2e-2},
    };
    for (unsigned c = 0; c < sizeof cases / sizeof *cases; c++) {
        const int r = cases[c].r, n = cases[c].n, rank = cases[c].rank;
        double *s = malloc((size_t)r * n * sizeof(double)), *vt = malloc((size_t)rank * n * sizeof(double));
        const double *spec = rank == 40 ? slow : sig;
        known_sketch(s, r, n, rank, spec, vt, &rng);
        const int want = cases[c].want;
        double *vecs = malloc((size_t)want * n * sizeof(double)), sg[8];
        const int check_sig = rank >= want;
        int kk = 0;
        CHECK(top_subspace(s, r, n, want, cases[c].method, &rng, &kk, vecs, sg) == QN_OK, "%s", cases[c].name);
        CHECK(kk == want, "%s: kk %d", cases[c].name, kk);
        const double sine = subspace_sine(vecs, vt, kk < rank ? kk : rank, n);
        CHECK(sine < cases[c].sine_tol, "%s: sine of the largest principal angle %g", cases[c].name, sine);
        int sig_ok = 1;
        for (int i = 0; i < (check_sig ? kk : rank); i++)
            sig_ok &= close_rel(sg[i], spec[i], cases[c].method == QN_METHOD_EXACT ? 1e-8 : (rank == 40 ? 5e-2 : 1e-3));
        CHECK(sig_ok, "%s: singular values %g %g %g %g", cases[c].name, sg[0], sg[1], sg[2], sg[3 < kk ? 3 : kk - 1]);
        printf("    %-38s sine %.2e\n", cases[c].name, sine);
        double worst = 0.0;
        for (int a = 0; a < kk; a++)
            for (int b = 0; b <= a; b++) {
                double d = 0.0;
                for (int j = 0; j < n; j++) d += vecs[(size_t)a * n + j] * vecs[(size_t)b * n + j];
                worst = fmax(worst, fabs(d - (a == b)));
            }
        CHECK(worst < 1e-9, "%s: orthonormality %g", cases[c].name, worst);
        free(s); free(vt); free(vecs);
    }
    double s2[3 * 5];
    for (int i = 0; i < 15; i++) s2[i] = nrm(&rng);
    double v2[3 * 5], g2[3];
    int kk2 = 0;
    CHECK(top_subspace(s2, 3, 5, 9, QN_METHOD_EXACT, &rng, &kk2, v2, g2) == QN_OK && kk2 == 3, "k clipped to rows (%d)", kk2);
}

static void test_solve_normal(void)
{
    printf("small least squares\n");
    double a[9] = {4, 1, 0, 1, 3, 1, 0, 1, 2}, y[3] = {1, 2, 3}, c[3];
    CHECK(solve_normal(a, y, 3, 1.0, 0.0, c) == QN_OK, "solve");
    double res = 0.0;
    for (int i = 0; i < 3; i++) {
        double t = -y[i];
        for (int j = 0; j < 3; j++) t += a[i * 3 + j] * c[j];
        res = fmax(res, fabs(t));
    }
    CHECK(res < 1e-12, "residual %g", res);
    CHECK(solve_normal(a, y, 3, 2.0, 0.5, c) == QN_OK, "solve scaled");
    res = 0.0;
    for (int i = 0; i < 3; i++) {
        double t = -2.0 * y[i];
        for (int j = 0; j < 3; j++) t += (2.0 * a[i * 3 + j] + (i == j ? 0.5 : 0.0)) * c[j];
        res = fmax(res, fabs(t));
    }
    CHECK(res < 1e-12, "scaled residual %g", res);
    double d[4] = {1, 1, 1, 1}, e[2] = {2, 2}, ce[2];
    CHECK(solve_normal(d, e, 2, 1.0, 0.0, ce) == QN_OK, "singular solve");
    CHECK(close_rel(ce[0], 1.0, 1e-10) && close_rel(ce[1], 1.0, 1e-10), "minimum norm (%g, %g)", ce[0], ce[1]);
}

static void compare_vector(const char *name, const qn_check *ck_in, const double *exp, const double *tols, const double *losses,
                           const int *trusted, const long long *rows)
{
    const qn_check ck = *ck_in;
    const double got[6] = {ck.spread, ck.spread_se, ck.rel_residual, ck.excess, ck.excess_se, ck.loss_sd};
    const char *what[6] = {"spread", "spread_se", "rel_residual", "excess", "excess_se", "loss_sd"};
    for (int i = 0; i < 6; i++) CHECK(close_rel(got[i], exp[i], 1e-10), "%s %s: got %.15g expected %.15g", name, what[i], got[i], exp[i]);
    for (int i = 0; i < 8; i++) {
        CHECK(qn_check_trusted(&ck, tols[i], 2.0, losses[i]) == trusted[i], "%s trusted[%d]", name, i);
        CHECK(qn_check_rows_needed(&ck, 1000, tols[i], 2.0, 1.25, losses[i]) == rows[i], "%s rows_needed[%d]: got %lld expected %lld",
              name, i, (long long)qn_check_rows_needed(&ck, 1000, tols[i], 2.0, 1.25, losses[i]), rows[i]);
    }
}

static void run_vector(const char *name, const double *pred, const double *b, int g, int splits, int shrink,
                       const double *exp, const double *tols, const double *losses, const int *trusted, const long long *rows)
{
    qn_check ck = {0};
    finish_check(pred, b, g, shrink, splits, QN_ROUTE_EXACT, &ck);
    compare_vector(name, &ck, exp, tols, losses, trusted, rows);
}

static void run_vector_draws(const char *name, const double *pred, const double *b, int g, int draws, const long long *starts_ll,
                             int splits, int shrink, const double *exp, const double *tols, const double *losses, const int *trusted,
                             const long long *rows)
{
    int64_t *starts = malloc((size_t)(draws + 1) * sizeof *starts);
    for (int c = 0; c <= draws; c++) starts[c] = starts_ll[c];
    qn_check ck = {0};
    finish_check_draws(pred, b, g, starts, draws, shrink, splits, QN_ROUTE_EXACT, &ck);
    compare_vector(name, &ck, exp, tols, losses, trusted, rows);
    CHECK(ck.val_draws == draws, "%s: %lld draws counted, expected %d", name, (long long)ck.val_draws, draws);
    qn_check plain = {0};
    finish_check(pred, b, g, shrink, splits, QN_ROUTE_EXACT, &plain);
    if (!strcmp(name, "cv_g") || !strcmp(name, "cv_h"))
        CHECK(fabs(plain.spread_se - ck.spread_se) > 0.2 * ck.spread_se, "%s: row-level se %.6g vs draw-level %.6g", name, plain.spread_se,
              ck.spread_se);
    free(starts);
}

static void test_check_against_python(void)
{
    printf("check statistics against the Python implementation\n");
    run_vector("cv_a", cv_a_pred, cv_a_b, cv_a_G, cv_a_SPLITS, cv_a_SHRINK, cv_a_exp, cv_a_tol, cv_a_loss, cv_a_trusted, cv_a_rows);
    run_vector("cv_b", cv_b_pred, cv_b_b, cv_b_G, cv_b_SPLITS, cv_b_SHRINK, cv_b_exp, cv_b_tol, cv_b_loss, cv_b_trusted, cv_b_rows);
    run_vector("cv_c", cv_c_pred, cv_c_b, cv_c_G, cv_c_SPLITS, cv_c_SHRINK, cv_c_exp, cv_c_tol, cv_c_loss, cv_c_trusted, cv_c_rows);
    run_vector("cv_d", cv_d_pred, cv_d_b, cv_d_G, cv_d_SPLITS, cv_d_SHRINK, cv_d_exp, cv_d_tol, cv_d_loss, cv_d_trusted, cv_d_rows);
    run_vector("cv_e", cv_e_pred, cv_e_b, cv_e_G, cv_e_SPLITS, cv_e_SHRINK, cv_e_exp, cv_e_tol, cv_e_loss, cv_e_trusted, cv_e_rows);
    run_vector("cv_f", cv_f_pred, cv_f_b, cv_f_G, cv_f_SPLITS, cv_f_SHRINK, cv_f_exp, cv_f_tol, cv_f_loss, cv_f_trusted, cv_f_rows);
    CHECK(cv_e_exp[5] > 0.1 && cv_f_exp[5] > 0.05, "the vectors must exercise a positive loss_sd");

    printf("check statistics over draws of blocks, against the Python implementation\n");
    run_vector_draws("cv_g", cv_g_pred, cv_g_b, cv_g_G, cv_g_DRAWS, cv_g_starts, cv_g_SPLITS, cv_g_SHRINK, cv_g_exp, cv_g_tol, cv_g_loss, cv_g_trusted, cv_g_rows);
    run_vector_draws("cv_h", cv_h_pred, cv_h_b, cv_h_G, cv_h_DRAWS, cv_h_starts, cv_h_SPLITS, cv_h_SHRINK, cv_h_exp, cv_h_tol, cv_h_loss, cv_h_trusted, cv_h_rows);
    run_vector_draws("cv_i", cv_i_pred, cv_i_b, cv_i_G, cv_i_DRAWS, cv_i_starts, cv_i_SPLITS, cv_i_SHRINK, cv_i_exp, cv_i_tol, cv_i_loss, cv_i_trusted, cv_i_rows);
    CHECK(cv_g_exp[5] > 0.1, "the block vectors must exercise a positive loss_sd");
    CHECK(cv_g_starts[cv_g_DRAWS] == cv_g_G && cv_g_starts[cv_g_DRAWS] - cv_g_starts[cv_g_DRAWS - 1] == 3, "cv_g ends in a short block");

    struct { const char *nm; const double *pred, *b; int g, splits, shrink; } one[] = {
        {"cv_a", cv_a_pred, cv_a_b, cv_a_G, cv_a_SPLITS, cv_a_SHRINK}, {"cv_c", cv_c_pred, cv_c_b, cv_c_G, cv_c_SPLITS, cv_c_SHRINK},
        {"cv_e", cv_e_pred, cv_e_b, cv_e_G, cv_e_SPLITS, cv_e_SHRINK}, {"cv_f", cv_f_pred, cv_f_b, cv_f_G, cv_f_SPLITS, cv_f_SHRINK}};
    for (size_t t = 0; t < sizeof one / sizeof one[0]; t++) {
        const int g = one[t].g;
        int64_t *starts = malloc((size_t)(g + 1) * sizeof *starts);
        for (int c = 0; c <= g; c++) starts[c] = c;
        qn_check pl = {0}, dr = {0};
        finish_check(one[t].pred, one[t].b, g, one[t].shrink, one[t].splits, QN_ROUTE_EXACT, &pl);
        finish_check_draws(one[t].pred, one[t].b, g, starts, g, one[t].shrink, one[t].splits, QN_ROUTE_EXACT, &dr);
        const double a[6] = {pl.spread, pl.spread_se, pl.rel_residual, pl.excess, pl.excess_se, pl.loss_sd};
        const double d[6] = {dr.spread, dr.spread_se, dr.rel_residual, dr.excess, dr.excess_se, dr.loss_sd};
        for (int i = 0; i < 6; i++) CHECK(close_rel(a[i], d[i], 1e-10), "%s one row per draw, stat %d: plain %.15g, draws %.15g", one[t].nm, i, a[i], d[i]);
        free(starts);
    }

    {
        const int g = cv_g_G, nx = 1 + cv_g_SPLITS;
        int64_t starts[cv_g_DRAWS + 1];
        for (int c = 0; c <= cv_g_DRAWS; c++) starts[c] = cv_g_starts[c];
        double sums[QK_CHECK_Q], devs[QK_CHECK_Q], rf = 0.0;
        CHECK(qk_check_moments_draws(cv_g_pred, cv_g_b, g, starts, cv_g_DRAWS, nx, 4, sums, devs, &rf) == 0, "the block vector is accepted");
        int64_t bad[cv_g_DRAWS + 1];
        memcpy(bad, starts, sizeof bad);
        bad[5] = bad[4];
        CHECK(qk_check_moments_draws(cv_g_pred, cv_g_b, g, bad, cv_g_DRAWS, nx, 4, sums, devs, &rf) == -3, "an empty draw is refused");
        memcpy(bad, starts, sizeof bad);
        bad[7] = bad[8] + 1;
        CHECK(qk_check_moments_draws(cv_g_pred, cv_g_b, g, bad, cv_g_DRAWS, nx, 4, sums, devs, &rf) == -3, "decreasing starts are refused");
        CHECK(qk_check_moments_draws(cv_g_pred, cv_g_b, g - 1, starts, cv_g_DRAWS, nx, 4, sums, devs, &rf) == -3, "starts[g] != rows is refused");
        memcpy(bad, starts, sizeof bad);
        bad[0] = 1;
        CHECK(qk_check_moments_draws(cv_g_pred, cv_g_b, g, bad, cv_g_DRAWS, nx, 4, sums, devs, &rf) == -3, "starts[0] != 0 is refused");
        CHECK(qk_check_moments_draws(cv_g_pred, cv_g_b, g, starts, cv_g_DRAWS, QK_MAX_GROUPS + 2, 4, sums, devs, &rf) == -3, "too many shares are refused");
        CHECK(qk_check_moments_draws(cv_g_pred, cv_g_b, g, starts, cv_g_DRAWS, nx, 0, sums, devs, &rf) == -3, "shrink 0 is refused");
        CHECK(qk_check_moments_draws(cv_g_pred, cv_g_b, g, NULL, cv_g_DRAWS, nx, 4, sums, devs, &rf) == -3, "no starts is refused");
        CHECK(qk_check_moments_draws(cv_g_pred, cv_g_b, g, starts, g + 1, nx, 4, sums, devs, &rf) == -3, "more draws than rows is refused");
        qn_check ck = {0};
        finish_check_draws(cv_g_pred, cv_g_b, g, bad, cv_g_DRAWS, 4, cv_g_SPLITS, QN_ROUTE_EXACT, &ck);
        CHECK(isinf(ck.spread) && isinf(ck.spread_se), "a refused kernel call leaves an untrusted check");
    }
}


static double fill_heavy(int64_t i, int64_t j, void *c)
{
    (void)c;
    const double scale = exp(1.2 * sin((double)(i * 7919 % 1009)) * 2.0);
    return scale * (double)(((i * 31 + j * 17 + i * j) % 29) - 14) / 7.0 * (1.0 + 0.3 * (double)(j % 3));
}

static void test_weights(void)
{
    printf("importance weights\n");
    const int64_t m = 5000, n = 6;
    mat_t t = make_mat(m, n, 2, QN_F64, fill_heavy, NULL);
    qn_sampler *s;
    CHECK(qn_sampler_new(&t.a, &s) == QN_OK, "sampler");
    qn_rng rng;
    qn_rng_seed(&rng, 12);
    double *ata = calloc(n * n, sizeof(double));
    for (int64_t r = 0; r < m; r++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) ata[i * n + j] += elem(&t.a, r, i) * elem(&t.a, r, j);
    double fro = 0.0;
    for (int64_t i = 0; i < n; i++) fro += ata[i * n + i];
    for (int64_t count = 200; count <= 50000; count *= 5) {
        int64_t *idx = malloc(count * sizeof(int64_t));
        double *w = malloc(count * sizeof(double)), est[36] = {0};
        CHECK(draw_weighted(s, count, &rng, idx, w) == QN_OK, "draw");
        double trace = 0.0;
        for (int64_t q = 0; q < count; q++) {
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++) est[i * n + j] += w[q] * w[q] * elem(&t.a, idx[q], i) * elem(&t.a, idx[q], j);
            for (int64_t i = 0; i < n; i++) trace += w[q] * w[q] * elem(&t.a, idx[q], i) * elem(&t.a, idx[q], i);
        }
        CHECK(close_rel(trace, fro, 1e-9), "count %ld: sum w^2 |a|^2 = %.12g, |A|_F^2 = %.12g", (long)count, trace, fro);
        double err = 0.0, ref = 0.0;
        for (int64_t i = 0; i < n * n; i++) err += (est[i] - ata[i]) * (est[i] - ata[i]), ref += ata[i] * ata[i];
        const double rel = sqrt(err / ref);
        CHECK(rel < 4.0 / sqrt((double)count), "count %ld: relative error of the sampled Gram %g", (long)count, rel);
        free(idx); free(w);
    }
    free(ata);
    qn_sampler_free(s);
    free(t.buf);
}


typedef struct {
    const double *q, *sig;
    int64_t n;
} orth_ctx;
static double fill_orth(int64_t i, int64_t j, void *c)
{
    const orth_ctx *o = c;
    return o->q[i * o->n + j] * o->sig[j];
}

static void test_exact_solve(qn_dtype dt, int64_t pad)
{
    printf("exact solve (%s, row stride n + %ld)\n", dt == QN_F32 ? "float32" : "float64", (long)pad);
    qn_rng rng;
    qn_rng_seed(&rng, 99);
    const int64_t m = 3000, n = 8;
    double *q = malloc(m * n * sizeof(double)), *b = malloc(m * sizeof(double));
    const double sig[8] = {9, 7, 5.5, 4, 3, 2, 1.5, 1};
    orthonormal_columns(q, m, n, &rng);
    orth_ctx oc = {q, sig, n};
    mat_t t = make_mat(m, n, pad, dt, fill_orth, &oc);
    for (int64_t i = 0; i < m; i++) b[i] = nrm(&rng);
    double qb[8];
    for (int j = 0; j < n; j++) {
        double d = 0.0;
        for (int64_t i = 0; i < m; i++) d += elem(&t.a, i, j) * b[i] / sig[j];
        qb[j] = d;
    }
    const int ks[] = {1, 3, 8, 12};
    const double ridges[] = {0.0, 0.7};
    for (unsigned ki = 0; ki < 4; ki++)
        for (unsigned ri = 0; ri < 2; ri++) {
            double x[8];
            CHECK(qn_solve_exact(&t.a, b, ks[ki], ridges[ri], x) == QN_OK, "k=%d", ks[ki]);
            const int kk = ks[ki] < 8 ? ks[ki] : 8;
            double worst = 0.0;
            for (int j = 0; j < n; j++) {
                const double want = j < kk ? sig[j] * qb[j] / (sig[j] * sig[j] + ridges[ri]) : 0.0;
                worst = fmax(worst, fabs(x[j] - want));
            }
            const double tol = dt == QN_F32 ? 2e-4 : 1e-9;
            CHECK(worst < tol, "k=%d ridge=%g: worst coefficient error %g", ks[ki], ridges[ri], worst);
        }
    free(q); free(b); free(t.buf);
}

static void test_gram(void)
{
    printf("Gram and A^T b (C kernel, float32 BLAS chunks, float64 BLAS)\n");
    qn_rng rng;
    qn_rng_seed(&rng, 5);
    const int widths[] = {5, 33, 300};
    for (int w = 0; w < 3; w++)
        for (int dti = 0; dti < 2; dti++) {
            const qn_dtype dt = dti ? QN_F64 : QN_F32;
            const int64_t m = w == 2 ? 2500 : 4000, n = widths[w];
            double *d = malloc(m * n * sizeof(double)), *b = malloc(m * sizeof(double));
            for (int64_t i = 0; i < m * n; i++) d[i] = nrm(&rng);
            for (int64_t i = 0; i < m; i++) b[i] = nrm(&rng);
            dense_ctx dc = {d, n};
            mat_t t = make_mat(m, n, 3, dt, fill_dense, &dc);
            double *g = malloc(n * n * sizeof(double)), *c = malloc(n * sizeof(double));
            CHECK(qn_gram_atb(&t.a, b, g, c) == QN_OK, "gram n=%ld", (long)n);
            double worst = 0.0, worst_c = 0.0, scale = 0.0;
            for (int64_t i = 0; i < n; i++) {
                for (int64_t j = 0; j < n; j++) {
                    double ref = 0.0;
                    for (int64_t r = 0; r < m; r++) ref += elem(&t.a, r, i) * elem(&t.a, r, j);
                    worst = fmax(worst, fabs(g[i * n + j] - ref));
                    scale = fmax(scale, fabs(ref));
                }
                double refc = 0.0;
                for (int64_t r = 0; r < m; r++) refc += elem(&t.a, r, i) * b[r];
                worst_c = fmax(worst_c, fabs(c[i] - refc));
            }
            const double tol = (dt == QN_F32 ? 2e-5 : 1e-12) * scale;
            CHECK(worst < tol, "%s n=%ld gram error %g (tolerance %g)", dt == QN_F32 ? "f32" : "f64", (long)n, worst, tol);
            CHECK(worst_c < tol * 3, "%s n=%ld A^T b error %g", dt == QN_F32 ? "f32" : "f64", (long)n, worst_c);
            free(d); free(b); free(g); free(c); free(t.buf);
        }
}

static void test_gram_reads_only_what_blas_wrote(void)
{
    printf("Gram of a wide float32 matrix reads only what BLAS wrote\n");
    qn_rng rng;
    qn_rng_seed(&rng, 17);
    const int64_t m = 33000, n = 260;
    float *buf = malloc((size_t)(m * n) * sizeof(float));
    double *b = malloc((size_t)m * sizeof(double)), *g1 = malloc((size_t)(n * n) * sizeof(double)), *g2 = malloc((size_t)(n * n) * sizeof(double));
    double *c1 = malloc((size_t)n * sizeof(double)), *c2 = malloc((size_t)n * sizeof(double));
    for (int64_t i = 0; i < m * n; i++) buf[i] = (float)nrm(&rng);
    for (int64_t i = 0; i < m; i++) b[i] = nrm(&rng);
    const qn_matrix a = {buf, m, n, n, QN_F32};
    g_poison = 0;
    CHECK(qn_gram_atb(&a, b, g1, c1) == QN_OK, "gram without poison");
    g_poison = 1;
    feclearexcept(FE_ALL_EXCEPT);
    const int rc = qn_gram_atb(&a, b, g2, c2);
    const int invalid = fetestexcept(FE_INVALID);
    g_poison = 0;
    CHECK(rc == QN_OK, "gram with poisoned allocations");
    CHECK(!invalid, "the exact Gram raised the invalid-operation flag: it read floats that nothing had written");
    CHECK(memcmp(g1, g2, (size_t)(n * n) * sizeof(double)) == 0 && memcmp(c1, c2, (size_t)n * sizeof(double)) == 0,
          "the Gram and A^T b depend on what the allocations held");
    free(buf); free(b); free(g1); free(g2); free(c1); free(c2);
}

static int g_fake_in, g_fake_out;
static void fake_enter(void) { g_fake_in++; }
static void fake_leave(void) { g_fake_out++; }

static void test_blas_guard_sharing(void)
{
    printf("BLAS guard: its own counter, or another library's once shared\n");
    const int have = openblas_set_num_threads && openblas_get_num_threads;
    CHECK(g_blas_depth == 0, "a section is open at the start");
    const int64_t enters = g_blas_enters;
    qn_blas_enter();
    qn_blas_enter();
    CHECK(g_blas_depth == (have ? 2 : 0), "nested sections are counted: depth %d", g_blas_depth);
    qn_blas_leave();
    qn_blas_leave();
    CHECK(g_blas_depth == 0, "depth %d after the sections ended", g_blas_depth);
    CHECK(g_blas_enters == enters + (have ? 2 : 0), "own enters %ld", (long)(g_blas_enters - enters));

    qn_blas_share(fake_enter, fake_leave);
    qn_blas_enter();
    qn_blas_enter();
    qn_blas_leave();
    qn_blas_leave();
    CHECK(g_fake_in == 2 && g_fake_out == 2, "the shared guard saw %d enters and %d leaves", g_fake_in, g_fake_out);
    CHECK(g_blas_depth == 0 && g_blas_enters == enters + (have ? 2 : 0), "a shared section was counted here too");

    qn_blas_share(NULL, NULL);
    qn_blas_enter();
    qn_blas_leave();
    CHECK(g_fake_in == 2 && g_fake_out == 2, "after share(NULL, NULL) the calls still went to the other guard");
    CHECK(g_blas_enters == enters + (have ? 3 : 0) && g_blas_depth == 0, "the own guard is back: enters %ld", (long)(g_blas_enters - enters));
}


typedef struct {
    double *u, *v, *s;
    int rank;
    int64_t n;
    qn_rng *rng;
    double noise;
} lowrank_ctx;
static double fill_lowrank(int64_t i, int64_t j, void *c)
{
    lowrank_ctx *x = c;
    double a = 0.0;
    for (int t = 0; t < x->rank; t++) a += x->u[i * x->rank + t] * x->s[t] * x->v[j * x->rank + t];
    return a + x->noise * nrm(x->rng);
}

typedef struct {
    mat_t t;
    double *b, *x_star;
    int64_t m, n;
} problem_t;

static problem_t make_problem(int64_t m, int64_t n, int rank, const double *s, double noise, double target_noise, qn_dtype dt,
                              uint64_t seed)
{
    qn_rng rng;
    qn_rng_seed(&rng, seed);
    double *u = malloc(m * rank * sizeof(double)), *v = malloc(n * rank * sizeof(double));
    for (int64_t i = 0; i < m * rank; i++) u[i] = nrm(&rng);
    orthonormal_columns(v, n, rank, &rng);
    lowrank_ctx lc = {u, v, (double *)s, rank, n, &rng, noise};
    problem_t p;
    p.t = make_mat(m, n, 0, dt, fill_lowrank, &lc);
    p.m = m;
    p.n = n;
    p.x_star = malloc(n * sizeof(double));
    p.b = malloc(m * sizeof(double));
    for (int64_t j = 0; j < n; j++) {
        double a = 0.0;
        for (int t = 0; t < rank; t++) a += v[j * rank + t] * nrm(&rng) / s[t];
        p.x_star[j] = a;
    }
    for (int64_t i = 0; i < m; i++) {
        double a = 0.0;
        for (int64_t j = 0; j < n; j++) a += elem(&p.t.a, i, j) * p.x_star[j];
        p.b[i] = a + target_noise * nrm(&rng);
    }
    free(u); free(v);
    return p;
}

static double loss(const problem_t *p, const double *x)
{
    double acc = 0.0;
    for (int64_t i = 0; i < p->m; i++) {
        double a = -p->b[i];
        for (int64_t j = 0; j < p->n; j++) a += elem(&p->t.a, i, j) * x[j];
        acc += a * a;
    }
    return acc;
}

static double pred_dist(const problem_t *p, const double *x, const double *y)
{
    double acc = 0.0;
    for (int64_t i = 0; i < p->m; i++) {
        double a = 0.0;
        for (int64_t j = 0; j < p->n; j++) a += elem(&p->t.a, i, j) * (x[j] - y[j]);
        acc += a * a;
    }
    return acc;
}

static void test_ridge_matches_exact(void)
{
    printf("ridge: sampled answer against the exact ridge answer, solve_rows != rows\n");
    const double s[6] = {14, 11, 8, 6, 4.5, 3};
    const int64_t m = 120000, n = 30;
    problem_t p = make_problem(m, n, 6, s, 0.05, 0.4, QN_F32, 8);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    const double ridge = 2.0 * 9.0 * (double)m;
    double *xe = malloc(n * sizeof(double)), *xr = malloc(n * sizeof(double)), *xs = malloc(n * sizeof(double));
    CHECK(qn_solve_exact(&p.t.a, p.b, 6, ridge, xe) == QN_OK, "exact ridge");
    CHECK(qn_solve_exact(&p.t.a, p.b, 6, 0.0, xr) == QN_OK, "exact plain");
    const double rho = loss(&p, xe);
    qn_query_opts o;
    qn_query_opts_default(&o);
    o.ridge = ridge;
    o.solve_rows = 3 * 9600;
    double worst = 0.0, gap = pred_dist(&p, xe, xr) / rho;
    for (int seed = 0; seed < 5; seed++) {
        qn_rng rng;
        qn_rng_seed(&rng, 300 + seed);
        qn_check ck = {0};
        CHECK(qn_query(sa, p.b, 6, 9600, &o, &rng, xs, &ck) == QN_OK, "query");
        worst = fmax(worst, pred_dist(&p, xe, xs) / rho);
    }
    printf("    worst distance %.5f (the ridge and plain answers are %.5f apart)\n", worst, gap);
    CHECK(gap > 0.05, "the ridge must matter for this test to mean anything (%g)", gap);
    CHECK(worst < gap / 10.0, "sampled ridge answer is %g from the exact one, ridge itself moves it %g", worst, gap);
    free(xe); free(xr); free(xs);
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);
}

static void test_fused_vs_plain(qn_dtype dt, int n, int k, int64_t rows)
{
    printf("fused vs plain query (%s, n=%d, k=%d, rows=%ld)\n", dt == QN_F32 ? "float32" : "float64", n, k, (long)rows);
    const double s[6] = {12, 9, 7, 5, 4, 3};
    problem_t p = make_problem(20000, n, 6, s, 0.3, 0.5, dt, 17);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    qn_query_opts o;
    qn_query_opts_default(&o);
    o.method = QN_METHOD_EXACT;
    o.ridge = 1e5;
    o.solve_rows = 2 * rows;
    double *x1 = malloc(n * sizeof(double)), *x2 = malloc(n * sizeof(double));
    for (int seed = 1; seed <= 3; seed++) {
        qn_rng r1, r2;
        qn_rng_seed(&r1, seed);
        qn_rng_seed(&r2, seed);
        qn_check c1 = {0}, c2 = {0};
        qn_sampler_free(sa);
        CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
        o.allow_fused = 1;
        CHECK(qn_query(sa, p.b, k, rows, &o, &r1, x1, &c1) == QN_OK, "fused query");
        qn_sampler_free(sa);
        CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
        o.allow_fused = 0;
        CHECK(qn_query(sa, p.b, k, rows, &o, &r2, x2, &c2) == QN_OK, "plain query");
        double worst = 0.0, big = 0.0;
        for (int j = 0; j < n; j++) worst = fmax(worst, fabs(x1[j] - x2[j])), big = fmax(big, fabs(x1[j]));
        CHECK(worst < 1e-7 * fmax(1.0, big), "seed %d: coefficients differ by %g", seed, worst);
        CHECK(close_rel(c1.spread, c2.spread, 1e-6) && close_rel(c1.spread_se, c2.spread_se, 1e-6) &&
                  close_rel(c1.rel_residual, c2.rel_residual, 1e-7) && close_rel(c1.loss_sd, c2.loss_sd, 1e-5),
              "seed %d: spread %g vs %g, se %g vs %g, loss_sd %g vs %g", seed, c1.spread, c2.spread, c1.spread_se,
              c2.spread_se, c1.loss_sd, c2.loss_sd);
    }
    free(x1); free(x2);
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);
}

static void test_query_accuracy(qn_dtype dt, int64_t n, qn_method method)
{
    printf("query accuracy (%s, n=%ld, %s route)\n", dt == QN_F32 ? "float32" : "float64", (long)n,
           method == QN_METHOD_EXACT ? "exact" : "iterative");
    const double s[6] = {14, 11, 8, 6, 4.5, 3};
    problem_t p = make_problem(n > 100 ? 60000 : 120000, n, 6, s, 0.05, 0.4, dt, 8);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    double *xe = malloc(n * sizeof(double)), *xs = malloc(n * sizeof(double));
    CHECK(qn_solve_exact(&p.t.a, p.b, 6, 0.0, xe) == QN_OK, "exact");
    const double rho = loss(&p, xe);
    qn_query_opts o;
    qn_query_opts_default(&o);
    o.method = method;
    const int64_t sizes[] = {600, 2400, 9600};
    double med_true[3], med_est[3];
    for (int si = 0; si < 3; si++) {
        double tr[9], es[9];
        int trusted = 0;
        for (int seed = 0; seed < 9; seed++) {
            qn_rng rng;
            qn_rng_seed(&rng, 1000 + seed);
            qn_check ck = {0};
            CHECK(qn_query(sa, p.b, 6, sizes[si], &o, &rng, xs, &ck) == QN_OK, "query");
            tr[seed] = pred_dist(&p, xe, xs) / rho;
            es[seed] = ck.spread;
            trusted += qn_check_trusted(&ck, 0.01, 2.0, -1.0);
            CHECK(ck.route == (method == QN_METHOD_ITERATIVE ? QN_ROUTE_ITERATIVE : QN_ROUTE_EXACT), "route reported");
        }
        for (int a = 0; a < 9; a++)
            for (int b2 = a + 1; b2 < 9; b2++) {
                if (tr[b2] < tr[a]) { double t = tr[a]; tr[a] = tr[b2]; tr[b2] = t; }
                if (es[b2] < es[a]) { double t = es[a]; es[a] = es[b2]; es[b2] = t; }
            }
        med_true[si] = tr[4];
        med_est[si] = es[4];
        printf("    rows %5ld: true distance (median) %.5f, estimated %.5f, trusted %d of 9\n", (long)sizes[si], tr[4], es[4], trusted);
    }
    CHECK(med_true[2] < med_true[0] / 4.0, "true distance should fall about 1/rows: %g -> %g", med_true[0], med_true[2]);
    CHECK(med_true[2] < 0.01, "9600 rows should be within 1%% of the exact residual: %g", med_true[2]);
    for (int si = 0; si < 3; si++)
        CHECK(med_est[si] > 0.2 * med_true[si] && med_est[si] < 5.0 * med_true[si], "estimate %g vs true %g at %ld rows", med_est[si],
              med_true[si], (long)sizes[si]);
    free(xe); free(xs);
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);
}

static void test_flat_spectrum_is_refused(void)
{
    printf("flat spectrum is refused\n");
    const double s[64] = {0};
    double flat[64];
    for (int i = 0; i < 64; i++) flat[i] = 10.0 - 0.02 * i;
    (void)s;
    problem_t p = make_problem(80000, 40, 40, flat, 0.0, 0.4, QN_F32, 4);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    double *xs = malloc(40 * sizeof(double));
    qn_query_opts o;
    qn_query_opts_default(&o);
    int trusted = 0;
    for (int seed = 0; seed < 12; seed++) {
        qn_rng rng;
        qn_rng_seed(&rng, 50 + seed);
        qn_check ck = {0};
        CHECK(qn_query(sa, p.b, 6, 1600, &o, &rng, xs, &ck) == QN_OK, "query");
        trusted += qn_check_trusted(&ck, 0.01, 2.0, 0.03);
    }
    printf("    trusted %d of 12\n", trusted);
    CHECK(trusted <= 2, "a flat spectrum should be refused (trusted %d of 12)", trusted);
    free(xs);
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);
}

static void test_arguments(void)
{
    printf("argument checks\n");
    const double s[6] = {5, 4, 3, 2, 1.5, 1};
    problem_t p = make_problem(3000, 10, 6, s, 0.1, 0.1, QN_F64, 3);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    qn_rng rng;
    qn_rng_seed(&rng, 1);
    double x[10];
    qn_check ck = {0};
    qn_query_opts o;
    qn_query_opts_default(&o);
    CHECK(qn_query(sa, p.b, 0, 100, &o, &rng, x, &ck) == QN_ERR_ARG, "k = 0");
    CHECK(qn_query(sa, p.b, 3, 0, &o, &rng, x, &ck) == QN_ERR_ARG, "rows = 0");
    o.shrink = 17;
    CHECK(qn_query(sa, p.b, 3, 100, &o, &rng, x, &ck) == QN_ERR_ARG, "shrink > 16");
    o.shrink = 4;
    o.splits = 5;
    CHECK(qn_query(sa, p.b, 3, 100, &o, &rng, x, &ck) == QN_ERR_ARG, "splits > shrink");
    qn_query_opts_default(&o);
    CHECK(qn_query(NULL, p.b, 3, 100, &o, &rng, x, &ck) == QN_ERR_ARG, "no sampler");
    CHECK(qn_query(sa, p.b, 50, 400, &o, &rng, x, &ck) == QN_OK, "k > n is clipped");
    CHECK(qn_solve_exact(&p.t.a, p.b, 0, 0.0, x) == QN_ERR_ARG, "exact k = 0");
    qn_sampler_free(sa);
    qn_sampler_free(NULL);
    free(p.t.buf); free(p.b); free(p.x_star);
}


static uint64_t g_pardigest = 1469598103934665603ULL;
static void digest(const void *p, size_t bytes)
{
    const unsigned char *c = p;
    while (bytes--) g_pardigest = (g_pardigest ^ *c++) * 1099511628211ULL;
}

static double max_abs(const double *a, size_t n)
{
    double v = 0.0;
    for (size_t i = 0; i < n; i++) v = fmax(v, fabs(a[i]));
    return v;
}
static double max_diff(const double *a, const double *b, size_t n)
{
    double v = 0.0;
    for (size_t i = 0; i < n; i++) v = fmax(v, fabs(a[i] - b[i]));
    return v;
}

static int expect_team(int nt)
{
    int w = nt;
    if (nt > 1 && qk_max_threads() > nt) w = qk_max_threads();
#ifdef _OPENMP
    if (omp_get_thread_limit() < w) w = omp_get_thread_limit();
#endif
    return w;
}

static void test_threaded_kernels(qn_dtype dt, int n, int64_t r, int pad)
{
    printf("threaded kernels (%s, n=%d, rows=%ld, row stride %d)\n", dt == QN_F32 ? "float32" : "float64", n, (long)r, n + pad);
    const int64_t m = 3000;
    const int ngrp = 4, nshare = 3, kk = 10, kp = 16, nx = 5;
    qn_rng rng;
    qn_rng_seed(&rng, 1234 + (uint64_t)n);
    double *dense = malloc((size_t)(m * n) * sizeof(double));
    for (int64_t i = 0; i < m * n; i++) dense[i] = nrm(&rng);
    dense_ctx ctx = {dense, n};
    mat_t t = make_mat(m, n, pad, dt, fill_dense, &ctx);
    int64_t *idx = malloc((size_t)r * sizeof(int64_t));
    double *w = malloc((size_t)r * sizeof(double)), *bw = malloc((size_t)r * sizeof(double));
    uint8_t *grp = malloc((size_t)r);
    for (int64_t i = 0; i < r; i++) {
        idx[i] = (int64_t)rng_below(&rng, (uint64_t)m);
        w[i] = 0.5 + qn_rng_uniform(&rng);
        bw[i] = nrm(&rng);
        grp[i] = (uint8_t)rng_below(&rng, ngrp);
    }
    double *v = malloc((size_t)(1 + nshare) * n * kp * sizeof(double)), *xt = malloc((size_t)nx * n * sizeof(double));
    for (int i = 0; i < (1 + nshare) * n * kp; i++) v[i] = (i % kp) < kk ? nrm(&rng) : 0.0;
    for (int i = 0; i < nx * n; i++) xt[i] = nrm(&rng);

    double *og = calloc((size_t)ngrp * n * n, sizeof(double));
    double *oz = calloc((size_t)(1 + nshare) * kp * kp, sizeof(double)), *ob = calloc((size_t)(1 + nshare) * kp, sizeof(double));
    double *op = malloc((size_t)(r * nx) * sizeof(double));
    for (int64_t i = 0; i < r; i++) {
        double x[512];
        for (int j = 0; j < n; j++) x[j] = elem(&t.a, idx[i], j);
        for (int a = 0; a < n; a++)
            for (int b = 0; b < n; b++) og[(size_t)grp[i] * n * n + (size_t)a * n + b] += w[i] * w[i] * x[a] * x[b];
        for (int pass = 0; pass <= nshare; pass++) {
            if (pass > 0 && grp[i] != pass - 1) continue;
            double p[64] = {0};
            for (int q = 0; q < kp; q++)
                for (int j = 0; j < n; j++) p[q] += x[j] * v[(size_t)pass * n * kp + (size_t)j * kp + q];
            for (int q = 0; q < kp; q++) {
                ob[pass * kp + q] += w[i] * bw[i] * p[q];
                for (int s = 0; s < kp; s++) oz[((size_t)pass * kp + q) * kp + s] += w[i] * w[i] * p[q] * p[s];
            }
        }
        for (int c = 0; c < nx; c++) {
            double d = 0.0;
            for (int j = 0; j < n; j++) d += x[j] * xt[(size_t)c * n + j];
            op[i * nx + c] = d;
        }
    }

    const int slots[] = {1, 2, 3, 4, 7};
    const int64_t regions0 = qk_query_par_regions();
    double *g1 = NULL, *z1 = NULL, *b1 = NULL, *p1 = NULL;
    for (unsigned si = 0; si < sizeof slots / sizeof *slots; si++) {
        const int nt = slots[si];
        qk_query_par_test(0, nt);
        double *g = malloc((size_t)ngrp * n * n * sizeof(double)), *g2 = malloc((size_t)ngrp * n * n * sizeof(double));
        double *z = malloc((size_t)(1 + nshare) * kp * kp * sizeof(double)), *z2 = malloc((size_t)(1 + nshare) * kp * kp * sizeof(double));
        double *b = malloc((size_t)(1 + nshare) * kp * sizeof(double)), *b2 = malloc((size_t)(1 + nshare) * kp * sizeof(double));
        double *p = malloc((size_t)(r * nx) * sizeof(double)), *p2 = malloc((size_t)(r * nx) * sizeof(double));
        for (int rep = 0; rep < 2; rep++) {
            double *gg = rep ? g2 : g, *zz = rep ? z2 : z, *bb = rep ? b2 : b, *pp = rep ? p2 : p;
            int rc1, rc2, rc3;
            if (dt == QN_F32) {
                rc1 = qk_group_grams_f32(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, gg);
                rc2 = qk_project_normal_f32(t.buf, m, n, t.a.lda, idx, r, w, bw, grp, nshare, v, kk, kp, zz, bb);
                rc3 = qk_predict_f32(t.buf, m, n, t.a.lda, idx, r, xt, nx, pp);
            } else {
                rc1 = qk_group_grams_f64(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, gg);
                rc2 = qk_project_normal_f64(t.buf, m, n, t.a.lda, idx, r, w, bw, grp, nshare, v, kk, kp, zz, bb);
                rc3 = qk_predict_f64(t.buf, m, n, t.a.lda, idx, r, xt, nx, pp);
            }
            CHECK(rc1 == 0 && rc2 == 0 && rc3 == 0, "nt=%d: return codes %d %d %d", nt, rc1, rc2, rc3);
        }
        if (nt > 1) {
            int team[3] = {-1, -1, -1}, used[3] = {0, 0, 0};
            for (int which = 0; which < 3; which++) {
                qk_query_par_test(0, nt);
                if (dt == QN_F32) {
                    if (which == 0) qk_group_grams_f32(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, g);
                    else if (which == 1) qk_project_normal_f32(t.buf, m, n, t.a.lda, idx, r, w, bw, grp, nshare, v, kk, kp, z, b);
                    else qk_predict_f32(t.buf, m, n, t.a.lda, idx, r, xt, nx, p);
                } else {
                    if (which == 0) qk_group_grams_f64(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, g);
                    else if (which == 1) qk_project_normal_f64(t.buf, m, n, t.a.lda, idx, r, w, bw, grp, nshare, v, kk, kp, z, b);
                    else qk_predict_f64(t.buf, m, n, t.a.lda, idx, r, xt, nx, p);
                }
                team[which] = qk_query_par_last_team();
                used[which] = qk_query_par_last_slots();
            }
            for (int which = 0; which < 3; which++)
                CHECK(used[which] >= 2 && team[which] == expect_team(used[which]),
                      "nt=%d: kernel %d ran %d slots in a team of %d, want %d (the pool is %d)", nt, which, used[which], team[which],
                      expect_team(used[which]), qk_max_threads());
            qk_query_par_test(0, nt);
        }
        if (nt == 4) {
            const char *env = getenv("OMP_WAIT_POLICY");
            const int passive = env && (env[0] == 'p' || env[0] == 'P');
            const struct timespec nap = {0, 5000000};
            qk_par_warm_test(0);
            for (int which = 0; which < 3; which++) {
                nanosleep(&nap, NULL);
                CHECK(!qk_par_warm(), "the team is warm 5 ms after the last region (before kernel %d)", which);
                if (dt == QN_F32) {
                    if (which == 0) qk_group_grams_f32(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, g);
                    else if (which == 1) qk_project_normal_f32(t.buf, m, n, t.a.lda, idx, r, w, bw, grp, nshare, v, kk, kp, z, b);
                    else qk_predict_f32(t.buf, m, n, t.a.lda, idx, r, xt, nx, p);
                } else {
                    if (which == 0) qk_group_grams_f64(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, g);
                    else if (which == 1) qk_project_normal_f64(t.buf, m, n, t.a.lda, idx, r, w, bw, grp, nshare, v, kk, kp, z, b);
                    else qk_predict_f64(t.buf, m, n, t.a.lda, idx, r, xt, nx, p);
                }
                CHECK(qk_par_warm() == !passive, "kernel %d did not leave the team warm (passive wait policy: %d)", which, passive);
            }
            qk_par_warm_test(0);
        }
        const double eg = max_diff(g, og, (size_t)ngrp * n * n) / max_abs(og, (size_t)ngrp * n * n);
        const double ez = max_diff(z, oz, (size_t)(1 + nshare) * kp * kp) / max_abs(oz, (size_t)(1 + nshare) * kp * kp);
        const double eb = max_diff(b, ob, (size_t)(1 + nshare) * kp) / max_abs(ob, (size_t)(1 + nshare) * kp);
        const double ep = max_diff(p, op, (size_t)r * nx) / max_abs(op, (size_t)r * nx);
        CHECK(eg < 1e-12, "nt=%d: group Grams differ from the oracle by %g", nt, eg);
        CHECK(ez < 1e-12, "nt=%d: normal-equation matrices differ from the oracle by %g", nt, ez);
        CHECK(eb < 1e-12, "nt=%d: normal-equation right sides differ from the oracle by %g", nt, eb);
        CHECK(ep < 1e-12, "nt=%d: predictions differ from the oracle by %g", nt, ep);
        CHECK(!memcmp(g, g2, (size_t)ngrp * n * n * sizeof(double)), "nt=%d: group Grams differ between two runs", nt);
        CHECK(!memcmp(z, z2, (size_t)(1 + nshare) * kp * kp * sizeof(double)), "nt=%d: ztz differs between two runs", nt);
        CHECK(!memcmp(b, b2, (size_t)(1 + nshare) * kp * sizeof(double)), "nt=%d: ztb differs between two runs", nt);
        CHECK(!memcmp(p, p2, (size_t)(r * nx) * sizeof(double)), "nt=%d: predictions differ between two runs", nt);
        if (nt == 1) {
            g1 = g; z1 = z; b1 = b; p1 = p;
            free(g2); free(z2); free(b2); free(p2);
        } else {
            if (qk_gram_is_chunked(n, ngrp))
                CHECK(!memcmp(g, g1, (size_t)ngrp * n * n * sizeof(double)), "nt=%d: the chunked Gram is not bit-identical to the serial one", nt);
            else
                CHECK(max_diff(g, g1, (size_t)ngrp * n * n) <= 1e-13 * max_abs(g1, (size_t)ngrp * n * n), "nt=%d: Gram vs serial", nt);
            CHECK(!memcmp(z, z1, (size_t)(1 + nshare) * kp * kp * sizeof(double)), "nt=%d: ztz not bit-identical to the serial one", nt);
            CHECK(!memcmp(b, b1, (size_t)(1 + nshare) * kp * sizeof(double)), "nt=%d: ztb not bit-identical to the serial one", nt);
            CHECK(!memcmp(p, p1, (size_t)(r * nx) * sizeof(double)), "nt=%d: prediction not bit-identical to the serial one", nt);
            digest(g, (size_t)ngrp * n * n * sizeof(double));
            digest(z, (size_t)(1 + nshare) * kp * kp * sizeof(double));
            digest(b, (size_t)(1 + nshare) * kp * sizeof(double));
            digest(p, (size_t)(r * nx) * sizeof(double));
            free(g); free(z); free(b); free(p); free(g2); free(z2); free(b2); free(p2);
        }
    }
    CHECK(qk_query_par_regions() >= regions0 + 3 * 4, "the threaded kernels did not run threaded: %ld regions", (long)(qk_query_par_regions() - regions0));
    qk_query_par_test(0, 0);
    free(g1); free(z1); free(b1); free(p1);

    {
        double *gs = malloc((size_t)ngrp * n * n * sizeof(double)), *gn = malloc((size_t)ngrp * n * n * sizeof(double));
        qk_query_par_test(0, 1);
        const int rs = dt == QN_F32 ? qk_group_grams_f32(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, gs)
                                    : qk_group_grams_f64(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, gs);
        qk_query_par_test(0, 4);
        int rn = -9;
        const int64_t regions = qk_query_par_regions();
        _Pragma("omp parallel num_threads(2)")
        _Pragma("omp single")
        rn = dt == QN_F32 ? qk_group_grams_f32(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, gn)
                          : qk_group_grams_f64(t.buf, m, n, t.a.lda, idx, r, w, grp, ngrp, gn);
        CHECK(rs == 0 && rn == 0, "return codes %d %d", rs, rn);
        CHECK(!memcmp(gs, gn, (size_t)ngrp * n * n * sizeof(double)), "inside the caller's own parallel region the Gram is not the serial one");
        CHECK(qk_query_par_regions() == regions, "a kernel opened a nested threaded region");
        qk_query_par_test(0, 0);
        free(gs); free(gn);
    }
    free(dense); free(idx); free(w); free(bw); free(grp); free(v); free(xt); free(og); free(oz); free(ob); free(op); free(t.buf);
}

static void random_gram(double *g, int n, qn_rng *rng)
{
    double *x = malloc((size_t)(2 * n * n) * sizeof(double));
    for (int i = 0; i < 2 * n; i++)
        for (int j = 0; j < n; j++) x[i * n + j] = nrm(rng) / (1.0 + 0.3 * j);
    for (int a = 0; a < n; a++)
        for (int b = 0; b < n; b++) {
            double s = 0.0;
            for (int i = 0; i < 2 * n; i++) s += x[i * n + a] * x[i * n + b];
            g[a * n + b] = s;
        }
    free(x);
}

static void ref_sorted_uniforms(qn_rng *rng, int64_t count, double scale, double *u);
static void test_team_width(void)
{
    printf("the team of a threaded region is as wide as the pool\n");
    const int saved = qk_max_threads();
    qk_set_threads(8);
    qk_par_warm_test(1);
    qn_rng rng;
    qn_rng_seed(&rng, 6161);
    const int64_t m = 5000, cnt = 3000, nb = m / 8;
    double *norms = malloc((size_t)m * sizeof(double)), *cdf = malloc((size_t)m * sizeof(double));
    double acc = 0.0;
    for (int64_t i = 0; i < m; i++) { norms[i] = 0.25 + qn_rng_uniform(&rng); acc += norms[i]; cdf[i] = acc; }
    const double scale = (double)nb / acc;
    uint32_t *tab = malloc((size_t)(nb + 1) * sizeof(uint32_t));
    CHECK(qk_build_buckets(cdf, m, nb, scale, tab) == 0, "table");
    double *u = malloc((size_t)cnt * sizeof(double)), *pr = malloc((size_t)cnt * sizeof(double)), *wv = malloc((size_t)cnt * sizeof(double));
    double *bs = malloc((size_t)cnt * sizeof(double)), *bws = malloc((size_t)cnt * sizeof(double)), *bt = malloc((size_t)m * sizeof(double));
    double *pred = malloc((size_t)cnt * 5 * sizeof(double)), *bv = malloc((size_t)cnt * sizeof(double));
    int64_t *ix = malloc((size_t)cnt * sizeof(int64_t));
    ref_sorted_uniforms(&rng, cnt, acc, u);
    for (int64_t i = 0; i < m; i++) bt[i] = nrm(&rng);
    for (int64_t i = 0; i < cnt; i++) {
        bv[i] = nrm(&rng);
        for (int j = 0; j < 5; j++) pred[i * 5 + j] = bv[i] + 0.3 * nrm(&rng);
    }
    const char *names[] = {"lookups", "bucketed lookups", "weights", "gather", "check"};
    const int slot_counts[] = {2, 3, 5, 8, 11};
    for (unsigned si = 0; si < sizeof slot_counts / sizeof *slot_counts; si++) {
        const int nt = slot_counts[si];
        int team[5], used[5];
        double sm[QK_CHECK_Q], dv[QK_CHECK_Q];
        for (int which = 0; which < 5; which++) {
            qk_query_par_test(0, nt);
            int rc = 0;
            if (which == 0) rc = qk_sample_rows(cdf, norms, m, u, cnt, acc, ix, pr);
            else if (which == 1) rc = qk_sample_rows_bucketed(cdf, norms, m, tab, nb, scale, u, cnt, acc, ix, pr);
            else if (which == 2) qk_draw_weights(wv, cnt);
            else if (which == 3) {
                for (int64_t i = 0; i < cnt; i++) ix[i] = (int64_t)(i * 7 % m);
                rc = qk_gather_targets(bt, m, ix, cnt, wv, bs, bws);
            } else rc = qk_check_moments(pred, bv, cnt, 5, 4, sm, dv);
            CHECK(rc == 0, "%s with %d slots: return code %d", names[which], nt, rc);
            team[which] = qk_query_par_last_team();
            used[which] = qk_query_par_last_slots();
        }
        qk_query_par_test(0, 0);
        for (int which = 0; which < 5; which++)
            CHECK(used[which] == nt && team[which] == expect_team(nt), "%s with %d slots ran %d slots in a team of %d, want %d", names[which],
                  nt, used[which], team[which], expect_team(nt));
    }
    {
        const int splits = 4, ntask = 1 + splits, kk = 5, n = 20;
        double *src = malloc((size_t)ntask * n * n * sizeof(double)), *g = malloc((size_t)ntask * n * n * sizeof(double));
        double *v = malloc((size_t)ntask * kk * n * sizeof(double)), *ev = malloc((size_t)ntask * kk * sizeof(double));
        for (int tsk = 0; tsk < ntask; tsk++) random_gram(src + (size_t)tsk * n * n, n, &rng);
        memcpy(g, src, (size_t)ntask * n * n * sizeof(double));
        qk_query_par_test(0, 0);
        const int64_t runs0 = g_eigh_par_runs;
        qn_blas_enter();
        CHECK(eigh_all(g, g + (size_t)n * n, n, kk, splits, v, ev) == QN_OK, "eigh_all");
        qn_blas_leave();
        CHECK(g_eigh_par_runs > runs0, "eigh_all did not run side by side");
        CHECK(qk_query_par_last_team() == expect_team(ntask), "eigh_all opened a team of %d, want %d", qk_query_par_last_team(),
              expect_team(ntask));
        free(src); free(g); free(v); free(ev);
    }
    CHECK(qk_team_width(1) == 1, "a serial region asked for a team of %d", qk_team_width(1));
    CHECK(qk_team_width(3) == 8, "3 slots: team %d", qk_team_width(3));
    CHECK(qk_team_width(8) == 8, "8 slots: team %d", qk_team_width(8));
    CHECK(qk_team_width(11) == 11, "11 slots (more than the pool): team %d", qk_team_width(11));
    qk_query_par_test(0, 1);
    qk_draw_weights(wv, cnt);
    CHECK(qk_query_par_last_team() == 0, "a one-slot call left a team of %d in the note", qk_query_par_last_team());
    qk_query_par_test(0, 0);
    {
        int inside = -1;
        _Pragma("omp parallel num_threads(2)")
        _Pragma("omp single")
        inside = qk_team_width(3);
        CHECK(inside == 3, "qk_team_width(3) inside a parallel region is %d, not 3", inside);
    }
    free(norms); free(cdf); free(tab); free(u); free(pr); free(wv); free(bs); free(bws); free(bt); free(pred); free(bv); free(ix);
    qk_par_warm_test(0);
    qk_set_threads(saved);
}

static int probe_calls, probe_delay_ms, probe_slow_tid, probe_seen[512], probe_runs[64];

static void probe_fn(int chunk, int tid)
{
    const int first = __atomic_fetch_add(&probe_calls, 1, __ATOMIC_RELAXED) == 0;
    if (chunk >= 0 && chunk < 512) __atomic_fetch_add(&probe_seen[chunk], 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&probe_runs[tid >= 0 && tid < 64 ? tid : 63], 1, __ATOMIC_RELAXED);
    if (first) {
        probe_slow_tid = tid;
        if (probe_delay_ms > 0) {
            const struct timespec nap = {probe_delay_ms / 1000, (long)(probe_delay_ms % 1000) * 1000000L};
            nanosleep(&nap, NULL);
        }
    }
}

static void probe_reset(int delay_ms)
{
    probe_calls = 0;
    probe_delay_ms = delay_ms;
    probe_slow_tid = -1;
    memset(probe_seen, 0, sizeof probe_seen);
    memset(probe_runs, 0, sizeof probe_runs);
}

static void test_chunks(void)
{
    printf("chunks of the (narrow) Gram, projection and prediction\n");
    {
        CHECK(qk_sum_chunks(0, 100) == 1 && qk_sum_chunks(1, 100) == 1 && qk_sum_chunks(3, 100) >= 1, "tiny problems are one chunk");
        int prev = 0, ok = 1;
        for (int64_t np = 0; np <= 2000; np++) {
            const int c = qk_sum_chunks(np, 1000);
            ok &= c >= 1 && c >= prev && (np < 1 || c <= np);
            prev = c;
        }
        CHECK(ok, "the chunk count is not monotone in the pages, or exceeds them");
        ok = 1;
        for (int64_t np = 1; np <= 2000; np++) {
            const int c = qk_sum_chunks(np, 1000);
            ok &= c == 1 || (int64_t)c * 4 <= np;
        }
        CHECK(ok, "a chunk has fewer than 4 pages");
        const int cmax = qk_sum_chunks(1000000, 100);
        CHECK(cmax >= 2 && cmax <= 64 && qk_sum_chunks(1000, 100) == cmax, "a large problem should reach the cap (got %d)", cmax);
        const int64_t sizes[] = {1000, 40000, 327680, 1 << 20, (int64_t)1 << 24, (int64_t)1 << 40};
        ok = 1;
        for (unsigned i = 0; i < sizeof sizes / sizeof *sizes; i++) {
            const int c = qk_sum_chunks(1000, sizes[i]);
            ok &= c == 1 || (int64_t)c * sizes[i] * 8 <= (16 << 20);
        }
        CHECK(ok, "the partial sums of all chunks exceed the 16 MiB budget");
        CHECK(qk_sum_chunks(1000, (int64_t)1 << 40) == 1, "a partial sum over the budget is still one chunk");
#if !defined(QK_CHUNKS) && !defined(QK_MIN_CHUNK_PAGES) && !defined(QK_CHUNK_BYTES) && !defined(QK_GRAM_CHUNK_BYTES)
        CHECK(qk_sum_chunks(1000000, 100) == 16, "the cap is %d chunks, not 16", qk_sum_chunks(1000000, 100));
        CHECK(qk_sum_chunks(7, 1) == 1 && qk_sum_chunks(8, 1) == 2 && qk_sum_chunks(63, 1) == 15 && qk_sum_chunks(64, 1) == 16,
              "the cut is not one chunk per four pages up to 16 (7, 8, 63, 64 pages give %d, %d, %d, %d)", qk_sum_chunks(7, 1),
              qk_sum_chunks(8, 1), qk_sum_chunks(63, 1), qk_sum_chunks(64, 1));
        CHECK(qk_sum_chunks(1000, (16 << 20) / 8 / 16) == 16 && qk_sum_chunks(1000, (16 << 20) / 8 / 16 + 1) == 15,
              "the 16 MiB budget does not allow exactly 16 partials of %d doubles", (16 << 20) / 8 / 16);
        CHECK(qk_gram_is_chunked(16, 4) && qk_gram_is_chunked(24, 3) && qk_gram_is_chunked(28, 4) && qk_gram_is_chunked(32, 4),
              "a narrow Gram (n up to 32, 4 groups) is not cut into chunks");
        CHECK(!qk_gram_is_chunked(33, 4) && !qk_gram_is_chunked(40, 4) && !qk_gram_is_chunked(90, 4) && !qk_gram_is_chunked(256, 4),
              "a wide Gram (n from 33, 4 groups) is cut into chunks");
        CHECK(qk_gram_is_chunked(32, 6) == (49152 >= 6 * 32 * 32 * 8) && qk_gram_is_chunked(32, 7) == (49152 >= 7 * 32 * 32 * 8) && !qk_gram_is_chunked(32, 12),
              "the number of groups does not count in the size of a partial");
        CHECK(!qk_gram_is_chunked(0, 4) && !qk_gram_is_chunked(8, 0), "an empty Gram is cut into chunks");
#endif
    }
    if (qk_max_threads() < 2) return;
    const int saved = qk_max_threads();
    qk_set_threads(4);
    qk_par_warm_test(1);
    qn_rng rng;
    qn_rng_seed(&rng, 7733);
    const int64_t m = 20000, r = 16384;
    const int n = 24, ngrp = 3, nshare = 2, kk = 5, kp = 8, nx = 3;
    const int64_t npages = (r + 255) / 256;
    double *a = malloc((size_t)(m * n) * sizeof(double));
    int64_t *idx = malloc((size_t)r * sizeof(int64_t));
    double *w = malloc((size_t)r * sizeof(double)), *bw = malloc((size_t)r * sizeof(double));
    uint8_t *grp = malloc((size_t)r);
    double *v = calloc((size_t)((1 + nshare) * n * kp), sizeof(double)), *xt = malloc((size_t)(nx * n) * sizeof(double));
    for (int64_t i = 0; i < m * n; i++) a[i] = nrm(&rng);
    for (int64_t i = 0; i < r; i++) {
        idx[i] = (int64_t)rng_below(&rng, (uint64_t)m);
        w[i] = 0.5 + qn_rng_uniform(&rng);
        bw[i] = nrm(&rng);
        grp[i] = (uint8_t)(i % ngrp);
    }
    for (int p = 0; p < 1 + nshare; p++)
        for (int t = 0; t < n; t++)
            for (int q = 0; q < kk; q++) v[(size_t)p * n * kp + (size_t)t * kp + q] = nrm(&rng);
    for (int i = 0; i < nx * n; i++) xt[i] = nrm(&rng);
    const int64_t gsz = (int64_t)ngrp * 24 * 24, zn = (int64_t)(1 + nshare) * kp * kp, bn = (int64_t)(1 + nshare) * kp;
    const int nc_gram = qk_sum_chunks(npages, (int64_t)ngrp * 24 * 24), nc_proj = qk_sum_chunks(npages, zn + bn);
    CHECK(qk_gram_is_chunked(n, ngrp), "the test Gram (n = %d, %d groups) is not cut into chunks", n, ngrp);
    CHECK(nc_gram >= 8 && nc_proj >= 8, "the test problem is cut into %d and %d chunks, too few to tell dynamic from static", nc_gram, nc_proj);
    double *g0 = malloc((size_t)(ngrp * n * n) * sizeof(double)), *g1 = malloc((size_t)(ngrp * n * n) * sizeof(double));
    double *z0 = malloc((size_t)zn * sizeof(double)), *z1 = malloc((size_t)zn * sizeof(double));
    double *b0 = malloc((size_t)bn * sizeof(double)), *b1 = malloc((size_t)bn * sizeof(double));
    double *p0 = malloc((size_t)(r * nx) * sizeof(double)), *p1 = malloc((size_t)(r * nx) * sizeof(double));
    (void)gsz;
    qk_chunk_probe_set(probe_fn);
    for (int kernel = 0; kernel < 3; kernel++) {
        const char *name = kernel == 0 ? "Gram" : kernel == 1 ? "projection" : "prediction";
        const int64_t units = kernel == 0 ? nc_gram : kernel == 1 ? nc_proj : npages;
        for (int run = 0; run < 2; run++) {
            probe_reset(run ? 60 : 0);
            qk_query_par_test(0, 4);
            int rc;
            if (kernel == 0) rc = qk_group_grams_f64(a, m, n, n, idx, r, w, grp, ngrp, run ? g1 : g0);
            else if (kernel == 1) rc = qk_project_normal_f64(a, m, n, n, idx, r, w, bw, grp, nshare, v, kk, kp, run ? z1 : z0, run ? b1 : b0);
            else rc = qk_predict_f64(a, m, n, n, idx, r, xt, nx, run ? p1 : p0);
            qk_query_par_test(0, 0);
            CHECK(rc == 0, "%s: return code %d", name, rc);
            int once_each = probe_calls == units;
            for (int64_t c = 0; c < units && c < 512; c++) once_each &= probe_seen[c] == 1;
            CHECK(once_each, "%s%s: %d probe calls for %ld units, not every unit once", name, run ? " (one thread delayed)" : "", probe_calls, (long)units);
            if (run) {
                const int slow = probe_slow_tid, limit = kernel == 2 ? 2 : 1;
                CHECK(slow >= 0 && slow < 64 && probe_runs[slow] <= limit, "%s: the delayed thread ran %d units (at most %d expected): the others did not take over",
                      name, slow >= 0 && slow < 64 ? probe_runs[slow] : -1, limit);
            }
        }
        if (kernel == 0) CHECK(!memcmp(g0, g1, (size_t)(ngrp * n * n) * sizeof(double)), "Gram: a delayed thread changed the bits");
        if (kernel == 1) {
            CHECK(!memcmp(z0, z1, (size_t)zn * sizeof(double)), "projection: a delayed thread changed ztz");
            CHECK(!memcmp(b0, b1, (size_t)bn * sizeof(double)), "projection: a delayed thread changed ztb");
        }
        if (kernel == 2) CHECK(!memcmp(p0, p1, (size_t)(r * nx) * sizeof(double)), "prediction: a delayed thread changed the bits");
    }
    qk_chunk_probe_set(NULL);
    free(a); free(idx); free(w); free(bw); free(grp); free(v); free(xt);
    free(g0); free(g1); free(z0); free(z1); free(b0); free(b1); free(p0); free(p1);
    qk_par_warm_test(0);
    qk_set_threads(saved);
}

static void test_partial_sums(void)
{
    printf("the chunks of the projection and of a narrow Gram, and the slots of a wide one, add up in order\n");
    const int saved = qk_max_threads();
    qk_set_threads(4);
    qk_par_warm_test(1);
    qn_rng rng;
    qn_rng_seed(&rng, 5521);
    const int64_t m = 12000, r = 256 * 37 + 100;
    const int n = 24, ngrp = 3, nshare = 2, kk = 8, kp = 8;
    const int64_t npages = (r + 255) / 256;
    double *a = malloc((size_t)(m * n) * sizeof(double));
    int64_t *idx = malloc((size_t)r * sizeof(int64_t));
    double *w = malloc((size_t)r * sizeof(double)), *bw = malloc((size_t)r * sizeof(double));
    uint8_t *grp = malloc((size_t)r);
    double *v = calloc((size_t)((1 + nshare) * n * kp), sizeof(double));
    for (int64_t i = 0; i < m * n; i++) a[i] = nrm(&rng);
    for (int64_t i = 0; i < r; i++) {
        idx[i] = (int64_t)rng_below(&rng, (uint64_t)m);
        w[i] = 0.5 + qn_rng_uniform(&rng);
        bw[i] = nrm(&rng);
        grp[i] = (uint8_t)(i % ngrp);
    }
    for (int p = 0; p < 1 + nshare; p++)
        for (int t = 0; t < n; t++)
            for (int q = 0; q < kk; q++) v[(size_t)p * n * kp + (size_t)t * kp + q] = nrm(&rng);
    const int64_t gn = (int64_t)ngrp * n * n, zn = (int64_t)(1 + nshare) * kp * kp, bn = (int64_t)(1 + nshare) * kp;
    double *g_exp = malloc((size_t)gn * sizeof(double)), *g_c = malloc((size_t)gn * sizeof(double)), *g_got = malloc((size_t)gn * sizeof(double));
    double *z_exp = malloc((size_t)zn * sizeof(double)), *z_c = malloc((size_t)zn * sizeof(double)), *z_got = malloc((size_t)zn * sizeof(double));
    double *b_exp = malloc((size_t)bn * sizeof(double)), *b_c = malloc((size_t)bn * sizeof(double)), *b_got = malloc((size_t)bn * sizeof(double));

    const int nc = qk_sum_chunks(npages, zn + bn);
    CHECK(nc == 9, "the test problem is cut into %d chunks, expected 9", nc);
    int built = 1;
    for (int c = 0; c < nc; c++) {
        const int64_t lo = npages * c / nc * 256, hi0 = npages * (c + 1) / nc * 256, hi = hi0 < r ? hi0 : r, rc = hi - lo;
        built &= qk_sum_chunks((rc + 255) / 256, zn + bn) == 1;
        const int ok = qk_project_normal_f64(a, m, n, n, idx + lo, rc, w + lo, bw + lo, grp + lo, nshare, v, kk, kp, c ? z_c : z_exp, c ? b_c : b_exp);
        CHECK(ok == 0, "chunk %d of the projection: return code %d", c, ok);
        if (!c) continue;
        for (int64_t e = 0; e < zn; e++) z_exp[e] += z_c[e];
        for (int64_t e = 0; e < bn; e++) b_exp[e] += b_c[e];
    }
    CHECK(built, "a chunk's rows are themselves cut into more than one chunk: the rebuilt partials are not single chunks");
    const int forced[] = {1, 2, 4, 0};
    for (unsigned f = 0; f < sizeof forced / sizeof *forced; f++) {
        qk_query_par_test(0, forced[f]);
        const int rc_p = qk_project_normal_f64(a, m, n, n, idx, r, w, bw, grp, nshare, v, kk, kp, z_got, b_got);
        qk_query_par_test(0, 0);
        CHECK(rc_p == 0, "return code %d", rc_p);
        CHECK(!memcmp(z_got, z_exp, (size_t)zn * sizeof(double)), "projection, %d threads: ztz is not the chunks' partial sums added in order", forced[f]);
        CHECK(!memcmp(b_got, b_exp, (size_t)bn * sizeof(double)), "projection, %d threads: ztb is not the chunks' partial sums added in order", forced[f]);
    }

    CHECK(qk_gram_is_chunked(n, ngrp), "n = %d, %d groups should be cut into chunks", n, ngrp);
    {
        const int ncg = qk_sum_chunks(npages, gn);
        CHECK(ncg == 9, "the narrow Gram is cut into %d chunks, expected 9", ncg);
        int single = 1;
        for (int c = 0; c < ncg; c++) {
            const int64_t lo = npages * c / ncg * 256, hi0 = npages * (c + 1) / ncg * 256, hi = hi0 < r ? hi0 : r, rc = hi - lo;
            single &= qk_sum_chunks((rc + 255) / 256, gn) == 1;
            const int ok = qk_group_grams_f64(a, m, n, n, idx + lo, rc, w + lo, grp + lo, ngrp, c ? g_c : g_exp);
            CHECK(ok == 0, "chunk %d of the narrow Gram: return code %d", c, ok);
            if (!c) continue;
            for (int64_t e = 0; e < gn; e++) g_exp[e] += g_c[e];
        }
        CHECK(single, "a chunk's rows are themselves cut into more than one chunk: the rebuilt partials are not single chunks");
        for (unsigned f = 0; f < sizeof forced / sizeof *forced; f++) {
            qk_query_par_test(0, forced[f]);
            const int rc_g = qk_group_grams_f64(a, m, n, n, idx, r, w, grp, ngrp, g_got);
            qk_query_par_test(0, 0);
            CHECK(rc_g == 0, "return code %d", rc_g);
            CHECK(!memcmp(g_got, g_exp, (size_t)gn * sizeof(double)), "narrow Gram, %d threads: not the chunks' partial sums added in chunk order", forced[f]);
        }
    }

    {
        const int nw = 120;
        const int64_t gw = (int64_t)ngrp * nw * nw;
        CHECK(!qk_gram_is_chunked(nw, ngrp), "n = %d, %d groups should be cut into slots", nw, ngrp);
        double *aw = malloc((size_t)(m * nw) * sizeof(double)), *gx = malloc((size_t)gw * sizeof(double)), *gc = malloc((size_t)gw * sizeof(double)), *gg = malloc((size_t)gw * sizeof(double));
        for (int64_t i = 0; i < m * nw; i++) aw[i] = nrm(&rng);
        for (int nt = 2; nt <= 4; nt++) {
            qk_query_par_test(0, 1);
            for (int sl = 0; sl < nt; sl++) {
                const int64_t lo = npages * sl / nt * 256, hi0 = npages * (sl + 1) / nt * 256, hi = hi0 < r ? hi0 : r, rc = hi - lo;
                const int ok = qk_group_grams_f64(aw, m, nw, nw, idx + lo, rc, w + lo, grp + lo, ngrp, sl ? gc : gx);
                CHECK(ok == 0, "slot %d of the wide Gram: return code %d", sl, ok);
                if (!sl) continue;
                for (int64_t e = 0; e < gw; e++) gx[e] += gc[e];
            }
            qk_query_par_test(0, nt);
            const int rc_g = qk_group_grams_f64(aw, m, nw, nw, idx, r, w, grp, ngrp, gg);
            qk_query_par_test(0, 0);
            CHECK(rc_g == 0, "return code %d", rc_g);
            CHECK(!memcmp(gg, gx, (size_t)gw * sizeof(double)), "wide Gram, %d slots: not the slots' partial sums added in slot order", nt);
        }
        free(aw); free(gx); free(gc); free(gg);
    }
    free(a); free(idx); free(w); free(bw); free(grp); free(v);
    free(g_exp); free(g_c); free(g_got); free(z_exp); free(z_c); free(z_got); free(b_exp); free(b_c); free(b_got);
    qk_par_warm_test(0);
    qk_set_threads(saved);
}

static void test_eigh_warm(void)
{
    printf("eigendecompositions of a small matrix, team spinning or asleep\n");
    const int splits = 4, ntask = 1 + splits, kk = 5;
    const int saved_threads = qk_max_threads();
    qk_set_threads(4);
    const int sizes[] = {12, 20};
    for (unsigned si = 0; si < sizeof sizes / sizeof *sizes; si++) {
        const int n = sizes[si];
        qn_rng rng;
        qn_rng_seed(&rng, 991 + (uint64_t)n);
        double *src = malloc((size_t)ntask * n * n * sizeof(double)), *g = malloc((size_t)ntask * n * n * sizeof(double));
        double *v = malloc((size_t)ntask * kk * n * sizeof(double));
        double *ev = malloc((size_t)ntask * kk * sizeof(double)), *ev_asleep = malloc((size_t)ntask * kk * sizeof(double));
        for (int tsk = 0; tsk < ntask; tsk++) random_gram(src + (size_t)tsk * n * n, n, &rng);
        for (int mode = -1; mode <= 1; mode += 2) {
            qk_par_warm_test(mode);
            memcpy(g, src, (size_t)ntask * n * n * sizeof(double));
            const int64_t runs0 = g_eigh_par_runs;
            qn_blas_enter();
            CHECK(eigh_all(g, g + (size_t)n * n, n, kk, splits, v, ev) == QN_OK, "eigh_all, n = %d", n);
            qn_blas_leave();
            const int threaded = g_eigh_par_runs > runs0;
            const int expect = mode > 0 && n >= 16 && qk_max_threads() > 1;
            CHECK(threaded == expect, "n = %d, team %s: eigh_all ran %s", n, mode > 0 ? "spinning" : "asleep", threaded ? "side by side" : "serially");
            if (mode < 0) memcpy(ev_asleep, ev, (size_t)ntask * kk * sizeof(double));
            else
                for (int c = 0; c < ntask * kk; c++)
                    CHECK(close_rel(ev[c], ev_asleep[c], 1e-12), "n = %d: warm eigenvalue %d is %g, asleep %g", n, c, ev[c], ev_asleep[c]);
        }
        free(src); free(g); free(v); free(ev); free(ev_asleep);
    }
    qk_par_warm_test(0);
    qk_set_threads(saved_threads);
}

static void test_eigh_all(int n, int kk)
{
    printf("parallel eigendecompositions (n=%d, top %d)\n", n, kk);
    const int splits = 4, ntask = 1 + splits;
    qn_rng rng;
    qn_rng_seed(&rng, 77 + (uint64_t)n);
    double *src = malloc((size_t)ntask * n * n * sizeof(double));
    for (int tsk = 0; tsk < ntask; tsk++) random_gram(src + (size_t)tsk * n * n, n, &rng);
    double *ref = malloc((size_t)ntask * kk * n * sizeof(double)), *refev = malloc((size_t)ntask * kk * sizeof(double));
    double *tmp = malloc((size_t)n * n * sizeof(double));
    for (int tsk = 0; tsk < ntask; tsk++) {
        memcpy(tmp, src + (size_t)tsk * n * n, (size_t)n * n * sizeof(double));
        CHECK(eigh_top(tmp, n, kk, ref + (size_t)tsk * kk * n, refev + (size_t)tsk * kk) == QN_OK, "serial eigh");
    }
    const int before = openblas_get_num_threads ? openblas_get_num_threads() : 0;
    const int saved_threads = qk_max_threads();
    const int counts[] = {1, 2, 4};
    for (unsigned ci = 0; ci < sizeof counts / sizeof *counts; ci++) {
        qk_set_threads(counts[ci]);
        double *g = malloc((size_t)ntask * n * n * sizeof(double)), *v = malloc((size_t)ntask * kk * n * sizeof(double));
        double *ev = malloc((size_t)ntask * kk * sizeof(double));
        memcpy(g, src, (size_t)ntask * n * n * sizeof(double));
        const int64_t runs0 = g_eigh_par_runs;
        qn_blas_enter();
        CHECK(eigh_all(g, g + (size_t)n * n, n, kk, splits, v, ev) == QN_OK, "eigh_all with %d threads", counts[ci]);
        qn_blas_leave();
        CHECK((g_eigh_par_runs > runs0) == (counts[ci] > 1), "%d threads: eigh_all ran %s", counts[ci], g_eigh_par_runs > runs0 ? "side by side" : "serially");
        if (counts[ci] > 1) {
            const char *env = getenv("OMP_WAIT_POLICY");
            const int passive = env && (env[0] == 'p' || env[0] == 'P');
            const struct timespec nap = {0, 5000000};
            memcpy(g, src, (size_t)ntask * n * n * sizeof(double));
            qk_par_warm_test(0);
            nanosleep(&nap, NULL);
            CHECK(!qk_par_warm(), "the team is warm 5 ms after the last region (before eigh_all)");
            qn_blas_enter();
            eigh_all(g, g + (size_t)n * n, n, kk, splits, v, ev);
            qn_blas_leave();
            CHECK(qk_par_warm() == !passive, "eigh_all did not leave the team warm (passive wait policy: %d)", passive);
        }
        for (int tsk = 0; tsk < ntask; tsk++) {
            for (int c = 0; c < kk; c++) {
                CHECK(close_rel(ev[tsk * kk + c], refev[tsk * kk + c], 1e-10), "threads %d task %d: eigenvalue %d is %g, not %g",
                      counts[ci], tsk, c, ev[tsk * kk + c], refev[tsk * kk + c]);
                double d = 0.0;
                for (int j = 0; j < n; j++) d += v[((size_t)tsk * kk + c) * n + j] * ref[((size_t)tsk * kk + c) * n + j];
                CHECK(fabs(fabs(d) - 1.0) < 1e-8, "threads %d task %d: eigenvector %d has |cos| %.12f with the serial one", counts[ci],
                      tsk, c, fabs(d));
            }
        }
        free(g); free(v); free(ev);
    }
    {
        qk_set_threads(4);
        double *g = malloc((size_t)ntask * n * n * sizeof(double)), *v = malloc((size_t)ntask * kk * n * sizeof(double));
        double *ev = malloc((size_t)ntask * kk * sizeof(double));
        memcpy(g, src, (size_t)ntask * n * n * sizeof(double));
        const int64_t runs0 = g_eigh_par_runs;
        int rc = -9;
        _Pragma("omp parallel num_threads(2)")
        _Pragma("omp single")
        rc = eigh_all(g, g + (size_t)n * n, n, kk, splits, v, ev);
        CHECK(rc == QN_OK, "eigh_all inside a parallel region: %d", rc);
        CHECK(g_eigh_par_runs == runs0, "eigh_all nested its threads inside a parallel region");
        CHECK(close_rel(ev[0], refev[0], 1e-10), "nested eigh_all eigenvalue");
        free(g); free(v); free(ev);
    }
    qk_set_threads(saved_threads);
    if (openblas_get_num_threads) CHECK(openblas_get_num_threads() == before, "OpenBLAS threads %d before, %d after", before, openblas_get_num_threads());
    CHECK(g_blas_depth == 0, "BLAS depth counter left at %d", g_blas_depth);
    free(src); free(ref); free(refev); free(tmp);
}

static void test_blas_thread_counter(void)
{
    printf("BLAS thread counter\n");
    if (!openblas_set_num_threads || !openblas_get_num_threads) return;
    const int before = openblas_get_num_threads();
    openblas_set_num_threads(3);
    qn_blas_enter();
    CHECK(openblas_get_num_threads() == 1, "after the first enter: %d threads", openblas_get_num_threads());
    qn_blas_enter();
    CHECK(openblas_get_num_threads() == 1, "after the second enter: %d threads", openblas_get_num_threads());
    qn_blas_leave();
    CHECK(openblas_get_num_threads() == 1, "one leave of two must not restore the count (%d threads)", openblas_get_num_threads());
    qn_blas_leave();
    CHECK(openblas_get_num_threads() == 3, "the last leave restores the saved count: %d threads", openblas_get_num_threads());
    CHECK(g_blas_depth == 0, "depth %d", g_blas_depth);
    openblas_set_num_threads(before);
}

typedef struct {
    const qn_matrix *a;
    const double *b;
    uint64_t seed;
    int k;
    int64_t rows;
    double *x;
    qn_check ck;
    int rc;
    int plain;
    int64_t block_rows;
} job_t;

static void run_job(job_t *j)
{
    qn_sampler *s = NULL;
    j->rc = qn_sampler_new(j->a, &s);
    if (j->rc != QN_OK) return;
    qn_query_opts o;
    qn_query_opts_default(&o);
    o.method = QN_METHOD_EXACT;
    o.allow_fused = !j->plain;
    o.block_rows = j->block_rows;
    qn_rng r;
    qn_rng_seed(&r, j->seed);
    for (int rep = 0; rep < 20 && j->rc == QN_OK; rep++) {
        qn_rng_seed(&r, j->seed);
        j->rc = qn_query(s, j->b, j->k, j->rows, &o, &r, j->x, &j->ck);
    }
    qn_sampler_free(s);
}

static void *job_thread(void *p)
{
    run_job(p);
    return NULL;
}


static double ref_mean(const double *x, int64_t g)
{
    double s = 0.0;
    for (int64_t i = 0; i < g; i++) s += x[i];
    return s / (double)g;
}

static double ref_var1(const double *x, int64_t g)
{
    const double mu = ref_mean(x, g);
    double s = 0.0;
    for (int64_t i = 0; i < g; i++) s += (x[i] - mu) * (x[i] - mu);
    return s / (double)(g - 1);
}

static void ref_finish_check(const double *pred, const double *bv, int64_t g, int shrink, int splits, qn_check *ck)
{
    const int nx = 1 + splits;
    memset(ck, 0, sizeof *ck);
    ck->excess = NAN;
    ck->excess_se = INFINITY;
    ck->loss_sd = NAN;
    double *full = malloc((size_t)g * sizeof(double)), *diff = malloc((size_t)g * sizeof(double));
    double *dis = malloc((size_t)g * sizeof(double)), *col = malloc((size_t)g * sizeof(double));
    double fsum = 0.0, bb = 0.0;
    for (int64_t i = 0; i < g; i++) {
        const double e = pred[i * nx] - bv[i];
        full[i] = e * e;
        fsum += full[i];
        bb += bv[i] * bv[i];
        double d = 0.0;
        for (int j = 1; j <= splits; j++) {
            const double ej = pred[i * nx + j] - bv[i];
            d += ej * ej - full[i];
        }
        diff[i] = d / splits;
    }
    const double denom = fsum / (double)g;
    ck->spread = ck->spread_se = INFINITY;
    if (denom <= 0.0) {
        ck->rel_residual = 0.0;
        goto out;
    }
    const double sg = sqrt((double)g);
    ck->excess = ref_mean(diff, g) / denom;
    ck->excess_se = g > 1 ? sqrt(ref_var1(diff, g)) / sg / denom : INFINITY;
    ck->rel_residual = sqrt(fsum / (bb > DBL_MIN ? bb : DBL_MIN));
    if (splits >= 2) {
        const int npairs = splits * (splits - 1) / 2;
        for (int64_t i = 0; i < g; i++) {
            double acc = 0.0;
            for (int a = 1; a <= splits; a++)
                for (int c = a + 1; c <= splits; c++) {
                    const double d = pred[i * nx + a] - pred[i * nx + c];
                    acc += d * d;
                }
            dis[i] = acc / npairs / (2.0 * shrink);
        }
        ck->spread = ref_mean(dis, g) / denom;
        ck->spread_se = g > 1 ? sqrt(ref_var1(dis, g)) / sg / denom : INFINITY;
    }
    if (splits >= 3 && g > 1) {
        double delta[QK_MAX_GROUPS], noise = 0.0;
        for (int j = 1; j <= splits; j++) {
            for (int64_t i = 0; i < g; i++) {
                const double ej = pred[i * nx + j] - bv[i];
                col[i] = ej * ej - full[i];
            }
            delta[j - 1] = ref_mean(col, g) / denom;
            noise += ref_var1(col, g) / (double)g;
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
out:
    free(full); free(diff); free(dis); free(col);
}

static void ref_moments(const double *pred, const double *bv, int64_t g, int nx, int shrink, long double *sums, long double *devs)
{
    const int splits = nx - 1, nq = 4 + splits;
    const long double pair_div = splits >= 2 ? (long double)(splits * (splits - 1) / 2) * (2.0L * shrink) : 0.0L;
    long double *v = malloc((size_t)g * nq * sizeof(long double));
    for (int64_t i = 0; i < g; i++) {
        const long double b = bv[i], e0 = pred[i * nx] - b, f = e0 * e0;
        long double d = 0.0L, acc = 0.0L;
        v[i * nq + 0] = f;
        v[i * nq + 1] = b * b;
        for (int j = 1; j <= splits; j++) {
            const long double ej = pred[i * nx + j] - b, c = ej * ej - f;
            v[i * nq + 3 + j] = c;
            d += c;
        }
        for (int a = 1; a <= splits; a++)
            for (int c = a + 1; c <= splits; c++) {
                const long double t = (long double)pred[i * nx + a] - pred[i * nx + c];
                acc += t * t;
            }
        v[i * nq + 2] = splits > 0 ? d / splits : 0.0L;
        v[i * nq + 3] = pair_div > 0.0L ? acc / pair_div : 0.0L;
    }
    for (int q = 0; q < nq; q++) {
        long double s = 0.0L, dv = 0.0L;
        for (int64_t i = 0; i < g; i++) s += v[i * nq + q];
        sums[q] = s;
        if (q >= 2) {
            for (int64_t i = 0; i < g; i++) dv += (v[i * nq + q] - s / g) * (v[i * nq + q] - s / g);
            devs[q] = dv;
        } else devs[q] = 0.0L;
    }
    free(v);
}

static void test_check_moments(void)
{
    printf("check moments\n");
    qn_rng rng;
    qn_rng_seed(&rng, 2718);
    const int64_t gs[] = {1, 2, 7, 255, 256, 257, 511, 513, 1000, 5000, 20000};
    const int splitss[] = {1, 2, 3, 4, 8, 16};
    const int slots[] = {1, 2, 3, 4, 7};
    const int64_t regions_start = qk_query_par_regions();
    for (unsigned gi = 0; gi < sizeof gs / sizeof *gs; gi++)
        for (unsigned si = 0; si < sizeof splitss / sizeof *splitss; si++) {
            const int64_t g = gs[gi];
            const int splits = splitss[si], nx = 1 + splits, shrink = splits + (int)(gi % 3);
            double *pred = malloc((size_t)(g * nx) * sizeof(double)), *bv = malloc((size_t)g * sizeof(double));
            for (int64_t i = 0; i < g; i++) {
                bv[i] = 3.0 * nrm(&rng) + 1.0;
                const double share_bias = 0.2 * nrm(&rng);
                for (int j = 0; j < nx; j++) pred[i * nx + j] = bv[i] + 0.5 * nrm(&rng) + (j > 0 ? share_bias * j : 0.0);
            }
            long double rs[QK_CHECK_Q] = {0}, rd[QK_CHECK_Q] = {0};
            ref_moments(pred, bv, g, nx, shrink, rs, rd);
            double s1[QK_CHECK_Q], d1[QK_CHECK_Q];
            qk_query_par_test(0, 1);
            CHECK(qk_check_moments(pred, bv, g, nx, shrink, s1, d1) == 0, "moments, 1 slot");
            int ok = 1;
            for (int q = 0; q < 4 + splits; q++) {
                const long double tol_s = 1e-12L * (fabsl(rs[q]) + 1e-300L) + 1e-13L, tol_d = 1e-11L * (fabsl(rd[q]) + 1e-300L) + 1e-13L;
                ok &= fabsl((long double)s1[q] - rs[q]) <= tol_s && fabsl((long double)d1[q] - rd[q]) <= tol_d;
            }
            CHECK(ok, "moments differ from the long double reference (g=%ld, splits=%d)", (long)g, splits);
            for (int q = 4 + splits; q < QK_CHECK_Q; q++) ok &= s1[q] == 0.0 && d1[q] == 0.0;
            CHECK(ok, "entries past the shares are not zero (g=%ld, splits=%d)", (long)g, splits);
            digest(s1, sizeof s1);
            digest(d1, sizeof d1);
            for (unsigned k = 1; k < sizeof slots / sizeof *slots; k++) {
                double sk[QK_CHECK_Q], dk[QK_CHECK_Q];
                qk_query_par_test(0, slots[k]);
                CHECK(qk_check_moments(pred, bv, g, nx, shrink, sk, dk) == 0, "moments, %d slots", slots[k]);
                CHECK(!memcmp(s1, sk, sizeof s1) && !memcmp(d1, dk, sizeof d1), "moments with %d slots differ from 1 slot (g=%ld, splits=%d)",
                      slots[k], (long)g, splits);
            }
            qk_query_par_test(0, 0);
            free(pred); free(bv);
        }
    CHECK(qk_query_par_regions() > regions_start || qk_max_threads() < 2, "the moments never ran threaded");

    const int64_t fg[] = {1, 2, 3, 40, 300, 4000, 30000};
    const int fsplits[] = {1, 2, 3, 4, 6};
    for (unsigned gi = 0; gi < sizeof fg / sizeof *fg; gi++)
        for (unsigned si = 0; si < sizeof fsplits / sizeof *fsplits; si++)
            for (int variant = 0; variant < 3; variant++) {
                const int64_t g = fg[gi];
                const int splits = fsplits[si], nx = 1 + splits, shrink = splits + 1;
                double *pred = malloc((size_t)(g * nx) * sizeof(double)), *bv = malloc((size_t)g * sizeof(double));
                for (int64_t i = 0; i < g; i++) {
                    bv[i] = nrm(&rng);
                    for (int j = 0; j < nx; j++) {
                        double e = 0.4 * nrm(&rng);
                        if (variant == 1 && j > 0) e += 0.3 * j;
                        if (variant == 2) e = 0.0;
                        pred[i * nx + j] = bv[i] + e;
                    }
                }
                qn_check got, want;
                finish_check(pred, bv, g, shrink, splits, QN_ROUTE_EXACT, &got);
                ref_finish_check(pred, bv, g, shrink, splits, &want);
                int ok = 1;
                const double v1[6] = {got.spread, got.spread_se, got.rel_residual, got.excess, got.excess_se, got.loss_sd};
                const double v2[6] = {want.spread, want.spread_se, want.rel_residual, want.excess, want.excess_se, want.loss_sd};
                for (int f = 0; f < 6; f++) ok &= f == 5 ? close_rel(v1[f], v2[f], 1e-6) : close_rel(v1[f], v2[f], 1e-10);
                CHECK(ok, "finish_check differs from the previous computation (g=%ld, splits=%d, variant %d): spread %g/%g se %g/%g rel %g/%g excess %g/%g se %g/%g loss_sd %g/%g",
                      (long)g, splits, variant, v1[0], v2[0], v1[1], v2[1], v1[2], v2[2], v1[3], v2[3], v1[4], v2[4], v1[5], v2[5]);
                CHECK(got.val_draws == g && got.splits == splits && got.shrink == shrink, "check fields");
                free(pred); free(bv);
            }

    {
        double p[4] = {1, 2, 3, 4}, b[2] = {1, 2}, s[QK_CHECK_Q], d[QK_CHECK_Q];
        CHECK(qk_check_moments(p, b, 0, 2, 2, s, d) == -3, "g = 0");
        CHECK(qk_check_moments(p, b, 2, 0, 2, s, d) == -3, "nx = 0");
        CHECK(qk_check_moments(p, b, 2, QK_MAX_GROUPS + 2, 2, s, d) == -3, "too many shares");
        CHECK(qk_check_moments(p, b, 2, 2, 0, s, d) == -3, "shrink = 0");
        qn_check ck;
        finish_check(p, b, 0, 2, 1, QN_ROUTE_EXACT, &ck);
        CHECK(isinf(ck.spread) && isinf(ck.spread_se) && isnan(ck.excess) && ck.rel_residual == 0.0 && ck.val_draws == 0,
              "finish_check with no validation rows: spread %g, excess %g", ck.spread, ck.excess);
        finish_check(p, b, 2, 2, QK_MAX_GROUPS + 1, QN_ROUTE_EXACT, &ck);
        CHECK(isinf(ck.spread) && isinf(ck.spread_se) && isnan(ck.excess) && ck.rel_residual == 0.0,
              "finish_check with too many shares: spread %g, excess %g", ck.spread, ck.excess);
        finish_check(p, b, 2, 0, 1, QN_ROUTE_EXACT, &ck);
        CHECK(isinf(ck.spread) && isinf(ck.spread_se) && isnan(ck.excess) && ck.rel_residual == 0.0,
              "finish_check with shrink 0: spread %g, excess %g", ck.spread, ck.excess);
        const int64_t g = 3000;
        double *pred = malloc((size_t)(g * 5) * sizeof(double)), *bv = malloc((size_t)g * sizeof(double));
        for (int64_t i = 0; i < g; i++) {
            bv[i] = nrm(&rng);
            for (int j = 0; j < 5; j++) pred[i * 5 + j] = bv[i] + 0.3 * nrm(&rng);
        }
        pred[1234 * 5 + 2] = NAN;
        double s1[QK_CHECK_Q], d1[QK_CHECK_Q], s4[QK_CHECK_Q], d4[QK_CHECK_Q];
        qk_query_par_test(0, 1);
        qk_check_moments(pred, bv, g, 5, 4, s1, d1);
        qk_query_par_test(0, 4);
        qk_check_moments(pred, bv, g, 5, 4, s4, d4);
        qk_query_par_test(0, 0);
        CHECK(isnan(s1[2]) && isnan(s1[3]) && isnan(s1[5]) && isnan(d1[3]), "a NaN prediction reaches the sums it enters");
        CHECK(!isnan(s1[0]) && !isnan(s1[4]) && !isnan(s1[6]), "and not the ones it does not (full error, share 0, share 2)");
        CHECK(!memcmp(s1, s4, sizeof s1) || (isnan(s1[2]) && isnan(s4[2])), "NaN sums at 1 and 4 slots");
        free(pred); free(bv);
    }

    if (qk_max_threads() > 1) {
        const int64_t big = 1 << 18, small = 300;
        double *pred = malloc((size_t)(big * 5) * sizeof(double)), *bv = malloc((size_t)big * sizeof(double));
        for (int64_t i = 0; i < big; i++) {
            bv[i] = nrm(&rng);
            for (int j = 0; j < 5; j++) pred[i * 5 + j] = bv[i] + 0.3 * nrm(&rng);
        }
        double s1[QK_CHECK_Q], d1[QK_CHECK_Q];
        qk_query_par_test(0, 0);
        int64_t r0 = qk_query_par_regions();
        qk_check_moments(pred, bv, small, 5, 4, s1, d1);
        CHECK(qk_query_par_regions() == r0, "a check of %ld rows opened a threaded region", (long)small);
        r0 = qk_query_par_regions();
        qk_check_moments(pred, bv, big, 5, 4, s1, d1);
        CHECK(qk_query_par_regions() == r0 + 1, "a check of %ld rows opened %ld threaded regions", (long)big, (long)(qk_query_par_regions() - r0));
        qk_query_par_test(1 << 10, 0);
        r0 = qk_query_par_regions();
        qk_check_moments(pred, bv, 2048, 5, 4, s1, d1);
        CHECK(qk_query_par_regions() == r0 + 1, "lowering min_macs 1024-fold did not lower the check threshold");
        qk_query_par_test(0, 4);
        double sn[QK_CHECK_Q], dn[QK_CHECK_Q], sf[QK_CHECK_Q], df[QK_CHECK_Q];
        qk_check_moments(pred, bv, 5000, 5, 4, sf, df);
        const int64_t regions = qk_query_par_regions();
        _Pragma("omp parallel num_threads(2)")
        _Pragma("omp single")
        qk_check_moments(pred, bv, 5000, 5, 4, sn, dn);
        CHECK(qk_query_par_regions() == regions, "the moments opened a nested threaded region");
        CHECK(!memcmp(sf, sn, sizeof sf) && !memcmp(df, dn, sizeof df), "moments inside a parallel region differ from the threaded ones");
        qk_query_par_test(0, 0);
        free(pred); free(bv);
    }
}


static int64_t ref_lookup(const double *cdf, int64_t m, double u)
{
    int64_t lo = 0, hi = m;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (cdf[mid] <= u) lo = mid + 1;
        else hi = mid;
    }
    return lo > m - 1 ? m - 1 : lo;
}

static void ref_sorted_uniforms(qn_rng *r, int64_t count, double scale, double *u)
{
    double acc = 0.0;
    for (int64_t i = 0; i < count; i++) {
        acc += -log(1.0 - qn_rng_uniform(r));
        u[i] = acc;
    }
    const double total = acc + -log(1.0 - qn_rng_uniform(r));
    const double f = total > 0.0 ? scale / total : 0.0;
    for (int64_t i = 0; i < count; i++) u[i] *= f;
}

static void test_threaded_draw(void)
{
    printf("threaded draws\n");
    const int slots[] = {1, 2, 3, 4, 7};
    const int nslots = (int)(sizeof slots / sizeof *slots);
    const int64_t counts[] = {0, 1, 15, 16, 17, 31, 32, 33, 255, 256, 257, 1000, 4097, 5000};
    const int ncounts = (int)(sizeof counts / sizeof *counts);
    const int64_t ms[] = {1, 2, 7, 100, 5000, 100003};
    qk_par_warm_test(-1);
    qn_rng rng;
    qn_rng_seed(&rng, 4242);
    const int64_t regions_start = qk_query_par_regions();

    for (unsigned mi = 0; mi < sizeof ms / sizeof *ms; mi++) {
        const int64_t m = ms[mi];
        double *norms = malloc((size_t)m * sizeof(double)), *cdf = malloc((size_t)m * sizeof(double));
        double acc = 0.0;
        for (int64_t i = 0; i < m; i++) {
            norms[i] = (i % 11 == 3) ? 0.0 : (i % 17 == 5 ? 50.0 : 0.25 + qn_rng_uniform(&rng));
            acc += norms[i];
            cdf[i] = acc;
        }
        const double fro = acc > 0.0 ? acc : 1.0;
        const int64_t nb = m / 8 > 0 ? m / 8 : 1;
        const double scale = (double)nb / fro;
        uint32_t *tab = malloc((size_t)(nb + 1) * sizeof(uint32_t));
        CHECK(qk_build_buckets(cdf, m, nb, scale, tab) == 0, "table for m=%ld", (long)m);
        for (int ci = 0; ci < ncounts; ci++) {
            const int64_t cnt = counts[ci];
            double *u = malloc((size_t)(cnt + 1) * sizeof(double));
            ref_sorted_uniforms(&rng, cnt, fro, u);
            if (cnt > 3) {
                u[0] = 0.0;
                u[cnt / 2] = fro;
                u[cnt - 1] = fro * 2.0;
            }
            int64_t *i0 = malloc((size_t)(cnt + 1) * sizeof(int64_t)), *j0 = malloc((size_t)(cnt + 1) * sizeof(int64_t));
            double *p0 = malloc((size_t)(cnt + 1) * sizeof(double)), *q0 = malloc((size_t)(cnt + 1) * sizeof(double));
            qk_query_par_test(0, 1);
            CHECK(qk_sample_rows(cdf, norms, m, u, cnt, fro, i0, p0) == 0, "plain, 1 slot");
            CHECK(qk_sample_rows_bucketed(cdf, norms, m, tab, nb, scale, u, cnt, fro, j0, q0) == 0, "bucketed, 1 slot");
            int ok = 1;
            for (int64_t i = 0; i < cnt; i++) ok &= i0[i] == ref_lookup(cdf, m, u[i]) && p0[i] == norms[i0[i]] / fro;
            CHECK(ok, "the plain lookup is not the searchsorted answer (m=%ld, count=%ld)", (long)m, (long)cnt);
            CHECK(!memcmp(i0, j0, (size_t)cnt * sizeof(int64_t)) && !memcmp(p0, q0, (size_t)cnt * sizeof(double)),
                  "table and plain search differ (m=%ld, count=%ld)", (long)m, (long)cnt);
            digest(i0, (size_t)cnt * sizeof(int64_t));
            digest(p0, (size_t)cnt * sizeof(double));
            for (int si = 1; si < nslots; si++) {
                int64_t *i1 = malloc((size_t)(cnt + 1) * sizeof(int64_t)), *j1 = malloc((size_t)(cnt + 1) * sizeof(int64_t));
                double *p1 = malloc((size_t)(cnt + 1) * sizeof(double)), *q1 = malloc((size_t)(cnt + 1) * sizeof(double));
                qk_query_par_test(0, slots[si]);
                const int ra = qk_sample_rows(cdf, norms, m, u, cnt, fro, i1, p1);
                const int rb = qk_sample_rows_bucketed(cdf, norms, m, tab, nb, scale, u, cnt, fro, j1, q1);
                CHECK(ra == 0 && rb == 0, "return codes %d %d", ra, rb);
                CHECK(!memcmp(i0, i1, (size_t)cnt * sizeof(int64_t)) && !memcmp(p0, p1, (size_t)cnt * sizeof(double)),
                      "plain lookup with %d slots differs from serial (m=%ld, count=%ld)", slots[si], (long)m, (long)cnt);
                CHECK(!memcmp(i0, j1, (size_t)cnt * sizeof(int64_t)) && !memcmp(p0, q1, (size_t)cnt * sizeof(double)),
                      "bucketed lookup with %d slots differs from serial (m=%ld, count=%ld)", slots[si], (long)m, (long)cnt);
                free(i1); free(j1); free(p1); free(q1);
            }
            qk_query_par_test(0, 0);
            free(u); free(i0); free(j0); free(p0); free(q0);
        }
        free(norms); free(cdf); free(tab);
    }
    CHECK(qk_query_par_regions() > regions_start || qk_max_threads() < 2, "the threaded lookups never ran threaded");

    {
        const int64_t m = 5000, cnt = 600;
        double *norms = malloc((size_t)m * sizeof(double)), *cdf = malloc((size_t)m * sizeof(double)), *u = malloc((size_t)cnt * sizeof(double));
        double acc = 0.0;
        for (int64_t i = 0; i < m; i++) { norms[i] = 0.5 + qn_rng_uniform(&rng); acc += norms[i]; cdf[i] = acc; }
        ref_sorted_uniforms(&rng, cnt, acc, u);
        u[7] = NAN; u[100] = INFINITY; u[101] = -INFINITY; u[599] = NAN;
        const int64_t nb = m / 8;
        const double scale = (double)nb / acc;
        uint32_t *tab = malloc((size_t)(nb + 1) * sizeof(uint32_t));
        CHECK(qk_build_buckets(cdf, m, nb, scale, tab) == 0, "table");
        int64_t *a0 = malloc((size_t)cnt * sizeof(int64_t)), *a1 = malloc((size_t)cnt * sizeof(int64_t));
        int64_t *b0 = malloc((size_t)cnt * sizeof(int64_t)), *b1 = malloc((size_t)cnt * sizeof(int64_t));
        double *pa = malloc((size_t)cnt * sizeof(double)), *pb = malloc((size_t)cnt * sizeof(double));
        qk_query_par_test(0, 1);
        qk_sample_rows(cdf, norms, m, u, cnt, acc, a0, pa);
        qk_sample_rows_bucketed(cdf, norms, m, tab, nb, scale, u, cnt, acc, b0, pb);
        qk_query_par_test(0, 4);
        qk_sample_rows(cdf, norms, m, u, cnt, acc, a1, pa);
        qk_sample_rows_bucketed(cdf, norms, m, tab, nb, scale, u, cnt, acc, b1, pb);
        qk_query_par_test(0, 0);
        CHECK(!memcmp(a0, a1, (size_t)cnt * sizeof(int64_t)), "plain lookup of NaN / infinite values differs between 1 and 4 slots");
        CHECK(!memcmp(b0, b1, (size_t)cnt * sizeof(int64_t)), "bucketed lookup of NaN / infinite values differs between 1 and 4 slots");
        CHECK(b0[7] == m - 1 && b0[100] == m - 1 && b0[101] == 0 && b0[599] == m - 1, "NaN sorts last, -inf first, +inf last: %ld %ld %ld %ld",
              (long)b0[7], (long)b0[100], (long)b0[101], (long)b0[599]);
        free(norms); free(cdf); free(u); free(tab); free(a0); free(a1); free(b0); free(b1); free(pa); free(pb);
    }

    {
        static const struct { uint64_t seed, state[4], out[4]; double uni[3]; } gold[] = {
            {0ULL, {0xe220a8397b1dcdafULL, 0x6e789e6aa1b965f4ULL, 0x06c45d188009454fULL, 0xf88bb8a8724c81ecULL},
             {0x99ec5f36cb75f2b4ULL, 0xbf6e1f784956452aULL, 0x1a5f849d4933e6e0ULL, 0x6aa594f1262d2d2cULL},
             {0.7329967790569901, 0.9997484362337864, 0.42221152382531557}},
            {12345ULL, {0x22118258a9d111a0ULL, 0x346edce5f713f8edULL, 0x1e9a57bc80e6721dULL, 0x2d160e7e5c3f42caULL},
             {0xbe6a36374160d49bULL, 0x214aaa0637a688c6ULL, 0xf69d16de9954d388ULL, 0x0c60048c4e96e033ULL},
             {0.5551828553264562, 0.010678059450374033, 0.15977730227725195}},
            {9223372036854775815ULL, {0x63dc0bbbddd40fa8ULL, 0x95661d0e8e94c4ecULL, 0xf72b151eb23201feULL, 0xa3ffb117f2cedf44ULL},
             {0x798dc788134ec21dULL, 0x3ed29b5096d1591bULL, 0x81b93f281f5cc1f9ULL, 0x9640822127bbb903ULL},
             {0.12301319157333124, 0.8905106631393876, 0.36106251416677837}},
        };
        for (unsigned g = 0; g < sizeof gold / sizeof *gold; g++) {
            qn_rng ra, rb;
            qn_rng_seed(&ra, gold[g].seed);
            qn_rng_seed(&rb, gold[g].seed);
            int ok = !memcmp(ra.s, gold[g].state, sizeof ra.s);
            for (int i = 0; i < 4; i++) ok &= qn_rng_u64(&ra) == gold[g].out[i] && rng_next(&rb) == gold[g].out[i];
            for (int i = 0; i < 3; i++) ok &= qn_rng_uniform(&ra) == gold[g].uni[i] && rng_unif(&rb) == gold[g].uni[i];
            CHECK(ok, "the generator's stream for seed %lu is not the pinned one", (unsigned long)gold[g].seed);
            CHECK(!memcmp(&ra, &rb, sizeof ra), "exported and inline generator states differ (seed %lu)", (unsigned long)gold[g].seed);
        }
    }

    {
        double x[SU_BLOCK], e[SU_BLOCK], worst = 0.0;
        int64_t checked = 0, bad = 0;
        qn_rng lr;
        qn_rng_seed(&lr, 4242);
        for (int rep = 0; rep < 3000; rep++) {
            for (int i = 0; i < SU_BLOCK; i++) {
                const double r = qn_rng_uniform(&lr);
                const int j = (int)(qn_rng_u64(&lr) % 53);
                double v;
                switch (rep % 6) {
                case 1: v = 1.0 - r * r * r * r * 1e-9; break;
                case 2: v = r * 1e-6 + 0x1p-53; break;
                case 3: v = ldexp(1.0 + (r - 0.5) * 1e-3, -j); break;
                case 4: v = ldexp(0.7071067811865476 * (1.0 + (r - 0.5) * 1e-14), -j); break;
                default: v = 1.0 - r; break;
                }
                x[i] = v > 1.0 ? 1.0 : (v < 0x1p-53 ? 0x1p-53 : v);
            }
            if (rep == 0) {
                const double sp[] = {1.0, 0.5, 0x1p-53, 1.0 - 0x1p-53, 0.7071067811865476, 0.7071067811865475, 0.7071067811865477,
                                     1.4142135623730951 / 2.0, 0.25, 0x1p-52, 0.5 + 0x1p-53, 0.9999999999999999, 0.9, 0.1};
                for (unsigned q = 0; q < sizeof sp / sizeof *sp; q++) x[q] = sp[q];
            }
            neg_log_block(x, e);
            for (int i = 0; i < SU_BLOCK; i++) {
                const long double ref = -logl((long double)x[i]);
                const double err = ref == 0.0L ? fabs(e[i]) : (double)fabsl((e[i] - ref) / ref);
                if (!(err <= 4.5e-16)) bad++;
                if (err > worst) worst = err;
                checked++;
            }
        }
        CHECK(bad == 0, "vector logarithm: %ld of %ld values off by more than 4.5e-16 (worst %.3g)", (long)bad, (long)checked, worst);
        for (int i = 0; i < SU_BLOCK; i++) x[i] = 1.0;
        neg_log_block(x, e);
        int zeros = 1;
        for (int i = 0; i < SU_BLOCK; i++) zeros &= e[i] == 0.0;
        CHECK(zeros, "a padded block of ones does not give zeros");
    }

    const int64_t ucounts[] = {0, 1, 100, 255, 256, 257, 16383, 40000, 100003};
    for (unsigned c = 0; c < sizeof ucounts / sizeof *ucounts; c++) {
        const int64_t cnt = ucounts[c];
        double *want = malloc((size_t)(cnt + 1) * sizeof(double)), *got = malloc((size_t)(cnt + 1) * sizeof(double));
        qn_rng r0, r1;
        qn_rng_seed(&r0, 99 + c);
        qn_rng_seed(&r1, 99 + c);
        ref_sorted_uniforms(&r0, cnt, 7.5, want);
        sorted_uniforms(&r1, cnt, 7.5, got);
        int near = 1, sorted = 1, inside = 1;
        for (int64_t i = 0; i < cnt; i++) {
            near &= fabs(got[i] - want[i]) <= 1e-12 * want[i] + 1e-300;
            sorted &= i == 0 || got[i] >= got[i - 1];
            inside &= got[i] >= 0.0 && got[i] <= 7.5;
        }
        CHECK(near, "sorted uniforms differ from the plain draw by more than 1e-12 relative (count %ld)", (long)cnt);
        CHECK(sorted && inside, "sorted uniforms are not sorted or leave [0, scale] (count %ld)", (long)cnt);
        CHECK(!memcmp(&r0, &r1, sizeof r0), "the generator is not where the plain draw leaves it (count %ld)", (long)cnt);
        digest(got, (size_t)cnt * sizeof(double));
        free(want); free(got);
    }

    for (int ci = 0; ci < ncounts; ci++) {
        const int64_t cnt = counts[ci], m = 1000;
        double *b = malloc((size_t)m * sizeof(double)), *w = malloc((size_t)(cnt + 1) * sizeof(double));
        int64_t *idx = malloc((size_t)(cnt + 1) * sizeof(int64_t));
        for (int64_t i = 0; i < m; i++) b[i] = nrm(&rng);
        for (int64_t i = 0; i < cnt; i++) { idx[i] = (int64_t)rng_below(&rng, (uint64_t)m); w[i] = 0.5 + qn_rng_uniform(&rng); }
        for (int si = 0; si < nslots; si++) {
            double *bs = malloc((size_t)(cnt + 1) * sizeof(double)), *bws = malloc((size_t)(cnt + 1) * sizeof(double));
            qk_query_par_test(0, slots[si]);
            const int rc = qk_gather_targets(b, m, idx, cnt, w, bs, bws);
            qk_query_par_test(0, 0);
            int ok = rc == 0;
            for (int64_t i = 0; i < cnt; i++) ok &= bs[i] == b[idx[i]] && bws[i] == b[idx[i]] * w[i];
            CHECK(ok, "target gather with %d slots (count %ld)", slots[si], (long)cnt);
            digest(bws, (size_t)cnt * sizeof(double));
            free(bs); free(bws);
        }
        if (cnt > 40) {
            idx[cnt / 3] = m;
            idx[cnt - 2] = -1;
            for (int si = 0; si < nslots; si++) {
                double *bs = malloc((size_t)cnt * sizeof(double)), *bws = malloc((size_t)cnt * sizeof(double));
                for (int64_t i = 0; i < cnt; i++) bs[i] = bws[i] = -777.0;
                qk_query_par_test(0, slots[si]);
                const int rc = qk_gather_targets(b, m, idx, cnt, w, bs, bws);
                qk_query_par_test(0, 0);
                int ok = rc == -1;
                for (int64_t i = 0; i < cnt; i++) {
                    if (i == cnt / 3 || i == cnt - 2) ok &= bs[i] == -777.0 && bws[i] == -777.0;
                    else ok &= bs[i] == b[idx[i]] && bws[i] == b[idx[i]] * w[i];
                }
                CHECK(ok, "target gather with a bad index, %d slots (count %ld), rc %d", slots[si], (long)cnt, rc);
                free(bs); free(bws);
            }
        }
        free(b); free(w); free(idx);
    }
    for (int ci = 0; ci < ncounts; ci++) {
        const int64_t cnt = counts[ci], m = 1000;
        double *b = malloc((size_t)m * sizeof(double));
        int64_t *idx = malloc((size_t)(cnt + 1) * sizeof(int64_t));
        for (int64_t i = 0; i < m; i++) b[i] = nrm(&rng);
        for (int64_t i = 0; i < cnt; i++) idx[i] = (int64_t)rng_below(&rng, (uint64_t)m);
        for (int bad = 0; bad < 2; bad++) {
            if (bad && cnt <= 40) break;
            if (bad) {
                idx[cnt / 2] = -5;
                idx[cnt - 1] = m + 3;
            }
            for (int si = 0; si < nslots; si++) {
                double *bs = malloc((size_t)(cnt + 1) * sizeof(double));
                for (int64_t i = 0; i <= cnt; i++) bs[i] = -777.0;
                qk_query_par_test(0, slots[si]);
                const int rc = qk_gather_targets(b, m, idx, cnt, NULL, bs, NULL);
                qk_query_par_test(0, 0);
                int ok = rc == (bad ? -1 : 0) && bs[cnt] == -777.0;
                for (int64_t i = 0; i < cnt; i++) {
                    if (bad && (i == cnt / 2 || i == cnt - 1)) ok &= bs[i] == -777.0;
                    else ok &= bs[i] == b[idx[i]];
                }
                CHECK(ok, "target gather without weights%s, %d slots (count %ld), rc %d", bad ? " and a bad index" : "", slots[si], (long)cnt, rc);
                digest(bs, (size_t)cnt * sizeof(double));
                free(bs);
            }
        }
        free(b); free(idx);
    }
    {
        double dummy[1] = {0};
        int64_t di[1] = {0};
        CHECK(qk_gather_targets(dummy, 1, di, -1, NULL, dummy, NULL) == -3 && qk_gather_targets(dummy, 1, di, 0, NULL, dummy, NULL) == 0,
              "bad and empty sizes of the weight-free target gather");
        CHECK(qk_gather_targets(dummy, 1, di, -1, dummy, dummy, dummy) == -3 && qk_gather_targets(dummy, -1, di, 1, dummy, dummy, dummy) == -3,
              "bad sizes of the target gather");
        CHECK(qk_gather_targets(dummy, 1, di, 0, dummy, dummy, dummy) == 0, "empty target gather");
    }

    {
        const int64_t wc[] = {0, 1, 2, 255, 256, 257, 4097, 5000, 100003};
        for (unsigned ci = 0; ci < sizeof wc / sizeof *wc; ci++) {
            const int64_t cnt = wc[ci];
            double *p = malloc((size_t)(cnt + 2) * sizeof(double)), *want = malloc((size_t)(cnt + 2) * sizeof(double));
            double *got = malloc((size_t)(cnt + 2) * sizeof(double));
            for (int64_t i = 0; i < cnt; i++) p[i] = 1e-9 + qn_rng_uniform(&rng);
            if (cnt > 40) { p[3] = 0.0; p[cnt / 2] = INFINITY; p[cnt - 2] = 1e-310; }
            for (int64_t i = 0; i < cnt; i++) want[i] = 1.0 / sqrt((double)cnt * p[i]);
            for (int si = 0; si < nslots; si++) {
                memcpy(got, p, (size_t)cnt * sizeof(double));
                got[cnt] = -777.0;
                qk_query_par_test(0, slots[si]);
                qk_draw_weights(got, cnt);
                qk_query_par_test(0, 0);
                CHECK(!memcmp(got, want, (size_t)cnt * sizeof(double)) && got[cnt] == -777.0,
                      "importance weights with %d slots (count %ld)", slots[si], (long)cnt);
                digest(got, (size_t)cnt * sizeof(double));
            }
            free(p); free(want); free(got);
        }
        double d1[2] = {0.25, 0.5};
        qk_draw_weights(d1, 0);
        qk_draw_weights(d1, -5);
        CHECK(d1[0] == 0.25 && d1[1] == 0.5, "the weights of an empty or negative draw touched the array");
    }

    {
        const int64_t cnt = 20000;
        double *p = malloc((size_t)cnt * sizeof(double)), *a = malloc((size_t)cnt * sizeof(double)), *b = malloc((size_t)cnt * sizeof(double));
        for (int64_t i = 0; i < cnt; i++) p[i] = 1e-9 + qn_rng_uniform(&rng);
        memcpy(a, p, (size_t)cnt * sizeof(double));
        memcpy(b, p, (size_t)cnt * sizeof(double));
        qk_query_par_test(0, 1);
        qk_draw_weights(a, cnt);
        qk_query_par_test(0, 4);
        const int64_t regions = qk_query_par_regions();
        _Pragma("omp parallel num_threads(2)")
        _Pragma("omp single")
        qk_draw_weights(b, cnt);
        CHECK(!memcmp(a, b, (size_t)cnt * sizeof(double)), "importance weights inside a parallel region");
        CHECK(qk_query_par_regions() == regions, "the weights opened a nested threaded region");
        qk_query_par_test(0, 0);
        free(p); free(a); free(b);
    }

    if (qk_max_threads() > 1) {
        const int64_t big = 131072, small = 64, mid = 2048;
        double *p = malloc((size_t)big * sizeof(double));
        for (int64_t i = 0; i < big; i++) p[i] = 1.0 + qn_rng_uniform(&rng);
        qk_query_par_test(0, 0);
        int64_t r0 = qk_query_par_regions();
        qk_draw_weights(p, small);
        CHECK(qk_query_par_regions() == r0, "the weights of %ld rows opened a threaded region", (long)small);
        qk_draw_weights(p, mid);
        CHECK(qk_query_par_regions() == r0, "the weights of %ld rows opened a threaded region with the default threshold", (long)mid);
        qk_query_par_test(1 << 10, 0);
        qk_draw_weights(p, mid);
        CHECK(qk_query_par_regions() == r0 + 1, "lowering min_macs 1024-fold did not lower the weights threshold");
        qk_query_par_test(0, 0);
        r0 = qk_query_par_regions();
        qk_draw_weights(p, big);
        CHECK(qk_query_par_regions() == r0 + 1, "the weights of %ld rows opened %ld threaded regions", (long)big, (long)(qk_query_par_regions() - r0));
        free(p);
    }

    {
        const int64_t m = 5000, cnt = 4000;
        double *norms = malloc((size_t)m * sizeof(double)), *cdf = malloc((size_t)m * sizeof(double)), *u = malloc((size_t)cnt * sizeof(double));
        double acc = 0.0;
        for (int64_t i = 0; i < m; i++) { norms[i] = 0.5 + qn_rng_uniform(&rng); acc += norms[i]; cdf[i] = acc; }
        ref_sorted_uniforms(&rng, cnt, acc, u);
        int64_t *a = malloc((size_t)cnt * sizeof(int64_t)), *b = malloc((size_t)cnt * sizeof(int64_t));
        double *pa = malloc((size_t)cnt * sizeof(double)), *pb = malloc((size_t)cnt * sizeof(double));
        double *tb = malloc((size_t)m * sizeof(double)), *w = malloc((size_t)cnt * sizeof(double));
        double *s0 = malloc((size_t)cnt * sizeof(double)), *s1 = malloc((size_t)cnt * sizeof(double));
        double *z0 = malloc((size_t)cnt * sizeof(double)), *z1 = malloc((size_t)cnt * sizeof(double));
        for (int64_t i = 0; i < m; i++) tb[i] = nrm(&rng);
        for (int64_t i = 0; i < cnt; i++) w[i] = 0.5 + qn_rng_uniform(&rng);
        qk_query_par_test(0, 1);
        qk_sample_rows(cdf, norms, m, u, cnt, acc, a, pa);
        qk_gather_targets(tb, m, a, cnt, w, s0, z0);
        qk_query_par_test(0, 4);
        const int64_t regions = qk_query_par_regions();
        _Pragma("omp parallel num_threads(2)")
        _Pragma("omp single")
        {
            qk_sample_rows(cdf, norms, m, u, cnt, acc, b, pb);
            qk_gather_targets(tb, m, b, cnt, w, s1, z1);
        }
        CHECK(!memcmp(a, b, (size_t)cnt * sizeof(int64_t)) && !memcmp(pa, pb, (size_t)cnt * sizeof(double)), "lookup inside a parallel region");
        CHECK(!memcmp(s0, s1, (size_t)cnt * sizeof(double)) && !memcmp(z0, z1, (size_t)cnt * sizeof(double)), "target gather inside a parallel region");
        CHECK(qk_query_par_regions() == regions, "a draw kernel opened a nested threaded region");
        qk_query_par_test(0, 0);
        free(norms); free(cdf); free(u); free(a); free(b); free(pa); free(pb); free(tb); free(w); free(s0); free(s1); free(z0); free(z1);
    }

    if (qk_max_threads() > 1) {
        const int64_t m = 20000;
        double *norms = malloc((size_t)m * sizeof(double)), *cdf = malloc((size_t)m * sizeof(double));
        double acc = 0.0;
        for (int64_t i = 0; i < m; i++) { norms[i] = 1.0; acc += 1.0; cdf[i] = acc; }
        const int64_t big = 131072, small = 64;
        double *u = malloc((size_t)big * sizeof(double));
        int64_t *ix = malloc((size_t)big * sizeof(int64_t));
        double *pr = malloc((size_t)big * sizeof(double));
        ref_sorted_uniforms(&rng, big, acc, u);
        qk_query_par_test(0, 0);
        int64_t r0 = qk_query_par_regions();
        qk_sample_rows(cdf, norms, m, u, small, acc, ix, pr);
        CHECK(qk_query_par_regions() == r0, "a draw of %ld lookups opened a threaded region", (long)small);
        r0 = qk_query_par_regions();
        qk_sample_rows(cdf, norms, m, u, big, acc, ix, pr);
        CHECK(qk_query_par_regions() == r0 + 1, "a draw of %ld lookups opened %ld threaded regions", (long)big, (long)(qk_query_par_regions() - r0));
        free(norms); free(cdf); free(u); free(ix); free(pr);
    }

    if (qk_max_threads() > 1) {
        const int64_t m = 2000, cnt = 256;
        double *norms = malloc((size_t)m * sizeof(double)), *cdf = malloc((size_t)m * sizeof(double)), *u = malloc((size_t)cnt * sizeof(double));
        int64_t *ix = malloc((size_t)cnt * sizeof(int64_t));
        double *pr = malloc((size_t)cnt * sizeof(double));
        double acc = 0.0;
        for (int64_t i = 0; i < m; i++) { norms[i] = 1.0; acc += 1.0; cdf[i] = acc; }
        ref_sorted_uniforms(&rng, cnt, acc, u);
        qk_query_par_test(0, 0);
        int64_t r0 = qk_query_par_regions();
        qk_sample_rows(cdf, norms, m, u, cnt, acc, ix, pr);
        CHECK(qk_query_par_regions() == r0, "a draw of %ld lookups opened a threaded region with the default threshold", (long)cnt);
        qk_query_par_test(1 << 10, 0);
        r0 = qk_query_par_regions();
        qk_sample_rows(cdf, norms, m, u, cnt, acc, ix, pr);
        CHECK(qk_query_par_regions() == r0 + 1, "lowering min_macs 1024-fold did not lower the draw threshold");
        qk_query_par_test(0, 0);
        free(norms); free(cdf); free(u); free(ix); free(pr);
    }

    if (qk_max_threads() > 1) {
        const int64_t m = 20000, cnt = 1000, big = 4000;
        double *norms = malloc((size_t)m * sizeof(double)), *cdf = malloc((size_t)m * sizeof(double));
        double *u = malloc((size_t)cnt * sizeof(double)), *pr = malloc((size_t)cnt * sizeof(double)), *pr2 = malloc((size_t)cnt * sizeof(double));
        int64_t *ix = malloc((size_t)cnt * sizeof(int64_t)), *ix2 = malloc((size_t)cnt * sizeof(int64_t));
        double acc = 0.0;
        for (int64_t i = 0; i < m; i++) { norms[i] = 0.5 + qn_rng_uniform(&rng); acc += norms[i]; cdf[i] = acc; }
        ref_sorted_uniforms(&rng, cnt, acc, u);
        qk_query_par_test(0, 0);
        qk_par_warm_test(-1);
        int64_t r0 = qk_query_par_regions();
        qk_sample_rows(cdf, norms, m, u, cnt, acc, ix, pr);
        CHECK(qk_query_par_regions() == r0, "a draw of %ld lookups opened a threaded region with the team asleep", (long)cnt);
        qk_par_warm_test(1);
        r0 = qk_query_par_regions();
        qk_sample_rows(cdf, norms, m, u, cnt, acc, ix2, pr2);
        CHECK(qk_query_par_regions() == r0 + 1, "a draw of %ld lookups did not open a threaded region with the team spinning", (long)cnt);
        CHECK(!memcmp(ix, ix2, (size_t)cnt * sizeof(int64_t)) && !memcmp(pr, pr2, (size_t)cnt * sizeof(double)), "the warm lookups differ from the cold ones");
        r0 = qk_query_par_regions();
        qk_sample_rows(cdf, norms, m, u, 100, acc, ix2, pr2);
        CHECK(qk_query_par_regions() == r0, "a draw of 100 lookups opened a threaded region with the team spinning");
        {
            const int64_t nb = m / 8;
            const double scale = (double)nb / acc;
            uint32_t *tab = malloc((size_t)(nb + 1) * sizeof(uint32_t));
            int64_t *tix = malloc((size_t)cnt * sizeof(int64_t));
            double *tpr = malloc((size_t)cnt * sizeof(double));
            CHECK(qk_build_buckets(cdf, m, nb, scale, tab) == 0, "table for the warm lookups");
            qk_par_warm_test(-1);
            r0 = qk_query_par_regions();
            qk_sample_rows_bucketed(cdf, norms, m, tab, nb, scale, u, cnt, acc, tix, tpr);
            CHECK(qk_query_par_regions() == r0, "a bucketed draw of %ld lookups opened a threaded region with the team asleep", (long)cnt);
            qk_par_warm_test(1);
            r0 = qk_query_par_regions();
            qk_sample_rows_bucketed(cdf, norms, m, tab, nb, scale, u, cnt, acc, tix, tpr);
            CHECK(qk_query_par_regions() == r0 + 1, "a bucketed draw of %ld lookups did not open a threaded region with the team spinning", (long)cnt);
            CHECK(!memcmp(ix, tix, (size_t)cnt * sizeof(int64_t)) && !memcmp(pr, tpr, (size_t)cnt * sizeof(double)), "the warm bucketed lookups differ from the plain ones");
            r0 = qk_query_par_regions();
            qk_sample_rows_bucketed(cdf, norms, m, tab, nb, scale, u, 100, acc, tix, tpr);
            CHECK(qk_query_par_regions() == r0, "a bucketed draw of 100 lookups opened a threaded region with the team spinning");
            free(tab); free(tix); free(tpr);
        }
        double *b = malloc((size_t)m * sizeof(double)), *w = malloc((size_t)big * sizeof(double));
        double *bs = malloc((size_t)big * sizeof(double)), *bws = malloc((size_t)big * sizeof(double));
        double *bs2 = malloc((size_t)big * sizeof(double)), *bws2 = malloc((size_t)big * sizeof(double));
        int64_t *gi = malloc((size_t)big * sizeof(int64_t));
        for (int64_t i = 0; i < m; i++) b[i] = nrm(&rng);
        for (int64_t i = 0; i < big; i++) { gi[i] = (int64_t)rng_below(&rng, (uint64_t)m); w[i] = 0.5 + qn_rng_uniform(&rng); }
        qk_par_warm_test(-1);
        r0 = qk_query_par_regions();
        qk_gather_targets(b, m, gi, 2048, w, bs, bws);
        CHECK(qk_query_par_regions() == r0, "a gather of 2,048 opened a threaded region with the team asleep");
        qk_par_warm_test(1);
        r0 = qk_query_par_regions();
        qk_gather_targets(b, m, gi, 2048, w, bs2, bws2);
        CHECK(qk_query_par_regions() == r0 + 1, "a gather of 2,048 did not open a threaded region with the team spinning");
        CHECK(!memcmp(bs, bs2, 2048 * sizeof(double)) && !memcmp(bws, bws2, 2048 * sizeof(double)), "the warm gather differs from the cold one");
        r0 = qk_query_par_regions();
        qk_gather_targets(b, m, gi, 300, w, bs2, bws2);
        CHECK(qk_query_par_regions() == r0, "a gather of 300 opened a threaded region with the team spinning");
        {
            double *wa = malloc(2048 * sizeof(double)), *wb = malloc(2048 * sizeof(double));
            for (int i = 0; i < 2048; i++) wa[i] = wb[i] = 0.5 + qn_rng_uniform(&rng);
            qk_par_warm_test(-1);
            r0 = qk_query_par_regions();
            qk_draw_weights(wa, 2048);
            CHECK(qk_query_par_regions() == r0, "the weights of 2,048 draws opened a threaded region with the team asleep");
            qk_par_warm_test(1);
            r0 = qk_query_par_regions();
            qk_draw_weights(wb, 2048);
            CHECK(qk_query_par_regions() == r0 + 1, "the weights of 2,048 draws did not open a threaded region with the team spinning");
            CHECK(!memcmp(wa, wb, 2048 * sizeof(double)), "the warm weights differ from the cold ones");
            r0 = qk_query_par_regions();
            qk_draw_weights(wb, 100);
            CHECK(qk_query_par_regions() == r0, "the weights of 100 draws opened a threaded region with the team spinning");
            for (int f = 2; f <= 3; f++) {
                qk_query_par_test(0, f);
                r0 = qk_query_par_regions();
                qk_draw_weights(wb, 2048);
                CHECK(qk_query_par_regions() == r0 + 1 && qk_query_par_last_slots() == f, "a weights loop forced onto %d slots reports %d", f, qk_query_par_last_slots());
            }
            qk_query_par_test(0, 0);
            free(wa); free(wb);
        }
        const int nx = 2;
        const int64_t g = 4000;
        double *pred = malloc((size_t)(g * nx) * sizeof(double)), *bv = malloc((size_t)g * sizeof(double));
        double sa_[QK_CHECK_Q], da_[QK_CHECK_Q], sb_[QK_CHECK_Q], db_[QK_CHECK_Q];
        for (int64_t i = 0; i < g; i++) { bv[i] = nrm(&rng); for (int j = 0; j < nx; j++) pred[i * nx + j] = bv[i] + 0.1 * nrm(&rng); }
        qk_par_warm_test(-1);
        r0 = qk_query_par_regions();
        CHECK(qk_check_moments(pred, bv, g, nx, 4, sa_, da_) == 0, "check moments, team asleep");
        CHECK(qk_query_par_regions() == r0, "a check of %ld rows opened a threaded region with the team asleep", (long)g);
        qk_par_warm_test(1);
        r0 = qk_query_par_regions();
        CHECK(qk_check_moments(pred, bv, g, nx, 4, sb_, db_) == 0, "check moments, team spinning");
        CHECK(qk_query_par_regions() == r0 + 1, "a check of %ld rows did not open a threaded region with the team spinning", (long)g);
        CHECK(!memcmp(sa_, sb_, sizeof sa_) && !memcmp(da_, db_, sizeof da_), "the warm check statistics differ from the cold ones");
        r0 = qk_query_par_regions();
        qk_check_moments(pred, bv, 800, nx, 4, sb_, db_);
        CHECK(qk_query_par_regions() == r0, "a check of 800 rows opened a threaded region with the team spinning");
        qk_query_par_test(1 << 10, 0);
        r0 = qk_query_par_regions();
        qk_sample_rows(cdf, norms, m, u, 100, acc, ix2, pr2);
        CHECK(qk_query_par_regions() == r0 + 1, "lowering min_macs did not lower the warm lookup threshold");
        qk_query_par_test(0, 0);
        qk_par_warm_test(-1);
        free(norms); free(cdf); free(u); free(pr); free(pr2); free(ix); free(ix2);
        free(b); free(w); free(bs); free(bws); free(bs2); free(bws2); free(gi); free(pred); free(bv);
    }

    if (qk_max_threads() > 1) {
        const int64_t m = 20000, maxc = 70000;
        const int64_t counts[] = {500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 20000, 32000, 49152, 70000};
        double *norms = malloc((size_t)m * sizeof(double)), *cdf = malloc((size_t)m * sizeof(double)), *b = malloc((size_t)m * sizeof(double));
        double *u = malloc((size_t)maxc * sizeof(double)), *pr = malloc((size_t)maxc * sizeof(double));
        double *bs = malloc((size_t)maxc * sizeof(double)), *bws = malloc((size_t)maxc * sizeof(double));
        int64_t *ix = malloc((size_t)maxc * sizeof(int64_t));
        double acc = 0.0;
        for (int64_t i = 0; i < m; i++) { norms[i] = 0.5 + qn_rng_uniform(&rng); acc += norms[i]; cdf[i] = acc; b[i] = nrm(&rng); }
        qk_query_par_test(0, 0);
        for (int mode = 1; mode >= -1; mode -= 2) {
            qk_par_warm_test(mode);
            for (size_t ci = 0; ci < sizeof counts / sizeof counts[0]; ci++) {
                const int64_t cnt = counts[ci];
                ref_sorted_uniforms(&rng, cnt, acc, u);
                int64_t r0 = qk_query_par_regions();
                qk_sample_rows(cdf, norms, m, u, cnt, acc, ix, pr);
                const int sl = qk_query_par_regions() > r0 ? qk_query_par_last_slots() : 1;
                r0 = qk_query_par_regions();
                qk_draw_weights(pr, cnt);
                const int sw = qk_query_par_regions() > r0 ? qk_query_par_last_slots() : 1;
                r0 = qk_query_par_regions();
                qk_gather_targets(b, m, ix, cnt, pr, bs, bws);
                const int sg = qk_query_par_regions() > r0 ? qk_query_par_last_slots() : 1;
                CHECK(sl == sw, "%s, %ld draws: the lookups ran on %d slots and the weights on %d", mode > 0 ? "team spinning" : "team asleep", (long)cnt, sl, sw);
                if (mode > 0) CHECK(sl == sg, "team spinning, %ld draws: the lookups ran on %d slots and the gather on %d", (long)cnt, sl, sg);
            }
        }
        qk_par_warm_test(-1);
        free(norms); free(cdf); free(b); free(u); free(pr); free(bs); free(bws); free(ix);
    }

    if (qk_max_threads() > 1) {
        const char *env = getenv("OMP_WAIT_POLICY");
        const int passive = env && (env[0] == 'p' || env[0] == 'P');
        double b4[4096], bs4[4096];
        int64_t i4[4096];
        for (int i = 0; i < 4096; i++) { b4[i] = i; i4[i] = i; }
        qk_par_warm_test(0);
        qk_par_mark();
        CHECK(qk_par_warm() == !passive, "the team is not warm just after a mark (passive wait policy: %d)", passive);
        const struct timespec nap = {0, 5000000};
        nanosleep(&nap, NULL);
        CHECK(!qk_par_warm(), "the team is still warm 5 ms after the last region");
        qk_query_par_test(0, 4);
        qk_gather_targets(b4, 4096, i4, 4096, NULL, bs4, NULL);
        qk_query_par_test(0, 0);
        CHECK(qk_par_warm() == !passive, "a threaded gather did not leave the team warm (passive wait policy: %d)", passive);
        nanosleep(&nap, NULL);
        CHECK(!qk_par_warm(), "the team is still warm 5 ms after a threaded gather");
        {
            const int64_t m = 5000, cnt = 4000;
            double *norms = malloc((size_t)m * sizeof(double)), *cdf = malloc((size_t)m * sizeof(double)), *u = malloc((size_t)cnt * sizeof(double));
            double *pr = malloc((size_t)cnt * sizeof(double)), *wk = malloc((size_t)cnt * sizeof(double));
            int64_t *ix = malloc((size_t)cnt * sizeof(int64_t));
            double acc = 0.0;
            for (int64_t i = 0; i < m; i++) { norms[i] = 1.0; acc += 1.0; cdf[i] = acc; }
            ref_sorted_uniforms(&rng, cnt, acc, u);
            for (int64_t i = 0; i < cnt; i++) wk[i] = 1.0 + qn_rng_uniform(&rng);
            const int nx = 2;
            double *pred = malloc((size_t)(cnt * nx) * sizeof(double)), *bv = malloc((size_t)cnt * sizeof(double));
            double ss[QK_CHECK_Q], dd[QK_CHECK_Q];
            for (int64_t i = 0; i < cnt; i++) { bv[i] = nrm(&rng); for (int j = 0; j < nx; j++) pred[i * nx + j] = bv[i] + 0.1 * nrm(&rng); }
            const char *names[3] = {"the weighted draw's lookups", "the draw's weights", "the check's statistics"};
            qk_par_warm_test(0);
            for (int which = 0; which < 3; which++) {
                nanosleep(&nap, NULL);
                CHECK(!qk_par_warm(), "the team is warm 5 ms after the last region (before %s)", names[which]);
                qk_query_par_test(0, 4);
                if (which == 0) qk_sample_rows(cdf, norms, m, u, cnt, acc, ix, pr);
                else if (which == 1) qk_draw_weights(wk, cnt);
                else qk_check_moments(pred, bv, cnt, nx, 4, ss, dd);
                qk_query_par_test(0, 0);
                CHECK(qk_par_warm() == !passive, "%s did not leave the team warm (passive wait policy: %d)", names[which], passive);
            }
            free(norms); free(cdf); free(u); free(pr); free(wk); free(ix); free(pred); free(bv);
        }
        qk_par_warm_test(1);
        CHECK(qk_par_warm() == 1, "the warm test hook does not force warm");
        qk_par_warm_test(-1);
        CHECK(qk_par_warm() == 0, "the warm test hook does not force asleep");
    }

    {
        const int64_t m = 200000, n = 3, N = 40000;
        mat_t t = make_mat(m, n, 0, QN_F32, fill_rows_scaled, NULL);
        qn_sampler *sa[3];
        const int force[3] = {1, 4, 7};
        qn_rng rr[3];
        int64_t *ix[3];
        double *px[3];
        for (int v = 0; v < 3; v++) {
            CHECK(qn_sampler_new(&t.a, &sa[v]) == QN_OK, "sampler");
            qn_rng_seed(&rr[v], 31337);
            ix[v] = malloc((size_t)N * sizeof(int64_t));
            px[v] = malloc((size_t)N * sizeof(double));
        }
        for (int draw = 0; draw < 4; draw++) {
            for (int v = 0; v < 3; v++) {
                qk_query_par_test(0, force[v]);
                CHECK(qn_sample_rows(sa[v], N, &rr[v], ix[v], px[v]) == QN_OK, "draw %d", draw);
                qk_query_par_test(0, 0);
            }
            CHECK(!memcmp(ix[0], ix[1], (size_t)N * sizeof(int64_t)) && !memcmp(px[0], px[1], (size_t)N * sizeof(double)), "draw %d: 4 slots differ from serial", draw);
            CHECK(!memcmp(ix[0], ix[2], (size_t)N * sizeof(int64_t)) && !memcmp(px[0], px[2], (size_t)N * sizeof(double)), "draw %d: 7 slots differ from serial", draw);
            CHECK(!memcmp(&rr[0], &rr[1], sizeof rr[0]) && !memcmp(&rr[0], &rr[2], sizeof rr[0]), "draw %d: the generator state depends on the slot count", draw);
            digest(ix[0], (size_t)N * sizeof(int64_t));
        }
        CHECK(sa[0]->buckets != NULL && sa[1]->buckets != NULL && sa[2]->buckets != NULL, "the table was built in every sampler");
        for (int v = 0; v < 3; v++) { qn_sampler_free(sa[v]); free(ix[v]); free(px[v]); }
        free(t.buf);
    }
    qk_query_par_test(0, 0);
    qk_par_warm_test(0);
}

static void test_threaded_queries(qn_dtype dt, int n, int k, int64_t rows)
{
    printf("threaded queries (%s, n=%d, k=%d, rows=%ld)\n", dt == QN_F32 ? "float32" : "float64", n, k, (long)rows);
    const double s[6] = {12, 9, 7, 5, 4, 3};
    problem_t p = make_problem(30000, n, 6, s, 0.3, 0.5, dt, 31);
    const int saved = qk_max_threads();
    const int before = openblas_get_num_threads ? openblas_get_num_threads() : 0;
    job_t one;
    memset(&one, 0, sizeof one);
    one.a = &p.t.a, one.b = p.b, one.seed = 5, one.k = k, one.rows = rows, one.x = malloc((size_t)n * sizeof(double));
    job_t four = one, again = one;
    four.x = malloc((size_t)n * sizeof(double));
    again.x = malloc((size_t)n * sizeof(double));
    const int64_t enters0 = g_blas_enters;
    qk_set_threads(1);
    run_job(&one);
    const int64_t enters1 = g_blas_enters;
    qk_set_threads(4);
    run_job(&four);
    const int64_t enters4 = g_blas_enters;
    run_job(&again);
    if (openblas_set_num_threads && openblas_get_num_threads) {
        CHECK(enters1 - enters0 == 20, "fused query on 1 thread: %ld enters in 20 queries, not 20", (long)(enters1 - enters0));
        CHECK(enters4 - enters1 == 20, "fused query on 4 threads: %ld enters in 20 queries, not 20", (long)(enters4 - enters1));
        job_t plain = one;
        plain.plain = 1;
        plain.x = malloc((size_t)n * sizeof(double));
        const int64_t e0 = g_blas_enters;
        run_job(&plain);
        CHECK(plain.rc == QN_OK && g_blas_enters == e0, "plain route: rc %d, %ld enters", plain.rc, (long)(g_blas_enters - e0));
        CHECK(max_diff(plain.x, one.x, (size_t)n) < 1e-7 * fmax(1.0, max_abs(one.x, (size_t)n)), "plain and fused answers differ by %g",
              max_diff(plain.x, one.x, (size_t)n));
        free(plain.x);
    }
    CHECK(one.rc == QN_OK && four.rc == QN_OK && again.rc == QN_OK, "query return codes %d %d %d", one.rc, four.rc, again.rc);
    double big = max_abs(one.x, (size_t)n);
    CHECK(max_diff(one.x, four.x, (size_t)n) < 1e-9 * fmax(1.0, big), "1 and 4 threads: coefficients differ by %g",
          max_diff(one.x, four.x, (size_t)n));
    CHECK(close_rel(one.ck.spread, four.ck.spread, 1e-8) && close_rel(one.ck.spread_se, four.ck.spread_se, 1e-8) &&
              close_rel(one.ck.loss_sd, four.ck.loss_sd, 1e-8) && close_rel(one.ck.rel_residual, four.ck.rel_residual, 1e-9),
          "1 and 4 threads: spread %g vs %g, loss_sd %g vs %g", one.ck.spread, four.ck.spread, one.ck.loss_sd, four.ck.loss_sd);
    CHECK(!memcmp(four.x, again.x, (size_t)n * sizeof(double)) && !memcmp(&four.ck, &again.ck, sizeof four.ck),
          "two 4-thread runs of the same query differ");

    job_t a = four, b = four;
    a.x = malloc((size_t)n * sizeof(double));
    b.x = malloc((size_t)n * sizeof(double));
    b.seed = 6;
    pthread_t ta, tb;
    pthread_create(&ta, NULL, job_thread, &a);
    pthread_create(&tb, NULL, job_thread, &b);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    job_t b_alone = b;
    b_alone.x = malloc((size_t)n * sizeof(double));
    run_job(&b_alone);
    CHECK(a.rc == QN_OK && b.rc == QN_OK, "concurrent return codes %d %d", a.rc, b.rc);
    CHECK(max_diff(a.x, four.x, (size_t)n) < 1e-9 * fmax(1.0, big), "concurrent query A differs from the same query alone by %g",
          max_diff(a.x, four.x, (size_t)n));
    CHECK(max_diff(b.x, b_alone.x, (size_t)n) < 1e-9 * fmax(1.0, big), "concurrent query B differs from the same query alone by %g",
          max_diff(b.x, b_alone.x, (size_t)n));
    if (openblas_get_num_threads) CHECK(openblas_get_num_threads() == before, "OpenBLAS threads %d before, %d after", before, openblas_get_num_threads());
    CHECK(g_blas_depth == 0, "BLAS depth counter left at %d", g_blas_depth);
    qk_set_threads(saved);
    free(one.x); free(four.x); free(again.x); free(a.x); free(b.x); free(b_alone.x);
    free(p.t.buf); free(p.b); free(p.x_star);
}


static double fill_blocky(int64_t i, int64_t j, void *c)
{
    (void)c;
    const int64_t blk = i / 8;
    if (blk == 5) return 0.0;
    const double scale = 0.3 + (double)((blk * 37) % 11);
    return scale * (double)(((i * 31 + j * 17 + i * j) % 29) - 14) / 7.0;
}

static void test_block_sizes(void)
{
    printf("block sizes, against the Python rules\n");
    int ok_size = 1, ok_cap = 1, ok_draws = 1;
    for (int t = 0; t < cv_blocksizes_N; t++) {
        const long *r = cv_blocksizes[t];
        const int64_t b = qn_effective_block(r[0], r[1], r[2]);
        ok_size &= b == r[3];
        if (b != r[3])
            CHECK(0, "effective_block(%ld, %ld, %ld) = %lld, Python %ld", r[0], r[1], r[2], (long long)b, r[3]);
        ok_cap &= qn_block_capacity(r[1], r[0], r[2]) == ((r[1] + b - 1) / b) * b;
        ok_draws &= b == 1 || ((r[1] + b - 1) / b >= (r[2] > 0 ? r[2] : 64) && b <= r[0]);
    }
    CHECK(ok_size, "block sizes agree with Python on all %d cases", (int)cv_blocksizes_N);
    CHECK(ok_cap, "capacity is draws * block");
    CHECK(ok_draws, "a block draw keeps min_draws draws and never exceeds block_rows");
    for (int t = 0; t < cv_ioblocks_N; t++) {
        const long *r = cv_ioblocks[t];
        const qn_matrix a = {NULL, 2, r[0], r[0], r[1] == 4 ? QN_F32 : QN_F64};
        CHECK(qn_io_block_rows(&a) == r[2], "io block rows of %ld columns of %ld bytes: %lld, Python %ld", r[0], r[1],
              (long long)qn_io_block_rows(&a), r[2]);
    }
    const qn_matrix padded = {NULL, 2, 28, 64, QN_F32};
    CHECK(qn_io_block_rows(&padded) == 256, "row stride counts: %lld", (long long)qn_io_block_rows(&padded));
    CHECK(qn_io_block_rows(NULL) == 1, "no matrix");
}

static void test_block_draws(qn_dtype dt)
{
    printf("block draws (%s)\n", dt == QN_F32 ? "float32" : "float64");
    const int64_t m = 403, n = 6, B = 8, nblk = (m + B - 1) / B;
    mat_t t = make_mat(m, n, 2, dt, fill_blocky, NULL);
    qn_sampler *s;
    CHECK(qn_sampler_new(&t.a, &s) == QN_OK, "sampler");
    double bn[64] = {0}, total = 0.0;
    for (int64_t i = 0; i < m; i++) bn[i / B] += s->norms[i], total += s->norms[i];
    CHECK(bn[5] == 0.0 && bn[50] > 0.0, "the matrix has a zero block and a short last block");

    const int64_t count = 64 * B * 500, draws_want = 64 * 500;
    const int64_t cap = qn_block_capacity(count, B, 0);
    CHECK(cap == draws_want * B, "capacity %lld", (long long)cap);
    int64_t *idx = malloc((size_t)cap * sizeof(int64_t)), *starts = malloc((size_t)(draws_want + 1) * sizeof(int64_t));
    double *prob = malloc((size_t)cap * sizeof(double));
    int64_t rows = 0, draws = 0;
    qn_rng r;
    qn_rng_seed(&r, 21);
    CHECK(qn_sample_blocks(s, count, B, 0, &r, idx, prob, starts, &rows, &draws) == QN_OK, "draw");
    CHECK(draws == draws_want, "draws %lld", (long long)draws);
    CHECK(starts[0] == 0 && starts[draws] == rows, "starts cover the rows");
    int ok_struct = 1, ok_prob = 1, ok_sorted = 1;
    long hist[64] = {0};
    int64_t prev = -1, short_draws = 0;
    for (int64_t d = 0; d < draws; d++) {
        const int64_t lo = starts[d], hi = starts[d + 1], blk = idx[lo] / B, len = hi - lo;
        ok_struct &= idx[lo] % B == 0 && len == (blk == nblk - 1 ? m - blk * B : B);
        for (int64_t q = lo; q < hi; q++) {
            ok_struct &= idx[q] == blk * B + (q - lo);
            ok_prob &= close_rel(prob[q], bn[blk] / total, 1e-12);
        }
        ok_sorted &= blk >= prev;
        prev = blk;
        short_draws += blk == nblk - 1;
        hist[blk]++;
    }
    CHECK(ok_struct, "each draw is one whole block of consecutive rows (the last one short)");
    CHECK(ok_prob, "every row carries its block's probability");
    CHECK(ok_sorted, "draws come in increasing order");
    CHECK(rows == draws * B - short_draws * (B - 3), "rows %lld", (long long)rows);
    CHECK(rows <= cap, "within capacity");
    CHECK(hist[5] == 0, "the zero block is never drawn");
    double chi = 0.0;
    int bins = 0;
    for (int64_t b = 0; b < nblk; b++) {
        const double e = (double)draws * bn[b] / total;
        if (e >= 20) {
            chi += ((double)hist[b] - e) * ((double)hist[b] - e) / e;
            bins++;
        }
    }
    CHECK(bins >= 25 && chi < bins + 6.0 * sqrt(2.0 * bins), "chi-square %g on %d blocks", chi, bins);
    digest(idx, (size_t)rows * sizeof(int64_t));
    digest(prob, (size_t)rows * sizeof(double));

    int64_t *idx2 = malloc((size_t)cap * sizeof(int64_t)), *st2 = malloc((size_t)(draws_want + 1) * sizeof(int64_t)), rows2, draws2;
    double *pr2 = malloc((size_t)cap * sizeof(double));
    qn_rng_seed(&r, 21);
    CHECK(qn_sample_blocks(s, count, B, 0, &r, idx2, pr2, st2, &rows2, &draws2) == QN_OK && rows2 == rows &&
              !memcmp(idx, idx2, (size_t)rows * sizeof(int64_t)) && !memcmp(prob, pr2, (size_t)rows * sizeof(double)),
          "same seed, same draw");
    qn_rng_seed(&r, 22);
    CHECK(qn_sample_blocks(s, count, B, 0, &r, idx2, pr2, st2, &rows2, &draws2) == QN_OK && memcmp(idx, idx2, (size_t)rows * sizeof(int64_t)),
          "another seed, another draw");

    for (int br = 0; br <= 1; br++) {
        qn_rng r1, r2;
        qn_rng_seed(&r1, 7);
        qn_rng_seed(&r2, 7);
        int64_t ia[500], ib[500], sa[501], ra, da;
        double pa[500], pb[500];
        CHECK(qn_sample_blocks(s, 500, br, 0, &r1, ia, pa, sa, &ra, &da) == QN_OK, "block_rows %d", br);
        CHECK(qn_sample_rows(s, 500, &r2, ib, pb) == QN_OK, "rows");
        int same_starts = 1;
        for (int i = 0; i <= 500; i++) same_starts &= sa[i] == i;
        CHECK(ra == 500 && da == 500 && same_starts && !memcmp(ia, ib, sizeof ia) && !memcmp(pa, pb, sizeof pa),
              "block_rows %d is the plain row draw", br);
    }

    {
        const int64_t sizes[] = {2, 4, 8, 16, 32}, cnt = 8192;
        int64_t ia[8192], ib[8192], st_a[8193], st_b[8193], ra, da, rb, db;
        double pa[8192], pb[8192];
        qn_rng_seed(&r, 5);
        CHECK(qn_sample_blocks(s, cnt, 2, 0, &r, ia, pa, st_a, &ra, &da) == QN_OK && da == 4096, "block size 2");
        for (int i = 1; i < 5; i++) {
            qn_rng_seed(&r, 5);
            CHECK(qn_sample_blocks(s, cnt, sizes[i], 0, &r, ib, pb, st_b, &rb, &db) == QN_OK && db == cnt / sizes[i], "block size %lld",
                  (long long)sizes[i]);
        }
        int used = 0, totals_ok = 1;
        for (int i = 0; i < BLK_TABLES; i++) {
            used += s->tab[i].b != 0;
            totals_ok &= s->tab[i].b == 0 || close_rel(s->tab[i].total, s->fro_sq, 1e-12);
        }
        CHECK(used == BLK_TABLES && totals_ok, "%d tables in use, totals agree with the matrix", used);
        qn_rng_seed(&r, 5);
        CHECK(qn_sample_blocks(s, cnt, 2, 0, &r, ib, pb, st_b, &rb, &db) == QN_OK && rb == ra && !memcmp(ia, ib, (size_t)ra * sizeof(int64_t)) &&
                  !memcmp(pa, pb, (size_t)ra * sizeof(double)),
              "block size 2 again, after its table was dropped and rebuilt");
    }

    CHECK(qn_sample_blocks(s, 0, B, 0, &r, idx, prob, starts, &rows, &draws) == QN_ERR_ARG, "no rows asked");
    CHECK(qn_sample_blocks(s, 100, B, 0, NULL, idx, prob, starts, &rows, &draws) == QN_ERR_ARG, "no generator");
    CHECK(qn_sample_blocks(s, 100, B, 0, &r, NULL, prob, starts, &rows, &draws) == QN_ERR_ARG, "no output");
    CHECK(qn_sample_blocks(NULL, 100, B, 0, &r, idx, prob, starts, &rows, &draws) == QN_ERR_ARG, "no sampler");
    free(idx); free(prob); free(starts); free(idx2); free(pr2); free(st2);
    qn_sampler_free(s);
    free(t.buf);

    mat_t tiny = make_mat(10, 3, 0, dt, fill_rows_scaled, NULL);
    qn_sampler *s2;
    CHECK(qn_sampler_new(&tiny.a, &s2) == QN_OK, "tiny sampler");
    int64_t ti[640], ts[65], tr = 0, td = 0;
    double tp[640];
    qn_rng_seed(&r, 9);
    CHECK(qn_effective_block(585, 1024, 0) == 16, "blocks of 16 for 1024 rows");
    CHECK(qn_sample_blocks(s2, 1024, 585, 0, &r, ti, tp, ts, &tr, &td) == QN_OK && td == 64 && tr == 640,
          "tiny: draws %lld rows %lld", (long long)td, (long long)tr);
    int whole = 1;
    for (int64_t d = 0; d < td; d++) {
        whole &= ts[d + 1] - ts[d] == 10;
        for (int q = 0; q < 10; q++) whole &= ti[ts[d] + q] == q && tp[ts[d] + q] == 1.0;
    }
    CHECK(whole, "every draw is the whole matrix, with probability 1");
    qn_sampler_free(s2);
    free(tiny.buf);
}

static void test_block_weights(qn_dtype dt)
{
    printf("block draws: unbiased Gram and the exact norm identity (%s)\n", dt == QN_F32 ? "float32" : "float64");
    const int64_t m = 403, n = 4, B = 8;
    mat_t t = make_mat(m, n, 0, dt, fill_blocky, NULL);
    qn_sampler *s;
    CHECK(qn_sampler_new(&t.a, &s) == QN_OK, "sampler");
    double G[16] = {0}, fro = 0.0;
    for (int64_t i = 0; i < m; i++)
        for (int p = 0; p < n; p++) {
            fro += elem(&t.a, i, p) * elem(&t.a, i, p);
            for (int q = p; q < n; q++) G[p * n + q] += elem(&t.a, i, p) * elem(&t.a, i, q);
        }
    const int REPS = 4000;
    const int64_t count = 64 * B;
    int64_t idx[512], starts[65], rows, draws;
    double prob[512], mean[16] = {0}, m2[16] = {0};
    qn_rng r;
    qn_rng_seed(&r, 33);
    int ok_norm = 1, ok_draw = 1;
    for (int rep = 1; rep <= REPS; rep++) {
        ok_draw &= qn_sample_blocks(s, count, B, 0, &r, idx, prob, starts, &rows, &draws) == QN_OK && draws == 64;
        double Gh[16] = {0}, sw = 0.0;
        for (int64_t q = 0; q < rows; q++) {
            const double w2 = 1.0 / ((double)draws * prob[q]);
            double nn = 0.0;
            for (int p = 0; p < n; p++) {
                nn += elem(&t.a, idx[q], p) * elem(&t.a, idx[q], p);
                for (int c = p; c < n; c++) Gh[p * n + c] += w2 * elem(&t.a, idx[q], p) * elem(&t.a, idx[q], c);
            }
            sw += w2 * nn;
        }
        ok_norm &= close_rel(sw, fro, dt == QN_F32 ? 2e-6 : 1e-10);
        for (int p = 0; p < n; p++)
            for (int c = p; c < n; c++) {
                const double d = Gh[p * n + c] - mean[p * n + c];
                mean[p * n + c] += d / rep;
                m2[p * n + c] += d * (Gh[p * n + c] - mean[p * n + c]);
            }
    }
    CHECK(ok_draw, "every one of the %d draws succeeded with 64 draws of blocks", REPS);
    CHECK(ok_norm, "sum w^2 |a|^2 = |A|_F^2 for every draw (blocks, with the short one)");
    int unbiased = 1;
    double worst = 0.0;
    for (int p = 0; p < n; p++)
        for (int c = p; c < n; c++) {
            const double se = sqrt(m2[p * n + c] / (REPS - 1) / REPS), z = fabs(mean[p * n + c] - G[p * n + c]) / (se + 1e-300);
            worst = fmax(worst, z);
            unbiased &= z < 5.0;
        }
    CHECK(unbiased, "the mean sampled Gram is within 5 standard errors of A^T A for every entry (worst %.2f)", worst);
    qn_sampler_free(s);
    free(t.buf);

    enum { NW = 1000 };
    double base[NW], a[NW], b[NW], c[NW];
    for (int i = 0; i < NW; i++) base[i] = 0.001 + 0.009 * (double)((i * 37) % 101) / 100.0;
    memcpy(a, base, sizeof a);
    qk_draw_weights(a, NW);
    memcpy(b, base, sizeof b);
    qk_draw_weights_n(b, NW, NW);
    CHECK(!memcmp(a, b, sizeof a), "draws == count is the plain weights kernel, bit for bit");
    memcpy(c, base, sizeof c);
    qk_draw_weights_n(c, NW, 125);
    int ok_w = 1;
    for (int i = 0; i < NW; i++) ok_w &= close_rel(c[i], 1.0 / sqrt(125.0 * base[i]), 1e-14);
    CHECK(ok_w, "w = 1 / sqrt(draws * p)");
    const int64_t big = 300000;
    double *w1 = malloc((size_t)big * sizeof(double)), *w2 = malloc((size_t)big * sizeof(double));
    for (int64_t i = 0; i < big; i++) w1[i] = w2[i] = 1e-5 * (1.0 + (double)(i % 13));
    qk_draw_weights_n(w1, big, 5000);
    int ok_big = 1;
    for (int64_t i = 0; i < big; i++) ok_big &= close_rel(w1[i], 1.0 / sqrt(5000.0 * w2[i]), 1e-14);
    CHECK(ok_big, "the threaded kernel gives the same weights with draws != rows");
    free(w1); free(w2);
    memcpy(c, base, sizeof c);
    qk_draw_weights_n(c, 0, 5);
    qk_draw_weights_n(c, 10, 0);
    qk_draw_weights_n(c, 10, -3);
    CHECK(!memcmp(c, base, sizeof c), "no rows or no draws change nothing");
}

static void test_uniform_blocks(void)
{
    printf("uniform blocks (the validation rows)\n");
    const int64_t m = 403, B = 8, nblk = 51, draws = 20000;
    int64_t *idx = malloc((size_t)(draws * B) * sizeof(int64_t)), *starts = malloc((size_t)(draws + 1) * sizeof(int64_t)), rows = 0;
    qn_rng r;
    qn_rng_seed(&r, 3);
    CHECK(uniform_blocks(m, B, draws, &r, idx, starts, &rows) == QN_OK, "draw");
    long hist[64] = {0};
    int ok = 1;
    int64_t prev = -1;
    for (int64_t d = 0; d < draws; d++) {
        const int64_t lo = starts[d], hi = starts[d + 1], blk = idx[lo] / B;
        ok &= idx[lo] % B == 0 && hi - lo == (blk == nblk - 1 ? m - blk * B : B) && blk >= prev;
        for (int64_t q = lo; q < hi; q++) ok &= idx[q] == blk * B + (q - lo);
        prev = blk;
        hist[blk]++;
    }
    CHECK(ok && starts[0] == 0 && starts[draws] == rows, "whole blocks, in increasing order, the last one short");
    double chi = 0.0;
    const double e = (double)draws / (double)nblk;
    for (int64_t b = 0; b < nblk; b++) chi += ((double)hist[b] - e) * ((double)hist[b] - e) / e;
    CHECK(chi < nblk + 6.0 * sqrt(2.0 * nblk), "chi-square %g over %lld blocks", chi, (long long)nblk);
    CHECK(hist[nblk - 1] > 0.8 * e && hist[nblk - 1] < 1.2 * e, "the short block is as likely as any other (%ld of %.0f)", hist[nblk - 1], e);
    digest(idx, (size_t)rows * sizeof(int64_t));
    free(idx); free(starts);
}

static void test_draw_sample(qn_dtype dt)
{
    printf("a sample's shares and weights (%s)\n", dt == QN_F32 ? "float32" : "float64");
    const int64_t m = 403, n = 6, B = 8;
    mat_t t = make_mat(m, n, 2, dt, fill_blocky, NULL);
    qn_sampler *s;
    CHECK(qn_sampler_new(&t.a, &s) == QN_OK, "sampler");
    double bn[64] = {0}, total = 0.0;
    for (int64_t i = 0; i < m; i++) bn[i / B] += s->norms[i], total += s->norms[i];
    const int shrink = 4;
    const int64_t dr = 64, want = dr * B;
    int64_t idx[512], starts[65], rows = 0;
    double w[512];
    uint8_t grp[512], gd[64];
    int ok_whole = 1, ok_balanced = 1, ok_w = 1, ok_rows = 1, all_used = 1;
    for (int seed = 1; seed <= 40; seed++) {
        qn_rng r;
        qn_rng_seed(&r, (uint64_t)seed);
        const int rc = draw_sample(s, B, dr, want, shrink, &r, idx, w, grp, starts, gd, &rows);
        CHECK(rc == QN_OK, "block sample");
        int64_t cnt[4] = {0};
        for (int64_t d = 0; d < dr; d++) {
            const uint8_t g0 = grp[starts[d]];
            ok_whole &= g0 < shrink && gd[d] == g0;
            for (int64_t q = starts[d]; q < starts[d + 1]; q++) {
                ok_whole &= grp[q] == g0;
                ok_w &= close_rel(w[q], 1.0 / sqrt((double)dr * bn[idx[q] / B] / total), 1e-12);
            }
            cnt[g0 < 4 ? g0 : 0]++;
        }
        int64_t lo = cnt[0], hi = cnt[0];
        for (int j = 1; j < shrink; j++) lo = imin64(lo, cnt[j]), hi = imax64(hi, cnt[j]);
        ok_balanced &= hi - lo <= 1;
        all_used &= lo >= 1;
        ok_rows &= starts[dr] == rows && rows <= want;
    }
    CHECK(ok_whole, "every row of a draw is in the draw's share");
    CHECK(ok_balanced && all_used, "the draws are spread over the shares to within one draw");
    CHECK(ok_w, "weights are 1 / sqrt(draws * p) with the block's p");
    CHECK(ok_rows, "rows counted");

    int ok_plain = 1;
    for (int seed = 1; seed <= 20; seed++) {
        qn_rng r;
        qn_rng_seed(&r, (uint64_t)(100 + seed));
        int64_t pr = 0;
        CHECK(draw_sample(s, 1, want, want, shrink, &r, idx, w, grp, NULL, NULL, &pr) == QN_OK && pr == want, "plain sample");
        int64_t cnt[4] = {0};
        for (int64_t q = 0; q < want; q++) {
            cnt[grp[q] < 4 ? grp[q] : 0]++;
            ok_plain &= grp[q] < shrink && close_rel(w[q], 1.0 / sqrt((double)want * s->norms[idx[q]] / s->fro_sq), 1e-12);
        }
        ok_plain &= imax64(imax64(cnt[0], cnt[1]), imax64(cnt[2], cnt[3])) - imin64(imin64(cnt[0], cnt[1]), imin64(cnt[2], cnt[3])) <= 1;
    }
    CHECK(ok_plain, "plain rows: shares balanced to within one row, weights 1 / sqrt(rows * p)");
    qn_sampler_free(s);
    free(t.buf);
}

static void test_uniform_blocks_edge(void)
{
    printf("uniform blocks: a generator state at the top of the range\n");
    const int64_t m = 403, B = 8, nblk = 51;
    int top = 0, ok = 1;
    for (uint64_t i = 1; i <= 400; i++) {
        qn_rng r = {{i * 0x9E3779B97F4A7C15ULL, i * 0xD1B54A32D192ED03ULL + 1, 0, i * 7 + 3}};
        r.s[2] = r.s[0] ^ r.s[1];
        qn_rng probe = r;
        double u;
        sorted_uniforms(&probe, 1, (double)nblk, &u);
        top += (int64_t)u >= nblk;
        int64_t idx[8], starts[2], rows = 0;
        ok &= uniform_blocks(m, B, 1, &r, idx, starts, &rows) == QN_OK && rows >= 3 && rows <= B && starts[1] == rows && idx[0] >= 0 &&
              idx[rows - 1] < m;
    }
    CHECK(top > 0, "the edge is reachable: %d of 400 crafted generator states put the uniform at the top of its range", top);
    CHECK(ok, "even there the draw is a block of the matrix, not one past the end");
}


static void test_block_query_plain_options(qn_dtype dt)
{
    printf("block_rows <= 1 is the plain query (%s)\n", dt == QN_F32 ? "float32" : "float64");
    const double sv[6] = {12, 9, 7, 5, 4, 3};
    problem_t p = make_problem(20000, 24, 6, sv, 0.3, 0.5, dt, 17);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    const int64_t brs[] = {0, 1, -5, -1000000};
    for (int seed = 1; seed <= 3; seed++) {
        double x0[24], x1[24];
        qn_check c0 = {0}, c1 = {0};
        qn_query_opts o;
        qn_query_opts_default(&o);
        qn_rng r;
        qn_rng_seed(&r, seed);
        CHECK(qn_query(sa, p.b, 5, 1600, &o, &r, x0, &c0) == QN_OK, "default options");
        for (size_t i = 0; i < sizeof brs / sizeof brs[0]; i++) {
            o.block_rows = brs[i];
            o.min_draws = (int64_t)(7 * i);
            qn_rng_seed(&r, seed);
            CHECK(qn_query(sa, p.b, 5, 1600, &o, &r, x1, &c1) == QN_OK, "query");
            CHECK(!memcmp(x0, x1, sizeof x0) && !memcmp(&c0, &c1, sizeof c0), "seed %d, block_rows %lld: not the plain query", seed,
                  (long long)brs[i]);
        }
    }
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);
}

static void test_block_query_fused_vs_plain(qn_dtype dt, int n, int k, int64_t rows, int64_t block_rows)
{
    printf("block query: fused vs plain (%s, n=%d, k=%d, rows=%ld, blocks of up to %ld)\n", dt == QN_F32 ? "float32" : "float64", n, k,
           (long)rows, (long)block_rows);
    const double sv[6] = {12, 9, 7, 5, 4, 3};
    problem_t p = make_problem(20000, n, 6, sv, 0.3, 0.5, dt, 19);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    qn_query_opts o;
    qn_query_opts_default(&o);
    o.method = QN_METHOD_EXACT;
    o.ridge = 1e5;
    o.solve_rows = 2 * rows;
    o.block_rows = block_rows;
    double *x1 = malloc((size_t)n * sizeof(double)), *x2 = malloc((size_t)n * sizeof(double));
    for (int seed = 1; seed <= 3; seed++) {
        qn_rng r1, r2;
        qn_rng_seed(&r1, seed);
        qn_rng_seed(&r2, seed);
        qn_check c1 = {0}, c2 = {0};
        o.allow_fused = 1;
        CHECK(qn_query(sa, p.b, k, rows, &o, &r1, x1, &c1) == QN_OK, "fused query");
        o.allow_fused = 0;
        CHECK(qn_query(sa, p.b, k, rows, &o, &r2, x2, &c2) == QN_OK, "plain query");
        double worst = 0.0, big = 0.0;
        for (int j = 0; j < n; j++) worst = fmax(worst, fabs(x1[j] - x2[j])), big = fmax(big, fabs(x1[j]));
        CHECK(worst < 1e-7 * fmax(1.0, big), "seed %d: coefficients differ by %g", seed, worst);
        CHECK(close_rel(c1.spread, c2.spread, 1e-6) && close_rel(c1.spread_se, c2.spread_se, 1e-6) &&
                  close_rel(c1.rel_residual, c2.rel_residual, 1e-7) && close_rel(c1.loss_sd, c2.loss_sd, 1e-5) && c1.val_draws == c2.val_draws,
              "seed %d: spread %g vs %g, se %g vs %g, loss_sd %g vs %g", seed, c1.spread, c2.spread, c1.spread_se, c2.spread_se, c1.loss_sd,
              c2.loss_sd);
        const int64_t vr = rows > 512 ? rows : 512, bv = qn_effective_block(block_rows, vr, 0);
        CHECK(bv > 1 && c1.val_draws == (vr + bv - 1) / bv, "seed %d: the check counts %lld validation draws, expected %lld", seed,
              (long long)c1.val_draws, (long long)((vr + bv - 1) / bv));
    }
    free(x1); free(x2);
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);
}

static void test_block_query_accuracy(qn_dtype dt)
{
    printf("block query accuracy on exchangeable rows (%s)\n", dt == QN_F32 ? "float32" : "float64");
    const int64_t n = 30;
    const double sv[6] = {14, 11, 8, 6, 4.5, 3};
    problem_t p = make_problem(120000, n, 6, sv, 0.05, 0.4, dt, 8);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    double xe[30], xs[30];
    CHECK(qn_solve_exact(&p.t.a, p.b, 6, 0.0, xe) == QN_OK, "exact");
    const double rho = loss(&p, xe);
    qn_query_opts o;
    qn_query_opts_default(&o);
    o.block_rows = 64;
    const int64_t sizes[] = {2400, 9600};
    double med_true[2], med_est[2];
    for (int si = 0; si < 2; si++) {
        double tr[9], es[9];
        for (int seed = 0; seed < 9; seed++) {
            qn_rng rng;
            qn_rng_seed(&rng, 1000 + seed);
            qn_check ck = {0};
            CHECK(qn_query(sa, p.b, 6, sizes[si], &o, &rng, xs, &ck) == QN_OK, "query");
            tr[seed] = pred_dist(&p, xe, xs) / rho;
            es[seed] = ck.spread;
            const int64_t vr = sizes[si] > 512 ? sizes[si] : 512, bv = qn_effective_block(64, vr, 0);
            CHECK(ck.val_draws == (vr + bv - 1) / bv, "validation draws %lld", (long long)ck.val_draws);
        }
        for (int a = 0; a < 9; a++)
            for (int b2 = a + 1; b2 < 9; b2++) {
                if (tr[b2] < tr[a]) { double t = tr[a]; tr[a] = tr[b2]; tr[b2] = t; }
                if (es[b2] < es[a]) { double t = es[a]; es[a] = es[b2]; es[b2] = t; }
            }
        med_true[si] = tr[4];
        med_est[si] = es[4];
        printf("    rows %5ld (blocks of %ld): true distance (median) %.5f, estimated %.5f\n", (long)sizes[si],
               (long)qn_effective_block(64, sizes[si], 0), tr[4], es[4]);
    }
    CHECK(med_true[1] < 0.03, "9600 rows in blocks should be within 3%% of the exact residual: %g", med_true[1]);
    CHECK(med_true[1] < 0.8 * med_true[0], "more draws, closer: %g -> %g", med_true[0], med_true[1]);
    for (int si = 0; si < 2; si++)
        CHECK(med_est[si] > 0.2 * med_true[si] && med_est[si] < 5.0 * med_true[si], "estimate %g vs true %g at %ld rows", med_est[si],
              med_true[si], (long)sizes[si]);
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);
}

static void test_block_ridge_matches_exact(void)
{
    printf("block query: sampled ridge answer against the exact ridge answer\n");
    const double s[6] = {14, 11, 8, 6, 4.5, 3};
    const int64_t m = 120000, n = 30;
    problem_t p = make_problem(m, n, 6, s, 0.05, 0.4, QN_F32, 8);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    const double ridge = 2.0 * 9.0 * (double)m;
    double xe[30], xr[30], xs[30];
    CHECK(qn_solve_exact(&p.t.a, p.b, 6, ridge, xe) == QN_OK, "exact ridge");
    CHECK(qn_solve_exact(&p.t.a, p.b, 6, 0.0, xr) == QN_OK, "exact plain");
    const double rho = loss(&p, xe);
    qn_query_opts o;
    qn_query_opts_default(&o);
    o.ridge = ridge;
    o.solve_rows = 3 * 9600;
    o.block_rows = 64;
    double worst = 0.0, gap = pred_dist(&p, xe, xr) / rho;
    for (int fused = 0; fused < 2; fused++) {
        o.allow_fused = fused;
        for (int seed = 0; seed < 5; seed++) {
            qn_rng rng;
            qn_rng_seed(&rng, 300 + seed);
            qn_check ck = {0};
            CHECK(qn_query(sa, p.b, 6, 9600, &o, &rng, xs, &ck) == QN_OK, "query");
            worst = fmax(worst, pred_dist(&p, xe, xs) / rho);
        }
    }
    printf("    worst distance %.5f (the ridge and plain answers are %.5f apart)\n", worst, gap);
    CHECK(gap > 0.05, "the ridge must matter for this test to mean anything (%g)", gap);
    CHECK(worst < gap / 10.0, "sampled block ridge answer is %g from the exact one, ridge itself moves it %g", worst, gap);
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);
}

static void test_block_query_clustered(qn_dtype dt)
{
    printf("block query on rows that repeat in runs of 64 (%s): the check must notice\n", dt == QN_F32 ? "float32" : "float64");
    const int64_t m = 20000, n = 16;
    const double sv[6] = {12, 9, 7, 5, 4, 3};
    problem_t p = make_problem(m, n, 6, sv, 0.3, 0.5, dt, 23);
    const size_t esz = dt == QN_F32 ? sizeof(float) : sizeof(double);
    for (int64_t i = 0; i < m; i++) {
        const int64_t base = (i / 64) * 64;
        if (i != base) {
            memcpy((char *)p.t.buf + (size_t)(i * n) * esz, (char *)p.t.buf + (size_t)(base * n) * esz, (size_t)n * esz);
            p.b[i] = p.b[base];
        }
    }
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    double xe[16], xs[16];
    CHECK(qn_solve_exact(&p.t.a, p.b, 6, 0.0, xe) == QN_OK, "exact");
    const double rho = loss(&p, xe);
    double true_pl = 0.0, true_bl = 0.0, est_pl = 0.0, est_bl = 0.0;
    const int seeds = 10;
    for (int seed = 0; seed < seeds; seed++) {
        for (int blocked = 0; blocked < 2; blocked++) {
            qn_query_opts o;
            qn_query_opts_default(&o);
            o.block_rows = blocked ? 64 : 0;
            qn_rng rng;
            qn_rng_seed(&rng, 500 + seed);
            qn_check ck = {0};
            CHECK(qn_query(sa, p.b, 6, 4000, &o, &rng, xs, &ck) == QN_OK, "query");
            double *tt = blocked ? &true_bl : &true_pl, *ee = blocked ? &est_bl : &est_pl;
            *tt += pred_dist(&p, xe, xs) / rho / seeds;
            *ee += ck.spread / seeds;
        }
    }
    printf("    mean true distance: rows %.5f, blocks %.5f | the check's estimate: rows %.5f, blocks %.5f\n", true_pl, true_bl, est_pl, est_bl);
    CHECK(true_bl > 3.0 * true_pl, "blocks of repeated rows really are worse than rows: %g vs %g", true_bl, true_pl);
    CHECK(est_bl > 3.0 * est_pl, "the check sees it: estimates %g (blocks) vs %g (rows)", est_bl, est_pl);
    CHECK(est_bl > 0.2 * true_bl && est_bl < 5.0 * true_bl, "and its estimate of the block error is about right: %g vs true %g", est_bl, true_bl);
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);
}

static void test_block_query_mixed(qn_dtype dt)
{
    printf("block query with some samples in blocks and some in rows (%s)\n", dt == QN_F32 ? "float32" : "float64");
    const double sv[6] = {12, 9, 7, 5, 4, 3};
    problem_t p = make_problem(30000, 20, 6, sv, 0.3, 0.5, dt, 29);
    qn_sampler *sa;
    CHECK(qn_sampler_new(&p.t.a, &sa) == QN_OK, "sampler");
    double xe[20], xs[20];
    CHECK(qn_solve_exact(&p.t.a, p.b, 6, 0.0, xe) == QN_OK, "exact");
    const double rho = loss(&p, xe);
    const int64_t cases[][3] = {{4000, 100, 0}, {100, 4000, 0}, {4000, 4000, 100}, {4000, 4000, 4000}, {400, 400, 20000}, {1000, 1000, 1000}};
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        qn_query_opts o;
        qn_query_opts_default(&o);
        o.block_rows = 64;
        o.solve_rows = cases[c][1];
        o.val_rows = cases[c][2];
        o.method = QN_METHOD_EXACT;
        const int64_t srows = o.solve_rows > 0 ? o.solve_rows : cases[c][0], vrows = o.val_rows > 0 ? o.val_rows : (cases[c][0] > 512 ? cases[c][0] : 512);
        double dist = 0.0;
        qn_check ck = {0};
        for (int fused = 0; fused < 2; fused++) {
            o.allow_fused = fused;
            qn_rng rng;
            qn_rng_seed(&rng, 77 + (int)c);
            int rc = qn_query(sa, p.b, 6, cases[c][0], &o, &rng, xs, &ck);
            CHECK(rc == QN_OK, "case %zu (rows %ld, solve %ld, val %ld) fused=%d: rc %d", c, (long)cases[c][0], (long)srows, (long)vrows, fused, rc);
            if (rc != QN_OK) continue;
            int finite = 1;
            for (int j = 0; j < 20; j++) finite &= isfinite(xs[j]);
            CHECK(finite && isfinite(ck.spread) && isfinite(ck.spread_se), "case %zu: finite answer and check", c);
            const int64_t bv = qn_effective_block(64, vrows, 0);
            CHECK(ck.val_draws == (bv > 1 ? (vrows + bv - 1) / bv : vrows), "case %zu: %lld validation draws, blocks of %lld", c, (long long)ck.val_draws,
                  (long long)bv);
            dist = pred_dist(&p, xe, xs) / rho;
        }
        printf("    rows %5ld solve %5ld val %5ld: blocks of %2ld/%2ld/%2ld, distance %.4f, check %.4f\n", (long)cases[c][0], (long)srows, (long)vrows,
               (long)qn_effective_block(64, cases[c][0], 0), (long)qn_effective_block(64, srows, 0), (long)qn_effective_block(64, vrows, 0), dist, ck.spread);
        CHECK(dist < 1.0, "case %zu: the answer is within the exact residual (%g)", c, dist);
    }
    qn_sampler_free(sa);
    free(p.t.buf); free(p.b); free(p.x_star);

    problem_t q = make_problem(100, 6, 3, sv, 0.1, 0.2, dt, 5);
    qn_sampler *sq;
    CHECK(qn_sampler_new(&q.t.a, &sq) == QN_OK, "small sampler");
    qn_query_opts o;
    qn_query_opts_default(&o);
    o.block_rows = 585;
    double x[6];
    qn_check ck = {0};
    qn_rng rng;
    qn_rng_seed(&rng, 4);
    CHECK(qn_query(sq, q.b, 3, 2000, &o, &rng, x, &ck) == QN_OK, "100 rows, blocks of up to 585");
    CHECK(ck.val_draws == (2000 + 15) / 16, "100 rows: %lld validation draws", (long long)ck.val_draws);
    o.min_draws = 1;
    qn_rng_seed(&rng, 4);
    int rc = qn_query(sq, q.b, 3, 100, &o, &rng, x, &ck);
    CHECK(rc == QN_OK, "min_draws 1: rc %d", rc);
    qn_sampler_free(sq);
    free(q.t.buf); free(q.b); free(q.x_star);
}

static void test_threaded_block_queries(qn_dtype dt, int n, int k, int64_t rows, int64_t block_rows)
{
    printf("threaded block queries (%s, n=%d, k=%d, rows=%ld, blocks of up to %ld)\n", dt == QN_F32 ? "float32" : "float64", n, k, (long)rows,
           (long)block_rows);
    const double sv[6] = {12, 9, 7, 5, 4, 3};
    problem_t p = make_problem(60000, n, 6, sv, 0.3, 0.5, dt, 37);
    const int saved = qk_max_threads();
    job_t one;
    memset(&one, 0, sizeof one);
    one.a = &p.t.a, one.b = p.b, one.seed = 5, one.k = k, one.rows = rows, one.block_rows = block_rows;
    one.x = malloc((size_t)n * sizeof(double));
    job_t four = one, again = one;
    four.x = malloc((size_t)n * sizeof(double));
    again.x = malloc((size_t)n * sizeof(double));
    qk_set_threads(1);
    run_job(&one);
    qk_set_threads(4);
    run_job(&four);
    run_job(&again);
    CHECK(one.rc == QN_OK && four.rc == QN_OK && again.rc == QN_OK, "return codes %d %d %d", one.rc, four.rc, again.rc);
    const double big = max_abs(one.x, (size_t)n);
    CHECK(max_diff(one.x, four.x, (size_t)n) < 1e-9 * fmax(1.0, big), "1 and 4 threads: coefficients differ by %g", max_diff(one.x, four.x, (size_t)n));
    CHECK(close_rel(one.ck.spread, four.ck.spread, 1e-8) && close_rel(one.ck.spread_se, four.ck.spread_se, 1e-8) &&
              close_rel(one.ck.loss_sd, four.ck.loss_sd, 1e-8) && close_rel(one.ck.rel_residual, four.ck.rel_residual, 1e-9) &&
              one.ck.val_draws == four.ck.val_draws,
          "1 and 4 threads: spread %g vs %g, loss_sd %g vs %g", one.ck.spread, four.ck.spread, one.ck.loss_sd, four.ck.loss_sd);
    CHECK(!memcmp(four.x, again.x, (size_t)n * sizeof(double)) && !memcmp(&four.ck, &again.ck, sizeof four.ck),
          "two 4-thread runs of the same block query differ");
    qk_set_threads(saved);
    free(one.x); free(four.x); free(again.x);
    free(p.t.buf); free(p.b); free(p.x_star);
}

int main(void)
{
    test_rng();
    test_sorted_uniforms();
    test_groups();
    test_sampler(QN_F32);
    test_sampler(QN_F64);
    test_buckets();
    test_top_subspace();
    test_solve_normal();
    test_check_against_python();
    test_check_moments();
    test_exact_solve(QN_F64, 0);
    test_exact_solve(QN_F64, 5);
    test_exact_solve(QN_F32, 0);
    test_exact_solve(QN_F32, 7);
    test_gram();
    test_gram_reads_only_what_blas_wrote();
    test_blas_guard_sharing();
    test_weights();
    test_ridge_matches_exact();
    test_fused_vs_plain(QN_F32, 24, 5, 1600);
    test_fused_vs_plain(QN_F64, 60, 6, 3000);
    test_query_accuracy(QN_F32, 30, QN_METHOD_EXACT);
    test_query_accuracy(QN_F64, 30, QN_METHOD_EXACT);
    test_query_accuracy(QN_F32, 300, QN_METHOD_ITERATIVE);
    test_threaded_kernels(QN_F32, 45, 1913, 0);
    test_threaded_kernels(QN_F64, 64, 2000, 5);
    test_threaded_kernels(QN_F32, 20, 777, 3);
    test_eigh_all(60, 10);
    test_eigh_all(24, 12);
    test_eigh_warm();
    test_team_width();
    test_chunks();
    test_partial_sums();
    test_blas_thread_counter();
    test_threaded_draw();
    test_threaded_queries(QN_F32, 64, 8, 6000);
    test_threaded_queries(QN_F64, 90, 6, 5000);
    test_block_sizes();
    test_block_draws(QN_F32);
    test_block_draws(QN_F64);
    test_block_weights(QN_F32);
    test_block_weights(QN_F64);
    test_uniform_blocks();
    test_uniform_blocks_edge();
    test_draw_sample(QN_F32);
    test_draw_sample(QN_F64);
    test_block_query_plain_options(QN_F32);
    test_block_query_plain_options(QN_F64);
    test_block_query_fused_vs_plain(QN_F32, 24, 5, 1600, 16);
    test_block_query_fused_vs_plain(QN_F64, 60, 6, 3000, 64);
    test_block_query_accuracy(QN_F32);
    test_block_query_accuracy(QN_F64);
    test_block_ridge_matches_exact();
    test_block_query_clustered(QN_F32);
    test_block_query_clustered(QN_F64);
    test_block_query_mixed(QN_F32);
    test_block_query_mixed(QN_F64);
    test_threaded_block_queries(QN_F32, 64, 8, 20000, 64);
    test_threaded_block_queries(QN_F64, 90, 6, 6000, 32);
    test_flat_spectrum_is_refused();
    test_arguments();
    printf("PARDIGEST %016llx\n", (unsigned long long)g_pardigest);
    printf("\n%d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
