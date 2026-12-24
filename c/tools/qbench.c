#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../include/qernel.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static double g_settle = 0.3;
static void settle(void)
{
    if (g_settle > 0.0) {
        struct timespec ts = {(time_t)g_settle, (long)((g_settle - (double)(time_t)g_settle) * 1e9)};
        nanosleep(&ts, NULL);
    }
}

static int cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n)
{
    qsort(v, (size_t)n, sizeof(double), cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int parse_list_i(const char *s, int64_t *out, int max)
{
    int n = 0;
    char *copy = strdup(s), *save = NULL;
    for (char *t = strtok_r(copy, ",", &save); t && n < max; t = strtok_r(NULL, ",", &save)) out[n++] = atoll(t);
    free(copy);
    return n;
}

static int parse_list_d(const char *s, double *out, int max)
{
    int n = 0;
    char *copy = strdup(s), *save = NULL;
    for (char *t = strtok_r(copy, ",", &save); t && n < max; t = strtok_r(NULL, ",", &save)) out[n++] = atof(t);
    free(copy);
    return n;
}

static double test_rmse(const float *x_test, const double *y_test, int64_t mt, int64_t n, const double *coef)
{
    double acc = 0.0;
#pragma omp parallel for reduction(+ : acc) schedule(static)
    for (int64_t i = 0; i < mt; i++) {
        double p = 0.0;
        const float *row = x_test + i * n;
        for (int64_t j = 0; j < n; j++) p += (double)row[j] * coef[j];
        const double e = p - y_test[i];
        acc += e * e;
    }
    return sqrt(acc / (double)mt);
}

int main(int argc, char **argv)
{
    const char *path = NULL;
    int64_t cols = 0, label = 0, train = 0, ks[16] = {5, 20}, nk = 2, nseeds = 9, reps = 5;
    double eps[16] = {0.1, 0.05}, tol = 0.01, loss_tol = 0.03;
    int neps = 2, zscore = 1, threads = 0, profile = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--bin") && v) path = argv[++i];
        else if (!strcmp(a, "--cols") && v) cols = atoll(argv[++i]);
        else if (!strcmp(a, "--label-col") && v) label = atoll(argv[++i]);
        else if (!strcmp(a, "--rows") && v) train = atoll(argv[++i]);
        else if (!strcmp(a, "--k") && v) nk = parse_list_i(argv[++i], ks, 16);
        else if (!strcmp(a, "--eps") && v) neps = parse_list_d(argv[++i], eps, 16);
        else if (!strcmp(a, "--seeds") && v) nseeds = atoll(argv[++i]);
        else if (!strcmp(a, "--reps") && v) reps = atoll(argv[++i]);
        else if (!strcmp(a, "--settle") && v) g_settle = atof(argv[++i]);
        else if (!strcmp(a, "--threads") && v) threads = atoi(argv[++i]);
        else if (!strcmp(a, "--tol") && v) tol = atof(argv[++i]);
        else if (!strcmp(a, "--loss-tol") && v) loss_tol = atof(argv[++i]);
        else if (!strcmp(a, "--no-zscore")) zscore = 0;
        else if (!strcmp(a, "--profile")) profile = 1;
        else {
            fprintf(stderr, "unknown or incomplete argument: %s\n", a);
            return 2;
        }
    }
    if (!path || cols < 2 || train < 1 || label < 0 || label >= cols) {
        fprintf(stderr, "usage: qbench --bin FILE --cols C --label-col L --rows TRAIN [--k 5,20] [--eps 0.1,0.05] [--seeds 9]\n");
        return 2;
    }
    if (threads > 0) qn_set_threads(threads);

    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        perror(path);
        return 1;
    }
    const int64_t total = (int64_t)st.st_size / (cols * 4);
    if (train >= total) {
        fprintf(stderr, "file has %ld rows, need more than %ld for training\n", (long)total, (long)train);
        return 1;
    }
    const float *raw = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (raw == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    const int64_t n = cols - 1, mt = total - train;
    float *x = qn_malloc_big((size_t)total * n * sizeof(float));
    double *y = qn_malloc_big((size_t)total * sizeof(double));
    if (!x || !y) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    double t0 = now();
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < total; i++) {
        const float *src = raw + i * cols;
        float *dst = x + i * n;
        int64_t q = 0;
        for (int64_t j = 0; j < cols; j++) {
            if (j == label) y[i] = (double)src[j];
            else dst[q++] = src[j];
        }
    }
    if (zscore) {
        double *mu = calloc((size_t)n, sizeof(double)), *sd = calloc((size_t)n, sizeof(double));
        const int nt = omp_get_max_threads();
        double *pm = calloc((size_t)nt * n, sizeof(double)), *pq = calloc((size_t)nt * n, sizeof(double));
#pragma omp parallel
        {
            double *am = pm + (size_t)omp_get_thread_num() * n, *aq = pq + (size_t)omp_get_thread_num() * n;
#pragma omp for schedule(static)
            for (int64_t i = 0; i < train; i++)
                for (int64_t j = 0; j < n; j++) {
                    const double v = (double)x[i * n + j];
                    am[j] += v;
                    aq[j] += v * v;
                }
        }
        for (int64_t j = 0; j < n; j++) {
            double s = 0.0, q = 0.0;
            for (int t = 0; t < nt; t++) s += pm[(size_t)t * n + j], q += pq[(size_t)t * n + j];
            mu[j] = s / (double)train;
            const double var = q / (double)train - mu[j] * mu[j];
            sd[j] = var > 0.0 ? sqrt(var) : 1.0;
        }
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < total; i++)
            for (int64_t j = 0; j < n; j++) x[i * n + j] = (float)(((double)x[i * n + j] - mu[j]) / sd[j]);
        free(mu); free(sd); free(pm); free(pq);
    }
    double ymean = 0.0;
    for (int64_t i = 0; i < train; i++) ymean += y[i];
    ymean /= (double)train;
    for (int64_t i = 0; i < total; i++) y[i] -= ymean;
    munmap((void *)raw, (size_t)st.st_size);
    close(fd);
    printf("%s: train %ld x %ld float32, test %ld rows, %d threads; prepared in %.1f s\n", path, (long)train, (long)n, (long)mt,
           qn_max_threads(), now() - t0);

    qn_matrix A = {x, train, n, n, QN_F32};
    const double *b = y;
    const float *xt = x + train * n;
    const double *yt = y + train;

    int64_t kmax = 0;
    for (int i = 0; i < nk; i++) kmax = ks[i] > kmax ? ks[i] : kmax;
    double *xe = malloc((size_t)n * sizeof(double));
    double best_exact = 1e30;
    for (int r = 0; r < reps; r++) {
        settle();
        const double s0 = now();
        if (qn_solve_exact(&A, b, kmax, 0.0, xe) != QN_OK) {
            fprintf(stderr, "exact solve failed\n");
            return 1;
        }
        const double dt = now() - s0;
        if (dt < best_exact) best_exact = dt;
    }
    double best_build = 1e30;
    qn_sampler *sa = NULL;
    for (int r = 0; r < reps; r++) {
        qn_sampler_free(sa);
        settle();
        const double s0 = now();
        if (qn_sampler_new(&A, &sa) != QN_OK) {
            fprintf(stderr, "sampler build failed\n");
            return 1;
        }
        const double dt = now() - s0;
        if (dt < best_build) best_build = dt;
    }
    printf("exact solve (k = %ld) %.1f ms, sampler build %.1f ms (best of %ld)\n\n", (long)kmax, best_exact * 1e3,
           best_build * 1e3, (long)reps);
    printf("%-3s %-5s %8s | %9s %9s %9s | %7s %7s | %9s %9s %9s | %7s\n", "k", "eps", "rows", "exact ms", "build ms", "query ms",
           "q-spdup", "1-shot", "RMSE exact", "RMSE samp", "dRMSE %", "trusted");

    double *xs = malloc((size_t)n * sizeof(double));
    double *tm = malloc((size_t)nseeds * sizeof(double)), *dr = malloc((size_t)nseeds * sizeof(double));
    for (int ki = 0; ki < nk; ki++) {
        const int64_t k = ks[ki];
        if (qn_solve_exact(&A, b, k, 0.0, xe) != QN_OK) return 1;
        const double rmse_e = test_rmse(xt, yt, mt, n, xe);
        for (int ei = 0; ei < neps; ei++) {
            const int64_t rows = (int64_t)ceil(4.0 * (double)k / (eps[ei] * eps[ei]));
            if (rows * 4 > train) {
                printf("%-3ld %-5.2f %8ld | skipped: more than a quarter of the rows\n", (long)k, eps[ei], (long)rows);
                continue;
            }
            qn_query_opts o;
            qn_query_opts_default(&o);
            double stage[QN_STAGES] = {0}, stage_sum[QN_STAGES] = {0};
            if (profile) o.profile = stage;
            qn_check ck;
            qn_rng warm;
            qn_rng_seed(&warm, 424242);
            qn_query(sa, b, k, rows, &o, &warm, xs, &ck);
            int trusted = 0;
            double worst = -1e30;
            for (int64_t s = 0; s < nseeds; s++) {
                qn_rng rng;
                qn_rng_seed(&rng, 1000 + (uint64_t)s);
                settle();
                const double s0 = now();
                const int rc = qn_query(sa, b, k, rows, &o, &rng, xs, &ck);
                tm[s] = now() - s0;
                for (int q = 0; q < QN_STAGES; q++) stage_sum[q] += stage[q];
                if (rc != QN_OK) {
                    fprintf(stderr, "query failed: %d\n", rc);
                    return 1;
                }
                const double rmse_s = test_rmse(xt, yt, mt, n, xs);
                dr[s] = 100.0 * (rmse_s - rmse_e) / rmse_e;
                if (dr[s] > worst) worst = dr[s];
                trusted += qn_check_trusted(&ck, tol, 2.0, loss_tol);
            }
            const double q = median(tm, (int)nseeds), d = median(dr, (int)nseeds);
            printf("%-3ld %-5.2f %8ld | %9.1f %9.1f %9.2f | %6.1fx %6.2fx | %9.5f %9.5f %+8.3f%% | %3d/%-3ld\n", (long)k, eps[ei],
                   (long)rows, best_exact * 1e3, best_build * 1e3, q * 1e3, best_exact / q, best_exact / (best_build + q), rmse_e,
                   rmse_e * (1.0 + d / 100.0), d, trusted, (long)nseeds);
            if (profile) {
                static const char *names[QN_STAGES] = {"draw", "gram", "eigh", "project", "solve", "plain", "validate", "check"};
                printf("      stages (mean ms):");
                for (int q = 0; q < QN_STAGES; q++)
                    if (stage_sum[q] > 0.0) printf(" %s %.2f", names[q], 1e3 * stage_sum[q] / (double)nseeds);
                printf("\n");
            }
            fflush(stdout);
        }
    }
    qn_sampler_free(sa);
    return 0;
}
