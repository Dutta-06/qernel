#ifndef QERNEL_H
#define QERNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QN_VERSION 2

enum {
    QN_OK = 0,
    QN_ERR_ARG = -1,
    QN_ERR_MEM = -2,
    QN_ERR_LAPACK = -3,
    QN_ERR_RANGE = -4,
    QN_ERR_ZERO = -5
};

int qn_version(void);

typedef enum { QN_F32 = 0, QN_F64 = 1 } qn_dtype;

typedef struct {
    const void *data;
    int64_t m, n, lda;
    qn_dtype dtype;
} qn_matrix;

typedef struct {
    uint64_t s[4];
} qn_rng;
void qn_rng_seed(qn_rng *r, uint64_t seed);
uint64_t qn_rng_u64(qn_rng *r);
double qn_rng_uniform(qn_rng *r);

typedef struct qn_sampler qn_sampler;
int qn_sampler_new(const qn_matrix *a, qn_sampler **out);
void qn_sampler_free(qn_sampler *s);
double qn_sampler_fro_sq(const qn_sampler *s);
const qn_matrix *qn_sampler_matrix(const qn_sampler *s);
int qn_sample_rows(qn_sampler *s, int64_t count, qn_rng *rng, int64_t *idx, double *prob);
void qn_uniform_rows(int64_t m, int64_t count, qn_rng *rng, int64_t *idx);

int64_t qn_io_block_rows(const qn_matrix *a);
int64_t qn_effective_block(int64_t block_rows, int64_t count, int64_t min_draws);
int64_t qn_block_capacity(int64_t count, int64_t block_rows, int64_t min_draws);
int qn_sample_blocks(qn_sampler *s, int64_t count, int64_t block_rows, int64_t min_draws, qn_rng *rng, int64_t *idx, double *prob,
                     int64_t *starts, int64_t *rows, int64_t *draws);

typedef struct {
    double spread;
    double spread_se;
    double rel_residual;
    double excess;
    double excess_se;
    double loss_sd;
    int shrink, splits;
    int64_t val_draws;
    int route;
} qn_check;

enum { QN_ROUTE_EXACT = 0, QN_ROUTE_ITERATIVE = 1 };

double qn_check_loss_upper(const qn_check *c, double z);
int qn_check_trusted(const qn_check *c, double tol, double z, double loss_tol);
int64_t qn_check_rows_needed(const qn_check *c, int64_t rows, double tol, double z, double margin, double loss_tol);

typedef enum { QN_METHOD_AUTO = 0, QN_METHOD_EXACT = 1, QN_METHOD_ITERATIVE = 2 } qn_method;

typedef struct {
    int64_t solve_rows;
    int64_t val_rows;
    int shrink, splits;
    double ridge;
    qn_method method;
    int allow_fused;
    double *profile;
    int64_t block_rows;
    int64_t min_draws;
} qn_query_opts;

enum { QN_STAGE_DRAW, QN_STAGE_GRAM, QN_STAGE_EIGH, QN_STAGE_PROJECT, QN_STAGE_SOLVE, QN_STAGE_PLAIN, QN_STAGE_VALIDATE,
       QN_STAGE_CHECK, QN_STAGES };

void qn_query_opts_default(qn_query_opts *o);

int qn_query(qn_sampler *s, const double *b, int64_t k, int64_t rows, const qn_query_opts *opts, qn_rng *rng,
             double *x, qn_check *check);

int qn_solve_exact(const qn_matrix *a, const double *b, int64_t k, double ridge, double *x);

int qn_gram_atb(const qn_matrix *a, const double *b, double *gram, double *atb);

void *qn_malloc_big(size_t bytes);
void qn_free(void *p);

void qn_set_threads(int t);
int qn_max_threads(void);

void qn_blas_enter(void);
void qn_blas_leave(void);
void qn_blas_share(void (*enter)(void), void (*leave)(void));

#ifdef __cplusplus
}
#endif
#endif
