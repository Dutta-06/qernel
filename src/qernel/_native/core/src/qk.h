#ifndef QK_H
#define QK_H
#include <stdint.h>

#define QK_FUSED_MAX_N 256
#define QK_GRAM_MAX_N 256
#define QK_MAX_GROUPS 16
#define QK_CHECK_Q (4 + QK_MAX_GROUPS)

int qk_version(void);
int qk_max_threads(void);
void qk_set_threads(int t);

void qk_row_norms_f32(const float *a, int64_t m, int64_t n, int64_t lda, double *out);
void qk_row_norms_f64(const double *a, int64_t m, int64_t n, int64_t lda, double *out);
int qk_row_norms_cumsum_f32(const float *a, int64_t m, int64_t n, int64_t lda, double *norms, double *cdf);
int qk_row_norms_cumsum_f64(const double *a, int64_t m, int64_t n, int64_t lda, double *norms, double *cdf);

int qk_gather_f32(const float *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *scale,
                  double *out);
int qk_gather_f64(const double *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *scale,
                  double *out);

int qk_gram_atb_f32_f32(const float *a, int64_t m, int64_t n, int64_t lda, const float *b, int64_t sb, double *g_out,
                        double *c_out);
int qk_gram_atb_f32_f64(const float *a, int64_t m, int64_t n, int64_t lda, const double *b, int64_t sb, double *g_out,
                        double *c_out);

void qk_query_par_test(int64_t min_macs, int force_nt);
int64_t qk_query_par_regions(void);
int qk_query_par_last_slots(void);
int qk_query_par_last_team(void);
int qk_team_width(int nt);
void qk_team_note(void);
int qk_sum_chunks(int64_t npages, int64_t partial_doubles);
int qk_gram_is_chunked(int64_t n, int ngrp);
void qk_chunk_probe_set(void (*probe)(int chunk, int tid));
void qk_par_mark(void);
int qk_par_warm(void);
void qk_par_warm_test(int mode);

int qk_group_grams_f32(const float *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *w,
                       const uint8_t *grp, int ngrp, double *out);
int qk_group_grams_f64(const double *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *w,
                       const uint8_t *grp, int ngrp, double *out);

int qk_project_normal_f32(const float *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *w,
                          const double *bw, const uint8_t *grp, int nshare, const double *v, int64_t k, int64_t kp,
                          double *ztz, double *ztb);
int qk_project_normal_f64(const double *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r,
                          const double *w, const double *bw, const uint8_t *grp, int nshare, const double *v, int64_t k,
                          int64_t kp, double *ztz, double *ztb);

int qk_predict_f32(const float *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *xt,
                   int nx, double *out);
int qk_predict_f64(const double *a, int64_t m, int64_t n, int64_t lda, const int64_t *idx, int64_t r, const double *xt,
                   int nx, double *out);

int qk_sample_rows(const double *cdf, const double *norms, int64_t m, const double *u, int64_t count, double fro_sq,
                   int64_t *idx, double *prob);
int qk_build_buckets(const double *cdf, int64_t m, int64_t nb, double scale, uint32_t *start);
int qk_sample_rows_bucketed(const double *cdf, const double *norms, int64_t m, const uint32_t *start, int64_t nb,
                            double scale, const double *u, int64_t count, double fro_sq, int64_t *idx, double *prob);
void qk_draw_weights(double *w, int64_t count);
void qk_draw_weights_n(double *w, int64_t count, int64_t draws);
int qk_gather_targets(const double *b, int64_t m, const int64_t *idx, int64_t count, const double *w, double *b_s,
                      double *bw_s);
int qk_check_moments(const double *pred, const double *bv, int64_t g, int nx, int shrink, double *sums, double *devs);
int qk_check_moments_draws(const double *pred, const double *bv, int64_t rows, const int64_t *starts, int64_t g, int nx,
                           int shrink, double *sums, double *devs, double *row_full);
#endif
