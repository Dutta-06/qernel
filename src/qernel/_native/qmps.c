#include <complex.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef double complex cplx;

#define QM_VERSION 1
#define QM_OK 0
#define QM_ERR_ALLOC (-2)
#define QM_ERR_ARG (-3)
#define QM_ERR_LAPACK (-8)
#define QM_MAX_STATEVECTOR_QUBITS 26

typedef struct {
    double eps_sum, err_dist, max_eps, cutoff, fid_est;
    int64_t n_trunc, n_gate1, n_gate2;
    int32_t n, max_bond, center, bond_max;
} qm_info;

typedef struct qm_state {
    int n, max_bond, center;
    double cutoff;
    int *bond;
    cplx **T;
    double eps_sum, err_dist, max_eps, fid_est;
    int64_t n_trunc, n_gate1, n_gate2;
} qm_state;

extern void zgesdd_(const char *, const int *, const int *, cplx *, const int *, double *, cplx *, const int *, cplx *, const int *,
                    cplx *, const int *, double *, int *, int *);
extern void zgesvd_(const char *, const char *, const int *, const int *, cplx *, const int *, double *, cplx *, const int *, cplx *,
                    const int *, cplx *, const int *, double *, int *);
extern void zgeqrf_(const int *, const int *, cplx *, const int *, cplx *, cplx *, const int *, int *);
extern void zungqr_(const int *, const int *, const int *, cplx *, const int *, cplx *, cplx *, const int *, int *);
extern void zgemm_(const char *, const char *, const int *, const int *, const int *, const cplx *, const cplx *, const int *,
                   const cplx *, const int *, const cplx *, cplx *, const int *);
extern void openblas_set_num_threads(int) __attribute__((weak));
extern int openblas_get_num_threads(void) __attribute__((weak));

int qm_version(void) { return QM_VERSION; }


static int g_blas_depth = 0, g_blas_saved = 0;
static void (*g_guard_enter)(void), (*g_guard_leave)(void);

static void blas_local_enter(void)
{
    if (!openblas_set_num_threads || !openblas_get_num_threads) return;
#pragma omp critical(qm_blas)
    {
        if (g_blas_depth++ == 0) {
            g_blas_saved = openblas_get_num_threads();
            openblas_set_num_threads(1);
        }
    }
}

static void blas_local_leave(void)
{
    if (!openblas_set_num_threads || !openblas_get_num_threads) return;
#pragma omp critical(qm_blas)
    {
        if (--g_blas_depth == 0) openblas_set_num_threads(g_blas_saved);
    }
}

void qm_blas_enter(void)
{
    if (g_guard_enter) g_guard_enter();
    else blas_local_enter();
}

void qm_blas_leave(void)
{
    if (g_guard_leave) g_guard_leave();
    else blas_local_leave();
}

void qm_blas_share(void (*enter)(void), void (*leave)(void))
{
    g_guard_enter = enter;
    g_guard_leave = leave;
}

static int g_threads = 0;

void qm_set_threads(int t) { g_threads = t > 0 ? t : 0; }

int qm_max_threads(void)
{
#ifdef _OPENMP
    return g_threads > 0 ? g_threads : omp_get_max_threads();
#else
    return 1;
#endif
}


static void mm(int m, int n, int k, const cplx *A, const cplx *B, cplx *C)
{
    if ((long)m * n * k < 512) {
        for (int i = 0; i < m; i++) {
            cplx *c = C + (size_t)i * n;
            for (int j = 0; j < n; j++) c[j] = 0;
            for (int t = 0; t < k; t++) {
                cplx a = A[(size_t)i * k + t];
                const cplx *b = B + (size_t)t * n;
                for (int j = 0; j < n; j++) c[j] += a * b[j];
            }
        }
        return;
    }
    const cplx one = 1.0, zero = 0.0;
    zgemm_("N", "N", &n, &m, &k, &one, B, &n, A, &k, &zero, C, &n);
}

static void mm_ah_b(int m, int n, int k, const cplx *A, const cplx *B, cplx *C)
{
    if ((long)m * n * k < 512) {
        for (long x = 0; x < (long)m * n; x++) C[x] = 0;
        for (int t = 0; t < k; t++) {
            for (int i = 0; i < m; i++) {
                cplx a = conj(A[(size_t)t * m + i]);
                cplx *c = C + (size_t)i * n;
                const cplx *b = B + (size_t)t * n;
                for (int j = 0; j < n; j++) c[j] += a * b[j];
            }
        }
        return;
    }
    const cplx one = 1.0, zero = 0.0;
    zgemm_("N", "C", &n, &m, &k, &one, B, &n, A, &m, &zero, C, &n);
}

enum { WS_THETA, WS_TMP, WS_A, WS_U, WS_VT, WS_S, WS_RWORK, WS_IWORK, WS_WORK, WS_QA, WS_QTAU, WS_QR, WS_QWORK, WS_COUNT };
static __thread struct { void *p; size_t cap; } g_ws[WS_COUNT];
static __thread int g_ws_armed;
static pthread_key_t g_ws_key;
static pthread_once_t g_ws_once = PTHREAD_ONCE_INIT;

void qm_release_scratch(void);
static void ws_thread_exit(void *unused) { (void)unused; qm_release_scratch(); }
static void ws_key_create(void) { pthread_key_create(&g_ws_key, ws_thread_exit); }

static void *ws(int slot, size_t bytes)
{
    if (!g_ws_armed) {
        pthread_once(&g_ws_once, ws_key_create);
        pthread_setspecific(g_ws_key, &g_ws_armed);
        g_ws_armed = 1;
    }
    if (bytes == 0) bytes = 1;
    if (bytes > g_ws[slot].cap) {
        free(g_ws[slot].p);
        size_t want = bytes + bytes / 4 + 64;
        g_ws[slot].p = malloc(want);
        g_ws[slot].cap = g_ws[slot].p ? want : 0;
    }
    return g_ws[slot].p;
}

void qm_release_scratch(void)
{
    for (int i = 0; i < WS_COUNT; i++) { free(g_ws[i].p); g_ws[i].p = NULL; g_ws[i].cap = 0; }
}

#ifdef QM_TESTING
int qm_test_force_svd_fallback;
#define SVD_FORCE_FALLBACK (qm_test_force_svd_fallback)
#else
#define SVD_FORCE_FALLBACK 0
#endif

static __thread struct { char job; int p, q, lwork; } g_lw[8];
static __thread int g_lw_next;

static int svd(char job, int p, int q, const cplx *src, double *S, cplx *U, cplx *VT)
{
    int mn = p < q ? p : q, mx = p > q ? p : q, info = 0, lwork = -1;
    int ldu = job == 'N' ? 1 : p, ldvt = job == 'N' ? 1 : mn;
    cplx *a = ws(WS_A, (size_t)p * q * sizeof(cplx)), wq;
    long lrw = (long)mn * (5L * mn + 7 > 2L * mx + 2L * mn + 1 ? 5L * mn + 7 : 2L * mx + 2L * mn + 1);
    double *rwork = ws(WS_RWORK, (size_t)lrw * sizeof(double));
    int *iwork = ws(WS_IWORK, (size_t)8 * mn * sizeof(int));
    if (!a || !rwork || !iwork) return QM_ERR_ALLOC;
    for (int x = 0; x < p; x++) for (int y = 0; y < q; y++) a[x + (size_t)y * p] = src[(size_t)x * q + y];
    int slot = -1;
    for (int c = 0; c < 8; c++) if (g_lw[c].job == job && g_lw[c].p == p && g_lw[c].q == q && g_lw[c].lwork > 0) { slot = c; break; }
    if (slot < 0) {
        zgesdd_(&job, &p, &q, a, &p, S, U, &ldu, VT, &ldvt, &wq, &lwork, rwork, iwork, &info);
        slot = g_lw_next++ & 7;
        g_lw[slot].job = job; g_lw[slot].p = p; g_lw[slot].q = q; g_lw[slot].lwork = (int)creal(wq) + 1;
    }
    lwork = g_lw[slot].lwork;
    cplx *work = ws(WS_WORK, (size_t)lwork * sizeof(cplx));
    if (!work) return QM_ERR_ALLOC;
    zgesdd_(&job, &p, &q, a, &p, S, U, &ldu, VT, &ldvt, work, &lwork, rwork, iwork, &info);
    if (SVD_FORCE_FALLBACK == 2) info = -4;
    if (info < 0) return QM_ERR_LAPACK;
    if (info == 0 && !SVD_FORCE_FALLBACK) return QM_OK;
    for (int x = 0; x < p; x++) for (int y = 0; y < q; y++) a[x + (size_t)y * p] = src[(size_t)x * q + y];
    lwork = -1;
    zgesvd_(&job, &job, &p, &q, a, &p, S, U, &ldu, VT, &ldvt, &wq, &lwork, rwork, &info);
    lwork = (int)creal(wq) + 1;
    work = ws(WS_WORK, (size_t)lwork * sizeof(cplx));
    if (!work) return QM_ERR_ALLOC;
    zgesvd_(&job, &job, &p, &q, a, &p, S, U, &ldu, VT, &ldvt, work, &lwork, rwork, &info);
    return info == 0 ? QM_OK : QM_ERR_LAPACK;
}

static int choose_rank(const double *S, int mn, double cutoff, int max_bond, double total, double *disc)
{
    double d = 0, lim = cutoff * total;
    int k = mn;
    while (k > 1 && d + S[k - 1] * S[k - 1] <= lim) { d += S[k - 1] * S[k - 1]; k--; }
    while (k > max_bond && k > 1) { d += S[k - 1] * S[k - 1]; k--; }
    *disc = d;
    return k;
}

static int bond_max(const qm_state *s)
{
    int mb = 1;
    for (int i = 0; i <= s->n; i++) if (s->bond[i] > mb) mb = s->bond[i];
    return mb;
}


qm_state *qm_new(int n, int max_bond, double cutoff)
{
    if (n < 1 || max_bond < 1 || !(cutoff >= 0) || cutoff >= 1) return NULL;
    qm_state *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = n; s->max_bond = max_bond; s->cutoff = cutoff; s->fid_est = 1.0; s->center = 0;
    s->bond = calloc((size_t)n + 1, sizeof(int));
    s->T = calloc((size_t)n, sizeof(cplx *));
    if (!s->bond || !s->T) goto fail;
    for (int i = 0; i <= n; i++) s->bond[i] = 1;
    for (int i = 0; i < n; i++) {
        s->T[i] = calloc(2, sizeof(cplx));
        if (!s->T[i]) goto fail;
        s->T[i][0] = 1.0;
    }
    return s;
fail:
    if (s->T) for (int i = 0; i < n; i++) free(s->T[i]);
    free(s->T); free(s->bond); free(s);
    return NULL;
}

void qm_free(qm_state *s)
{
    if (!s) return;
    for (int i = 0; i < s->n; i++) free(s->T[i]);
    free(s->T); free(s->bond); free(s);
}

qm_state *qm_clone(const qm_state *s)
{
    qm_state *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    *c = *s;
    c->bond = malloc((size_t)(s->n + 1) * sizeof(int));
    c->T = calloc((size_t)s->n, sizeof(cplx *));
    if (!c->bond || !c->T) goto fail;
    memcpy(c->bond, s->bond, (size_t)(s->n + 1) * sizeof(int));
    for (int i = 0; i < s->n; i++) {
        size_t len = (size_t)s->bond[i] * 2 * s->bond[i + 1];
        c->T[i] = malloc(len * sizeof(cplx));
        if (!c->T[i]) goto fail;
        memcpy(c->T[i], s->T[i], len * sizeof(cplx));
    }
    return c;
fail:
    if (c->T) for (int i = 0; i < s->n; i++) free(c->T[i]);
    free(c->T); free(c->bond); free(c);
    return NULL;
}

int qm_info_get(const qm_state *s, qm_info *out, int32_t *bonds)
{
    if (!s || !out) return QM_ERR_ARG;
    out->eps_sum = s->eps_sum; out->err_dist = s->err_dist; out->max_eps = s->max_eps; out->cutoff = s->cutoff;
    out->fid_est = s->fid_est; out->n_trunc = s->n_trunc; out->n_gate1 = s->n_gate1; out->n_gate2 = s->n_gate2;
    out->n = s->n; out->max_bond = s->max_bond; out->center = s->center;
    out->bond_max = bond_max(s);
    if (bonds) for (int i = 0; i <= s->n; i++) bonds[i] = s->bond[i];
    return QM_OK;
}


static int move_right(qm_state *s, int j)
{
    int l = s->bond[j], r = s->bond[j + 1], r2 = s->bond[j + 2];
    int p = 2 * l, q = r, k = p < q ? p : q, info = 0, lwork = 64 * (q > 1 ? q : 1);
    cplx *cm = ws(WS_QA, (size_t)p * q * sizeof(cplx)), *tau = ws(WS_QTAU, (size_t)k * sizeof(cplx)), *R = ws(WS_QR, (size_t)k * q * sizeof(cplx));
    cplx *work = ws(WS_QWORK, (size_t)lwork * sizeof(cplx));
    cplx *newA = malloc((size_t)p * k * sizeof(cplx)), *newB = malloc((size_t)k * 2 * r2 * sizeof(cplx));
    int rc = QM_ERR_ALLOC;
    if (!cm || !tau || !R || !work || !newA || !newB) goto done;
    for (int i = 0; i < p; i++) for (int c = 0; c < q; c++) cm[i + (size_t)c * p] = s->T[j][(size_t)i * q + c];
    zgeqrf_(&p, &q, cm, &p, tau, work, &lwork, &info);
    if (info) { rc = QM_ERR_LAPACK; goto done; }
    for (int c = 0; c < k; c++) for (int cc = 0; cc < q; cc++) R[(size_t)c * q + cc] = c <= cc ? cm[c + (size_t)cc * p] : 0;
    zungqr_(&p, &k, &k, cm, &p, tau, work, &lwork, &info);
    if (info) { rc = QM_ERR_LAPACK; goto done; }
    for (int i = 0; i < p; i++) for (int c = 0; c < k; c++) newA[(size_t)i * k + c] = cm[i + (size_t)c * p];
    mm(k, 2 * r2, q, R, s->T[j + 1], newB);
    free(s->T[j]); free(s->T[j + 1]);
    s->T[j] = newA; s->T[j + 1] = newB; newA = newB = NULL;
    s->bond[j + 1] = k;
    s->center = j + 1;
    rc = QM_OK;
done:
    free(newA); free(newB);
    return rc;
}

static int move_left(qm_state *s, int j)
{
    int l0 = s->bond[j - 1], l = s->bond[j], r = s->bond[j + 1];
    int p = 2 * r, q = l, k = p < q ? p : q, info = 0, lwork = 64 * (q > 1 ? q : 1);
    size_t len = (size_t)l * 2 * r;
    cplx *cm = ws(WS_QA, len * sizeof(cplx)), *tau = ws(WS_QTAU, (size_t)k * sizeof(cplx)), *L = ws(WS_QR, (size_t)l * k * sizeof(cplx));
    cplx *work = ws(WS_QWORK, (size_t)lwork * sizeof(cplx));
    cplx *newA = malloc((size_t)k * p * sizeof(cplx)), *newPrev = malloc((size_t)l0 * 2 * k * sizeof(cplx));
    int rc = QM_ERR_ALLOC;
    if (!cm || !tau || !L || !work || !newA || !newPrev) goto done;
    for (size_t x = 0; x < len; x++) cm[x] = conj(s->T[j][x]);
    zgeqrf_(&p, &q, cm, &p, tau, work, &lwork, &info);
    if (info) { rc = QM_ERR_LAPACK; goto done; }
    for (int a = 0; a < l; a++) for (int c = 0; c < k; c++) L[(size_t)a * k + c] = c <= a ? conj(cm[c + (size_t)a * p]) : 0;
    zungqr_(&p, &k, &k, cm, &p, tau, work, &lwork, &info);
    if (info) { rc = QM_ERR_LAPACK; goto done; }
    for (int c = 0; c < k; c++) for (int i = 0; i < p; i++) newA[(size_t)c * p + i] = conj(cm[i + (size_t)c * p]);
    mm(l0 * 2, k, l, s->T[j - 1], L, newPrev);
    free(s->T[j]); free(s->T[j - 1]);
    s->T[j] = newA; s->T[j - 1] = newPrev; newA = newPrev = NULL;
    s->bond[j] = k;
    s->center = j - 1;
    rc = QM_OK;
done:
    free(newA); free(newPrev);
    return rc;
}

static int move_center(qm_state *s, int target)
{
    int rc;
    while (s->center < target) if ((rc = move_right(s, s->center))) return rc;
    while (s->center > target) if ((rc = move_left(s, s->center))) return rc;
    return QM_OK;
}


int qm_gate1(qm_state *s, int q, const cplx *U)
{
    if (!s || q < 0 || q >= s->n || !U) return QM_ERR_ARG;
    int l = s->bond[q], r = s->bond[q + 1];
    cplx *A = s->T[q];
    for (int a = 0; a < l; a++) {
        cplx *x0 = A + (size_t)(a * 2) * r, *x1 = x0 + r;
        for (int b = 0; b < r; b++) {
            cplx v0 = x0[b], v1 = x1[b];
            x0[b] = U[0] * v0 + U[1] * v1;
            x1[b] = U[2] * v0 + U[3] * v1;
        }
    }
    s->n_gate1++;
    return QM_OK;
}

static int two_site(qm_state *s, int i, const cplx *U)
{
    int rc = move_center(s, s->center < i ? i : (s->center > i + 1 ? i + 1 : s->center));
    if (rc) return rc;
    int l = s->bond[i], m = s->bond[i + 1], r = s->bond[i + 2];
    int p = 2 * l, q = 2 * r, mn = p < q ? p : q;
    cplx *theta = ws(WS_THETA, (size_t)p * q * sizeof(cplx)), *tmp = ws(WS_TMP, (size_t)4 * r * sizeof(cplx));
    cplx *Uc = ws(WS_U, (size_t)p * mn * sizeof(cplx)), *VT = ws(WS_VT, (size_t)mn * q * sizeof(cplx));
    double *S = ws(WS_S, (size_t)mn * sizeof(double));
    cplx *newA = NULL, *newB = NULL;
    rc = QM_ERR_ALLOC;
    if (!theta || !tmp || !Uc || !VT || !S) goto done;
    mm(p, q, m, s->T[i], s->T[i + 1], theta);
    for (int a = 0; a < l; a++) {
        cplx *th = theta + (size_t)a * 4 * r;
        memcpy(tmp, th, (size_t)4 * r * sizeof(cplx));
        for (int o = 0; o < 4; o++) {
            const cplx *u = U + o * 4;
            cplx *dst = th + (size_t)o * r;
            for (int b = 0; b < r; b++) dst[b] = u[0] * tmp[b] + u[1] * tmp[r + b] + u[2] * tmp[2 * r + b] + u[3] * tmp[3 * r + b];
        }
    }
    if ((rc = svd('S', p, q, theta, S, Uc, VT))) goto done;
    double total = 0, disc = 0;
    for (int c = 0; c < mn; c++) total += S[c] * S[c];
    if (!(total > 0)) { rc = QM_ERR_ARG; goto done; }
    int k = choose_rank(S, mn, s->cutoff, s->max_bond, total, &disc);
    double kept = total - disc, eps = disc / total;
    rc = QM_ERR_ALLOC;
    newA = malloc((size_t)p * k * sizeof(cplx));
    newB = malloc((size_t)k * q * sizeof(cplx));
    if (!newA || !newB) goto done;
    for (int x = 0; x < p; x++) for (int c = 0; c < k; c++) newA[(size_t)x * k + c] = Uc[x + (size_t)c * p];
    const double norm = sqrt(kept);
    for (int c = 0; c < k; c++) {
        double sc = S[c] / norm;
        for (int y = 0; y < q; y++) newB[(size_t)c * q + y] = sc * VT[c + (size_t)y * mn];
    }
    free(s->T[i]); free(s->T[i + 1]);
    s->T[i] = newA; s->T[i + 1] = newB; newA = newB = NULL;
    s->bond[i + 1] = k;
    s->center = i + 1;
    s->n_gate2++;
    if (disc > 0) {
        double nk = 1.0 / sqrt(1.0 - eps);
        s->n_trunc++; s->eps_sum += eps; s->fid_est *= 1.0 - eps;
        s->err_dist += (nk - 1.0) + nk * sqrt(eps);
        if (eps > s->max_eps) s->max_eps = eps;
    }
    rc = QM_OK;
done:
    free(newA); free(newB);
    return rc;
}

static void swap_rows_cols(const cplx *U, cplx *V)
{
    static const int perm[4] = {0, 2, 1, 3};
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) V[perm[r] * 4 + perm[c]] = U[r * 4 + c];
}

static const cplx SWAP4[16] = {1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1};

int qm_gate2(qm_state *s, int q1, int q2, const cplx *U)
{
    if (!s || !U || q1 < 0 || q2 < 0 || q1 >= s->n || q2 >= s->n || q1 == q2) return QM_ERR_ARG;
    cplx V[16];
    if (q1 > q2) { swap_rows_cols(U, V); U = V; int t = q1; q1 = q2; q2 = t; }
    int rc;
    for (int j = q2 - 1; j > q1; j--) if ((rc = two_site(s, j, SWAP4))) return rc;
    if ((rc = two_site(s, q1, U))) return rc;
    for (int j = q1 + 1; j < q2; j++) if ((rc = two_site(s, j, SWAP4))) return rc;
    return QM_OK;
}

int qm_run(qm_state *s, int ngates, const int32_t *qa, const int32_t *qb, const cplx *mats)
{
    if (!s || ngates < 0 || (ngates && (!qa || !qb || !mats))) return QM_ERR_ARG;
    size_t off = 0;
    for (int g = 0; g < ngates; g++) {
        int rc;
        if (qb[g] < 0) { rc = qm_gate1(s, qa[g], mats + off); off += 4; }
        else { rc = qm_gate2(s, qa[g], qb[g], mats + off); off += 16; }
        if (rc) return rc;
    }
    return QM_OK;
}


int qm_amplitude(const qm_state *s, const uint8_t *bits, cplx *out)
{
    if (!s || !bits || !out) return QM_ERR_ARG;
    const int mb = bond_max(s);
    cplx *v = malloc((size_t)mb * sizeof(cplx)), *w = malloc((size_t)mb * sizeof(cplx));
    if (!v || !w) { free(v); free(w); return QM_ERR_ALLOC; }
    v[0] = 1.0;
    for (int i = 0; i < s->n; i++) {
        int l = s->bond[i], r = s->bond[i + 1], x = bits[i] & 1;
        for (int b = 0; b < r; b++) w[b] = 0;
        for (int a = 0; a < l; a++) {
            const cplx *row = s->T[i] + (size_t)(a * 2 + x) * r;
            for (int b = 0; b < r; b++) w[b] += v[a] * row[b];
        }
        cplx *t = v; v = w; w = t;
    }
    *out = v[0];
    free(v); free(w);
    return QM_OK;
}

static int overlap_impl(const qm_state *a, const qm_state *b, cplx *out)
{
    int mb = 1;
    for (int i = 0; i <= a->n; i++) { if (a->bond[i] > mb) mb = a->bond[i]; if (b->bond[i] > mb) mb = b->bond[i]; }
    size_t sq = (size_t)mb * mb;
    cplx *E = malloc(sq * sizeof(cplx)), *E2 = malloc(sq * sizeof(cplx)), *X = malloc(sq * 2 * sizeof(cplx));
    if (!E || !E2 || !X) { free(E); free(E2); free(X); return QM_ERR_ALLOC; }
    E[0] = 1.0;
    for (int i = 0; i < a->n; i++) {
        int la = a->bond[i], ra = a->bond[i + 1], lb = b->bond[i], rb = b->bond[i + 1];
        mm(la, 2 * rb, lb, E, b->T[i], X);
        mm_ah_b(ra, rb, 2 * la, a->T[i], X, E2);
        cplx *t = E; E = E2; E2 = t;
    }
    *out = E[0];
    free(E); free(E2); free(X);
    return QM_OK;
}

int qm_overlap(const qm_state *a, const qm_state *b, cplx *out)
{
    if (!a || !b || !out || a->n != b->n) return QM_ERR_ARG;
    qm_blas_enter();
    int rc = overlap_impl(a, b, out);
    qm_blas_leave();
    return rc;
}

int qm_expect(qm_state *s, int nops, const int32_t *sites, const cplx *ops, cplx *out)
{
    if (!s || nops < 1 || !sites || !ops || !out) return QM_ERR_ARG;
    for (int t = 0; t < nops; t++) {
        if (sites[t] < 0 || sites[t] >= s->n || (t && sites[t] <= sites[t - 1])) return QM_ERR_ARG;
    }
    int lo = sites[0], hi = sites[nops - 1], rc;
    if ((rc = move_center(s, lo))) return rc;
    const int mb = bond_max(s);
    size_t sq = (size_t)mb * mb;
    cplx *E = malloc(sq * sizeof(cplx)), *E2 = malloc(sq * sizeof(cplx)), *X = malloc(sq * 2 * sizeof(cplx)), *Y = malloc(sq * 2 * sizeof(cplx));
    if (!E || !E2 || !X || !Y) { free(E); free(E2); free(X); free(Y); return QM_ERR_ALLOC; }
    int l = s->bond[lo];
    for (int x = 0; x < l; x++) for (int y = 0; y < l; y++) E[(size_t)x * l + y] = x == y;
    int t = 0;
    for (int i = lo; i <= hi; i++) {
        int li = s->bond[i], ri = s->bond[i + 1];
        const cplx *O = (t < nops && sites[t] == i) ? ops + 4 * (t++) : NULL;
        mm(li, 2 * ri, li, E, s->T[i], X);
        const cplx *Yp = X;
        if (O) {
            for (int a = 0; a < li; a++) {
                const cplx *x0 = X + (size_t)(a * 2) * ri, *x1 = x0 + ri;
                cplx *y0 = Y + (size_t)(a * 2) * ri, *y1 = y0 + ri;
                for (int b = 0; b < ri; b++) { y0[b] = O[0] * x0[b] + O[1] * x1[b]; y1[b] = O[2] * x0[b] + O[3] * x1[b]; }
            }
            Yp = Y;
        }
        mm_ah_b(ri, ri, 2 * li, s->T[i], Yp, E2);
        cplx *tt = E; E = E2; E2 = tt;
    }
    int rr = s->bond[hi + 1];
    cplx tr = 0;
    for (int x = 0; x < rr; x++) tr += E[(size_t)x * rr + x];
    *out = tr;
    free(E); free(E2); free(X); free(Y);
    return QM_OK;
}

int qm_schmidt(qm_state *s, int cut, double *out, int cap)
{
    if (!s || !out || cut < 1 || cut >= s->n || cap < 1) return QM_ERR_ARG;
    int rc = move_center(s, cut - 1);
    if (rc) return rc;
    int l = s->bond[cut - 1], r = s->bond[cut], p = 2 * l, q = r, mn = p < q ? p : q;
    double *S = ws(WS_S, (size_t)mn * sizeof(double));
    if (!S) return QM_ERR_ALLOC;
    if ((rc = svd('N', p, q, s->T[cut - 1], S, NULL, NULL))) return rc;
    int w = mn < cap ? mn : cap;
    memcpy(out, S, (size_t)w * sizeof(double));
    return w;
}


static inline uint64_t splitmix(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int qm_sample(qm_state *s, int64_t shots, uint64_t seed, uint8_t *out)
{
    if (!s || shots < 0 || (shots && !out)) return QM_ERR_ARG;
    int rc = move_center(s, 0);
    if (rc) return rc;
    const int mb = bond_max(s), n = s->n;
    int bad = 0;
#ifdef _OPENMP
    int nt = qm_max_threads();
#pragma omp parallel num_threads(nt)
#endif
    {
        cplx *v = malloc((size_t)mb * sizeof(cplx)), *w0 = malloc((size_t)mb * sizeof(cplx)), *w1 = malloc((size_t)mb * sizeof(cplx));
        int ok = v && w0 && w1;
        if (!ok) {
#pragma omp atomic write
            bad = 1;
        }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t k = 0; k < shots; k++) {
            if (!ok) continue;
            uint64_t st = seed ^ ((uint64_t)(k + 1) * 0xD1B54A32D192ED03ULL);
            (void)splitmix(&st);
            int l = 1;
            v[0] = 1.0;
            uint8_t *row = out + (size_t)k * n;
            for (int i = 0; i < n; i++) {
                int r = s->bond[i + 1];
                const cplx *A = s->T[i];
                for (int b = 0; b < r; b++) { w0[b] = 0; w1[b] = 0; }
                for (int a = 0; a < l; a++) {
                    const cplx *r0 = A + (size_t)(a * 2) * r, *r1 = r0 + r;
                    cplx va = v[a];
                    for (int b = 0; b < r; b++) { w0[b] += va * r0[b]; w1[b] += va * r1[b]; }
                }
                double p0 = 0, p1 = 0;
                for (int b = 0; b < r; b++) {
                    p0 += creal(w0[b]) * creal(w0[b]) + cimag(w0[b]) * cimag(w0[b]);
                    p1 += creal(w1[b]) * creal(w1[b]) + cimag(w1[b]) * cimag(w1[b]);
                }
                double u = (double)(splitmix(&st) >> 11) * (1.0 / 9007199254740992.0);
                int bit = (u * (p0 + p1) < p0) ? 0 : 1;
                double pn = bit ? p1 : p0;
                const cplx *wn = bit ? w1 : w0;
                double inv = pn > 0 ? 1.0 / sqrt(pn) : 0.0;
                for (int b = 0; b < r; b++) v[b] = wn[b] * inv;
                l = r;
                row[i] = (uint8_t)bit;
            }
        }
        free(v); free(w0); free(w1);
    }
    return bad ? QM_ERR_ALLOC : QM_OK;
}


int qm_statevector(const qm_state *s, cplx *out)
{
    if (!s || !out || s->n > QM_MAX_STATEVECTOR_QUBITS) return QM_ERR_ARG;
    const size_t cap = (size_t)1 << s->n, mb = (size_t)bond_max(s);
    cplx *a = malloc(cap * mb * sizeof(cplx)), *b = malloc(cap * mb * sizeof(cplx));
    if (!a || !b) { free(a); free(b); return QM_ERR_ALLOC; }
    a[0] = 1.0;
    size_t rows = 1;
    for (int i = 0; i < s->n; i++) {
        int l = s->bond[i], r = s->bond[i + 1];
        mm((int)rows, 2 * r, l, a, s->T[i], b);
        cplx *t = a; a = b; b = t;
        rows *= 2;
    }
    memcpy(out, a, cap * sizeof(cplx));
    free(a); free(b);
    return QM_OK;
}


int qm_fidelity_matrix(int na, qm_state *const *A, int nb, qm_state *const *B, int sym, double *out)
{
    if (na < 0 || nb < 0 || (na && (!A || !out)) || (nb && !B) || (sym && na != nb)) return QM_ERR_ARG;
    int bad = 0;
    qm_blas_enter();
#ifdef _OPENMP
    int nt = qm_max_threads();
#pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
#endif
    for (long x = 0; x < (long)na * nb; x++) {
        int i = (int)(x / nb), j = (int)(x % nb);
        if (sym && j < i) continue;
        cplx z = 0;
        if (overlap_impl(A[i], B[j], &z)) {
#pragma omp atomic write
            bad = 1;
            continue;
        }
        double f = creal(z) * creal(z) + cimag(z) * cimag(z);
        out[(size_t)i * nb + j] = f;
        if (sym) out[(size_t)j * nb + i] = f;
    }
    qm_blas_leave();
    return bad ? QM_ERR_ALLOC : QM_OK;
}

int qm_run_batch(int n, int N, int max_bond, double cutoff, int ngates, const int32_t *qa, const int32_t *qb, const cplx *mats,
                 long pool, qm_state **out)
{
    if (N < 0 || !out || (N && (!mats || pool < 0))) return QM_ERR_ARG;
    for (int i = 0; i < N; i++) out[i] = NULL;
    int bad = 0;
    qm_blas_enter();
#ifdef _OPENMP
    int nt = qm_max_threads();
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
    for (int i = 0; i < N; i++) {
        qm_state *s = qm_new(n, max_bond, cutoff);
        if (!s || qm_run(s, ngates, qa, qb, mats + (size_t)i * pool)) {
            qm_free(s);
#pragma omp atomic write
            bad = 1;
            continue;
        }
        out[i] = s;
    }
    qm_blas_leave();
    if (bad) {
        for (int i = 0; i < N; i++) { qm_free(out[i]); out[i] = NULL; }
        return QM_ERR_ARG;
    }
    return QM_OK;
}
