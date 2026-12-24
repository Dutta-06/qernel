#define QM_TESTING 1
#include "../../src/qernel/_native/qmps.c"
#include <stdio.h>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { g_checks++; if (!(cond)) { g_failed++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t g_rs = 0x1234567;
static double urand(void) { return (double)(splitmix(&g_rs) >> 11) * (1.0 / 9007199254740992.0); }
static double grand(void)
{
    double u = urand(), v = urand();
    if (u < 1e-300) u = 1e-300;
    return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v);
}

static void random_unitary(int d, cplx *U)
{
    cplx col[4][4];
    for (int c = 0; c < d; c++) {
        for (int r = 0; r < d; r++) col[c][r] = (grand() + I * grand()) * 0.7071067811865476;
        for (int pass = 0; pass < 2; pass++) {
            for (int p = 0; p < c; p++) {
                cplx dot = 0;
                for (int r = 0; r < d; r++) dot += conj(col[p][r]) * col[c][r];
                for (int r = 0; r < d; r++) col[c][r] -= dot * col[p][r];
            }
        }
        double nm = 0;
        for (int r = 0; r < d; r++) nm += creal(col[c][r] * conj(col[c][r]));
        nm = sqrt(nm);
        for (int r = 0; r < d; r++) col[c][r] /= nm;
    }
    for (int r = 0; r < d; r++) for (int c = 0; c < d; c++) U[r * d + c] = col[c][r];
}

static void d_gate1(cplx *psi, int n, int q, const cplx *U)
{
    size_t dim = (size_t)1 << n, bit = (size_t)1 << (n - 1 - q);
    for (size_t i = 0; i < dim; i++) if (!(i & bit)) {
        cplx a = psi[i], b = psi[i | bit];
        psi[i] = U[0] * a + U[1] * b;
        psi[i | bit] = U[2] * a + U[3] * b;
    }
}

static void d_gate2(cplx *psi, int n, int q1, int q2, const cplx *U)
{
    size_t dim = (size_t)1 << n, b1 = (size_t)1 << (n - 1 - q1), b2 = (size_t)1 << (n - 1 - q2);
    for (size_t i = 0; i < dim; i++) if (!(i & b1) && !(i & b2)) {
        size_t ix[4] = {i, i | b2, i | b1, i | b1 | b2};
        cplx v[4];
        for (int k = 0; k < 4; k++) v[k] = psi[ix[k]];
        for (int r = 0; r < 4; r++) { cplx a = 0; for (int c = 0; c < 4; c++) a += U[r * 4 + c] * v[c]; psi[ix[r]] = a; }
    }
}

typedef struct { int n, ng; int32_t *qa, *qb; cplx *mats; } circuit;

static circuit make_circuit(int n, int gates, double p_two)
{
    circuit c = {n, gates, malloc(gates * sizeof(int32_t)), malloc(gates * sizeof(int32_t)), malloc((size_t)gates * 16 * sizeof(cplx))};
    size_t off = 0;
    for (int g = 0; g < gates; g++) {
        if (n > 1 && urand() < p_two) {
            int a = (int)(urand() * n), b;
            do b = (int)(urand() * n); while (b == a);
            c.qa[g] = a; c.qb[g] = b; random_unitary(4, c.mats + off); off += 16;
        } else {
            c.qa[g] = (int)(urand() * n); c.qb[g] = -1; random_unitary(2, c.mats + off); off += 4;
        }
    }
    return c;
}

static void free_circuit(circuit *c) { free(c->qa); free(c->qb); free(c->mats); }

static cplx *dense_run(const circuit *c)
{
    size_t dim = (size_t)1 << c->n;
    cplx *psi = calloc(dim, sizeof(cplx));
    psi[0] = 1.0;
    size_t off = 0;
    for (int g = 0; g < c->ng; g++) {
        if (c->qb[g] < 0) { d_gate1(psi, c->n, c->qa[g], c->mats + off); off += 4; }
        else { d_gate2(psi, c->n, c->qa[g], c->qb[g], c->mats + off); off += 16; }
    }
    return psi;
}

static double maxdiff(const cplx *a, const cplx *b, size_t len)
{
    double m = 0;
    for (size_t i = 0; i < len; i++) { double d = cabs(a[i] - b[i]); if (d > m) m = d; }
    return m;
}

static cplx vdot(const cplx *a, const cplx *b, size_t len) { cplx s = 0; for (size_t i = 0; i < len; i++) s += conj(a[i]) * b[i]; return s; }

static double fid_lower_bound(const qm_info *in)
{
    double d = in->err_dist;
    return d <= 1.4142135623730951 ? pow(1.0 - 0.5 * d * d, 2) : 0.0;
}

#define EXACT_BOND 4096
#define EXACT_CUTOFF 1e-28

static void test_random_circuits(void)
{
    static const int ns[] = {1, 2, 3, 5, 8, 10, 11};
    for (size_t k = 0; k < sizeof ns / sizeof *ns; k++) {
        int n = ns[k];
        circuit c = make_circuit(n, 12 * n + 6, 0.6);
        cplx *ref = dense_run(&c), *out = malloc(((size_t)1 << n) * sizeof(cplx));
        qm_state *s = qm_new(n, EXACT_BOND, EXACT_CUTOFF);
        CHECK(s && qm_run(s, c.ng, c.qa, c.qb, c.mats) == 0, "run n=%d", n);
        CHECK(qm_statevector(s, out) == 0, "statevector n=%d", n);
        CHECK(maxdiff(out, ref, (size_t)1 << n) < 1e-12, "n=%d: statevector differs by %g", n, maxdiff(out, ref, (size_t)1 << n));
        cplx nrm;
        CHECK(qm_overlap(s, s, &nrm) == 0 && fabs(creal(nrm) - 1.0) < 1e-12 && fabs(cimag(nrm)) < 1e-12, "n=%d: norm", n);
        for (int t = 0; t < 8; t++) {
            size_t idx = (size_t)(urand() * (double)((size_t)1 << n));
            uint8_t bits[16];
            for (int i = 0; i < n; i++) bits[i] = (uint8_t)((idx >> (n - 1 - i)) & 1);
            cplx a;
            CHECK(qm_amplitude(s, bits, &a) == 0 && cabs(a - ref[idx]) < 1e-12, "n=%d: amplitude %zu", n, idx);
        }
        qm_info info = {0};
        qm_info_get(s, &info, NULL);
        CHECK(info.eps_sum < 1e-20 && info.n_gate1 + info.n_gate2 > 0, "n=%d: no truncation expected, eps_sum=%g", n, info.eps_sum);
        qm_free(s); free(out); free(ref); free_circuit(&c);
    }
}

static void test_expectations_and_overlap(void)
{
    int n = 8;
    circuit c = make_circuit(n, 90, 0.6), c2 = make_circuit(n, 90, 0.6);
    cplx *ref = dense_run(&c), *ref2 = dense_run(&c2);
    qm_state *s = qm_new(n, EXACT_BOND, EXACT_CUTOFF), *s2 = qm_new(n, EXACT_BOND, EXACT_CUTOFF);
    qm_run(s, c.ng, c.qa, c.qb, c.mats); qm_run(s2, c2.ng, c2.qa, c2.qb, c2.mats);
    for (int trial = 0; trial < 20; trial++) {
        int k = 1 + (int)(urand() * 4);
        int32_t sites[4]; cplx ops[16];
        int chosen = 0;
        for (int q = 0; q < n && chosen < k; q++) if (urand() < (double)(k - chosen) / (n - q)) sites[chosen++] = q;
        for (int t = 0; t < k; t++) for (int e = 0; e < 4; e++) ops[4 * t + e] = grand() + I * grand();
        cplx *tmp = malloc(((size_t)1 << n) * sizeof(cplx));
        memcpy(tmp, ref, ((size_t)1 << n) * sizeof(cplx));
        for (int t = 0; t < k; t++) d_gate1(tmp, n, sites[t], ops + 4 * t);
        cplx want = vdot(ref, tmp, (size_t)1 << n), got;
        CHECK(qm_expect(s, k, sites, ops, &got) == 0 && cabs(got - want) < 1e-11, "expect trial %d: %g%+gi vs %g%+gi", trial, creal(got), cimag(got), creal(want), cimag(want));
        free(tmp);
    }
    cplx ov, want = vdot(ref, ref2, (size_t)1 << n);
    CHECK(qm_overlap(s, s2, &ov) == 0 && cabs(ov - want) < 1e-12, "overlap");
    cplx back;
    CHECK(qm_overlap(s2, s, &back) == 0 && cabs(back - conj(want)) < 1e-12, "overlap is conjugate-symmetric");
    qm_state *cl = qm_clone(s);
    cplx x[4] = {0, 1, 1, 0};
    cplx *c0 = malloc(((size_t)1 << n) * sizeof(cplx));
    qm_statevector(cl, c0);
    CHECK(maxdiff(c0, ref, (size_t)1 << n) < 1e-12, "a clone is equal to its original before anything is done to it");
    free(c0);
    qm_gate1(cl, 3, x);
    cplx *o1 = malloc(((size_t)1 << n) * sizeof(cplx)), *o2 = malloc(((size_t)1 << n) * sizeof(cplx));
    qm_statevector(s, o1); qm_statevector(cl, o2);
    CHECK(maxdiff(o1, ref, (size_t)1 << n) < 1e-12 && maxdiff(o2, ref, (size_t)1 << n) > 1e-3, "a clone is independent of its original");
    qm_free(cl); free(o1); free(o2);
    qm_free(s); qm_free(s2); free(ref); free(ref2); free_circuit(&c); free_circuit(&c2);
}

static void test_gauge_moves(void)
{
    static const int patterns[][5] = {{1, 2, 3, 2, 1}, {1, 4, 6, 3, 1}, {1, 2, 8, 2, 1}, {1, 5, 3, 6, 1}, {1, 3, 3, 3, 1}, {1, 7, 2, 7, 1}};
    for (size_t pi = 0; pi < sizeof patterns / sizeof *patterns; pi++) {
        for (int dir = 0; dir < 2; dir++) {
            for (int j = dir ? 1 : 0; j <= (dir ? 3 : 2); j++) {
                qm_state *s = qm_new(4, 64, 0.0);
                for (int i = 0; i < 4; i++) {
                    free(s->T[i]);
                    s->bond[i] = patterns[pi][i]; s->bond[i + 1] = patterns[pi][i + 1];
                }
                for (int i = 0; i < 4; i++) {
                    size_t len = (size_t)s->bond[i] * 2 * s->bond[i + 1];
                    s->T[i] = malloc(len * sizeof(cplx));
                    for (size_t x = 0; x < len; x++) s->T[i][x] = grand() + I * grand();
                }
                s->center = j;
                cplx before[16], after[16];
                qm_statevector(s, before);
                int rc = dir ? move_left(s, j) : move_right(s, j);
                qm_statevector(s, after);
                CHECK(rc == 0 && maxdiff(before, after, 16) < 1e-11, "pattern %zu: move_%s(%d) changed the state by %g", pi, dir ? "left" : "right", j, maxdiff(before, after, 16));
                int site = dir ? j : j, l = s->bond[site], r = s->bond[site + 1];
                double worst = 0;
                if (!dir) {
                    for (int c1 = 0; c1 < r; c1++) for (int c2 = 0; c2 < r; c2++) {
                        cplx dot = 0;
                        for (int i = 0; i < 2 * l; i++) dot += conj(s->T[site][(size_t)i * r + c1]) * s->T[site][(size_t)i * r + c2];
                        worst = fmax(worst, cabs(dot - (c1 == c2)));
                    }
                } else {
                    for (int c1 = 0; c1 < l; c1++) for (int c2 = 0; c2 < l; c2++) {
                        cplx dot = 0;
                        for (int y = 0; y < 2 * r; y++) dot += s->T[site][(size_t)c1 * 2 * r + y] * conj(s->T[site][(size_t)c2 * 2 * r + y]);
                        worst = fmax(worst, cabs(dot - (c1 == c2)));
                    }
                }
                CHECK(worst < 1e-12, "pattern %zu: the moved site %d is not an isometry (%g)", pi, site, worst);
                CHECK(s->center == (dir ? j - 1 : j + 1), "centre bookkeeping");
                qm_free(s);
            }
        }
    }
}

static void test_sampling(void)
{
    int n = 4;
    long shots = 120000;
    circuit c = make_circuit(n, 40, 0.7);
    cplx *ref = dense_run(&c);
    qm_state *s = qm_new(n, EXACT_BOND, EXACT_CUTOFF);
    qm_run(s, c.ng, c.qa, c.qb, c.mats);
    uint8_t *bits = malloc((size_t)shots * n), *bits2 = malloc((size_t)shots * n);
    CHECK(qm_sample(s, shots, 77, bits) == 0, "sample");
    double count[16] = {0}, chi2 = 0;
    for (long k = 0; k < shots; k++) { int idx = 0; for (int i = 0; i < n; i++) idx = 2 * idx + bits[k * n + i]; count[idx] += 1; }
    int df = 0;
    for (int i = 0; i < 16; i++) {
        double e = shots * creal(ref[i] * conj(ref[i]));
        if (e >= 10) { chi2 += (count[i] - e) * (count[i] - e) / e; df++; }
    }
    CHECK(chi2 < df + 6 * sqrt(2.0 * df), "sampling chi-squared %.1f with %d cells", chi2, df);
    qm_set_threads(1);
    qm_sample(s, shots, 77, bits);
    qm_set_threads(4);
    qm_sample(s, shots, 77, bits2);
    qm_set_threads(0);
    CHECK(memcmp(bits, bits2, (size_t)shots * n) == 0, "samples are the same with 1 and 4 threads");
    qm_sample(s, shots, 78, bits2);
    CHECK(memcmp(bits, bits2, (size_t)shots * n) != 0, "another seed gives other samples");
    CHECK(qm_sample(s, 0, 1, bits) == 0, "zero shots");
    free(bits); free(bits2); qm_free(s); free(ref); free_circuit(&c);
}

static void test_truncation(void)
{
    int n = 10;
    static const int caps[] = {4, 8, 16};
    for (size_t k = 0; k < sizeof caps / sizeof *caps; k++) {
        circuit c = make_circuit(n, 220, 0.8);
        cplx *ref = dense_run(&c), *out = malloc(((size_t)1 << n) * sizeof(cplx));
        qm_state *s = qm_new(n, caps[k], 1e-20);
        CHECK(qm_run(s, c.ng, c.qa, c.qb, c.mats) == 0, "truncated run");
        qm_statevector(s, out);
        double f = pow(cabs(vdot(ref, out, (size_t)1 << n)), 2);
        qm_info info = {0}; int32_t bonds[11] = {0};
        qm_info_get(s, &info, bonds);
        int mb = 0;
        for (int i = 0; i <= n; i++) if (bonds[i] > mb) mb = bonds[i];
        cplx nrm;
        qm_overlap(s, s, &nrm);
        CHECK(mb <= caps[k], "bond %d exceeds the cap %d", mb, caps[k]);
        CHECK(fabs(creal(nrm) - 1.0) < 1e-10, "truncated state is normalised (%g)", creal(nrm));
        CHECK(info.n_trunc > 0 && info.eps_sum > 0, "something was truncated at cap %d", caps[k]);
        CHECK(fid_lower_bound(&info) <= f + 1e-12, "bound %g exceeds the true fidelity %g (cap %d)", fid_lower_bound(&info), f, caps[k]);
        CHECK(f <= 1.0 + 1e-12 && info.fid_est > 0 && info.fid_est < 1, "fidelity %g, estimate %g", f, info.fid_est);
        CHECK(info.fid_est >= 1.0 - info.eps_sum - 1e-12 && info.fid_est <= exp(-info.eps_sum) + 1e-12, "the estimate prod(1-eps) lies between 1-sum(eps) and exp(-sum(eps)): %g, sum %g", info.fid_est, info.eps_sum);
        qm_free(s); free(out); free(ref); free_circuit(&c);
    }
}

static void test_beyond_a_state_vector(void)
{
    int n = 200;
    cplx Hm[4] = {0.7071067811865476, 0.7071067811865476, 0.7071067811865476, -0.7071067811865476};
    cplx CX[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0}, CZ[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1};
    cplx Xm[4] = {0, 1, 1, 0}, Zm[4] = {1, 0, 0, -1};
    qm_state *g = qm_new(n, 8, 1e-20);
    qm_gate1(g, 0, Hm);
    for (int q = 0; q + 1 < n; q++) qm_gate2(g, q, q + 1, CX);
    qm_info info = {0}; int32_t bonds[201];
    qm_info_get(g, &info, bonds);
    CHECK(info.bond_max == 2 && info.n_trunc == 0, "GHZ-200 has bond 2 (%d)", info.bond_max);
    uint8_t zeros[200] = {0}, ones[200], mixed[200] = {0};
    memset(ones, 1, sizeof ones); memset(mixed + 100, 1, 100);
    cplx a0, a1, am;
    qm_amplitude(g, zeros, &a0); qm_amplitude(g, ones, &a1); qm_amplitude(g, mixed, &am);
    CHECK(cabs(a0 - 0.7071067811865476) < 1e-13 && cabs(a1 - 0.7071067811865476) < 1e-13 && cabs(am) < 1e-13, "GHZ amplitudes");
    double sv[8];
    int w = qm_schmidt(g, 100, sv, 8);
    CHECK(w >= 2 && fabs(sv[0] - 0.7071067811865476) < 1e-12 && fabs(sv[1] - 0.7071067811865476) < 1e-12, "GHZ Schmidt values");
    uint8_t *bits = malloc(400 * 200);
    qm_sample(g, 400, 5, bits);
    int bad = 0;
    for (int k = 0; k < 400; k++) for (int i = 1; i < n; i++) if (bits[k * 200 + i] != bits[k * 200]) bad++;
    CHECK(bad == 0, "GHZ samples are all-equal rows (%d violations)", bad);
    free(bits);
    int32_t sites[2] = {0, 199};
    cplx zz[8] = {1, 0, 0, -1, 1, 0, 0, -1}, e;
    CHECK(qm_expect(g, 2, sites, zz, &e) == 0 && cabs(e - 1.0) < 1e-12, "<Z0 Z199> = 1");
    qm_free(g);
    qm_state *cl = qm_new(n, 8, 1e-20);
    for (int q = 0; q < n; q++) qm_gate1(cl, q, Hm);
    for (int q = 0; q + 1 < n; q++) qm_gate2(cl, q, q + 1, CZ);
    qm_info_get(cl, &info, bonds);
    CHECK(info.bond_max == 2, "cluster state bond %d", info.bond_max);
    for (int i = 1; i < n - 1; i += 37) {
        int32_t st[3] = {i - 1, i, i + 1};
        cplx ops[12] = {1, 0, 0, -1, 0, 1, 1, 0, 1, 0, 0, -1};
        CHECK(qm_expect(cl, 3, st, ops, &e) == 0 && cabs(e - 1.0) < 1e-12, "stabiliser at %d", i);
    }
    (void)Xm; (void)Zm;
    qm_free(cl);
}

static void test_batches(void)
{
    int n = 6, count = 5;
    enum { NG = 20 };
    int32_t qa[NG], qb[NG];
    long pool = 0;
    for (int g = 0; g < NG; g++) { qa[g] = g % n; qb[g] = (g % 3 == 0) ? (g + 2) % n : -1; if (qb[g] == qa[g]) qb[g] = -1; pool += qb[g] < 0 ? 4 : 16; }
    cplx *mats = malloc((size_t)count * pool * sizeof(cplx));
    for (int i = 0; i < count; i++) {
        size_t off = (size_t)i * pool;
        for (int g = 0; g < NG; g++) { if (qb[g] < 0) { random_unitary(2, mats + off); off += 4; } else { random_unitary(4, mats + off); off += 16; } }
    }
    qm_state *batch[5], *single[5];
    qm_set_threads(4);
    CHECK(qm_run_batch(n, count, 64, 1e-20, NG, qa, qb, mats, pool, batch) == 0, "run_batch");
    qm_set_threads(0);
    cplx v1[64], v2[64];
    for (int i = 0; i < count; i++) {
        single[i] = qm_new(n, 64, 1e-20);
        qm_run(single[i], NG, qa, qb, mats + (size_t)i * pool);
        qm_statevector(batch[i], v1); qm_statevector(single[i], v2);
        CHECK(memcmp(v1, v2, sizeof v1) == 0, "batch state %d equals the single run", i);
    }
    double gram[25], gram4[25], full[25], cross[25];
    CHECK(qm_fidelity_matrix(count, batch, count, batch, 1, gram) == 0, "gram");
    qm_set_threads(1);
    qm_fidelity_matrix(count, batch, count, batch, 1, gram4);
    qm_set_threads(0);
    qm_fidelity_matrix(count, batch, count, batch, 0, full);
    CHECK(memcmp(gram, gram4, sizeof gram) == 0, "the symmetric matrix is the same bits with 1 thread and with all");
    for (int i = 0; i < count; i++) {
        CHECK(fabs(gram[i * count + i] - 1.0) < 1e-12, "unit diagonal");
        for (int j = 0; j < count; j++) {
            qm_statevector(batch[i], v1); qm_statevector(batch[j], v2);
            double want = pow(cabs(vdot(v1, v2, 64)), 2);
            CHECK(fabs(gram[i * count + j] - want) < 1e-12 && gram[i * count + j] == gram[j * count + i], "gram[%d][%d]", i, j);
            CHECK(fabs(full[i * count + j] - gram[i * count + j]) < 1e-14, "the full matrix agrees with the symmetric one");
        }
    }
    CHECK(qm_fidelity_matrix(count, batch, count, single, 0, cross) == 0 && fabs(cross[1] - gram[1]) < 1e-13, "cross matrix");
    for (int i = 0; i < count; i++) { qm_free(batch[i]); qm_free(single[i]); }
    free(mats);
}

typedef struct { const circuit *c; cplx *out; int rc; } thread_job;

static void *thread_main(void *arg)
{
    thread_job *j = arg;
    qm_state *s = qm_new(j->c->n, EXACT_BOND, EXACT_CUTOFF);
    j->rc = s && qm_run(s, j->c->ng, j->c->qa, j->c->qb, j->c->mats) == 0 ? qm_statevector(s, j->out) : -1;
    if (s) qm_free(s);
    return NULL;
}

static void test_threads_come_and_go(void)
{
    enum { N = 10, T = 4, ROUNDS = 5 };
    circuit c = make_circuit(N, 14 * N, 0.8);
    cplx *ref = dense_run(&c), *out[T];
    for (int t = 0; t < T; t++) out[t] = malloc(((size_t)1 << N) * sizeof(cplx));
    for (int round = 0; round < ROUNDS; round++) {
        pthread_t th[T];
        thread_job job[T];
        for (int t = 0; t < T; t++) {
            job[t] = (thread_job){&c, out[t], -1};
            CHECK(pthread_create(&th[t], NULL, thread_main, &job[t]) == 0, "round %d: thread %d did not start", round, t);
        }
        for (int t = 0; t < T; t++) {
            pthread_join(th[t], NULL);
            CHECK(job[t].rc == 0, "round %d thread %d: the run failed (%d)", round, t, job[t].rc);
            CHECK(maxdiff(out[t], ref, (size_t)1 << N) < 1e-12, "round %d thread %d: differs from the dense run by %g", round, t, maxdiff(out[t], ref, (size_t)1 << N));
        }
    }
    thread_job here = {&c, out[0], -1};
    thread_main(&here);
    qm_release_scratch();
    CHECK(here.rc == 0 && maxdiff(out[0], ref, (size_t)1 << N) < 1e-12, "the calling thread's run");
    thread_main(&here);
    CHECK(here.rc == 0 && maxdiff(out[0], ref, (size_t)1 << N) < 1e-12, "a run after qm_release_scratch");
    qm_release_scratch();
    for (int t = 0; t < T; t++) free(out[t]);
    free(ref); free_circuit(&c);
}

static void test_svd_fallback(void)
{
    static const int ns[] = {2, 5, 9};
    for (size_t k = 0; k < sizeof ns / sizeof *ns; k++) {
        int n = ns[k];
        circuit c = make_circuit(n, 14 * n, 0.7);
        cplx *ref = dense_run(&c), *out = malloc(((size_t)1 << n) * sizeof(cplx));
        qm_state *s = qm_new(n, EXACT_BOND, EXACT_CUTOFF);
        qm_test_force_svd_fallback = 1;
        CHECK(s && qm_run(s, c.ng, c.qa, c.qb, c.mats) == 0, "n=%d: the run with the fallback driver", n);
        CHECK(qm_statevector(s, out) == 0 && maxdiff(out, ref, (size_t)1 << n) < 1e-11, "n=%d: fallback state differs by %g", n, maxdiff(out, ref, (size_t)1 << n));
        double sv[64], sv0[64];
        int w = n > 1 ? qm_schmidt(s, n / 2 > 0 ? n / 2 : 1, sv, 64) : 0;
        qm_test_force_svd_fallback = 0;
        int w0 = n > 1 ? qm_schmidt(s, n / 2 > 0 ? n / 2 : 1, sv0, 64) : 0;
        CHECK(w == w0 && (n < 2 || w > 0), "n=%d: Schmidt widths %d and %d", n, w, w0);
        for (int i = 0; i < w && i < w0; i++) CHECK(fabs(sv[i] - sv0[i]) < 1e-10, "n=%d: Schmidt value %d: %g against %g", n, i, sv[i], sv0[i]);
        qm_free(s); free(out); free(ref); free_circuit(&c);
    }
    circuit c = make_circuit(4, 20, 1.0);
    qm_state *s = qm_new(4, EXACT_BOND, EXACT_CUTOFF);
    qm_test_force_svd_fallback = 2;
    CHECK(qm_run(s, c.ng, c.qa, c.qb, c.mats) == QM_ERR_LAPACK, "a LAPACK argument error must be returned");
    qm_test_force_svd_fallback = 0;
    qm_free(s); free_circuit(&c);
}

static void test_arguments(void)
{
    cplx Hm[4] = {0.7071067811865476, 0.7071067811865476, 0.7071067811865476, -0.7071067811865476}, e;
    cplx CX[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0};
    CHECK(qm_new(0, 4, 1e-20) == NULL && qm_new(4, 0, 1e-20) == NULL && qm_new(4, 4, -1.0) == NULL && qm_new(4, 4, 1.0) == NULL, "bad new");
    qm_state *s = qm_new(4, 8, 1e-20);
    CHECK(qm_gate1(s, 4, Hm) == QM_ERR_ARG && qm_gate1(s, -1, Hm) == QM_ERR_ARG && qm_gate1(NULL, 0, Hm) == QM_ERR_ARG && qm_gate1(s, 0, NULL) == QM_ERR_ARG, "gate1 args");
    CHECK(qm_gate2(s, 1, 1, CX) == QM_ERR_ARG && qm_gate2(s, 0, 4, CX) == QM_ERR_ARG && qm_gate2(s, -1, 2, CX) == QM_ERR_ARG, "gate2 args");
    int32_t bad_sites[2] = {2, 2}, ok_sites[1] = {1};
    cplx ops[8] = {1, 0, 0, 1, 1, 0, 0, 1};
    CHECK(qm_expect(s, 2, bad_sites, ops, &e) == QM_ERR_ARG && qm_expect(s, 0, ok_sites, ops, &e) == QM_ERR_ARG, "expect args");
    double sv[4];
    CHECK(qm_schmidt(s, 0, sv, 4) == QM_ERR_ARG && qm_schmidt(s, 4, sv, 4) == QM_ERR_ARG && qm_schmidt(s, 2, sv, 0) == QM_ERR_ARG, "schmidt args");
    CHECK(qm_sample(s, -1, 0, NULL) == QM_ERR_ARG && qm_sample(s, 5, 0, NULL) == QM_ERR_ARG, "sample args");
    qm_state *t = qm_new(5, 8, 1e-20);
    CHECK(qm_overlap(s, t, &e) == QM_ERR_ARG, "overlap needs equal sizes");
    CHECK(qm_run(s, 3, NULL, NULL, NULL) == QM_ERR_ARG && qm_run(s, 0, NULL, NULL, NULL) == QM_OK, "run args");
    qm_info in;
    CHECK(qm_info_get(s, &in, NULL) == QM_OK && qm_info_get(NULL, &in, NULL) == QM_ERR_ARG, "info args");
    qm_free(t); qm_free(s); qm_free(NULL);
    qm_state *big = qm_new(30, 4, 1e-20);
    CHECK(qm_statevector(big, &e) == QM_ERR_ARG, "a 30-qubit state vector is refused");
    qm_free(big);
}

int main(void)
{
    printf("qmps version %d\n", qm_version());
    test_random_circuits();
    test_expectations_and_overlap();
    test_gauge_moves();
    test_sampling();
    test_truncation();
    test_beyond_a_state_vector();
    test_batches();
    test_threads_come_and_go();
    test_svd_fallback();
    test_arguments();
    printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed != 0;
}
