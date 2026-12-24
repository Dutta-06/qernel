#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "../include/qernel.h"
#include "../include/qernel_rt.h"

static int g_checks = 0, g_fails = 0;
#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        g_checks++;                                                         \
        if (!(cond)) {                                                      \
            g_fails++;                                                      \
            printf("  FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond);        \
            printf(__VA_ARGS__);                                            \
            printf("\n");                                                   \
        }                                                                   \
    } while (0)

static char g_dir[256], g_sock[300];
static pid_t g_srv = -1;

static double gauss(qn_rng *r)
{
    const double u = qn_rng_uniform(r) + 1e-300, v = qn_rng_uniform(r);
    return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v);
}

static void *make_matrix(int64_t m, int64_t n, int64_t lda, qn_dtype dt, int rank, uint64_t seed, size_t *bytes)
{
    qn_rng r;
    qn_rng_seed(&r, seed);
    double *w = malloc((size_t)rank * (size_t)n * sizeof(double));
    for (int64_t i = 0; i < (int64_t)rank * n; i++) w[i] = gauss(&r);
    const size_t es = dt == QN_F32 ? 4 : 8;
    *bytes = (size_t)(m * lda) * es;
    char *buf = malloc(*bytes);
    for (int64_t i = 0; i < m; i++) {
        double u[8];
        for (int k = 0; k < rank; k++) u[k] = gauss(&r);
        for (int64_t j = 0; j < lda; j++) {
            double v = 1e30;
            if (j < n) {
                v = 0.02 * gauss(&r);
                for (int k = 0; k < rank; k++) v += u[k] * w[(int64_t)k * n + j];
            }
            if (dt == QN_F32) ((float *)buf)[i * lda + j] = (float)v;
            else ((double *)buf)[i * lda + j] = v;
        }
    }
    free(w);
    return buf;
}

static void write_file(const char *name, const void *p, size_t bytes, char *path_out)
{
    snprintf(path_out, 400, "%s/%s", g_dir, name);
    FILE *f = fopen(path_out, "wb");
    if (!f || fwrite(p, 1, bytes, f) != bytes) {
        perror("write_file");
        exit(2);
    }
    fclose(f);
}

static void start_server(const char *exe)
{
    int pipefd[2];
    if (pipe(pipefd) != 0) exit(2);
    g_srv = fork();
    if (g_srv == 0) {
        dup2(pipefd[1], 1);
        close(pipefd[0]);
        close(pipefd[1]);
        execl(exe, exe, "--socket", g_sock, "--threads", "2", "--quiet", (char *)NULL);
        _exit(127);
    }
    close(pipefd[1]);
    char line[600];
    ssize_t n = read(pipefd[0], line, sizeof line - 1);
    close(pipefd[0]);
    if (n <= 0 || strncmp(line, "listening", 9) != 0) {
        fprintf(stderr, "the server did not start (%s)\n", exe);
        exit(2);
    }
}

static int same_check(const qn_check *a, const qr_query_rep *b)
{
    return a->spread == b->spread && a->spread_se == b->spread_se && a->rel_residual == b->rel_residual && a->excess == b->excess &&
           a->excess_se == b->excess_se && (a->loss_sd == b->loss_sd || (isnan(a->loss_sd) && isnan(b->loss_sd))) && a->shrink == b->shrink &&
           a->splits == b->splits && a->val_draws == b->val_draws && a->route == b->route;
}

static void test_matrix(qr_conn *c, const char *tag, int64_t m, int64_t n, int64_t lda, qn_dtype dt, int64_t k, int64_t rows, int64_t block_arg)
{
    size_t bytes;
    void *a = make_matrix(m, n, lda, dt, 4, 11, &bytes);
    char pa[400], pb[400];
    write_file(tag, a, bytes, pa);
    qn_rng rb;
    qn_rng_seed(&rb, 5);
    double *b = malloc((size_t)m * sizeof(double));
    for (int64_t i = 0; i < m; i++) b[i] = gauss(&rb);
    char bname[64];
    snprintf(bname, sizeof bname, "%s.b", tag);
    write_file(bname, b, (size_t)m * sizeof(double), pb);

    qr_map_req mq = {QR_MAP_MATRIX, dt == QN_F32 ? 0u : 1u, m, n, lda, 0, 0, 0};
    qr_map_rep mr;
    int rc = qr_map(c, &mq, NULL, pa, -1, &mr);
    CHECK(rc == QR_OK, "%s map: %s", tag, qr_errmsg(c));
    CHECK(mr.m == m && mr.n == n && mr.lda == lda && mr.from_file == 1 && mr.bytes == (uint64_t)(((m - 1) * lda + n) * (dt == QN_F32 ? 4 : 8)),
          "%s map reply: %llu bytes", tag, (unsigned long long)mr.bytes);
    qr_map_req bq = {QR_MAP_BUFFER, 1, m, 1, 1, 0, 0, 0};
    qr_map_rep br;
    rc = qr_map(c, &bq, NULL, pb, -1, &br);
    CHECK(rc == QR_OK, "%s map target: %s", tag, qr_errmsg(c));

    qr_sampler_req sq = {mr.id, block_arg, 0, 0, 0};
    qr_sampler_rep sr;
    rc = qr_sampler_new(c, &sq, NULL, &sr);
    CHECK(rc == QR_OK, "%s sampler: %s", tag, qr_errmsg(c));

    qn_matrix mat = {a, m, n, lda, dt};
    qn_sampler *s = NULL;
    CHECK(qn_sampler_new(&mat, &s) == QN_OK, "direct sampler");
    CHECK(sr.fro_sq == qn_sampler_fro_sq(s), "%s fro_sq %.17g vs %.17g", tag, sr.fro_sq, qn_sampler_fro_sq(s));
    CHECK(sr.m == m && sr.n == n, "%s sampler shape", tag);
    const int64_t want_block = block_arg < 0 ? qn_io_block_rows(&mat) : (block_arg <= 1 ? 1 : block_arg);
    CHECK(sr.block_rows == want_block && sr.min_draws == 64, "%s block %lld vs %lld", tag, (long long)sr.block_rows, (long long)want_block);

    qr_query_req q;
    qr_query_req_default(&q);
    q.sampler_id = sr.id;
    q.buffer_id = br.id;
    q.k = k;
    q.rows = rows;
    q.seed = 7;
    q.qflags |= QR_Q_PROFILE;
    double *x = malloc((size_t)n * sizeof(double)), *x0 = malloc((size_t)n * sizeof(double));
    qr_query_rep rep;
    rc = qr_query(c, &q, x, (size_t)n, &rep);
    CHECK(rc == QR_OK, "%s query: %s", tag, qr_errmsg(c));

    qn_query_opts o;
    qn_query_opts_default(&o);
    o.allow_fused = 1;
    o.block_rows = sr.block_rows;
    o.min_draws = sr.min_draws;
    qn_rng r0;
    qn_rng_seed(&r0, 7);
    qn_check ck;
    CHECK(qn_query(s, b, k, rows, &o, &r0, x0, &ck) == QN_OK, "direct query");
    CHECK(rep.n == n && memcmp(x, x0, (size_t)n * sizeof(double)) == 0, "%s: the answer differs from the direct call", tag);
    CHECK(same_check(&ck, &rep), "%s: the check differs from the direct call", tag);
    CHECK(rep.trusted == qn_check_trusted(&ck, 0.01, 2.0, 0.03), "%s trusted", tag);
    CHECK(rep.rows_needed == qn_check_rows_needed(&ck, rows, 0.01, 2.0, 1.25, 0.03), "%s rows_needed", tag);
    CHECK(rep.exec_us > 0 && rep.stages[QN_STAGE_DRAW] > 0 && rep.stages[QN_STAGE_GRAM] > 0, "%s timings", tag);

    q.qflags = QR_Q_FUSED | QR_Q_STREAM;
    double *xa = malloc((size_t)n * sizeof(double)), *xb2 = malloc((size_t)n * sizeof(double));
    CHECK(qr_query(c, &q, xa, (size_t)n, &rep) == QR_OK, "stream 1");
    CHECK(qr_query(c, &q, xb2, (size_t)n, &rep) == QR_OK, "stream 2");
    CHECK(memcmp(xa, xb2, (size_t)n * sizeof(double)) != 0, "%s: two stream queries gave the same answer", tag);
    q.qflags = QR_Q_FUSED;
    CHECK(qr_query(c, &q, xa, (size_t)n, &rep) == QR_OK && memcmp(xa, x0, (size_t)n * sizeof(double)) == 0, "%s: a seed did not repeat", tag);

    qr_exact_req eq = {mr.id, br.id, k, 0.0};
    qr_exact_rep er;
    CHECK(qr_exact(c, &eq, xa, (size_t)n, &er) == QR_OK, "%s exact: %s", tag, qr_errmsg(c));
    CHECK(qn_solve_exact(&mat, b, k, 0.0, x0) == QN_OK && memcmp(xa, x0, (size_t)n * sizeof(double)) == 0, "%s: exact differs", tag);

    qn_sampler_free(s);
    CHECK(qr_free(c, sr.id) == QR_OK && qr_free(c, mr.id) == QR_OK && qr_free(c, br.id) == QR_OK, "%s free", tag);
    free(a);
    free(b);
    free(x);
    free(x0);
    free(xa);
    free(xb2);
}

static void test_errors(qr_conn *c)
{
    qr_lookup_rep lr;
    CHECK(qr_lookup(c, "nothing-here", &lr) == QR_E_NOTFOUND, "lookup of a missing name");
    CHECK(strstr(qr_errmsg(c), "no object") != NULL, "message: %s", qr_errmsg(c));
    CHECK(qr_lookup(c, "bad name!", &lr) == QR_E_ARG, "a name with a space is refused");
    CHECK(qr_free(c, 424242) == QR_E_NOTFOUND, "free of a missing id");

    qr_map_req mq = {QR_MAP_MATRIX, 0, 10, 4, 4, 0, 0, 0};
    qr_map_rep mr;
    CHECK(qr_map(c, &mq, NULL, "/nonexistent/file", -1, &mr) == QR_E_FILE, "a missing file");
    CHECK(qr_map(c, &mq, NULL, "/tmp", -1, &mr) == QR_E_FILE, "a directory is not mappable");
    CHECK(qr_map(c, &mq, NULL, NULL, -1, &mr) == QR_E_ARG, "neither path nor descriptor");
    qr_map_req bad = {QR_MAP_MATRIX, 7, 10, 4, 4, 0, 0, 0};
    CHECK(qr_map(c, &bad, NULL, "/etc/hostname", -1, &mr) == QR_E_ARG, "unknown dtype");
    bad = (qr_map_req){QR_MAP_MATRIX, 0, 10, 4, 3, 0, 0, 0};
    CHECK(qr_map(c, &bad, NULL, "/etc/hostname", -1, &mr) == QR_E_ARG, "lda < n");

    char p[400];
    double tiny[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    write_file("tiny.f64", tiny, sizeof tiny, p);
    qr_map_req big = {QR_MAP_MATRIX, 1, 100, 4, 4, 0, 0, 0};
    CHECK(qr_map(c, &big, NULL, p, -1, &mr) == QR_E_FILE, "a file shorter than the matrix");
    CHECK(strstr(qr_errmsg(c), "64 bytes") != NULL, "message names the size: %s", qr_errmsg(c));

    const int fd = memfd_create("t", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    CHECK(fd >= 0 && write(fd, tiny, sizeof tiny) == (ssize_t)sizeof tiny, "memfd");
    qr_map_req ok = {QR_MAP_MATRIX, 1, 2, 4, 4, 0, 0, 0};
    CHECK(qr_map(c, &ok, NULL, NULL, fd, &mr) == QR_E_FILE, "an unsealed memfd is refused");
    CHECK(strstr(qr_errmsg(c), "SEAL_SHRINK") != NULL, "message: %s", qr_errmsg(c));
    CHECK(fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE) == 0, "seal");
    CHECK(qr_map(c, &ok, NULL, NULL, fd, &mr) == QR_OK && mr.from_file == 0 && mr.m == 2, "a sealed memfd maps: %s", qr_errmsg(c));
    CHECK(qr_free(c, mr.id) == QR_OK, "free");
    close(fd);

    double zeros[16] = {0};
    write_file("zeros.f64", zeros, sizeof zeros, p);
    qr_map_req zq = {QR_MAP_MATRIX, 1, 4, 4, 4, 0, 0, 0};
    CHECK(qr_map(c, &zq, NULL, p, -1, &mr) == QR_OK, "map zeros");
    qr_sampler_req sq = {mr.id, 1, 0, 0, 0};
    qr_sampler_rep sr;
    CHECK(qr_sampler_new(c, &sq, NULL, &sr) == QR_E_QN && qr_qn_status(c) == QN_ERR_ZERO, "an all-zero matrix: status %d", qr_qn_status(c));
    qr_free(c, mr.id);

    qr_query_req q;
    qr_query_req_default(&q);
    CHECK(qr_query(c, &q, NULL, 0, NULL) == QR_E_NOTFOUND, "a query with no sampler");
    qr_hello_rep h;
    CHECK(qr_hello(c, &h) == QR_OK && h.proto == QR_PROTO_VERSION && h.qn_version == (uint32_t)qn_version() && h.threads == 2, "hello");
    CHECK(qr_ping(c) == QR_OK, "the connection is still fine after errors");
}

static void test_names_and_sharing(const char *exe_unused)
{
    (void)exe_unused;
    qr_conn *c1, *c2;
    CHECK(qr_connect(g_sock, &c1) == QR_OK && qr_connect(g_sock, &c2) == QR_OK, "two connections");
    size_t bytes;
    void *a = make_matrix(3000, 12, 12, QN_F32, 3, 3, &bytes);
    char pa[400];
    write_file("shared.f32", a, bytes, pa);
    qr_map_req mq = {QR_MAP_MATRIX, 0, 3000, 12, 12, 0, 0, 0};
    qr_map_rep mr;
    CHECK(qr_map(c1, &mq, NULL, pa, -1, &mr) == QR_OK, "map unnamed");
    qr_sampler_req sq = {mr.id, 1, 0, 0, 0};
    qr_sampler_rep sr;
    CHECK(qr_sampler_new(c1, &sq, "shared", &sr) == QR_OK, "named sampler on an unnamed matrix");
    CHECK(qr_sampler_new(c2, &sq, "shared", &sr) == QR_E_EXISTS, "a taken name is refused");
    qr_lookup_rep lr;
    CHECK(qr_lookup(c2, "shared", &lr) == QR_OK && lr.type == QR_OBJ_SAMPLER && lr.m == 3000 && lr.n == 12 && lr.id == sr.id, "lookup from another connection");
    qr_status_rep st;
    qr_obj_info list[8];
    CHECK(qr_status(c2, &st, list, 8) == QR_OK && st.objects == 2 && st.nlist == 2, "status: %llu objects", (unsigned long long)st.objects);
    CHECK(list[0].type == QR_OBJ_MATRIX && !(list[0].flags & QR_OBJF_NAMED) && list[1].type == QR_OBJ_SAMPLER && (list[1].flags & QR_OBJF_NAMED) &&
              strcmp(list[1].name, "shared") == 0 && list[0].id < list[1].id, "status list");
    qr_close(c1);
    for (int i = 0; i < 100; i++) {
        qr_status(c2, &st, list, 8);
        if (st.clients_now == 2) break;
        usleep(10000);
    }
    CHECK(st.clients_now == 2 && st.objects == 1 && st.nlist == 1 && list[0].type == QR_OBJ_SAMPLER, "after the close: %llu clients, %llu objects",
          (unsigned long long)st.clients_now, (unsigned long long)st.objects);
    CHECK(st.bytes_mapped == bytes, "the matrix is still mapped (%llu bytes)", (unsigned long long)st.bytes_mapped);
    CHECK(qr_free(c2, lr.id) == QR_OK, "free the sampler");
    CHECK(qr_status(c2, &st, NULL, 0) == QR_OK && st.objects == 0 && st.bytes_mapped == 0 && st.bytes_owned == 0,
          "everything is released: %llu objects, %llu mapped, %llu owned", (unsigned long long)st.objects, (unsigned long long)st.bytes_mapped,
          (unsigned long long)st.bytes_owned);
    qr_close(c2);
    free(a);
}

static void test_check_eval(qr_conn *c)
{
    qn_check ck = {0.004, 0.002, 0.3, 0.0, 0.001, 0.006, 4, 4, 40, QN_ROUTE_ITERATIVE};
    qr_check_req q = {ck.spread, ck.spread_se, ck.rel_residual, ck.excess, ck.excess_se, ck.loss_sd, ck.shrink, ck.splits, ck.val_draws, ck.route, 0,
                      0.01, 2.0, 0.03, 1.25, 2000};
    qr_check_rep r;
    CHECK(qr_check_eval(c, &q, &r) == QR_OK, "check_eval");
    CHECK(r.trusted == qn_check_trusted(&ck, 0.01, 2.0, 0.03) && r.loss_upper == qn_check_loss_upper(&ck, 2.0) &&
              r.rows_needed == qn_check_rows_needed(&ck, 2000, 0.01, 2.0, 1.25, 0.03), "check_eval agrees with the library");
    q.tol = 1e-5;
    CHECK(qr_check_eval(c, &q, &r) == QR_OK && r.trusted == 0 && r.rows_needed == qn_check_rows_needed(&ck, 2000, 1e-5, 2.0, 1.25, 0.03), "a tight tolerance");
}


typedef struct {
    uint64_t matrix, sampler, buffer;
    int64_t m, n;
    void *a;
    double *b;
    qn_sampler *s;
} fixture_t;

static void fixture_new(qr_conn *c, const char *tag, int64_t m, int64_t n, fixture_t *f)
{
    size_t bytes;
    memset(f, 0, sizeof *f);
    f->m = m;
    f->n = n;
    f->a = make_matrix(m, n, n, QN_F32, 4, 21, &bytes);
    f->b = malloc((size_t)m * sizeof(double));
    qn_rng rb;
    qn_rng_seed(&rb, 8);
    for (int64_t i = 0; i < m; i++) f->b[i] = gauss(&rb);
    char pa[400], pb[400], bn[80];
    write_file(tag, f->a, bytes, pa);
    snprintf(bn, sizeof bn, "%s.b", tag);
    write_file(bn, f->b, (size_t)m * sizeof(double), pb);
    qr_map_req mq = {QR_MAP_MATRIX, 0, m, n, n, 0, 0, 0};
    qr_map_rep mr;
    CHECK(qr_map(c, &mq, NULL, pa, -1, &mr) == QR_OK, "fixture map: %s", qr_errmsg(c));
    qr_map_req bq = {QR_MAP_BUFFER, 1, m, 1, 1, 0, 0, 0};
    qr_map_rep br;
    CHECK(qr_map(c, &bq, NULL, pb, -1, &br) == QR_OK, "fixture target: %s", qr_errmsg(c));
    qr_sampler_req sq = {mr.id, 1, 0, 0, 0};
    qr_sampler_rep sr;
    CHECK(qr_sampler_new(c, &sq, NULL, &sr) == QR_OK, "fixture sampler: %s", qr_errmsg(c));
    f->matrix = mr.id;
    f->buffer = br.id;
    f->sampler = sr.id;
    qn_matrix mat = {f->a, m, n, n, QN_F32};
    CHECK(qn_sampler_new(&mat, &f->s) == QN_OK, "fixture direct sampler");
}

static void fixture_free(fixture_t *f)
{
    qn_sampler_free(f->s);
    free(f->a);
    free(f->b);
}

static qr_query_req make_q(const fixture_t *f, int64_t k, int64_t rows, uint64_t seed)
{
    qr_query_req q;
    qr_query_req_default(&q);
    q.sampler_id = f->sampler;
    q.buffer_id = f->buffer;
    q.k = k;
    q.rows = rows;
    q.seed = seed;
    return q;
}

static void direct_answer(const fixture_t *f, const qr_query_req *q, double *x)
{
    qn_query_opts o;
    qn_query_opts_default(&o);
    o.allow_fused = 1;
    o.block_rows = 1;
    o.min_draws = 64;
    qn_rng r;
    qn_rng_seed(&r, q->seed);
    qn_check ck;
    CHECK(qn_query(f->s, f->b, q->k, q->rows, &o, &r, x, &ck) == QN_OK, "direct query");
}

typedef struct {
    uint32_t seq;
    uint16_t op;
    int status;
    qr_query_rep rep;
    double x[32];
} rec_t;

static int collect(qr_conn *c, rec_t *r, int want, int timeout_ms)
{
    int got = 0;
    while (got < want) {
        qr_reply rp;
        if (qr_poll(c, timeout_ms, &rp) != 1) break;
        r[got].seq = rp.seq;
        r[got].op = rp.op;
        r[got].status = rp.status;
        if (rp.op == QR_OP_QUERY && rp.status == QR_OK) CHECK(qr_query_decode(&rp, r[got].x, 32, &r[got].rep) == QR_OK, "decode");
        got++;
    }
    return got;
}

static const rec_t *find_rec(const rec_t *r, int n, uint32_t seq)
{
    for (int i = 0; i < n; i++)
        if (r[i].seq == seq) return &r[i];
    return NULL;
}

static int index_of(const rec_t *r, int n, uint32_t seq)
{
    for (int i = 0; i < n; i++)
        if (r[i].seq == seq) return i;
    return -1;
}

static uint32_t submit_q(qr_conn *c, const fixture_t *f, uint32_t stream, uint32_t deadline_ms, int64_t rows, uint64_t seed)
{
    qr_query_req q = make_q(f, 4, rows, seed);
    uint32_t seq = 0;
    CHECK(qr_query_submit(c, stream, deadline_ms, &q, &seq) == QR_OK, "submit: %s", qr_errmsg(c));
    return seq;
}

#define BLOCK_ROWS_0 400000
#define NSCEN 3

static uint32_t start_blocker(qr_conn *c, const fixture_t *f, int attempt)
{
    const uint32_t seq = submit_q(c, f, 0, 0, (int64_t)BLOCK_ROWS_0 << attempt, 99);
    usleep(8000);
    return seq;
}

static void test_pipeline(qr_conn *c, const fixture_t *f)
{
    enum { N = 10 };
    uint32_t seq[N], pseq[3];
    for (int i = 0; i < N; i++) seq[i] = submit_q(c, f, 0, 0, 700 + 50 * i, 100 + (uint64_t)i);
    CHECK(qr_outstanding(c) == N, "outstanding %d", qr_outstanding(c));
    for (int i = 0; i < 3; i++) CHECK(qr_ping_submit(c, 0, 0, &pseq[i]) == QR_OK, "ping submit");
    CHECK(qr_ping(c) == QR_OK, "a blocking call between the submits");
    rec_t r[N + 3];
    const int got = collect(c, r, N + 3, 20000);
    CHECK(got == N + 3 && qr_outstanding(c) == 0, "got %d replies, %d outstanding", got, qr_outstanding(c));
    for (int i = 0; i < got && i < N + 3; i++)
        CHECK(r[i].seq == (i < N ? seq[i] : pseq[i - N]), "reply %d is seq %u, expected the %dth request", i, r[i].seq, i);
    for (int i = 0; i < N; i++) {
        const rec_t *q = find_rec(r, got, seq[i]);
        qr_query_req rq = make_q(f, 4, 700 + 50 * i, 100 + (uint64_t)i);
        double x0[32];
        direct_answer(f, &rq, x0);
        CHECK(q && q->status == QR_OK && q->rep.n == f->n && memcmp(q->x, x0, (size_t)f->n * sizeof(double)) == 0, "pipelined answer %d differs from the direct call", i);
    }
}

static void test_streams(qr_conn *c, const fixture_t *f)
{
    uint32_t s1 = 0, s2 = 0;
    CHECK(qr_stream_new(c, 1, &s1) == QR_OK && qr_stream_new(c, 1, &s2) == QR_OK && s1 != 0 && s2 != 0 && s1 != s2, "two streams");
    enum { N = 8 };
    uint32_t a[N], b[N];
    for (int i = 0; i < N; i++) {
        a[i] = submit_q(c, f, s1, 0, 900, 200 + (uint64_t)i);
        b[i] = submit_q(c, f, s2, 0, 1100, 300 + (uint64_t)i);
    }
    rec_t r[2 * N];
    const int got = collect(c, r, 2 * N, 20000);
    CHECK(got == 2 * N, "got %d replies", got);
    int last_a = -1, last_b = -1, ok = 1;
    for (int i = 0; i < N; i++) {
        const int ia = index_of(r, got, a[i]), ib = index_of(r, got, b[i]);
        ok &= ia > last_a && ib > last_b && r[ia].status == QR_OK && r[ib].status == QR_OK;
        last_a = ia;
        last_b = ib;
        qr_query_req rq = make_q(f, 4, 900, 200 + (uint64_t)i), rb = make_q(f, 4, 1100, 300 + (uint64_t)i);
        double xa[32], xb[32];
        direct_answer(f, &rq, xa);
        direct_answer(f, &rb, xb);
        ok &= memcmp(r[ia].x, xa, (size_t)f->n * sizeof(double)) == 0 && memcmp(r[ib].x, xb, (size_t)f->n * sizeof(double)) == 0;
    }
    CHECK(ok, "the replies of one stream are not in order, or an answer differs from the direct call");
    CHECK(qr_stream_free(c, s1) == QR_OK && qr_stream_free(c, s2) == QR_OK, "free streams: %s", qr_errmsg(c));
    CHECK(qr_stream_free(c, s1) == QR_E_STREAM, "a stream cannot be freed twice");
    qr_query_req q = make_q(f, 4, 500, 1);
    uint32_t seq = 0;
    CHECK(qr_query_submit(c, 77, 0, &q, &seq) == QR_OK, "submit to a missing stream");
    CHECK(collect(c, r, 1, 20000) == 1 && r[0].seq == seq && r[0].status == QR_E_STREAM, "missing stream: status %d", r[0].status);
    CHECK(qr_ping(c) == QR_OK, "still fine");
}

static void test_stream_limits(qr_conn *c)
{
    uint32_t s[QR_MAX_STREAMS + 1], extra = 0;
    for (int i = 0; i < QR_MAX_STREAMS; i++) CHECK(qr_stream_new(c, (uint32_t)(i % QR_MAX_WEIGHT) + 1, &s[i]) == QR_OK, "stream %d: %s", i, qr_errmsg(c));
    CHECK(qr_stream_new(c, 1, &extra) == QR_E_LIMIT, "stream %d is over the limit", QR_MAX_STREAMS + 1);
    CHECK(qr_stream_free(c, s[3]) == QR_OK && qr_stream_new(c, 1, &extra) == QR_OK && extra != s[3], "a freed slot is reusable and ids are not");
    CHECK(qr_stream_new(c, QR_MAX_WEIGHT + 1, &s[16]) == QR_E_ARG, "weight over the maximum");
    CHECK(qr_stream_free(c, 0) == QR_E_ARG, "stream 0 cannot be freed");
    for (int i = 0; i < QR_MAX_STREAMS; i++)
        if (i != 3) qr_stream_free(c, s[i]);
    qr_stream_free(c, extra);
    qr_status_rep st;
    CHECK(qr_status(c, &st, NULL, 0) == QR_OK && st.streams_now == 0, "all streams released (%llu)", (unsigned long long)st.streams_now);
}

static void test_outstanding_limit(qr_conn *c)
{
    uint32_t seq[QR_MAX_OUTSTANDING], extra;
    for (int i = 0; i < QR_MAX_OUTSTANDING; i++) CHECK(qr_ping_submit(c, 0, 0, &seq[i]) == QR_OK, "ping %d", i);
    CHECK(qr_ping_submit(c, 0, 0, &extra) == QR_E_BUSY, "the %dth request is refused on this side", QR_MAX_OUTSTANDING + 1);
    CHECK(qr_outstanding(c) == QR_MAX_OUTSTANDING, "refusal did not count");
    uint32_t sid = 0;
    CHECK(qr_stream_new(c, 1, &sid) == QR_OK, "a control request still gets through: %s", qr_errmsg(c));
    CHECK(qr_stream_free(c, sid) == QR_OK, "and so does its release");
    rec_t r[QR_MAX_OUTSTANDING];
    CHECK(collect(c, r, QR_MAX_OUTSTANDING, 20000) == QR_MAX_OUTSTANDING && qr_outstanding(c) == 0, "all replies come back");
    int ok = 1;
    for (int i = 0; i < QR_MAX_OUTSTANDING; i++) ok &= r[i].seq == seq[i] && r[i].status == QR_OK;
    CHECK(ok, "in order");
    CHECK(qr_ping_submit(c, 0, 0, &extra) == QR_OK && collect(c, r, 1, 20000) == 1, "room again");
}

static void test_cancel(qr_conn *c, const fixture_t *f)
{
    uint32_t s1 = 0;
    CHECK(qr_stream_new(c, 1, &s1) == QR_OK, "stream");
    int conclusive = 0;
    for (int attempt = 0; attempt < NSCEN && !conclusive; attempt++) {
        const uint32_t blk = start_blocker(c, f, attempt);
        const uint32_t tgt = submit_q(c, f, s1, 0, 600, 5);
        const uint32_t tgt2 = submit_q(c, f, s1, 0, 600, 6);
        int cancelled = -1;
        CHECK(qr_cancel(c, tgt, &cancelled) == QR_OK, "cancel: %s", qr_errmsg(c));
        rec_t r[3];
        const int got = collect(c, r, 3, 60000);
        CHECK(got == 3, "got %d replies", got);
        const rec_t *rt = find_rec(r, got, tgt), *rt2 = find_rec(r, got, tgt2), *rb = find_rec(r, got, blk);
        CHECK(rt && rt2 && rb && rb->status == QR_OK && rt2->status == QR_OK, "the blocker and the other request are untouched");
        if (cancelled == 1) {
            CHECK(rt && rt->status == QR_E_CANCELLED, "a cancelled request is answered QR_E_CANCELLED, not %d", rt ? rt->status : 0);
            conclusive = 1;
        } else {
            CHECK(rt && rt->status == QR_OK, "cancel said too late, so the request must have run (status %d)", rt ? rt->status : 0);
        }
        if (!conclusive) printf("  (cancel scenario %d was too late: the blocker ended first; trying a longer one)\n", attempt);
    }
    CHECK(conclusive, "no blocker was long enough for a cancel to meet a queued request");
    uint32_t done = submit_q(c, f, 0, 0, 500, 1);
    rec_t r1[1];
    CHECK(collect(c, r1, 1, 20000) == 1 && r1[0].seq == done, "done");
    int cancelled = -1;
    CHECK(qr_cancel(c, done, &cancelled) == QR_OK && cancelled == 0, "a finished request cannot be cancelled");
    CHECK(qr_cancel(c, 424242, &cancelled) == QR_OK && cancelled == 0, "nor can one that never existed");
    CHECK(qr_stream_free(c, s1) == QR_OK, "stream free");
}

static void test_deadline(qr_conn *c, const fixture_t *f)
{
    uint32_t s1 = 0;
    CHECK(qr_stream_new(c, 1, &s1) == QR_OK, "stream");
    int conclusive = 0;
    for (int attempt = 0; attempt < NSCEN && !conclusive; attempt++) {
        const uint32_t blk = start_blocker(c, f, attempt);
        const uint32_t late = submit_q(c, f, s1, 3, 600, 5);
        const uint32_t late0 = submit_q(c, f, 0, 3, 600, 6);
        const uint32_t patient = submit_q(c, f, s1, 600000, 600, 7);
        rec_t r[4];
        const int got = collect(c, r, 4, 60000);
        CHECK(got == 4, "got %d replies", got);
        const rec_t *rb = find_rec(r, got, blk), *rl = find_rec(r, got, late), *rl0 = find_rec(r, got, late0), *rp = find_rec(r, got, patient);
        CHECK(rb && rl && rl0 && rp && rb->status == QR_OK && rp->status == QR_OK, "the blocker and the patient request ran");
        if (rl && rl->status == QR_E_DEADLINE && rl0 && rl0->status == QR_E_DEADLINE) conclusive = 1;
        else CHECK(rl && rl0 && rl->status == QR_OK && rl0->status == QR_OK, "a request with a deadline is either dropped or runs (%d, %d)", rl ? rl->status : 0, rl0 ? rl0->status : 0);
        if (!conclusive) printf("  (deadline scenario %d: the blocker ended within 3 ms; trying a longer one)\n", attempt);
    }
    CHECK(conclusive, "no blocker outlived a 3 ms deadline");
    CHECK(qr_stream_free(c, s1) == QR_OK, "stream free");
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    uint64_t start_us, exec_us;
    int who;
} ev_t;

static int cmp_ev(const void *a, const void *b)
{
    const uint64_t x = ((const ev_t *)a)->start_us, y = ((const ev_t *)b)->start_us;
    return x < y ? -1 : x > y;
}

static int lag_ok(ev_t *ev, int n, int n0, int n1, double w0, double w1, double *worst, double *allowed)
{
    qsort(ev, (size_t)n, sizeof *ev, cmp_ev);
    double v[2] = {0, 0}, w[2] = {w0, w1}, maxj = 0, wst = 0;
    int cnt[2] = {0, 0};
    for (int i = 0; i < n && cnt[0] < n0 && cnt[1] < n1; i++) {
        const int g = ev[i].who;
        const double d = (double)ev[i].exec_us / w[g];
        v[g] += d;
        cnt[g]++;
        if (d > maxj) maxj = d;
        if (fabs(v[0] - v[1]) > wst) wst = fabs(v[0] - v[1]);
    }
    *worst = wst;
    *allowed = maxj * 1.02 + 2.0;
    return wst <= *allowed;
}

static void test_weights(qr_conn *c, const fixture_t *f)
{
    static const uint32_t wts[3][2] = {{3, 1}, {1, 1}, {2, 5}};
    enum { N = 12 };
    for (int round = 0; round < 3; round++) {
        const uint32_t wa = wts[round][0], wb = wts[round][1];
        uint32_t sa = 0, sb = 0;
        CHECK(qr_stream_new(c, wa, &sa) == QR_OK && qr_stream_new(c, wb, &sb) == QR_OK, "streams");
        int ok = 0;
        for (int attempt = 0; attempt < NSCEN && !ok; attempt++) {
            const double t0 = now_ms();
            const uint32_t blk = start_blocker(c, f, attempt);
            uint32_t qa[N], qb[N];
            for (int i = 0; i < N; i++) {
                qa[i] = submit_q(c, f, sa, 0, 1500, 10 + (uint64_t)i);
                qb[i] = submit_q(c, f, sb, 0, 1500, 50 + (uint64_t)i);
            }
            const double submit_ms = now_ms() - t0;
            rec_t r[2 * N + 1];
            const int got = collect(c, r, 2 * N + 1, 60000);
            CHECK(got == 2 * N + 1, "got %d", got);
            const rec_t *rb = find_rec(r, got, blk);
            ev_t ev[2 * N];
            int ne = 0, blk_first = rb != NULL && rb->status == QR_OK, all_ok = 1;
            for (int i = 0; i < got && rb; i++) {
                if (r[i].seq == blk) continue;
                all_ok &= r[i].status == QR_OK;
                if (r[i].rep.start_us < rb->rep.start_us) blk_first = 0;
                int ina = 0, inb = 0;
                for (int k = 0; k < N; k++) {
                    ina |= qa[k] == r[i].seq;
                    inb |= qb[k] == r[i].seq;
                }
                all_ok &= ina != inb;
                if (ne < 2 * N) ev[ne++] = (ev_t){r[i].rep.start_us, r[i].rep.exec_us, ina ? 0 : 1};
            }
            CHECK(all_ok, "every request is answered");
            if (!blk_first || ne != 2 * N || submit_ms + 2.0 >= (double)rb->rep.exec_us / 1000.0) {
                printf("  (weights scenario %d: the blocker did not hold everything back; trying a longer one)\n", attempt);
                continue;
            }
            double worst, allowed;
            const int good = lag_ok(ev, ne, N, N, wa, wb, &worst, &allowed);
            CHECK(good, "weights %u:%u: the time shares drifted by %.0f us (one request's share is at most %.0f us)", wa, wb, worst, allowed);
            ok = 1;
        }
        CHECK(ok, "weights scenario never became conclusive");
        CHECK(qr_stream_free(c, sa) == QR_OK && qr_stream_free(c, sb) == QR_OK, "free");
    }
}

static void test_connection_fairness(const fixture_t *f)
{
    qr_conn *c0, *c1, *c2;
    CHECK(qr_connect(g_sock, &c0) == QR_OK && qr_connect(g_sock, &c1) == QR_OK && qr_connect(g_sock, &c2) == QR_OK, "three connections");
    enum { N = 10 };
    int ok = 0;
    for (int attempt = 0; attempt < NSCEN && !ok; attempt++) {
        const double t0 = now_ms();
        const uint32_t blk = start_blocker(c0, f, attempt);
        for (int i = 0; i < N; i++) submit_q(c1, f, 0, 0, 1500, 10 + (uint64_t)i);
        for (int i = 0; i < N; i++) submit_q(c2, f, 0, 0, 1500, 60 + (uint64_t)i);
        const double submit_ms = now_ms() - t0;
        rec_t r1[N], r2[N], rb[1];
        const int g1 = collect(c1, r1, N, 60000), g2 = collect(c2, r2, N, 60000), g0 = collect(c0, rb, 1, 60000);
        CHECK(g1 == N && g2 == N && g0 == 1 && rb[0].seq == blk && rb[0].status == QR_OK, "answers: %d, %d, %d", g1, g2, g0);
        if (g1 != N || g2 != N || g0 != 1) break;
        ev_t ev[2 * N];
        int blk_first = 1, all_ok = 1;
        for (int i = 0; i < N; i++) {
            ev[i] = (ev_t){r1[i].rep.start_us, r1[i].rep.exec_us, 0};
            ev[N + i] = (ev_t){r2[i].rep.start_us, r2[i].rep.exec_us, 1};
            all_ok &= r1[i].status == QR_OK && r2[i].status == QR_OK;
            blk_first &= r1[i].rep.start_us > rb[0].rep.start_us && r2[i].rep.start_us > rb[0].rep.start_us;
        }
        CHECK(all_ok, "every request is answered");
        if (!blk_first || submit_ms + 2.0 >= (double)rb[0].rep.exec_us / 1000.0) {
            printf("  (fairness scenario %d: the blocker did not hold everything back; trying a longer one)\n", attempt);
            continue;
        }
        double worst, allowed;
        const int good = lag_ok(ev, 2 * N, N, N, 1.0, 1.0, &worst, &allowed);
        CHECK(good, "the two clients' time shares drifted by %.0f us (one request is at most %.0f us)", worst, allowed);
        ok = 1;
    }
    CHECK(ok, "connection fairness scenario never became conclusive");
    qr_close(c0);
    qr_close(c1);
    qr_close(c2);
}

static void test_close_semantics(qr_conn *c, const fixture_t *f)
{
    qr_status_rep st0, st1;
    CHECK(qr_status(c, &st0, NULL, 0) == QR_OK, "status");
    int conclusive = 0;
    for (int attempt = 0; attempt < NSCEN && !conclusive; attempt++) {
        qr_conn *g;
        CHECK(qr_connect(g_sock, &g) == QR_OK, "connect");
        qr_map_req mq = {QR_MAP_MATRIX, 0, f->m, f->n, f->n, 0, 0, 0};
        qr_map_rep mr;
        char pa[400];
        snprintf(pa, sizeof pa, "%s/leaver.f32", g_dir);
        size_t bytes = (size_t)(f->m * f->n) * 4;
        FILE *fp = fopen(pa, "wb");
        CHECK(fp && fwrite(f->a, 1, bytes, fp) == bytes, "write leaver file");
        if (fp) fclose(fp);
        CHECK(qr_map(g, &mq, NULL, pa, -1, &mr) == QR_OK, "leaver map: %s", qr_errmsg(g));
        const uint32_t blk = start_blocker(c, f, attempt);
        for (int i = 0; i < 6; i++) {
            qr_query_req q = make_q(f, 4, 800, 1);
            q.sampler_id = f->sampler;
            uint32_t seq;
            CHECK(qr_query_submit(g, 0, 0, &q, &seq) == QR_OK, "leaver submit");
        }
        char name[32];
        snprintf(name, sizeof name, "afterlife%d", attempt);
        uint8_t pay[sizeof(qr_sampler_req) + 16];
        qr_sampler_req sq = {mr.id, 1, 0, 0, 0};
        sq.name_len = (uint32_t)strlen(name);
        memcpy(pay, &sq, sizeof sq);
        memcpy(pay + sizeof sq, name, sq.name_len);
        uint32_t sseq;
        CHECK(qr_submit(g, QR_OP_SAMPLER_NEW, 0, 0, pay, sizeof sq + sq.name_len, &sseq) == QR_OK, "leaver sampler submit");
        qr_close(g);
        rec_t r[1];
        CHECK(collect(c, r, 1, 60000) == 1 && r[0].seq == blk && r[0].status == QR_OK, "blocker done");
        qr_lookup_rep lr;
        int found = 0;
        for (int i = 0; i < 200 && !found; i++) {
            found = qr_lookup(c, name, &lr) == QR_OK;
            if (!found) usleep(10000);
        }
        CHECK(found && lr.type == QR_OBJ_SAMPLER && lr.m == f->m, "the sampler a departed client asked for exists");
        if (found) qr_free(c, lr.id);
        for (int i = 0; i < 200; i++) {
            qr_status(c, &st1, NULL, 0);
            if (st1.clients_now == st0.clients_now) break;
            usleep(10000);
        }
        CHECK(st1.clients_now == st0.clients_now, "the departed client is gone (%llu clients, %llu before)", (unsigned long long)st1.clients_now, (unsigned long long)st0.clients_now);
        if (st1.jobs_discarded - st0.jobs_discarded > 0) {
            conclusive = 1;
            CHECK(st1.jobs_discarded - st0.jobs_discarded <= 6, "discarded %llu", (unsigned long long)(st1.jobs_discarded - st0.jobs_discarded));
        } else printf("  (close scenario %d: the blocker ended before the close was seen)\n", attempt);
        st0 = st1;
    }
    CHECK(conclusive, "queued queries of a departed client were never discarded");
}

static void test_async(void)
{
    qr_conn *c;
    CHECK(qr_connect(g_sock, &c) == QR_OK, "connect");
    qr_hello_rep h;
    CHECK(qr_hello(c, &h) == QR_OK && h.max_streams == QR_MAX_STREAMS && h.max_outstanding == QR_MAX_OUTSTANDING, "hello limits");
    fixture_t f;
    fixture_new(c, "async-fx", 30000, 24, &f);
    test_pipeline(c, &f);
    test_streams(c, &f);
    test_stream_limits(c);
    test_outstanding_limit(c);
    test_cancel(c, &f);
    test_deadline(c, &f);
    test_weights(c, &f);
    test_connection_fairness(&f);
    test_close_semantics(c, &f);
    qr_status_rep st;
    CHECK(qr_status(c, &st, NULL, 0) == QR_OK && st.jobs_cancelled >= 1 && st.jobs_expired >= 2 && st.streams_now == 0, "counters: %llu cancelled, %llu expired, %llu streams",
          (unsigned long long)st.jobs_cancelled, (unsigned long long)st.jobs_expired, (unsigned long long)st.streams_now);
    CHECK(qr_free(c, f.sampler) == QR_OK && qr_free(c, f.matrix) == QR_OK && qr_free(c, f.buffer) == QR_OK, "free fixture");
    fixture_free(&f);
    qr_close(c);
}

int main(int argc, char **argv)
{
    const char *exe = argc > 1 ? argv[1] : "build/qernel-runtime";
    snprintf(g_dir, sizeof g_dir, "/tmp/qrt-test-XXXXXX");
    if (!mkdtemp(g_dir)) return perror("mkdtemp"), 2;
    snprintf(g_sock, sizeof g_sock, "%s/rt.sock", g_dir);
    start_server(exe);

    qr_conn *c;
    if (qr_connect(g_sock, &c) != QR_OK) return fprintf(stderr, "cannot connect to %s\n", g_sock), 2;
    CHECK(qr_ping(c) == QR_OK, "ping");

    test_matrix(c, "f32-rows", 6000, 20, 20, QN_F32, 4, 1200, 1);
    test_matrix(c, "f32-blocks", 40000, 24, 24, QN_F32, 6, 3000, -1);
    test_matrix(c, "f64-padded", 9000, 10, 17, QN_F64, 3, 900, 1);
    test_matrix(c, "f64-blocks64", 30000, 16, 16, QN_F64, 4, 2500, 64);
    test_errors(c);
    test_check_eval(c);
    test_names_and_sharing(exe);
    test_async();

    CHECK(qr_shutdown(c) == QR_OK, "shutdown");
    qr_close(c);
    int status = 0;
    CHECK(waitpid(g_srv, &status, 0) == g_srv && WIFEXITED(status) && WEXITSTATUS(status) == 0, "the server exits cleanly (status %d)", status);
    CHECK(access(g_sock, F_OK) != 0, "the socket is removed");
    char cmd[400];
    snprintf(cmd, sizeof cmd, "rm -rf %s", g_dir);
    if (system(cmd) != 0) fprintf(stderr, "could not remove %s\n", g_dir);
    printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
