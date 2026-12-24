#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "../include/qernel.h"
#include "../include/qernel_rt.h"

#define MAX_PENDING (QR_MAX_OUTSTANDING + QR_CONTROL_RESERVE)
#define MAX_CONN_FDS 4
#define OBJ_BUCKETS 1024
#define DEFAULT_MAX_CLIENTS 64
#define DEFAULT_MAX_QUERY_BYTES ((uint64_t)2 << 30)


static uint64_t now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

static double now_s(void) { return (double)now_us() * 1e-6; }

static int g_quiet;
static void logf_(const char *fmt, ...)
{
    if (g_quiet) return;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "qernel-runtime: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

static int name_ok(const char *s, size_t len)
{
    if (len == 0 || len > QR_NAME_MAX) return 0;
    for (size_t i = 0; i < len; i++) {
        const char c = s[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-')) return 0;
    }
    return 1;
}


typedef struct job job_t;

typedef struct {
    uint32_t id;
    int used, weight;
    double vt;
    job_t *head, *tail;
    uint32_t queued;
} stream_t;

#define NSLOT (1 + QR_MAX_STREAMS)

typedef struct conn {
    int fd;
    uint64_t id;
    int broken;
    atomic_int pending;
    stream_t st[NSLOT];
    uint32_t next_stream, queued;
    double vt, svt_now;
    int in_list, closing;
    struct conn *snext;
    qr_req_hdr hdr;
    size_t got;
    int have_hdr;
    uint8_t *pay;
    int pfd;
} conn_t;

struct job {
    struct job *next;
    conn_t *c;
    stream_t *s;
    int close_conn;
    qr_req_hdr hdr;
    uint8_t *pay;
    int pfd;
    uint64_t t_in, deadline_us;
};

typedef struct obj {
    struct obj *next;
    uint64_t id;
    int type;
    char name[QR_NAME_MAX + 1];
    uint64_t owner;
    int visible;
    int refs;
    int fd, from_file;
    void *map;
    size_t map_len;
    uint64_t need_size;
    qn_matrix mat;
    qn_sampler *s;
    struct obj *matrix;
    int64_t block_rows, min_draws;
    qn_rng stream;
    uint64_t bytes;
} obj_t;

static struct {
    char sock_path[sizeof(((struct sockaddr_un *)0)->sun_path)];
    int threads, max_clients;
    uint64_t max_bytes, max_query_bytes;
    double idle_exit_s;
    pthread_mutex_t qmu;
    pthread_cond_t qcv;
    job_t *qhead, *qtail;
    int stop;
    int wake_fd;
    conn_t *conns;
    uint64_t nqueued;
    double vt_now;
    uint64_t cancelled, expired, discarded;
    obj_t *tab[OBJ_BUCKETS];
    uint64_t next_id, nobjs;
    uint64_t bytes_owned, bytes_mapped;
    uint64_t queries, builds, exacts, busy_us;
    uint64_t t_start;
    atomic_ullong clients_now, clients_total;
    uid_t uid;
} G;


static obj_t *obj_find(uint64_t id)
{
    for (obj_t *o = G.tab[id % OBJ_BUCKETS]; o; o = o->next)
        if (o->id == id && o->visible) return o;
    return NULL;
}

static obj_t *obj_by_name(const char *name, size_t len)
{
    for (int b = 0; b < OBJ_BUCKETS; b++)
        for (obj_t *o = G.tab[b]; o; o = o->next)
            if (o->visible && o->name[0] && strlen(o->name) == len && memcmp(o->name, name, len) == 0) return o;
    return NULL;
}

static void obj_destroy(obj_t *o)
{
    if (o->type == QR_OBJ_SAMPLER) {
        qn_sampler_free(o->s);
        G.bytes_owned -= o->bytes;
        obj_t *m = o->matrix;
        free(o);
        if (m && --m->refs == 0) obj_destroy(m);
        return;
    }
    if (o->map) {
        munmap(o->map, o->map_len);
        G.bytes_mapped -= o->map_len;
    }
    if (o->fd >= 0) close(o->fd);
    free(o);
}

static void obj_add(obj_t *o)
{
    o->id = ++G.next_id;
    o->visible = 1;
    o->next = G.tab[o->id % OBJ_BUCKETS];
    G.tab[o->id % OBJ_BUCKETS] = o;
    G.nobjs++;
}

static void obj_release(obj_t *o)
{
    obj_t **pp = &G.tab[o->id % OBJ_BUCKETS];
    while (*pp && *pp != o) pp = &(*pp)->next;
    if (*pp) *pp = o->next;
    o->visible = 0;
    G.nobjs--;
    if (o->type == QR_OBJ_SAMPLER || --o->refs == 0) obj_destroy(o);
}

static void objs_free_owned(uint64_t owner)
{
    for (int b = 0; b < OBJ_BUCKETS; b++) {
        obj_t *o = G.tab[b];
        while (o) {
            obj_t *nx = o->next;
            if (o->owner == owner && o->visible) obj_release(o);
            o = nx;
        }
    }
}

static void objs_free_all(void)
{
    for (int b = 0; b < OBJ_BUCKETS; b++)
        while (G.tab[b]) obj_release(G.tab[b]);
}


static int send_all(int fd, struct iovec *iov, int n)
{
    int first = 0;
    while (first < n) {
        struct msghdr mh;
        memset(&mh, 0, sizeof mh);
        mh.msg_iov = iov + first;
        mh.msg_iovlen = (size_t)(n - first);
        ssize_t w = sendmsg(fd, &mh, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        size_t left = (size_t)w;
        while (first < n && left >= iov[first].iov_len) left -= iov[first++].iov_len;
        if (first < n) {
            iov[first].iov_base = (char *)iov[first].iov_base + left;
            iov[first].iov_len -= left;
        }
    }
    return 0;
}

static void reply(conn_t *c, const qr_req_hdr *rq, int status, int qn_status, const void *pay, size_t len, const void *pay2, size_t len2)
{
    if (c->broken) return;
    qr_rep_hdr h = {.magic = QR_MAGIC, .op = rq->op, .len = (uint32_t)(len + len2), .seq = rq->seq, .status = status, .qn_status = qn_status};
    struct iovec iov[3] = {{&h, sizeof h}, {(void *)pay, len}, {(void *)pay2, len2}};
    if (send_all(c->fd, iov, 3) != 0) {
        c->broken = 1;
        shutdown(c->fd, SHUT_RDWR);
    }
}

static void reply_err(conn_t *c, const qr_req_hdr *rq, int status, int qn_status, const char *fmt, ...)
{
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    reply(c, rq, status, qn_status, msg, strlen(msg), NULL, 0);
}


static void wake_io(void);

static void job_done(job_t *j)
{
    if (atomic_fetch_sub(&j->c->pending, 1) == MAX_PENDING) wake_io();
    if (j->pfd >= 0) close(j->pfd);
    free(j->pay);
    free(j);
}

static void sched_add(conn_t *c)
{
    if (c->in_list) return;
    c->in_list = 1;
    c->st[0] = (stream_t){.id = 0, .used = 1, .weight = 1};
    c->next_stream = 1;
    c->snext = G.conns;
    G.conns = c;
}

static stream_t *find_stream(conn_t *c, uint32_t id)
{
    if (id == 0) return &c->st[0];
    for (int i = 1; i < NSLOT; i++)
        if (c->st[i].used && c->st[i].id == id) return &c->st[i];
    return NULL;
}

static void enqueue(conn_t *c, stream_t *s, job_t *j)
{
    if (c->queued == 0 && c->vt < G.vt_now) c->vt = G.vt_now;
    if (s->queued == 0 && s->vt < c->svt_now) s->vt = c->svt_now;
    j->s = s;
    j->next = NULL;
    if (s->tail) s->tail->next = j;
    else s->head = j;
    s->tail = j;
    s->queued++;
    c->queued++;
    G.nqueued++;
}

static void unqueue(conn_t *c, stream_t *s, job_t *prev, job_t *j)
{
    if (prev) prev->next = j->next;
    else s->head = j->next;
    if (s->tail == j) s->tail = prev;
    j->next = NULL;
    s->queued--;
    c->queued--;
    G.nqueued--;
}

static job_t *pick(void)
{
    conn_t *best = NULL;
    for (conn_t *c = G.conns; c; c = c->snext)
        if (c->queued && (!best || c->vt < best->vt)) best = c;
    if (!best) return NULL;
    stream_t *bs = NULL;
    for (int i = 0; i < NSLOT; i++) {
        stream_t *s = &best->st[i];
        if (s->used && s->head && (!bs || s->vt < bs->vt)) bs = s;
    }
    G.vt_now = best->vt;
    best->svt_now = bs->vt;
    job_t *j = bs->head;
    unqueue(best, bs, NULL, j);
    return j;
}

static void reap(uint64_t now)
{
    for (conn_t *c = G.conns; c; c = c->snext) {
        if (!c->queued) continue;
        for (int i = 0; i < NSLOT; i++) {
            stream_t *s = &c->st[i];
            job_t *prev = NULL, *nx;
            for (job_t *j = s->head; j; j = nx) {
                nx = j->next;
                if (j->deadline_us && now >= j->t_in + j->deadline_us) {
                    unqueue(c, s, prev, j);
                    reply_err(c, &j->hdr, QR_E_DEADLINE, 0, "dropped: it waited %llu ms and its deadline was %u ms",
                              (unsigned long long)((now - j->t_in) / 1000u), (unsigned)j->hdr.deadline_ms);
                    G.expired++;
                    job_done(j);
                } else prev = j;
            }
        }
    }
}

static void discard_queries(conn_t *c)
{
    for (int i = 0; i < NSLOT && c->queued; i++) {
        stream_t *s = &c->st[i];
        job_t *prev = NULL, *nx;
        for (job_t *j = s->head; j; j = nx) {
            nx = j->next;
            if (j->hdr.op == QR_OP_QUERY || j->hdr.op == QR_OP_EXACT) {
                unqueue(c, s, prev, j);
                G.discarded++;
                job_done(j);
            } else prev = j;
        }
    }
}

static void conn_maybe_finalize(conn_t *c)
{
    if (!c->closing || c->queued) return;
    objs_free_owned(c->id);
    close(c->fd);
    conn_t **pp = &G.conns;
    while (*pp && *pp != c) pp = &(*pp)->snext;
    if (*pp) *pp = c->snext;
    free(c);
    atomic_fetch_sub(&G.clients_now, 1);
}

static void drain_all(void)
{
    for (conn_t *c = G.conns; c; c = c->snext)
        for (int i = 0; i < NSLOT; i++) {
            stream_t *s = &c->st[i];
            while (s->head) {
                job_t *j = s->head;
                unqueue(c, s, NULL, j);
                job_done(j);
            }
        }
    for (conn_t *c = G.conns, *nx; c; c = nx) {
        nx = c->snext;
        conn_maybe_finalize(c);
    }
}


typedef struct {
    conn_t *c;
    const qr_req_hdr *rq;
    const uint8_t *pay;
    size_t len;
    int fd;
    uint64_t t_in, t_start;
    uint64_t charge_us;
} ctx_t;

static uint64_t queue_us(const ctx_t *x) { return x->t_start - x->t_in; }

static void op_hello(ctx_t *x)
{
    qr_hello_req q;
    if (x->len != sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "hello: bad length");
    memcpy(&q, x->pay, sizeof q);
    if (q.proto != QR_PROTO_VERSION)
        return reply_err(x->c, x->rq, QR_E_VERSION, 0, "protocol %u here, %u asked for", (unsigned)QR_PROTO_VERSION, q.proto);
    qr_hello_rep r;
    memset(&r, 0, sizeof r);
    r.proto = QR_PROTO_VERSION;
    r.qn_version = (uint32_t)qn_version();
    r.pid = (uint32_t)getpid();
    r.uid = (uint32_t)G.uid;
    r.threads = (uint32_t)qn_max_threads();
    r.max_clients = (uint32_t)G.max_clients;
    r.max_bytes = G.max_bytes;
    r.max_query_bytes = G.max_query_bytes;
    r.max_streams = QR_MAX_STREAMS;
    r.max_outstanding = QR_MAX_OUTSTANDING;
    reply(x->c, x->rq, QR_OK, 0, &r, sizeof r, NULL, 0);
}

static int mul_ovf(uint64_t a, uint64_t b, uint64_t *r) { return __builtin_mul_overflow(a, b, r); }
static int add_ovf(uint64_t a, uint64_t b, uint64_t *r) { return __builtin_add_overflow(a, b, r); }

static void op_map(ctx_t *x)
{
    qr_map_req q;
    if (x->len < sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "map: short request");
    memcpy(&q, x->pay, sizeof q);
    const int with_fd = (x->rq->flags & QR_F_FD) != 0;
    if ((uint64_t)q.name_len + q.path_len + sizeof q != x->len) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "map: bad length");
    const char *name = (const char *)x->pay + sizeof q, *path = name + q.name_len;
    if (q.name_len && !name_ok(name, q.name_len)) return reply_err(x->c, x->rq, QR_E_ARG, 0, "map: bad name");
    if (with_fd ? q.path_len != 0 : (q.path_len == 0 || q.path_len > 4095 || memchr(path, 0, q.path_len)))
        return reply_err(x->c, x->rq, QR_E_ARG, 0, with_fd ? "map: a path and a descriptor were both given" : "map: need a path (1 to 4095 bytes) or a descriptor");
    if (with_fd && x->fd < 0) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "map: the descriptor did not arrive");
    if (q.name_len && obj_by_name(name, q.name_len)) return reply_err(x->c, x->rq, QR_E_EXISTS, 0, "map: the name is taken");
    if (G.nobjs >= QR_MAX_OBJECTS) return reply_err(x->c, x->rq, QR_E_LIMIT, 0, "map: %d objects is the limit", QR_MAX_OBJECTS);

    const int is_buf = q.kind == QR_MAP_BUFFER;
    if (q.kind != QR_MAP_MATRIX && !is_buf) return reply_err(x->c, x->rq, QR_E_ARG, 0, "map: unknown kind");
    if (is_buf && (q.dtype != 1 || q.n != 1 || q.lda != 1)) return reply_err(x->c, x->rq, QR_E_ARG, 0, "map: a buffer is float64 with n = lda = 1");
    if (q.dtype > 1) return reply_err(x->c, x->rq, QR_E_ARG, 0, "map: dtype must be 0 (float32) or 1 (float64)");
    const uint64_t es = q.dtype == 0 ? 4 : 8;
    if (q.m < 1 || q.n < 1 || q.lda < q.n || q.m > ((int64_t)1 << 40) || q.lda > ((int64_t)1 << 31) || q.offset < 0 || (uint64_t)q.offset % es)
        return reply_err(x->c, x->rq, QR_E_ARG, 0, "map: bad shape or offset");
    uint64_t span;
    if (mul_ovf((uint64_t)(q.m - 1), (uint64_t)q.lda, &span) || add_ovf(span, (uint64_t)q.n, &span) || mul_ovf(span, es, &span) ||
        add_ovf(span, (uint64_t)q.offset, &span))
        return reply_err(x->c, x->rq, QR_E_ARG, 0, "map: shape overflows");

    int fd = -1;
    if (with_fd) {
        fd = x->fd;
        x->fd = -1;
    } else {
        char p[4096];
        memcpy(p, path, q.path_len);
        p[q.path_len] = 0;
        fd = open(p, O_RDONLY | O_CLOEXEC | O_NOCTTY | O_NONBLOCK);
        if (fd < 0) return reply_err(x->c, x->rq, QR_E_FILE, 0, "map: cannot open the file: %s", strerror(errno));
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return reply_err(x->c, x->rq, QR_E_FILE, 0, "map: not a regular file");
    }
    if ((uint64_t)st.st_size < span) {
        close(fd);
        return reply_err(x->c, x->rq, QR_E_FILE, 0, "map: the file has %llu bytes, %llu are needed", (unsigned long long)st.st_size,
                         (unsigned long long)span);
    }
    const int seals = fcntl(fd, F_GET_SEALS);
    if (seals >= 0 && !(seals & F_SEAL_SHRINK)) {
        close(fd);
        return reply_err(x->c, x->rq, QR_E_FILE, 0, "map: a memfd must carry F_SEAL_SHRINK (a shrinking file would kill the server with SIGBUS)");
    }
    const uint64_t pg = (uint64_t)sysconf(_SC_PAGESIZE), mo = (uint64_t)q.offset & ~(pg - 1), delta = (uint64_t)q.offset - mo;
    const uint64_t map_len = span - mo;
    void *map = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, (off_t)mo);
    if (map == MAP_FAILED) {
        const int e = errno;
        close(fd);
        return reply_err(x->c, x->rq, QR_E_NOMEM, 0, "map: mmap failed: %s", strerror(e));
    }
    obj_t *o = calloc(1, sizeof *o);
    if (!o) {
        munmap(map, map_len);
        close(fd);
        return reply_err(x->c, x->rq, QR_E_NOMEM, 0, "map: out of memory");
    }
    o->type = is_buf ? QR_OBJ_BUFFER : QR_OBJ_MATRIX;
    o->fd = fd;
    o->from_file = !with_fd;
    o->map = map;
    o->map_len = map_len;
    o->need_size = span;
    o->refs = 1;
    o->mat = (qn_matrix){(const char *)map + delta, q.m, q.n, q.lda, q.dtype == 0 ? QN_F32 : QN_F64};
    if (q.name_len) memcpy(o->name, name, q.name_len);
    else o->owner = x->c->id;
    G.bytes_mapped += map_len;
    obj_add(o);
    qr_map_rep r;
    memset(&r, 0, sizeof r);
    r.id = o->id;
    r.bytes = map_len;
    r.m = q.m;
    r.n = q.n;
    r.lda = q.lda;
    r.dtype = q.dtype;
    r.from_file = (uint32_t)o->from_file;
    reply(x->c, x->rq, QR_OK, 0, &r, sizeof r, NULL, 0);
}

static int backing_ok(const obj_t *o)
{
    struct stat st;
    return fstat(o->fd, &st) == 0 && (uint64_t)st.st_size >= o->need_size;
}

static void op_sampler_new(ctx_t *x)
{
    qr_sampler_req q;
    if (x->len < sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "sampler: short request");
    memcpy(&q, x->pay, sizeof q);
    if ((uint64_t)q.name_len + sizeof q != x->len) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "sampler: bad length");
    const char *name = (const char *)x->pay + sizeof q;
    if (q.name_len && !name_ok(name, q.name_len)) return reply_err(x->c, x->rq, QR_E_ARG, 0, "sampler: bad name");
    if (q.name_len && obj_by_name(name, q.name_len)) return reply_err(x->c, x->rq, QR_E_EXISTS, 0, "sampler: the name is taken");
    if (G.nobjs >= QR_MAX_OBJECTS) return reply_err(x->c, x->rq, QR_E_LIMIT, 0, "sampler: %d objects is the limit", QR_MAX_OBJECTS);
    obj_t *mo = obj_find(q.matrix_id);
    if (!mo || mo->type != QR_OBJ_MATRIX) return reply_err(x->c, x->rq, QR_E_NOTFOUND, 0, "sampler: no such matrix");
    if (!backing_ok(mo)) return reply_err(x->c, x->rq, QR_E_FILE, 0, "sampler: the matrix's file has become shorter");
    int64_t block = q.block_rows < 0 ? (mo->from_file ? qn_io_block_rows(&mo->mat) : 1) : (q.block_rows <= 1 ? 1 : q.block_rows);
    const int64_t min_draws = q.min_draws <= 0 ? 64 : q.min_draws;
    const uint64_t m = (uint64_t)mo->mat.m;
    const uint64_t bytes = 16 * m + (block > 1 ? 32 * m : 0);
    if (G.max_bytes && G.bytes_owned + bytes > G.max_bytes)
        return reply_err(x->c, x->rq, QR_E_LIMIT, 0, "sampler: %llu bytes would pass the limit of %llu (%llu in use)", (unsigned long long)bytes,
                         (unsigned long long)G.max_bytes, (unsigned long long)G.bytes_owned);
    obj_t *o = calloc(1, sizeof *o);
    if (!o) return reply_err(x->c, x->rq, QR_E_NOMEM, 0, "sampler: out of memory");
    const double t0 = now_s();
    const int rc = qn_sampler_new(&mo->mat, &o->s);
    const double build_s = now_s() - t0;
    if (rc != QN_OK) {
        free(o);
        return reply_err(x->c, x->rq, rc == QN_ERR_MEM ? QR_E_NOMEM : QR_E_QN, rc, "sampler: qn_sampler_new failed (%d)", rc);
    }
    o->type = QR_OBJ_SAMPLER;
    o->fd = -1;
    o->matrix = mo;
    mo->refs++;
    o->block_rows = block;
    o->min_draws = min_draws;
    o->bytes = bytes;
    uint64_t seed = 0;
    if (getrandom(&seed, sizeof seed, 0) != (ssize_t)sizeof seed) seed = now_us() ^ (uint64_t)getpid();
    qn_rng_seed(&o->stream, seed);
    if (q.name_len) memcpy(o->name, name, q.name_len);
    else o->owner = x->c->id;
    G.bytes_owned += bytes;
    G.builds++;
    obj_add(o);
    qr_sampler_rep r;
    memset(&r, 0, sizeof r);
    r.id = o->id;
    r.fro_sq = qn_sampler_fro_sq(o->s);
    r.build_s = build_s;
    r.bytes = bytes;
    r.block_rows = block;
    r.min_draws = min_draws;
    r.m = mo->mat.m;
    r.n = mo->mat.n;
    r.queue_us = queue_us(x);
    reply(x->c, x->rq, QR_OK, 0, &r, sizeof r, NULL, 0);
}

static void fill_info(const obj_t *o, qr_lookup_rep *r)
{
    memset(r, 0, sizeof *r);
    r->id = o->id;
    r->type = (uint32_t)o->type;
    const qn_matrix *a = o->type == QR_OBJ_SAMPLER ? &o->matrix->mat : &o->mat;
    r->dtype = a->dtype == QN_F32 ? 0u : 1u;
    r->m = a->m;
    r->n = a->n;
    r->lda = a->lda;
    if (o->type == QR_OBJ_SAMPLER) {
        r->bytes = o->bytes;
        r->block_rows = o->block_rows;
        r->min_draws = o->min_draws;
        r->fro_sq = qn_sampler_fro_sq(o->s);
    } else {
        r->bytes = o->map_len;
    }
}

static void op_lookup(ctx_t *x)
{
    qr_lookup_req q;
    if (x->len < sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "lookup: short request");
    memcpy(&q, x->pay, sizeof q);
    if ((uint64_t)q.name_len + sizeof q != x->len || !name_ok((const char *)x->pay + sizeof q, q.name_len))
        return reply_err(x->c, x->rq, QR_E_ARG, 0, "lookup: bad name");
    obj_t *o = obj_by_name((const char *)x->pay + sizeof q, q.name_len);
    if (!o) return reply_err(x->c, x->rq, QR_E_NOTFOUND, 0, "lookup: no object with that name");
    qr_lookup_rep r;
    fill_info(o, &r);
    reply(x->c, x->rq, QR_OK, 0, &r, sizeof r, NULL, 0);
}

static void op_free(ctx_t *x)
{
    qr_free_req q;
    if (x->len != sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "free: bad length");
    memcpy(&q, x->pay, sizeof q);
    obj_t *o = obj_find(q.id);
    if (!o) return reply_err(x->c, x->rq, QR_E_NOTFOUND, 0, "free: no such object");
    obj_release(o);
    reply(x->c, x->rq, QR_OK, 0, NULL, 0, NULL, 0);
}

static void verdict(const qn_check *ck, double tol, double z, double loss_tol, double margin, int64_t rows, int32_t *trusted, double *upper,
                    int64_t *need)
{
    *trusted = qn_check_trusted(ck, tol, z, loss_tol);
    *upper = qn_check_loss_upper(ck, z);
    *need = qn_check_rows_needed(ck, rows, tol, z, margin, loss_tol);
}

static void op_query(ctx_t *x)
{
    qr_query_req q;
    if (x->len != sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "query: bad length");
    memcpy(&q, x->pay, sizeof q);
    obj_t *so = obj_find(q.sampler_id), *bo = obj_find(q.buffer_id);
    if (!so || so->type != QR_OBJ_SAMPLER) return reply_err(x->c, x->rq, QR_E_NOTFOUND, 0, "query: no such sampler");
    if (!bo || bo->type != QR_OBJ_BUFFER) return reply_err(x->c, x->rq, QR_E_NOTFOUND, 0, "query: no such target buffer");
    const qn_matrix *a = &so->matrix->mat;
    if (bo->mat.m != a->m) return reply_err(x->c, x->rq, QR_E_ARG, 0, "query: the target has %lld entries, the matrix %lld rows", (long long)bo->mat.m, (long long)a->m);
    const int64_t n = a->n;
    if (q.k < 1 || q.k > n) return reply_err(x->c, x->rq, QR_E_ARG, 0, "query: k must be in [1, %lld]", (long long)n);
    const int64_t lim = (int64_t)1 << 31;
    if (q.rows < 1 || q.rows > lim || q.solve_rows > lim || q.val_rows > lim || q.method < 0 || q.method > 2)
        return reply_err(x->c, x->rq, QR_E_ARG, 0, "query: rows, solve_rows, val_rows or method out of range");
    const int64_t solve_rows = q.solve_rows > 0 ? q.solve_rows : q.rows, val_rows = q.val_rows > 0 ? q.val_rows : (q.rows > 512 ? q.rows : 512);
    const double est = ((double)q.rows + (double)solve_rows + (double)val_rows) * (double)n * 8.0 + 4.0 * (double)n * (double)n * 8.0;
    if (G.max_query_bytes && est > (double)G.max_query_bytes)
        return reply_err(x->c, x->rq, QR_E_LIMIT, 0, "query: about %.0f bytes of working memory, the limit is %llu", est, (unsigned long long)G.max_query_bytes);
    if (!backing_ok(so->matrix) || !backing_ok(bo)) return reply_err(x->c, x->rq, QR_E_FILE, 0, "query: a mapped file has become shorter");
    if (!(q.ridge >= 0.0) || !(q.ridge < 1e300)) return reply_err(x->c, x->rq, QR_E_ARG, 0, "query: ridge must be a finite number >= 0");

    qn_query_opts o;
    qn_query_opts_default(&o);
    o.solve_rows = q.solve_rows;
    o.val_rows = q.val_rows;
    if (q.shrink > 0) o.shrink = q.shrink;
    if (q.splits > 0) o.splits = q.splits;
    o.ridge = q.ridge;
    o.method = (qn_method)q.method;
    o.allow_fused = (q.qflags & QR_Q_FUSED) != 0;
    o.block_rows = so->block_rows;
    o.min_draws = so->min_draws;
    qn_rng local;
    qn_rng *rng = &so->stream;
    if (!(q.qflags & QR_Q_STREAM)) {
        qn_rng_seed(&local, q.seed);
        rng = &local;
    }
    const size_t xbytes = (size_t)n * sizeof(double);
    qr_query_rep *rep = malloc(sizeof *rep + xbytes);
    if (!rep) return reply_err(x->c, x->rq, QR_E_NOMEM, 0, "query: out of memory");
    memset(rep, 0, sizeof *rep);
    double *xv = (double *)(rep + 1);
    _Static_assert(QR_STAGES == QN_STAGES, "stage count");
    if (q.qflags & QR_Q_PROFILE) o.profile = rep->stages;
    qn_check ck;
    memset(&ck, 0, sizeof ck);
    const int rc = qn_query(so->s, (const double *)bo->mat.data, q.k, q.rows, &o, rng, xv, &ck);
    const uint64_t t_end = now_us();
    G.queries++;
    if (rc != QN_OK) {
        free(rep);
        return reply_err(x->c, x->rq, rc == QN_ERR_MEM ? QR_E_NOMEM : QR_E_QN, rc, "query: qn_query failed (%d)", rc);
    }
    rep->queue_us = queue_us(x);
    rep->exec_us = t_end - x->t_start;
    rep->start_us = x->t_start;
    x->charge_us = rep->exec_us;
    rep->spread = ck.spread;
    rep->spread_se = ck.spread_se;
    rep->rel_residual = ck.rel_residual;
    rep->excess = ck.excess;
    rep->excess_se = ck.excess_se;
    rep->loss_sd = ck.loss_sd;
    rep->shrink = ck.shrink;
    rep->splits = ck.splits;
    rep->val_draws = ck.val_draws;
    rep->route = ck.route;
    verdict(&ck, q.tol, q.z, q.loss_tol, q.margin, q.rows, &rep->trusted, &rep->loss_upper, &rep->rows_needed);
    rep->n = n;
    reply(x->c, x->rq, QR_OK, 0, rep, sizeof *rep + xbytes, NULL, 0);
    free(rep);
}

static void op_exact(ctx_t *x)
{
    qr_exact_req q;
    if (x->len != sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "exact: bad length");
    memcpy(&q, x->pay, sizeof q);
    obj_t *mo = obj_find(q.matrix_id), *bo = obj_find(q.buffer_id);
    if (!mo || mo->type != QR_OBJ_MATRIX) return reply_err(x->c, x->rq, QR_E_NOTFOUND, 0, "exact: no such matrix");
    if (!bo || bo->type != QR_OBJ_BUFFER) return reply_err(x->c, x->rq, QR_E_NOTFOUND, 0, "exact: no such target buffer");
    if (bo->mat.m != mo->mat.m) return reply_err(x->c, x->rq, QR_E_ARG, 0, "exact: the target and the matrix differ in length");
    const int64_t n = mo->mat.n;
    if (q.k < 1 || q.k > n || !(q.ridge >= 0.0) || !(q.ridge < 1e300)) return reply_err(x->c, x->rq, QR_E_ARG, 0, "exact: bad k or ridge");
    if (G.max_query_bytes && 8.0 * (double)n * (double)n * 4.0 > (double)G.max_query_bytes)
        return reply_err(x->c, x->rq, QR_E_LIMIT, 0, "exact: n = %lld is over the limit", (long long)n);
    if (!backing_ok(mo) || !backing_ok(bo)) return reply_err(x->c, x->rq, QR_E_FILE, 0, "exact: a mapped file has become shorter");
    const size_t xbytes = (size_t)n * sizeof(double);
    qr_exact_rep *rep = malloc(sizeof *rep + xbytes);
    if (!rep) return reply_err(x->c, x->rq, QR_E_NOMEM, 0, "exact: out of memory");
    memset(rep, 0, sizeof *rep);
    const int rc = qn_solve_exact(&mo->mat, (const double *)bo->mat.data, q.k, q.ridge, (double *)(rep + 1));
    G.exacts++;
    if (rc != QN_OK) {
        free(rep);
        return reply_err(x->c, x->rq, rc == QN_ERR_MEM ? QR_E_NOMEM : QR_E_QN, rc, "exact: qn_solve_exact failed (%d)", rc);
    }
    rep->queue_us = queue_us(x);
    rep->exec_us = now_us() - x->t_start;
    x->charge_us = rep->exec_us;
    rep->n = n;
    reply(x->c, x->rq, QR_OK, 0, rep, sizeof *rep + xbytes, NULL, 0);
    free(rep);
}

static void op_check_eval(ctx_t *x)
{
    qr_check_req q;
    if (x->len != sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "check: bad length");
    memcpy(&q, x->pay, sizeof q);
    qn_check ck;
    memset(&ck, 0, sizeof ck);
    ck.spread = q.spread;
    ck.spread_se = q.spread_se;
    ck.rel_residual = q.rel_residual;
    ck.excess = q.excess;
    ck.excess_se = q.excess_se;
    ck.loss_sd = q.loss_sd;
    ck.shrink = q.shrink;
    ck.splits = q.splits;
    ck.val_draws = q.val_draws;
    ck.route = q.route;
    qr_check_rep r;
    memset(&r, 0, sizeof r);
    verdict(&ck, q.tol, q.z, q.loss_tol, q.margin, q.rows, &r.trusted, &r.loss_upper, &r.rows_needed);
    reply(x->c, x->rq, QR_OK, 0, &r, sizeof r, NULL, 0);
}

static void op_stream_new(ctx_t *x)
{
    qr_stream_req q;
    if (x->len != sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "stream: bad length");
    memcpy(&q, x->pay, sizeof q);
    if (q.weight > QR_MAX_WEIGHT) return reply_err(x->c, x->rq, QR_E_ARG, 0, "stream: the weight must be 1 to %d", QR_MAX_WEIGHT);
    conn_t *c = x->c;
    int slot = -1;
    for (int i = 1; i < NSLOT && slot < 0; i++)
        if (!c->st[i].used) slot = i;
    if (slot < 0) return reply_err(x->c, x->rq, QR_E_LIMIT, 0, "stream: %d streams is the limit", QR_MAX_STREAMS);
    c->st[slot] = (stream_t){.id = c->next_stream++, .used = 1, .weight = q.weight ? (int)q.weight : 1, .vt = c->svt_now};
    qr_stream_rep r = {c->st[slot].id, 0};
    reply(x->c, x->rq, QR_OK, 0, &r, sizeof r, NULL, 0);
}

static void op_stream_free(ctx_t *x)
{
    qr_stream_free_req q;
    if (x->len != sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "stream free: bad length");
    memcpy(&q, x->pay, sizeof q);
    if (q.stream == 0) return reply_err(x->c, x->rq, QR_E_ARG, 0, "stream free: stream 0 cannot be freed");
    stream_t *s = find_stream(x->c, q.stream);
    if (!s) return reply_err(x->c, x->rq, QR_E_STREAM, 0, "stream free: no stream %u", q.stream);
    if (s->queued) return reply_err(x->c, x->rq, QR_E_BUSY, 0, "stream free: %u requests are still queued on it", s->queued);
    s->used = 0;
    reply(x->c, x->rq, QR_OK, 0, NULL, 0, NULL, 0);
}

static void op_cancel(ctx_t *x)
{
    qr_cancel_req q;
    if (x->len != sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "cancel: bad length");
    memcpy(&q, x->pay, sizeof q);
    conn_t *c = x->c;
    qr_cancel_rep r = {0, 0};
    for (int i = 0; i < NSLOT && !r.cancelled; i++) {
        stream_t *s = &c->st[i];
        job_t *prev = NULL;
        for (job_t *j = s->head; j; prev = j, j = j->next) {
            if (j->hdr.seq != q.seq) continue;
            unqueue(c, s, prev, j);
            reply_err(c, &j->hdr, QR_E_CANCELLED, 0, "cancelled before it started");
            G.cancelled++;
            job_done(j);
            r.cancelled = 1;
            break;
        }
    }
    reply(x->c, x->rq, QR_OK, 0, &r, sizeof r, NULL, 0);
}

static int cmp_info(const void *a, const void *b)
{
    const uint64_t x = ((const qr_obj_info *)a)->id, y = ((const qr_obj_info *)b)->id;
    return x < y ? -1 : x > y;
}

static void op_status(ctx_t *x)
{
    qr_status_req q;
    if (x->len != sizeof q) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "status: bad length");
    memcpy(&q, x->pay, sizeof q);
    const uint32_t cap = q.max_list > 1024 ? 1024 : q.max_list;
    qr_status_rep r;
    memset(&r, 0, sizeof r);
    r.proto = QR_PROTO_VERSION;
    r.qn_version = (uint32_t)qn_version();
    r.pid = (uint32_t)getpid();
    r.uid = (uint32_t)G.uid;
    r.threads = (uint32_t)qn_max_threads();
    r.max_clients = (uint32_t)G.max_clients;
    r.uptime_us = now_us() - G.t_start;
    r.queries = G.queries;
    r.builds = G.builds;
    r.exacts = G.exacts;
    r.clients_now = atomic_load(&G.clients_now);
    r.clients_total = atomic_load(&G.clients_total);
    r.objects = G.nobjs;
    r.bytes_owned = G.bytes_owned;
    r.bytes_mapped = G.bytes_mapped;
    r.max_bytes = G.max_bytes;
    r.busy_us = G.busy_us;
    r.max_query_bytes = G.max_query_bytes;
    r.jobs_cancelled = G.cancelled;
    r.jobs_expired = G.expired;
    r.jobs_discarded = G.discarded;
    for (const conn_t *c = G.conns; c; c = c->snext)
        for (int i = 1; i < NSLOT; i++) r.streams_now += c->st[i].used ? 1u : 0u;
    qr_obj_info *list = cap ? calloc(cap, sizeof *list) : NULL;
    uint32_t nl = 0;
    if (cap && !list) return reply_err(x->c, x->rq, QR_E_NOMEM, 0, "status: out of memory");
    for (int b = 0; b < OBJ_BUCKETS && nl < cap; b++)
        for (obj_t *o = G.tab[b]; o && nl < cap; o = o->next) {
            if (!o->visible) continue;
            qr_obj_info *e = &list[nl++];
            e->id = o->id;
            e->type = (uint32_t)o->type;
            const qn_matrix *a = o->type == QR_OBJ_SAMPLER ? &o->matrix->mat : &o->mat;
            e->dtype = a->dtype == QN_F32 ? 0u : 1u;
            e->m = a->m;
            e->n = a->n;
            e->bytes = o->type == QR_OBJ_SAMPLER ? o->bytes : o->map_len;
            e->refs = (uint32_t)(o->type == QR_OBJ_MATRIX ? o->refs : 1);
            e->flags = (o->name[0] ? QR_OBJF_NAMED : 0u) | (o->from_file ? QR_OBJF_FILE : 0u);
            memcpy(e->name, o->name, sizeof e->name);
        }
    if (nl) qsort(list, nl, sizeof *list, cmp_info);
    r.nlist = nl;
    r.truncated = G.nobjs > nl;
    reply(x->c, x->rq, QR_OK, 0, &r, sizeof r, list, (size_t)nl * sizeof *list);
    free(list);
}

static void dispatch(ctx_t *x)
{
    const int fd_ok = x->rq->op == QR_OP_MAP;
    if (x->fd >= 0 && !fd_ok) {
        close(x->fd);
        x->fd = -1;
    }
    if ((x->rq->flags & QR_F_FD) && !fd_ok) return reply_err(x->c, x->rq, QR_E_PROTO, 0, "this operation takes no descriptor");
    switch (x->rq->op) {
    case QR_OP_HELLO: op_hello(x); break;
    case QR_OP_PING: reply(x->c, x->rq, QR_OK, 0, NULL, 0, NULL, 0); break;
    case QR_OP_STATUS: op_status(x); break;
    case QR_OP_MAP: op_map(x); break;
    case QR_OP_SAMPLER_NEW: op_sampler_new(x); break;
    case QR_OP_LOOKUP: op_lookup(x); break;
    case QR_OP_FREE: op_free(x); break;
    case QR_OP_QUERY: op_query(x); break;
    case QR_OP_EXACT: op_exact(x); break;
    case QR_OP_CHECK_EVAL: op_check_eval(x); break;
    case QR_OP_STREAM_NEW: op_stream_new(x); break;
    case QR_OP_STREAM_FREE: op_stream_free(x); break;
    case QR_OP_CANCEL: op_cancel(x); break;
    case QR_OP_SHUTDOWN:
        reply(x->c, x->rq, QR_OK, 0, NULL, 0, NULL, 0);
        pthread_mutex_lock(&G.qmu);
        G.stop = 1;
        pthread_mutex_unlock(&G.qmu);
        wake_io();
        break;
    default: reply_err(x->c, x->rq, QR_E_UNSUPPORTED, 0, "unknown operation %u", (unsigned)x->rq->op); break;
    }
    if (x->fd >= 0) close(x->fd);
    x->fd = -1;
}


static void wake_io(void)
{
    const uint64_t one = 1;
    ssize_t r = write(G.wake_fd, &one, sizeof one);
    (void)r;
}

static void job_push(job_t *j)
{
    pthread_mutex_lock(&G.qmu);
    j->next = NULL;
    if (G.qtail) G.qtail->next = j;
    else G.qhead = j;
    G.qtail = j;
    pthread_cond_signal(&G.qcv);
    pthread_mutex_unlock(&G.qmu);
}

static uint64_t run_op(job_t *j, uint64_t t_start)
{
    ctx_t x = {j->c, &j->hdr, j->pay, j->hdr.len, j->pfd, j->t_in, t_start, 0};
    dispatch(&x);
    j->pfd = -1;
    return x.charge_us;
}

static void run_job(job_t *j)
{
    stream_t *s = j->s;
    const uint64_t t_start = now_us();
    const uint64_t charge_us = run_op(j, t_start);
    uint64_t dt = now_us() - t_start;
    G.busy_us += dt;
    if (charge_us) dt = charge_us;
    if (dt < 1) dt = 1;
    j->c->vt += (double)dt;
    s->vt += (double)dt / (double)s->weight;
}

static void admit(job_t *j, int stopping)
{
    conn_t *c = j->c;
    if (j->close_conn) {
        sched_add(c);
        c->closing = 1;
        discard_queries(c);
        conn_maybe_finalize(c);
        free(j);
        return;
    }
    if (stopping) return job_done(j);
    sched_add(c);
    const uint16_t op = j->hdr.op;
    if (op == QR_OP_CANCEL || op == QR_OP_STREAM_NEW || op == QR_OP_STREAM_FREE) {
        run_op(j, now_us());
        return job_done(j);
    }
    stream_t *s = find_stream(c, j->hdr.stream);
    if (!s) {
        reply_err(c, &j->hdr, QR_E_STREAM, 0, "no stream %u on this connection", (unsigned)j->hdr.stream);
        return job_done(j);
    }
    enqueue(c, s, j);
}

static void *exec_main(void *arg)
{
    (void)arg;
    qn_set_threads(G.threads);
    for (;;) {
        pthread_mutex_lock(&G.qmu);
        while (!G.qhead && !G.stop && !G.nqueued) pthread_cond_wait(&G.qcv, &G.qmu);
        job_t *in = G.qhead;
        G.qhead = G.qtail = NULL;
        const int stopping = G.stop;
        pthread_mutex_unlock(&G.qmu);
        for (job_t *j = in, *nx; j; j = nx) {
            nx = j->next;
            admit(j, stopping);
        }
        if (stopping) {
            drain_all();
            if (!in) break;
            continue;
        }
        reap(now_us());
        job_t *j = pick();
        if (!j) continue;
        conn_t *c = j->c;
        run_job(j);
        job_done(j);
        conn_maybe_finalize(c);
    }
    return NULL;
}


static volatile sig_atomic_t g_signal;
static void on_signal(int s)
{
    g_signal = s;
    wake_io();
}

typedef struct {
    struct pollfd *pf;
    conn_t **c;
    int n, cap;
} pollset_t;

static int is_stopping(void)
{
    pthread_mutex_lock(&G.qmu);
    const int s = G.stop;
    pthread_mutex_unlock(&G.qmu);
    return s;
}

static ssize_t recv_some(conn_t *c, void *dst, size_t want)
{
    union {
        char buf[CMSG_SPACE(MAX_CONN_FDS * sizeof(int))];
        struct cmsghdr align;
    } ctl;
    struct iovec iov = {dst, want};
    struct msghdr mh;
    memset(&mh, 0, sizeof mh);
    mh.msg_iov = &iov;
    mh.msg_iovlen = 1;
    mh.msg_control = ctl.buf;
    mh.msg_controllen = sizeof ctl.buf;
    ssize_t r;
    do r = recvmsg(c->fd, &mh, MSG_DONTWAIT | MSG_CMSG_CLOEXEC);
    while (r < 0 && errno == EINTR);
    if (r < 0) return errno == EAGAIN || errno == EWOULDBLOCK ? -1 : -2;
    for (struct cmsghdr *cm = CMSG_FIRSTHDR(&mh); cm; cm = CMSG_NXTHDR(&mh, cm)) {
        if (cm->cmsg_level != SOL_SOCKET || cm->cmsg_type != SCM_RIGHTS) continue;
        const int nfd = (int)((cm->cmsg_len - CMSG_LEN(0)) / sizeof(int));
        int fds[MAX_CONN_FDS];
        memcpy(fds, CMSG_DATA(cm), (size_t)nfd * sizeof(int));
        for (int i = 0; i < nfd; i++) {
            if (c->pfd < 0) c->pfd = fds[i];
            else close(fds[i]);
        }
    }
    if (mh.msg_flags & MSG_CTRUNC) return -2;
    return r;
}

static int read_conn(conn_t *c)
{
    for (int iter = 0; iter < 64; iter++) {
        if (atomic_load(&c->pending) >= MAX_PENDING) return 0;
        if (!c->have_hdr) {
            ssize_t r = recv_some(c, (char *)&c->hdr + c->got, sizeof c->hdr - c->got);
            if (r == -1) return 0;
            if (r <= 0) return -1;
            c->got += (size_t)r;
            if (c->got < sizeof c->hdr) continue;
            if (c->hdr.magic != QR_MAGIC || c->hdr.len > QR_MAX_PAYLOAD) return -1;
            c->have_hdr = 1;
            c->got = 0;
            c->pay = c->hdr.len ? malloc(c->hdr.len) : NULL;
            if (c->hdr.len && !c->pay) return -1;
        }
        while (c->got < c->hdr.len) {
            ssize_t r = recv_some(c, c->pay + c->got, c->hdr.len - c->got);
            if (r == -1) return 0;
            if (r <= 0) return -1;
            c->got += (size_t)r;
        }
        job_t *j = calloc(1, sizeof *j);
        if (!j) return -1;
        j->c = c;
        j->hdr = c->hdr;
        j->pay = c->pay;
        j->pfd = c->pfd;
        j->t_in = now_us();
        j->deadline_us = (uint64_t)c->hdr.deadline_ms * 1000u;
        c->pay = NULL;
        c->pfd = -1;
        c->have_hdr = 0;
        c->got = 0;
        atomic_fetch_add(&c->pending, 1);
        job_push(j);
    }
    return 0;
}

static void drop_conn(pollset_t *ps, int i)
{
    conn_t *c = ps->c[i];
    free(c->pay);
    if (c->pfd >= 0) close(c->pfd);
    ps->c[i] = ps->c[ps->n - 1];
    ps->n--;
    job_t *j = calloc(1, sizeof *j);
    if (!j) return;
    j->c = c;
    j->close_conn = 1;
    j->pfd = -1;
    job_push(j);
}

static int peer_ok(int fd)
{
    struct ucred cr;
    socklen_t len = sizeof cr;
    return getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cr, &len) == 0 && cr.uid == G.uid;
}

static int listen_on(const char *path, int *lock_fd)
{
    struct sockaddr_un sa;
    if (strlen(path) >= sizeof sa.sun_path) {
        fprintf(stderr, "qernel-runtime: the socket path is longer than %zu bytes\n", sizeof sa.sun_path - 1);
        return -1;
    }
    char dir[sizeof sa.sun_path + 8];
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash && slash != dir) {
        *slash = 0;
        struct stat st;
        if (lstat(dir, &st) != 0) {
            if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
                fprintf(stderr, "qernel-runtime: cannot create %s: %s\n", dir, strerror(errno));
                return -1;
            }
        } else if (!S_ISDIR(st.st_mode) || st.st_uid != G.uid) {
            fprintf(stderr, "qernel-runtime: %s is not a directory of yours\n", dir);
            return -1;
        }
    }
    char lockp[sizeof sa.sun_path + 8];
    snprintf(lockp, sizeof lockp, "%s.lock", path);
    *lock_fd = open(lockp, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (*lock_fd < 0 || flock(*lock_fd, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "qernel-runtime: another server holds %s (or it cannot be opened: %s)\n", lockp, strerror(errno));
        return -1;
    }
    struct stat st;
    if (lstat(path, &st) == 0) {
        if (!S_ISSOCK(st.st_mode) || st.st_uid != G.uid) {
            fprintf(stderr, "qernel-runtime: %s exists and is not a socket of yours\n", path);
            return -1;
        }
        unlink(path);
    }
    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) return -1;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    strcpy(sa.sun_path, path);
    const mode_t old = umask(077);
    const int rc = bind(fd, (struct sockaddr *)&sa, sizeof sa);
    umask(old);
    if (rc != 0 || listen(fd, 64) != 0) {
        fprintf(stderr, "qernel-runtime: cannot listen on %s: %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }
    return fd;
}

static uint64_t parse_bytes(const char *s)
{
    char *end;
    const double v = strtod(s, &end);
    double mul = 1;
    if (*end == 'k' || *end == 'K') mul = 1024.0;
    else if (*end == 'm' || *end == 'M') mul = 1048576.0;
    else if (*end == 'g' || *end == 'G') mul = 1073741824.0;
    else if (*end != 0) return (uint64_t)-1;
    return v < 0 || !(v == v) ? (uint64_t)-1 : (uint64_t)(v * mul);
}

static void usage(void)
{
    puts("usage: qernel-runtime [--socket PATH] [--threads N] [--max-bytes N[K|M|G]] [--max-query-bytes N[K|M|G]]\n"
         "                      [--max-clients N] [--idle-exit SECONDS] [--quiet]\n"
         "Serves qernel samplers over a Unix socket (default: $QERNEL_RUNTIME_SOCKET, else $XDG_RUNTIME_DIR/qernel/runtime.sock,\n"
         "else /tmp/qernel-<uid>/runtime.sock). --max-bytes limits what the samplers may hold in memory (0: no limit);\n"
         "--idle-exit stops the server after that many seconds without a connected client.");
}

int main(int argc, char **argv)
{
    G.uid = geteuid();
    G.max_clients = DEFAULT_MAX_CLIENTS;
    G.max_query_bytes = DEFAULT_MAX_QUERY_BYTES;
    pthread_mutex_init(&G.qmu, NULL);
    pthread_cond_init(&G.qcv, NULL);
    int have_sock = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) return usage(), 0;
        else if (!strcmp(a, "--version")) return printf("qernel-runtime protocol %d, qernel %d\n", QR_PROTO_VERSION, qn_version()), 0;
        else if (!strcmp(a, "--quiet")) g_quiet = 1;
        else if (!v) return fprintf(stderr, "qernel-runtime: %s needs a value\n", a), 2;
        else if (!strcmp(a, "--socket")) {
            if (strlen(v) >= sizeof G.sock_path) return fprintf(stderr, "qernel-runtime: socket path too long\n"), 2;
            strcpy(G.sock_path, v), have_sock = 1, i++;
        } else if (!strcmp(a, "--threads")) G.threads = atoi(v), i++;
        else if (!strcmp(a, "--max-clients")) G.max_clients = atoi(v), i++;
        else if (!strcmp(a, "--idle-exit")) G.idle_exit_s = atof(v), i++;
        else if (!strcmp(a, "--max-bytes") || !strcmp(a, "--max-query-bytes")) {
            const uint64_t b = parse_bytes(v);
            if (b == (uint64_t)-1) return fprintf(stderr, "qernel-runtime: bad size '%s'\n", v), 2;
            if (a[6] == 'b') G.max_bytes = b;
            else G.max_query_bytes = b;
            i++;
        } else return fprintf(stderr, "qernel-runtime: unknown option %s (try --help)\n", a), 2;
    }
    if (G.max_clients < 1 || G.max_clients > 4096 || G.threads < 0) return fprintf(stderr, "qernel-runtime: bad --max-clients or --threads\n"), 2;
    if (!have_sock && qr_default_socket_path(G.sock_path, sizeof G.sock_path) != 0) return fprintf(stderr, "qernel-runtime: default socket path too long\n"), 2;

    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < rl.rlim_max) {
        rl.rlim_cur = rl.rlim_max;
        setrlimit(RLIMIT_NOFILE, &rl);
    }
    signal(SIGPIPE, SIG_IGN);
    G.wake_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (G.wake_fd < 0) return perror("eventfd"), 1;
    int lock_fd = -1;
    const int lfd = listen_on(G.sock_path, &lock_fd);
    if (lfd < 0) return 1;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);

    G.t_start = now_us();
    pthread_t th;
    if (pthread_create(&th, NULL, exec_main, NULL) != 0) return perror("pthread_create"), 1;
    logf_("listening on %s (protocol %d, qernel %d, %d threads)", G.sock_path, QR_PROTO_VERSION, qn_version(), G.threads ? G.threads : qn_max_threads());
    printf("listening %s\n", G.sock_path);
    fflush(stdout);

    pollset_t ps = {0};
    ps.cap = 16;
    ps.pf = calloc((size_t)ps.cap + 2, sizeof *ps.pf);
    ps.c = calloc((size_t)ps.cap + 2, sizeof *ps.c);
    if (!ps.pf || !ps.c) return perror("calloc"), 1;
    uint64_t last_client_us = now_us();
    uint64_t next_conn_id = 0;
    for (;;) {
        struct pollfd *pf = ps.pf;
        pf[0] = (struct pollfd){lfd, POLLIN, 0};
        pf[1] = (struct pollfd){G.wake_fd, POLLIN, 0};
        for (int i = 0; i < ps.n; i++)
            pf[2 + i] = (struct pollfd){atomic_load(&ps.c[i]->pending) >= MAX_PENDING ? -1 : ps.c[i]->fd, POLLIN, 0};
        const int timeout = G.idle_exit_s > 0 ? 250 : -1;
        const int pr = poll(pf, (nfds_t)ps.n + 2, timeout);
        if (pr < 0 && errno != EINTR) break;
        if (g_signal || is_stopping()) break;
        if (pr > 0) {
            if (pf[1].revents) {
                uint64_t d;
                ssize_t r = read(G.wake_fd, &d, sizeof d);
                (void)r;
            }
            for (int i = ps.n - 1; i >= 0; i--) {
                if (!(pf[2 + i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
                if (read_conn(ps.c[i]) != 0) drop_conn(&ps, i);
            }
            if (pf[0].revents & POLLIN) {
                for (;;) {
                    const int cfd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
                    if (cfd < 0) break;
                    if (!peer_ok(cfd) || (int)atomic_load(&G.clients_now) >= G.max_clients) {
                        close(cfd);
                        continue;
                    }
                    struct timeval tv = {10, 0};
                    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
                    conn_t *c = calloc(1, sizeof *c);
                    if (!c) {
                        close(cfd);
                        continue;
                    }
                    c->fd = cfd;
                    c->id = ++next_conn_id;
                    c->pfd = -1;
                    if (ps.n == ps.cap) {
                        ps.cap *= 2;
                        struct pollfd *npf = realloc(ps.pf, ((size_t)ps.cap + 2) * sizeof *npf);
                        conn_t **nc = realloc(ps.c, ((size_t)ps.cap + 2) * sizeof *nc);
                        if (!npf || !nc) {
                            close(cfd);
                            free(c);
                            ps.cap /= 2;
                            continue;
                        }
                        ps.pf = npf;
                        ps.c = nc;
                    }
                    ps.c[ps.n++] = c;
                    atomic_fetch_add(&G.clients_now, 1);
                    atomic_fetch_add(&G.clients_total, 1);
                }
            }
        }
        if (G.idle_exit_s > 0) {
            if (ps.n > 0 || atomic_load(&G.clients_now) > 0) last_client_us = now_us();
            else if ((double)(now_us() - last_client_us) * 1e-6 >= G.idle_exit_s) {
                logf_("no client for %.1f s: exiting", G.idle_exit_s);
                break;
            }
        }
    }
    if (g_signal) logf_("signal %d: shutting down", (int)g_signal);
    pthread_mutex_lock(&G.qmu);
    G.stop = 1;
    pthread_cond_broadcast(&G.qcv);
    pthread_mutex_unlock(&G.qmu);
    pthread_join(th, NULL);
    for (int i = 0; i < ps.n; i++) {
        free(ps.c[i]->pay);
        if (ps.c[i]->pfd >= 0) close(ps.c[i]->pfd);
        close(ps.c[i]->fd);
        free(ps.c[i]);
    }
    objs_free_all();
    unlink(G.sock_path);
    close(lfd);
    close(lock_fd);
    free(ps.pf);
    free(ps.c);
    return 0;
}
