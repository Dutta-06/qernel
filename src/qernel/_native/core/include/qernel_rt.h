#ifndef QERNEL_RT_H
#define QERNEL_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QR_PROTO_VERSION 2
#define QR_MAGIC 0x32545251u
#define QR_MAX_PAYLOAD (64u << 10)
#define QR_NAME_MAX 63
#define QR_STAGES 8
#define QR_MAX_OBJECTS 4096
#define QR_MAX_STREAMS 16
#define QR_MAX_WEIGHT 8
#define QR_MAX_OUTSTANDING 32
#define QR_CONTROL_RESERVE 32

enum {
    QR_OK = 0,
    QR_E_IO = -1,
    QR_E_PROTO = -2,
    QR_E_ARG = -3,
    QR_E_NOTFOUND = -4,
    QR_E_EXISTS = -5,
    QR_E_NOMEM = -6,
    QR_E_LIMIT = -7,
    QR_E_FILE = -8,
    QR_E_QN = -9,
    QR_E_BUSY = -10,
    QR_E_UNSUPPORTED = -11,
    QR_E_VERSION = -12,
    QR_E_CLOSED = -13,
    QR_E_CANCELLED = -14,
    QR_E_DEADLINE = -15,
    QR_E_STREAM = -16
};

enum {
    QR_OP_HELLO = 1,
    QR_OP_PING = 2,
    QR_OP_STATUS = 3,
    QR_OP_MAP = 4,
    QR_OP_SAMPLER_NEW = 5,
    QR_OP_LOOKUP = 6,
    QR_OP_FREE = 7,
    QR_OP_QUERY = 8,
    QR_OP_EXACT = 9,
    QR_OP_CHECK_EVAL = 10,
    QR_OP_SHUTDOWN = 11,
    QR_OP_STREAM_NEW = 12,
    QR_OP_STREAM_FREE = 13,
    QR_OP_CANCEL = 14
};

enum { QR_F_FD = 1 };

enum { QR_OBJ_MATRIX = 1, QR_OBJ_BUFFER = 2, QR_OBJ_SAMPLER = 3 };
enum { QR_MAP_MATRIX = 1, QR_MAP_BUFFER = 2 };
enum { QR_OBJF_NAMED = 1, QR_OBJF_FILE = 2, QR_OBJF_FREED = 4 };
enum { QR_Q_FUSED = 1, QR_Q_PROFILE = 2, QR_Q_STREAM = 4 };

typedef struct {
    uint32_t magic;
    uint16_t op;
    uint16_t flags;
    uint32_t len;
    uint32_t seq;
    uint32_t stream;
    uint32_t deadline_ms;
} qr_req_hdr;

typedef struct {
    uint32_t magic;
    uint16_t op;
    uint16_t flags;
    uint32_t len;
    uint32_t seq;
    int32_t status;
    int32_t qn_status;
} qr_rep_hdr;

typedef struct {
    uint32_t proto, pid;
} qr_hello_req;

typedef struct {
    uint32_t proto, qn_version, pid, uid, threads, max_clients;
    uint64_t max_bytes;
    uint64_t max_query_bytes;
    uint32_t max_streams, max_outstanding;
} qr_hello_rep;

typedef struct {
    uint32_t kind, dtype;
    int64_t m, n, lda, offset;
    uint32_t name_len, path_len;
} qr_map_req;

typedef struct {
    uint64_t id;
    uint64_t bytes;
    int64_t m, n, lda;
    uint32_t dtype, from_file;
} qr_map_rep;

typedef struct {
    uint64_t matrix_id;
    int64_t block_rows, min_draws;
    uint32_t name_len, pad;
} qr_sampler_req;

typedef struct {
    uint64_t id;
    double fro_sq, build_s;
    uint64_t bytes;
    int64_t block_rows, min_draws, m, n;
    uint64_t queue_us;
} qr_sampler_rep;

typedef struct {
    uint32_t name_len, pad;
} qr_lookup_req;

typedef struct {
    uint64_t id;
    uint32_t type, dtype;
    int64_t m, n, lda;
    uint64_t bytes;
    int64_t block_rows, min_draws;
    double fro_sq;
} qr_lookup_rep;

typedef struct {
    uint64_t id;
} qr_free_req;

typedef struct {
    uint64_t sampler_id, buffer_id;
    int64_t k, rows, solve_rows, val_rows;
    int32_t shrink, splits;
    double ridge;
    int32_t method;
    uint32_t qflags;
    uint64_t seed;
    double tol, z, loss_tol, margin;
} qr_query_req;

typedef struct {
    uint64_t queue_us, exec_us;
    double spread, spread_se, rel_residual, excess, excess_se, loss_sd;
    int32_t shrink, splits;
    int64_t val_draws;
    int32_t route, trusted;
    double loss_upper;
    int64_t rows_needed;
    int64_t n;
    uint64_t start_us;
    double stages[QR_STAGES];
} qr_query_rep;

typedef struct {
    uint64_t matrix_id, buffer_id;
    int64_t k;
    double ridge;
} qr_exact_req;

typedef struct {
    uint64_t queue_us, exec_us;
    int64_t n;
    uint64_t pad;
} qr_exact_rep;

typedef struct {
    double spread, spread_se, rel_residual, excess, excess_se, loss_sd;
    int32_t shrink, splits;
    int64_t val_draws;
    int32_t route, pad;
    double tol, z, loss_tol, margin;
    int64_t rows;
} qr_check_req;

typedef struct {
    int32_t trusted, pad;
    double loss_upper;
    int64_t rows_needed;
} qr_check_rep;

typedef struct {
    uint64_t id;
    uint32_t type, dtype;
    int64_t m, n;
    uint64_t bytes;
    uint32_t refs, flags;
    char name[64];
} qr_obj_info;

typedef struct {
    uint32_t weight, pad;
} qr_stream_req;

typedef struct {
    uint32_t stream, pad;
} qr_stream_rep;

typedef struct {
    uint32_t stream, pad;
} qr_stream_free_req;

typedef struct {
    uint32_t seq, pad;
} qr_cancel_req;

typedef struct {
    uint32_t cancelled, pad;
} qr_cancel_rep;

typedef struct {
    uint32_t max_list, pad;
} qr_status_req;

typedef struct {
    uint32_t proto, qn_version, pid, uid, threads, max_clients;
    uint64_t uptime_us, queries, builds, exacts, clients_now, clients_total, objects;
    uint64_t bytes_owned, bytes_mapped, max_bytes, busy_us, max_query_bytes;
    uint64_t jobs_cancelled, jobs_expired, jobs_discarded, streams_now;
    uint32_t nlist, truncated;
} qr_status_rep;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(qr_req_hdr) == 24 && sizeof(qr_rep_hdr) == 24, "qr headers");
_Static_assert(sizeof(qr_hello_req) == 8 && sizeof(qr_hello_rep) == 48, "qr hello");
_Static_assert(sizeof(qr_stream_req) == 8 && sizeof(qr_stream_rep) == 8 && sizeof(qr_stream_free_req) == 8, "qr stream");
_Static_assert(sizeof(qr_cancel_req) == 8 && sizeof(qr_cancel_rep) == 8, "qr cancel");
_Static_assert(sizeof(qr_map_req) == 48 && sizeof(qr_map_rep) == 48, "qr map");
_Static_assert(sizeof(qr_sampler_req) == 32 && sizeof(qr_sampler_rep) == 72, "qr sampler");
_Static_assert(sizeof(qr_lookup_req) == 8 && sizeof(qr_lookup_rep) == 72 && sizeof(qr_free_req) == 8, "qr lookup");
_Static_assert(sizeof(qr_query_req) == 112 && sizeof(qr_query_rep) == 184, "qr query");
_Static_assert(sizeof(qr_exact_req) == 32 && sizeof(qr_exact_rep) == 32, "qr exact");
_Static_assert(sizeof(qr_check_req) == 112 && sizeof(qr_check_rep) == 24, "qr check");
_Static_assert(sizeof(qr_obj_info) == 112 && sizeof(qr_status_req) == 8 && sizeof(qr_status_rep) == 160, "qr status");
#endif


typedef struct qr_conn qr_conn;

int qr_default_socket_path(char *buf, size_t cap);

int qr_connect(const char *path, qr_conn **out);
void qr_close(qr_conn *c);
const char *qr_strerror(int status);
const char *qr_errmsg(const qr_conn *c);
int qr_qn_status(const qr_conn *c);

int qr_hello(qr_conn *c, qr_hello_rep *out);
int qr_ping(qr_conn *c);
int qr_map(qr_conn *c, const qr_map_req *req, const char *name, const char *path, int fd, qr_map_rep *out);
int qr_sampler_new(qr_conn *c, const qr_sampler_req *req, const char *name, qr_sampler_rep *out);
int qr_lookup(qr_conn *c, const char *name, qr_lookup_rep *out);
int qr_free(qr_conn *c, uint64_t id);
void qr_query_req_default(qr_query_req *r);
int qr_query(qr_conn *c, const qr_query_req *req, double *x, size_t x_cap, qr_query_rep *out);
int qr_exact(qr_conn *c, const qr_exact_req *req, double *x, size_t x_cap, qr_exact_rep *out);
int qr_check_eval(qr_conn *c, const qr_check_req *req, qr_check_rep *out);
int qr_status(qr_conn *c, qr_status_rep *out, qr_obj_info *list, size_t list_cap);
int qr_shutdown(qr_conn *c);


typedef struct {
    uint32_t seq;
    uint16_t op;
    int32_t status, qn_status;
    size_t len;
    const uint8_t *data;
} qr_reply;

int qr_fd(const qr_conn *c);
int qr_outstanding(const qr_conn *c);
int qr_submit(qr_conn *c, uint16_t op, uint32_t stream, uint32_t deadline_ms, const void *req, size_t req_len, uint32_t *seq);
int qr_poll(qr_conn *c, int timeout_ms, qr_reply *out);

int qr_ping_submit(qr_conn *c, uint32_t stream, uint32_t deadline_ms, uint32_t *seq);
int qr_query_submit(qr_conn *c, uint32_t stream, uint32_t deadline_ms, const qr_query_req *req, uint32_t *seq);
int qr_exact_submit(qr_conn *c, uint32_t stream, uint32_t deadline_ms, const qr_exact_req *req, uint32_t *seq);
int qr_query_decode(const qr_reply *r, double *x, size_t x_cap, qr_query_rep *out);
int qr_exact_decode(const qr_reply *r, double *x, size_t x_cap, qr_exact_rep *out);

int qr_stream_new(qr_conn *c, uint32_t weight, uint32_t *stream);
int qr_stream_free(qr_conn *c, uint32_t stream);
int qr_cancel(qr_conn *c, uint32_t seq, int *cancelled);

#ifdef __cplusplus
}
#endif
#endif
