#define _GNU_SOURCE
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

#include "../include/qernel_rt.h"

typedef struct node {
    struct node *next;
    qr_reply r;
    uint8_t *buf;
} node_t;

struct qr_conn {
    int fd;
    uint32_t seq;
    int qn_status;
    int outstanding;
    char err[256];
    node_t *head, *tail;
    node_t *cur;
};

int qr_default_socket_path(char *buf, size_t cap)
{
    const char *e = getenv("QERNEL_RUNTIME_SOCKET");
    int n;
    if (e && *e) n = snprintf(buf, cap, "%s", e);
    else if ((e = getenv("XDG_RUNTIME_DIR")) && *e == '/') n = snprintf(buf, cap, "%s/qernel/runtime.sock", e);
    else n = snprintf(buf, cap, "/tmp/qernel-%u/runtime.sock", (unsigned)geteuid());
    return n < 0 || (size_t)n >= cap ? QR_E_ARG : 0;
}

const char *qr_strerror(int s)
{
    switch (s) {
    case QR_OK: return "ok";
    case QR_E_IO: return "connection failed or lost";
    case QR_E_PROTO: return "protocol error";
    case QR_E_ARG: return "bad argument";
    case QR_E_NOTFOUND: return "not found";
    case QR_E_EXISTS: return "name already taken";
    case QR_E_NOMEM: return "the server is out of memory";
    case QR_E_LIMIT: return "over a limit of the server";
    case QR_E_FILE: return "file or descriptor cannot be mapped as asked";
    case QR_E_QN: return "the core failed";
    case QR_E_BUSY: return "busy";
    case QR_E_UNSUPPORTED: return "operation not supported";
    case QR_E_VERSION: return "protocol version mismatch";
    case QR_E_CLOSED: return "connection closed";
    case QR_E_CANCELLED: return "cancelled before it started";
    case QR_E_DEADLINE: return "dropped: its deadline passed while it waited";
    case QR_E_STREAM: return "no such stream";
    default: return "unknown error";
    }
}

static void seterr(qr_conn *c, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, sizeof c->err, fmt, ap);
    va_end(ap);
}

const char *qr_errmsg(const qr_conn *c) { return c ? c->err : ""; }
int qr_qn_status(const qr_conn *c) { return c ? c->qn_status : 0; }

int qr_connect(const char *path, qr_conn **out)
{
    char def[sizeof(((struct sockaddr_un *)0)->sun_path)];
    if (!path) {
        if (qr_default_socket_path(def, sizeof def) != 0) return QR_E_ARG;
        path = def;
    }
    struct sockaddr_un sa;
    if (strlen(path) >= sizeof sa.sun_path) return QR_E_ARG;
    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return QR_E_IO;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    strcpy(sa.sun_path, path);
    if (connect(fd, (struct sockaddr *)&sa, sizeof sa) != 0) {
        close(fd);
        return QR_E_IO;
    }
    struct ucred cr;
    socklen_t len = sizeof cr;
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cr, &len) != 0 || cr.uid != geteuid()) {
        close(fd);
        return QR_E_IO;
    }
    qr_conn *c = calloc(1, sizeof *c);
    if (!c) {
        close(fd);
        return QR_E_NOMEM;
    }
    c->fd = fd;
    *out = c;
    return QR_OK;
}

static void free_node(node_t *n)
{
    if (n) free(n->buf);
    free(n);
}

void qr_close(qr_conn *c)
{
    if (!c) return;
    if (c->fd >= 0) close(c->fd);
    free_node(c->cur);
    while (c->head) {
        node_t *n = c->head;
        c->head = n->next;
        free_node(n);
    }
    free(c);
}

static int write_all(qr_conn *c, struct iovec *iov, int niov, int send_fd)
{
    int first = 0;
    int fd_pending = send_fd >= 0;
    while (first < niov) {
        struct msghdr mh;
        union {
            char buf[CMSG_SPACE(sizeof(int))];
            struct cmsghdr align;
        } ctl;
        memset(&mh, 0, sizeof mh);
        mh.msg_iov = iov + first;
        mh.msg_iovlen = (size_t)(niov - first);
        if (fd_pending) {
            memset(&ctl, 0, sizeof ctl);
            mh.msg_control = ctl.buf;
            mh.msg_controllen = sizeof ctl.buf;
            struct cmsghdr *cm = CMSG_FIRSTHDR(&mh);
            cm->cmsg_level = SOL_SOCKET;
            cm->cmsg_type = SCM_RIGHTS;
            cm->cmsg_len = CMSG_LEN(sizeof(int));
            memcpy(CMSG_DATA(cm), &send_fd, sizeof(int));
        }
        const ssize_t w = sendmsg(c->fd, &mh, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            seterr(c, "send: %s", strerror(errno));
            return QR_E_IO;
        }
        fd_pending = 0;
        size_t left = (size_t)w;
        while (first < niov && left >= iov[first].iov_len) left -= iov[first++].iov_len;
        if (first < niov) {
            iov[first].iov_base = (char *)iov[first].iov_base + left;
            iov[first].iov_len -= left;
        }
    }
    return QR_OK;
}

static int read_all(qr_conn *c, void *dst, size_t len)
{
    char *p = dst;
    while (len) {
        const ssize_t r = read(c->fd, p, len);
        if (r < 0) {
            if (errno == EINTR) continue;
            seterr(c, "recv: %s", strerror(errno));
            return QR_E_IO;
        }
        if (r == 0) {
            seterr(c, "the server closed the connection");
            return QR_E_IO;
        }
        p += r;
        len -= (size_t)r;
    }
    return QR_OK;
}

static int window_full(const qr_conn *c, uint16_t op)
{
    const int control = op == QR_OP_CANCEL || op == QR_OP_STREAM_NEW || op == QR_OP_STREAM_FREE;
    return c->outstanding >= QR_MAX_OUTSTANDING + (control ? QR_CONTROL_RESERVE : 0);
}

static int send_req(qr_conn *c, uint16_t op, uint32_t stream, uint32_t deadline_ms, const void *req, size_t req_len, int send_fd,
                    uint32_t *seq_out)
{
    if (!c || c->fd < 0) return QR_E_CLOSED;
    if (req_len > QR_MAX_PAYLOAD) {
        seterr(c, "request too long");
        return QR_E_ARG;
    }
    if (window_full(c, op)) {
        seterr(c, "%d requests are outstanding: read some replies first", c->outstanding);
        return QR_E_BUSY;
    }
    qr_req_hdr h = {.magic = QR_MAGIC, .op = op, .flags = send_fd >= 0 ? QR_F_FD : 0, .len = (uint32_t)req_len,
                    .seq = ++c->seq, .stream = stream, .deadline_ms = deadline_ms};
    struct iovec iov[2] = {{&h, sizeof h}, {(void *)req, req_len}};
    const int rc = write_all(c, iov, 2, send_fd);
    if (rc) return rc;
    c->outstanding++;
    if (seq_out) *seq_out = h.seq;
    return QR_OK;
}

static int recv_node(qr_conn *c, int timeout_ms, node_t **out)
{
    if (timeout_ms >= 0) {
        struct pollfd pf = {c->fd, POLLIN, 0};
        int pr;
        do pr = poll(&pf, 1, timeout_ms);
        while (pr < 0 && errno == EINTR);
        if (pr < 0) {
            seterr(c, "poll: %s", strerror(errno));
            return QR_E_IO;
        }
        if (pr == 0) return 0;
    }
    qr_rep_hdr r;
    int rc = read_all(c, &r, sizeof r);
    if (rc) return rc;
    if (r.magic != QR_MAGIC || r.len > (1u << 30)) {
        seterr(c, "the reply is not a reply of this protocol");
        return QR_E_PROTO;
    }
    node_t *n = calloc(1, sizeof *n);
    if (n) n->buf = malloc(r.len ? r.len : 1);
    if (!n || !n->buf) {
        free_node(n);
        seterr(c, "out of memory for a reply of %u bytes", (unsigned)r.len);
        return QR_E_NOMEM;
    }
    rc = read_all(c, n->buf, r.len);
    if (rc) {
        free_node(n);
        return rc;
    }
    n->r = (qr_reply){r.seq, r.op, r.status, r.qn_status, r.len, n->buf};
    if (c->outstanding > 0) c->outstanding--;
    *out = n;
    return 1;
}

int qr_fd(const qr_conn *c) { return c ? c->fd : -1; }
int qr_outstanding(const qr_conn *c) { return c ? c->outstanding : 0; }

int qr_submit(qr_conn *c, uint16_t op, uint32_t stream, uint32_t deadline_ms, const void *req, size_t req_len, uint32_t *seq)
{
    if (c) {
        c->qn_status = 0;
        c->err[0] = 0;
    }
    return send_req(c, op, stream, deadline_ms, req, req_len, -1, seq);
}

int qr_poll(qr_conn *c, int timeout_ms, qr_reply *out)
{
    if (!c || c->fd < 0) return QR_E_CLOSED;
    free_node(c->cur);
    c->cur = NULL;
    node_t *n = c->head;
    if (n) {
        c->head = n->next;
        if (!c->head) c->tail = NULL;
    } else {
        const int rc = recv_node(c, timeout_ms, &n);
        if (rc <= 0) return rc;
    }
    c->cur = n;
    c->qn_status = n->r.qn_status;
    if (out) *out = n->r;
    return 1;
}

static void park(qr_conn *c, node_t *n)
{
    if (c->tail) c->tail->next = n;
    else c->head = n;
    c->tail = n;
}

static int call(qr_conn *c, uint16_t op, const void *req, size_t req_len, int send_fd, void *head, size_t head_len, void *tail,
                size_t tail_cap, size_t *tail_len)
{
    if (!c || c->fd < 0) return QR_E_CLOSED;
    c->qn_status = 0;
    c->err[0] = 0;
    node_t *n = NULL;
    int rc;
    while (window_full(c, op)) {
        rc = recv_node(c, -1, &n);
        if (rc < 0) return rc;
        park(c, n);
    }
    uint32_t seq = 0;
    rc = send_req(c, op, 0, 0, req, req_len, send_fd, &seq);
    if (rc) return rc;
    for (;;) {
        rc = recv_node(c, -1, &n);
        if (rc < 0) return rc;
        if (n->r.seq == seq) break;
        park(c, n);
    }
    if (n->r.op != op) {
        free_node(n);
        seterr(c, "the reply does not match the request");
        return QR_E_PROTO;
    }
    c->qn_status = n->r.qn_status;
    size_t len = n->r.len;
    const uint8_t *p = n->buf;
    if (n->r.status != QR_OK) {
        seterr(c, "%.*s", (int)len, (const char *)p);
        rc = n->r.status;
        free_node(n);
        return rc;
    }
    rc = QR_OK;
    if (len < head_len) {
        seterr(c, "reply shorter than expected");
        rc = QR_E_PROTO;
    } else {
        if (head_len) memcpy(head, p, head_len);
        p += head_len;
        len -= head_len;
        if (tail_len) *tail_len = len;
        if (len) {
            if (tail && len <= tail_cap) memcpy(tail, p, len);
            else if (tail) {
                seterr(c, "the reply carries %zu bytes after its header, the buffer holds %zu", len, tail_cap);
                rc = QR_E_ARG;
            }
        }
    }
    free_node(n);
    return rc;
}

int qr_hello(qr_conn *c, qr_hello_rep *out)
{
    qr_hello_req q = {QR_PROTO_VERSION, (uint32_t)getpid()};
    qr_hello_rep r;
    const int rc = call(c, QR_OP_HELLO, &q, sizeof q, -1, &r, sizeof r, NULL, 0, NULL);
    if (rc == QR_E_IO && c) {
        size_t n = strlen(c->err);
        snprintf(c->err + n, sizeof c->err - n, " (a server that speaks another protocol version closes the connection)");
    }
    if (rc == QR_OK && out) *out = r;
    return rc;
}

int qr_ping(qr_conn *c) { return call(c, QR_OP_PING, NULL, 0, -1, NULL, 0, NULL, 0, NULL); }

static int with_name(qr_conn *c, uint16_t op, const void *req, size_t req_len, const char *name, void *rep, size_t rep_len)
{
    const size_t nl = name ? strlen(name) : 0;
    if (nl > QR_NAME_MAX) {
        seterr(c, "name longer than %d characters", QR_NAME_MAX);
        return QR_E_ARG;
    }
    uint8_t *tmp = malloc(req_len + nl + 1);
    if (!tmp) return QR_E_NOMEM;
    memcpy(tmp, req, req_len);
    if (nl) memcpy(tmp + req_len, name, nl);
    const int rc = call(c, op, tmp, req_len + nl, -1, rep, rep_len, NULL, 0, NULL);
    free(tmp);
    return rc;
}

int qr_map(qr_conn *c, const qr_map_req *req, const char *name, const char *path, int fd, qr_map_rep *out)
{
    qr_map_req q = *req;
    const size_t nl = name ? strlen(name) : 0, pl = fd >= 0 || !path ? 0 : strlen(path);
    if (nl > QR_NAME_MAX || pl > 4095 || (fd < 0 && !pl)) {
        seterr(c, "name too long, or neither a path nor a descriptor given");
        return QR_E_ARG;
    }
    q.name_len = (uint32_t)nl;
    q.path_len = (uint32_t)pl;
    uint8_t *tmp = malloc(sizeof q + nl + pl + 1);
    if (!tmp) return QR_E_NOMEM;
    memcpy(tmp, &q, sizeof q);
    if (nl) memcpy(tmp + sizeof q, name, nl);
    if (pl) memcpy(tmp + sizeof q + nl, path, pl);
    qr_map_rep r;
    const int rc = call(c, QR_OP_MAP, tmp, sizeof q + nl + pl, fd, &r, sizeof r, NULL, 0, NULL);
    free(tmp);
    if (rc == QR_OK && out) *out = r;
    return rc;
}

int qr_sampler_new(qr_conn *c, const qr_sampler_req *req, const char *name, qr_sampler_rep *out)
{
    qr_sampler_req q = *req;
    q.name_len = name ? (uint32_t)strlen(name) : 0;
    q.pad = 0;
    qr_sampler_rep r;
    const int rc = with_name(c, QR_OP_SAMPLER_NEW, &q, sizeof q, name, &r, sizeof r);
    if (rc == QR_OK && out) *out = r;
    return rc;
}

int qr_lookup(qr_conn *c, const char *name, qr_lookup_rep *out)
{
    qr_lookup_req q = {name ? (uint32_t)strlen(name) : 0, 0};
    qr_lookup_rep r;
    const int rc = with_name(c, QR_OP_LOOKUP, &q, sizeof q, name, &r, sizeof r);
    if (rc == QR_OK && out) *out = r;
    return rc;
}

int qr_free(qr_conn *c, uint64_t id)
{
    qr_free_req q = {id};
    return call(c, QR_OP_FREE, &q, sizeof q, -1, NULL, 0, NULL, 0, NULL);
}

void qr_query_req_default(qr_query_req *r)
{
    memset(r, 0, sizeof *r);
    r->qflags = QR_Q_FUSED;
    r->tol = 0.01;
    r->z = 2.0;
    r->loss_tol = 0.03;
    r->margin = 1.25;
}

static int call_vec(qr_conn *c, uint16_t op, const void *req, size_t req_len, void *head, size_t head_len, const int64_t *n, double *x,
                    size_t x_cap)
{
    size_t tl = 0;
    const int rc = call(c, op, req, req_len, -1, head, head_len, x, x_cap * sizeof(double), &tl);
    if (rc == QR_OK && (*n < 0 || tl != (size_t)*n * sizeof(double))) {
        seterr(c, "the answer's length does not match its header");
        return QR_E_PROTO;
    }
    return rc;
}

int qr_query(qr_conn *c, const qr_query_req *req, double *x, size_t x_cap, qr_query_rep *out)
{
    qr_query_rep r;
    const int rc = call_vec(c, QR_OP_QUERY, req, sizeof *req, &r, sizeof r, &r.n, x, x_cap);
    if (rc == QR_OK && out) *out = r;
    return rc;
}

int qr_exact(qr_conn *c, const qr_exact_req *req, double *x, size_t x_cap, qr_exact_rep *out)
{
    qr_exact_rep r;
    const int rc = call_vec(c, QR_OP_EXACT, req, sizeof *req, &r, sizeof r, &r.n, x, x_cap);
    if (rc == QR_OK && out) *out = r;
    return rc;
}

int qr_check_eval(qr_conn *c, const qr_check_req *req, qr_check_rep *out)
{
    qr_check_rep r;
    const int rc = call(c, QR_OP_CHECK_EVAL, req, sizeof *req, -1, &r, sizeof r, NULL, 0, NULL);
    if (rc == QR_OK && out) *out = r;
    return rc;
}

int qr_status(qr_conn *c, qr_status_rep *out, qr_obj_info *list, size_t list_cap)
{
    qr_status_req q = {list_cap > 1024 ? 1024u : (uint32_t)list_cap, 0};
    qr_status_rep r;
    size_t tl = 0;
    const int rc = call(c, QR_OP_STATUS, &q, sizeof q, -1, &r, sizeof r, list, list_cap * sizeof *list, &tl);
    if (rc == QR_OK) {
        if (tl != (size_t)r.nlist * sizeof(qr_obj_info)) {
            seterr(c, "the object list does not match its header");
            return QR_E_PROTO;
        }
        if (out) *out = r;
    }
    return rc;
}

int qr_shutdown(qr_conn *c) { return call(c, QR_OP_SHUTDOWN, NULL, 0, -1, NULL, 0, NULL, 0, NULL); }


int qr_ping_submit(qr_conn *c, uint32_t stream, uint32_t deadline_ms, uint32_t *seq)
{
    return qr_submit(c, QR_OP_PING, stream, deadline_ms, NULL, 0, seq);
}

int qr_query_submit(qr_conn *c, uint32_t stream, uint32_t deadline_ms, const qr_query_req *req, uint32_t *seq)
{
    return qr_submit(c, QR_OP_QUERY, stream, deadline_ms, req, sizeof *req, seq);
}

int qr_exact_submit(qr_conn *c, uint32_t stream, uint32_t deadline_ms, const qr_exact_req *req, uint32_t *seq)
{
    return qr_submit(c, QR_OP_EXACT, stream, deadline_ms, req, sizeof *req, seq);
}

static int decode_vec(const qr_reply *r, void *head, size_t head_len, const int64_t *n, double *x, size_t x_cap)
{
    if (r->status != QR_OK) return r->status;
    if (r->len < head_len) return QR_E_PROTO;
    memcpy(head, r->data, head_len);
    if (*n < 0 || r->len - head_len != (size_t)*n * sizeof(double)) return QR_E_PROTO;
    if ((size_t)*n > x_cap) return QR_E_ARG;
    if (*n) memcpy(x, r->data + head_len, (size_t)*n * sizeof(double));
    return QR_OK;
}

int qr_query_decode(const qr_reply *r, double *x, size_t x_cap, qr_query_rep *out)
{
    qr_query_rep h;
    const int rc = decode_vec(r, &h, sizeof h, &h.n, x, x_cap);
    if (rc == QR_OK && out) *out = h;
    return rc;
}

int qr_exact_decode(const qr_reply *r, double *x, size_t x_cap, qr_exact_rep *out)
{
    qr_exact_rep h;
    const int rc = decode_vec(r, &h, sizeof h, &h.n, x, x_cap);
    if (rc == QR_OK && out) *out = h;
    return rc;
}

int qr_stream_new(qr_conn *c, uint32_t weight, uint32_t *stream)
{
    qr_stream_req q = {weight, 0};
    qr_stream_rep r;
    const int rc = call(c, QR_OP_STREAM_NEW, &q, sizeof q, -1, &r, sizeof r, NULL, 0, NULL);
    if (rc == QR_OK && stream) *stream = r.stream;
    return rc;
}

int qr_stream_free(qr_conn *c, uint32_t stream)
{
    qr_stream_free_req q = {stream, 0};
    return call(c, QR_OP_STREAM_FREE, &q, sizeof q, -1, NULL, 0, NULL, 0, NULL);
}

int qr_cancel(qr_conn *c, uint32_t seq, int *cancelled)
{
    qr_cancel_req q = {seq, 0};
    qr_cancel_rep r;
    const int rc = call(c, QR_OP_CANCEL, &q, sizeof q, -1, &r, sizeof r, NULL, 0, NULL);
    if (rc == QR_OK && cancelled) *cancelled = (int)r.cancelled;
    return rc;
}
