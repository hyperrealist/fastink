// Expert offload IO for fastq4/offload.py (2026-12-09). Built by offload.py with clang -O2 -shared -fPIC.
//
// Decode: one thread answers the GPU miss gates (offload.py GATE_SRC) through a mailbox `fb` (uint32 words in an
// MLX buffer shared with the GPU):
//   [0]    flag: this thread writes the request's seq after the plan (and, in folded mode, the staging data)
//   [1]    GPU: request seq counter     [2] GPU: gate call clock      [3] GPU: gate calls that missed
//   [4]    GPU: gate failures (timeout, or a slot still missing after the answer)   [5] GPU: max spin iterations
//   [64]   plan: number of records loaded; [65 + k] = pool slot of staging record k
//   [512]  doorbell: the GPU writes seq after [513..]
//   [513]  layer; [514] n ids; [516 + i] = expert id i of the call (all of them, hits included)
// tab[l * E + e] = pool slot of expert e in layer l, or -1. This thread is its only writer once started.
// last[slot_base[l] + s] = gate clock of the slot's last use (the GPU writes it; LRU victim choice reads it).
// For each distinct id of the call that is not resident, the victim is an empty slot if any, else the slot with the
// smallest last-use clock that is not used by this call (its resident ids, or a victim chosen for it). Folded mode
// (0) reads the record into staging slot k and the gate copies it into the pool; direct mode (1) reads it straight
// into the pool's 9 part arrays.
// WAR safety (a victim slot is not still being read): a gate for layer l at step n+1 runs only after step n
// finished (its input token depends on step n's output), and every earlier read of layer l's pool in step n+1 is
// by a kernel this call's gate follows. Prefill (offload.py's warm-up, v1.1) may move experts into the pools and
// rewrite tab and last while this thread is idle (no request pending), then calls oio_resync for the slot map.
//
// Prefill: oio_read_batch reads whole records (layer, ids[i]) into the 9 part arrays of a full-layer buffer at
// index ids[i], in parallel.
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define NP 9
#define MAXL 64
#define MAXE 256
#define MAXIDS 32

typedef struct {
    volatile uint32_t *fb;
    volatile int32_t *tab;
    volatile uint32_t *last;
    int32_t *slot2exp;            // host only: [slot_base[l] + s] -> expert or -1
    int L, E;
    int32_t caps[MAXL], base[MAXL];
    uint8_t *staging;
    int nstage;
    int64_t rec;
    int fd;
    int64_t poff[NP], plen[NP];
    uint8_t *pool[MAXL][NP];      // direct mode: part arrays of each offloaded layer
    int mode, sleep_us, idle_us;
    volatile int stop, done;
    uint32_t seen;
    // stats
    int64_t nreq, nload, read_ns, read_max_ns, svc_ns, svc_max_ns, loads_l[MAXL];
    int64_t cap;                  // ring of per-request records (6 x uint64: seen, r0, r1, flag, layer, k)
    uint64_t *ring;
    int err;
    double cpu_s;
    pthread_t th;
} oio_t;

static mach_timebase_info_data_t tb;

static inline uint64_t now_ns(void) {
    if (tb.denom == 0) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}

uint64_t oio_now(void) { return now_ns(); }

static int pread_full(int fd, uint8_t *dst, int64_t n, int64_t off) {
    int64_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, dst + got, (size_t)(n - got), (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) return EIO;
        got += r;
    }
    return 0;
}

// One record scattered into NP destinations (part p of length plen[p]); parts are contiguous in the file.
static int preadv_rec(int fd, uint8_t **dst, const int64_t *plen, int64_t off) {
    struct iovec iov[NP];
    int64_t total = 0;
    for (int p = 0; p < NP; p++) {
        iov[p].iov_base = dst[p];
        iov[p].iov_len = (size_t)plen[p];
        total += plen[p];
    }
    int i = 0;
    int64_t got = 0;
    while (got < total) {
        ssize_t r = preadv(fd, iov + i, NP - i, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) return EIO;
        got += r;
        while (r > 0 && i < NP) {
            if ((size_t)r >= iov[i].iov_len) {
                r -= iov[i].iov_len;
                i++;
            } else {
                iov[i].iov_base = (uint8_t *)iov[i].iov_base + r;
                iov[i].iov_len -= (size_t)r;
                r = 0;
            }
        }
    }
    return 0;
}

static inline void nap(int us) {
    struct timespec t = {0, (long)us * 1000};
    nanosleep(&t, NULL);
}

static int victim(oio_t *m, int l, const uint8_t *prot) {
    int b = m->base[l], c = m->caps[l], best = -1;
    uint32_t bl = 0;
    for (int s = 0; s < c; s++) {
        if (prot[s]) continue;
        if (m->slot2exp[b + s] < 0) return s;
        uint32_t v = m->last[b + s];
        if (best < 0 || v < bl) {
            best = s;
            bl = v;
        }
    }
    return best;
}

static int serve(oio_t *m, uint32_t v, uint64_t t_seen) {
    uint32_t l = m->fb[513], n = m->fb[514];
    if (l >= (uint32_t)m->L || m->caps[l] <= 0 || m->caps[l] > m->E) return 3000 + (int)l;
    if (n > MAXIDS) return 4000 + (int)n;
    int E = m->E, b = m->base[l];
    uint32_t ids[MAXIDS];
    uint8_t prot[MAXE];
    memset(prot, 0, sizeof(prot));
    for (uint32_t i = 0; i < n; i++) {
        ids[i] = m->fb[516 + i] % (uint32_t)E;
        int32_t s = m->tab[l * E + ids[i]];
        if (s >= 0) prot[s] = 1;
    }
    uint32_t plan[MAXIDS];
    int k = 0;
    uint64_t t_r0 = now_ns();
    for (uint32_t i = 0; i < n; i++) {
        uint32_t e = ids[i];
        if (m->tab[l * E + e] >= 0) continue;   // resident, or loaded above for a repeated id
        if (m->mode == 0 && k >= m->nstage) return 5000 + k;
        int s = victim(m, (int)l, prot);
        if (s < 0) return 6000;
        prot[s] = 1;
        int64_t off = ((int64_t)l * E + e) * m->rec;
        uint64_t a = now_ns();
        int err;
        if (m->mode == 0) {
            err = pread_full(m->fd, m->staging + (int64_t)k * m->rec, m->rec, off);
        } else {
            uint8_t *dst[NP];
            for (int p = 0; p < NP; p++) dst[p] = m->pool[l][p] + (int64_t)s * m->plen[p];
            err = preadv_rec(m->fd, dst, m->plen, off);
        }
        if (err) return err;
        int64_t d = (int64_t)(now_ns() - a);
        m->read_ns += d;
        if (d > m->read_max_ns) m->read_max_ns = d;
        int32_t old = m->slot2exp[b + s];
        if (old >= 0) m->tab[l * E + old] = -1;
        m->tab[l * E + e] = s;
        m->slot2exp[b + s] = (int32_t)e;
        m->last[b + s] = m->fb[2];
        plan[k++] = (uint32_t)s;
        m->nload++;
        m->loads_l[l]++;
    }
    uint64_t t_r1 = now_ns();
    m->fb[64] = (uint32_t)k;
    for (int i = 0; i < k; i++) m->fb[65 + i] = plan[i];
    __asm__ volatile("dmb sy" ::: "memory");
    m->fb[0] = v;
    __asm__ volatile("dmb sy" ::: "memory");
    uint64_t t_flag = now_ns();
    int64_t svc = (int64_t)(t_flag - t_seen);
    m->svc_ns += svc;
    if (svc > m->svc_max_ns) m->svc_max_ns = svc;
    if (m->ring && m->cap > 0) {
        uint64_t *r = m->ring + 6 * (m->nreq % m->cap);
        r[0] = t_seen; r[1] = t_r0; r[2] = t_r1; r[3] = t_flag; r[4] = l; r[5] = (uint64_t)k;
    }
    m->nreq++;
    return 0;
}

static void *loop(void *arg) {
    oio_t *m = (oio_t *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    volatile uint32_t *db = m->fb + 512;
    uint32_t clk = m->fb[2];
    uint64_t active = now_ns();
    while (!m->stop) {
        uint32_t v = *db;
        if (v == m->seen || v == 0) {
            uint32_t c = m->fb[2];
            uint64_t t = now_ns();
            if (c != clk) {   // gates are running (hits included): stay on the short sleep
                clk = c;
                active = t;
            }
            nap(t - active < 200000000ull ? m->sleep_us : m->idle_us);
            continue;
        }
        __asm__ volatile("dmb sy" ::: "memory");
        uint64_t t_seen = now_ns();
        m->seen = v;
        active = t_seen;
        int e = serve(m, v, t_seen);
        if (e) {
            m->err = e;   // the gate times out and counts a failure; offload.py raises on it
            break;
        }
    }
    thread_basic_info_data_t info;
    mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
    mach_port_t self = mach_thread_self();
    if (thread_info(self, THREAD_BASIC_INFO, (thread_info_t)&info, &cnt) == KERN_SUCCESS) {
        m->cpu_s = info.user_time.seconds + info.user_time.microseconds * 1e-6 +
                   info.system_time.seconds + info.system_time.microseconds * 1e-6;
    }
    mach_port_deallocate(mach_task_self(), self);
    m->done = 1;
    return NULL;
}

// caps[l] = pool slots of layer l (0: not offloaded); base[l] = its first index in `last`; tab must already hold the
// initial residents. pool: L * NP part pointers (direct mode; NULL entries for layers not offloaded).
void *oio_start(uint32_t *fb, int32_t *tab, uint32_t *last, int L, int E, const int32_t *caps, const int32_t *base,
                uint8_t *staging, int nstage, int64_t rec, int fd, const int64_t *poff, const int64_t *plen,
                uint8_t **pool, int mode, int sleep_us, int idle_us, uint64_t *ring, int64_t cap) {
    if (L > MAXL || E > MAXE) return NULL;
    oio_t *m = (oio_t *)calloc(1, sizeof(oio_t));
    m->fb = fb; m->tab = tab; m->last = last; m->L = L; m->E = E; m->staging = staging; m->nstage = nstage;
    m->rec = rec; m->fd = fd; m->mode = mode; m->sleep_us = sleep_us; m->idle_us = idle_us; m->ring = ring;
    m->cap = cap;
    int nslots = 0;
    for (int l = 0; l < L; l++) {
        m->caps[l] = caps[l];
        m->base[l] = base[l];
        if (caps[l] > 0 && base[l] + caps[l] > nslots) nslots = base[l] + caps[l];
        for (int p = 0; p < NP; p++) m->pool[l][p] = pool ? pool[l * NP + p] : NULL;
    }
    for (int p = 0; p < NP; p++) { m->poff[p] = poff[p]; m->plen[p] = plen[p]; }
    m->slot2exp = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nslots > 0 ? nslots : 1));
    for (int i = 0; i < nslots; i++) m->slot2exp[i] = -1;
    for (int l = 0; l < L; l++) {
        if (caps[l] <= 0) continue;
        for (int e = 0; e < E; e++) {
            int32_t s = tab[l * E + e];
            if (s >= 0 && s < caps[l]) m->slot2exp[base[l] + s] = e;
        }
    }
    m->seen = fb[512];
    if (pthread_create(&m->th, NULL, loop, m) != 0) {
        free(m->slot2exp);
        free(m);
        return NULL;
    }
    return m;
}

// Rebuilds the slot map from tab. Only while no request is pending (offload.py checks the doorbell first).
void oio_resync(void *h) {
    oio_t *m = (oio_t *)h;
    for (int l = 0; l < m->L; l++) {
        int c = m->caps[l], b = m->base[l];
        if (c <= 0) continue;
        for (int s = 0; s < c; s++) m->slot2exp[b + s] = -1;
        for (int e = 0; e < m->E; e++) {
            int32_t s = m->tab[l * m->E + e];
            if (s >= 0 && s < c) m->slot2exp[b + s] = e;
        }
    }
    __asm__ volatile("dmb sy" ::: "memory");
}

// out (16 + L): nreq, nload, read_ns, read_max_ns, svc_ns, svc_max_ns, err, alive, 0..., then loads per layer.
void oio_stats(void *h, int64_t *out) {
    oio_t *m = (oio_t *)h;
    out[0] = m->nreq; out[1] = m->nload; out[2] = m->read_ns; out[3] = m->read_max_ns; out[4] = m->svc_ns;
    out[5] = m->svc_max_ns; out[6] = m->err; out[7] = m->done ? 0 : 1;
    for (int i = 8; i < 16; i++) out[i] = 0;
    for (int l = 0; l < m->L; l++) out[16 + l] = m->loads_l[l];
}

void oio_reset_stats(void *h) {
    oio_t *m = (oio_t *)h;
    m->nreq = m->nload = m->read_ns = m->read_max_ns = m->svc_ns = m->svc_max_ns = 0;
    for (int l = 0; l < m->L; l++) m->loads_l[l] = 0;
}

int64_t oio_stop(void *h, double *cpu_s) {
    oio_t *m = (oio_t *)h;
    m->stop = 1;
    __asm__ volatile("dmb sy" ::: "memory");
    pthread_join(m->th, NULL);
    *cpu_s = m->cpu_s;
    int64_t r = m->err ? -(int64_t)m->err : m->nreq;
    free(m->slot2exp);
    free(m);
    return r;
}

// ------------------------------------------------------------------------------------------------ prefill reads
typedef struct {
    int fd;
    int64_t rec;
    int64_t layer, E;
    const uint32_t *ids;
    int n;
    uint8_t **dst;
    const int64_t *plen;
    atomic_int next;
    atomic_int err;
} batch_t;

static void *bworker(void *arg) {
    batch_t *b = (batch_t *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        int i = atomic_fetch_add(&b->next, 1);
        if (i >= b->n || atomic_load(&b->err)) break;
        int64_t e = b->ids[i];
        uint8_t *d[NP];
        for (int p = 0; p < NP; p++) d[p] = b->dst[p] + e * b->plen[p];
        int r = preadv_rec(b->fd, d, b->plen, (b->layer * b->E + e) * b->rec);
        if (r) {
            atomic_store(&b->err, r);
            break;
        }
    }
    return NULL;
}

// Asynchronous form of oio_read_batch (v1.2 prefill prefetch): copies ids, dst and plen, starts the threads and
// returns a handle for oio_read_wait (which joins them, frees the handle and returns the first error, or 0).
typedef struct {
    batch_t b;
    uint32_t *ids;
    uint8_t *dst[NP];
    int64_t plen[NP];
    pthread_t th[32];
    int nth;
} abatch_t;

void *oio_read_start(int fd, int64_t rec, int layer, int E, const uint32_t *ids, int n, uint8_t **dst,
                     const int64_t *plen, int nthreads) {
    abatch_t *a = (abatch_t *)calloc(1, sizeof(abatch_t));
    if (!a) return NULL;
    a->ids = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)(n > 0 ? n : 1));
    if (!a->ids) { free(a); return NULL; }
    if (n > 0) memcpy(a->ids, ids, sizeof(uint32_t) * (size_t)n);
    for (int p = 0; p < NP; p++) { a->dst[p] = dst[p]; a->plen[p] = plen[p]; }
    a->b.fd = fd; a->b.rec = rec; a->b.layer = layer; a->b.E = E; a->b.ids = a->ids; a->b.n = n;
    a->b.dst = a->dst; a->b.plen = a->plen;
    atomic_init(&a->b.next, 0);
    atomic_init(&a->b.err, 0);
    if (nthreads > n) nthreads = n;
    if (nthreads > 32) nthreads = 32;
    for (int t = 0; t < nthreads; t++) {
        if (pthread_create(&a->th[t], NULL, bworker, &a->b) != 0) break;
        a->nth = t + 1;
    }
    if (a->nth == 0 && n > 0) bworker(&a->b);     // no thread started: read here
    return a;
}

int oio_read_wait(void *h) {
    abatch_t *a = (abatch_t *)h;
    if (!a) return EINVAL;
    for (int t = 0; t < a->nth; t++) pthread_join(a->th[t], NULL);
    int err = atomic_load(&a->b.err);
    free(a->ids);
    free(a);
    return err;
}

// Reads records (layer, ids[i]) into dst[p] + ids[i] * plen[p] for the NP parts, with nthreads threads.
int oio_read_batch(int fd, int64_t rec, int layer, int E, const uint32_t *ids, int n, uint8_t **dst,
                   const int64_t *plen, int nthreads) {
    if (n <= 0) return 0;
    batch_t b;
    b.fd = fd; b.rec = rec; b.layer = layer; b.E = E; b.ids = ids; b.n = n; b.dst = dst; b.plen = plen;
    atomic_init(&b.next, 0);
    atomic_init(&b.err, 0);
    if (nthreads > n) nthreads = n;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;
    pthread_t th[32];
    int started = 0;
    for (int t = 1; t < nthreads; t++) {
        if (pthread_create(&th[t], NULL, bworker, &b) != 0) break;
        started = t;
    }
    bworker(&b);
    for (int t = 1; t <= started; t++) pthread_join(th[t], NULL);
    return atomic_load(&b.err);
}
