// E0 offload device IO side (2026-12-14; bench/2026-12-14-q4-f16eng README Amendment 3). Built by offload2.py with
// clang -O2 -shared -fPIC. fastq4/offload_io.c (v1.2) stays as it is; names here carry the prefix oio2_.
//
// One global pool of C slots holds records (layer, expert) of all 40 layers; tab[layer * 256 + expert] = its slot or
// -1. A coordinator thread owns tab, the slot map, the prefetch stage, the read queues and the choice of victims; R
// read workers (R = D = 4) read records from experts.bin into a shared staging area of NPHYS slots. The semantics are
// those of the frozen sim (bench/2026-12-12-q4-fpred/review/gsim.py gexport with B = 128 and LRU, and
// bench/2026-12-12-q4-ssdcal/m3.py sim_sched with D 4, DPF 2, prio): see offload2.py's docstring for the mapping.
//
// Mailbox fb (uint32 words shared with the GPU):
//   [0]   plan flag: the coordinator writes the request's seq after the plan
//   [1]   GPU: request seq           [2] GPU: clock of the last finished gate (k)    [3] GPU: gates that rang
//   [4]   GPU: gate failures         [5] GPU: max spin                               [6] routing log: first k
//   [7]   routing log capacity (gates)  [8] GPU: post ring seq   [9] GPU: post step counter t   [10] post: ntok
//   [64]  plan: n pairs; [65 + 2i] staging slot, [66 + 2i] pool slot
//   [512] doorbell (GPU writes seq after the rest); [513] layer; [514] n ids; [515] k; [516 + i] ids (s order)
// Post ring (GPU -> CPU), 16 words per entry at (seq % nring): [0] seq + 1 (written last), [1] k (the gate clock of the
// layer whose start wrote it), [2] target layer, [3] n, [4 + c] candidate expert ids.
// LRU clocks: last[slot] (GPU and coordinator write), pref[slot] (coordinator only); recency = max(last, pref).
//   access at gate k: hits 64k + 32 + rank among hits, non-hits 64k + 40 + rank among non-hits (s order);
//   prefetch-list refresh of a resident candidate c in the list written at layer start with gate clock k: 64k + c.
// This orders touches as gexport does: list j before access j, hits in s order, then non-hits in s order.
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define NP 9
#define K8 8
#define MAXW 16
#define PRW 16
#define NREC_MAX 16384
enum { DONE = 0, QPF = 1, QDEM = 2, FLY = 3 };

// counters (oio2_stats out[0..NC-1])
enum {
    C_PF = 0,          // records staged by prefetch lists (gexport's pf)
    C_ISSUED_PF,       // prefetch reads queued (m3 issued_pf)
    C_AN_PF_BUSY,      // staged while a read of the record was queued or in flight (not re-queued)
    C_ISSUED_MISS,     // demand reads queued: misses with no read queued or in flight (uncovered)
    C_AN_MISS_QPF,     // misses whose record was queued as a prefetch (a zombie)
    C_AN_MISS_BUSY,    // misses whose record was in flight as a prefetch (a zombie)
    C_PROMOTED,        // prefetch reads promoted to demand
    C_STAGE_HITS,      // non-hits found in the stage
    C_REQUESTS,        // doorbells served
    C_NONHITS,         // records not resident at their gate (stage hits + misses)
    C_USED_PF,         // plan records whose read was queued as a prefetch
    C_WASTED_DROP,     // completed prefetch data dropped from the stage (FIFO overflow)
    C_WASTED_ZOMBIE,   // prefetch reads that completed with nobody wanting them
    C_DEFERRED,        // prefetch starts held back by the demand reserve of staging slots
    C_POSTS,           // post-ring entries processed
    C_READS,           // reads completed
    C_READ_NS, C_READ_MAX_NS, C_STALL_NS, C_STALL_MAX_NS,
    C_DROPPED_END,     // queued reads dropped at the end of a run
    C_WASTED_END,      // completed prefetch data still staged at the end of a run
    C_HITS,            // resident records at gates that rang
    C_EVICT, C_EMPTY_FILL, C_REFRESH,
    C_WAITS,           // doorbells that waited for a read
    C_QWAIT_NS,        // sum over reads of start - queued
    C_ZOMBIES,         // stage drops of records still queued or in flight
    C_MISSES,          // non-hits not in the stage
    C_DEM_BLOCKED,     // demand starts that found no free staging slot (must stay 0)
    C_FLY_MAX, C_NFREE_MIN, C_SCOUNT_MAX,
    C_LATE_POSTS,      // posts processed after the gate they were for had finished (the list came too late)
    C_UNDRAINED_END,   // post-ring entries left unprocessed at the end of a run
    C_F16_OOD,         // f16 posts: candidates flagged out of training range that were free (not resident, not staged)
    NC
};

typedef struct { int32_t r; uint32_t s; } qe_t;

typedef struct m2 m2_t;
typedef struct { m2_t *m; int id; } wk_t;

struct m2 {
    volatile uint32_t *fb;
    volatile int32_t *tab;
    volatile uint32_t *last;
    volatile uint32_t *pring;
    int nring;
    int L, E, C, nrec;
    uint8_t *staging;
    int nphys;
    int64_t rec;
    int fd;
    int D, DPF, B, reserve, poll_us, idle_us;
    // coordinator-owned
    int32_t *slot2rec;
    uint32_t *pref;
    // record state (under mu)
    uint8_t *st, *staged, *want, *pfo;
    uint32_t *seq;
    int16_t *phys;
    uint64_t *tiss;
    int32_t *sprev, *snext;
    int shead, stail, scount;
    int16_t *freel;
    int nfree;
    qe_t *dq, *pq;
    uint64_t dqh, dqt, pqh, pqt;
    int qcap;
    int fly, fly_pf;
    int16_t pend[K8];
    int npend;
    uint32_t pend_k;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    atomic_uint gen;
    volatile int stop, err, running;
    atomic_uint park_req, park_ack;   // oio2_end_run asks, the coordinator answers at the top of its loop
    int done;
    pthread_t coord;
    pthread_t wth[MAXW];
    wk_t wk[MAXW];
    int nw;
    uint32_t seen, pseq;
    // logs
    uint64_t *iolog;    // 5 words per read: rec | origin<<16 | worker<<20 | phys<<32, t_issue, t_start, t_end, k
    int64_t iocap, nio;
    uint64_t *rqlog;    // 6 words per request: t_seen, t_ready, t_plan, k, layer | nn<<8 | misses<<16 | sh<<24, waited
    int64_t rqcap, nrq;
    int64_t c[NC];
    double cpu_s;
};

static mach_timebase_info_data_t tbi;

static inline uint64_t now_ns(void) {
    if (tbi.denom == 0) mach_timebase_info(&tbi);
    return mach_absolute_time() * tbi.numer / tbi.denom;
}

uint64_t oio2_now(void) { return now_ns(); }

#define DMB() __asm__ volatile("dmb sy" ::: "memory")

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

static inline void spin_pause(int us) {
    if (us > 0) {
        nap(us);
    } else {
        for (int i = 0; i < 64; i++) __asm__ volatile("yield");
    }
}

// ------------------------------------------------------------------------------------------------ stage (FIFO)
static void stage_push(m2_t *m, int r) {
    m->staged[r] = 1;
    m->snext[r] = -1;
    m->sprev[r] = m->stail;
    if (m->stail >= 0) m->snext[m->stail] = r; else m->shead = r;
    m->stail = r;
    m->scount++;
    if (m->scount > m->c[C_SCOUNT_MAX]) m->c[C_SCOUNT_MAX] = m->scount;
}

static void stage_unlink(m2_t *m, int r) {
    int p = m->sprev[r], n = m->snext[r];
    if (p >= 0) m->snext[p] = n; else m->shead = n;
    if (n >= 0) m->sprev[n] = p; else m->stail = p;
    m->sprev[r] = m->snext[r] = -1;
    m->staged[r] = 0;
    m->scount--;
}

static inline void free_phys(m2_t *m, int r) {
    m->freel[m->nfree++] = m->phys[r];
    m->phys[r] = -1;
}

static void drop_oldest(m2_t *m) {
    int h = m->shead;
    stage_unlink(m, h);
    if (m->st[h] == DONE && m->phys[h] >= 0 && !m->want[h]) {
        free_phys(m, h);
        m->c[C_WASTED_DROP]++;
    } else {
        m->c[C_ZOMBIES]++;     // queued or in flight: keeps reading, freed when it completes unless wanted again
    }
}

static int q_push(m2_t *m, qe_t *q, uint64_t *h, uint64_t *t, int r) {
    if (*t - *h >= (uint64_t)m->qcap) {
        m->err = 9001;
        return -1;
    }
    q[*t % (uint64_t)m->qcap] = (qe_t){r, m->seq[r]};
    (*t)++;
    return 0;
}

// m3.pick (prio): the demand queue first; then the prefetch queue's head if it is a demand or fewer than DPF prefetch
// reads are in flight. A prefetch start also needs more than `reserve` free staging slots (the demand reserve).
static int pick(m2_t *m, int *ispf) {
    while (m->dqh < m->dqt) {
        qe_t e = m->dq[m->dqh % (uint64_t)m->qcap];
        if (m->st[e.r] == QDEM && m->seq[e.r] == e.s) {
            if (m->nfree <= 0) {
                m->c[C_DEM_BLOCKED]++;
                return -1;
            }
            m->dqh++;
            *ispf = 0;
            return e.r;
        }
        m->dqh++;
    }
    while (m->pqh < m->pqt) {
        qe_t e = m->pq[m->pqh % (uint64_t)m->qcap];
        if (m->seq[e.r] == e.s && (m->st[e.r] == QPF || m->st[e.r] == QDEM)) break;
        m->pqh++;
    }
    if (m->pqh < m->pqt) {
        qe_t e = m->pq[m->pqh % (uint64_t)m->qcap];
        int isq = m->st[e.r] == QPF;
        if (!isq || m->fly_pf < m->DPF) {
            if (m->nfree <= (isq ? m->reserve : 0)) {
                if (isq) m->c[C_DEFERRED]++;
                else m->c[C_DEM_BLOCKED]++;
                return -1;
            }
            m->pqh++;
            *ispf = isq;
            return e.r;
        }
    }
    return -1;
}

static void *worker(void *arg) {
    wk_t *w = (wk_t *)arg;
    m2_t *m = w->m;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    pthread_mutex_lock(&m->mu);
    while (!m->stop) {
        int ispf = 0;
        int r = pick(m, &ispf);
        if (r < 0) {
            pthread_cond_wait(&m->cv, &m->mu);
            continue;
        }
        int slot = m->freel[--m->nfree];
        if (m->nfree < m->c[C_NFREE_MIN]) m->c[C_NFREE_MIN] = m->nfree;
        m->phys[r] = (int16_t)slot;
        m->st[r] = FLY;
        m->fly++;
        m->fly_pf += ispf;
        if (m->fly > m->c[C_FLY_MAX]) m->c[C_FLY_MAX] = m->fly;
        uint64_t t0 = now_ns();
        int64_t li = m->nio++;
        uint64_t *lg = (m->iolog && m->iocap > 0) ? m->iolog + 5 * (li % m->iocap) : NULL;
        int origin = ispf ? 1 : (m->pfo[r] ? 2 : 0);    // 0 demand, 1 prefetch, 2 prefetch promoted before start
        if (lg) {
            lg[0] = (uint64_t)r | ((uint64_t)origin << 16) | ((uint64_t)w->id << 20) | ((uint64_t)slot << 32);
            lg[1] = m->tiss[r];
            lg[2] = t0;
            lg[3] = 0;
            lg[4] = m->fb[2];
        }
        m->c[C_QWAIT_NS] += (int64_t)(t0 - m->tiss[r]);
        pthread_mutex_unlock(&m->mu);
        int e = pread_full(m->fd, m->staging + (int64_t)slot * m->rec, m->rec, (int64_t)r * m->rec);
        uint64_t t1 = now_ns();
        pthread_mutex_lock(&m->mu);
        if (e) m->err = 7000 + e;
        if (lg) lg[3] = t1;
        int64_t d = (int64_t)(t1 - t0);
        m->c[C_READS]++;
        m->c[C_READ_NS] += d;
        if (d > m->c[C_READ_MAX_NS]) m->c[C_READ_MAX_NS] = d;
        m->st[r] = DONE;
        m->fly--;
        m->fly_pf -= ispf;
        if (!m->staged[r] && !m->want[r]) {
            free_phys(m, r);
            if (m->pfo[r]) m->c[C_WASTED_ZOMBIE]++;
        }
        atomic_fetch_add_explicit(&m->gen, 1u, memory_order_release);
    }
    pthread_mutex_unlock(&m->mu);
    return NULL;
}

// ------------------------------------------------------------------------------------------------ coordinator
static void free_pending(m2_t *m) {
    if (m->npend == 0) return;
    DMB();
    uint32_t k = m->fb[2];
    if ((int32_t)(k - m->pend_k) < 0) return;      // the gate that copies these slots has not finished
    for (int i = 0; i < m->npend; i++) m->freel[m->nfree++] = m->pend[i];
    m->npend = 0;
}

// f16 post (E3, targets 9-39). e[3] = 0x10000 | shadow << 17 | np << 8 | ntouch; e[4..7]: the 16 candidate ids as
// bytes in rank order (id 4i + j in byte j of e[4 + i]); e[8..11]: the np passing ids, packed the same way, in issue
// order; e[12]: bit c set when candidate c has an input more than 1,000 training SDs from its mean (E3 Amendment 1).
// gsimc issue_slot with keep8 off: the resident records among candidates 0 .. ntouch - 1 are refreshed in rank order
// (pref = 64k + rank, as the list refresh above), then each passing id in issue order is skipped if resident or
// staged, else staged and issued exactly as post_entry's issue loop. A shadow post is counted (posts, f16_ood) only.
static int post_f16(m2_t *m, volatile uint32_t *e) {
    uint32_t k = e[1], tl = e[2], w = e[3];
    uint32_t sh = (w >> 17) & 1u, np = (w >> 8) & 0xffu, nt = w & 0xffu;
    if (tl >= (uint32_t)m->L || np > 16 || nt > 16 || (w & ~0x3ffffu)) return 3101;
    int E = m->E;
    int cr[16], pr[16];
    for (int i = 0; i < 4; i++) {
        uint32_t a = e[4 + i], b = e[8 + i];
        for (int j = 0; j < 4; j++) {
            cr[4 * i + j] = (int)tl * E + (int)(((a >> (8 * j)) & 0xffu) % (uint32_t)E);
            pr[4 * i + j] = (int)tl * E + (int)(((b >> (8 * j)) & 0xffu) % (uint32_t)E);
        }
    }
    uint32_t ood = e[12] & 0xffffu;
    pthread_mutex_lock(&m->mu);
    int nf0 = m->nfree;
    free_pending(m);
    m->c[C_POSTS]++;
    for (int c = 0; c < 16; c++)
        if ((ood >> c) & 1u && m->tab[cr[c]] < 0 && !m->staged[cr[c]]) m->c[C_F16_OOD]++;
    if (sh) {
        pthread_mutex_unlock(&m->mu);
        return m->err;
    }
    if ((int32_t)(m->fb[2] - k) >= 1) m->c[C_LATE_POSTS]++;
    for (uint32_t c = 0; c < nt; c++) {
        int32_t s = m->tab[cr[c]];
        if (s >= 0) {
            m->pref[s] = 64u * k + c;
            m->c[C_REFRESH]++;
        }
    }
    uint64_t t = now_ns();
    int queued = 0;
    for (uint32_t c = 0; c < np; c++) {
        int r = pr[c];
        if (m->tab[r] >= 0 || m->staged[r]) continue;
        if (m->scount >= m->B) drop_oldest(m);
        stage_push(m, r);
        m->c[C_PF]++;
        if (m->st[r] != DONE) {
            m->c[C_AN_PF_BUSY]++;
            continue;
        }
        m->seq[r]++;
        m->st[r] = QPF;
        m->pfo[r] = 1;
        m->tiss[r] = t;
        if (q_push(m, m->pq, &m->pqh, &m->pqt, r)) break;
        m->c[C_ISSUED_PF]++;
        queued = 1;
    }
    if (queued || m->nfree > nf0) pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
    return m->err;
}

static int post_entry(m2_t *m, volatile uint32_t *e) {
    uint32_t k = e[1], tl = e[2], n = e[3];
    if (n & 0x10000u) return post_f16(m, e);
    if (tl >= (uint32_t)m->L || n > K8) return 3100;
    int E = m->E;
    pthread_mutex_lock(&m->mu);
    int nf0 = m->nfree;
    free_pending(m);
    m->c[C_POSTS]++;
    if (n > 0 && (int32_t)(m->fb[2] - k) >= 1) m->c[C_LATE_POSTS]++;
    int recs[K8];
    for (uint32_t c = 0; c < n; c++) recs[c] = (int)tl * E + (int)(e[4 + c] % (uint32_t)E);
    for (uint32_t c = 0; c < n; c++) {          // gexport: resident candidates move to the LRU end, in list order
        int32_t s = m->tab[recs[c]];
        if (s >= 0) {
            m->pref[s] = 64u * k + c;
            m->c[C_REFRESH]++;
        }
    }
    uint64_t t = now_ns();
    int queued = 0;
    for (uint32_t c = 0; c < n; c++) {
        int r = recs[c];
        if (m->tab[r] >= 0 || m->staged[r]) continue;
        if (m->scount >= m->B) drop_oldest(m);
        stage_push(m, r);
        m->c[C_PF]++;
        if (m->st[r] != DONE) {                  // m3: a read of r is queued or in flight (a zombie): adopted again
            m->c[C_AN_PF_BUSY]++;
            continue;
        }
        m->seq[r]++;
        m->st[r] = QPF;
        m->pfo[r] = 1;
        m->tiss[r] = t;
        if (q_push(m, m->pq, &m->pqh, &m->pqt, r)) break;
        m->c[C_ISSUED_PF]++;
        queued = 1;
    }
    if (queued || m->nfree > nf0) pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
    return m->err;
}

static int drain_posts(m2_t *m) {
    for (;;) {
        volatile uint32_t *e = m->pring + (size_t)PRW * (m->pseq % (uint32_t)m->nring);
        uint32_t s = e[0];
        if (s != m->pseq + 1u) {
            if (s != 0u && (int32_t)(s - (m->pseq + 1u)) > 0) return 3200;    // the GPU lapped the ring
            return 0;
        }
        DMB();
        int r = post_entry(m, e);
        m->pseq++;
        if (r) return r;
    }
}

// The n least recent unprotected slots (empty slots first). Recency = max(last, pref); keys are distinct.
static int victims(m2_t *m, const uint8_t *prot, int n, int *out) {
    int k = 0;
    for (int s = 0; s < m->C && k < n; s++)
        if (m->slot2rec[s] < 0 && !prot[s]) out[k++] = s;
    if (k == n) return k;
    int need = n - k;
    uint32_t bk[K8];
    int bs[K8], nb = 0;
    for (int s = 0; s < m->C; s++) {
        if (prot[s] || m->slot2rec[s] < 0) continue;
        uint32_t a = m->last[s], b = m->pref[s];
        uint32_t key = a > b ? a : b;
        if (nb == need && key >= bk[nb - 1]) continue;
        int i = nb < need ? nb++ : nb - 1;
        while (i > 0 && bk[i - 1] > key) {
            bk[i] = bk[i - 1];
            bs[i] = bs[i - 1];
            i--;
        }
        bk[i] = key;
        bs[i] = s;
    }
    for (int i = 0; i < nb; i++) out[k++] = bs[i];
    return k;
}

static int serve(m2_t *m, uint32_t v, uint64_t t_seen) {
    uint32_t l = m->fb[513], n = m->fb[514], k = m->fb[515];
    if (l >= (uint32_t)m->L || n != K8) return 3000 + (int)l;
    int E = m->E;
    int recs[K8], nonh[K8], nn = 0, nh = 0, nmiss = 0, nsh = 0;
    uint8_t *prot = (uint8_t *)alloca((size_t)m->C);
    memset(prot, 0, (size_t)m->C);
    for (uint32_t i = 0; i < n; i++) recs[i] = (int)l * E + (int)(m->fb[516 + i] % (uint32_t)E);
    pthread_mutex_lock(&m->mu);
    free_pending(m);
    for (uint32_t i = 0; i < n; i++) {
        int32_t s = m->tab[recs[i]];
        if (s >= 0) {
            prot[s] = 1;
            nh++;
        } else {
            nonh[nn++] = recs[i];
        }
    }
    uint64_t t = now_ns();
    for (int q = 0; q < nn; q++) {               // gexport access: non-hits in s order
        int r = nonh[q];
        if (m->staged[r]) {
            stage_unlink(m, r);
            nsh++;
        } else {
            nmiss++;
            if (m->st[r] == DONE) {
                m->seq[r]++;
                m->st[r] = QDEM;
                m->pfo[r] = 0;
                m->tiss[r] = t;
                if (q_push(m, m->dq, &m->dqh, &m->dqt, r)) break;
                m->c[C_ISSUED_MISS]++;
            } else if (m->st[r] == QPF) {
                m->c[C_AN_MISS_QPF]++;
            } else {
                m->c[C_AN_MISS_BUSY]++;
            }
        }
        m->want[r] = 1;
    }
    for (uint32_t i = 0; i < n; i++) {           // m3 prio: queued prefetches of this call's records are promoted
        int r = recs[i];
        if (m->st[r] == QPF) {
            m->seq[r]++;
            m->st[r] = QDEM;
            if (q_push(m, m->dq, &m->dqh, &m->dqt, r)) break;
            m->c[C_PROMOTED]++;
        }
    }
    m->c[C_REQUESTS]++;
    m->c[C_NONHITS] += nn;
    m->c[C_HITS] += nh;
    m->c[C_STAGE_HITS] += nsh;
    m->c[C_MISSES] += nmiss;
    pthread_cond_broadcast(&m->cv);
    int waited = 0;
    for (;;) {
        int ok = 1;
        for (int q = 0; q < nn; q++)
            if (m->st[nonh[q]] != DONE) ok = 0;
        if (ok || m->err || m->stop) break;
        waited = 1;
        unsigned g = atomic_load_explicit(&m->gen, memory_order_acquire);
        pthread_mutex_unlock(&m->mu);
        while (atomic_load_explicit(&m->gen, memory_order_acquire) == g && !m->stop && !m->err)
            __asm__ volatile("yield");
        pthread_mutex_lock(&m->mu);
    }
    if (m->err || m->stop) {
        pthread_mutex_unlock(&m->mu);
        return m->err ? m->err : 3300;
    }
    if (waited) m->c[C_WAITS]++;
    uint64_t t_ready = now_ns();
    int vic[K8];
    if (victims(m, prot, nn, vic) != nn) {
        pthread_mutex_unlock(&m->mu);
        return 6000;
    }
    for (int q = 0; q < nn; q++) {
        int r = nonh[q], s = vic[q];
        int32_t old = m->slot2rec[s];
        if (old >= 0) {
            m->tab[old] = -1;
            m->c[C_EVICT]++;
        } else {
            m->c[C_EMPTY_FILL]++;
        }
        m->tab[r] = s;
        m->slot2rec[s] = r;
        m->pref[s] = 0;
        m->last[s] = 64u * k + 40u + (uint32_t)q;
        m->fb[65 + 2 * q] = (uint32_t)m->phys[r];
        m->fb[66 + 2 * q] = (uint32_t)s;
        m->pend[q] = m->phys[r];
        m->phys[r] = -1;
        m->want[r] = 0;
        if (m->pfo[r]) m->c[C_USED_PF]++;
    }
    m->npend = nn;
    m->pend_k = k;
    pthread_mutex_unlock(&m->mu);
    m->fb[64] = (uint32_t)nn;
    DMB();
    m->fb[0] = v;
    DMB();
    uint64_t t_plan = now_ns();
    int64_t st = (int64_t)(t_plan - t_seen);
    m->c[C_STALL_NS] += st;
    if (st > m->c[C_STALL_MAX_NS]) m->c[C_STALL_MAX_NS] = st;
    if (m->rqlog && m->rqcap > 0) {
        uint64_t *r = m->rqlog + 6 * (m->nrq % m->rqcap);
        r[0] = t_seen; r[1] = t_ready; r[2] = t_plan; r[3] = k;
        r[4] = (uint64_t)l | ((uint64_t)nn << 8) | ((uint64_t)nmiss << 16) | ((uint64_t)nsh << 24);
        r[5] = (uint64_t)waited;
    }
    m->nrq++;
    return 0;
}

static void *coord(void *arg) {
    m2_t *m = (m2_t *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    volatile uint32_t *db = m->fb + 512;
    uint32_t clk = m->fb[2];
    uint64_t active = now_ns();
    int parked = 1;
    while (!m->stop) {
        int run = m->running;
        DMB();
        if (!run) {                  // between runs: Python owns tab and the pool
            atomic_store(&m->park_ack, atomic_load(&m->park_req));
            parked = 1;
            nap(m->idle_us);
            continue;
        }
        if (parked) {
            parked = 0;
            clk = m->fb[2];
            active = now_ns();
        }
        if (m->npend) {
            pthread_mutex_lock(&m->mu);
            int had = m->npend;
            free_pending(m);
            if (had && !m->npend) pthread_cond_broadcast(&m->cv);
            pthread_mutex_unlock(&m->mu);
        }
        uint32_t p0 = m->pseq;
        int e = drain_posts(m);
        if (e) { m->err = e; break; }
        uint32_t v = *db;
        if (v != m->seen && v != 0) {
            DMB();
            uint64_t t_seen = now_ns();
            e = drain_posts(m);            // entries written before the doorbell are visible after it
            if (e) { m->err = e; break; }
            m->seen = v;
            active = t_seen;
            e = serve(m, v, t_seen);
            if (e) { m->err = e; break; }
            continue;
        }
        if (m->pseq != p0) {
            active = now_ns();
            continue;
        }
        uint32_t c = m->fb[2];
        uint64_t t = now_ns();
        if (c != clk) {
            clk = c;
            active = t;
        }
        if (t - active < 200000000ull) spin_pause(m->poll_us); else nap(m->idle_us);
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
    pthread_mutex_lock(&m->mu);
    pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
    return NULL;
}

// ------------------------------------------------------------------------------------------------ API
void *oio2_start(uint32_t *fb, int32_t *tab, uint32_t *last, uint32_t *pring, int nring, int L, int E, int C,
                 uint8_t *staging, int nphys, int64_t rec, int fd, int D, int DPF, int B, int reserve, int poll_us,
                 int idle_us, uint64_t *iolog, int64_t iocap, uint64_t *rqlog, int64_t rqcap) {
    if (D < 1 || D > MAXW || L * E > NREC_MAX || nphys > 32767 || nphys < 1 || C < K8) return NULL;
    m2_t *m = (m2_t *)calloc(1, sizeof(m2_t));
    if (!m) return NULL;
    m->fb = fb; m->tab = tab; m->last = last; m->pring = pring; m->nring = nring;
    m->L = L; m->E = E; m->C = C; m->nrec = L * E;
    m->staging = staging; m->nphys = nphys; m->rec = rec; m->fd = fd;
    m->D = D; m->DPF = DPF; m->B = B; m->reserve = reserve; m->poll_us = poll_us; m->idle_us = idle_us;
    m->iolog = iolog; m->iocap = iocap; m->rqlog = rqlog; m->rqcap = rqcap;
    int nr = m->nrec;
    m->slot2rec = (int32_t *)malloc(sizeof(int32_t) * (size_t)C);
    m->pref = (uint32_t *)calloc((size_t)C, sizeof(uint32_t));
    m->st = (uint8_t *)calloc((size_t)nr, 1);
    m->staged = (uint8_t *)calloc((size_t)nr, 1);
    m->want = (uint8_t *)calloc((size_t)nr, 1);
    m->pfo = (uint8_t *)calloc((size_t)nr, 1);
    m->seq = (uint32_t *)calloc((size_t)nr, sizeof(uint32_t));
    m->phys = (int16_t *)malloc(sizeof(int16_t) * (size_t)nr);
    m->tiss = (uint64_t *)calloc((size_t)nr, sizeof(uint64_t));
    m->sprev = (int32_t *)malloc(sizeof(int32_t) * (size_t)nr);
    m->snext = (int32_t *)malloc(sizeof(int32_t) * (size_t)nr);
    m->freel = (int16_t *)malloc(sizeof(int16_t) * (size_t)nphys);
    m->qcap = 1 << 16;
    m->dq = (qe_t *)malloc(sizeof(qe_t) * (size_t)m->qcap);
    m->pq = (qe_t *)malloc(sizeof(qe_t) * (size_t)m->qcap);
    for (int s = 0; s < C; s++) m->slot2rec[s] = -1;
    for (int r = 0; r < nr; r++) { m->phys[r] = -1; m->sprev[r] = m->snext[r] = -1; }
    m->shead = m->stail = -1;
    for (int i = 0; i < nphys; i++) m->freel[i] = (int16_t)(nphys - 1 - i);
    m->nfree = nphys;
    m->c[C_NFREE_MIN] = nphys;
    pthread_mutex_init(&m->mu, NULL);
    pthread_cond_init(&m->cv, NULL);
    atomic_init(&m->gen, 0u);
    atomic_init(&m->park_req, 0u);
    atomic_init(&m->park_ack, 0u);
    m->seen = fb[512];
    m->pseq = fb[8];
    if (pthread_create(&m->coord, NULL, coord, m) != 0) return NULL;
    for (int i = 0; i < D; i++) {
        m->wk[i].m = m;
        m->wk[i].id = i;
        if (pthread_create(&m->wth[i], NULL, worker, &m->wk[i]) != 0) { m->err = 8000; break; }
        m->nw = i + 1;
    }
    return m;
}

// Start of a decode run: tab (and the pool) as Python left them after prefill; the stage, the queues and the per-run
// counters start empty; pref = 0; the coordinator starts serving. No read may be in flight (oio2_end_run before).
int oio2_begin_run(void *h) {
    m2_t *m = (m2_t *)h;
    pthread_mutex_lock(&m->mu);
    if (m->fly || m->npend || m->scount) {
        pthread_mutex_unlock(&m->mu);
        return 1;
    }
    for (int s = 0; s < m->C; s++) { m->slot2rec[s] = -1; m->pref[s] = 0; }
    for (int r = 0; r < m->nrec; r++) {
        int32_t s = m->tab[r];
        if (s >= 0 && s < m->C) m->slot2rec[s] = r;
        m->want[r] = 0;
        m->pfo[r] = 0;
    }
    m->dqh = m->dqt = m->pqh = m->pqt = 0;
    int64_t nfm = m->c[C_NFREE_MIN];
    memset(m->c, 0, sizeof(m->c));
    m->c[C_NFREE_MIN] = m->nfree;
    (void)nfm;
    m->nio = 0;
    m->nrq = 0;
    m->seen = m->fb[512];
    m->pseq = m->fb[8];          // fb[8] only grows (Python never resets it), so older ring entries carry smaller seqs
    DMB();
    m->running = 1;
    pthread_mutex_unlock(&m->mu);
    return 0;
}

// End of a decode run (no gate pending): the coordinator stops serving; queued reads are dropped and in-flight ones
// finish (as m3's drain); staged data is dropped. Returns 0, or the error code.
int oio2_end_run(void *h) {
    m2_t *m = (m2_t *)h;
    m->running = 0;
    DMB();
    uint32_t req = atomic_fetch_add(&m->park_req, 1u) + 1u;
    while (atomic_load(&m->park_ack) != req && !m->done) nap(20);   // the coordinator has left its loop body
    DMB();
    pthread_mutex_lock(&m->mu);
    m->c[C_UNDRAINED_END] = (int64_t)(uint32_t)(m->fb[8] - m->pseq);
    for (int r = 0; r < m->nrec; r++) {
        if (m->st[r] == QPF || m->st[r] == QDEM) {
            m->st[r] = DONE;
            m->seq[r]++;
            m->c[C_DROPPED_END]++;
        }
    }
    m->dqh = m->dqt = m->pqh = m->pqt = 0;
    while (m->fly > 0 && !m->err) {
        unsigned g = atomic_load_explicit(&m->gen, memory_order_acquire);
        pthread_mutex_unlock(&m->mu);
        while (atomic_load_explicit(&m->gen, memory_order_acquire) == g && !m->err) __asm__ volatile("yield");
        pthread_mutex_lock(&m->mu);
    }
    while (m->shead >= 0) {
        int r = m->shead;
        stage_unlink(m, r);
        if (m->phys[r] >= 0) {
            free_phys(m, r);
            m->c[C_WASTED_END]++;
        }
    }
    for (int r = 0; r < m->nrec; r++) {
        if (m->phys[r] >= 0) free_phys(m, r);     // a wanted read left behind by an error
        m->want[r] = 0;
    }
    for (int i = 0; i < m->npend; i++) m->freel[m->nfree++] = m->pend[i];
    m->npend = 0;
    int e = m->err;
    pthread_mutex_unlock(&m->mu);
    if (m->nfree != m->nphys) return 9100;
    return e;
}

void oio2_stats(void *h, int64_t *out) {
    m2_t *m = (m2_t *)h;
    pthread_mutex_lock(&m->mu);
    for (int i = 0; i < NC; i++) out[i] = m->c[i];
    out[NC] = m->nio;
    out[NC + 1] = m->nrq;
    out[NC + 2] = m->err;
    out[NC + 3] = m->done ? 0 : 1;
    out[NC + 4] = m->nfree;
    out[NC + 5] = m->scount;
    out[NC + 6] = m->fly;
    out[NC + 7] = m->running;
    pthread_mutex_unlock(&m->mu);
}

int oio2_ncounters(void) { return NC; }

int64_t oio2_stop(void *h, double *cpu_s) {
    m2_t *m = (m2_t *)h;
    m->running = 0;
    m->stop = 1;
    DMB();
    pthread_mutex_lock(&m->mu);
    pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
    pthread_join(m->coord, NULL);
    for (int i = 0; i < m->nw; i++) {
        pthread_mutex_lock(&m->mu);
        pthread_cond_broadcast(&m->cv);
        pthread_mutex_unlock(&m->mu);
        pthread_join(m->wth[i], NULL);
    }
    *cpu_s = m->cpu_s;
    int64_t r = m->err ? -(int64_t)m->err : m->nrq;
    free(m->slot2rec); free(m->pref); free(m->st); free(m->staged); free(m->want); free(m->pfo); free(m->seq);
    free(m->phys); free(m->tiss); free(m->sprev); free(m->snext); free(m->freel); free(m->dq); free(m->pq);
    pthread_mutex_destroy(&m->mu);
    pthread_cond_destroy(&m->cv);
    free(m);
    return r;
}

// ------------------------------------------------------------------------------------------------ exact LRU warm-up
// gexport's warm pass: rows (nrows x 8 records, in access order: position-major, then layer) through an LRU of
// capacity C from empty: hits move to the end in s order, then each non-hit evicts the least recent record not in the
// row (if full) and goes to the end. out (C) = the pool's records, least recent first; returns their number.
int oio2_lru_warm(const int32_t *rows, int64_t nrows, int C, int nrec, int32_t *out) {
    int32_t *pv = (int32_t *)malloc(sizeof(int32_t) * (size_t)nrec);
    int32_t *nx = (int32_t *)malloc(sizeof(int32_t) * (size_t)nrec);
    uint8_t *in = (uint8_t *)calloc((size_t)nrec, 1);
    int head = -1, tail = -1, size = 0;
#define UNLINK(r) do { int p_ = pv[r], n_ = nx[r]; if (p_ >= 0) nx[p_] = n_; else head = n_; \
                       if (n_ >= 0) pv[n_] = p_; else tail = p_; } while (0)
#define APPEND(r) do { pv[r] = tail; nx[r] = -1; if (tail >= 0) nx[tail] = r; else head = r; tail = r; } while (0)
    for (int64_t i = 0; i < nrows; i++) {
        const int32_t *row = rows + 8 * i;
        for (int s = 0; s < 8; s++) {
            int r = row[s];
            if (in[r]) { UNLINK(r); APPEND(r); }
        }
        for (int s = 0; s < 8; s++) {
            int r = row[s];
            if (in[r] == 1) continue;
            int hit_now = 0;
            for (int j = 0; j < s; j++) if (row[j] == r) hit_now = 1;
            if (hit_now) continue;
            if (size >= C) {
                int v = head;
                while (v >= 0) {
                    int cur = 0;
                    for (int j = 0; j < 8; j++) if (row[j] == v) cur = 1;
                    if (!cur) break;
                    v = nx[v];
                }
                if (v < 0) { free(pv); free(nx); free(in); return -1; }
                UNLINK(v);
                in[v] = 0;
                size--;
            }
            APPEND(r);
            in[r] = 2;      // inserted in this row (a repeat in the row is then a hit: gexport's `r in pool`)
            size++;
        }
        for (int s = 0; s < 8; s++) if (in[row[s]] == 2) in[row[s]] = 1;
    }
#undef UNLINK
#undef APPEND
    int k = 0;
    for (int v = head; v >= 0; v = nx[v]) out[k++] = v;
    free(pv); free(nx); free(in);
    return k;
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

typedef struct {
    batch_t b;
    uint32_t *ids;
    uint8_t *dst[NP];
    int64_t plen[NP];
    pthread_t th[32];
    int nth;
} abatch_t;

void *oio2_read_start(int fd, int64_t rec, int layer, int E, const uint32_t *ids, int n, uint8_t **dst,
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
    if (a->nth == 0 && n > 0) bworker(&a->b);
    return a;
}

int oio2_read_wait(void *h) {
    abatch_t *a = (abatch_t *)h;
    if (!a) return EINVAL;
    for (int t = 0; t < a->nth; t++) pthread_join(a->th[t], NULL);
    int err = atomic_load(&a->b.err);
    free(a->ids);
    free(a);
    return err;
}

// Records recs[i] (layer * E + expert) into slot slots[i] of the 9 pool arrays (dst[p] + slot * plen[p]).
typedef struct {
    int fd;
    int64_t rec;
    const int32_t *recs, *slots;
    int n;
    uint8_t **dst;
    const int64_t *plen;
    atomic_int next;
    atomic_int err;
} sbatch_t;

static void *sworker(void *arg) {
    sbatch_t *b = (sbatch_t *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        int i = atomic_fetch_add(&b->next, 1);
        if (i >= b->n || atomic_load(&b->err)) break;
        uint8_t *d[NP];
        for (int p = 0; p < NP; p++) d[p] = b->dst[p] + (int64_t)b->slots[i] * b->plen[p];
        int r = preadv_rec(b->fd, d, b->plen, (int64_t)b->recs[i] * b->rec);
        if (r) {
            atomic_store(&b->err, r);
            break;
        }
    }
    return NULL;
}

int oio2_read_slots(int fd, int64_t rec, const int32_t *recs, const int32_t *slots, int n, uint8_t **dst,
                    const int64_t *plen, int nthreads) {
    if (n <= 0) return 0;
    sbatch_t b;
    b.fd = fd; b.rec = rec; b.recs = recs; b.slots = slots; b.n = n; b.dst = dst; b.plen = plen;
    atomic_init(&b.next, 0);
    atomic_init(&b.err, 0);
    if (nthreads > n) nthreads = n;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;
    pthread_t th[32];
    int started = 0;
    for (int t = 1; t < nthreads; t++) {
        if (pthread_create(&th[t], NULL, sworker, &b) != 0) break;
        started = t;
    }
    sworker(&b);
    for (int t = 1; t <= started; t++) pthread_join(th[t], NULL);
    return atomic_load(&b.err);
}

int oio2_read_batch(int fd, int64_t rec, int layer, int E, const uint32_t *ids, int n, uint8_t **dst,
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

// ------------------------------------------------------------------------------------------------ R0 test entry
// E3 R0 (i): post_entry on synthetic posts, in a coordinator with no threads, file or staging memory. tab (L*E int32,
// slot or -1) and pref0 (C) are the pool; stage0 (n0 records, oldest first) the FIFO stage; st0 (L*E) the record
// states (DONE 0, QPF 1, QDEM 2, FLY 3); posts: npost entries of PRW words, processed in order, with fb[2] = fb2[i].
// Out: pref (C), the stage after (stage_out, *nstage), the prefetch queue's records in order (q_out, *nq), the
// counters (cnt, NC). Returns post_entry's first non-zero code, else 0.
int oio2_test_post(const int32_t *tab, int L, int E, int C, int B, const uint32_t *pref0, const int32_t *stage0, int n0,
                   const uint8_t *st0, const uint32_t *posts, int npost, const uint32_t *fb2, uint32_t *pref_out,
                   int32_t *stage_out, int *nstage, int32_t *q_out, int *nq, int64_t *cnt) {
    if (L * E > NREC_MAX || C < 1 || B < 1 || n0 > B) return 9200;
    m2_t *m = (m2_t *)calloc(1, sizeof(m2_t));
    uint32_t *fb = (uint32_t *)calloc(1024, sizeof(uint32_t));
    int32_t *tb = (int32_t *)malloc(sizeof(int32_t) * (size_t)(L * E));
    if (!m || !fb || !tb) return 9201;
    memcpy(tb, tab, sizeof(int32_t) * (size_t)(L * E));
    m->fb = fb; m->tab = tb; m->L = L; m->E = E; m->C = C; m->nrec = L * E; m->B = B;
    int nr = m->nrec;
    m->nphys = 1;
    m->pref = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)C);
    memcpy(m->pref, pref0, sizeof(uint32_t) * (size_t)C);
    m->st = (uint8_t *)malloc((size_t)nr);
    memcpy(m->st, st0, (size_t)nr);
    m->staged = (uint8_t *)calloc((size_t)nr, 1);
    m->want = (uint8_t *)calloc((size_t)nr, 1);
    m->pfo = (uint8_t *)calloc((size_t)nr, 1);
    m->seq = (uint32_t *)calloc((size_t)nr, sizeof(uint32_t));
    m->phys = (int16_t *)malloc(sizeof(int16_t) * (size_t)nr);
    m->tiss = (uint64_t *)calloc((size_t)nr, sizeof(uint64_t));
    m->sprev = (int32_t *)malloc(sizeof(int32_t) * (size_t)nr);
    m->snext = (int32_t *)malloc(sizeof(int32_t) * (size_t)nr);
    m->freel = (int16_t *)malloc(sizeof(int16_t) * 4);
    m->qcap = 1 << 16;
    m->dq = (qe_t *)malloc(sizeof(qe_t) * (size_t)m->qcap);
    m->pq = (qe_t *)malloc(sizeof(qe_t) * (size_t)m->qcap);
    for (int r = 0; r < nr; r++) { m->phys[r] = -1; m->sprev[r] = m->snext[r] = -1; }
    m->shead = m->stail = -1;
    for (int i = 0; i < n0; i++) stage_push(m, stage0[i]);
    pthread_mutex_init(&m->mu, NULL);
    pthread_cond_init(&m->cv, NULL);
    int rc = 0;
    for (int i = 0; i < npost && !rc; i++) {
        fb[2] = fb2[i];
        rc = post_entry(m, (volatile uint32_t *)(posts + (size_t)PRW * i));
    }
    memcpy(pref_out, m->pref, sizeof(uint32_t) * (size_t)C);
    int ns = 0;
    for (int r = m->shead; r >= 0; r = m->snext[r]) stage_out[ns++] = r;
    *nstage = ns;
    int nqq = 0;
    for (uint64_t j = m->pqh; j < m->pqt; j++) q_out[nqq++] = m->pq[j % (uint64_t)m->qcap].r;
    *nq = nqq;
    for (int i = 0; i < NC; i++) cnt[i] = m->c[i];
    pthread_mutex_destroy(&m->mu);
    pthread_cond_destroy(&m->cv);
    free(m->pref); free(m->st); free(m->staged); free(m->want); free(m->pfo); free(m->seq); free(m->phys);
    free(m->tiss); free(m->sprev); free(m->snext); free(m->freel); free(m->dq); free(m->pq);
    free(tb); free(fb); free(m);
    return rc;
}
