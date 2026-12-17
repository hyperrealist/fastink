// Native row reads for fastq4/rowread.py: pread each (fd, offset, length) part of each row into a contiguous
// output, optionally after an F_RDADVISE read-ahead hint for every part, on `threads` threads (each a contiguous
// slice of rows). Called through ctypes, which releases the GIL for the whole call, so the reads do not compete
// with the Python thread that drives the GPU. Only bytes are copied; nothing is computed.
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <sys/types.h>
#include <unistd.h>

typedef struct {
    int64_t a, b;
    int nparts, row_bytes;
    const int32_t *fd;
    const int64_t *off;
    const int32_t *len;
    uint8_t *out;
    int err;
} job_t;

static void *run(void *arg) {
    job_t *j = (job_t *)arg;
    for (int64_t i = j->a; i < j->b; i++) {
        uint8_t *dst = j->out + i * (int64_t)j->row_bytes;
        for (int p = 0; p < j->nparts; p++) {
            int64_t q = i * j->nparts + p;
            int32_t want = j->len[q], got = 0;
            while (got < want) {
                ssize_t r = pread(j->fd[q], dst + got, (size_t)(want - got), (off_t)(j->off[q] + got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    j->err = errno;
                    return NULL;
                }
                if (r == 0) {
                    j->err = EIO;   // short read: past the end of the file
                    return NULL;
                }
                got += (int32_t)r;
            }
            dst += want;
        }
    }
    return NULL;
}

// Returns 0, or -errno of the first failed read. `row_bytes` must equal the sum of a row's part lengths.
int fq4_read_rows(int64_t nrows, int nparts, int row_bytes, const int32_t *fd, const int64_t *off,
                  const int32_t *len, uint8_t *out, int threads, int advise) {
    if (advise) {
        for (int64_t q = 0; q < nrows * nparts; q++) {
            struct radvisory ra = {.ra_offset = (off_t)off[q], .ra_count = len[q]};
            fcntl(fd[q], F_RDADVISE, &ra);   // a hint: a failure only loses the read-ahead
        }
    }
    int k = threads < 1 ? 1 : threads;
    if (k > 64) k = 64;
    if (k > nrows) k = (int)(nrows < 1 ? 1 : nrows);
    job_t jobs[64];
    pthread_t th[64];
    int started[64] = {0};
    for (int t = 0; t < k; t++) {
        jobs[t] = (job_t){.a = nrows * t / k, .b = nrows * (t + 1) / k, .nparts = nparts, .row_bytes = row_bytes,
                          .fd = fd, .off = off, .len = len, .out = out, .err = 0};
    }
    for (int t = 1; t < k; t++) {
        if (pthread_create(&th[t], NULL, run, &jobs[t]) == 0) {
            started[t] = 1;
        } else {
            run(&jobs[t]);   // no thread: read this slice here
        }
    }
    run(&jobs[0]);
    for (int t = 1; t < k; t++) {
        if (started[t]) pthread_join(th[t], NULL);
    }
    for (int t = 0; t < k; t++) {
        if (jobs[t].err) return -jobs[t].err;
    }
    return 0;
}
