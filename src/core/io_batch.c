/**
 * @file io_batch.c
 * @brief Batched positional reads over a per-thread io_uring, with a pread fallback.
 */

#include "core/io_batch.h"

#include <errno.h>
#include <time.h>

#if defined(__SANITIZE_THREAD__)
#undef GV_HAVE_LIBURING
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#undef GV_HAVE_LIBURING
#endif
#endif

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#include <fcntl.h>
#include <limits.h>
#endif

#ifdef GV_HAVE_LIBURING
#include <liburing.h>
#include <pthread.h>
#include <stdlib.h>

#define GV_IO_RING_DEPTH 256u
#endif

#define GV_IO_DEVICE_NS 40000

static _Thread_local int tl_device; /**< The last blocking batch of this thread waited for the device. */

static int64_t io_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

/** Read len bytes at off with blocking positional reads; returns bytes read or -errno. */
static long long io_read_sync(int fd, void *buf, size_t len, uint64_t off) {
    char *p = (char *)buf;
    size_t done = 0;
    while (done < len) {
#ifdef _WIN32
        HANDLE h = (HANDLE)_get_osfhandle(fd);
        if (h == INVALID_HANDLE_VALUE) return -EBADF;
        OVERLAPPED ov = {0};
        uint64_t at = off + done;
        ov.Offset = (DWORD)(at & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(at >> 32);
        DWORD got = 0;
        if (!ReadFile(h, p + done, (DWORD)(len - done), &got, &ov)) {
            return GetLastError() == ERROR_HANDLE_EOF ? (long long)done : -EIO;
        }
        if (got == 0) break;
        done += got;
#else
        ssize_t got = pread(fd, p + done, len - done, (off_t)(off + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (got == 0) break;
        done += (size_t)got;
#endif
    }
    return (long long)done;
}

#ifdef GV_HAVE_LIBURING

typedef struct {
    struct io_uring ring;
    int state;
} IoThreadRing;

static _Thread_local IoThreadRing tl_ring;
static pthread_key_t ring_key;
static pthread_once_t ring_key_once = PTHREAD_ONCE_INIT;

static void ring_release(void *arg) {
    IoThreadRing *r = (IoThreadRing *)arg;
    if (r && r->state == 1) io_uring_queue_exit(&r->ring);
    if (r) r->state = 0;
}

static void ring_key_create(void) {
    (void)pthread_key_create(&ring_key, ring_release);
}

/** The calling thread's ring, created on first use; NULL if io_uring is unavailable. */
static struct io_uring *thread_ring(void) {
    if (tl_ring.state == 1) return &tl_ring.ring;
    if (tl_ring.state == -1) return NULL;
    if (getenv("GV_IO_URING") && getenv("GV_IO_URING")[0] == '0') {
        tl_ring.state = -1;
        return NULL;
    }
    if (io_uring_queue_init(GV_IO_RING_DEPTH, &tl_ring.ring, 0) != 0) {
        tl_ring.state = -1;
        return NULL;
    }
    tl_ring.state = 1;
    (void)pthread_once(&ring_key_once, ring_key_create);
    (void)pthread_setspecific(ring_key, &tl_ring);
    return &tl_ring.ring;
}

/** Submit reqs[0..n) (n <= ring depth) and reap every completion. Returns 0, or -1 if the ring failed. */
static int ring_round(struct io_uring *ring, GV_IoRead *reqs, size_t n) {
    for (size_t i = 0; i < n; i++) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(ring);
        if (!sqe) return -1;
        io_uring_prep_read(sqe, reqs[i].fd, reqs[i].buf, (unsigned)reqs[i].len, reqs[i].off);
        io_uring_sqe_set_data64(sqe, (uint64_t)i);
    }
    size_t pending = n;
    int rc = io_uring_submit_and_wait(ring, (unsigned)n);
    if (rc < 0 && rc != -EINTR) return -1;
    while (pending > 0) {
        struct io_uring_cqe *cqe;
        rc = io_uring_wait_cqe(ring, &cqe);
        if (rc == -EINTR) continue;
        if (rc < 0) return -1;
        GV_IoRead *r = &reqs[io_uring_cqe_get_data64(cqe)];
        r->res = cqe->res;
        io_uring_cqe_seen(ring, cqe);
        pending--;
    }
    return 0;
}

#endif

/** Tell the kernel about every request ahead of the blocking reads, so that the device can serve them side by side. */
static void io_announce(const GV_IoRead *reqs, size_t n) {
    for (size_t i = 0; i < n; i++) {
#if defined(__APPLE__)
        struct radvisory ra = {.ra_offset = (off_t)reqs[i].off, .ra_count = (int)reqs[i].len};
        if (reqs[i].len <= INT_MAX) (void)fcntl(reqs[i].fd, F_RDADVISE, &ra);
#elif defined(POSIX_FADV_WILLNEED)
        (void)posix_fadvise(reqs[i].fd, (off_t)reqs[i].off, (off_t)reqs[i].len, POSIX_FADV_WILLNEED);
#endif
    }
}

/** Blocking reads of reqs[0..n); those after the first one the page cache cannot serve are announced. */
static void io_read_each(GV_IoRead *reqs, size_t n) {
    int slow = 0;
    if (n > 1 && tl_device) io_announce(reqs, n);
    for (size_t i = 0; i < n; i++) {
        int64_t start = n > 1 && !slow ? io_now_ns() : 0;
        reqs[i].res = io_read_sync(reqs[i].fd, reqs[i].buf, reqs[i].len, reqs[i].off);
        if (n < 2 || slow || io_now_ns() - start < GV_IO_DEVICE_NS) continue;
        slow = 1;
        if (!tl_device && n - i > 2) io_announce(reqs + i + 1, n - i - 1);
    }
    if (n > 1) tl_device = slow;
}

int gv_io_batch_async(void) {
#ifdef GV_HAVE_LIBURING
    return thread_ring() != NULL;
#else
    return 0;
#endif
}

int gv_io_read_batch(GV_IoRead *reqs, size_t n) {
    if (!reqs && n) return -1;
    size_t done = 0;
#ifdef GV_HAVE_LIBURING
    struct io_uring *ring = n > 1 ? thread_ring() : NULL;
    while (ring && done < n) {
        size_t chunk = n - done < GV_IO_RING_DEPTH ? n - done : GV_IO_RING_DEPTH;
        for (size_t i = done; i < done + chunk; i++) reqs[i].res = 0;
        if (ring_round(ring, reqs + done, chunk) != 0) {
            io_uring_queue_exit(ring);
            tl_ring.state = -1;
            break;
        }
        done += chunk;
    }
#endif
    if (done < n) io_read_each(reqs + done, n - done);
    int ok = 1;
    for (size_t i = 0; i < n; i++) {
        GV_IoRead *r = &reqs[i];
        if (i >= done) {
            ok &= r->res >= 0;
        } else if (r->res == -EAGAIN || r->res == -EINTR) {
            r->res = io_read_sync(r->fd, r->buf, r->len, r->off);
        } else if (r->res > 0 && (size_t)r->res < r->len) {
            long long more = io_read_sync(r->fd, (char *)r->buf + r->res, r->len - (size_t)r->res,
                                          r->off + (uint64_t)r->res);
            r->res = more < 0 ? more : r->res + more;
        }
        if (r->res < 0) ok = 0;
    }
    return ok ? 0 : -1;
}
