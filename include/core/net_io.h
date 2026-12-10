/**
 * @file net_io.h
 * @brief TCP connect and full-read/full-write helpers shared by the RPC transports (POSIX).
 */

#ifndef GIGAVECTOR_GV_NET_IO_H
#define GIGAVECTOR_GV_NET_IO_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
#include <unistd.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <netinet/tcp.h>

/** @brief Set SO_NOSIGPIPE on socket @p fd where the platform has it. */
static inline void gv_net_nosigpipe(int fd) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
    (void)fd;
#endif
}

/**
 * @brief accept() that waits at most @p timeout_ms, so a server loop can re-check its stop flag.
 * @return client fd, or -1 with errno EAGAIN on timeout (shutdown() does not wake accept() on BSD).
 */
static inline int gv_net_accept_wait(int listen_fd, int timeout_ms, struct sockaddr *addr, socklen_t *addr_len) {
    struct pollfd pfd = {.fd = listen_fd, .events = POLLIN, .revents = 0};
    int rc = poll(&pfd, 1, timeout_ms);
    if (rc == 0) {
        errno = EAGAIN;
        return -1;
    }
    if (rc < 0) return -1;
    return accept(listen_fd, addr, addr_len);
}

/** @brief Write @p len bytes without raising SIGPIPE, retrying short/interrupted writes. @return 0 or -1. */
static inline int gv_net_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    int is_sock = 1;
#ifndef MSG_NOSIGNAL
    gv_net_nosigpipe(fd);
#endif
    while (len > 0) {
        ssize_t n;
        if (is_sock) {
#ifdef MSG_NOSIGNAL
            n = send(fd, p, len, MSG_NOSIGNAL);
#else
            n = send(fd, p, len, 0);
#endif
            if (n < 0 && errno == ENOTSOCK) { is_sock = 0; continue; }
        } else {
            n = write(fd, p, len);
        }
        if (n < 0) { if (errno == EINTR) continue; return -1; }
        if (n == 0) return -1;
        p += n; len -= (size_t)n;
    }
    return 0;
}

/** @brief Read exactly @p len bytes, retrying short/interrupted reads. @return 0 or -1. */
static inline int gv_net_read_all(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t n = read(fd, p, len);
        if (n < 0) { if (errno == EINTR) continue; return -1; }
        if (n == 0) return -1;
        p += n; len -= (size_t)n;
    }
    return 0;
}

/** @brief Make a read or write on @p fd that stalls for @p timeout_ms fail (0 = block forever). */
static inline void gv_net_set_io_timeout(int fd, uint32_t timeout_ms) {
    struct timeval tv;
    tv.tv_sec = (time_t)(timeout_ms / 1000);
    tv.tv_usec = (suseconds_t)((timeout_ms % 1000) * 1000);
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

/**
 * @brief Connect a TCP_NODELAY socket to @p host:@p port, trying every resolved address.
 * @param connect_timeout_ms per-address connect limit, 0 for none
 * @param io_timeout_ms stalled read/write limit on the socket, 0 for none
 * @return Connected socket, or -1.
 */
static inline int gv_net_connect(const char *host, uint16_t port,
                                 uint32_t connect_timeout_ms, uint32_t io_timeout_ms) {
    char port_str[8];
    snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (!host || getaddrinfo(host, port_str, &hints, &res) != 0 || !res) return -1;

    int wait_ms = connect_timeout_ms == 0 ? -1
                : (connect_timeout_ms > INT_MAX ? INT_MAX : (int)connect_timeout_ms);
    int fd = -1;
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0) (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int ok = connect(fd, ai->ai_addr, ai->ai_addrlen) == 0;
        if (!ok && errno == EINPROGRESS) {
            struct pollfd pfd = {.fd = fd, .events = POLLOUT};
            int err = 0;
            socklen_t errlen = sizeof(err);
            ok = poll(&pfd, 1, wait_ms) > 0 &&
                 getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &errlen) == 0 && err == 0;
        }
        if (ok) {
            if (flags >= 0) (void)fcntl(fd, F_SETFL, flags);
            break;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) return -1;

    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    gv_net_nosigpipe(fd);
    gv_net_set_io_timeout(fd, io_timeout_ms);
    return fd;
}

#endif /* GIGAVECTOR_GV_NET_IO_H */
