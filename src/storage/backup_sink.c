#define _GNU_SOURCE
#include "storage/backup_sink.h"
#include "core/sim_time.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#else
#include <sys/wait.h>
#endif

/**
 * @brief Create a new directory; @p tmpl ends in XXXXXX and receives its name. 0 or -1.
 *
 * Only this user can enter it, except on Windows, where it inherits the access rules of its parent.
 */
static int make_staging_dir(char *tmpl) {
#ifdef _WIN32
    return _mktemp_s(tmpl, strlen(tmpl) + 1) == 0 && _mkdir(tmpl) == 0 ? 0 : -1;
#else
    return mkdtemp(tmpl) != NULL ? 0 : -1;
#endif
}

int db_backup_to_sink(GV_Database *db, const char *object_name,
                      const GV_BackupOptions *options, const GV_BackupSink *sink) {
    if (!db || !object_name || !sink || !sink->put) return -1;

    char dir[] = "/tmp/gv_backup_XXXXXX";
    if (make_staging_dir(dir) != 0) return -1;
    char path[2 * sizeof(dir) + 24];
    snprintf(path, sizeof(path), "%s%s_%llu", dir, strrchr(dir, '/'), (unsigned long long)gv_time_now_ms());

    GV_BackupResult *res = backup_create(db, path, options, NULL, NULL);
    int ok = res && res->success;
    if (res) backup_result_free(res);
    if (ok) ok = sink->put(sink->ctx, object_name, path) == 0;
    unlink(path);
    rmdir(dir);
    return ok ? 0 : -1;
}

static int name_is_safe(const char *s) {
    if (!s || !*s) return 0;
    for (const char *p = s; *p; p++) {
        char c = *p;
        int ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                 (c >= '0' && c <= '9') || c == '/' || c == '.' ||
                 c == '-' || c == '_' || c == ':';
        if (!ok) return 0;
    }
    return 1;
}

static int expand_template(const char *tmpl, const char *file, const char *object,
                           char *out, size_t out_size) {
    size_t o = 0;
    for (const char *p = tmpl; *p; p++) {
        const char *sub = NULL;
        if (p[0] == '%' && p[1] == 'f') { sub = file; p++; }
        else if (p[0] == '%' && p[1] == 'o') { sub = object; p++; }
        if (sub) {
            size_t n = strlen(sub);
            if (o + n >= out_size) return -1;
            memcpy(out + o, sub, n); o += n;
        } else {
            if (o + 1 >= out_size) return -1;
            out[o++] = *p;
        }
    }
    out[o] = '\0';
    return 0;
}

int gv_backup_command_put(void *ctx, const char *object_name, const char *local_path) {
    const char *tmpl = (const char *)ctx;
    if (!tmpl || !object_name || !local_path) return -1;
    if (!name_is_safe(object_name)) return -1;
    if (!name_is_safe(local_path)) return -1;

    char cmd[4096];
    if (expand_template(tmpl, local_path, object_name, cmd, sizeof(cmd)) != 0) return -1;

    /* NOLINTNEXTLINE(cert-env33-c): operator-configured backup command; both %o and %f are validated by name_is_safe(). */
    int rc = system(cmd);
    if (rc == -1) return -1;
#ifdef WIFEXITED
    if (WIFEXITED(rc)) return WEXITSTATUS(rc);
#endif
    /* cppcheck-suppress identicalConditionAfterEarlyExit */
    return rc;
}
