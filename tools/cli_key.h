/**
 * @file cli_key.h
 * @brief What the backup and restore tools share: the password, progress and the result report.
 */
#ifndef GIGAVECTOR_TOOLS_CLI_KEY_H
#define GIGAVECTOR_TOOLS_CLI_KEY_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "storage/backup.h"

#define GV_CLI_KEY_MAX 1024

/** @brief Read the first line of @p path into @p out (newline stripped); 0 on success. */
static int cli_key_from_file(const char *path, char *out, size_t out_size) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int ok = fgets(out, (int)out_size, f) != NULL;
    fclose(f);
    if (!ok) return -1;
    size_t n = strcspn(out, "\r\n");
    if (out[n] == '\0' && n + 1 == out_size) return -1;
    out[n] = '\0';
    return n > 0 ? 0 : -1;
}

/** @brief Pick the password into *@p out: argv value (warns), else --key-file into @p buf, else GV_BACKUP_KEY, else NULL; -1 on a key-file error. */
static int cli_resolve_key(const char *argv_key, const char *key_file, char *buf,
                           size_t buf_size, const char **out) {
    *out = NULL;
    if (argv_key) {
        fprintf(stderr, "Warning: passing the password on the command line exposes it to other "
                        "users; prefer --key-file or GV_BACKUP_KEY\n");
        *out = argv_key;
        return 0;
    }
    if (key_file) {
        if (cli_key_from_file(key_file, buf, buf_size) != 0) {
            fprintf(stderr, "Error: cannot read a password from key file '%s'\n", key_file);
            return -1;
        }
        *out = buf;
        return 0;
    }
    const char *env = getenv("GV_BACKUP_KEY");
    if (env && *env) *out = env;
    return 0;
}

/** @brief Overwrite @p buf so the password does not linger in memory. */
static void cli_wipe_key(char *buf, size_t n) {
    volatile char *p = buf;
    for (size_t i = 0; i < n; i++) p[i] = 0;
}

/** @brief Progress callback printing one self-overwriting line. */
static void cli_progress(size_t current, size_t total, void *user_data) {
    (void)user_data;
    if (total == 0) return;
    printf("\rProgress: %d%% (%zu / %zu vectors)", (int)((current * 100) / total), current, total);
    fflush(stdout);
    if (current == total) printf("\n");
}

/** @brief Print the outcome of @p action ("Backup"), free @p result and return the exit code. */
static int cli_finish(GV_BackupResult *result, const char *action, const char *done,
                      const char *dest, int verbose) {
    if (!result) {
        fprintf(stderr, "Error: %s failed (unknown error)\n", action);
        return 1;
    }
    int ok = result->success;
    if (!ok) {
        fprintf(stderr, "Error: %s\n", result->error_message ? result->error_message : "Unknown error");
    } else if (verbose) {
        printf("\n%s completed successfully!\n", action);
        printf("  Vectors: %llu\n", (unsigned long long)result->vectors_processed);
        printf("  Bytes: %llu\n", (unsigned long long)result->bytes_processed);
        printf("  Time: %.2f seconds\n", result->elapsed_seconds);
    } else {
        printf("%s: %s\n", done, dest);
    }
    backup_result_free(result);
    return ok ? 0 : 1;
}

#endif
