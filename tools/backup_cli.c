/**
 * @file backup_cli.c
 * @brief Command-line backup tool for GigaVector.
 *
 * Usage: gvbackup --source <db_path> --dest <backup_path> [options]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>

#include "storage/backup.h"
#include "cli_key.h"

static void print_usage(const char *program) {
    printf("GigaVector Backup Tool\n\n");
    printf("Usage: %s --source <db_path> --dest <backup_path> [options]\n\n", program);
    printf("Options:\n");
    printf("  -s, --source <path>     Source database file (required)\n");
    printf("  -d, --dest <path>       Destination backup file (required)\n");
    printf("  -c, --compress          Enable compression\n");
    printf("  -e, --encrypt <key>     Encrypt with password (visible in ps; prefer --key-file)\n");
    printf("  -K, --key-file <path>   Read the encryption password from a file\n");
    printf("                          (GV_BACKUP_KEY in the environment also works)\n");
    printf("  -n, --no-verify         Skip verification after backup\n");
    printf("  -v, --verbose           Verbose output\n");
    printf("  -h, --help              Show this help message\n");
    printf("\n");
    printf("Examples:\n");
    printf("  %s --source /data/vectors.gvdb --dest /backups/vectors.gvb\n", program);
    printf("  %s -s db.gvdb -d backup.gvb --compress --key-file /run/secrets/gv_key\n", program);
}

int main(int argc, char *argv[]) {
    const char *source = NULL;
    const char *dest = NULL;
    const char *encrypt_key = NULL;
    const char *key_file = NULL;
    char key_buf[GV_CLI_KEY_MAX];
    int compress = 0;
    int no_verify = 0;
    int verbose = 0;

    static struct option long_options[] = {
        {"source",    required_argument, 0, 's'},
        {"dest",      required_argument, 0, 'd'},
        {"compress",  no_argument,       0, 'c'},
        {"encrypt",   required_argument, 0, 'e'},
        {"key-file",  required_argument, 0, 'K'},
        {"no-verify", no_argument,       0, 'n'},
        {"verbose",   no_argument,       0, 'v'},
        {"help",      no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "s:d:ce:K:nvh", long_options, NULL)) != -1) {
        switch (opt) {
            case 's': source = optarg; break;
            case 'd': dest = optarg; break;
            case 'c': compress = 1; break;
            case 'e': encrypt_key = optarg; break;
            case 'K': key_file = optarg; break;
            case 'n': no_verify = 1; break;
            case 'v': verbose = 1; break;
            case 'h':
                print_usage(argv[0]);
                return 0;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }

    if (!source || !dest) {
        fprintf(stderr, "Error: --source and --dest are required\n\n");
        print_usage(argv[0]);
        return 1;
    }
    if (cli_resolve_key(encrypt_key, key_file, key_buf, sizeof(key_buf), &encrypt_key) != 0) {
        return 1;
    }

    if (verbose) {
        printf("GigaVector Backup\n");
        printf("  Source: %s\n", source);
        printf("  Destination: %s\n", dest);
        printf("  Compression: %s\n", compress ? "Yes" : "No");
        printf("  Encryption: %s\n", encrypt_key ? "Yes" : "No");
        printf("\n");
    }

    GV_BackupOptions options;
    backup_options_init(&options);
    options.compression = compress ? GV_BACKUP_COMPRESS_ZLIB : GV_BACKUP_COMPRESS_NONE;
    options.encryption_key = encrypt_key;
    options.verify_after = !no_verify;

    GV_BackupResult *result = backup_create_from_file(
        source, dest, &options,
        verbose ? cli_progress : NULL, NULL
    );

    cli_wipe_key(key_buf, sizeof(key_buf));
    return cli_finish(result, "Backup", "Backup created", dest, verbose);
}
