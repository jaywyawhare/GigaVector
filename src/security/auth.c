/**
 * @file auth.c
 * @brief Authentication implementation.
 */

#include "security/auth.h"
#include "security/crypto.h"
#include "core/memory.h"
#include "core/utils.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <pthread.h>
#ifdef __linux__
#include <sys/random.h>
#elif defined(_WIN32)
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#endif

#define MAX_API_KEYS 256
#define KEY_ID_LEN 16
#define KEY_LEN 32
#define HASH_LEN 32

/**
 * @brief API key entry.
 */
typedef struct {
    char key_id[KEY_ID_LEN * 2 + 1];
    char key_hash[HASH_LEN * 2 + 1];
    unsigned char key_hash_raw[HASH_LEN];
    int key_hash_raw_valid;
    char *description;
    uint64_t created_at;
    uint64_t expires_at;
    int enabled;
    GV_AuthScope scope;
} APIKeyEntry;

/**
 * @brief Auth manager internal structure.
 */
struct GV_AuthManager {
    GV_AuthConfig config;
    APIKeyEntry keys[MAX_API_KEYS];
    size_t key_count;
    pthread_rwlock_t rwlock;
};

#define ROTRIGHT(a,b) (((a) >> (b)) | ((a) << (32-(b))))
#define CH(x,y,z) (((x) & (y)) ^ (~(x) & (z)))
#define MAJ(x,y,z) (((x) & (y)) ^ ((x) & (z)) ^ ((y) & (z)))
#define EP0(x) (ROTRIGHT(x,2) ^ ROTRIGHT(x,13) ^ ROTRIGHT(x,22))
#define EP1(x) (ROTRIGHT(x,6) ^ ROTRIGHT(x,11) ^ ROTRIGHT(x,25))
#define SIG0(x) (ROTRIGHT(x,7) ^ ROTRIGHT(x,18) ^ ((x) >> 3))
#define SIG1(x) (ROTRIGHT(x,17) ^ ROTRIGHT(x,19) ^ ((x) >> 10))

static const uint32_t k[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

void auth_sha256_init(GV_Sha256Ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667;
    ctx->state[1] = 0xbb67ae85;
    ctx->state[2] = 0x3c6ef372;
    ctx->state[3] = 0xa54ff53a;
    ctx->state[4] = 0x510e527f;
    ctx->state[5] = 0x9b05688c;
    ctx->state[6] = 0x1f83d9ab;
    ctx->state[7] = 0x5be0cd19;
}

/** @brief Compress one 64-byte block into @p ctx->state. */
static void sha256_transform(GV_Sha256Ctx *ctx, const uint8_t data[]) {
    uint32_t a, b, c, d, e, f, g, h, i, j, t1, t2, m[64];

    for (i = 0, j = 0; i < 16; ++i, j += 4)
        m[i] = ((uint32_t)data[j] << 24) | ((uint32_t)data[j + 1] << 16) |
               ((uint32_t)data[j + 2] << 8) | ((uint32_t)data[j + 3]);
    for (; i < 64; ++i)
        m[i] = SIG1(m[i - 2]) + m[i - 7] + SIG0(m[i - 15]) + m[i - 16];

    a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; d = ctx->state[3];
    e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h = ctx->state[7];

    for (i = 0; i < 64; ++i) {
        t1 = h + EP1(e) + CH(e,f,g) + k[i] + m[i];
        t2 = EP0(a) + MAJ(a,b,c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

void auth_sha256_update(GV_Sha256Ctx *ctx, const void *data, size_t len) {
    if (len == 0) return;
    const uint8_t *p = (const uint8_t *)data;
    if (ctx->datalen > 0) {
        size_t take = 64 - ctx->datalen;
        if (take > len) take = len;
        memcpy(ctx->data + ctx->datalen, p, take);
        ctx->datalen += (uint32_t)take;
        p += take;
        len -= take;
        if (ctx->datalen < 64) return;
        sha256_transform(ctx, ctx->data);
        ctx->bitlen += 512;
        ctx->datalen = 0;
    }
    while (len >= 64) {
        sha256_transform(ctx, p);
        ctx->bitlen += 512;
        p += 64;
        len -= 64;
    }
    if (len > 0) {
        memcpy(ctx->data, p, len);
        ctx->datalen = (uint32_t)len;
    }
}

void auth_sha256_final(GV_Sha256Ctx *ctx, unsigned char *hash) {
    uint32_t i = ctx->datalen;

    if (ctx->datalen < 56) {
        ctx->data[i++] = 0x80;
        while (i < 56) ctx->data[i++] = 0x00;
    } else {
        ctx->data[i++] = 0x80;
        while (i < 64) ctx->data[i++] = 0x00;
        sha256_transform(ctx, ctx->data);
        memset(ctx->data, 0, 56);
    }

    ctx->bitlen += ctx->datalen * 8;
    ctx->data[63] = (uint8_t)(ctx->bitlen);
    ctx->data[62] = (uint8_t)(ctx->bitlen >> 8);
    ctx->data[61] = (uint8_t)(ctx->bitlen >> 16);
    ctx->data[60] = (uint8_t)(ctx->bitlen >> 24);
    ctx->data[59] = (uint8_t)(ctx->bitlen >> 32);
    ctx->data[58] = (uint8_t)(ctx->bitlen >> 40);
    ctx->data[57] = (uint8_t)(ctx->bitlen >> 48);
    ctx->data[56] = (uint8_t)(ctx->bitlen >> 56);
    sha256_transform(ctx, ctx->data);

    for (i = 0; i < 4; ++i) {
        hash[i]      = (ctx->state[0] >> (24 - i * 8)) & 0x000000ff;
        hash[i + 4]  = (ctx->state[1] >> (24 - i * 8)) & 0x000000ff;
        hash[i + 8]  = (ctx->state[2] >> (24 - i * 8)) & 0x000000ff;
        hash[i + 12] = (ctx->state[3] >> (24 - i * 8)) & 0x000000ff;
        hash[i + 16] = (ctx->state[4] >> (24 - i * 8)) & 0x000000ff;
        hash[i + 20] = (ctx->state[5] >> (24 - i * 8)) & 0x000000ff;
        hash[i + 24] = (ctx->state[6] >> (24 - i * 8)) & 0x000000ff;
        hash[i + 28] = (ctx->state[7] >> (24 - i * 8)) & 0x000000ff;
    }
}

int auth_sha256(const void *data, size_t len, unsigned char *hash_out) {
    if (!data || !hash_out) return -1;

    GV_Sha256Ctx ctx;
    auth_sha256_init(&ctx);
    auth_sha256_update(&ctx, data, len);
    auth_sha256_final(&ctx, hash_out);

    return 0;
}

void auth_hmac_sha256_key(GV_HmacSha256Key *hk, const unsigned char *key, size_t key_len) {
    unsigned char block[64];
    unsigned char pad[64];
    memset(block, 0, sizeof(block));
    if (key_len > 64) {
        auth_sha256(key, key_len, block);
    } else if (key_len > 0) {
        memcpy(block, key, key_len);
    }
    for (int i = 0; i < 64; i++) pad[i] = block[i] ^ 0x36;
    auth_sha256_init(&hk->inner);
    auth_sha256_update(&hk->inner, pad, 64);
    for (int i = 0; i < 64; i++) pad[i] = block[i] ^ 0x5c;
    auth_sha256_init(&hk->outer);
    auth_sha256_update(&hk->outer, pad, 64);
    gv_secure_zero(block, sizeof(block));
    gv_secure_zero(pad, sizeof(pad));
}

void auth_hmac_sha256_begin(const GV_HmacSha256Key *hk, GV_Sha256Ctx *work) {
    *work = hk->inner;
}

void auth_hmac_sha256_end(const GV_HmacSha256Key *hk, GV_Sha256Ctx *work, unsigned char *mac_out) {
    unsigned char inner_hash[32];
    auth_sha256_final(work, inner_hash);
    GV_Sha256Ctx outer = hk->outer;
    auth_sha256_update(&outer, inner_hash, 32);
    auth_sha256_final(&outer, mac_out);
}

void auth_hmac_sha256(const GV_HmacSha256Key *hk, const void *data, size_t len,
                      unsigned char *mac_out) {
    GV_Sha256Ctx work;
    auth_hmac_sha256_begin(hk, &work);
    auth_sha256_update(&work, data, len);
    auth_hmac_sha256_end(hk, &work, mac_out);
}

void auth_to_hex(const unsigned char *hash, size_t hash_len, char *hex_out) {
    static const char hex_chars[] = "0123456789abcdef";
    for (size_t i = 0; i < hash_len; i++) {
        hex_out[i * 2] = hex_chars[(hash[i] >> 4) & 0x0f];
        hex_out[i * 2 + 1] = hex_chars[hash[i] & 0x0f];
    }
    hex_out[hash_len * 2] = '\0';
}

static const uint8_t hex_lut[256] = {
    ['0'] = 1, ['1'] = 2, ['2'] = 3, ['3'] = 4, ['4'] = 5,
    ['5'] = 6, ['6'] = 7, ['7'] = 8, ['8'] = 9, ['9'] = 10,
    ['a'] = 11, ['b'] = 12, ['c'] = 13, ['d'] = 14, ['e'] = 15, ['f'] = 16,
    ['A'] = 11, ['B'] = 12, ['C'] = 13, ['D'] = 14, ['E'] = 15, ['F'] = 16,
};

/** @brief Decode 2*@p len hex chars into @p out; returns 0 on success, -1 on a non-hex char. */
static int hex_decode(const char *hex, size_t len, unsigned char *out) {
    unsigned int bad = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t hi = hex_lut[(unsigned char)hex[i * 2]];
        uint8_t lo = hex_lut[(unsigned char)hex[i * 2 + 1]];
        bad |= (hi == 0) | (lo == 0);
        out[i] = (unsigned char)(((hi - 1) << 4) | ((lo - 1) & 0x0f));
    }
    return bad ? -1 : 0;
}

/** @brief Cache the raw digest of @p entry->key_hash when it is canonical lowercase hex. */
static void entry_cache_raw_hash(APIKeyEntry *entry) {
    char canon[HASH_LEN * 2 + 1];
    entry->key_hash_raw_valid =
        strlen(entry->key_hash) == HASH_LEN * 2 &&
        hex_decode(entry->key_hash, HASH_LEN, entry->key_hash_raw) == 0 &&
        (auth_to_hex(entry->key_hash_raw, HASH_LEN, canon), strcmp(canon, entry->key_hash) == 0);
}


static const GV_AuthConfig DEFAULT_CONFIG = {
    .type = GV_AUTH_NONE,
    .jwt = {
        .secret = NULL,
        .secret_len = 0,
        .issuer = NULL,
        .audience = NULL,
        .clock_skew_seconds = 60
    }
};

void auth_config_init(GV_AuthConfig *config) {
    if (!config) return;
    *config = DEFAULT_CONFIG;
}

/** @brief Free the manager's private copies of the JWT config strings (secret wiped first). */
static void auth_free_config_strings(GV_AuthManager *auth) {
    if (auth->config.jwt.secret) {
        gv_secure_zero((void *)auth->config.jwt.secret, auth->config.jwt.secret_len);
        gv_free((void *)auth->config.jwt.secret);
    }
    gv_free((void *)auth->config.jwt.issuer);
    gv_free((void *)auth->config.jwt.audience);
    auth->config.jwt.secret = NULL;
    auth->config.jwt.issuer = NULL;
    auth->config.jwt.audience = NULL;
}

/** @brief Index of the entry with @p key_id, or -1 (caller holds the lock). */
static int find_key_index(const GV_AuthManager *auth, const char *key_id) {
    for (size_t i = 0; i < auth->key_count; i++) {
        if (strcmp(auth->keys[i].key_id, key_id) == 0) return (int)i;
    }
    return -1;
}

/** @brief Drop revoked and expired entries to make room; returns 1 if a slot is free (caller holds the write lock). */
static int reclaim_key_slots(GV_AuthManager *auth) {
    if (auth->key_count < MAX_API_KEYS) return 1;
    uint64_t now = (uint64_t)time(NULL);
    size_t kept = 0;
    for (size_t i = 0; i < auth->key_count; i++) {
        APIKeyEntry *e = &auth->keys[i];
        if (!e->enabled || (e->expires_at > 0 && e->expires_at < now)) {
            gv_free(e->description);
            continue;
        }
        if (kept != i) auth->keys[kept] = *e;
        kept++;
    }
    memset(&auth->keys[kept], 0, (auth->key_count - kept) * sizeof(APIKeyEntry));
    auth->key_count = kept;
    return kept < MAX_API_KEYS;
}

GV_AuthManager *auth_create(const GV_AuthConfig *config) {
    GV_AuthManager *auth = gv_calloc(1, sizeof(GV_AuthManager));
    if (!auth) return NULL;

    auth->config = config ? *config : DEFAULT_CONFIG;
    auth->config.jwt.secret = NULL;
    auth->config.jwt.issuer = NULL;
    auth->config.jwt.audience = NULL;
    if (config && config->jwt.secret) {
        size_t slen = config->jwt.secret_len ? config->jwt.secret_len : strlen(config->jwt.secret);
        char *secret = gv_alloc(slen + 1);
        if (!secret) goto fail;
        memcpy(secret, config->jwt.secret, slen);
        secret[slen] = '\0';
        auth->config.jwt.secret = secret;
        auth->config.jwt.secret_len = slen;
    }
    if (config && config->jwt.issuer &&
        !(auth->config.jwt.issuer = gv_dup_cstr(config->jwt.issuer))) goto fail;
    if (config && config->jwt.audience &&
        !(auth->config.jwt.audience = gv_dup_cstr(config->jwt.audience))) goto fail;

    if (pthread_rwlock_init(&auth->rwlock, NULL) != 0) goto fail;

    return auth;

fail:
    auth_free_config_strings(auth);
    gv_free(auth);
    return NULL;
}

void auth_destroy(GV_AuthManager *auth) {
    if (!auth) return;

    for (size_t i = 0; i < auth->key_count; i++) {
        gv_free(auth->keys[i].description);
    }
    auth_free_config_strings(auth);

    pthread_rwlock_destroy(&auth->rwlock);
    gv_free(auth);
}

int auth_generate_api_key(GV_AuthManager *auth, const char *description,
                              uint64_t expires_at, char *key_out, char *key_id_out) {
    return auth_generate_api_key_scoped(auth, description, expires_at,
                                        GV_SCOPE_READ_WRITE, key_out, key_id_out);
}

int auth_generate_api_key_scoped(GV_AuthManager *auth, const char *description,
                                     uint64_t expires_at, GV_AuthScope scope,
                                     char *key_out, char *key_id_out) {
    if (!auth || !key_out || !key_id_out) return -1;

    pthread_rwlock_wrlock(&auth->rwlock);

    if (!reclaim_key_slots(auth)) {
        pthread_rwlock_unlock(&auth->rwlock);
        return -1;
    }

    unsigned char key_id_bytes[KEY_ID_LEN];
    unsigned char key_bytes[KEY_LEN];
    int attempts = 0;
    do {
        if (++attempts > 8 ||
            gv_secure_random_bytes(key_id_bytes, KEY_ID_LEN) != 0 ||
            gv_secure_random_bytes(key_bytes, KEY_LEN) != 0) {
            pthread_rwlock_unlock(&auth->rwlock);
            return -1;
        }
        auth_to_hex(key_id_bytes, KEY_ID_LEN, key_id_out);
    } while (find_key_index(auth, key_id_out) >= 0);
    auth_to_hex(key_bytes, KEY_LEN, key_out);

    /* Hash the key for storage */
    unsigned char hash[HASH_LEN];
    auth_sha256(key_bytes, KEY_LEN, hash);

    APIKeyEntry *entry = &auth->keys[auth->key_count];
    strncpy(entry->key_id, key_id_out, sizeof(entry->key_id) - 1);
    auth_to_hex(hash, HASH_LEN, entry->key_hash);
    memcpy(entry->key_hash_raw, hash, HASH_LEN);
    entry->key_hash_raw_valid = 1;
    entry->description = description ? gv_dup_cstr(description) : NULL;
    entry->created_at = (uint64_t)time(NULL);
    entry->expires_at = expires_at;
    entry->enabled = 1;
    entry->scope = scope;

    auth->key_count++;

    pthread_rwlock_unlock(&auth->rwlock);
    return 0;
}

int auth_add_api_key(GV_AuthManager *auth, const char *key_id,
                         const char *key_hash, const char *description,
                         uint64_t expires_at) {
    if (!auth || !key_id || !key_hash) return -1;

    pthread_rwlock_wrlock(&auth->rwlock);

    if (key_id[0] == '\0' || strlen(key_id) >= KEY_ID_LEN * 2 + 1 ||
        strlen(key_hash) != HASH_LEN * 2 || find_key_index(auth, key_id) >= 0 ||
        !reclaim_key_slots(auth)) {
        pthread_rwlock_unlock(&auth->rwlock);
        return -1;
    }

    APIKeyEntry candidate;
    memset(&candidate, 0, sizeof(candidate));
    strncpy(candidate.key_hash, key_hash, sizeof(candidate.key_hash) - 1);
    entry_cache_raw_hash(&candidate);
    if (!candidate.key_hash_raw_valid) {
        pthread_rwlock_unlock(&auth->rwlock);
        return -1;
    }
    for (size_t i = 0; i < auth->key_count; i++) {
        if (auth->keys[i].key_hash_raw_valid &&
            memcmp(auth->keys[i].key_hash_raw, candidate.key_hash_raw, HASH_LEN) == 0) {
            pthread_rwlock_unlock(&auth->rwlock);
            return -1;
        }
    }

    APIKeyEntry *entry = &auth->keys[auth->key_count];
    *entry = candidate;
    strncpy(entry->key_id, key_id, sizeof(entry->key_id) - 1);
    entry->description = description ? gv_dup_cstr(description) : NULL;
    entry->created_at = (uint64_t)time(NULL);
    entry->expires_at = expires_at;
    entry->enabled = 1;
    entry->scope = GV_SCOPE_READ_WRITE;  /* pre-hashed keys default to full access */

    auth->key_count++;

    pthread_rwlock_unlock(&auth->rwlock);
    return 0;
}

int auth_revoke_api_key(GV_AuthManager *auth, const char *key_id) {
    if (!auth || !key_id) return -1;

    pthread_rwlock_wrlock(&auth->rwlock);

    int idx = find_key_index(auth, key_id);
    if (idx >= 0) auth->keys[idx].enabled = 0;

    pthread_rwlock_unlock(&auth->rwlock);
    return idx >= 0 ? 0 : -1;
}

int auth_list_api_keys(GV_AuthManager *auth, GV_APIKey **keys, size_t *count) {
    if (!auth || !keys || !count) return -1;

    pthread_rwlock_rdlock(&auth->rwlock);

    *count = auth->key_count;
    if (*count == 0) {
        *keys = NULL;
        pthread_rwlock_unlock(&auth->rwlock);
        return 0;
    }

    *keys = gv_alloc(*count * sizeof(GV_APIKey));
    if (!*keys) {
        pthread_rwlock_unlock(&auth->rwlock);
        return -1;
    }

    for (size_t i = 0; i < *count; i++) {
        (*keys)[i].key_id = gv_dup_cstr(auth->keys[i].key_id);
        (*keys)[i].key_hash = gv_dup_cstr(auth->keys[i].key_hash);
        (*keys)[i].description = auth->keys[i].description ? gv_dup_cstr(auth->keys[i].description) : NULL;
        (*keys)[i].created_at = auth->keys[i].created_at;
        (*keys)[i].expires_at = auth->keys[i].expires_at;
        (*keys)[i].enabled = auth->keys[i].enabled;
        (*keys)[i].scope = auth->keys[i].scope;
    }

    pthread_rwlock_unlock(&auth->rwlock);
    return 0;
}

void auth_free_api_keys(GV_APIKey *keys, size_t count) {
    if (!keys) return;
    for (size_t i = 0; i < count; i++) {
        gv_free(keys[i].key_id);
        gv_free(keys[i].key_hash);
        gv_free(keys[i].description);
    }
    gv_free(keys);
}

/** @brief Shared API-key verification; fills @p identity and/or @p scope_out on success. */
static GV_AuthResult api_key_verify(GV_AuthManager *auth, const char *api_key,
                                    GV_Identity *identity, GV_AuthScope *scope_out) {
    if (!auth || !api_key) return GV_AUTH_MISSING;

    size_t key_len = strlen(api_key);
    if (key_len != KEY_LEN * 2) return GV_AUTH_INVALID_FORMAT;

    unsigned char key_bytes[KEY_LEN];
    if (hex_decode(api_key, KEY_LEN, key_bytes) != 0) {
        return GV_AUTH_INVALID_FORMAT;
    }

    unsigned char hash[HASH_LEN];
    auth_sha256(key_bytes, KEY_LEN, hash);
    gv_secure_zero(key_bytes, sizeof(key_bytes));

    pthread_rwlock_rdlock(&auth->rwlock);

    uint64_t now = (uint64_t)time(NULL);

    for (size_t i = 0; i < auth->key_count; i++) {
        const APIKeyEntry *entry = &auth->keys[i];
        if (!entry->key_hash_raw_valid ||
            crypto_constant_time_compare(entry->key_hash_raw, hash, HASH_LEN) != 0) {
            continue;
        }
        if (!entry->enabled) {
            pthread_rwlock_unlock(&auth->rwlock);
            return GV_AUTH_INVALID_KEY;
        }
        if (entry->expires_at > 0 && entry->expires_at < now) {
            pthread_rwlock_unlock(&auth->rwlock);
            return GV_AUTH_EXPIRED;
        }

        if (identity) {
            memset(identity, 0, sizeof(*identity));
            identity->key_id = gv_dup_cstr(entry->key_id);
            identity->subject = gv_dup_cstr(entry->key_id);
            identity->auth_time = now;
            identity->expires_at = entry->expires_at;
            identity->scope = entry->scope;
        }
        if (scope_out) *scope_out = entry->scope;

        pthread_rwlock_unlock(&auth->rwlock);
        return GV_AUTH_SUCCESS;
    }

    pthread_rwlock_unlock(&auth->rwlock);
    return GV_AUTH_INVALID_KEY;
}

GV_AuthResult auth_verify_api_key(GV_AuthManager *auth, const char *api_key,
                                      GV_Identity *identity) {
    return api_key_verify(auth, api_key, identity, NULL);
}

/* Minimal JSON string extraction for JWT claims */

static int jwt_extract_uint64(const char *json, const char *key, uint64_t *out) {
    char pattern[128];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *pos = strstr(json, pattern);
    if (!pos) return -1;
    pos += strlen(pattern);
    while (*pos == ' ' || *pos == ':') pos++;
    if (*pos < '0' || *pos > '9') return -1;
    *out = (uint64_t)strtoull(pos, NULL, 10);
    return 0;
}

/*
 * Parse the JWT header segment and verify that its "alg" claim is exactly
 * the algorithm we are able to verify.  This verifier only implements HS256,
 * so any other value (including "none", "RS256", "ES256", etc.) MUST be
 * rejected.  Accepting a JWT whose header advertises a different algorithm
 * than the one we actually check enables classic algorithm-confusion attacks
 * (e.g. alg:none forgery, or RS256->HS256 downgrade where the public key is
 * used as an HMAC secret).  Fail closed on any parse failure.
 *
 * Returns 0 if the header alg == "HS256", -1 otherwise.
 */
static int jwt_header_alg_is_hs256(const char *token, const char *dot1) {
    unsigned char decoded[512];
    size_t decoded_len = sizeof(decoded);
    size_t header_b64_len = (size_t)(dot1 - token);
    if (header_b64_len == 0) return -1;
    if (crypto_base64url_decode(token, header_b64_len, decoded, &decoded_len) != 0) {
        return -1;
    }
    if (decoded_len >= sizeof(decoded)) decoded_len = sizeof(decoded) - 1;
    decoded[decoded_len] = '\0';

    char alg[64] = {0};
    if (gv_json_extract_string((const char *)decoded, "alg", alg, sizeof(alg)) != 0) {
        /* No alg present -> reject. */
        return -1;
    }
    if (strcmp(alg, "HS256") != 0) {
        return -1;
    }
    return 0;
}

/** @brief Case-sensitive whole-word search for @p word in a space-separated list. */
static int claim_has_word(const char *list, const char *word) {
    size_t wl = strlen(word);
    for (const char *p = list; *p; ) {
        while (*p == ' ') p++;
        const char *e = p;
        while (*e && *e != ' ') e++;
        if ((size_t)(e - p) == wl && strncmp(p, word, wl) == 0) return 1;
        p = e;
    }
    return 0;
}

GV_AuthScope auth_scope_from_claim(const char *scope_claim, const char *role_claim) {
    if (scope_claim) {
        if (claim_has_word(scope_claim, "admin")) return GV_SCOPE_ADMIN;
        if (claim_has_word(scope_claim, "write")) return GV_SCOPE_READ_WRITE;
        return GV_SCOPE_READ_ONLY;
    }
    if (role_claim) {
        if (strcmp(role_claim, "admin") == 0) return GV_SCOPE_ADMIN;
        if (strcmp(role_claim, "writer") == 0) return GV_SCOPE_READ_WRITE;
        return GV_SCOPE_READ_ONLY;
    }
    return GV_SCOPE_READ_WRITE;
}

/** @brief Scope carried by a verified JWT payload ("scope" wins over "role"). */
static GV_AuthScope jwt_payload_scope(const char *payload_json) {
    char scope[256], role[64];
    int has_scope = gv_json_extract_string(payload_json, "scope", scope, sizeof(scope)) == 0;
    int has_role = gv_json_extract_string(payload_json, "role", role, sizeof(role)) == 0;
    return auth_scope_from_claim(has_scope ? scope : NULL, has_role ? role : NULL);
}

static GV_AuthResult jwt_verify(GV_AuthManager *auth, const char *token,
                                GV_Identity *identity, GV_AuthScope *scope_out);

GV_AuthResult auth_verify_jwt(GV_AuthManager *auth, const char *token,
                                  GV_Identity *identity) {
    return jwt_verify(auth, token, identity, NULL);
}

static GV_AuthResult jwt_verify(GV_AuthManager *auth, const char *token,
                                GV_Identity *identity, GV_AuthScope *scope_out) {
    if (!auth || !token) return GV_AUTH_MISSING;

    /* JWT has three dot-separated segments: header.payload.signature */
    const char *dot1 = strchr(token, '.');
    if (!dot1) return GV_AUTH_INVALID_FORMAT;

    const char *dot2 = strchr(dot1 + 1, '.');
    if (!dot2) return GV_AUTH_INVALID_FORMAT;

    if (auth->config.jwt.secret == NULL) {
        return GV_AUTH_INVALID_SIGNATURE;
    }
    /* Reject an empty secret: with key length 0 the HMAC key degenerates to the
     * fixed ipad/opad constants, so anyone could forge a valid HS256 token. */
    {
        size_t slen = auth->config.jwt.secret_len;
        if (slen == 0) slen = strlen(auth->config.jwt.secret);
        if (slen == 0) return GV_AUTH_INVALID_SIGNATURE;
    }

    /*
     * Pin the algorithm to HS256 (the only alg this verifier checks) BEFORE
     * doing any signature work.  Rejects alg:none and any asymmetric alg to
     * prevent algorithm-confusion / downgrade attacks.
     */
    if (jwt_header_alg_is_hs256(token, dot1) != 0) {
        return GV_AUTH_INVALID_SIGNATURE;
    }

    size_t signed_len = (size_t)(dot2 - token);

    size_t secret_len = auth->config.jwt.secret_len;
    if (secret_len == 0) secret_len = strlen(auth->config.jwt.secret);

    GV_HmacSha256Key hk;
    auth_hmac_sha256_key(&hk, (const unsigned char *)auth->config.jwt.secret, secret_len);
    unsigned char expected_sig[32];
    auth_hmac_sha256(&hk, token, signed_len, expected_sig);
    gv_secure_zero(&hk, sizeof(hk));

    const char *sig_start = dot2 + 1;
    size_t sig_b64_len = strlen(sig_start);
    unsigned char actual_sig[64];
    size_t actual_sig_len = sizeof(actual_sig);

    if (crypto_base64url_decode(sig_start, sig_b64_len, actual_sig, &actual_sig_len) != 0) {
        return GV_AUTH_INVALID_FORMAT;
    }

    if (actual_sig_len != 32) {
        return GV_AUTH_INVALID_SIGNATURE;
    }

    if (crypto_constant_time_compare(actual_sig, expected_sig, 32) != 0) {
        return GV_AUTH_INVALID_SIGNATURE;
    }

    const char *payload_start = dot1 + 1;
    size_t payload_b64_len = (size_t)(dot2 - payload_start);

    unsigned char decoded[4096];
    size_t decoded_len = sizeof(decoded);
    if (crypto_base64url_decode(payload_start, payload_b64_len, decoded, &decoded_len) != 0) {
        return GV_AUTH_INVALID_FORMAT;
    }
    if (decoded_len >= sizeof(decoded)) decoded_len = sizeof(decoded) - 1;
    decoded[decoded_len] = '\0';

    const char *payload_json = (const char *)decoded;

    /* Check expiration.  A MISSING exp is treated as invalid (fail closed):
     * a token with no expiry must not be accepted as never-expiring. */
    uint64_t now = (uint64_t)time(NULL);
    uint64_t skew = auth->config.jwt.clock_skew_seconds > 0
                    ? auth->config.jwt.clock_skew_seconds : 60;
    uint64_t exp_time = 0;
    if (jwt_extract_uint64(payload_json, "exp", &exp_time) != 0) {
        return GV_AUTH_EXPIRED;
    }
    if (exp_time + skew < now) {
        return GV_AUTH_EXPIRED;
    }

    /* Reject tokens that are not yet valid (nbf in the future). */
    uint64_t nbf_time = 0;
    if (jwt_extract_uint64(payload_json, "nbf", &nbf_time) == 0) {
        if (nbf_time > now + skew) {
            return GV_AUTH_EXPIRED;
        }
    }

    /* Fail CLOSED: when an issuer is configured, a token that omits "iss" (or
     * carries a non-matching one) must be rejected - otherwise dropping the claim
     * bypasses issuer scoping entirely. */
    if (auth->config.jwt.issuer) {
        char iss[256] = {0};
        if (gv_json_extract_string(payload_json, "iss", iss, sizeof(iss)) != 0 ||
            strcmp(iss, auth->config.jwt.issuer) != 0) {
            return GV_AUTH_INVALID_SIGNATURE;
        }
    }

    if (auth->config.jwt.audience) {
        char aud[256] = {0};
        if (gv_json_extract_string(payload_json, "aud", aud, sizeof(aud)) != 0 ||
            strcmp(aud, auth->config.jwt.audience) != 0) {
            return GV_AUTH_INVALID_SIGNATURE;
        }
    }

    GV_AuthScope scope = jwt_payload_scope(payload_json);
    if (scope_out) *scope_out = scope;

    if (identity) {
        memset(identity, 0, sizeof(*identity));
        identity->scope = scope;

        char sub[256] = {0};
        if (gv_json_extract_string(payload_json, "sub", sub, sizeof(sub)) == 0) {
            identity->subject = gv_dup_cstr(sub);
        } else {
            identity->subject = gv_dup_cstr("unknown");
        }

        uint64_t iat = 0;
        if (jwt_extract_uint64(payload_json, "iat", &iat) == 0) {
            identity->auth_time = iat;
        } else {
            identity->auth_time = (uint64_t)time(NULL);
        }

        identity->expires_at = exp_time;
    }

    return GV_AUTH_SUCCESS;
}

GV_AuthResult auth_authenticate(GV_AuthManager *auth, const char *credential,
                                    GV_Identity *identity) {
    if (!auth) return GV_AUTH_MISSING;
    if (!credential || strlen(credential) == 0) return GV_AUTH_MISSING;

    if (auth->config.type == GV_AUTH_NONE) {
        if (identity) {
            memset(identity, 0, sizeof(*identity));
            identity->subject = gv_dup_cstr("anonymous");
            identity->auth_time = (uint64_t)time(NULL);
        }
        return GV_AUTH_SUCCESS;
    }

    int is_jwt = strchr(credential, '.') != NULL;
    if (is_jwt != (auth->config.type == GV_AUTH_JWT)) return GV_AUTH_INVALID_FORMAT;
    return is_jwt ? auth_verify_jwt(auth, credential, identity)
                  : auth_verify_api_key(auth, credential, identity);
}

GV_AuthResult auth_authenticate_scope(GV_AuthManager *auth, const char *credential,
                                      GV_AuthScope *scope_out) {
    GV_AuthScope scope = GV_SCOPE_READ_WRITE;
    GV_AuthResult r;
    if (!auth || !credential || credential[0] == '\0') {
        r = GV_AUTH_MISSING;
    } else if (auth->config.type == GV_AUTH_NONE) {
        r = GV_AUTH_SUCCESS;
    } else if ((strchr(credential, '.') != NULL) != (auth->config.type == GV_AUTH_JWT)) {
        r = GV_AUTH_INVALID_FORMAT;
    } else if (strchr(credential, '.') != NULL) {
        r = jwt_verify(auth, credential, NULL, &scope);
    } else {
        r = api_key_verify(auth, credential, NULL, &scope);
    }
    if (scope_out) *scope_out = scope;
    return r;
}

void auth_free_identity(GV_Identity *identity) {
    if (!identity) return;
    gv_free(identity->subject);
    gv_free(identity->key_id);
    memset(identity, 0, sizeof(*identity));
}

static const char base64url_chars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

static size_t base64url_encode(const void *data, size_t len, char *out) {
    const unsigned char *in = (const unsigned char *)data;
    size_t out_len = 0;

    for (size_t i = 0; i < len; i += 3) {
        unsigned int n = ((unsigned int)in[i]) << 16;
        if (i + 1 < len) n |= ((unsigned int)in[i + 1]) << 8;
        if (i + 2 < len) n |= in[i + 2];

        out[out_len++] = base64url_chars[(n >> 18) & 0x3f];
        out[out_len++] = base64url_chars[(n >> 12) & 0x3f];
        if (i + 1 < len) out[out_len++] = base64url_chars[(n >> 6) & 0x3f];
        if (i + 2 < len) out[out_len++] = base64url_chars[n & 0x3f];
    }
    out[out_len] = '\0';
    return out_len;
}

static int jwt_generate(GV_AuthManager *auth, const char *subject, uint64_t expires_in,
                        const char *scope_claim, char *token_out, size_t token_size);

int auth_generate_jwt(GV_AuthManager *auth, const char *subject,
                          uint64_t expires_in, char *token_out, size_t token_size) {
    return jwt_generate(auth, subject, expires_in, NULL, token_out, token_size);
}

int auth_generate_jwt_scoped(GV_AuthManager *auth, const char *subject,
                             uint64_t expires_in, GV_AuthScope scope,
                             char *token_out, size_t token_size) {
    const char *claim = scope == GV_SCOPE_ADMIN ? "read write admin"
                      : scope == GV_SCOPE_READ_ONLY ? "read" : "read write";
    return jwt_generate(auth, subject, expires_in, claim, token_out, token_size);
}

/** @brief Copy @p in into @p out escaping quotes and backslashes and dropping control characters (NULL gives ""). */
static void jwt_json_escape(const char *in, char *out, size_t out_size) {
    size_t si = 0;
    for (size_t i = 0; in && in[i] && si + 2 < out_size; i++) {
        unsigned char ch = (unsigned char)in[i];
        if (ch < 0x20) continue;
        if (ch == '"' || ch == '\\') out[si++] = '\\';
        out[si++] = (char)ch;
    }
    out[si] = '\0';
}

static int jwt_generate(GV_AuthManager *auth, const char *subject, uint64_t expires_in,
                        const char *scope_claim, char *token_out, size_t token_size) {
    if (!auth || !subject || !token_out || token_size < 256) return -1;
    if (!auth->config.jwt.secret) return -1;
    {   /* Refuse to sign with an empty secret (forgeable - see auth_verify_jwt). */
        size_t slen = auth->config.jwt.secret_len;
        if (slen == 0) slen = strlen(auth->config.jwt.secret);
        if (slen == 0) return -1;
    }

    const char *header = "{\"alg\":\"HS256\",\"typ\":\"JWT\"}";
    char header_b64[128];
    base64url_encode(header, strlen(header), header_b64);

    /* Build payload - escape subject to prevent JSON injection */
    uint64_t now = (uint64_t)time(NULL);
    uint64_t exp = now + expires_in;

    char safe_subject[512], safe_iss[256], safe_aud[256];
    jwt_json_escape(subject, safe_subject, sizeof(safe_subject));
    jwt_json_escape(auth->config.jwt.issuer, safe_iss, sizeof(safe_iss));
    jwt_json_escape(auth->config.jwt.audience, safe_aud, sizeof(safe_aud));

    char payload[1024];
    int payload_written = snprintf(payload, sizeof(payload),
                                   "{\"sub\":\"%s\",\"iat\":%llu,\"exp\":%llu%s%s%s%s%s%s%s%s%s}",
                                   safe_subject, (unsigned long long)now, (unsigned long long)exp,
                                   auth->config.jwt.issuer ? ",\"iss\":\"" : "", safe_iss,
                                   auth->config.jwt.issuer ? "\"" : "",
                                   auth->config.jwt.audience ? ",\"aud\":\"" : "", safe_aud,
                                   auth->config.jwt.audience ? "\"" : "",
                                   scope_claim ? ",\"scope\":\"" : "", scope_claim ? scope_claim : "",
                                   scope_claim ? "\"" : "");
    if (payload_written < 0 || (size_t)payload_written >= sizeof(payload)) {
        return -1;  /* payload truncated */
    }

    /* base64url of a <1024 byte payload needs up to ceil(1024/3)*4 + 1 bytes. */
    char payload_b64[1400];
    base64url_encode(payload, strlen(payload), payload_b64);

    char sig_input[1600];
    int sig_written = snprintf(sig_input, sizeof(sig_input), "%s.%s",
                               header_b64, payload_b64);
    if (sig_written < 0 || (size_t)sig_written >= sizeof(sig_input)) {
        return -1;  /* signing input truncated */
    }

    size_t sign_key_len = auth->config.jwt.secret_len;
    if (sign_key_len == 0) sign_key_len = strlen(auth->config.jwt.secret);

    GV_HmacSha256Key hk;
    auth_hmac_sha256_key(&hk, (const unsigned char *)auth->config.jwt.secret, sign_key_len);
    unsigned char signature[32];
    auth_hmac_sha256(&hk, sig_input, strlen(sig_input), signature);
    gv_secure_zero(&hk, sizeof(hk));

    char sig_b64[64];
    base64url_encode(signature, 32, sig_b64);

    /* Combine - fail on truncation rather than emitting a malformed token. */
    int written = snprintf(token_out, token_size, "%s.%s.%s",
                           header_b64, payload_b64, sig_b64);
    if (written < 0 || (size_t)written >= token_size) {
        if (token_size > 0) token_out[0] = '\0';
        return -1;  /* assembled token truncated */
    }

    return 0;
}

const char *auth_result_string(GV_AuthResult result) {
    switch (result) {
        case GV_AUTH_SUCCESS: return "Authentication successful";
        case GV_AUTH_INVALID_KEY: return "Invalid API key";
        case GV_AUTH_EXPIRED: return "Token expired";
        case GV_AUTH_INVALID_SIGNATURE: return "Invalid signature";
        case GV_AUTH_INVALID_FORMAT: return "Malformed credential";
        case GV_AUTH_MISSING: return "No credentials provided";
        default: return "Unknown error";
    }
}
