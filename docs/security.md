# Security

GigaVector handles API keys for LLM services, vector embeddings, and metadata that may contain sensitive information.

---

## TLS Configuration

GigaVector provides TLS via `GV_TLSContext` (see `include/security/tls.h`). The gRPC
server builds one from `tls_cert_file` / `tls_key_file` in its config; the REST server
instead takes PEM contents in `GV_ServerConfig.tls_cert_pem` / `tls_key_pem` (set both
to serve HTTPS). Standalone use:

```c
GV_TLSConfig tls_cfg;
tls_config_init(&tls_cfg);
tls_cfg.cert_file = "/path/to/server.pem";
tls_cfg.key_file  = "/path/to/server-key.pem";
tls_cfg.min_version = GV_TLS_1_2;       // GV_TLS_1_3 also available
tls_cfg.verify_client = 1;              // enable mutual TLS
tls_cfg.ca_file = "/path/to/ca.pem";   // CA bundle for client verification

GV_TLSContext *tls = tls_create(&tls_cfg);
```

- **Minimum version**: TLS 1.2 (`GV_TLS_1_2`) by default; TLS 1.3 (`GV_TLS_1_3`) recommended.
- **Mutual TLS**: Set `verify_client = 1` and provide `ca_file`.
- **Cipher suites**: Pass a custom list via `cipher_list`, or leave `NULL` for sane defaults.
- **Certificate monitoring**: `tls_cert_days_remaining()` returns days until the server certificate expires.

The default LLM endpoints (OpenAI, Anthropic, Google) are HTTPS. A custom `base_url` may
be `http://` or `https://`; use `https://` outside local development.

---

## API Key Authentication

The REST server reads `api_key` (or `auth_manager`) from `GV_ServerConfig`. When a key is
set, every request except `/health`, `/livez` and `/readyz` must send it as
`X-API-Key: <key>` or `Authorization: Bearer <key>`, or it receives a 401. The field is
not optional in practice: with no `api_key`, no `auth_manager` and
`allow_unauthenticated = 0` (the default), the server fails closed and answers only
`/health`, `/livez` and `/readyz`. Setting `allow_unauthenticated = 1` opens every
endpoint without credentials and is meant for local testing only.

```c
GV_ServerConfig srv_cfg;
server_config_init(&srv_cfg);
srv_cfg.api_key = "your-secret-key";
```

### Auth Manager (`include/security/auth.h`)

For more control, use the `GV_AuthManager` which supports both API key and JWT authentication. Attach it with `GV_ServerConfig.auth_manager`; it then takes precedence over `api_key`:

| Auth type | Enum | Notes |
|---|---|---|
| None | `GV_AUTH_NONE` | No authentication required |
| API key | `GV_AUTH_API_KEY` | Keys are SHA-256 hashed at rest, support expiration |
| JWT | `GV_AUTH_JWT` | HMAC-SHA256 (HS256), configurable issuer/audience/clock skew |

```c
GV_AuthConfig auth_cfg;
auth_config_init(&auth_cfg);
auth_cfg.type = GV_AUTH_API_KEY;

GV_AuthManager *auth = auth_create(&auth_cfg);

// Generate a key (writes hex key to key_out, key ID to id_out)
char key_out[65], id_out[33];
auth_generate_api_key(auth, "my service", 0, key_out, id_out);

// Verify an incoming key
GV_Identity identity;
GV_AuthResult result = auth_verify_api_key(auth, incoming_key, &identity);
if (result != GV_AUTH_SUCCESS) { /* reject */ }
auth_free_identity(&identity);
```

`auth_authenticate()` validates the credential kind configured in `type`: an API key for
`GV_AUTH_API_KEY`, a JWT for `GV_AUTH_JWT`. The other kind is rejected with
`GV_AUTH_INVALID_FORMAT`. `auth_add_api_key` rejects a malformed hash (64 lowercase hex characters) and
a duplicate key id or hash. A revoked key stays listed as disabled; revoked and expired keys are purged
when the key table fills.

---

## Authorization (RBAC)

RBAC rules (`include/security/rbac.h`) grant permissions on a resource: a namespace name, a `prefix*`
pattern, or `*`. The REST server and the binary protocol server (`GV_GrpcServer`) check each request against `rbac_namespace` in
`GV_ServerConfig` / `GV_GrpcConfig` (`GV_RBAC_NAMESPACE` for `gvserver`). When it is NULL the resource
is `"*"` and only wildcard rules match. `api_policy_authorize_ns` checks a principal against a
specific namespace. `rbac_replace_rules` replaces all rules of a role atomically, and
`rbac_delete_role` also revokes the role from every user.

Namespace names are 1 to 63 characters of `[A-Za-z0-9_-]`, so a name cannot escape the namespace
directory.

---

## SSO (OIDC and SAML)

`sso_validate_token` checks the OIDC signature (HS256 with `client_secret`, or RS256 via PEM/JWKS),
`exp`/`nbf`, that `iss` equals `issuer_url`, that `aud` contains `client_id`, and that `azp`, when
present, equals `client_id`. A manager without `issuer_url` and `client_id` rejects every token. To
bind an id_token to one login, generate a nonce and use `sso_get_auth_url_nonce`, then
`sso_exchange_code_nonce` or `sso_validate_token_nonce` with the same value. SAML claims are read only
from the single signed Assertion, which closes signature-wrapping attacks. The Signature must be a direct
child of the element it signs, and claims come from exactly the bytes its digest covers.

---

## Cluster and RPC Authentication

Shard RPC, Raft and replication require a shared secret and refuse to start without one unless
`allow_unauthenticated` is set:

| Traffic | Secret |
|---------|--------|
| Shard RPC, cluster, Raft | `cluster_set_secret()`, `GV_ShardRpcConfig.secret`, or `GV_CLUSTER_SECRET` |
| Replication | `GV_ReplicationConfig.secret` or `GV_REPL_SECRET` |
| Graph RPC (`GGR2`) | `GV_GraphRpcConfig.auth_token` |

Shard RPC and graph RPC listeners bind 127.0.0.1 unless given an address. The shard RPC and Raft wire
formats changed in this release; nodes of different versions cannot talk to each other.

---

## Encrypted Files and Backups

`crypto_encrypt_file` writes file format v2, which binds each chunk to its position so reordering and
truncation are detected. `crypto_decrypt_file` reads v2 only; use `crypto_decrypt_file_legacy` for
trusted v1 files. The `crypto_stream_*` API was removed.

The `gvbackup` / `gvrestore` CLIs take the password from `--key-file` or `GV_BACKUP_KEY`. A password
passed on the command line (`--encrypt`, `--key`) still works but warns, since it is visible in the
process list. `backup_merge_with_key` merges encrypted incrementals.

---

## Memory Protection

`llm_destroy()` clears the API key from memory with `gv_secure_zero()` (`include/core/utils.h`) before freeing it, preventing keys from lingering in process memory or swap.

---

## Security Checklist

### Pre-Deployment

- [ ] TLS configured with valid cert/key (`tls_cert_pem`/`tls_key_pem` for REST, `GV_TLSConfig` elsewhere)
- [ ] `min_version` set to `GV_TLS_1_3` (or at least `GV_TLS_1_2`)
- [ ] Server `api_key` set in `GV_ServerConfig`, or `GV_AuthManager` configured
- [ ] `bind_address` restricted (not `0.0.0.0` in production without a reverse proxy)
- [ ] `max_connections` and `max_request_body_bytes` tuned for your deployment
- [ ] `enable_cors` disabled or `cors_origins` scoped to your domains
- [ ] `GV_CLUSTER_SECRET` / `GV_REPL_SECRET` set on clustered nodes; `allow_unauthenticated` left at 0
- [ ] `rbac_namespace` set when RBAC rules are scoped to namespaces

### Ongoing

- [ ] Monitor `tls_cert_days_remaining()` and rotate certificates before expiry
- [ ] Rotate API keys periodically; use `auth_revoke_api_key()` for old keys
- [ ] Review server access logs (`enable_logging = 1`)

---

## Security Contacts

- **GitHub**: Open a private security advisory
- **Response Time**: Within 24 hours for critical issues
