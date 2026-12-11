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

`auth_authenticate()` auto-detects whether a credential is an API key or JWT and validates accordingly.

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

### Ongoing

- [ ] Monitor `tls_cert_days_remaining()` and rotate certificates before expiry
- [ ] Rotate API keys periodically; use `auth_revoke_api_key()` for old keys
- [ ] Review server access logs (`enable_logging = 1`)

---

## Security Contacts

- **GitHub**: Open a private security advisory
- **Response Time**: Within 24 hours for critical issues
