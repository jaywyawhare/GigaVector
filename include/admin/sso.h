#ifndef GIGAVECTOR_GV_SSO_H
#define GIGAVECTOR_GV_SSO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file sso.h
 * @brief Enterprise SSO / OIDC / SAML authentication for GigaVector.
 *
 * Provides single sign-on support with OIDC discovery, JWT validation
 * against OIDC JWKS endpoints, and SAML assertion parsing.
 */

/**
 * @brief SSO provider type.
 */
typedef enum {
    GV_SSO_OIDC = 0,               /**< OpenID Connect provider. */
    GV_SSO_SAML = 1                /**< SAML 2.0 provider. */
} GV_SSOProvider;

/**
 * @brief SSO configuration.
 */
typedef struct {
    int provider;                   /**< GV_SSOProvider value. */
    const char *issuer_url;         /**< OIDC issuer URL. */
    const char *client_id;          /**< OIDC client identifier. */
    const char *client_secret;      /**< OIDC client secret (HS256 HMAC key). */
    const char *oidc_rsa_public_key_pem; /**< Optional RS256 verification key:
                                          *   a PEM-encoded RSA public key.  Used
                                          *   when the id_token is signed with
                                          *   RS256 and no JWKS is available (or
                                          *   as an override).  May be NULL. */
    const char *redirect_uri;       /**< OAuth2 redirect URI. */
    const char *saml_metadata_url;  /**< SAML IdP metadata URL. */
    const char *saml_entity_id;     /**< SAML service provider entity ID.  When
                                     *   set, it is enforced as the required
                                     *   <Audience> of the signed assertion. */
    const char *saml_idp_cert_pem;  /**< Trusted IdP signing certificate/key for
                                     *   SAML XML-DSig verification: a PEM-encoded
                                     *   X.509 certificate (-----BEGIN
                                     *   CERTIFICATE-----) OR a PEM-encoded public
                                     *   key.  This is the ONLY trust anchor: an
                                     *   <X509Certificate> embedded in the
                                     *   assertion's signature is honored only if
                                     *   it equals this configured cert.  When
                                     *   NULL/empty, SAML assertions are rejected
                                     *   (fail closed).  May be NULL. */
    int disable_tls_verify;         /**< Set non-zero to DISABLE TLS certificate
                                     *   verification (insecure; local testing
                                     *   only). Default 0 means verify, so a
                                     *   zero-initialized config is secure by
                                     *   default. */
    size_t token_ttl;               /**< Token time-to-live in seconds (default: 3600). */
    const char *allowed_groups;     /**< Comma-separated list of allowed groups. */
    const char *admin_groups;       /**< Comma-separated list of admin groups. */
} GV_SSOConfig;

/**
 * @brief Opaque SSO manager handle.
 */
typedef struct GV_SSOManager GV_SSOManager;

/**
 * @brief Authenticated SSO token with user claims.
 */
typedef struct {
    char *subject;                  /**< Subject identifier (sub claim). */
    char *email;                    /**< User email address. */
    char *name;                     /**< User display name. */
    char **groups;                  /**< Array of group memberships. */
    size_t group_count;             /**< Number of groups. */
    uint64_t issued_at;             /**< Token issue timestamp (iat). */
    uint64_t expires_at;            /**< Token expiration timestamp (exp). */
    int is_admin;                   /**< Whether user is in an admin group. */
} GV_SSOToken;

/**
 * @brief Create an SSO manager.
 *
 * Every string field of @p config is copied, so the caller may free its
 * strings once this returns.
 *
 * @param config SSO configuration.
 * @return SSO manager instance, or NULL on error.
 */
GV_SSOManager *sso_create(const GV_SSOConfig *config);

/**
 * @brief Destroy an SSO manager.
 *
 * @param mgr SSO manager instance (safe to call with NULL).
 */
void sso_destroy(GV_SSOManager *mgr);

/**
 * @brief Perform OIDC discovery.
 *
 * Fetches {issuer_url}/.well-known/openid-configuration and extracts
 * authorization_endpoint, token_endpoint, jwks_uri, and userinfo_endpoint.
 *
 * @param mgr SSO manager.
 * @return 0 on success, -1 on error.
 */
int sso_discover(GV_SSOManager *mgr);

/**
 * @brief Build the authorization URL for OIDC login redirect.
 *
 * Constructs {auth_endpoint}?client_id=...&redirect_uri=...&response_type=code
 * &scope=openid+profile+email+groups&state=...
 *
 * @param mgr SSO manager.
 * @param state Opaque state parameter for CSRF protection.
 * @param url Output buffer for the authorization URL.
 * @param url_size Size of output buffer.
 * @return 0 on success, -1 on error.
 */
int sso_get_auth_url(const GV_SSOManager *mgr, const char *state,
                         char *url, size_t url_size);

/**
 * @brief Build the authorization URL like sso_get_auth_url, adding a nonce parameter.
 *
 * All query values are percent-encoded.  Pass the same @p nonce to
 * sso_exchange_code_nonce() so the returned id_token is bound to this login.
 * A NULL or empty @p nonce omits the parameter.
 *
 * @return 0 on success, -1 on error.
 */
int sso_get_auth_url_nonce(const GV_SSOManager *mgr, const char *state,
                           const char *nonce, char *url, size_t url_size);

/**
 * @brief Exchange an authorization code for tokens.
 *
 * POSTs to the token_endpoint with the authorization code and returns
 * the validated identity from the id_token.
 *
 * @param mgr SSO manager.
 * @param auth_code Authorization code from the IdP callback.
 * @return SSO token with claims, or NULL on error.  Caller must free
 *         with sso_free_token().
 */
GV_SSOToken *sso_exchange_code(GV_SSOManager *mgr, const char *auth_code);

/**
 * @brief Exchange an authorization code and require the id_token nonce to equal @p expected_nonce.
 *
 * With @p expected_nonce NULL this behaves exactly like sso_exchange_code().
 *
 * @return SSO token, or NULL on error or nonce mismatch.  Free with sso_free_token().
 */
GV_SSOToken *sso_exchange_code_nonce(GV_SSOManager *mgr, const char *auth_code,
                                     const char *expected_nonce);

/**
 * @brief Validate an existing token string (JWT or SAML assertion).
 *
 * For OIDC: verifies the signature (HS256 with client_secret or RS256 via
 * PEM/JWKS), then requires exp/nbf to be valid, iss to equal issuer_url,
 * aud (string or array) to contain client_id and azp, when present, to equal
 * client_id.  An OIDC manager without issuer_url and client_id rejects every
 * token.  For SAML: verifies the XML-DSig signature and reads claims only from
 * the single signed Assertion.
 *
 * @param mgr SSO manager.
 * @param token_string Raw token / assertion string.
 * @return SSO token with claims, or NULL on error.  Caller must free
 *         with sso_free_token().
 */
GV_SSOToken *sso_validate_token(GV_SSOManager *mgr, const char *token_string);

/**
 * @brief Validate a token like sso_validate_token and, for OIDC, require its nonce claim to equal @p expected_nonce.
 *
 * @p expected_nonce NULL skips the nonce check; it is ignored for SAML.
 *
 * @return SSO token, or NULL on error.  Free with sso_free_token().
 */
GV_SSOToken *sso_validate_token_nonce(GV_SSOManager *mgr, const char *token_string,
                                      const char *expected_nonce);

/**
 * @brief Refresh an OIDC access token using a refresh token.
 *
 * @param mgr SSO manager.
 * @param refresh_token The refresh token string.
 * @return New SSO token with claims, or NULL on error.  Caller must free
 *         with sso_free_token().
 */
GV_SSOToken *sso_refresh_token(GV_SSOManager *mgr, const char *refresh_token);

/**
 * @brief Free an SSO token.
 *
 * @param token Token to free (safe to call with NULL).
 */
void sso_free_token(GV_SSOToken *token);

/**
 * @brief Check whether a token has a specific group membership.
 *
 * @param token SSO token.
 * @param group Group name to check.
 * @return 1 if the token has the group, 0 otherwise.
 */
int sso_has_group(const GV_SSOToken *token, const char *group);

#ifdef __cplusplus
}
#endif

#endif /* GIGAVECTOR_GV_SSO_H */
