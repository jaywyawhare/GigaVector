#ifndef GIGAVECTOR_GV_SSO_H
#define GIGAVECTOR_GV_SSO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file sso.h
 * @brief Single sign-on: OIDC discovery, JWT validation against JWKS, and SAML assertions.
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
    const char *oidc_rsa_public_key_pem; /**< RSA public key (PEM) for RS256 id_tokens, instead of JWKS or when it is unavailable. May be NULL. */
    const char *redirect_uri;       /**< OAuth2 redirect URI. */
    const char *saml_metadata_url;  /**< SAML IdP metadata URL. */
    const char *saml_entity_id;     /**< SAML service provider entity ID; when set, the signed assertion's <Audience> must match it. */
    const char *saml_idp_cert_pem;  /**< The IdP's signing certificate or public key (PEM), the ONLY SAML trust anchor: an embedded
                                     * <X509Certificate> counts only if it equals this one. NULL or empty rejects every assertion. */
    int disable_tls_verify;         /**< Non-zero DISABLES TLS certificate verification; insecure, for local testing only (default: 0). */
    size_t token_ttl;               /**< Token time-to-live in seconds (default: 3600). */
    const char *allowed_groups;     /**< Comma-separated groups that may log in, admins included: a token with none of them is refused. NULL or empty allows everyone. */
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
 * @brief Fetch {issuer_url}/.well-known/openid-configuration and store its endpoints.
 * @param mgr SSO manager.
 * @return 0 on success, -1 on error.
 */
int sso_discover(GV_SSOManager *mgr);

/**
 * @brief Build the authorization URL for the OIDC login redirect.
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
 * @return 0 on success, -1 on error.
 */
int sso_get_auth_url_nonce(const GV_SSOManager *mgr, const char *state,
                           const char *nonce, char *url, size_t url_size);

/**
 * @brief Exchange an authorization code at the token endpoint and validate the returned id_token.
 * @param mgr SSO manager.
 * @param auth_code Authorization code from the IdP callback.
 * @return SSO token with claims, or NULL on error.  Caller must free
 *         with sso_free_token().
 */
GV_SSOToken *sso_exchange_code(GV_SSOManager *mgr, const char *auth_code);

/**
 * @brief Exchange an authorization code and require the id_token nonce to equal @p expected_nonce.
 * @return SSO token, or NULL on error or nonce mismatch.  Free with sso_free_token().
 */
GV_SSOToken *sso_exchange_code_nonce(GV_SSOManager *mgr, const char *auth_code,
                                     const char *expected_nonce);

/**
 * @brief Validate a JWT (signature, exp/nbf, iss, aud, azp) or a SAML assertion (XML-DSig signature).
 * @param mgr SSO manager.
 * @param token_string Raw token / assertion string.
 * @return SSO token with claims, or NULL on error.  Caller must free
 *         with sso_free_token().
 */
GV_SSOToken *sso_validate_token(GV_SSOManager *mgr, const char *token_string);

/**
 * @brief Validate a token like sso_validate_token, also requiring the OIDC nonce to equal @p expected_nonce.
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

#endif
