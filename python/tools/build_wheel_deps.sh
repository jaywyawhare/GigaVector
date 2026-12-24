#!/usr/bin/env bash
# Build static OpenSSL and libcurl for the wheels into PREFIX, from pinned sources.
# manylinux_2_28 ships OpenSSL 1.1.1 and curl 7.61, both too old for GigaVector, and Homebrew's
# libraries would tie the macOS wheel to the runner's macOS version.
set -euo pipefail

PREFIX=${1:?usage: build_wheel_deps.sh PREFIX}
OPENSSL_VERSION=3.5.10
OPENSSL_SHA256=809c73022dfbda5dc7c6c6908cb838d59cbbace61c02f4e6b5cbf0b3c456ca03
CURL_VERSION=8.24.0
CURL_SHA256=879678355aba249bff88332d297dae28c606dbd435720faa52d166c2abf15ef4

[ -f "$PREFIX/lib/pkgconfig/libcurl.pc" ] && exit 0
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN)}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

fetch() {
    curl -fsSL --retry 5 -o "$2" "$1"
    if command -v sha256sum >/dev/null; then echo "$3  $2" | sha256sum -c -; else echo "$3  $2" | shasum -a 256 -c -; fi
    tar xzf "$2"
}

fetch "https://github.com/openssl/openssl/releases/download/openssl-$OPENSSL_VERSION/openssl-$OPENSSL_VERSION.tar.gz" \
    openssl.tar.gz "$OPENSSL_SHA256"
fetch "https://github.com/curl/curl/releases/download/curl-${CURL_VERSION//./_}/curl-$CURL_VERSION.tar.gz" \
    curl.tar.gz "$CURL_SHA256"

(cd "openssl-$OPENSSL_VERSION"
 ./config --prefix="$PREFIX" --libdir=lib --openssldir=/etc/ssl \
     no-shared no-module no-tests no-apps no-docs -fPIC
 make -s -j"$JOBS"
 make -s install_sw)

if [ "$(uname)" = Darwin ]; then CA=/etc/ssl/cert.pem; else CA=/etc/ssl/certs/ca-certificates.crt; fi
(cd "curl-$CURL_VERSION"
 PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig" ./configure --prefix="$PREFIX" --libdir="$PREFIX/lib" \
     --disable-shared --enable-static --with-pic --with-openssl="$PREFIX" --with-ca-bundle="$CA" \
     --disable-ldap --disable-docs --disable-manual --without-libpsl --without-brotli --without-zstd \
     --without-nghttp2 --without-libidn2 --without-librtmp --without-libssh2 --without-gssapi
 make -s -j"$JOBS" -C lib install
 make -s -C include install
 make -s install-pkgconfigDATA)

PC="$PREFIX/lib/pkgconfig/libcurl.pc"
PRIVATE=$(sed -n 's/^Libs\.private: *//p' "$PC")
sed "s|^Libs: .*|& $PRIVATE|" "$PC" > "$WORK/libcurl.pc"
cp "$WORK/libcurl.pc" "$PC"
