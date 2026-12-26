#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1

#include "redlite_native_server.h"
#include "redlite_native_sampler.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0 /* macOS: SIGPIPE is ignored by rl_server_run instead */
#endif

#define RL_SERVER_MAX_HEADER (64u * 1024u)
#define RL_SERVER_MAX_BODY (32u * 1024u * 1024u)
#define RL_JSON_MAX_DEPTH 64
#define RL_JSON_MAX_VALUES 1000000u        /* dev88: per request body; a parsed value costs far more than its bytes */
#define RL_JSON_TOO_MANY "too many JSON values (limit 1000000)"
#define RL_SERVER_LOG_PATH 80u             /* dev88: bytes of the request path in a refusal line */
#define RL_SERVER_LOG_LINES 20u            /* dev88: refusal lines per RL_SERVER_LOG_WINDOW_MS */
#define RL_SERVER_LOG_WINDOW_MS 10000.0
#define RL_SERVER_READER_STACK (8u << 20)  /* dev88: a reader parses bodies, as the main thread did */
#define RL_SERVER_BODY_BYTES_PER_S 16384.0 /* dev88: the rate a body must keep arriving at */
#define RL_SERVER_COUNT_BYTES_PER_TOKEN 8u /* dev88: rendered bytes per token of context above which a count is a 413 */
#define RL_SERVER_COUNT_MIN_BYTES (1u << 20) /* dev88: and never below this */

static void set_error(char *error, size_t cap, const char *fmt, ...) {
    if (!error || !cap) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, cap, fmt, ap);
    va_end(ap);
}

/* ------------------------------------------------------------------ string builder */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
    int oom;
    size_t (*data_spans)[2];   /* [offset, end) of the pieces sb_data_end marked as data (Qwen4's renderer only) */
    uint32_t data_count, data_cap;
} sb;

static int sb_reserve(sb *b, size_t extra) {
    if (b->oom) return 0;
    if (extra > SIZE_MAX - b->len - 1u) { b->oom = 1; return 0; }
    if (b->len + extra + 1u <= b->cap) return 1;
    size_t cap = b->cap ? b->cap : 256u;
    while (cap < b->len + extra + 1u) cap = cap > SIZE_MAX / 2u ? b->len + extra + 1u : cap * 2u;
    char *p = (char *)realloc(b->data, cap);
    if (!p) { b->oom = 1; return 0; }
    b->data = p;
    b->cap = cap;
    return 1;
}

static void sb_put(sb *b, const char *s, size_t n) {
    if (!sb_reserve(b, n)) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sb_puts(sb *b, const char *s) { sb_put(b, s, strlen(s)); }

static void sb_printf(sb *b, const char *fmt, ...) {
    char tmp[256];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) { b->oom = 1; return; }
    if ((size_t)n < sizeof(tmp)) { sb_put(b, tmp, (size_t)n); return; }
    if (!sb_reserve(b, (size_t)n)) return;
    va_start(ap, fmt);
    vsnprintf(b->data + b->len, (size_t)n + 1u, fmt, ap);
    va_end(ap);
    b->len += (size_t)n;
}

static void sb_free(sb *b) { free(b->data); free(b->data_spans); memset(b, 0, sizeof(*b)); }

/* the bytes appended since from are data (user text, a tool result, an argument...), not protocol */
static void sb_data_end(sb *b, size_t from) {
    if (b->oom || b->len == from) return;
    if (b->data_count == b->data_cap) {
        const uint32_t cap = b->data_cap ? b->data_cap * 2u : 32u;
        void *p = realloc(b->data_spans, (size_t)cap * sizeof(b->data_spans[0]));
        if (!p) { b->oom = 1; return; }
        b->data_spans = (size_t (*)[2])p; b->data_cap = cap;
    }
    b->data_spans[b->data_count][0] = from; b->data_spans[b->data_count][1] = b->len; b->data_count++;
}
static void sb_puts_data(sb *b, const char *s) { const size_t from = b->len; sb_puts(b, s); sb_data_end(b, from); }

/* ------------------------------------------------------------------ UTF-8 */

/* Length of a well-formed UTF-8 sequence starting at s (max bytes available n):
 * >0 = sequence length, 0 = truncated but could still become valid, -1 = invalid. */
static int utf8_seq(const unsigned char *s, size_t n) {
    const unsigned char c = s[0];
    int len;
    unsigned char lo = 0x80, hi = 0xBF;
    if (c < 0x80) return 1;
    else if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) { len = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
    else if (c >= 0xF0 && c <= 0xF4) { len = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
    else return -1;
    for (int i = 1; i < len; ++i) {
        if ((size_t)i >= n) return 0;
        const unsigned char lower = i == 1 ? lo : 0x80, upper = i == 1 ? hi : 0xBF;
        if (s[i] < lower || s[i] > upper) return -1;
    }
    return len;
}

size_t rl_utf8_complete_prefix(const char *buf, size_t len) {
    const unsigned char *s = (const unsigned char *)buf;
    size_t i = 0;
    while (i < len) {
        const int k = utf8_seq(s + i, len - i);
        if (k == 0) return i;         /* incomplete tail: hold it back */
        i += k > 0 ? (size_t)k : 1u;  /* invalid bytes are passed on (escaped to U+FFFD) */
    }
    return len;
}

/* JSON string body (no quotes): escapes control characters, quote and backslash; replaces
 * invalid UTF-8 with U+FFFD so the output is always valid JSON text. */
static void json_escape(sb *b, const char *str, size_t n) {
    const unsigned char *s = (const unsigned char *)str;
    size_t i = 0;
    while (i < n) {
        const unsigned char c = s[i];
        if (c < 0x80) {
            switch (c) {
                case '"': sb_puts(b, "\\\""); break;
                case '\\': sb_puts(b, "\\\\"); break;
                case '\n': sb_puts(b, "\\n"); break;
                case '\r': sb_puts(b, "\\r"); break;
                case '\t': sb_puts(b, "\\t"); break;
                case '\b': sb_puts(b, "\\b"); break;
                case '\f': sb_puts(b, "\\f"); break;
                default:
                    if (c < 0x20) sb_printf(b, "\\u%04x", (unsigned)c);
                    else sb_put(b, (const char *)&s[i], 1u);
            }
            ++i;
            continue;
        }
        const int k = utf8_seq(s + i, n - i);
        if (k > 0) { sb_put(b, (const char *)&s[i], (size_t)k); i += (size_t)k; }
        else { sb_puts(b, "\xEF\xBF\xBD"); ++i; }
    }
}

static void json_str(sb *b, const char *s, size_t n) {
    sb_put(b, "\"", 1u);
    json_escape(b, s, n);
    sb_put(b, "\"", 1u);
}

/* ------------------------------------------------------------------ JSON request parser */

typedef struct {
    const char *p;
    const char *end;
    int depth;
    char *error;
    size_t cap;
    int refuse_nul;   /* dev88: \\u0000 is an error, not U+FFFD: the model's own tool-call JSON */
} jp;

static void jws(jp *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++;
}

static int jfail(jp *j, const char *msg) {
    if (j->error && j->cap && !j->error[0]) set_error(j->error, j->cap, "%s", msg);
    return 0;
}

/* dev88: the values of a JSON text (strings that are not member names, numbers, literals, arrays, objects), counted on the
 * raw text before anything is allocated for it. */
static size_t json_values(const char *p, size_t n) {
    const char *end = p + n;
    size_t count = 0;
    while (p < end) {
        const char c = *p++;
        if (c == '{' || c == '[') count++;
        else if (c == '"') {
            while (p < end && *p != '"') p += *p == '\\' && p + 1 < end ? 2 : 1;
            if (p < end) p++;
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
            if (p >= end || *p != ':') count++;
        } else if (!strchr(" \t\r\n,:]}", c)) {
            count++;
            while (p < end && !strchr(" \t\r\n,:[]{}\"", *p)) p++;
        }
    }
    return count;
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int read_hex4(jp *j, uint32_t *out) {
    if (j->end - j->p < 4) return 0;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        const int h = hexval(j->p[i]);
        if (h < 0) return 0;
        v = (v << 4) | (uint32_t)h;
    }
    j->p += 4;
    *out = v;
    return 1;
}

static void put_utf8(sb *b, uint32_t cp) {
    char o[4];
    if (cp < 0x80) { o[0] = (char)cp; sb_put(b, o, 1u); }
    else if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3F)); sb_put(b, o, 2u); }
    else if (cp < 0x10000) {
        o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[2] = (char)(0x80 | (cp & 0x3F));
        sb_put(b, o, 3u);
    } else {
        o[0] = (char)(0xF0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        o[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (char)(0x80 | (cp & 0x3F));
        sb_put(b, o, 4u);
    }
}

/* Parses a string at j->p (which must be '"'). out (may be NULL to skip) receives a malloc'd copy. */
static int jstring(jp *j, char **out) {
    if (j->p >= j->end || *j->p != '"') return jfail(j, "expected a JSON string");
    j->p++;
    sb b = {0};
    for (;;) {
        if (j->p >= j->end) { sb_free(&b); return jfail(j, "unterminated JSON string"); }
        const unsigned char c = (unsigned char)*j->p;
        if (c == '"') { j->p++; break; }
        if (c < 0x20) { sb_free(&b); return jfail(j, "control character in JSON string"); }
        if (c != '\\') {
            const char *start = j->p;
            while (j->p < j->end && *j->p != '"' && *j->p != '\\' && (unsigned char)*j->p >= 0x20) j->p++;
            if (out) sb_put(&b, start, (size_t)(j->p - start));
            continue;
        }
        j->p++;
        if (j->p >= j->end) { sb_free(&b); return jfail(j, "unterminated JSON escape"); }
        const char e = *j->p++;
        switch (e) {
            case '"': sb_put(&b, "\"", 1u); break;
            case '\\': sb_put(&b, "\\", 1u); break;
            case '/': sb_put(&b, "/", 1u); break;
            case 'b': sb_put(&b, "\b", 1u); break;
            case 'f': sb_put(&b, "\f", 1u); break;
            case 'n': sb_put(&b, "\n", 1u); break;
            case 'r': sb_put(&b, "\r", 1u); break;
            case 't': sb_put(&b, "\t", 1u); break;
            case 'u': {
                uint32_t cp = 0;
                if (!read_hex4(j, &cp)) { sb_free(&b); return jfail(j, "invalid \\u escape"); }
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    uint32_t lo = 0;
                    if (j->end - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u') {
                        const char *save = j->p;
                        j->p += 2;
                        if (read_hex4(j, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else { j->p = save; cp = 0xFFFD; }
                    } else {
                        cp = 0xFFFD;
                    }
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    cp = 0xFFFD;
                }
                if (cp == 0 && j->refuse_nul) { sb_free(&b); return jfail(j, "NUL in a tool call"); }   /* it goes out as text */
                if (cp == 0) cp = 0xFFFD;   /* dev88: the prompt is a C string */
                put_utf8(&b, cp);
                break;
            }
            default: sb_free(&b); return jfail(j, "invalid JSON escape");
        }
    }
    if (b.oom) { sb_free(&b); return jfail(j, "out of memory"); }
    if (out) {
        if (!b.data) { b.data = (char *)calloc(1u, 1u); if (!b.data) return jfail(j, "out of memory"); }
        *out = b.data;
    } else {
        sb_free(&b);
    }
    return 1;
}

static int jnumber(jp *j, double *out) {
    const char *s = j->p;
    if (s < j->end && *s == '-') s++;
    if (s >= j->end || *s < '0' || *s > '9') return jfail(j, "invalid JSON number");
    if (*s == '0') s++;
    else while (s < j->end && *s >= '0' && *s <= '9') s++;
    if (s < j->end && *s == '.') {
        s++;
        if (s >= j->end || *s < '0' || *s > '9') return jfail(j, "invalid JSON number");
        while (s < j->end && *s >= '0' && *s <= '9') s++;
    }
    if (s < j->end && (*s == 'e' || *s == 'E')) {
        s++;
        if (s < j->end && (*s == '+' || *s == '-')) s++;
        if (s >= j->end || *s < '0' || *s > '9') return jfail(j, "invalid JSON number");
        while (s < j->end && *s >= '0' && *s <= '9') s++;
    }
    char tmp[64];
    const size_t n = (size_t)(s - j->p);
    if (n >= sizeof(tmp)) return jfail(j, "JSON number too long");
    memcpy(tmp, j->p, n);
    tmp[n] = '\0';
    j->p = s;
    const double v = strtod(tmp, NULL);
    if (!isfinite(v)) return jfail(j, "JSON number out of range");
    if (out) *out = v;
    return 1;
}

static int jliteral(jp *j, const char *lit) {
    const size_t n = strlen(lit);
    if ((size_t)(j->end - j->p) < n || memcmp(j->p, lit, n) != 0) return jfail(j, "invalid JSON literal");
    j->p += n;
    return 1;
}

static int jskip(jp *j);

static int jskip_container(jp *j, char open, char close) {
    if (++j->depth > RL_JSON_MAX_DEPTH) return jfail(j, "JSON nesting too deep");
    j->p++;
    jws(j);
    if (j->p < j->end && *j->p == close) { j->p++; j->depth--; return 1; }
    for (;;) {
        jws(j);
        if (open == '{') {
            if (!jstring(j, NULL)) return 0;
            jws(j);
            if (j->p >= j->end || *j->p != ':') return jfail(j, "expected ':' in JSON object");
            j->p++;
        }
        if (!jskip(j)) return 0;
        jws(j);
        if (j->p < j->end && *j->p == ',') { j->p++; continue; }
        if (j->p < j->end && *j->p == close) { j->p++; j->depth--; return 1; }
        return jfail(j, "expected ',' or closing bracket in JSON");
    }
}

static int jskip(jp *j) {
    jws(j);
    if (j->p >= j->end) return jfail(j, "unexpected end of JSON");
    switch (*j->p) {
        case '{': return jskip_container(j, '{', '}');
        case '[': return jskip_container(j, '[', ']');
        case '"': return jstring(j, NULL);
        case 't': return jliteral(j, "true");
        case 'f': return jliteral(j, "false");
        case 'n': return jliteral(j, "null");
        default: return jnumber(j, NULL);
    }
}

/* Iterate the members of an object: calls fn(j, key, user) with j->p at the value; fn must consume it. */
typedef int (*jmember_fn)(jp *j, const char *key, void *user);

static int jobject(jp *j, jmember_fn fn, void *user) {
    jws(j);
    if (j->p >= j->end || *j->p != '{') return jfail(j, "expected a JSON object");
    if (++j->depth > RL_JSON_MAX_DEPTH) return jfail(j, "JSON nesting too deep");
    j->p++;
    jws(j);
    if (j->p < j->end && *j->p == '}') { j->p++; j->depth--; return 1; }
    for (;;) {
        jws(j);
        char *key = NULL;
        if (!jstring(j, &key)) return 0;
        jws(j);
        if (j->p >= j->end || *j->p != ':') { free(key); return jfail(j, "expected ':' in JSON object"); }
        j->p++;
        jws(j);
        const int ok = fn(j, key, user);
        free(key);
        if (!ok) return 0;
        jws(j);
        if (j->p < j->end && *j->p == ',') { j->p++; continue; }
        if (j->p < j->end && *j->p == '}') { j->p++; j->depth--; return 1; }
        return jfail(j, "expected ',' or '}' in JSON object");
    }
}

static int jis_null(jp *j) { return j->p < j->end && *j->p == 'n'; }

/* ------------------------------------------------------------------ dev59: JSON values (tools, tool-call arguments) */

struct rl_json {
    char type;              /* 'o' object, 'a' array, 's' string, 'n' number, 't' true, 'f' false, 'z' null */
    char *str;              /* the string (unescaped UTF-8) or the number as written */
    uint32_t count;
    char **keys;            /* object member names, in order */
    struct rl_json *items;
};

static void rl_json_clear(struct rl_json *v) {
    if (!v) return;
    for (uint32_t i = 0; i < v->count; ++i) { if (v->keys) free(v->keys[i]); rl_json_clear(&v->items[i]); }
    free(v->keys); free(v->items); free(v->str);
    memset(v, 0, sizeof(*v));
}

static void rl_json_free(struct rl_json *v) { rl_json_clear(v); free(v); }

static int jvalue(jp *j, struct rl_json *out) {
    memset(out, 0, sizeof(*out));
    jws(j);
    if (j->p >= j->end) return jfail(j, "unexpected end of JSON");
    const char c = *j->p;
    if (c == '"') { out->type = 's'; return jstring(j, &out->str); }
    if (c == 't') { out->type = 't'; return jliteral(j, "true"); }
    if (c == 'f') { out->type = 'f'; return jliteral(j, "false"); }
    if (c == 'n') { out->type = 'z'; return jliteral(j, "null"); }
    if (c == '{' || c == '[') {
        const char close = c == '{' ? '}' : ']';
        out->type = c == '{' ? 'o' : 'a';
        if (++j->depth > RL_JSON_MAX_DEPTH) return jfail(j, "JSON nesting too deep");
        j->p++;
        jws(j);
        if (j->p < j->end && *j->p == close) { j->p++; j->depth--; return 1; }
        for (;;) {
            jws(j);
            char *key = NULL;
            if (out->type == 'o') {
                if (!jstring(j, &key)) return 0;
                jws(j);
                if (j->p >= j->end || *j->p != ':') { free(key); return jfail(j, "expected ':' in JSON object"); }
                j->p++;
            }
            if (!(out->count & (out->count - 1u))) {   /* dev88: full at 0, 1, 2, 4, ...: double */
                const size_t cap = out->count ? 2u * (size_t)out->count : 1u;
                struct rl_json *items = (struct rl_json *)realloc(out->items, cap * sizeof(*items));
                if (!items) { free(key); return jfail(j, "out of memory"); }
                out->items = items;
                if (out->type == 'o') {
                    char **keys = (char **)realloc(out->keys, cap * sizeof(*keys));
                    if (!keys) { free(key); return jfail(j, "out of memory"); }
                    out->keys = keys;
                }
            }
            if (out->type == 'o') out->keys[out->count] = key;
            memset(&out->items[out->count], 0, sizeof(*out->items));
            out->count++;
            if (!jvalue(j, &out->items[out->count - 1u])) return 0;
            jws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; continue; }
            if (j->p < j->end && *j->p == close) { j->p++; j->depth--; return 1; }
            return jfail(j, "expected ',' or closing bracket in JSON");
        }
    }
    const char *s = j->p;
    if (!jnumber(j, NULL)) return 0;
    out->type = 'n';
    out->str = strndup(s, (size_t)(j->p - s));
    return out->str ? 1 : jfail(j, "out of memory");
}

/* A JSON value in a fresh allocation (NULL on failure). */
static struct rl_json *jvalue_new(jp *j) {
    struct rl_json *v = (struct rl_json *)calloc(1u, sizeof(*v));
    if (!v) { jfail(j, "out of memory"); return NULL; }
    if (!jvalue(j, v)) { rl_json_free(v); return NULL; }
    return v;
}

/* Parses text as one JSON value (NULL when it is not exactly one). */
static struct rl_json *jparse_text(const char *text, size_t len) {
    char err[8] = {0};
    jp j = {text, text + len, 0, err, sizeof(err), 0};
    struct rl_json *v = jvalue_new(&j);
    if (v) { jws(&j); if (j.p != j.end) { rl_json_free(v); v = NULL; } }
    return v;
}

static const struct rl_json *jget(const struct rl_json *o, const char *key) {
    if (!o || o->type != 'o') return NULL;
    for (uint32_t i = 0; i < o->count; ++i) if (strcmp(o->keys[i], key) == 0) return &o->items[i];
    return NULL;
}

/* dev86: a JSON number as nlohmann::json writes it after parsing (llama.cpp re-serializes tools and tool-call arguments
 * that way): an integer in its plain form, a float in its shortest round-trip digits, as d.ddd with ".0" when integral
 * while -4 < digits before the point <= 15, else as d.ddde+XX. ponytail: integers past int64 are not handled as
 * llama.cpp handles them (it wraps them). */
static void put_number_nlohmann(sb *b, const char *text) {
    if (!strpbrk(text, ".eE")) {
        errno = 0;
        char *end = NULL;
        const long long v = strtoll(text, &end, 10);
        if (!errno && end && !*end) { sb_printf(b, "%lld", v); return; }
        sb_puts(b, text);
        return;
    }
    const double v = strtod(text, NULL);
    if (!isfinite(v)) { sb_puts(b, text); return; }
    char e[40];
    int p = 1;
    for (; p < 17; ++p) { snprintf(e, sizeof(e), "%.*e", p - 1, v); if (strtod(e, NULL) == v) break; }
    if (p == 17) snprintf(e, sizeof(e), "%.16e", v);
    /* e: [-]d[.ddd]e[+-]XX -> sign, digits, exponent */
    const char *q = e;
    if (*q == '-') { sb_puts(b, "-"); q++; }
    char digits[24];
    size_t nd = 0;
    for (; *q && *q != 'e'; ++q) if (*q != '.' && nd + 1u < sizeof(digits)) digits[nd++] = *q;
    while (nd > 1u && digits[nd - 1u] == '0') nd--;
    digits[nd] = 0;
    const int x = *q == 'e' ? atoi(q + 1) : 0;
    const int n = x + 1;   /* digits before the point */
    if (-4 < n && n <= 15) {
        if (n <= 0) { sb_puts(b, "0."); for (int i = n; i < 0; ++i) sb_puts(b, "0"); sb_puts(b, digits); }
        else if ((size_t)n >= nd) { sb_puts(b, digits); for (size_t i = nd; i < (size_t)n; ++i) sb_puts(b, "0"); sb_puts(b, ".0"); }
        else { sb_put(b, digits, (size_t)n); sb_puts(b, "."); sb_puts(b, digits + n); }
    } else {
        sb_put(b, digits, 1u);
        if (nd > 1u) { sb_puts(b, "."); sb_puts(b, digits + 1); }
        sb_printf(b, "e%c%02d", x < 0 ? '-' : '+', x < 0 ? -x : x);
    }
}

/* Python's json.dumps(value, ensure_ascii=False) layout, as chat templates' tojson writes it. Numbers keep their
 * written form (ponytail: json.dumps would print 1E5 as 100000.0; clients send plain numbers); dev86: nlohmann = 1
 * writes them as put_number_nlohmann (Qwen4, llama.cpp's form). */
static void jdump2(sb *b, const struct rl_json *v, int nlohmann);
static void jdump(sb *b, const struct rl_json *v) { jdump2(b, v, 0); }
static void jdump2(sb *b, const struct rl_json *v, int nlohmann) {
    switch (v->type) {
        case 's': json_str(b, v->str, strlen(v->str)); break;
        case 'n': if (nlohmann) put_number_nlohmann(b, v->str); else sb_puts(b, v->str); break;
        case 't': sb_puts(b, "true"); break;
        case 'f': sb_puts(b, "false"); break;
        case 'z': sb_puts(b, "null"); break;
        default: {
            const int obj = v->type == 'o';
            sb_puts(b, obj ? "{" : "[");
            for (uint32_t i = 0; i < v->count; ++i) {
                if (i) sb_puts(b, ", ");
                if (obj) { json_str(b, v->keys[i], strlen(v->keys[i])); sb_puts(b, ": "); }
                jdump2(b, &v->items[i], nlohmann);
            }
            sb_puts(b, obj ? "}" : "]");
        }
    }
}

typedef struct {
    char *role;
    sb content;
    int have_content;
    int content_null;
    rl_tool_call calls[RL_SERVER_MAX_TOOL_CALLS];
    uint32_t call_count;
    char *reasoning, *tool_call_id;   /* dev86 */
} msg_state;

static void tool_call_clear(rl_tool_call *c) {
    free(c->id); free(c->name); rl_json_free(c->arguments);
    memset(c, 0, sizeof(*c));
}

static int tool_call_function_member(jp *j, const char *key, void *user) {
    rl_tool_call *c = (rl_tool_call *)user;
    if (strcmp(key, "name") == 0) { free(c->name); c->name = NULL; return jstring(j, &c->name); }
    if (strcmp(key, "arguments") == 0) {
        rl_json_free(c->arguments);
        c->arguments = jvalue_new(j);
        if (!c->arguments) return 0;
        if (c->arguments->type != 's' && c->arguments->type != 'o') return jfail(j, "tool call arguments must be a string or an object");
        if (c->arguments->type == 's' && json_values(c->arguments->str, strlen(c->arguments->str)) > RL_JSON_MAX_VALUES)
            return jfail(j, RL_JSON_TOO_MANY);   /* the renderer parses the string */
        return 1;
    }
    return jskip(j);
}

static int tool_call_member(jp *j, const char *key, void *user) {
    rl_tool_call *c = (rl_tool_call *)user;
    if (strcmp(key, "id") == 0) { free(c->id); c->id = NULL; return jis_null(j) ? jliteral(j, "null") : jstring(j, &c->id); }
    if (strcmp(key, "function") == 0) return jobject(j, tool_call_function_member, c);
    return jskip(j);   /* type ("function"), index */
}

/* text parts of one message or system prompt are joined by a newline unless the text so far ends in one */
static void am_join(sb *b, const char *s) {
    if (b->len && b->data[b->len - 1u] != '\n') sb_puts(b, "\n");
    sb_puts(b, s);
}

/* dev88: a content part this server cannot read becomes a line of text: a 400 would come back on every later request of the
 * conversation, because the client sends the part again each time */
static void put_omitted(sb *b, const char *type) {
    am_join(b, "[");
    if (strcmp(type, "image") == 0 || strcmp(type, "image_url") == 0) sb_puts(b, "image omitted: this server cannot read images]");
    else if (strcmp(type, "document") == 0) sb_puts(b, "document omitted: this server cannot read documents]");
    else { sb_puts(b, type); sb_puts(b, " content omitted]"); }
}

/* slot[0]: the part's text; slot[1]: its type */
static int content_part_member(jp *j, const char *key, void *user) {
    char **slot = (char **)user;
    if (strcmp(key, "type") == 0) {
        free(slot[1]);
        slot[1] = NULL;
        return jstring(j, &slot[1]);
    }
    if (strcmp(key, "text") == 0) {
        free(slot[0]);
        slot[0] = NULL;
        return jstring(j, &slot[0]);
    }
    return jskip(j);
}

static int message_member(jp *j, const char *key, void *user) {
    msg_state *m = (msg_state *)user;
    if (strcmp(key, "role") == 0) { free(m->role); m->role = NULL; return jstring(j, &m->role); }
    if (strcmp(key, "content") == 0) {
        m->have_content = 1;
        if (jis_null(j)) { m->content_null = 1; m->content.len = 0; return jliteral(j, "null"); }   /* checked below */
        m->content.len = 0;
        if (j->p < j->end && *j->p == '"') {
            char *s = NULL;
            if (!jstring(j, &s)) return 0;
            sb_puts(&m->content, s);
            free(s);
            return !m->content.oom || jfail(j, "out of memory");
        }
        if (j->p < j->end && *j->p == '[') {
            if (++j->depth > RL_JSON_MAX_DEPTH) return jfail(j, "JSON nesting too deep");
            j->p++;
            jws(j);
            if (j->p < j->end && *j->p == ']') { j->p++; j->depth--; return 1; }
            int omitted = 0;   /* a placeholder stands on its own line */
            for (;;) {
                char *part[2] = {NULL, NULL};
                if (!jobject(j, content_part_member, part)) { free(part[0]); free(part[1]); return 0; }
                if (part[1] && strcmp(part[1], "text") != 0) { put_omitted(&m->content, part[1]); omitted = 1; }
                else if (part[0] && *part[0]) {
                    if (omitted) am_join(&m->content, part[0]); else sb_puts(&m->content, part[0]);
                    omitted = 0;
                }
                free(part[0]); free(part[1]);
                jws(j);
                if (j->p < j->end && *j->p == ',') { j->p++; jws(j); continue; }
                if (j->p < j->end && *j->p == ']') { j->p++; j->depth--; break; }
                return jfail(j, "expected ',' or ']' in content array");
            }
            return !m->content.oom || jfail(j, "out of memory");
        }
        return jfail(j, "message content must be a string or an array of text parts");
    }
    if (strcmp(key, "tool_calls") == 0) {
        if (jis_null(j)) return jliteral(j, "null");
        if (j->p >= j->end || *j->p != '[') return jfail(j, "\"tool_calls\" must be an array");
        if (++j->depth > RL_JSON_MAX_DEPTH) return jfail(j, "JSON nesting too deep");
        j->p++;
        jws(j);
        if (j->p < j->end && *j->p == ']') { j->p++; j->depth--; return 1; }
        for (;;) {
            if (m->call_count >= RL_SERVER_MAX_TOOL_CALLS) return jfail(j, "too many tool calls in one message");
            rl_tool_call *c = &m->calls[m->call_count++];
            if (!jobject(j, tool_call_member, c)) return 0;
            if (!c->name || !c->name[0]) return jfail(j, "every tool call needs a function name");
            jws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; jws(j); continue; }
            if (j->p < j->end && *j->p == ']') { j->p++; j->depth--; return 1; }
            return jfail(j, "expected ',' or ']' in tool_calls");
        }
    }
    if (strcmp(key, "function_call") == 0) {
        if (jis_null(j)) return jliteral(j, "null");
        return jfail(j, "\"function_call\" is not supported; use \"tool_calls\"");
    }
    /* dev86: kept for Qwen4's template (strings only; anything else is ignored as before) */
    if (strcmp(key, "reasoning_content") == 0 && j->p < j->end && *j->p == '"') { free(m->reasoning); m->reasoning = NULL; return jstring(j, &m->reasoning); }
    if (strcmp(key, "tool_call_id") == 0 && j->p < j->end && *j->p == '"') { free(m->tool_call_id); m->tool_call_id = NULL; return jstring(j, &m->tool_call_id); }
    return jskip(j);   /* name, ... */
}

static void msg_state_free(msg_state *m) {
    free(m->role); sb_free(&m->content); free(m->reasoning); free(m->tool_call_id);
    for (uint32_t i = 0; i < m->call_count; ++i) tool_call_clear(&m->calls[i]);
}

static int parse_messages(jp *j, rl_chat_request *req) {
    jws(j);
    if (j->p >= j->end || *j->p != '[') return jfail(j, "\"messages\" must be an array");
    if (++j->depth > RL_JSON_MAX_DEPTH) return jfail(j, "JSON nesting too deep");
    j->p++;
    jws(j);
    if (j->p < j->end && *j->p == ']') { j->p++; j->depth--; return 1; }
    for (;;) {
        if (req->message_count >= RL_SERVER_MAX_MESSAGES) return jfail(j, "too many messages");
        if (req->message_count == req->message_cap) {
            const uint32_t cap = req->message_cap ? 2u * req->message_cap : 16u;
            rl_chat_message *grown = (rl_chat_message *)realloc(req->messages, (size_t)cap * sizeof(*grown));
            if (!grown) return jfail(j, "out of memory");
            req->messages = grown;
            req->message_cap = cap;
        }
        msg_state m = {0};
        if (!jobject(j, message_member, &m)) { msg_state_free(&m); return 0; }
        if (!m.role) { msg_state_free(&m); return jfail(j, "every message needs a \"role\""); }
        if (strcmp(m.role, "developer") == 0) { free(m.role); m.role = strdup("system"); }
        if (!m.role || (strcmp(m.role, "system") != 0 && strcmp(m.role, "user") != 0 && strcmp(m.role, "assistant") != 0 &&
                        strcmp(m.role, "tool") != 0)) {
            msg_state_free(&m);
            return jfail(j, "message role must be system, user, assistant or tool");
        }
        const int assistant = strcmp(m.role, "assistant") == 0;
        if (m.call_count && !assistant) { msg_state_free(&m); return jfail(j, "only assistant messages can have tool_calls"); }
        if ((!m.have_content && !m.call_count) || (m.content_null && !assistant)) {
            msg_state_free(&m);
            return jfail(j, "every message needs \"content\" (null only for an assistant message)");
        }
        if (!m.content.data) { m.content.data = (char *)calloc(1u, 1u); if (!m.content.data) { msg_state_free(&m); return jfail(j, "out of memory"); } }
        rl_chat_message *msg = &req->messages[req->message_count];
        msg->role = m.role;
        msg->content = m.content.data;
        memcpy(msg->tool_calls, m.calls, sizeof(m.calls));
        msg->tool_call_count = m.call_count;
        msg->reasoning = m.reasoning;
        msg->tool_call_id = m.tool_call_id;
        req->message_count++;
        jws(j);
        if (j->p < j->end && *j->p == ',') { j->p++; jws(j); continue; }
        if (j->p < j->end && *j->p == ']') { j->p++; j->depth--; return 1; }
        return jfail(j, "expected ',' or ']' in messages");
    }
}

static int number_member(jp *j, double *out, const char *name) {
    if (jis_null(j)) return jliteral(j, "null");
    if (j->p < j->end && (*j->p == '"' || *j->p == '{' || *j->p == '[' || *j->p == 't' || *j->p == 'f')) {
        char msg[96];
        snprintf(msg, sizeof(msg), "\"%s\" must be a number", name);
        return jfail(j, msg);
    }
    return jnumber(j, out);
}

static int integer_in(double v, double lo, double hi) { return v == floor(v) && v >= lo && v <= hi; }

static int stop_string(jp *j, rl_chat_request *req) {
    if (req->stop_count >= RL_SERVER_MAX_STOP) return jfail(j, "at most 4 stop sequences are supported");
    char *s = NULL;
    if (!jstring(j, &s)) return 0;
    const size_t n = strlen(s);
    if (!n || n > RL_SERVER_MAX_STOP_BYTES) { free(s); return jfail(j, "stop sequences must be 1 to 256 bytes long"); }
    req->stop[req->stop_count++] = s;
    return 1;
}

static int template_kwargs_member(jp *j, const char *key, void *user) {   /* dev86: enable_thinking (Qwen4) */
    rl_chat_request *req = (rl_chat_request *)user;
    if (strcmp(key, "enable_thinking") == 0 && j->p < j->end && (*j->p == 't' || *j->p == 'f')) {
        req->enable_thinking = *j->p == 't';
        return jliteral(j, req->enable_thinking ? "true" : "false");
    }
    return jskip(j);
}

static int stream_options_member(jp *j, const char *key, void *user) {   /* dev88 */
    rl_chat_request *req = (rl_chat_request *)user;
    if (strcmp(key, "include_usage") == 0 && j->p < j->end && (*j->p == 't' || *j->p == 'f')) {
        req->include_usage = *j->p == 't';
        return jliteral(j, req->include_usage ? "true" : "false");
    }
    return jskip(j);
}

static int request_member(jp *j, const char *key, void *user) {
    rl_chat_request *req = (rl_chat_request *)user;
    double v = NAN;
    if (strcmp(key, "messages") == 0) return parse_messages(j, req);
    if (strcmp(key, "stream") == 0) {
        if (jis_null(j)) return jliteral(j, "null");
        if (j->p < j->end && *j->p == 't') { req->stream = 1; return jliteral(j, "true"); }
        if (j->p < j->end && *j->p == 'f') { req->stream = 0; return jliteral(j, "false"); }
        return jfail(j, "\"stream\" must be a boolean");
    }
    if (strcmp(key, "max_tokens") == 0 || strcmp(key, "max_completion_tokens") == 0) {
        if (!number_member(j, &v, key)) return 0;
        if (isnan(v)) return 1;
        if (!integer_in(v, 1.0, 1048576.0)) return jfail(j, "max_tokens must be an integer >= 1");
        req->max_tokens = (uint32_t)v;
        return 1;
    }
    if (strcmp(key, "temperature") == 0) {
        if (!number_member(j, &v, key)) return 0;
        if (isnan(v)) return 1;
        if (v < 0.0 || v > 2.0) return jfail(j, "temperature must be between 0 and 2");
        req->temperature = (float)v;
        return 1;
    }
    if (strcmp(key, "top_p") == 0) {
        if (!number_member(j, &v, key)) return 0;
        if (isnan(v)) return 1;
        if (v <= 0.0 || v > 1.0) return jfail(j, "top_p must be in (0, 1]");
        req->top_p = (float)v;
        return 1;
    }
    if (strcmp(key, "top_k") == 0) {
        if (!number_member(j, &v, key)) return 0;
        if (isnan(v)) return 1;
        if (!integer_in(v, 0.0, 1048576.0)) return jfail(j, "top_k must be an integer >= 0");
        req->top_k = (int32_t)v;
        return 1;
    }
    if (strcmp(key, "min_p") == 0) {
        if (!number_member(j, &v, key)) return 0;
        if (isnan(v)) return 1;
        if (v < 0.0 || v > 1.0) return jfail(j, "min_p must be between 0 and 1");
        req->min_p = (float)v;
        return 1;
    }
    if (strcmp(key, "presence_penalty") == 0 || strcmp(key, "frequency_penalty") == 0) {   /* dev63 */
        if (!number_member(j, &v, key)) return 0;
        if (isnan(v)) return 1;
        if (v < -2.0 || v > 2.0) return jfail(j, "presence_penalty and frequency_penalty must be between -2 and 2");
        if (key[0] == 'p') req->presence_penalty = (float)v; else req->frequency_penalty = (float)v;
        return 1;
    }
    if (strcmp(key, "seed") == 0) {
        if (!number_member(j, &v, key)) return 0;
        if (isnan(v)) return 1;
        if (!integer_in(v, 0.0, 9007199254740991.0)) return jfail(j, "seed must be a non-negative integer");
        req->seed = (uint64_t)v;
        req->has_seed = 1;
        return 1;
    }
    if (strcmp(key, "n") == 0) {
        if (!number_member(j, &v, key)) return 0;
        if (!isnan(v) && v != 1.0) return jfail(j, "only n = 1 is supported");
        return 1;
    }
    if (strcmp(key, "stop") == 0) {
        if (jis_null(j)) return jliteral(j, "null");
        for (uint32_t i = 0; i < req->stop_count; ++i) { free(req->stop[i]); req->stop[i] = NULL; }
        req->stop_count = 0;
        if (j->p < j->end && *j->p == '"') return stop_string(j, req);
        if (j->p >= j->end || *j->p != '[') return jfail(j, "\"stop\" must be a string or an array of strings");
        if (++j->depth > RL_JSON_MAX_DEPTH) return jfail(j, "JSON nesting too deep");
        j->p++;
        jws(j);
        if (j->p < j->end && *j->p == ']') { j->p++; j->depth--; return 1; }
        for (;;) {
            if (!stop_string(j, req)) return 0;
            jws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; jws(j); continue; }
            if (j->p < j->end && *j->p == ']') { j->p++; j->depth--; return 1; }
            return jfail(j, "expected ',' or ']' in stop");
        }
    }
    if (strcmp(key, "tools") == 0) {
        rl_json_free(req->tools);
        req->tools = NULL;
        if (jis_null(j)) return jliteral(j, "null");
        req->tools = jvalue_new(j);
        if (!req->tools) return 0;
        if (req->tools->type != 'a') return jfail(j, "\"tools\" must be an array");
        for (uint32_t i = 0; i < req->tools->count; ++i) {
            const struct rl_json *t = &req->tools->items[i], *f = jget(t, "function");
            const struct rl_json *name = jget(f ? f : t, "name");
            if (t->type != 'o' || !name || name->type != 's' || !name->str[0]) return jfail(j, "every tool needs a function with a name");
        }
        return 1;
    }
    if (strcmp(key, "tool_choice") == 0) {   /* "none" drops the tools; "auto", "required" and objects act as auto */
        if (j->p < j->end && *j->p == '"') {
            char *choice = NULL;
            if (!jstring(j, &choice)) return 0;
            if (strcmp(choice, "none") == 0) req->tool_choice_none = 1;
            free(choice);
            return 1;
        }
        return jskip(j);
    }
    if (strcmp(key, "functions") == 0) {
        if (jis_null(j)) return jliteral(j, "null");
        return jfail(j, "\"functions\" is not supported; use \"tools\"");
    }
    if (strcmp(key, "reasoning_effort") == 0 && j->p < j->end && *j->p == '"') {   /* dev86: read by Qwen4's template */
        char *e = NULL;
        if (!jstring(j, &e)) return 0;
        snprintf(req->reasoning_effort, sizeof(req->reasoning_effort), "%s", strlen(e) < sizeof(req->reasoning_effort) ? e : "?");
        free(e);
        return 1;
    }
    if (strcmp(key, "chat_template_kwargs") == 0 && j->p < j->end && *j->p == '{') return jobject(j, template_kwargs_member, req);
    if (strcmp(key, "stream_options") == 0 && j->p < j->end && *j->p == '{') return jobject(j, stream_options_member, req);
    return jskip(j); /* model, user, ... are accepted and ignored */
}

void rl_chat_request_free(rl_chat_request *req) {
    if (!req) return;
    for (uint32_t i = 0; i < req->message_count; ++i) {
        free(req->messages[i].role);
        free(req->messages[i].content);
        free(req->messages[i].reasoning);
        free(req->messages[i].tool_call_id);
        for (uint32_t k = 0; k < req->messages[i].tool_call_count; ++k) tool_call_clear(&req->messages[i].tool_calls[k]);
    }
    free(req->messages);
    req->messages = NULL;
    req->message_count = req->message_cap = 0;
    rl_json_free(req->tools);
    req->tools = NULL;
    for (uint32_t i = 0; i < req->stop_count; ++i) { free(req->stop[i]); req->stop[i] = NULL; }
    req->stop_count = 0;
}

uint32_t rl_prefix_reuse(const uint32_t *history, uint32_t history_len, const uint32_t *ids, uint32_t count) {
    if (!history || !ids || !history_len || history_len >= count) return 0;
    return memcmp(history, ids, (size_t)history_len * sizeof(uint32_t)) == 0 ? history_len : 0u;
}

int rl_stop_scan(const char *buf, size_t len, char *const *stops, uint32_t stop_count, size_t *emit_len) {
    size_t first = SIZE_MAX, hold = 0;
    for (uint32_t i = 0; i < stop_count; ++i) {
        const size_t n = strlen(stops[i]);
        if (!n) continue;
        for (size_t at = 0; at + n <= len && at < first; ++at)
            if (memcmp(buf + at, stops[i], n) == 0) { first = at; break; }
        /* longest proper prefix of stops[i] that ends buf */
        for (size_t k = n - 1u < len ? n - 1u : len; k > hold; --k)
            if (memcmp(buf + len - k, stops[i], k) == 0) { hold = k; break; }
    }
    if (first != SIZE_MAX) { *emit_len = first; return 1; }
    *emit_len = len - hold;
    return 0;
}

static void chat_request_init(rl_chat_request *out) {
    memset(out, 0, sizeof(*out));
    out->temperature = -1.0f;
    out->top_p = -1.0f;
    out->top_k = -1;
    out->min_p = -1.0f;
    out->presence_penalty = NAN;
    out->frequency_penalty = NAN;
    out->enable_thinking = -1;
}

int rl_chat_request_parse(const char *body, size_t len, rl_chat_request *out, char *error, size_t error_cap) {
    chat_request_init(out);
    if (error && error_cap) error[0] = '\0';
    jp j = {body, body + len, 0, error, error_cap, 0};
    int ok = json_values(body, len) <= RL_JSON_MAX_VALUES ? jobject(&j, request_member, out) : jfail(&j, RL_JSON_TOO_MANY);
    if (ok) {
        jws(&j);
        if (j.p != j.end) ok = jfail(&j, "trailing data after the JSON body");
    }
    if (ok && out->message_count == 0) ok = jfail(&j, "\"messages\" must contain at least one message");
    if (ok && strcmp(out->messages[out->message_count - 1u].role, "assistant") == 0)
        ok = jfail(&j, "the last message must not be from the assistant (continuation is not supported)");
    if (ok && out->tools && (out->tool_choice_none || out->tools->count == 0)) { rl_json_free(out->tools); out->tools = NULL; }
    if (!ok) {
        if (error && error_cap && !error[0]) set_error(error, error_cap, "invalid request body");
        rl_chat_request_free(out);
    }
    return ok;
}

/* ------------------------------------------------------------------ dev87: Anthropic Messages requests
 * The body is parsed as one JSON tree and mapped onto the same rl_chat_request the OpenAI route fills: a system prompt,
 * tool_use blocks as tool calls, tool_result blocks as tool messages, input_schema tools as OpenAI function
 * tools (name, description, parameters). Images and documents become a line of text. */

static char *sb_take(sb *b) {
    char *d = b->oom ? NULL : b->data;
    if (!b->oom) b->data = NULL;
    sb_free(b);
    return d;
}

static const char *jstr(const struct rl_json *v) { return v && v->type == 's' ? v->str : NULL; }

/* Appends a message that takes ownership of content (NULL: empty). NULL when out of room. */
static rl_chat_message *am_add(rl_chat_request *r, const char *role, char *content) {
    if (!content) content = strdup("");
    if (content && r->message_count < RL_SERVER_MAX_MESSAGES && r->message_count == r->message_cap) {
        const uint32_t cap = r->message_cap ? 2u * r->message_cap : 16u;
        rl_chat_message *g = (rl_chat_message *)realloc(r->messages, (size_t)cap * sizeof(*g));
        if (g) { r->messages = g; r->message_cap = cap; }
    }
    rl_chat_message *m = content && r->message_count < r->message_cap ? &r->messages[r->message_count] : NULL;
    if (!m) { free(content); return NULL; }
    memset(m, 0, sizeof(*m));
    m->role = strdup(role);
    if (!m->role) { free(content); return NULL; }
    m->content = content;
    r->message_count++;
    return m;
}

/* tool_result content: a string or content blocks */
static int am_result_text(const struct rl_json *c, sb *out) {
    if (jstr(c)) { sb_puts(out, c->str); return 1; }
    for (uint32_t i = 0; c && c->type == 'a' && i < c->count; ++i) {
        const char *t = jstr(jget(&c->items[i], "type")), *tx = jstr(jget(&c->items[i], "text"));
        if (!t || (strcmp(t, "text") == 0 && !tx)) return 0;
        if (strcmp(t, "text") == 0) am_join(out, tx); else put_omitted(out, t);
    }
    return !c || c->type == 'a' || c->type == 'z';
}

static int am_message(rl_chat_request *r, const struct rl_json *m, char *e, size_t cap) {
    const char *role = jstr(jget(m, "role"));
    const struct rl_json *content = jget(m, "content");
    /* Claude Code also sends {"role":"system"} messages in the middle of the conversation (text only) */
    const int asst = role && strcmp(role, "assistant") == 0, sys = role && strcmp(role, "system") == 0;
    sb text = {0}, think = {0};
    rl_tool_call calls[RL_SERVER_MAX_TOOL_CALLS];
    memset(calls, 0, sizeof(calls));
    uint32_t nc = 0, results = 0;
    const char *err = NULL;
    if (m->type != 'o' || !role || (!asst && !sys && strcmp(role, "user") != 0)) err = "message role must be user, assistant or system";
    else if (!content || (content->type != 's' && content->type != 'a')) err = "message content must be a string or an array of content blocks";
    else if (content->type == 's') sb_puts(&text, content->str);
    for (uint32_t i = 0; !err && content->type == 'a' && i < content->count; ++i) {
        const struct rl_json *b = &content->items[i];
        const char *t = jstr(jget(b, "type")), *tx = jstr(jget(b, "text"));
        if (!t) err = "every content block needs a \"type\"";
        else if (strcmp(t, "text") == 0) { if (!tx) err = "a text block needs \"text\""; else if (*tx) am_join(&text, tx); }
        else if (strcmp(t, "redacted_thinking") == 0) continue;
        else if (asst && strcmp(t, "thinking") == 0) { if ((tx = jstr(jget(b, "thinking")))) am_join(&think, tx); }
        else if (asst && strcmp(t, "tool_use") == 0) {
            const char *name = jstr(jget(b, "name"));
            struct rl_json *in = (struct rl_json *)jget(b, "input");
            if (nc >= RL_SERVER_MAX_TOOL_CALLS) { err = "too many tool calls in one message"; break; }
            if (!name || !*name || (in && in->type != 'o')) { err = "a tool_use block needs a name and an object input"; break; }
            rl_tool_call *c = &calls[nc++];
            c->name = strdup(name);
            c->id = jstr(jget(b, "id")) ? strdup(jstr(jget(b, "id"))) : NULL;
            c->arguments = (struct rl_json *)calloc(1u, sizeof(*c->arguments));
            if (!c->name || !c->arguments) { err = "out of memory"; break; }
            if (in) { *c->arguments = *in; memset(in, 0, sizeof(*in)); } else c->arguments->type = 'o';   /* the tree is freed after the walk */
        } else if (!asst && !sys && strcmp(t, "tool_result") == 0) {
            const char *id = jstr(jget(b, "tool_use_id"));
            sb tr = {0};
            if (!id || !am_result_text(jget(b, "content"), &tr)) { sb_free(&tr); err = "a tool_result block needs a tool_use_id and text content"; break; }
            rl_chat_message *tm = am_add(r, "tool", sb_take(&tr));
            if (!tm || !(tm->tool_call_id = strdup(id))) { err = "too many messages"; break; }
            results++;
        } else if (strcmp(t, "tool_use") == 0 || strcmp(t, "tool_result") == 0 || strcmp(t, "thinking") == 0)
            err = "unsupported content block type";   /* a protocol block in the wrong role */
        else put_omitted(&text, t);
    }
    if (!err && (text.oom || think.oom)) err = "out of memory";
    if (!err && (asst || text.len || !results)) {   /* a user turn that only carries tool results has no message of its own */
        rl_chat_message *am = am_add(r, asst ? "assistant" : sys ? "system" : "user", sb_take(&text));
        if (!am) err = "too many messages";
        else if (asst) {
            memcpy(am->tool_calls, calls, sizeof(calls));
            am->tool_call_count = nc;
            nc = 0;
            am->reasoning = think.len ? sb_take(&think) : NULL;
        }
    }
    sb_free(&text); sb_free(&think);
    for (uint32_t i = 0; i < RL_SERVER_MAX_TOOL_CALLS; ++i) if (i < nc || err) tool_call_clear(&calls[i]);
    if (err) set_error(e, cap, "%s", err);
    return !err;
}

static int am_number(const struct rl_json *v, const char *name, double lo, double hi, int integer, double *out, char *e, size_t cap) {
    if (!v || v->type == 'z') return 1;
    const double d = v->type == 'n' ? strtod(v->str, NULL) : NAN;
    if (!(d >= lo && d <= hi) || (integer && d != floor(d))) {
        set_error(e, cap, "\"%s\" must be %s between %g and %g", name, integer ? "an integer" : "a number", lo, hi);
        return 0;
    }
    *out = d;
    return 1;
}

/* last_assistant_ok (dev88): count_tokens only renders the conversation; generate assumes it does not end on the assistant */
static int messages_parse(const char *body, size_t len, rl_chat_request *out, int last_assistant_ok, char *error, size_t cap) {
    chat_request_init(out);
    out->anthropic = 1;
    if (error && cap) error[0] = '\0';
    jp j = {body, body + len, 0, error, cap, 0};
    struct rl_json *root = json_values(body, len) <= RL_JSON_MAX_VALUES ? jvalue_new(&j) : (jfail(&j, RL_JSON_TOO_MANY), NULL);
    int ok = root != NULL;
    if (ok) { jws(&j); if (j.p != j.end) ok = jfail(&j, "trailing data after the JSON body"); }
    if (ok && root->type != 'o') ok = jfail(&j, "the request body must be a JSON object");
    const struct rl_json *v;
    double d = NAN;
    if (ok && (v = jget(root, "system")) && v->type != 'z') {   /* a string or text blocks; Claude Code's billing line is dropped */
        sb sys = {0};
        for (uint32_t i = 0; i < (v->type == 'a' ? v->count : 1u); ++i) {
            const char *t = v->type == 'a' ? jstr(jget(&v->items[i], "text")) : jstr(v);
            if (!t) { ok = jfail(&j, "\"system\" must be a string or an array of text blocks"); break; }
            if (*t && strncmp(t, "x-anthropic-billing-header", 26) != 0) am_join(&sys, t);
        }
        if (ok && sys.len && !am_add(out, "system", sb_take(&sys))) ok = jfail(&j, "out of memory");
        sb_free(&sys);
    }
    v = ok ? jget(root, "messages") : NULL;
    if (ok && (!v || v->type != 'a' || !v->count)) ok = jfail(&j, "\"messages\" must contain at least one message");
    for (uint32_t i = 0; ok && i < v->count; ++i) ok = am_message(out, &v->items[i], error, cap);
    if (ok && !last_assistant_ok && strcmp(out->messages[out->message_count - 1u].role, "assistant") == 0)
        ok = jfail(&j, "the last message must not be from the assistant (continuation is not supported)");
    if (ok && (v = jget(root, "tools"))) {   /* server-side tools (no input_schema) are skipped */
        sb tl = {0};
        for (uint32_t i = 0; ok && v->type == 'a' && i < v->count; ++i) {
            const struct rl_json *t = &v->items[i], *schema = jget(t, "input_schema");
            const char *name = jstr(jget(t, "name")), *desc = jstr(jget(t, "description"));
            if (!name || !*name) { ok = jfail(&j, "every tool needs a name"); break; }
            if (!schema || schema->type != 'o') continue;
            sb_puts(&tl, tl.len ? ",{\"type\":\"function\",\"function\":{\"name\":" : "[{\"type\":\"function\",\"function\":{\"name\":");
            json_str(&tl, name, strlen(name));
            if (desc) { sb_puts(&tl, ",\"description\":"); json_str(&tl, desc, strlen(desc)); }
            sb_puts(&tl, ",\"parameters\":");
            jdump(&tl, schema);
            sb_puts(&tl, "}}");
        }
        if (ok && v->type != 'a' && v->type != 'z') ok = jfail(&j, "\"tools\" must be an array");
        if (ok && tl.len) { sb_puts(&tl, "]"); out->tools = jparse_text(tl.data, tl.len); ok = out->tools != NULL || jfail(&j, "\"tools\" is too deeply nested"); }
        sb_free(&tl);
    }
    if (ok && (v = jget(root, "tool_choice")) && jstr(jget(v, "type")) && strcmp(jstr(jget(v, "type")), "none") == 0) out->tool_choice_none = 1;
    if (ok && (v = jget(root, "stream"))) out->stream = v->type == 't';
    if (ok && (v = jget(root, "stop_sequences")) && v->type == 'a') {
        for (uint32_t i = 0; ok && i < v->count; ++i) {
            const char *s = jstr(&v->items[i]);
            if (!s || !*s || strlen(s) > RL_SERVER_MAX_STOP_BYTES) ok = jfail(&j, "stop sequences must be 1 to 256 bytes long");
            else if (out->stop_count >= RL_SERVER_MAX_STOP) ok = jfail(&j, "at most 4 stop sequences are supported");
            else if (!(out->stop[out->stop_count] = strdup(s))) ok = jfail(&j, "out of memory");
            else out->stop_count++;
        }
    }
    if (ok && am_number(jget(root, "max_tokens"), "max_tokens", 1.0, 1048576.0, 1, &d, error, cap)) { if (!isnan(d)) out->max_tokens = (uint32_t)d; } else if (ok) ok = 0;
    d = NAN;
    if (ok && am_number(jget(root, "temperature"), "temperature", 0.0, 2.0, 0, &d, error, cap)) { if (!isnan(d)) out->temperature = (float)d; } else if (ok) ok = 0;
    d = NAN;
    if (ok && am_number(jget(root, "top_p"), "top_p", 1e-6, 1.0, 0, &d, error, cap)) { if (!isnan(d)) out->top_p = (float)d; } else if (ok) ok = 0;
    d = NAN;
    if (ok && am_number(jget(root, "top_k"), "top_k", 0.0, 1048576.0, 1, &d, error, cap)) { if (!isnan(d)) out->top_k = (int32_t)d; } else if (ok) ok = 0;
    if (ok) {   /* thinking disabled = effort off; output_config.effort names the core's own levels, minimal or max, other values keep the default */
        const char *ty = jstr(jget(jget(root, "thinking"), "type")), *ef = jstr(jget(jget(root, "output_config"), "effort"));
        if (ty && strcmp(ty, "disabled") == 0) out->enable_thinking = 0;
        else if (ef && (strcmp(ef, "minimal") == 0 || strcmp(ef, "low") == 0 || strcmp(ef, "high") == 0 || strcmp(ef, "xhigh") == 0 || strcmp(ef, "max") == 0)) snprintf(out->reasoning_effort, sizeof(out->reasoning_effort), "%s", ef);
    }
    rl_json_free(root);
    if (ok && out->tools && (out->tool_choice_none || out->tools->count == 0)) { rl_json_free(out->tools); out->tools = NULL; }
    if (!ok) {
        if (error && cap && !error[0]) set_error(error, cap, "invalid request body");
        rl_chat_request_free(out);
    }
    return ok;
}

int rl_messages_request_parse(const char *body, size_t len, rl_chat_request *out, char *error, size_t cap) {
    return messages_parse(body, len, out, 0, error, cap);
}

/* ------------------------------------------------------------------ dev59: prompt rendering
 * Each branch follows the model's own Jinja chat template line by line (tests/fixtures/chat_template_*.jinja; the
 * protocol tests render both with Jinja and compare byte for byte). */

static int is_role(const rl_chat_message *m, const char *role) { return strcmp(m->role, role) == 0; }

static void put_trimmed(sb *b, const char *s) {   /* Python str.strip() */
    size_t n = strlen(s);
    while (n && strchr(" \t\n\r\f\v", s[n - 1u])) n--;
    while (n && strchr(" \t\n\r\f\v", *s)) { s++; n--; }
    sb_put(b, s, n);
}

static void put_msg(sb *b, const rl_chat_message *m) {
    sb_puts(b, "<|im_start|>"); sb_puts(b, m->role); sb_puts(b, "\n"); sb_puts_data(b, m->content); sb_puts(b, "<|im_end|>\n");
}

/* Qwen3-Next Instruct: tools as JSON lines in the system message, calls as {"name": ..., "arguments": ...}. */
static void render_json(sb *b, const rl_chat_request *req) {
    const uint32_t n = req->message_count;
    const rl_chat_message *ms = req->messages;
    if (req->tools) {
        sb_puts(b, "<|im_start|>system\n");
        if (is_role(&ms[0], "system")) { sb_puts(b, ms[0].content); sb_puts(b, "\n\n"); }
        sb_puts(b, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        for (uint32_t i = 0; i < req->tools->count; ++i) { sb_puts(b, "\n"); jdump(b, &req->tools->items[i]); }
        sb_puts(b, "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
                   "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
                   "</tool_call><|im_end|>\n");
    } else if (is_role(&ms[0], "system")) {
        put_msg(b, &ms[0]);
    }
    for (uint32_t i = 0; i < n; ++i) {
        const rl_chat_message *m = &ms[i];
        if (is_role(m, "user") || (is_role(m, "system") && i > 0)) {
            put_msg(b, m);
        } else if (is_role(m, "assistant")) {
            sb_puts(b, "<|im_start|>assistant\n"); sb_puts(b, m->content);
            for (uint32_t k = 0; k < m->tool_call_count; ++k) {
                const rl_tool_call *c = &m->tool_calls[k];
                if (k || m->content[0]) sb_puts(b, "\n");
                sb_puts(b, "<tool_call>\n{\"name\": \""); sb_puts(b, c->name); sb_puts(b, "\", \"arguments\": ");
                /* arguments in json.dumps form whatever the client did to them: agents re-serialize the JSON they
                 * got back (pi sends {"a":1} for the model's {"a": 1}), and a turn that differs from what the model
                 * wrote loses the engine state (dev59b: F2 reused 0 % of the prompt in an agent loop) */
                struct rl_json *parsed = c->arguments && c->arguments->type == 's' ?
                    jparse_text(c->arguments->str, strlen(c->arguments->str)) : NULL;
                if (!c->arguments) sb_puts(b, "{}");
                else if (parsed) jdump(b, parsed);
                else if (c->arguments->type == 's') sb_puts(b, c->arguments->str);
                else jdump(b, c->arguments);
                rl_json_free(parsed);
                sb_puts(b, "}\n</tool_call>");
            }
            sb_puts(b, "<|im_end|>\n");
        } else if (is_role(m, "tool")) {
            if (i == 0 || !is_role(&ms[i - 1u], "tool")) sb_puts(b, "<|im_start|>user");
            sb_puts(b, "\n<tool_response>\n"); sb_puts(b, m->content); sb_puts(b, "\n</tool_response>");
            if (i + 1u == n || !is_role(&ms[i + 1u], "tool")) sb_puts(b, "<|im_end|>\n");
        }
    }
}

/* render_extra_keys of the Qwen3-Coder template: the members not in skip, as <key>value</key> lines. */
static void xml_extra_keys(sb *b, const struct rl_json *o, const char *const *skip) {
    if (!o || o->type != 'o') return;
    for (uint32_t i = 0; i < o->count; ++i) {
        int skipped = 0;
        for (const char *const *s = skip; *s; ++s) if (strcmp(o->keys[i], *s) == 0) skipped = 1;
        if (skipped) continue;
        sb_puts(b, "\n<"); sb_puts(b, o->keys[i]); sb_puts(b, ">");
        if (o->items[i].type == 's') sb_puts(b, o->items[i].str); else jdump(b, &o->items[i]);
        sb_puts(b, "</"); sb_puts(b, o->keys[i]); sb_puts(b, ">");
    }
}

/* Jinja's `string` filter on a scalar (ponytail: a list renders as JSON here, as a Python repr there). */
static void put_jinja_string(sb *b, const struct rl_json *v) {
    if (v->type == 's') sb_puts(b, v->str);
    else if (v->type == 't') sb_puts(b, "True");
    else if (v->type == 'f') sb_puts(b, "False");
    else if (v->type == 'z') sb_puts(b, "None");
    else jdump(b, v);
}

/* Qwen3-Coder: tools as XML in the system message, calls as <function=name><parameter=key>value</parameter>. */
static void render_xml(sb *b, const rl_chat_request *req) {
    const uint32_t n = req->message_count;
    const rl_chat_message *ms = req->messages;
    const int has_system = is_role(&ms[0], "system");
    const uint32_t first = has_system ? 1u : 0u;
    if (has_system) { sb_puts(b, "<|im_start|>system\n"); sb_puts(b, ms[0].content); }
    else if (req->tools) sb_puts(b, "<|im_start|>system\nYou are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.");
    if (req->tools) {
        static const char *const fn_skip[] = {"type", "name", "description", "parameters", NULL};
        static const char *const params_skip[] = {"type", "properties", NULL};
        static const char *const param_skip[] = {"name", "type", "description", NULL};
        sb_puts(b, "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (uint32_t i = 0; i < req->tools->count; ++i) {
            const struct rl_json *t = &req->tools->items[i];
            if (jget(t, "function")) t = jget(t, "function");
            const struct rl_json *name = jget(t, "name"), *desc = jget(t, "description"), *params = jget(t, "parameters");
            sb_puts(b, "\n<function>\n<name>"); if (name) put_jinja_string(b, name); sb_puts(b, "</name>");
            if (desc) { sb_puts(b, "\n<description>"); if (desc->type == 's') put_trimmed(b, desc->str); else put_jinja_string(b, desc); sb_puts(b, "</description>"); }
            sb_puts(b, "\n<parameters>");
            const struct rl_json *props = jget(params, "properties");
            if (props && props->type == 'o') {
                for (uint32_t k = 0; k < props->count; ++k) {
                    const struct rl_json *f = &props->items[k], *ty = jget(f, "type"), *pd = jget(f, "description");
                    sb_puts(b, "\n<parameter>\n<name>"); sb_puts(b, props->keys[k]); sb_puts(b, "</name>");
                    if (ty) { sb_puts(b, "\n<type>"); put_jinja_string(b, ty); sb_puts(b, "</type>"); }
                    if (pd) { sb_puts(b, "\n<description>"); if (pd->type == 's') put_trimmed(b, pd->str); else put_jinja_string(b, pd); sb_puts(b, "</description>"); }
                    xml_extra_keys(b, f, param_skip);
                    sb_puts(b, "\n</parameter>");
                }
            }
            xml_extra_keys(b, params, params_skip);
            sb_puts(b, "\n</parameters>");
            xml_extra_keys(b, t, fn_skip);
            sb_puts(b, "\n</function>");
        }
        sb_puts(b, "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                   "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                   "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
                   "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
                   "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
                   "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in "
                   "natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer "
                   "the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
    }
    if (has_system || req->tools) sb_puts(b, "<|im_end|>\n");
    for (uint32_t i = first; i < n; ++i) {
        const rl_chat_message *m = &ms[i];
        if (is_role(m, "assistant") && m->tool_call_count) {
            sb_puts(b, "<|im_start|>assistant");
            size_t len = strlen(m->content);
            const char *c = m->content;
            while (len && strchr(" \t\n\r\f\v", *c)) { c++; len--; }
            if (len) { sb_puts(b, "\n"); put_trimmed(b, m->content); sb_puts(b, "\n"); }
            for (uint32_t k = 0; k < m->tool_call_count; ++k) {
                const rl_tool_call *tc = &m->tool_calls[k];
                sb_puts(b, "\n<tool_call>\n<function="); sb_puts(b, tc->name); sb_puts(b, ">\n");
                struct rl_json *parsed = NULL;
                const struct rl_json *args = tc->arguments;
                if (args && args->type == 's') { parsed = jparse_text(args->str, strlen(args->str)); args = parsed; }
                if (args && args->type == 'o') {
                    for (uint32_t a = 0; a < args->count; ++a) {
                        sb_puts(b, "<parameter="); sb_puts(b, args->keys[a]); sb_puts(b, ">\n");
                        if (args->items[a].type == 's') sb_puts(b, args->items[a].str); else jdump(b, &args->items[a]);
                        sb_puts(b, "\n</parameter>\n");
                    }
                }
                rl_json_free(parsed);
                sb_puts(b, "</function>\n</tool_call>");
            }
            sb_puts(b, "<|im_end|>\n");
        } else if (is_role(m, "tool")) {
            if (i > first && !is_role(&ms[i - 1u], "tool")) sb_puts(b, "<|im_start|>user");   /* loop.previtem */
            sb_puts(b, "\n<tool_response>\n"); sb_puts(b, m->content); sb_puts(b, "\n</tool_response>");
            if (i + 1u == n || !is_role(&ms[i + 1u], "tool")) sb_puts(b, "<|im_end|>\n");
        } else {
            put_msg(b, m);
        }
    }
}

const char *rl_server_qwen4_effort(const rl_chat_request *req, char *error, size_t cap) {
    static const char *const known[] = {"off", "low", "high", "xhigh"};
    const char *e = req->reasoning_effort;
    if (strcmp(e, "minimal") == 0) e = "low"; else if (strcmp(e, "max") == 0) e = "xhigh"; else if (strcmp(e, "medium") == 0) e = "";
    const char *effort = !e[0] ? NULL : strcmp(e, "none") == 0 ? "off" : NULL;
    for (size_t i = 0; e[0] && !effort && i < sizeof(known) / sizeof(known[0]); ++i) if (strcmp(e, known[i]) == 0) effort = known[i];
    if (e[0] && !effort) {
        set_error(error, cap, "reasoning_effort \"%s\" is not supported by the chat template, supported levels: low, high, xhigh", e);
        return NULL;
    }
    if (req->enable_thinking == 0) {
        if (effort && strcmp(effort, "off") != 0) {
            set_error(error, cap, "Conflicting thinking settings: enable_thinking=false with reasoning_effort=%s.", req->reasoning_effort);
            return NULL;
        }
        return "off";
    }
    return effort ? effort : "high";
}

/* dev86: Qwen4-35B-A3B, as llama.cpp at the Qwen4 pin renders the GGUF's template (tests/fixtures/chat_template_qwen4.jinja;
 * scripts/dev/qwen4_chat_check.py compares the ids with llama-server's): llama.cpp hands the template each tool as
 * {"type", "function": {"name", "description", "parameters"}} and string arguments parsed to objects, numbers in
 * nlohmann's form. Tool results that answer the previous assistant's calls by id are put in the calls' order. */
static void render_qwen4(sb *b, const rl_chat_request *req) {
    const char *effort = rl_server_qwen4_effort(req, NULL, 0);
    if (!effort) effort = "high";   /* the backend refuses such a request before rendering it */
    sb_puts(b, "<|im_start|>system\n");
    const size_t effort_from = b->len;
    sb_puts(b, "Reasoning effort is set to "); sb_puts(b, effort); sb_puts(b, ".");
    sb_data_end(b, effort_from);
    if (req->tools) {
        sb_puts(b, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (uint32_t i = 0; i < req->tools->count; ++i) {
            const struct rl_json *t = &req->tools->items[i];
            if (jget(t, "function")) t = jget(t, "function");
            const struct rl_json *name = jget(t, "name"), *desc = jget(t, "description"), *params = jget(t, "parameters");
            const size_t from = b->len;
            sb_puts(b, "{\"type\": \"function\", \"function\": {\"name\": ");
            jdump2(b, name, 1);
            sb_puts(b, ", \"description\": ");
            if (desc && desc->type == 's') jdump2(b, desc, 1); else sb_puts(b, "\"\"");
            sb_puts(b, ", \"parameters\": ");
            if (params && params->type == 'o') jdump2(b, params, 1); else sb_puts(b, "{}");
            sb_puts(b, "}}");
            sb_data_end(b, from);
            sb_puts(b, "\n");
        }
        sb_puts(b, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n");
        sb_puts_data(b, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        sb_puts(b, "</tool_call>");
    }
    sb_puts(b, "<|im_end|>\n");
    /* the template's tool-result ordering: a run of tool messages is sorted by the index of its tool_call_id among the
     * last assistant message's call ids when every one of them is found, else kept in input order */
    const uint32_t n = req->message_count;
    uint32_t *order = (uint32_t *)malloc((size_t)n * sizeof(uint32_t) + 1u), *pos = (uint32_t *)malloc((size_t)n * sizeof(uint32_t) + 1u);
    if (!order || !pos) { free(order); free(pos); b->oom = 1; return; }
    const rl_chat_message *calls_of = NULL;   /* the last assistant message seen */
    for (uint32_t i = 0; i < n;) {
        if (!is_role(&req->messages[i], "tool")) {
            if (is_role(&req->messages[i], "assistant")) calls_of = &req->messages[i];
            order[i] = i; i++;
            continue;
        }
        uint32_t end = i;
        int resolved = 1;
        for (; end < n && is_role(&req->messages[end], "tool"); ++end) {
            const char *cid = req->messages[end].tool_call_id;
            pos[end] = UINT32_MAX;
            for (uint32_t k = 0; cid && calls_of && k < calls_of->tool_call_count && pos[end] == UINT32_MAX; ++k)
                if (calls_of->tool_calls[k].id && strcmp(calls_of->tool_calls[k].id, cid) == 0) pos[end] = k;
            if (pos[end] == UINT32_MAX) resolved = 0;
        }
        for (uint32_t k = i; k < end; ++k) order[k] = k;
        if (resolved)   /* a stable insertion sort by position (a run is a handful of messages) */
            for (uint32_t k = i + 1u; k < end; ++k) {
                const uint32_t v = order[k];
                uint32_t at = k;
                while (at > i && pos[order[at - 1u]] > pos[v]) { order[at] = order[at - 1u]; at--; }
                order[at] = v;
            }
        i = end;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const rl_chat_message *m = &req->messages[order[i]];
        if (is_role(m, "assistant")) {
            sb_puts(b, "<|im_start|>assistant\n<think>");
            size_t from = b->len;
            if (m->reasoning) put_trimmed(b, m->reasoning);
            sb_data_end(b, from);
            sb_puts(b, "</think>");
            from = b->len;
            put_trimmed(b, m->content);
            sb_data_end(b, from);
            for (uint32_t k = 0; k < m->tool_call_count; ++k) {
                const rl_tool_call *tc = &m->tool_calls[k];
                sb_puts(b, "<tool_call>\n");
                from = b->len;
                sb_puts(b, "<function="); sb_puts(b, tc->name); sb_puts(b, ">\n");
                struct rl_json *parsed = NULL;
                const struct rl_json *args = tc->arguments;
                if (args && args->type == 's') { parsed = jparse_text(args->str, strlen(args->str)); args = parsed; }
                for (uint32_t a = 0; args && args->type == 'o' && a < args->count; ++a) {   /* ponytail: other arguments render none */
                    sb_puts(b, "<parameter="); sb_puts(b, args->keys[a]); sb_puts(b, ">\n");
                    if (args->items[a].type == 's') sb_puts(b, args->items[a].str); else jdump2(b, &args->items[a], 1);
                    sb_puts(b, "\n</parameter>\n");
                }
                rl_json_free(parsed);
                sb_puts(b, "</function>\n");
                sb_data_end(b, from);
                sb_puts(b, "</tool_call>");
            }
            sb_puts(b, "<|im_end|>\n");
        } else if (is_role(m, "tool")) {
            sb_puts(b, "<|im_start|>tool\n"); sb_puts_data(b, m->content); sb_puts(b, "\n<|im_end|>\n");
        } else {
            put_msg(b, m);
        }
    }
    free(order); free(pos);
    sb_puts(b, "<|im_start|>assistant\n<think>");
    if (strcmp(effort, "off") == 0) sb_puts(b, "</think>");
}

char *rl_server_prompt_spans(const rl_chat_request *req, int tool_format, rl_text_span **spans, uint32_t *span_count) {
    sb b = {0};
    if (spans) { *spans = NULL; *span_count = 0; }
    if (tool_format == RL_TOOLS_QWEN4) {   /* dev86: its own generation prompt */
        render_qwen4(&b, req);
        if (b.oom) { sb_free(&b); return NULL; }
        if (spans) {   /* the marked data pieces and the protocol text between them, in order (control spans are never empty) */
            rl_text_span *out = (rl_text_span *)malloc(((size_t)b.data_count * 2u + 1u) * sizeof(*out));
            if (!out) { sb_free(&b); return NULL; }
            size_t at = 0;
            uint32_t n = 0;
            for (uint32_t i = 0; i < b.data_count; ++i) {
                if (b.data_spans[i][0] > at) out[n++] = (rl_text_span){at, b.data_spans[i][0] - at, 0};
                out[n++] = (rl_text_span){b.data_spans[i][0], b.data_spans[i][1] - b.data_spans[i][0], 1};
                at = b.data_spans[i][1];
            }
            if (b.len > at) out[n++] = (rl_text_span){at, b.len - at, 0};
            *spans = out; *span_count = n;
        }
        char *text = b.data;
        b.data = NULL;
        sb_free(&b);
        return text;
    }
    if (req->message_count) {
        if (tool_format == RL_TOOLS_XML) render_xml(&b, req);
        else render_json(&b, req);
    }
    sb_puts(&b, "<|im_start|>assistant\n");
    if (b.oom) { sb_free(&b); return NULL; }
    if (spans) {   /* Qwen3 parses special tokens in the whole prompt: one control span */
        *spans = (rl_text_span *)malloc(sizeof(**spans));
        if (!*spans) { sb_free(&b); return NULL; }
        (*spans)[0] = (rl_text_span){0, b.len, 0};
        *span_count = 1;
    }
    free(b.data_spans);   /* put_msg marks data for every format; only Qwen4's renderer uses the marks */
    return b.data;
}

char *rl_server_prompt(const rl_chat_request *req, int tool_format) { return rl_server_prompt_spans(req, tool_format, NULL, NULL); }

char *rl_server_chatml(const rl_chat_request *req) { return rl_server_prompt(req, RL_TOOLS_JSON); }

int rl_server_tool_format(const char *chat_template) {
    if (chat_template && strstr(chat_template, "Reasoning effort is set to ")) return RL_TOOLS_QWEN4;
    return chat_template && strstr(chat_template, "<function=") ? RL_TOOLS_XML : RL_TOOLS_JSON;
}

/* ------------------------------------------------------------------ HTTP transport */

static int send_all(int fd, const char *p, size_t n) {
    while (n) {
        const ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        p += w;
        n -= (size_t)w;
    }
    return 1;
}

static const char *status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

static int send_response(int fd, int status, const char *content_type, const char *body, size_t len) {
    char head[512];
    const int n = snprintf(head, sizeof(head),
        "HTTP/1.1 %d %s\r\n%sContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        status, status_text(status), status == 401 ? "WWW-Authenticate: Bearer\r\n" : "", content_type, len);
    return n > 0 && (size_t)n < sizeof(head) && send_all(fd, head, (size_t)n) && send_all(fd, body, len);
}

static void send_json_error(int fd, int status, const char *message) {
    sb b = {0};
    const char *type = status >= 500 && status != RL_SERVER_CONTEXT_EXCEEDED ? "server_error" : "invalid_request_error";
    const char *code = status == 401 ? "\"invalid_api_key\"" : status == RL_SERVER_CONTEXT_EXCEEDED ? "\"context_length_exceeded\"" : "null";
    if (status == RL_SERVER_CONTEXT_EXCEEDED) status = 400;
    sb_puts(&b, "{\"error\":{\"message\":");
    json_str(&b, message, strlen(message));
    sb_printf(&b, ",\"type\":\"%s\",\"param\":null,\"code\":%s}}", type, code);
    if (!b.oom) send_response(fd, status, "application/json", b.data, b.len);
    sb_free(&b);
}

/* dev87: the same errors on the Anthropic route: {"type":"error","error":{"type":...,"message":...}} */
static void send_anthropic_error(int fd, int status, const char *message) {
    sb b = {0};
    if (status == RL_SERVER_CONTEXT_EXCEEDED) status = 400;
    const char *type = status == 401 ? "authentication_error" : status == 404 ? "not_found_error" : status == 413 ? "request_too_large" :
                       status == 503 ? "overloaded_error" : status >= 500 ? "api_error" : "invalid_request_error";
    sb_printf(&b, "{\"type\":\"error\",\"error\":{\"type\":\"%s\",\"message\":", type);
    json_str(&b, message, strlen(message));
    sb_puts(&b, "}}");
    if (!b.oom) send_response(fd, status, "application/json", b.data, b.len);
    sb_free(&b);
}

static void send_api_error(int fd, int status, const char *message, int anthropic) {
    if (anthropic) send_anthropic_error(fd, status, message); else send_json_error(fd, status, message);
}

typedef struct {
    char method[16];
    char path[256];
    char *body;
    size_t body_len;
    int anthropic_version;   /* dev88: the anthropic-version header was present */
} http_request;

/* 1 when the Authorization value v[0..e) (leading blanks skipped, inside one header line) is "Bearer KEY" with this
 * key. The scheme is case-insensitive (RFC 7235); the token is compared in time that depends on the key's length only. */
static int bearer_matches(const char *v, const char *e, const char *key) {
    while (e > v && (e[-1] == ' ' || e[-1] == '\t')) e--;
    if (e - v < 7 || strncasecmp(v, "Bearer", 6) != 0 || (v[6] != ' ' && v[6] != '\t')) return 0;
    const char *t = v + 7;
    while (t < e && (*t == ' ' || *t == '\t')) t++;
    const size_t tlen = (size_t)(e - t), klen = strlen(key);
    volatile unsigned char diff = (unsigned char)(tlen != klen);
    for (size_t i = 0; i < klen; ++i) diff |= (unsigned char)(key[i] ^ (i < tlen ? t[i] : 0));
    return diff == 0;
}

static int is_health(const http_request *req) {
    return strcmp(req->method, "GET") == 0 && (strcmp(req->path, "/health") == 0 || strcmp(req->path, "/v1/health") == 0);
}

static double mono_ms(void);

/* dev88: recv with a deadline on the monotonic clock, waited for in slices that also look at *stop. -1 with errno ETIMEDOUT
 * past the deadline and ECANCELED on *stop. */
static ssize_t recv_by(int fd, char *buf, size_t n, double deadline, volatile sig_atomic_t *stop) {
    for (;;) {
        if (stop && *stop) { errno = ECANCELED; return -1; }
        const double left = deadline - mono_ms();
        if (left <= 0.0) { errno = ETIMEDOUT; return -1; }
        struct pollfd p = {fd, POLLIN, 0};
        const int pr = poll(&p, 1, left < 250.0 ? (int)left + 1 : 250);
        if (pr == 0 || (pr < 0 && errno == EINTR)) continue;
        if (pr < 0) return -1;
        const ssize_t r = recv(fd, buf, n, 0);
        if (r < 0 && errno == EINTR) continue;
        return r;
    }
}

/* dev88: reads and drops the body of a refused request (have bytes of it came with the headers), so that the client reads the
 * answer and not a reset, until no byte has come for idle_ms or total_ms have passed. A body of more than twice the limit is
 * not waited for. 0 when *stop was set. */
static int drain_body(int fd, char *buf, size_t have, long long content_length, double idle_ms, double total_ms,
                      volatile sig_atomic_t *stop) {
    if (content_length > 2ll * (long long)RL_SERVER_MAX_BODY) return 1;
    const double end = mono_ms() + total_ms;
    size_t left = content_length > (long long)have ? (size_t)content_length - have : 0u;
    while (left) {
        const double idle = mono_ms() + idle_ms;
        const ssize_t r = recv_by(fd, buf, left < RL_SERVER_MAX_HEADER ? left : RL_SERVER_MAX_HEADER, idle < end ? idle : end, stop);
        if (r <= 0) return !(r < 0 && errno == ECANCELED);
        left -= (size_t)r;
    }
    return 1;
}

/* Returns 0 on success, otherwise the HTTP status to answer with (-1: connection unusable). With api_key set, a request
 * without the right key (GET /health excepted) is answered 401 before its body is read into memory or parsed. The header
 * block has one deadline, a body must keep arriving (rl_server_config). A GET's body is not read. */
static int read_request(int fd, http_request *req, const rl_server_config *cfg, volatile sig_atomic_t *stop,
                        char *msg, size_t msg_cap) {
    const char *api_key = cfg->api_key;
    const double header_deadline = mono_ms() + (double)cfg->header_ms;
    memset(req, 0, sizeof(*req));
    char *buf = (char *)malloc(RL_SERVER_MAX_HEADER + 1u);
    if (!buf) { set_error(msg, msg_cap, "out of memory"); return 500; }
    size_t len = 0;
    char *header_end = NULL;
    while (!header_end) {
        if (len >= RL_SERVER_MAX_HEADER) { free(buf); set_error(msg, msg_cap, "request headers too large"); return 413; }
        const ssize_t r = recv_by(fd, buf + len, RL_SERVER_MAX_HEADER - len, header_deadline, stop);
        if (r < 0 && errno == ETIMEDOUT) { free(buf); set_error(msg, msg_cap, "request timed out"); return 408; }
        if (r <= 0) { free(buf); return -1; }
        len += (size_t)r;
        buf[len] = '\0';
        header_end = strstr(buf, "\r\n\r\n");
        /* a NUL byte hides the end of the headers from strstr: refuse it now rather than wait for the timeout */
        if (!header_end && memchr(buf, '\0', len)) { free(buf); set_error(msg, msg_cap, "NUL byte in the request headers"); return 400; }
    }
    const size_t header_len = (size_t)(header_end - buf) + 4u;

    /* request line */
    char *line_end = strstr(buf, "\r\n");
    char *sp1 = memchr(buf, ' ', (size_t)(line_end - buf));
    char *sp2 = sp1 ? memchr(sp1 + 1, ' ', (size_t)(line_end - sp1 - 1)) : NULL;
    if (!sp1 || !sp2 || (size_t)(sp1 - buf) >= sizeof(req->method) || (size_t)(sp2 - sp1 - 1) >= sizeof(req->path) ||
        strncmp(sp2 + 1, "HTTP/1.", 7) != 0) {
        free(buf); set_error(msg, msg_cap, "malformed request line"); return 400;
    }
    memcpy(req->method, buf, (size_t)(sp1 - buf));
    memcpy(req->path, sp1 + 1, (size_t)(sp2 - sp1 - 1));
    char *q = strchr(req->path, '?');
    if (q) *q = '\0';

    /* headers */
    long long content_length = -1;
    int chunked = 0, bad_length = 0, expect = 0, auth_headers = 0, auth_ok = 0, xkey_headers = 0, xkey_ok = 0;
    for (char *h = line_end + 2; h < header_end;) {
        char *e = strstr(h, "\r\n");
        if (!e || e > header_end) break;
        char *colon = memchr(h, ':', (size_t)(e - h));
        if (colon) {
            const size_t name_len = (size_t)(colon - h);
            char *v = colon + 1;
            while (v < e && (*v == ' ' || *v == '\t')) v++;
            if (name_len == 14 && strncasecmp(h, "Content-Length", 14) == 0) {
                char *endp = NULL;
                errno = 0;
                const long long cl = strtoll(v, &endp, 10);
                while (endp && endp < e && (*endp == ' ' || *endp == '\t')) endp++;
                if (errno || cl < 0 || endp != e || (content_length >= 0 && content_length != cl)) bad_length = 1;
                else content_length = cl;
            } else if (name_len == 17 && strncasecmp(h, "Transfer-Encoding", 17) == 0) {
                chunked = 1;
            } else if (name_len == 6 && strncasecmp(h, "Expect", 6) == 0) {
                expect = e - v >= 12 && strncasecmp(v, "100-continue", 12) == 0;
            } else if (name_len == 17 && strncasecmp(h, "anthropic-version", 17) == 0) {
                req->anthropic_version = 1;
            } else if (api_key && name_len == 13 && strncasecmp(h, "Authorization", 13) == 0) {
                auth_headers++;   /* two Authorization headers are refused, whatever they hold */
                auth_ok = bearer_matches(v, e, api_key);
            } else if (api_key && name_len == 9 && strncasecmp(h, "x-api-key", 9) == 0) {   /* dev87: Anthropic clients */
                const char *ve = e;
                while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
                const size_t klen = strlen(api_key);
                volatile unsigned char diff = (unsigned char)((size_t)(ve - v) != klen);
                for (size_t i = 0; i < klen; ++i) diff |= (unsigned char)(api_key[i] ^ (i < (size_t)(ve - v) ? v[i] : 0));
                xkey_headers++;
                xkey_ok = diff == 0;
            }
        }
        h = e + 2;
    }
    /* a client that waits for 100 Continue and has sent nothing sends no body after a refusal: nothing to drain */
    const int unsent = expect && len == header_len;
    if (api_key && !(auth_headers == 1 && auth_ok) && !(xkey_headers == 1 && xkey_ok) && !is_health(req)) {
        /* drop a body that came with the headers or follows them (bounded), so the client reads the 401, not a reset */
        const int drained = chunked || bad_length || unsent ||
                            drain_body(fd, buf, len - header_len, content_length, cfg->drain_nokey_ms, cfg->drain_nokey_ms, stop);
        free(buf);
        if (!drained) return -1;
        set_error(msg, msg_cap, auth_headers || xkey_headers ? "invalid API key" : "missing API key: send Authorization: Bearer KEY or x-api-key: KEY");
        return 401;
    }
    if (strcmp(req->method, "GET") == 0) { free(buf); return 0; }   /* dev88: no GET route reads a body, so none is waited for */
    if (bad_length) { free(buf); set_error(msg, msg_cap, "invalid Content-Length"); return 400; }
    if (chunked) { free(buf); set_error(msg, msg_cap, "chunked request bodies are not supported"); return 501; }
    if (content_length < 0) content_length = 0;
    if (content_length > (long long)RL_SERVER_MAX_BODY) {
        const int drained = unsent || drain_body(fd, buf, len - header_len, content_length, cfg->drain_ms, 6.0 * cfg->drain_ms, stop);
        free(buf);
        if (!drained) return -1;
        set_error(msg, msg_cap, "request body too large"); return 413;
    }

    const size_t body_len = (size_t)content_length;
    char *body = (char *)malloc(body_len + 1u);
    if (!body) { free(buf); set_error(msg, msg_cap, "out of memory"); return 500; }
    size_t have = len - header_len;
    if (have > body_len) have = body_len;
    memcpy(body, buf + header_len, have);
    free(buf);
    if (expect && have < body_len) send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25u);
    double deadline = mono_ms() + (double)cfg->body_grace_ms;
    while (have < body_len) {
        const ssize_t r = recv_by(fd, body + have, body_len - have, deadline, stop);
        if (r < 0 && errno == ETIMEDOUT) { free(body); set_error(msg, msg_cap, "request timed out"); return 408; }
        if (r <= 0) { free(body); return -1; }
        have += (size_t)r;
        /* dev88: each byte buys 1 / 16384 s, and a body is never more than body_grace_ms ahead: it must keep arriving at
         * 16 KiB/s and may fall behind by that much, whatever it sent before */
        deadline += (double)r * 1000.0 / RL_SERVER_BODY_BYTES_PER_S;
        const double most = mono_ms() + (double)cfg->body_grace_ms;
        if (deadline > most) deadline = most;
    }
    body[body_len] = '\0';
    req->body = body;
    req->body_len = body_len;
    return 0;
}

/* ------------------------------------------------------------------ chat completions */

typedef struct {
    int fd;
    int stream;
    int headers_sent;
    int client_gone;
    int stopped;
    volatile sig_atomic_t *stop;
    const char *id;
    const char *model;
    long created;
    sb pending;   /* bytes held back until they form complete UTF-8 and cannot start a stop sequence */
    sb text;      /* non-streaming: the whole completion */
    char *const *stops;
    uint32_t stop_count;
    int stop_matched;  /* a stop sequence ended the completion */
    int tools_on;      /* dev59: the request has tools: <tool_call> switches the rest of the output to capture */
    int capturing;
    sb calls;          /* the output from the first <tool_call> on */
    /* dev86 (Qwen4 with thinking on): the output starts inside the prompt's <think>; up to </think> it goes out as
     * reasoning_content (whitespace around it dropped), then the content starts after the whitespace that follows */
    int thinking;
    int reasoning_started;
    int skip_ws;
    sb reasoning;      /* non-streaming: the whole reasoning */
    /* dev87 Anthropic stream: the open content block (0 none, 1 thinking, 2 text) and the next block index */
    int anthropic;
    int blk_kind;
    uint32_t blk_index;
    char stop_hit[RL_SERVER_MAX_STOP_BYTES + 1u];   /* the stop sequence that ended the completion */
    uint32_t ping_ms;                               /* dev87: rl_server_config.ping_ms, and the time of the last byte written */
    double last_ms;
    double checked_ms;                              /* dev88: when sink_emit last asked whether the client is there */
    const rl_server_result *result;                 /* dev88: the backend's counts, once the request runs */
} sink_state;

static const char RL_TOOL_OPEN[] = "<tool_call>";
static const char RL_THINK_CLOSE[] = "</think>";
static const char RL_TOOL_CLOSE[] = "</tool_call>";

static int is_space(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

static double mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int sse_send(sink_state *s, sb *event) {
    if (event->oom) return 0;
    if (!send_all(s->fd, event->data, event->len)) { s->client_gone = 1; return 0; }
    s->last_ms = mono_ms();
    return 1;
}

/* dev88: the usage objects. Anthropic counts the reused tokens apart from the new ones */
static void put_a_usage(sb *b, const rl_server_result *r, uint32_t output) {
    sb_printf(b, "{\"input_tokens\":%u,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":%u,\"output_tokens\":%u}",
              r->prompt_tokens - r->cached_tokens, r->cached_tokens, output);
}

static void put_usage(sb *b, const rl_server_result *r) {
    sb_printf(b, "{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u}}",
              r->prompt_tokens, r->completion_tokens, r->prompt_tokens + r->completion_tokens, r->cached_tokens);
}

static void chunk_head(sink_state *s, sb *b) {
    sb_puts(b, "data: {\"id\":");
    json_str(b, s->id, strlen(s->id));
    sb_printf(b, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", s->created);
    json_str(b, s->model, strlen(s->model));
    sb_puts(b, ",\"system_fingerprint\":null,\"choices\":[");
}

static void chunk_prefix(sink_state *s, sb *b) {
    chunk_head(s, b);
    sb_puts(b, "{\"index\":0,\"delta\":");
}

static int sse_headers(sink_state *s) {
    if (s->headers_sent) return 1;
    static const char head[] =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if (!send_all(s->fd, head, sizeof(head) - 1u)) { s->client_gone = 1; return 0; }
    s->headers_sent = 1;
    sb b = {0};
    if (s->anthropic) {   /* the counts, when the prompt is counted by now (zeros from a ping while queued); message_delta has the final ones */
        sb_puts(&b, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":");
        json_str(&b, s->id, strlen(s->id));
        sb_puts(&b, ",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
        json_str(&b, s->model, strlen(s->model));
        sb_puts(&b, ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":");
        const rl_server_result none = {0};
        put_a_usage(&b, s->result ? s->result : &none, 0);
        sb_puts(&b, "}}\n\n");
    } else {
        chunk_prefix(s, &b);
        sb_puts(&b, "{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n");
    }
    const int ok = sse_send(s, &b);
    sb_free(&b);
    return ok;
}

/* dev87: ends the open Anthropic content block, if any */
static void a_close(sink_state *s, sb *b) {
    if (!s->blk_kind) return;
    sb_printf(b, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%u}\n\n", s->blk_index++);
    s->blk_kind = 0;
}

/* thinking (kind 1) and text (kind 2) deltas: a change of kind closes the open block and opens the next one */
static int a_delta(sink_state *s, int kind, const char *bytes, size_t n) {
    sb b = {0};
    if (s->blk_kind != kind) {
        a_close(s, &b);
        sb_printf(&b, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":%u,\"content_block\":%s}\n\n",
                  s->blk_index, kind == 1 ? "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}" : "{\"type\":\"text\",\"text\":\"\"}");
        s->blk_kind = kind;
    }
    sb_printf(&b, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":%u,\"delta\":{\"type\":\"%s\",\"%s\":",
              s->blk_index, kind == 1 ? "thinking_delta" : "text_delta", kind == 1 ? "thinking" : "text");
    json_str(&b, bytes, n);
    sb_puts(&b, "}}\n\n");
    const int ok = sse_send(s, &b);
    sb_free(&b);
    return ok;
}

static int sse_delta(sink_state *s, const char *field, const char *bytes, size_t n) {
    if (!n) return 1;
    if (!sse_headers(s)) return 0;
    if (s->anthropic) return a_delta(s, field[0] == 'r' ? 1 : 2, bytes, n);
    sb b = {0};
    chunk_prefix(s, &b);
    sb_printf(&b, "{\"%s\":", field);
    json_str(&b, bytes, n);
    sb_puts(&b, "},\"logprobs\":null,\"finish_reason\":null}]}\n\n");
    const int ok = sse_send(s, &b);
    sb_free(&b);
    return ok;
}

static int sink_out(sink_state *s, const char *bytes, size_t n) {
    if (!n) return 1;
    if (s->stream) return sse_delta(s, "content", bytes, n);
    sb_put(&s->text, bytes, n);
    return !s->text.oom;
}

static int reasoning_out(sink_state *s, const char *bytes, size_t n) {   /* dev86 */
    if (!n) return 1;
    s->reasoning_started = 1;
    if (s->stream) return sse_delta(s, "reasoning_content", bytes, n);
    sb_put(&s->reasoning, bytes, n);
    return !s->reasoning.oom;
}

static int sink_emit(void *user, const char *bytes, size_t len);

/* dev86: the thinking section. Leading whitespace is dropped, trailing whitespace and a partial </think> wait. */
static int think_emit(sink_state *s, const char *bytes, size_t len) {
    sb_put(&s->pending, bytes, len);
    if (s->pending.oom) return 0;
    char *marker[1] = {(char *)RL_THINK_CLOSE};
    size_t k = 0;
    const int found = rl_stop_scan(s->pending.data, s->pending.len, marker, 1u, &k);
    size_t start = 0;
    if (!s->reasoning_started) while (start < k && is_space(s->pending.data[start])) start++;
    size_t end = k;
    while (end > start && is_space(s->pending.data[end - 1u])) end--;
    if (!found) {
        const size_t u = start + rl_utf8_complete_prefix(s->pending.data + start, end - start);
        if (!reasoning_out(s, s->pending.data + start, u - start)) return 0;
        memmove(s->pending.data, s->pending.data + u, s->pending.len - u);
        s->pending.len -= u;
        return 1;
    }
    if (!reasoning_out(s, s->pending.data + start, end - start)) return 0;
    s->thinking = 0;
    s->skip_ws = 1;
    const size_t after = k + sizeof(RL_THINK_CLOSE) - 1u, rest = s->pending.len - after;
    char *tail = rest ? (char *)malloc(rest) : NULL;
    if (rest && !tail) return 0;
    if (rest) memcpy(tail, s->pending.data + after, rest);
    s->pending.len = 0;
    const int ok = !rest || sink_emit(s, tail, rest);
    free(tail);
    return ok;
}

/* dev87: no text yet; an SSE comment (Anthropic: its ping event) once the client has heard nothing for ping_ms */
static int sse_ping(sink_state *s) {
    if (!s->stream || mono_ms() - s->last_ms < (double)s->ping_ms) return 1;
    if (!sse_headers(s)) return 0;
    sb b = {0};
    sb_puts(&b, s->anthropic ? "event: ping\ndata: {\"type\":\"ping\"}\n\n" : ": ping\n\n");
    const int ok = sse_send(s, &b);
    sb_free(&b);
    return ok;
}

/* A failure after the headers went out: an error event on the open stream. */
static void sse_error(sink_state *s, int status, const char *message) {
    const int context = status == RL_SERVER_CONTEXT_EXCEEDED, bad = context || status == 400;
    sb b = {0};
    if (s->anthropic) {
        sb_printf(&b, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"%s\",\"message\":",
                  bad ? "invalid_request_error" : status == 503 ? "overloaded_error" : "api_error");
        json_str(&b, message, strlen(message));
        sb_puts(&b, "}}\n\n");
    } else {
        sb_puts(&b, "data: {\"error\":{\"message\":");
        json_str(&b, message, strlen(message));
        sb_printf(&b, ",\"type\":\"%s\",\"param\":null,\"code\":%s}}\n\n", bad ? "invalid_request_error" : "server_error",
                  context ? "\"context_length_exceeded\"" : "null");
    }
    sse_send(s, &b);
    sb_free(&b);
}

/* The client gave up: closed or reset its side (dev88: also one that only shut down its sending side). A queued one is skipped
 * instead of generating for nobody; a running one stops the generation (sink_emit). */
static int client_closed(int fd) {
    struct pollfd p = {fd, POLLIN, 0};
    if (poll(&p, 1, 0) <= 0) return 0;
    if (p.revents & (POLLHUP | POLLERR)) return 1;
    char c;
    const ssize_t r = recv(fd, &c, 1u, MSG_PEEK | MSG_DONTWAIT);
    return r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

static int sink_emit(void *user, const char *bytes, size_t len) {
    sink_state *s = (sink_state *)user;
    if (s->stop_matched) return 0;
    if (!s->client_gone) {   /* dev88: also where nothing is written for a long time: no stream, a tool call being captured */
        const double now = mono_ms();
        if (now - s->checked_ms >= 250.0) { s->checked_ms = now; s->client_gone = client_closed(s->fd); }
    }
    if (s->client_gone || (s->stop && *s->stop)) { s->stopped = 1; return 0; }
    if (!len && s->ping_ms) return sse_ping(s);
    if (s->thinking) return think_emit(s, bytes, len);
    if (s->skip_ws) {
        while (len && is_space(*bytes)) { bytes++; len--; }
        if (!len) return 1;
        s->skip_ws = 0;
    }
    if (s->capturing) {   /* nothing goes out until the call is whole (dev88: but the ping, or the client gives up) */
        sb_put(&s->calls, bytes, len);
        return s->calls.oom ? 0 : s->ping_ms ? sse_ping(s) : 1;
    }
    sb_put(&s->pending, bytes, len);
    if (s->pending.oom) return 0;
    size_t k = s->pending.len;
    if (s->tools_on) {
        char *marker[1] = {(char *)RL_TOOL_OPEN};
        size_t tcut = 0, scut = SIZE_MAX;
        const int found = rl_stop_scan(s->pending.data, s->pending.len, marker, 1u, &tcut);
        const int stop_first = s->stop_count && rl_stop_scan(s->pending.data, s->pending.len, s->stops, s->stop_count, &scut) &&
                               scut < tcut;
        if (found && !stop_first) {
            /* the content before the call, without the one newline the template puts back between them: a model that
             * leaves a blank line (".\n\n<tool_call>", Qwen3-Next does) keeps ".\n", so the turn renders back
             * exactly as written and the next request reuses the state (dev59b) */
            size_t c = tcut;
            if (c && s->pending.data[c - 1u] == '\n') c--;
            const int ok = sink_out(s, s->pending.data, c);
            s->capturing = 1;
            sb_put(&s->calls, s->pending.data + tcut, s->pending.len - tcut);
            s->pending.len = 0;
            return ok && !s->calls.oom;
        }
        if (tcut < k) k = tcut;   /* a partial <tool_call> is held back */
    }
    if (s->stop_count) {
        size_t cut = 0;
        if (rl_stop_scan(s->pending.data, s->pending.len, s->stops, s->stop_count, &cut)) {
            /* the text before the stop sequence is complete UTF-8 (the stop sequence starts a character) */
            s->stop_matched = 1;
            for (uint32_t i = 0; i < s->stop_count; ++i)
                if (strncmp(s->pending.data + cut, s->stops[i], strlen(s->stops[i])) == 0) { snprintf(s->stop_hit, sizeof(s->stop_hit), "%s", s->stops[i]); break; }
            const int ok = sink_out(s, s->pending.data, cut);
            s->pending.len = 0;
            (void)ok;
            return 0;
        }
        if (cut < k) k = cut;
    }
    if (s->tools_on) while (k && is_space(s->pending.data[k - 1u])) k--;   /* whitespace may precede a call */
    const size_t u = rl_utf8_complete_prefix(s->pending.data, k);
    if (!u) return 1;
    const int ok = sink_out(s, s->pending.data, u);
    memmove(s->pending.data, s->pending.data + u, s->pending.len - u);
    s->pending.len -= u;
    return ok;
}

/* ------------------------------------------------------------------ dev59: tool calls in the output */

typedef struct {
    char *name;
    char *arguments;   /* JSON text, as the OpenAI API carries it */
} out_call;

typedef struct { char **name; char **arguments; } call_slots;

static int out_call_member(jp *j, const char *key, void *user) {
    call_slots *c = (call_slots *)user;
    if (strcmp(key, "name") == 0) { free(*c->name); *c->name = NULL; return jstring(j, c->name); }
    if (strcmp(key, "arguments") == 0) {
        free(*c->arguments); *c->arguments = NULL;
        if (j->p < j->end && *j->p == '"') return jstring(j, c->arguments);   /* arguments written as a JSON string */
        const char *start = j->p;
        if (!jskip(j)) return 0;
        *c->arguments = strndup(start, (size_t)(j->p - start));   /* the model's own text: rendered back unchanged */
        return *c->arguments ? 1 : jfail(j, "out of memory");
    }
    return jskip(j);
}

/* The schema type of parameter key of tool name ("string", "integer", ...), or NULL. */
static const char *param_type(const struct rl_json *tools, const char *name, const char *key) {
    for (uint32_t i = 0; tools && i < tools->count; ++i) {
        const struct rl_json *t = &tools->items[i];
        if (jget(t, "function")) t = jget(t, "function");
        const struct rl_json *n = jget(t, "name");
        if (!n || n->type != 's' || strcmp(n->str, name) != 0) continue;
        const struct rl_json *ty = jget(jget(jget(jget(t, "parameters"), "properties"), key), "type");
        return ty && ty->type == 's' ? ty->str : NULL;
    }
    return NULL;
}

static const char *find(const char *p, const char *end, const char *needle) {
    const size_t n = strlen(needle);
    for (; p + n <= end; ++p) if (memcmp(p, needle, n) == 0) return p;
    return NULL;
}

/* <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function> -> name and a JSON object of the values.
 * A value is a JSON string unless the tool's schema gives it another type and it parses as JSON. */
static int parse_xml_call(const char *p, const char *end, const struct rl_json *tools, out_call *c) {
    while (p < end && is_space(*p)) p++;
    if (!(end - p > 10 && memcmp(p, "<function=", 10) == 0)) return 0;
    p += 10;
    const char *gt = memchr(p, '>', (size_t)(end - p));
    if (!gt || gt == p) return 0;
    c->name = strndup(p, (size_t)(gt - p));
    if (!c->name) return 0;
    p = gt + 1;
    sb a = {0};
    sb_puts(&a, "{");
    uint32_t count = 0;
    for (;;) {
        while (p < end && is_space(*p)) p++;
        if (end - p >= 11 && memcmp(p, "</function>", 11) == 0) { p += 11; break; }
        /* <parameter=KEY>; dev62: also <KEY>, which the 2-bit Qwen3-Coder sometimes writes ("<command>" ...
         * "</parameter>"), closed by </parameter> or </KEY> */
        const int short_form = !(end - p > 11 && memcmp(p, "<parameter=", 11) == 0);
        if (short_form && !(end - p > 2 && p[0] == '<' && p[1] != '/')) { sb_free(&a); return 0; }
        p += short_form ? 1 : 11;
        const char *kgt = memchr(p, '>', (size_t)(end - p));
        if (!kgt || kgt == p) { sb_free(&a); return 0; }
        for (const char *k = p; k < kgt; ++k)
            if (!((*k >= 'a' && *k <= 'z') || (*k >= 'A' && *k <= 'Z') || (*k >= '0' && *k <= '9') || *k == '_' || *k == '-')) {
                sb_free(&a); return 0;
            }
        char *key = strndup(p, (size_t)(kgt - p));
        const char *v = kgt + 1, *vend = find(v, end, "</parameter>"), *close_end = vend ? vend + 12 : NULL;
        if (key && short_form) {
            char tag[80];
            snprintf(tag, sizeof(tag), "</%.70s>", key);
            const char *alt = find(v, end, tag);
            if (alt && (!vend || alt < vend)) { vend = alt; close_end = alt + strlen(tag); }
        }
        if (!key || !vend) { free(key); sb_free(&a); return 0; }
        p = close_end;
        if (v < vend && *v == '\n') v++;
        if (vend > v && vend[-1] == '\n') vend--;
        if (count++) sb_puts(&a, ", ");
        json_str(&a, key, strlen(key));
        sb_puts(&a, ": ");
        const char *ty = param_type(tools, c->name, key);
        struct rl_json *parsed = ty && strcmp(ty, "string") != 0 ? jparse_text(v, (size_t)(vend - v)) : NULL;
        if (parsed) jdump(&a, parsed); else json_str(&a, v, (size_t)(vend - v));
        rl_json_free(parsed);
        free(key);
    }
    while (p < end && is_space(*p)) p++;
    sb_puts(&a, "}");
    if (p != end || a.oom) { sb_free(&a); return 0; }
    c->arguments = a.data;
    return 1;
}

/* dev60: right content, wrong closing brackets. At 2 bits Qwen3-Next closes nested arguments as '...}}]}' or
 * '...}}}}' instead of '...}]}' (pi's edit tool: 3 of 3 runs). When everything from the first bracket that does not
 * match (or from the end of the value) is closers and whitespace, that tail is replaced by the closers the open
 * brackets need. Returns a malloc'd repaired text, or NULL when the error is anything else. */
static char *repair_closers(const char *p, const char *end) {
    char stack[RL_JSON_MAX_DEPTH];
    int depth = 0, in_str = 0, started = 0;
    const char *q = p;
    for (; q < end; ++q) {
        const char c = *q;
        if (in_str) {
            if (c == '\\') { if (++q >= end) return NULL; continue; }
            if (c == '"') in_str = 0;
            continue;
        }
        if (c == '"') { in_str = 1; continue; }
        if (c == '{' || c == '[') { if (depth == RL_JSON_MAX_DEPTH) return NULL; stack[depth++] = c; started = 1; continue; }
        if (c == '}' || c == ']') {
            if (!depth || stack[depth - 1] != (c == '}' ? '{' : '[')) break;
            if (--depth == 0) { ++q; break; }
        }
    }
    if (in_str || !started) return NULL;
    for (const char *r = q; r < end; ++r) if (!is_space(*r) && *r != '}' && *r != ']') return NULL;
    sb b = {0};
    sb_put(&b, p, (size_t)(q - p));
    while (depth > 0) sb_put(&b, stack[--depth] == '{' ? "}" : "]", 1u);
    if (b.oom) { sb_free(&b); return NULL; }
    return b.data;
}

static int parse_json_call(const char *p, const char *end, out_call *c) {
    char err[8] = {0};
    jp j = {p, end, 0, err, sizeof(err), 1};
    call_slots slots = {&c->name, &c->arguments};
    if (!jobject(&j, out_call_member, &slots)) return 0;
    jws(&j);
    if (j.p != end || !c->name || !c->name[0]) return 0;
    if (!c->arguments && !(c->arguments = strdup("{}"))) return 0;
    return 1;
}

/* The captured output: one or more <tool_call>...</tool_call> blocks and nothing else. 0 when it is not that. */
static int parse_tool_calls(const char *text, size_t len, int format, const struct rl_json *tools, out_call *calls, uint32_t *count) {
    const char *p = text, *end = text + len;
    *count = 0;
    for (;;) {
        while (p < end && is_space(*p)) p++;
        if (p == end) return *count > 0;
        const size_t ol = sizeof(RL_TOOL_OPEN) - 1u;
        if ((size_t)(end - p) < ol || memcmp(p, RL_TOOL_OPEN, ol) != 0 || *count >= RL_SERVER_MAX_TOOL_CALLS) return 0;
        p += ol;
        const char *close = find(p, end, RL_TOOL_CLOSE);
        if (!close) return 0;
        out_call *c = &calls[(*count)++];
        if (format == RL_TOOLS_XML || format == RL_TOOLS_QWEN4) {
            if (!parse_xml_call(p, close, tools, c)) return 0;
        } else if (!parse_json_call(p, close, c)) {
            free(c->name); free(c->arguments); c->name = c->arguments = NULL;
            const char *s = p;
            while (s < close && is_space(*s)) s++;
            char *fixed = repair_closers(s, close);
            const int ok = fixed && parse_json_call(fixed, fixed + strlen(fixed), c);
            free(fixed);
            if (!ok) return 0;
        }
        p = close + sizeof(RL_TOOL_CLOSE) - 1u;
    }
}

static void put_tool_calls(sb *b, const out_call *calls, uint32_t count, const char *id, int with_index) {
    sb_puts(b, "[");
    for (uint32_t i = 0; i < count; ++i) {
        if (i) sb_puts(b, ",");
        sb_puts(b, "{");
        if (with_index) sb_printf(b, "\"index\":%u,", i);
        sb_printf(b, "\"id\":\"call_%s_%u\",\"type\":\"function\",\"function\":{\"name\":", id, i);
        json_str(b, calls[i].name, strlen(calls[i].name));
        sb_puts(b, ",\"arguments\":");
        json_str(b, calls[i].arguments, strlen(calls[i].arguments));
        sb_puts(b, "}}");
    }
    sb_puts(b, "]");
}

/* dev87: a call's arguments as the JSON object tool_use.input must be (a string holding an object is unwrapped) */
static void a_normalize_input(out_call *c) {
    struct rl_json *v = jparse_text(c->arguments, strlen(c->arguments));
    if (v && v->type == 's') { struct rl_json *in = jparse_text(v->str, strlen(v->str)); rl_json_free(v); v = in; }
    sb b = {0};
    if (v && v->type == 'o') jdump(&b, v); else sb_puts(&b, "{}");
    rl_json_free(v);
    free(c->arguments);
    c->arguments = sb_take(&b);
}

static void a_tool_use(sb *b, const char *id, uint32_t i, const out_call *c) {
    sb_printf(b, "{\"type\":\"tool_use\",\"id\":\"toolu_%s_%u\",\"name\":", id, i);
    json_str(b, c->name, strlen(c->name));
    sb_puts(b, ",\"input\":");
}

/* The end of an Anthropic stream: the tool calls whole (one start, one input_json_delta, one stop each), message_delta, message_stop. */
static void a_stream_end(sink_state *s, const out_call *calls, uint32_t n, const char *stop_reason, const rl_server_result *r) {
    if (!sse_headers(s)) return;
    sb b = {0};
    a_close(s, &b);
    for (uint32_t i = 0; i < n; ++i) {
        sb_printf(&b, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":%u,\"content_block\":", s->blk_index);
        a_tool_use(&b, s->id + 4, i, &calls[i]);
        sb_printf(&b, "{}}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":%u,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":", s->blk_index);
        json_str(&b, calls[i].arguments, strlen(calls[i].arguments));
        sb_printf(&b, "}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%u}\n\n", s->blk_index++);
    }
    sb_printf(&b, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\",\"stop_sequence\":", stop_reason);
    if (s->stop_hit[0]) json_str(&b, s->stop_hit, strlen(s->stop_hit)); else sb_puts(&b, "null");
    sb_puts(&b, "},\"usage\":");
    put_a_usage(&b, r, r->completion_tokens);
    sb_puts(&b, "}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
    sse_send(s, &b);
    sb_free(&b);
}

static void a_response(int fd, const sink_state *s, const char *model, const out_call *calls, uint32_t n, const char *stop_reason, const rl_server_result *r) {
    sb b = {0};
    sb_puts(&b, "{\"id\":");
    json_str(&b, s->id, strlen(s->id));
    sb_puts(&b, ",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
    json_str(&b, model, strlen(model));
    sb_puts(&b, ",\"content\":[");
    const char *sep = "";
    if (s->reasoning.len) { sb_puts(&b, "{\"type\":\"thinking\",\"thinking\":"); json_str(&b, s->reasoning.data, s->reasoning.len); sb_puts(&b, ",\"signature\":\"\"}"); sep = ","; }
    if (s->text.len) {
        sb_puts(&b, sep); sb_puts(&b, "{\"type\":\"text\",\"text\":");
        json_str(&b, s->text.data, s->text.len);
        sb_puts(&b, "}");
        sep = ",";
    }
    for (uint32_t i = 0; i < n; ++i) {
        sb_puts(&b, sep); sep = ",";
        a_tool_use(&b, s->id + 4, i, &calls[i]);
        sb_puts(&b, calls[i].arguments);
        sb_puts(&b, "}");
    }
    sb_printf(&b, "],\"stop_reason\":\"%s\",\"stop_sequence\":", stop_reason);
    if (s->stop_hit[0]) json_str(&b, s->stop_hit, strlen(s->stop_hit)); else sb_puts(&b, "null");
    sb_puts(&b, ",\"usage\":");
    put_a_usage(&b, r, r->completion_tokens);
    sb_puts(&b, "}");
    if (b.oom) send_anthropic_error(fd, 500, "out of memory"); else send_response(fd, 200, "application/json", b.data, b.len);
    sb_free(&b);
}

typedef struct chat_job {
    int fd;
    unsigned long request_no;
    rl_chat_request req;
    struct chat_job *next;
    double queued_ms;
    char id[64];
    sink_state sink;   /* set up by job_sink_init: at the first ping while queued, else by run_chat */
} chat_job;

static void job_sink_init(chat_job *job, const char *model, uint32_t ping_ms) {
    sink_state *s = &job->sink;
    if (s->id) return;
    s->created = (long)time(NULL);
    if (job->req.anthropic) snprintf(job->id, sizeof(job->id), "msg_%08lx%06lx", s->created, job->request_no);
    else snprintf(job->id, sizeof(job->id), "chatcmpl-redlite-%ld-%lu", s->created, job->request_no);
    s->anthropic = job->req.anthropic;
    s->fd = job->fd;
    s->stream = job->req.stream;
    s->id = job->id;
    s->model = model;
    s->ping_ms = ping_ms;
    s->last_ms = job->queued_ms;   /* the client has heard nothing since */
}

/* Runs one parsed chat request (worker thread); frees it. */
static void run_chat(chat_job *job, const rl_server_backend *backend, volatile sig_atomic_t *stop, uint32_t ping_ms) {
    char error[512] = {0};
    rl_chat_request req = job->req;
    const int fd = job->fd;
    const unsigned long request_no = job->request_no;
    job_sink_init(job, backend->model_id, ping_ms);
    sink_state s = job->sink;   /* headers_sent: perhaps already, while queued */
    const char *id = s.id;
    const long created = s.created;
    s.stop = stop;
    s.stops = req.stop;
    s.stop_count = req.stop_count;
    const int include_usage = req.include_usage;
    s.tools_on = req.tools != NULL;
    if (backend->tool_format == RL_TOOLS_QWEN4) {   /* dev86: an effort the template refuses is the backend's 400 */
        const char *effort = rl_server_qwen4_effort(&req, NULL, 0);
        s.thinking = effort && strcmp(effort, "off") != 0;
    }

    rl_server_result result = {0};
    int status = 500;
    s.result = &result;
    const int ok = backend->generate(backend->ctx, &req, sink_emit, &s, &result, &status, error, sizeof(error));

    /* flush a held-back tail: a partial stop-sequence prefix, or incomplete UTF-8 (escaped as U+FFFD); dev86: in a
     * thinking section that never closed, the reasoning (trailing whitespace dropped) */
    if (ok && s.pending.len && !s.client_gone && !s.stop_matched) {
        if (s.thinking) {
            size_t e = s.pending.len, b0 = 0;
            while (e && is_space(s.pending.data[e - 1u])) e--;
            if (!s.reasoning_started) while (b0 < e && is_space(s.pending.data[b0])) b0++;
            reasoning_out(&s, s.pending.data + b0, e - b0);
        } else {
            sink_out(&s, s.pending.data, s.pending.len);
        }
        s.pending.len = 0;
    }
    /* dev59: the captured calls; output that is not a well-formed call goes out as text, nothing is lost */
    out_call calls[RL_SERVER_MAX_TOOL_CALLS];
    memset(calls, 0, sizeof(calls));
    uint32_t call_count = 0;
    if (ok && s.capturing && !s.client_gone) {
        if (!parse_tool_calls(s.calls.data, s.calls.len, backend->tool_format, req.tools, calls, &call_count)) {
            /* dev62: the model wrote <tool_call> but not a well-formed call; what it wrote goes to the client as text */
            fprintf(stderr, "[redlite-server] request %lu: unparsed tool call (%zu bytes, sent as text): %.*s\n", request_no,
                    s.calls.len, (int)(s.calls.len < 2000u ? s.calls.len : 2000u), s.calls.data);
            for (uint32_t i = 0; i < RL_SERVER_MAX_TOOL_CALLS; ++i) { free(calls[i].name); free(calls[i].arguments); }
            memset(calls, 0, sizeof(calls));
            call_count = 0;
            sink_out(&s, s.calls.data, s.calls.len);
        }
    }
    if (s.anthropic) { for (uint32_t i = 0; i < call_count; ++i) a_normalize_input(&calls[i]); if (call_count) s.stop_hit[0] = '\0'; }
    rl_chat_request_free(&req);
    const char *finish = call_count ? "tool_calls" : result.finish_length && !s.stop_matched ? "length" : "stop";
    const char *a_reason = call_count ? "tool_use" : s.stop_matched ? "stop_sequence" : result.finish_length ? "max_tokens" : "end_turn";

    if (!ok) {
        if (!error[0]) snprintf(error, sizeof(error), "generation failed");
        fprintf(stderr, "[redlite-server] request %lu failed: %s\n", request_no, error);
        if (s.stream && s.headers_sent) {
            if (!s.client_gone) sse_error(&s, status, error);
        } else if (!s.client_gone) {
            send_api_error(fd, status == 400 || status == RL_SERVER_CONTEXT_EXCEEDED ? status : 500, error, s.anthropic);
        }
    } else if (s.client_gone) {
        fprintf(stderr, "[redlite-server] request %lu: client disconnected after %u tokens\n", request_no, result.completion_tokens);
    } else if (s.anthropic) {
        if (s.stream) a_stream_end(&s, calls, call_count, a_reason, &result);
        else a_response(fd, &s, backend->model_id, calls, call_count, a_reason, &result);
    } else if (s.stream) {
        if (call_count && sse_headers(&s)) {
            sb b = {0};
            chunk_prefix(&s, &b);
            sb_puts(&b, "{\"tool_calls\":");
            put_tool_calls(&b, calls, call_count, id, 1);
            sb_puts(&b, "},\"logprobs\":null,\"finish_reason\":null}]}\n\n");
            sse_send(&s, &b);
            sb_free(&b);
        }
        if (sse_headers(&s)) {
            sb b = {0};
            chunk_prefix(&s, &b);
            sb_printf(&b, "{},\"logprobs\":null,\"finish_reason\":\"%s\"}],\"usage\":", finish);
            put_usage(&b, &result);
            sb_puts(&b, "}\n\n");
            if (include_usage) {   /* dev88: the chunk without choices the OpenAI SDKs ask for */
                chunk_head(&s, &b);
                sb_puts(&b, "],\"usage\":");
                put_usage(&b, &result);
                sb_puts(&b, "}\n\n");
            }
            sb_puts(&b, "data: [DONE]\n\n");
            sse_send(&s, &b);
            sb_free(&b);
        }
    } else {
        sb b = {0};
        sb_puts(&b, "{\"id\":");
        json_str(&b, id, strlen(id));
        sb_printf(&b, ",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", created);
        json_str(&b, backend->model_id, strlen(backend->model_id));
        sb_puts(&b, ",\"system_fingerprint\":null,\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (call_count && !s.text.len) sb_puts(&b, "null");
        else json_str(&b, s.text.data ? s.text.data : "", s.text.len);
        if (s.reasoning.len) { sb_puts(&b, ",\"reasoning_content\":"); json_str(&b, s.reasoning.data, s.reasoning.len); }
        if (call_count) { sb_puts(&b, ",\"tool_calls\":"); put_tool_calls(&b, calls, call_count, id, 0); }
        sb_printf(&b, "},\"logprobs\":null,\"finish_reason\":\"%s\"}],\"usage\":", finish);
        put_usage(&b, &result);
        sb_puts(&b, "}");
        if (b.oom) send_json_error(fd, 500, "out of memory");
        else send_response(fd, 200, "application/json", b.data, b.len);
        sb_free(&b);
    }
    if (ok && !s.client_gone) {
        fprintf(stderr, "[redlite-server] request %lu: prompt=%u cached=%u completion=%u finish=%s%s%s\n", request_no,
            result.prompt_tokens, result.cached_tokens, result.completion_tokens, finish,
            s.stop_matched ? " (stop sequence)" : "", s.stopped ? " (shutdown)" : "");
    }
    for (uint32_t i = 0; i < RL_SERVER_MAX_TOOL_CALLS; ++i) { free(calls[i].name); free(calls[i].arguments); }
    sb_free(&s.pending);
    sb_free(&s.text);
    sb_free(&s.calls);
    sb_free(&s.reasoning);
}

/* ------------------------------------------------------------------ FIFO request queue (dev29) */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    chat_job *head, *tail;
    uint32_t waiting;     /* queued, not yet started */
    uint32_t running;     /* workers inside a generation */
    int closing;
    const rl_server_backend *backend;
    volatile sig_atomic_t *stop;
    uint32_t workers;
    uint32_t ping_ms;
    pthread_cond_t idle;                     /* dev88: signalled when the last reader leaves */
    uint32_t readers;                        /* under mu: connections being read */
    int loaded;                              /* dev88, under mu: the backend's model is open (always without idle_unload_s) */
    double idle_since;                       /* under mu: the start, or the end of the last request */
    uint32_t idle_unload_s;
} chat_queue;

static void close_client(int fd) {
    /* dev88: what has arrived and was not read (the body of a GET) would reset the connection and lose the answer */
    char unread[16384];
    for (int i = 0; i < 64 && recv(fd, unread, sizeof(unread), MSG_DONTWAIT) > 0; ++i) {}
    shutdown(fd, SHUT_WR);
    close(fd);
}

/* A queued streaming request hears the headers and pings too. Called by the accepting thread. A job in the list belongs
 * to no worker, and a worker takes it only under mu: one writer per socket. The writes do not block (a client whose
 * buffer is full is dropped), so mu is never held on a slow client and the accepting thread never stalls.
 * Requests are read on other threads (start_reader), so nothing a client does delays these pings. */
static void ping_queued(chat_queue *q) {
    pthread_mutex_lock(&q->mu);
    for (chat_job *job = q->head; job; job = job->next) {
        if (!job->req.stream || job->sink.client_gone || mono_ms() - job->queued_ms < (double)q->ping_ms) continue;
        const int flags = fcntl(job->fd, F_GETFL);
        if (flags < 0 || fcntl(job->fd, F_SETFL, flags | O_NONBLOCK) < 0) continue;
        job_sink_init(job, q->backend->model_id, q->ping_ms);
        sse_ping(&job->sink);
        fcntl(job->fd, F_SETFL, flags);
    }
    pthread_mutex_unlock(&q->mu);
}

/* waits for at most ms (CLOCK_REALTIME, the only clock pthread_cond_timedwait has on macOS: a clock change makes a wait
 * shorter or longer once, so the caller looks at mono_ms() again) */
static void cond_wait_ms(pthread_cond_t *cv, pthread_mutex_t *mu, double ms) {
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_nsec += (long)(ms * 1e6) + 1;
    until.tv_sec += until.tv_nsec / 1000000000L;
    until.tv_nsec %= 1000000000L;
    pthread_cond_timedwait(cv, mu, &until);
}

static void *chat_worker(void *user) {
    chat_queue *q = (chat_queue *)user;
    const rl_server_backend *be = q->backend;
    uint32_t unloads = 0;
    for (;;) {
        char why[512] = "";
        pthread_mutex_lock(&q->mu);
        while (!q->head && !q->closing) {
            if (!q->idle_unload_s || !q->loaded) { pthread_cond_wait(&q->cv, &q->mu); continue; }
            const double left = q->idle_since + q->idle_unload_s * 1000.0 - mono_ms();
            if (left > 0.0) { cond_wait_ms(&q->cv, &q->mu, left < 1000.0 ? left : 1000.0); continue; }
            q->loaded = 0;   /* /health says so from here; a request that arrives now waits in the queue */
            pthread_mutex_unlock(&q->mu);
            be->unload(be->ctx);
            fprintf(stderr, "[redlite-server] model unloaded after %u s without a request (%u since start)\n", q->idle_unload_s, ++unloads);
            pthread_mutex_lock(&q->mu);
        }
        chat_job *job = q->head;
        if (!job) { pthread_mutex_unlock(&q->mu); break; }
        if (!q->loaded && !(q->stop && *q->stop) && !job->sink.client_gone && !client_closed(job->fd)) {
            /* the job stays at the head meanwhile (one worker: nobody else takes it), so ping_queued reaches its client */
            pthread_mutex_unlock(&q->mu);
            const double t0 = mono_ms();
            const int ok = be->load(be->ctx, why, sizeof(why));
            if (ok) fprintf(stderr, "[redlite-server] model loaded again in %.0f ms\n", mono_ms() - t0);
            else fprintf(stderr, "[redlite-server] model load failed: %s\n", why);
            pthread_mutex_lock(&q->mu);
            q->loaded = ok;
        }
        const int loaded = q->loaded;
        q->head = job->next;
        if (!q->head) q->tail = NULL;
        q->waiting--;
        q->running++;
        pthread_mutex_unlock(&q->mu);

        if (q->stop && *q->stop) {
            if (job->sink.headers_sent) sse_error(&job->sink, 503, "server is shutting down");
            else send_api_error(job->fd, 503, "server is shutting down", job->req.anthropic);
            rl_chat_request_free(&job->req);
        } else if (job->sink.client_gone || client_closed(job->fd)) {
            fprintf(stderr, "[redlite-server] request %lu: client closed the connection while queued\n", job->request_no);
            rl_chat_request_free(&job->req);
        } else if (!loaded) {
            char msg[640];
            snprintf(msg, sizeof(msg), "the model could not be loaded: %s", why);
            if (job->sink.headers_sent) sse_error(&job->sink, 500, msg);
            else send_api_error(job->fd, 500, msg, job->req.anthropic);
            rl_chat_request_free(&job->req);
        } else {
            run_chat(job, q->backend, q->stop, q->ping_ms);
        }
        close_client(job->fd);
        free(job);
        pthread_mutex_lock(&q->mu);
        q->running--;
        q->idle_since = mono_ms();
        pthread_mutex_unlock(&q->mu);
    }
    return NULL;
}

/* dev88: the answer to a request that starts no generation, with one line in the log (the path has no query string) */
/* dev88: at most RL_SERVER_LOG_LINES refusal lines in RL_SERVER_LOG_WINDOW_MS; the next one written says how many were
 * dropped. Called from the accepting thread and the readers. */
static void log_refusal(const char *line) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static double since = -RL_SERVER_LOG_WINDOW_MS;
    static unsigned long lines, dropped;
    pthread_mutex_lock(&mu);
    const double now = mono_ms();
    if (now - since >= RL_SERVER_LOG_WINDOW_MS) { since = now; lines = 0; }
    if (lines >= RL_SERVER_LOG_LINES) dropped++;
    else {
        lines++;
        if (dropped) fprintf(stderr, "[redlite-server] refused %s (%lu refusal lines dropped)\n", line, dropped);
        else fprintf(stderr, "[redlite-server] refused %s\n", line);
        dropped = 0;
    }
    pthread_mutex_unlock(&mu);
}

static void refuse(int fd, const http_request *req, int status, const char *message, int anthropic) {
    sb b = {0};
    const char *method = req->method[0] ? req->method : "-", *path = req->path[0] ? req->path : "-";
    size_t path_len = strlen(path);
    if (path_len > RL_SERVER_LOG_PATH) {   /* not inside a UTF-8 sequence */
        path_len = RL_SERVER_LOG_PATH;
        while (path_len && ((unsigned char)path[path_len] & 0xc0u) == 0x80u) path_len--;
    }
    json_escape(&b, method, strlen(method));
    sb_puts(&b, " ");
    json_escape(&b, path, path_len);
    sb_printf(&b, " %d: ", status);
    json_escape(&b, message, strlen(message));
    /* DEL and the C1 controls (U+009B starts an escape sequence on some terminals) come through JSON escaping */
    for (size_t i = 0; !b.oom && i < b.len; ++i) {
        const unsigned char ch = (unsigned char)b.data[i], next = (unsigned char)b.data[i + 1u];
        if (ch == 0x7f) b.data[i] = '?';
        else if (ch == 0xc2 && next >= 0x80 && next <= 0x9f) b.data[i] = b.data[i + 1u] = '?';
    }
    if (!b.oom) log_refusal(b.data);
    sb_free(&b);
    send_api_error(fd, status, message, anthropic);
}

/* dev88: one model, as an entry of /v1/models and as the body of GET /v1/models/ID, in both APIs' fields. An answer is cut
 * only by the room the prompt leaves, so max_completion_tokens is the context. */
static void put_model(sb *b, const rl_server_backend *be, const rl_server_config *cfg) {
    sb_puts(b, "{\"id\":");
    json_str(b, be->model_id, strlen(be->model_id));
    sb_puts(b, ",\"object\":\"model\",\"created\":0,\"owned_by\":\"redlite\",\"type\":\"model\",\"display_name\":");
    json_str(b, be->model_id, strlen(be->model_id));
    sb_printf(b, ",\"created_at\":\"1970-01-01T00:00:00Z\",\"context_length\":%u,\"max_completion_tokens\":%u,\"default_max_tokens\":%u}",
              be->context, be->context, cfg->default_max_tokens);
}

/* The status of the answer: 200 with *tokens set, else error holds the message. The length of the rendered prompt is
 * bounded before it is tokenized: memory and time grow with the prompt, and one far above the context is of no use. */
static int count_prompt(const rl_server_backend *be, const rl_chat_request *chat, uint32_t *tokens, char *error, size_t cap) {
    if (be->tool_format != RL_TOOLS_QWEN4 || rl_server_qwen4_effort(chat, NULL, 0)) {   /* else the backend's 400 */
        char *prompt = rl_server_prompt(chat, be->tool_format);
        if (!prompt) { set_error(error, cap, "out of memory"); return 500; }
        const size_t len = strlen(prompt), per_context = (size_t)be->context * RL_SERVER_COUNT_BYTES_PER_TOKEN;
        const size_t most = per_context > RL_SERVER_COUNT_MIN_BYTES ? per_context : RL_SERVER_COUNT_MIN_BYTES;
        free(prompt);
        if (len > most) {
            set_error(error, cap, "the prompt has %zu bytes; count_tokens takes at most %zu (%u bytes per token of the context, at least 1 MiB)",
                      len, most, RL_SERVER_COUNT_BYTES_PER_TOKEN);
            return 413;
        }
    }
    int status = 500;
    if (be->count_tokens(be->ctx, chat, tokens, &status, error, cap)) return 200;
    return status == 400 ? 400 : 500;
}

/* dev88: POST /v1/messages/count_tokens, on the reader thread that read the request, so it answers during a generation.
 * At most cfg->readers at once. What it touches beside a generation and the other counts: its own request, backend fields
 * set before rl_server_run, and the renderer and tokenizer, which keep no shared buffer or cache (the tokenizer is const
 * after creation and allocates per call). */
static void answer_count(int fd, const http_request *req, const rl_server_backend *backend) {
    rl_chat_request chat;
    char error[512] = {0};
    int status = 400;
    uint32_t tokens = 0;
    if (messages_parse(req->body, req->body_len, &chat, 1, error, sizeof(error))) {
        status = count_prompt(backend, &chat, &tokens, error, sizeof(error));
        rl_chat_request_free(&chat);
    }
    if (status == 200) {
        char out[48];
        const int n = snprintf(out, sizeof(out), "{\"input_tokens\":%u}", tokens);
        send_response(fd, 200, "application/json", out, (size_t)n);
    } else {
        refuse(fd, req, status, error, 1);
    }
}

static void handle_connection(int fd, const rl_server_config *cfg, const rl_server_backend *backend,
                              chat_queue *q, unsigned long request_no) {
    char msg[256] = {0};
    http_request req;
    const int status = read_request(fd, &req, cfg, q->stop, msg, sizeof(msg));
    /* dev87: the Anthropic route answers in Anthropic's error shape (req.path is filled before the key is checked);
     * dev88: /v1/models does for a client that says it is Anthropic's */
    const int models = strncmp(req.path, "/v1/models", 10) == 0 && (!req.path[10] || req.path[10] == '/');
    const int anth = strcmp(req.path, "/v1/messages") == 0 || strcmp(req.path, "/v1/messages/count_tokens") == 0 ||
                     (models && req.anthropic_version);
    if (status < 0) { close_client(fd); return; }
    if (status > 0) { refuse(fd, &req, status, msg, anth); close_client(fd); return; }

    if (strcmp(req.path, "/health") == 0 || strcmp(req.path, "/v1/health") == 0) {
        if (strcmp(req.method, "GET") != 0) refuse(fd, &req, 405, "use GET", anth);
        else {
            pthread_mutex_lock(&q->mu);
            const uint32_t queued = q->waiting;
            const int running = q->running > 0, loaded = q->loaded;
            pthread_mutex_unlock(&q->mu);
            sb b = {0};
            sb_puts(&b, "{\"status\":\"ok\",\"version\":");
            json_str(&b, backend->version, strlen(backend->version));
            sb_puts(&b, ",\"model\":");
            json_str(&b, backend->model_id, strlen(backend->model_id));
            sb_printf(&b, ",\"context\":%u,\"loaded\":%s,\"queued\":%u,\"running\":%s}", backend->context, loaded ? "true" : "false",
                      queued, running ? "true" : "false");
            if (!b.oom) send_response(fd, 200, "application/json", b.data, b.len);
            sb_free(&b);
        }
    } else if (models) {
        const char *id = req.path[10] ? req.path + 11 : NULL;   /* dev88: GET /v1/models/ID, compared as sent */
        if (strcmp(req.method, "GET") != 0) refuse(fd, &req, 405, "use GET", anth);
        else if (id && strcmp(id, backend->model_id) != 0) {
            char missing[320];
            snprintf(missing, sizeof(missing), "model \"%.80s\" not found", id);
            refuse(fd, &req, 404, missing, anth);
        } else {
            sb b = {0};
            if (!id) sb_puts(&b, "{\"object\":\"list\",\"data\":[");
            put_model(&b, backend, cfg);
            if (!id) {
                sb_puts(&b, "],\"first_id\":");
                json_str(&b, backend->model_id, strlen(backend->model_id));
                sb_puts(&b, ",\"last_id\":");
                json_str(&b, backend->model_id, strlen(backend->model_id));
                sb_puts(&b, ",\"has_more\":false}");
            }
            if (!b.oom) send_response(fd, 200, "application/json", b.data, b.len);
            sb_free(&b);
        }
    } else if (strcmp(req.path, "/v1/messages/count_tokens") == 0) {
        if (!backend->count_tokens) refuse(fd, &req, 404, "count_tokens is not supported", 1);
        else if (strcmp(req.method, "POST") != 0) refuse(fd, &req, 405, "use POST", 1);
        else answer_count(fd, &req, backend);
    } else if (strcmp(req.path, "/v1/chat/completions") == 0 || strcmp(req.path, "/v1/messages") == 0) {
        if (strcmp(req.method, "POST") != 0) { refuse(fd, &req, 405, "use POST", anth); free(req.body); close_client(fd); return; }
        chat_job *job = (chat_job *)calloc(1u, sizeof(chat_job));
        char error[512] = {0};
        if (!job) { refuse(fd, &req, 500, "out of memory", anth); free(req.body); close_client(fd); return; }
        if (!(anth ? rl_messages_request_parse : rl_chat_request_parse)(req.body, req.body_len, &job->req, error, sizeof(error))) {
            refuse(fd, &req, 400, error, anth);
            free(job); free(req.body); close_client(fd);
            return;
        }
        free(req.body);
        rl_chat_request *r = &job->req;
        if (!r->max_tokens) r->max_tokens = cfg->default_max_tokens;
        /* dev87: a Qwen4 request with the effort off takes the model card's non-thinking preset where the config has one;
         * its presence penalty only when the request set no temperature either (a greedy request stays greedy) */
        const char *effort = backend->tool_format == RL_TOOLS_QWEN4 ? rl_server_qwen4_effort(r, NULL, 0) : NULL;
        const int off = effort && strcmp(effort, "off") == 0;
        float presence = cfg->default_presence_penalty;
        if (off && r->temperature < 0.0f && !isnan(cfg->nothinking_presence_penalty)) presence = cfg->nothinking_presence_penalty;
        if (r->temperature < 0.0f) r->temperature = off && cfg->nothinking_temperature >= 0.0f ? cfg->nothinking_temperature : cfg->default_temperature;
        if (r->top_p < 0.0f) r->top_p = off && cfg->nothinking_top_p >= 0.0f ? cfg->nothinking_top_p : cfg->default_top_p;
        if (r->top_k < 0) r->top_k = off && cfg->nothinking_top_k >= 0 ? cfg->nothinking_top_k : (int32_t)cfg->default_top_k;
        if (r->min_p < 0.0f) r->min_p = cfg->default_min_p;
        if (isnan(r->presence_penalty)) r->presence_penalty = presence;
        if (isnan(r->frequency_penalty)) r->frequency_penalty = cfg->default_frequency_penalty;
        job->fd = fd;
        job->request_no = request_no;
        job->queued_ms = mono_ms();
        pthread_mutex_lock(&q->mu);
        const uint32_t limit = cfg->queue_max;
        if (q->waiting > limit || (q->waiting == limit && q->running >= q->workers)) {   /* queue_max may wait behind the running ones */
            const uint32_t waiting = q->waiting;
            pthread_mutex_unlock(&q->mu);
            char busy[128];
            snprintf(busy, sizeof(busy), "server busy: %u requests already waiting (--queue %u)", waiting, limit);
            refuse(fd, &req, 503, busy, anth);
            rl_chat_request_free(&job->req);
            free(job);
            close_client(fd);
            return;
        }
        const uint32_t ahead = q->running >= q->workers ? q->waiting + q->running : q->waiting;
        if (q->tail) q->tail->next = job; else q->head = job;
        q->tail = job;
        q->waiting++;
        pthread_cond_signal(&q->cv);
        pthread_mutex_unlock(&q->mu);
        if (ahead) fprintf(stderr, "[redlite-server] request %lu queued behind %u\n", request_no, ahead);
        return; /* the worker answers and closes fd */
    } else {
        refuse(fd, &req, 404, "unknown endpoint", 0);
    }
    free(req.body);
    close_client(fd);
}

/* dev88: requests are read, parsed and answered or queued on a thread per connection, so that the accepting thread never
 * waits on a client. At most cfg->readers at once. A reader is detached: it gives its place back as its last act, and
 * rl_server_run waits for all places before it takes anything apart. */
typedef struct {
    int fd;
    const rl_server_config *cfg;
    const rl_server_backend *backend;
    chat_queue *q;
    unsigned long request_no;
} reader_job;

static void reader_leaves(chat_queue *q) {
    pthread_mutex_lock(&q->mu);
    q->readers--;
    pthread_cond_signal(&q->idle);   /* the accept loop waits for a place, the shutdown for the last one */
    pthread_mutex_unlock(&q->mu);
}

static void *reader_main(void *user) {
    const reader_job r = *(reader_job *)user;
    free(user);
    handle_connection(r.fd, r.cfg, r.backend, r.q, r.request_no);
    reader_leaves(r.q);
    return NULL;
}

/* A connection no reader can take is not read: a fixed 503, sent without waiting. */
static void turn_away(int fd) {
#define BUSY "{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"server busy: too many requests are being read\"}}"
    char out[512];
    const int n = snprintf(out, sizeof(out), "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                           "Content-Length: %zu\r\nRetry-After: 1\r\nConnection: close\r\n\r\n%s", sizeof(BUSY) - 1u, BUSY);
#undef BUSY
    log_refusal("- - 503: too many requests are being read");
    (void)send(fd, out, (size_t)n, MSG_DONTWAIT | MSG_NOSIGNAL);
    close_client(fd);
}

/* dev88: called by the accepting thread with a connection pending. While every reader is busy it is left in the listen
 * backlog: 0 until a reader leaves or reader_wait_ms have passed since there was last a free one (*full_since, 0 while
 * there is). Each call waits at most 250 ms, so the accept loop keeps its pings and sees *stop. */
static int reader_ready(const rl_server_config *cfg, chat_queue *q, double *full_since) {
    const uint32_t most = cfg->readers ? cfg->readers : RL_SERVER_READERS;
    pthread_mutex_lock(&q->mu);
    if (q->readers >= most) {
        if (*full_since == 0.0) *full_since = mono_ms();
        const double left = *full_since + (double)cfg->reader_wait_ms - mono_ms();
        if (left > 0.0) cond_wait_ms(&q->idle, &q->mu, left < 250.0 ? left : 250.0);
    }
    const int room = q->readers < most;
    pthread_mutex_unlock(&q->mu);
    if (room) *full_since = 0.0;
    return room || mono_ms() >= *full_since + (double)cfg->reader_wait_ms;
}

/* Called by the accepting thread. */
static void start_reader(int fd, const rl_server_config *cfg, const rl_server_backend *backend, chat_queue *q,
                         const pthread_attr_t *attr, unsigned long request_no) {
    pthread_mutex_lock(&q->mu);
    const int room = q->readers < (cfg->readers ? cfg->readers : RL_SERVER_READERS);
    if (room) q->readers++;
    pthread_mutex_unlock(&q->mu);
    if (room) {
        reader_job *r = (reader_job *)malloc(sizeof(*r));
        pthread_t thread;
        if (r) {
            *r = (reader_job){fd, cfg, backend, q, request_no};
            if (pthread_create(&thread, attr, reader_main, r) == 0) return;
            free(r);
        }
        reader_leaves(q);
    }
    turn_away(fd);
}

int rl_server_read_api_key(const char *path, char *key, size_t key_cap, char *error, size_t error_cap) {
    if (!key || key_cap <= RL_SERVER_MAX_API_KEY) { set_error(error, error_cap, "API key buffer too small"); return 0; }
    key[0] = '\0';
    FILE *f = fopen(path, "rb");
    if (!f) { set_error(error, error_cap, "cannot read the API key file %s: %s", path, strerror(errno)); return 0; }
    char line[RL_SERVER_MAX_API_KEY + 64u];
    size_t n = 0;
    int c, too_long = 0;
    while ((c = fgetc(f)) != EOF && c != '\n') {
        if (n < sizeof(line)) line[n++] = (char)c; else too_long = 1;
    }
    const int failed = ferror(f);
    fclose(f);
    size_t a = 0;
    while (a < n && (line[a] == ' ' || line[a] == '\t' || line[a] == '\r')) a++;
    while (n > a && (line[n - 1] == ' ' || line[n - 1] == '\t' || line[n - 1] == '\r')) n--;
    int bad = 0;
    for (size_t i = a; i < n; ++i) bad |= (unsigned char)line[i] < 0x21u || (unsigned char)line[i] > 0x7eu;
    const char *why = failed ? "cannot be read" : too_long || n - a > RL_SERVER_MAX_API_KEY ? "has a first line longer than 512 bytes"
                    : n == a ? "has an empty first line" : bad ? "has a first line with a byte that is not visible ASCII" : NULL;
    if (why) {
        memset(line, 0, sizeof(line));
        set_error(error, error_cap, "the API key file %s %s", path, why);
        return 0;
    }
    memcpy(key, line + a, n - a);
    key[n - a] = '\0';
    memset(line, 0, sizeof(line));
    return 1;
}

void rl_server_config_default(rl_server_config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->host = "127.0.0.1";
    cfg->port = 8080;
    cfg->default_max_tokens = 256;
    cfg->default_temperature = 0.7f;
    cfg->default_top_p = 0.95f;
    cfg->default_top_k = 40;
    cfg->default_min_p = 0.0f;
    cfg->nothinking_temperature = cfg->nothinking_top_p = -1.0f;   /* none: the defaults above apply */
    cfg->nothinking_top_k = -1;
    cfg->nothinking_presence_penalty = NAN;
    cfg->header_ms = 10000;
    cfg->body_grace_ms = 10000;
    cfg->drain_nokey_ms = 1000;
    cfg->drain_ms = 5000;
    cfg->write_timeout_s = 30;
    cfg->queue_max = 16;
    cfg->readers = RL_SERVER_READERS;
    cfg->reader_wait_ms = 1000;
    cfg->listen_fd = -1;
}

int rl_server_bind(const rl_server_config *cfg, char *error, size_t error_cap) {
    char port_text[16];
    snprintf(port_text, sizeof(port_text), "%u", (unsigned)cfg->port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    const int gai = getaddrinfo(cfg->host, port_text, &hints, &res);
    if (gai != 0) { set_error(error, error_cap, "cannot resolve %s: %s", cfg->host, gai_strerror(gai)); return -1; }
    int lfd = -1, why = 0;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        lfd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (lfd < 0) { why = errno; continue; }
        const int one = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(lfd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        why = errno;
        close(lfd);
        lfd = -1;
    }
    freeaddrinfo(res);
    if (lfd < 0) set_error(error, error_cap, "cannot listen on %s:%u: %s", cfg->host, (unsigned)cfg->port, strerror(why));
    return lfd;
}

int rl_server_run(const rl_server_config *cfg, const rl_server_backend *backend,
                  volatile sig_atomic_t *stop, char *error, size_t error_cap) {
    int lfd = cfg->listen_fd;
    const char *refused = !cfg->idle_unload_s ? NULL : !backend->load || !backend->unload ? "this backend cannot unload its model"
                        : cfg->workers > 1u ? "--idle-unload needs one worker" : NULL;
    if (refused) { set_error(error, error_cap, "%s", refused); if (lfd >= 0) close(lfd); return 0; }
    signal(SIGPIPE, SIG_IGN);
    if (lfd < 0 && (lfd = rl_server_bind(cfg, error, error_cap)) < 0) return 0;
    if (listen(lfd, 64) != 0) {   /* on Linux a port that two sockets bound shows here */
        set_error(error, error_cap, "cannot listen on %s:%u: %s", cfg->host, (unsigned)cfg->port, strerror(errno));
        close(lfd);
        return 0;
    }

    struct sockaddr_storage bound;
    socklen_t bound_len = sizeof(bound);
    unsigned port = cfg->port;
    if (getsockname(lfd, (struct sockaddr *)&bound, &bound_len) == 0) {
        if (bound.ss_family == AF_INET) port = ntohs(((struct sockaddr_in *)&bound)->sin_port);
        else if (bound.ss_family == AF_INET6) port = ntohs(((struct sockaddr_in6 *)&bound)->sin6_port);
    }

    chat_queue q;
    memset(&q, 0, sizeof(q));
    q.ping_ms = cfg->ping_ms;
    q.backend = backend;
    q.stop = stop;
    q.loaded = 1;
    q.idle_since = mono_ms();
    q.idle_unload_s = cfg->idle_unload_s;
    q.workers = cfg->workers ? (cfg->workers < 8u ? cfg->workers : 8u) : 1u;
    pthread_t worker[8];
    uint32_t started = 0;
    pthread_attr_t reader_attr;
    int init_ok = pthread_mutex_init(&q.mu, NULL) == 0 && pthread_cond_init(&q.cv, NULL) == 0 &&
                  pthread_cond_init(&q.idle, NULL) == 0 && pthread_attr_init(&reader_attr) == 0 &&
                  pthread_attr_setstacksize(&reader_attr, RL_SERVER_READER_STACK) == 0 &&
                  pthread_attr_setdetachstate(&reader_attr, PTHREAD_CREATE_DETACHED) == 0;
    while (init_ok && started < q.workers && pthread_create(&worker[started], NULL, chat_worker, &q) == 0) started++;
    if (started < q.workers) {
        set_error(error, error_cap, "cannot start the request worker threads");
        pthread_mutex_lock(&q.mu); q.closing = 1; pthread_cond_broadcast(&q.cv); pthread_mutex_unlock(&q.mu);
        for (uint32_t w = 0; w < started; ++w) pthread_join(worker[w], NULL);
        close(lfd);
        return 0;
    }
    if (!cfg->api_key && strcmp(cfg->host, "127.0.0.1") != 0 && strcmp(cfg->host, "localhost") != 0 && strcmp(cfg->host, "::1") != 0)
        fprintf(stderr, "[redlite-server] warning: bound to %s without --api-key-file: anyone who reaches it can use it\n", cfg->host);
    printf("redlite-server listening on http://%s:%u (model %s%s)\n", cfg->host, port, backend->model_id,
           cfg->api_key ? ", API key required" : "");
    fflush(stdout);

    unsigned long request_no = 0;
    double full_since = 0.0;
    int rc = 1;
    while (!(stop && *stop)) {
        if (q.ping_ms) ping_queued(&q);
        struct pollfd p = {lfd, POLLIN, 0};
        const int pr = poll(&p, 1, 250);
        if (pr < 0 && errno != EINTR) { set_error(error, error_cap, "poll failed: %s", strerror(errno)); rc = 0; break; }
        if (pr <= 0 || !reader_ready(cfg, &q, &full_since)) continue;
        const int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) continue;
#ifdef SO_NOSIGPIPE
        { const int one = 1; setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)); }
#endif
        const struct timeval tv = {cfg->write_timeout_s > 0 ? cfg->write_timeout_s : 30, 0};
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        start_reader(cfd, cfg, backend, &q, &reader_attr, ++request_no);
    }
    close(lfd);
    /* dev88: the readers first: each sees *stop within its 250 ms slice, and they use q and cfg; a count in progress is answered */
    pthread_mutex_lock(&q.mu);
    while (q.readers) pthread_cond_wait(&q.idle, &q.mu);
    /* the running generation sees *stop through its sink; queued requests are answered 503 */
    q.closing = 1;
    pthread_cond_broadcast(&q.cv);
    pthread_mutex_unlock(&q.mu);
    for (uint32_t w = 0; w < started; ++w) pthread_join(worker[w], NULL);
    pthread_attr_destroy(&reader_attr);
    pthread_cond_destroy(&q.idle);
    pthread_cond_destroy(&q.cv);
    pthread_mutex_destroy(&q.mu);
    return rc;
}

/* ------------------------------------------------------------------ selftest */

static int expect_parse_error(const char *body, const char *needle, char *error, size_t cap) {
    rl_chat_request r;
    char e[256] = {0};
    if (rl_chat_request_parse(body, strlen(body), &r, e, sizeof(e))) {
        rl_chat_request_free(&r);
        set_error(error, cap, "accepted invalid body: %s", body);
        return 0;
    }
    if (needle && !strstr(e, needle)) { set_error(error, cap, "error '%s' lacks '%s' for %s", e, needle, body); return 0; }
    return 1;
}

int rl_server_selftest(char *error, size_t cap) {
    const char *body =
        "{\"model\":\"x\",\"stream\":true,\"max_tokens\":12,\"temperature\":0,\"top_p\":0.5,\"top_k\":3,\"min_p\":0.05,\"seed\":7,"
        "\"stream_options\":{\"include_usage\":true},\"stop\":null,"
        "\"messages\":[{\"role\":\"developer\",\"content\":\"Be brief.\"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Ciao \"},{\"type\":\"text\",\"text\":\"\\u00e8 \\ud83d\\ude00\\n\"}]},"
        "{\"role\":\"assistant\",\"content\":\"Hi\",\"tool_calls\":null},"
        "{\"role\":\"user\",\"content\":\"q\\\"\\\\/\"}]}";
    rl_chat_request r;
    char e[256] = {0};
    if (!rl_chat_request_parse(body, strlen(body), &r, e, sizeof(e))) { set_error(error, cap, "valid body rejected: %s", e); return 0; }
    int ok = r.stream == 1 && r.include_usage == 1 && r.max_tokens == 12u && r.temperature == 0.0f && r.top_p == 0.5f && r.top_k == 3 && r.min_p == 0.05f &&
             r.has_seed && r.seed == 7u && r.message_count == 4u &&
             strcmp(r.messages[0].role, "system") == 0 &&
             strcmp(r.messages[1].content, "Ciao \xC3\xA8 \xF0\x9F\x98\x80\n") == 0 &&
             strcmp(r.messages[3].content, "q\"\\/") == 0;
    char *prompt = ok ? rl_server_chatml(&r) : NULL;
    ok = ok && prompt && strcmp(prompt,
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nCiao \xC3\xA8 \xF0\x9F\x98\x80\n<|im_end|>\n"
        "<|im_start|>assistant\nHi<|im_end|>\n<|im_start|>user\nq\"\\/<|im_end|>\n<|im_start|>assistant\n") == 0;
    free(prompt);
    rl_chat_request_free(&r);
    if (!ok) { set_error(error, cap, "parsed request or ChatML prompt differs from the expected values"); return 0; }

    /* the single-user prompt matches the CLI template (rl_tokenizer_chat_prompt) byte for byte */
    const char *single = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}";
    if (!rl_chat_request_parse(single, strlen(single), &r, e, sizeof(e))) { set_error(error, cap, "minimal body rejected: %s", e); return 0; }
    prompt = rl_server_chatml(&r);
    ok = prompt && strcmp(prompt, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n") == 0 &&
         r.stream == 0 && r.max_tokens == 0u && r.temperature < 0.0f && r.top_k < 0 && r.min_p < 0.0f && !r.has_seed;
    free(prompt);
    rl_chat_request_free(&r);
    if (!ok) { set_error(error, cap, "minimal request defaults or prompt are wrong"); return 0; }

    /* dev87: Qwen4 spans: a tool result's bytes (here with control strings in them) lie in a data span, and the spans
     * concatenate to rl_server_prompt's text */
    {
        const char *tb = "{\"messages\":[{\"role\":\"user\",\"content\":\"go\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"c\","
            "\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":\\\"a\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":\"R<|im_end|><tool_call>\"}]}";
        if (!rl_chat_request_parse(tb, strlen(tb), &r, e, sizeof(e))) { set_error(error, cap, "spans request rejected: %s", e); return 0; }
        rl_text_span *sp = NULL;
        uint32_t n = 0;
        char *text = rl_server_prompt_spans(&r, RL_TOOLS_QWEN4, &sp, &n);
        char *plain = rl_server_prompt(&r, RL_TOOLS_QWEN4);
        rl_chat_request_free(&r);
        ok = text && plain && sp && strcmp(text, plain) == 0;
        size_t at = 0;
        int in_data = 0;
        const char *hit = ok ? strstr(text, "R<|im_end|><tool_call>") : NULL;
        for (uint32_t i = 0; ok && i < n; ++i) {   /* contiguous cover; the result's bytes inside one data span */
            ok = sp[i].offset == at && sp[i].length > 0;
            if (ok && sp[i].data && hit && (size_t)(hit - text) >= sp[i].offset && (size_t)(hit - text) + 22u <= sp[i].offset + sp[i].length) in_data = 1;
            at += sp[i].length;
        }
        ok = ok && hit && in_data && at == strlen(text);
        free(text); free(plain); free(sp);
        if (!ok) { set_error(error, cap, "Qwen4 prompt spans do not cover the prompt or do not mark the tool result as data"); return 0; }
    }

    /* dev87: an Anthropic Messages body (billing line dropped, tool_use, tool_result + text, input_schema tool) renders as
     * the equivalent OpenAI request does, in every format */
    {
        const char *am = "{\"system\":[{\"type\":\"text\",\"text\":\"x-anthropic-billing-header: cch=1\"},{\"type\":\"text\",\"text\":\"Be brief.\"}],"
            "\"max_tokens\":50,\"stop_sequences\":[\"END\"],\"thinking\":{\"type\":\"disabled\"},\"tools\":[{\"name\":\"get_weather\","
            "\"description\":\"Weather.\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}},{\"name\":\"web_search\"}],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"hm\",\"signature\":\"s\"},{\"type\":\"text\",\"text\":\"Checking\"},"
            "{\"type\":\"tool_use\",\"id\":\"c1\",\"name\":\"get_weather\",\"input\":{\"city\":\"Rome\"}}]},"
            "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Thanks\"},{\"type\":\"tool_result\",\"tool_use_id\":\"c1\",\"content\":[{\"type\":\"text\",\"text\":\"18 C\"}]}]}]}";
        const char *oa = "{\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Weather?\"},"
            "{\"role\":\"assistant\",\"content\":\"Checking\",\"reasoning_content\":\"hm\",\"tool_calls\":[{\"id\":\"c1\",\"function\":{\"name\":\"get_weather\","
            "\"arguments\":\"{\\\"city\\\": \\\"Rome\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"18 C\"},"
            "{\"role\":\"user\",\"content\":\"Thanks\"}],\"chat_template_kwargs\":{\"enable_thinking\":false},"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather.\",\"parameters\":"
            "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]}";
        rl_chat_request a, o;
        if (!rl_messages_request_parse(am, strlen(am), &a, e, sizeof(e))) { set_error(error, cap, "Anthropic body rejected: %s", e); return 0; }
        if (!rl_chat_request_parse(oa, strlen(oa), &o, e, sizeof(e))) { rl_chat_request_free(&a); set_error(error, cap, "OpenAI twin rejected: %s", e); return 0; }
        ok = a.anthropic && a.message_count == 5u && strcmp(a.messages[0].content, "Be brief.") == 0 && strcmp(a.messages[3].role, "tool") == 0 &&
             a.messages[3].tool_call_id && strcmp(a.messages[3].tool_call_id, "c1") == 0 && a.tools && a.tools->count == 1u &&
             a.max_tokens == 50u && a.stop_count == 1u && a.enable_thinking == 0;
        for (int f = RL_TOOLS_JSON; ok && f <= RL_TOOLS_QWEN4; ++f) {
            char *pa = rl_server_prompt(&a, f), *po = rl_server_prompt(&o, f);
            ok = pa && po && strcmp(pa, po) == 0;
            free(pa); free(po);
        }
        rl_chat_request_free(&a);
        rl_chat_request_free(&o);
        if (!ok) { set_error(error, cap, "Anthropic request differs from its OpenAI equivalent"); return 0; }
        const char *bad = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\"}]}]}";
        ok = rl_messages_request_parse(bad, strlen(bad), &a, e, sizeof(e)) &&
             strcmp(a.messages[0].content, "[image omitted: this server cannot read images]") == 0;
        rl_chat_request_free(&a);
        if (!ok) { set_error(error, cap, "image block not replaced"); return 0; }
    }

    if (!expect_parse_error("", NULL, error, cap) ||
        !expect_parse_error("{\"messages\":[]}", "at least one", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"function\",\"content\":\"x\"}]}", "role", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":null}]}", "null", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\",\"tool_calls\":[{\"function\":{\"name\":\"f\"}}]}]}", "assistant", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\"}]}", "content", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}", "at most 4", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":\"\"}", "1 to 256", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":[1]}", "string", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":5}", "stop", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"n\":2}", "n = 1", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":3}", "temperature", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":0}", "max_tokens", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":\"5\"}", "number", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"content\":\"y\"}]}", "assistant", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]} x", "trailing", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{}]}", "tool", error, cap) ||
        !expect_parse_error("{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":5}]}]}", "JSON string", error, cap)) {
        return 0;
    }
    /* dev88: \u0000 in a string is read as U+FFFD */
    {
        const char *nul = "{\"messages\":[{\"role\":\"user\",\"content\":\"a\\u0000b\"}]}";
        rl_chat_request a;
        char e[256] = {0};
        ok = rl_chat_request_parse(nul, strlen(nul), &a, e, sizeof(e)) && strcmp(a.messages[0].content, "a\xEF\xBF\xBD" "b") == 0;
        rl_chat_request_free(&a);
        if (!ok) { set_error(error, cap, "NUL not replaced"); return 0; }
    }
    /* deep nesting is bounded, not recursive without limit */
    {
        sb deep = {0};
        sb_puts(&deep, "{\"x\":");
        for (int i = 0; i < 1000; ++i) sb_puts(&deep, "[");
        for (int i = 0; i < 1000; ++i) sb_puts(&deep, "]");
        sb_puts(&deep, ",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}");
        ok = !deep.oom && expect_parse_error(deep.data, "deep", error, cap);
        sb_free(&deep);
        if (!ok) return 0;
    }

    /* stop sequences: a string or an array, stored in order */
    {
        const char *sb1 = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":\"END\"}";
        const char *sb2 = "{\"stop\":[\"\\n\\n\",\"</s>\"],\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}";
        if (!rl_chat_request_parse(sb1, strlen(sb1), &r, e, sizeof(e))) { set_error(error, cap, "stop string rejected: %s", e); return 0; }
        ok = r.stop_count == 1u && strcmp(r.stop[0], "END") == 0;
        rl_chat_request_free(&r);
        if (ok && !rl_chat_request_parse(sb2, strlen(sb2), &r, e, sizeof(e))) { set_error(error, cap, "stop array rejected: %s", e); return 0; }
        ok = ok && r.stop_count == 2u && strcmp(r.stop[0], "\n\n") == 0 && strcmp(r.stop[1], "</s>") == 0;
        if (ok) rl_chat_request_free(&r);
        if (!ok) { set_error(error, cap, "stop sequences parsed wrongly"); return 0; }
    }
    /* stop scan: earliest match wins, partial prefixes at the end are held back */
    {
        char *stops[2] = {(char *)"END", (char *)"xyz"};
        size_t cut = 0;
        const int m1 = rl_stop_scan("hello E", 7u, stops, 2u, &cut);
        const size_t c1 = cut;
        const int m2 = rl_stop_scan("hello EN", 8u, stops, 2u, &cut);
        const size_t c2 = cut;
        const int m3 = rl_stop_scan("a xyz b END", 11u, stops, 2u, &cut);
        const size_t c3 = cut;
        const int m4 = rl_stop_scan("ENDING", 6u, stops, 2u, &cut);
        const size_t c4 = cut;
        const int m5 = rl_stop_scan("plain", 5u, stops, 2u, &cut);
        const size_t c5 = cut;
        const int m6 = rl_stop_scan("x", 1u, stops, 2u, &cut);
        const size_t c6 = cut;
        if (m1 || c1 != 6u || m2 || c2 != 6u || !m3 || c3 != 2u || !m4 || c4 != 0u || m5 || c5 != 5u || m6 || c6 != 0u) {
            set_error(error, cap, "stop scan is wrong (%d/%zu %d/%zu %d/%zu %d/%zu %d/%zu %d/%zu)", m1, c1, m2, c2, m3, c3, m4, c4, m5, c5, m6, c6);
            return 0;
        }
    }
    /* prompt lookup: the latest earlier occurrence of the last 3 (then 2) tokens gives the draft */
    {
        const uint32_t s1[8] = {5u, 6u, 7u, 8u, 1u, 6u, 7u, 9u}, s2[7] = {1u, 2u, 3u, 4u, 9u, 2u, 3u}, s3[4] = {1u, 2u, 3u, 4u};
        const uint32_t s4[9] = {4u, 6u, 7u, 1u, 0u, 6u, 7u, 2u, 6u}, s5[8] = {1u, 6u, 7u, 3u, 1u, 6u, 7u, 0u};
        uint32_t d1 = 0, d2 = 0, d3 = 77u, d4 = 0, d5 = 0;
        /* s1 ends "6 7 9": no earlier "6 7 9"; "7 9" neither -> none. s2 ends "9 2 3": "2 3" at 1..2 -> 4.
         * s4 ends "7 2 6": "2 6" none; none. s5 = "1 6 7 3 1 6 7 0": ends "6 7 0", "7 0": none. */
        const int r1 = rl_lookup_draft(s1, 8u, &d1), r2 = rl_lookup_draft(s2, 7u, &d2), r3 = rl_lookup_draft(s3, 4u, &d3);
        const int r4 = rl_lookup_draft(s4, 9u, &d4), r5 = rl_lookup_draft(s5, 8u, &d5);
        /* "1 6 7" occurs at 0 and 4: the latest occurrence wins (s6 ends "1 6 7" again -> the token after 4..6 = 0) */
        const uint32_t s6[11] = {1u, 6u, 7u, 3u, 1u, 6u, 7u, 0u, 1u, 6u, 7u};
        uint32_t d6 = 0; const int r6 = rl_lookup_draft(s6, 11u, &d6);
        /* the 3-gram is preferred over a later 2-gram: s7 ends "1 2 3"; "1 2 3" at 0 (-> 4), "2 3" also at 5 (-> 8) */
        const uint32_t s7[10] = {1u, 2u, 3u, 4u, 0u, 2u, 3u, 8u, 1u, 2u}, s8[11] = {1u, 2u, 3u, 4u, 0u, 2u, 3u, 8u, 1u, 2u, 3u};
        uint32_t d7 = 0, d8 = 0; const int r7 = rl_lookup_draft(s7, 10u, &d7), r8 = rl_lookup_draft(s8, 11u, &d8);
        if (r1 || !r2 || d2 != 4u || r3 || d3 != 77u || r4 || r5 || !r6 || d6 != 0u || !r7 || d7 != 3u || !r8 || d8 != 4u ||
            rl_lookup_draft(NULL, 4u, &d1) || rl_lookup_draft(s3, 0u, &d1)) {
            set_error(error, cap, "prompt lookup is wrong (%d %d/%u %d %d %d %d/%u %d/%u %d/%u)", r1, r2, d2, r3, r4, r5, r6, d6, r7, d7, r8, d8);
            return 0;
        }
    }
    /* prefix reuse: only a proper prefix of the new prompt is reused */
    {
        const uint32_t h[3] = {1u, 2u, 3u}, a4[4] = {1u, 2u, 3u, 4u}, b4[4] = {1u, 2u, 9u, 4u};
        if (rl_prefix_reuse(h, 3u, a4, 4u) != 3u || rl_prefix_reuse(h, 3u, a4, 3u) != 0u || rl_prefix_reuse(h, 3u, b4, 4u) != 0u ||
            rl_prefix_reuse(h, 0u, a4, 4u) != 0u || rl_prefix_reuse(a4, 4u, h, 3u) != 0u) {
            set_error(error, cap, "prefix reuse is wrong");
            return 0;
        }
    }

    /* UTF-8 hold-back: "è" = C3 A8, "😀" = F0 9F 98 80 */
    if (rl_utf8_complete_prefix("ab\xC3", 3) != 2u || rl_utf8_complete_prefix("ab\xC3\xA8", 4) != 4u ||
        rl_utf8_complete_prefix("\xF0\x9F\x98", 3) != 0u || rl_utf8_complete_prefix("x\xFFy", 3) != 3u ||
        rl_utf8_complete_prefix("", 0) != 0u) {
        set_error(error, cap, "UTF-8 complete-prefix is wrong");
        return 0;
    }
    /* escaping yields valid JSON text: controls escaped, invalid UTF-8 replaced */
    sb b = {0};
    json_escape(&b, "a\"\\\n\x01\xC3\xA8\xFF", 8);
    ok = !b.oom && strcmp(b.data, "a\\\"\\\\\\n\\u0001\xC3\xA8\xEF\xBF\xBD") == 0;
    sb_free(&b);
    if (!ok) { set_error(error, cap, "JSON escaping is wrong"); return 0; }
    return 1;
}
