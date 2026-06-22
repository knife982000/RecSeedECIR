/* Minimal recursive-descent JSON parser -- enough to read the
 * user_groups/{name}.json files written by analyze_user_groups.py (objects,
 * strings, numbers, booleans, null, arrays). Not a general-purpose/strict
 * JSON validator. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "jsonmin.h"

typedef struct {
    const char *s;
    size_t pos, len;
} Parser;

static void skip_ws(Parser *p) {
    while (p->pos < p->len && isspace((unsigned char)p->s[p->pos])) p->pos++;
}

static JsonValue *parse_value(Parser *p);

static char *parse_string_raw(Parser *p) {
    /* assumes p->s[p->pos] == '"' */
    p->pos++;
    size_t start = p->pos, cap = 64, n = 0;
    char *out = malloc(cap);
    while (p->pos < p->len && p->s[p->pos] != '"') {
        char c = p->s[p->pos];
        if (c == '\\' && p->pos + 1 < p->len) {
            p->pos++;
            char esc = p->s[p->pos];
            switch (esc) {
                case 'n': c = '\n'; break;
                case 't': c = '\t'; break;
                case 'r': c = '\r'; break;
                case '"': c = '"'; break;
                case '\\': c = '\\'; break;
                case '/': c = '/'; break;
                default: c = esc; break;
            }
        }
        if (n + 1 >= cap) { cap *= 2; out = realloc(out, cap); }
        out[n++] = c;
        p->pos++;
    }
    (void)start;
    if (p->pos < p->len) p->pos++;  /* closing quote */
    out[n] = '\0';
    return out;
}

static JsonValue *new_value(JsonType t) {
    JsonValue *v = malloc(sizeof(JsonValue));
    v->type = t;
    return v;
}

static JsonValue *parse_object(Parser *p) {
    JsonValue *v = new_value(JSON_OBJECT);
    v->u.object.keys = NULL; v->u.object.vals = NULL; v->u.object.n = 0;
    int cap = 8;
    v->u.object.keys = malloc((size_t)cap * sizeof(char *));
    v->u.object.vals = malloc((size_t)cap * sizeof(JsonValue *));

    p->pos++;  /* { */
    skip_ws(p);
    if (p->pos < p->len && p->s[p->pos] == '}') { p->pos++; return v; }

    while (p->pos < p->len) {
        skip_ws(p);
        if (p->s[p->pos] != '"') break;
        char *key = parse_string_raw(p);
        skip_ws(p);
        if (p->pos < p->len && p->s[p->pos] == ':') p->pos++;
        skip_ws(p);
        JsonValue *val = parse_value(p);

        if (v->u.object.n >= cap) {
            cap *= 2;
            v->u.object.keys = realloc(v->u.object.keys, (size_t)cap * sizeof(char *));
            v->u.object.vals = realloc(v->u.object.vals, (size_t)cap * sizeof(JsonValue *));
        }
        v->u.object.keys[v->u.object.n] = key;
        v->u.object.vals[v->u.object.n] = val;
        v->u.object.n++;

        skip_ws(p);
        if (p->pos < p->len && p->s[p->pos] == ',') { p->pos++; continue; }
        break;
    }
    skip_ws(p);
    if (p->pos < p->len && p->s[p->pos] == '}') p->pos++;
    return v;
}

static JsonValue *parse_array(Parser *p) {
    JsonValue *v = new_value(JSON_ARRAY);
    int cap = 8;
    v->u.array.items = malloc((size_t)cap * sizeof(JsonValue *));
    v->u.array.n = 0;

    p->pos++;  /* [ */
    skip_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') { p->pos++; return v; }

    while (p->pos < p->len) {
        skip_ws(p);
        JsonValue *item = parse_value(p);
        if (v->u.array.n >= cap) { cap *= 2; v->u.array.items = realloc(v->u.array.items, (size_t)cap * sizeof(JsonValue *)); }
        v->u.array.items[v->u.array.n++] = item;
        skip_ws(p);
        if (p->pos < p->len && p->s[p->pos] == ',') { p->pos++; continue; }
        break;
    }
    skip_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') p->pos++;
    return v;
}

static JsonValue *parse_value(Parser *p) {
    skip_ws(p);
    if (p->pos >= p->len) return new_value(JSON_NULL);
    char c = p->s[p->pos];
    if (c == '{') return parse_object(p);
    if (c == '[') return parse_array(p);
    if (c == '"') {
        JsonValue *v = new_value(JSON_STRING);
        v->u.string = parse_string_raw(p);
        return v;
    }
    if (strncmp(p->s + p->pos, "true", 4) == 0) { p->pos += 4; JsonValue *v = new_value(JSON_BOOL); v->u.boolean = 1; return v; }
    if (strncmp(p->s + p->pos, "false", 5) == 0) { p->pos += 5; JsonValue *v = new_value(JSON_BOOL); v->u.boolean = 0; return v; }
    if (strncmp(p->s + p->pos, "null", 4) == 0) { p->pos += 4; return new_value(JSON_NULL); }

    /* number */
    size_t start = p->pos;
    while (p->pos < p->len && (isdigit((unsigned char)p->s[p->pos]) || strchr("+-.eE", p->s[p->pos])))
        p->pos++;
    char buf[64];
    size_t n = p->pos - start;
    if (n >= sizeof(buf)) n = sizeof(buf) - 1;
    memcpy(buf, p->s + start, n);
    buf[n] = '\0';
    JsonValue *v = new_value(JSON_NUMBER);
    v->u.number = atof(buf);
    return v;
}

JsonValue *json_parse_file(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)size + 1);
    fread(buf, 1, (size_t)size, f);
    buf[size] = '\0';
    fclose(f);

    Parser p = { buf, 0, (size_t)size };
    JsonValue *v = parse_value(&p);
    free(buf);
    return v;
}

void json_free(JsonValue *v) {
    if (!v) return;
    switch (v->type) {
        case JSON_STRING: free(v->u.string); break;
        case JSON_ARRAY:
            for (int i = 0; i < v->u.array.n; i++) json_free(v->u.array.items[i]);
            free(v->u.array.items);
            break;
        case JSON_OBJECT:
            for (int i = 0; i < v->u.object.n; i++) { free(v->u.object.keys[i]); json_free(v->u.object.vals[i]); }
            free(v->u.object.keys);
            free(v->u.object.vals);
            break;
        default: break;
    }
    free(v);
}

JsonValue *json_get(const JsonValue *obj, const char *key) {
    if (!obj || obj->type != JSON_OBJECT) return NULL;
    for (int i = 0; i < obj->u.object.n; i++) {
        if (strcmp(obj->u.object.keys[i], key) == 0) return obj->u.object.vals[i];
    }
    return NULL;
}
