#ifndef JSONMIN_H
#define JSONMIN_H

typedef enum { JSON_NULL, JSON_BOOL, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT } JsonType;

typedef struct JsonValue JsonValue;

struct JsonValue {
    JsonType type;
    union {
        int boolean;
        double number;
        char *string;
        struct { JsonValue **items; int n; } array;
        struct { char **keys; JsonValue **vals; int n; } object;
    } u;
};

/* Parses a JSON document from a file. Returns NULL on parse failure. */
JsonValue *json_parse_file(const char *path);

void json_free(JsonValue *v);

/* Looks up `key` in a JSON_OBJECT value; NULL if absent or not an object. */
JsonValue *json_get(const JsonValue *obj, const char *key);

#endif
