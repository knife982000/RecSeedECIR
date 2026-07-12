#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <errno.h>
#include "util.h"

void mkdir_p(const char *path) {
    char tmp[4096];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return;
    strcpy(tmp, path);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            mkdir(tmp, 0755);
            tmp[i] = '/';
        }
    }
    mkdir(tmp, 0755);
}

FILE *open_out(const char *dir, const char *fname) {
    mkdir_p(dir);
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, fname);
    return fopen(path, "w");
}

int path_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

long parse_id(const char *s) {
    size_t len = strlen(s);
    if (len > 0) {
        size_t i = (s[0] == '-' || s[0] == '+') ? 1 : 0;
        int all_digit = (i < len);
        for (size_t j = i; j < len; j++) {
            if (s[j] < '0' || s[j] > '9') { all_digit = 0; break; }
        }
        if (all_digit) {
            char *end;
            long v = strtol(s, &end, 10);
            if ((size_t)(end - s) == len) return v;
        }
    }
    /* FNV-1a 64-bit hash for non-numeric ids. */
    unsigned long h = 1469598103934665603UL;
    for (size_t j = 0; j < len; j++) {
        h ^= (unsigned char)s[j];
        h *= 1099511628211UL;
    }
    return (long)h;
}
