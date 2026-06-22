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
