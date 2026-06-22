#ifndef UTIL_H
#define UTIL_H
#include <stdio.h>

/* mkdir -p equivalent. */
void mkdir_p(const char *path);

/* Ensures `dir` exists, then fopen(dir/fname, "w"). */
FILE *open_out(const char *dir, const char *fname);

/* True if a regular file/path exists. */
int path_exists(const char *path);

#endif
