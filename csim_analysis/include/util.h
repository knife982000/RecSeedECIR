#ifndef UTIL_H
#define UTIL_H
#include <stdio.h>

/* mkdir -p equivalent. */
void mkdir_p(const char *path);

/* Ensures `dir` exists, then fopen(dir/fname, "w"). */
FILE *open_out(const char *dir, const char *fname);

/* True if a regular file/path exists. */
int path_exists(const char *path);

/* Parses a raw CSV identifier token into a stable long: if the token is a
 * pure base-10 integer it is parsed as such (bit-for-bit identical to
 * plain strtol for numeric-id datasets like ml-1m); otherwise (e.g. Amazon
 * customer-id / ASIN strings, which start with a letter) it is hashed with
 * FNV-1a into a 64-bit value instead of silently collapsing to 0. Used for
 * both user_id and item ids -- Python's reference (sim_analysis.py) always
 * compares raw strings, so any injective-in-practice mapping to `long`
 * preserves that equality/grouping semantics; ids are never printed back
 * out from this value. */
long parse_id(const char *s);

#endif
