#pragma once

/*--------------------------------------------------------------------------------*/

#include <stdbool.h>

/*--------------------------------------------------------------------------------*/

extern bool PARSE_INT(const char *text, int *value);

extern bool PARSE_DOUBLE(const char *text, double *value);

extern bool PARSE_DOUBLE_LIST(const char *text, double *values, int count);

extern bool PARSE_INT_LIST(const char *text, int *values, int count);

extern bool INDEXED_KEY(const char *key, const char *prefix, int *index);

extern int PARSE_ANGLE_DEGREES(const char *value, double *radians);

extern int INVERSION_VALUE(const char *text, bool *invert, double *value);

/*--------------------------------------------------------------------------------*/
