#ifndef NUMC_ERROR_H
#define NUMC_ERROR_H

#include "numc/export.h"
#include <stddef.h>

typedef enum {
  NUMC_ERR_NONE = 0,
  NUMC_ERR_NULL = -1,     /* NULL pointer where not allowed */
  NUMC_ERR_MALLOC = -2,   /* Memory allocation failure */
  NUMC_ERR_SHAPE = -3,    /* Shape/dimension mismatch */
  NUMC_ERR_TYPE = -4,     /* Dtype mismatch or unsupported type */
  NUMC_ERR_BOUNDS = -5,   /* Index out of bounds */
  NUMC_ERR_VALUE = -6,    /* Invalid argument value (bad range/param) */
  NUMC_ERR_INTERNAL = -99 /* Unspecified internal error */
} NumcErrorCode;

typedef struct {
  int code;
  const char *msg;
} NumcError;

/** Use NUMC_SET_ERROR instead of calling this directly. */
NUMC_API int numc_set_error_v(int code, const char *func, const char *file,
                              int line, const char *fmt, ...);

/** Set the error of the calling thread. */
NUMC_API int numc_set_error(int code, const char *msg);

/** Last error of the calling thread. */
NUMC_API NumcError numc_get_error(void);

/** Print an error to stderr. */
NUMC_API void numc_log_error(const NumcError *err);

/** Set the error with a printf-style message, adding function, file and line.
 */
#define NUMC_SET_ERROR(code, fmt, ...)                 \
  numc_set_error_v(code, __func__, __FILE__, __LINE__, \
                   fmt __VA_OPT__(, ) __VA_ARGS__)

#endif /* NUMC_ERROR_H */
