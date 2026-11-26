// Crossover between one core and eight cores of axpy: every length from 1
// to 24 words, whole and with a partial word (not a pass/fail test). Columns as
// in latency_elementwise_common.h; the crossover is where lib8 (general) and
// pad8 (padded) become smaller than lib1 and pad1. Used to choose the
// threshold of the automatic one-core / eight-core functions.

#define LAT_ROWS_FINE
#define LAT_NAME "axpy (z = alpha * x + y)"
#define LAT_FAMILY OP_AXPY
#define LAT_SKIP_FP8 0
#define LAT_MAX_WORDS 2048
#define LAT_I64 ""
#define LAT_I32 ""
#define LAT_I16 ""
#define LAT_I8 ""
#define LAT_CORE(a, b, c, s, n, p) snrt_vv_axpy_core_l1(s, a, b, c, n, p)
#define LAT_MULTI(a, b, c, s, n, p) snrt_vv_axpy_l1(s, a, b, c, n, p)
#define LAT_PCORE(a, b, c, s, n, p) snrt_vv_axpy_padded_core_l1(s, a, b, c, n, p)
#define LAT_PMULTI(a, b, c, s, n, p) snrt_vv_axpy_padded_l1(s, a, b, c, n, p)
#define LAT_AUTO(a, b, c, s, n, p) snrt_vv_axpy_auto_l1(s, a, b, c, n, p)
#define LAT_PAUTO(a, b, c, s, n, p) snrt_vv_axpy_padded_auto_l1(s, a, b, c, n, p)
#include "latency_elementwise_common.h"
