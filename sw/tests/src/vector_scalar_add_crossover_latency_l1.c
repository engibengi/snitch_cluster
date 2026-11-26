// Crossover between one core and eight cores of vector add scalar (also sub, mul, min, max): every length from 1
// to 24 words, whole and with a partial word (not a pass/fail test). Columns as
// in latency_elementwise_common.h; the crossover is where lib8 (general) and
// pad8 (padded) become smaller than lib1 and pad1. Used to choose the
// threshold of the automatic one-core / eight-core functions.

#define LAT_ROWS_FINE
#define LAT_NAME "vector add scalar"
#define LAT_FAMILY OP_VS
#define LAT_SKIP_FP8 0
#define LAT_MAX_WORDS 2048
#define LAT_I64 "fadd.d"
#define LAT_I32 "vfadd.r.s"
#define LAT_I16 "vfadd.r.h"
#define LAT_I8 "vfadd.r.b"
#define LAT_CORE(a, b, c, s, n, p) snrt_vs_add_core_l1(a, s, c, n, p)
#define LAT_MULTI(a, b, c, s, n, p) snrt_vs_add_l1(a, s, c, n, p)
#define LAT_PCORE(a, b, c, s, n, p) snrt_vs_add_padded_core_l1(a, s, c, n, p)
#define LAT_PMULTI(a, b, c, s, n, p) snrt_vs_add_padded_l1(a, s, c, n, p)
#define LAT_AUTO(a, b, c, s, n, p) snrt_vs_add_auto_l1(a, s, c, n, p)
#define LAT_PAUTO(a, b, c, s, n, p) snrt_vs_add_padded_auto_l1(a, s, c, n, p)
#include "latency_elementwise_common.h"
