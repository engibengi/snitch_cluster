// Cold instruction cache version of
// vector_vector_div_crossover_latency_l1.c
// (not a pass/fail test): the same rows, each call timed alone after making
// its code cold, at two levels (evicted from the core's buffer; flushed with
// fence.i). See LAT_COLD in latency_elementwise_common.h.

#define LAT_COLD
#include "vector_vector_div_crossover_latency_l1.c"
