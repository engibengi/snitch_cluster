/**
 * @file
 * @brief Helpers shared by the vector headers (vector_*_l1.h): core indices,
 *        precision, the one-core or eight-core choice, the split of the words
 *        among the cores, the streams, and the partial last word.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "snitch_cluster_cfg.h"
#include "ssr.h"
#include "team_decls.h"
#include "types.h"

/**
 * @brief Always inline, used by every function of the vector headers: with a
 *        constant precision and mode at the call, the code folds to that case.
 */
#define SNRT_VEC_INLINE static inline __attribute__((always_inline))

//==============================================================================
// Cores
//==============================================================================

/**
 * @brief Number of compute cores, as a compile-time constant (same value as
 *        snrt_cluster_compute_core_num()).
 * @details The runtime functions are inline in team.h, which this header
 *          cannot include; without it they would be out-of-line calls, and the
 *          count would not be a constant. Same reason for the helpers below.
 */
#define SNRT_VEC_COMPUTE_CORES \
    (SNRT_CLUSTER_CORE_NUM - SNRT_CLUSTER_DM_CORE_NUM)

/**
 * @brief Base-2 logarithm of SNRT_VEC_COMPUTE_CORES. The split uses shifts and
 *        masks, so the count must be a power of two.
 */
#define SNRT_VEC_COMPUTE_CORES_LOG2 3
static_assert(SNRT_VEC_COMPUTE_CORES == (1 << SNRT_VEC_COMPUTE_CORES_LOG2),
              "the multicore vector functions are written for eight cores");

/**
 * @brief Index of the calling core in the cluster (same value as
 *        snrt_cluster_core_idx()).
 */
SNRT_VEC_INLINE size_t snrt_vec_core_idx() {
    uint32_t hartid;
    asm("csrr %0, mhartid" : "=r"(hartid));
#if SNRT_CLUSTER_NUM == 1
    return hartid - SNRT_BASE_HARTID;
#else
    return (hartid - SNRT_BASE_HARTID) % SNRT_CLUSTER_CORE_NUM;
#endif
}

/**
 * @brief True on a compute core, false on the DMA core (same value as
 *        snrt_is_compute_core()).
 */
SNRT_VEC_INLINE bool snrt_vec_is_compute_core() {
    return snrt_vec_core_idx() < SNRT_VEC_COMPUTE_CORES;
}

//==============================================================================
// Precision
//==============================================================================

/**
 * @brief True for FP64, FP32, FP16 and FP8.
 */
SNRT_VEC_INLINE bool snrt_vec_is_valid_precision(precision_t precision) {
    return precision == FP64 || precision == FP32 || precision == FP16 ||
           precision == FP8;
}

/**
 * @brief Base-2 logarithm of snrt_vec_lanes(): FP64 0, FP32 1, FP16 2, FP8 3.
 * @details Comparisons, not a table: constant data is in L3, slow to load.
 * @pre The precision is valid.
 */
SNRT_VEC_INLINE unsigned snrt_vec_lanes_log2(precision_t precision) {
    return precision == FP64 ? 0u : precision == FP32 ? 1u
                                  : precision == FP16 ? 2u : 3u;
}

/**
 * @brief Elements per 64-bit word: 1, 2, 4 or 8.
 * @pre The precision is valid.
 */
SNRT_VEC_INLINE size_t snrt_vec_lanes(precision_t precision) {
    return (size_t)1 << snrt_vec_lanes_log2(precision);
}

/**
 * @brief Switch on @p precision that expands ASM(instr, ...) with the
 *        instruction of that precision and the other arguments. Nothing for an
 *        invalid precision.
 */
#define SNRT_VEC_ASM_BY_PRECISION(precision, ASM, instr_64, instr_32, \
                                  instr_16, instr_8, ...)             \
    switch (precision) {                                              \
        case FP64:                                                    \
            ASM(instr_64, __VA_ARGS__);                               \
            break;                                                    \
        case FP32:                                                    \
            ASM(instr_32, __VA_ARGS__);                               \
            break;                                                    \
        case FP16:                                                    \
            ASM(instr_16, __VA_ARGS__);                               \
            break;                                                    \
        case FP8:                                                     \
            ASM(instr_8, __VA_ARGS__);                                \
            break;                                                    \
        default:                                                      \
            break;                                                    \
    }

//==============================================================================
// One core or eight (the _auto functions)
//==============================================================================

/**
 * @brief Operations with the same crossover between one core and eight: it
 *        depends on the cycles per word.
 */
typedef enum {
    SNRT_VEC_COST_SIMPLE,  // add, sub, mul, min, max: one cycle per word
    SNRT_VEC_COST_DIV,     // division: several cycles per word
    SNRT_VEC_COST_AXPY     // axpy: one cycle per word in FP64, two when packed
} snrt_vec_cost_class_t;

/**
 * @brief Length, in words, from which the _auto functions use eight cores.
 * @details Measured: the threshold that loses the fewest cycles against always
 *          picking the faster of one core and eight.
 */
SNRT_VEC_INLINE size_t snrt_vec_min_words_multicore(snrt_vec_cost_class_t cls,
                                               precision_t precision,
                                               bool padded) {
    if (cls == SNRT_VEC_COST_DIV) return 4;
    if (cls == SNRT_VEC_COST_AXPY) return precision == FP64 ? 13 : 6;
    return padded ? 13 : 16;
}

/**
 * @brief True if the _auto functions use eight cores for @p n.
 * @param n Elements, or words with @p padded (a partial last word counts as a
 *          word).
 */
SNRT_VEC_INLINE bool snrt_vec_use_multicore(snrt_vec_cost_class_t cls, size_t n,
                                            precision_t precision,
                                            bool padded) {
    const size_t words =
        padded ? n
               : (n + snrt_vec_lanes(precision) - 1) >>
                     snrt_vec_lanes_log2(precision);
    return words >= snrt_vec_min_words_multicore(cls, precision, padded);
}

/**
 * @brief snrt_vec_use_multicore() as a base-2 logarithm of the core count:
 *        SNRT_VEC_COMPUTE_CORES_LOG2 or 0.
 */
SNRT_VEC_INLINE size_t snrt_vec_auto_cores_log2(snrt_vec_cost_class_t cls,
                                                size_t n, precision_t precision,
                                                bool padded) {
    return snrt_vec_use_multicore(cls, n, precision, padded)
               ? (size_t)SNRT_VEC_COMPUTE_CORES_LOG2
               : (size_t)0;
}

//==============================================================================
// Split of the words among the cores
//==============================================================================

/**
 * @brief Words of @p core in the interleaved split used by the library: core c
 *        takes the words c, c + cores, c + 2 cores, ... below @p words.
 * @details The cores then hit different memory banks at the same time.
 */
SNRT_VEC_INLINE size_t snrt_vec_split_interleaved(size_t words, size_t core,
                                                  size_t cores_log2) {
    return words > core ? ((words - core - 1) >> cores_log2) + 1 : 0;
}

/**
 * @brief Core that takes the partial last word in the interleaved split: the
 *        one whose turn is next after the @p words whole words.
 */
SNRT_VEC_INLINE size_t snrt_vec_tail_owner(size_t words, size_t cores_log2) {
    return words & (((size_t)1 << cores_log2) - 1);
}

/**
 * @brief Contiguous split: core @p core of @p cores gets the range
 *        [*first, *first + *count); the first words % cores cores get one word
 *        more.
 * @note Not used by the library, only by the tests and experiments as the
 *       reference split. To be removed once the library is stable.
 */
SNRT_VEC_INLINE void snrt_vec_split_contiguous(size_t words, size_t core,
                                               size_t cores, size_t* first,
                                               size_t* count) {
    const size_t base = words / cores;
    const size_t rem = words % cores;
    *count = base + (core < rem ? 1 : 0);
    *first = core * base + (core < rem ? core : rem);
}

/**
 * @brief snrt_vec_split_contiguous() with 2^cores_log2 cores, without
 *        division.
 * @note Not used by the library, as snrt_vec_split_contiguous().
 */
SNRT_VEC_INLINE void snrt_vec_split_contiguous_log2(size_t words, size_t core,
                                                    size_t cores_log2,
                                                    size_t* first,
                                                    size_t* count) {
    const size_t base = words >> cores_log2;
    const size_t rem = words & (((size_t)1 << cores_log2) - 1);
    *count = base + (core < rem ? 1 : 0);
    *first = core * base + (core < rem ? core : rem);
}

//==============================================================================
// Streams (SSR)
//==============================================================================

// init configures the data movers and enables stream mode; deinit waits for
// the FPU and disables it. Not named enable/disable: they do more than
// snrt_ssr_enable() and snrt_ssr_disable().

/**
 * @brief Stream @p words words from @p src (ft0) and to @p dst (ft1),
 *        @p stride_bytes apart, and enable stream mode.
 * @pre words > 0; pointers and stride are multiples of eight bytes.
 */
SNRT_VEC_INLINE void snrt_vec_stream_init_1in_1out(const void* src, void* dst,
                                                   size_t words,
                                                   size_t stride_bytes) {
    snrt_ssr_loop_1d(SNRT_SSR_DM0, words, stride_bytes);
    snrt_ssr_loop_1d(SNRT_SSR_DM1, words, stride_bytes);
    snrt_ssr_read(SNRT_SSR_DM0, SNRT_SSR_1D, (void*)src);
    snrt_ssr_write(SNRT_SSR_DM1, SNRT_SSR_1D, dst);
    snrt_ssr_enable();
}

/**
 * @brief Stream @p words words from @p src0 (ft0) and @p src1 (ft1) and to
 *        @p dst (ft2), @p stride_bytes apart, and enable stream mode.
 * @pre As snrt_vec_stream_init_1in_1out().
 */
SNRT_VEC_INLINE void snrt_vec_stream_init_2in_1out(const void* src0,
                                                   const void* src1, void* dst,
                                                   size_t words,
                                                   size_t stride_bytes) {
    snrt_ssr_loop_1d(SNRT_SSR_DM_ALL, words, stride_bytes);
    snrt_ssr_read(SNRT_SSR_DM0, SNRT_SSR_1D, (void*)src0);
    snrt_ssr_read(SNRT_SSR_DM1, SNRT_SSR_1D, (void*)src1);
    snrt_ssr_write(SNRT_SSR_DM2, SNRT_SSR_1D, dst);
    snrt_ssr_enable();
}

/**
 * @brief Stream @p words words from @p src0 (ft0) and @p src1 (ft1),
 *        @p stride_bytes apart, and enable stream mode.
 * @pre As snrt_vec_stream_init_1in_1out().
 */
SNRT_VEC_INLINE void snrt_vec_stream_init_2in(const void* src0,
                                              const void* src1, size_t words,
                                              size_t stride_bytes) {
    snrt_ssr_loop_1d(SNRT_SSR_DM0, words, stride_bytes);
    snrt_ssr_loop_1d(SNRT_SSR_DM1, words, stride_bytes);
    snrt_ssr_read(SNRT_SSR_DM0, SNRT_SSR_1D, (void*)src0);
    snrt_ssr_read(SNRT_SSR_DM1, SNRT_SSR_1D, (void*)src1);
    snrt_ssr_enable();
}

/**
 * @brief Wait for the FPU to finish the loop, then disable stream mode. The
 *        streams have already ended by themselves.
 */
SNRT_VEC_INLINE void snrt_vec_stream_deinit() {
    snrt_fpu_fence();
    snrt_ssr_disable();
}

//==============================================================================
// Partial last word
//==============================================================================

// 32- and 16-bit accesses through any type, to copy the bytes of the elements.
typedef uint32_t __attribute__((may_alias, aligned(4))) snrt_vec_u32_alias;
typedef uint16_t __attribute__((may_alias, aligned(2))) snrt_vec_u16_alias;

/**
 * @brief Copy the first @p bytes (1 to 7) of the partial word at @p src to
 *        @p word, with the other bytes zero. Used by the dot product, whose sum
 *        needs the zeros.
 * @details Reads the whole word (aligned, in L1, so it exists) and masks it,
 *          without branches. No memcpy: a call would make the caller non-leaf
 *          and add register saves to every call.
 */
SNRT_VEC_INLINE void snrt_vec_tail_load(uint64_t* word, const void* src,
                                        size_t bytes) {
    const uint32_t lo = ((const snrt_vec_u32_alias*)src)[0];
    const uint32_t hi = ((const snrt_vec_u32_alias*)src)[1];
    const uint32_t bits = (uint32_t)bytes * 8;
    // bits < 32: keep the low `bits` bits of lo; otherwise all of lo and the
    // low bits - 32 of hi.
    const uint32_t lo_mask = bits >= 32 ? ~0u : (1u << bits) - 1;
    const uint32_t hi_mask = bits > 32 ? (1u << (bits - 32)) - 1 : 0u;
    ((snrt_vec_u32_alias*)word)[0] = lo & lo_mask;
    ((snrt_vec_u32_alias*)word)[1] = hi & hi_mask;
}

/**
 * @brief Copy the first @p bytes (0 to 7) of @p word to the partial word at
 *        @p dst, writing nothing after the vector.
 * @details Integer loads of @p word wait by themselves for an earlier FP store
 *          to it (the core holds them until it retires): no fence needed.
 */
SNRT_VEC_INLINE void snrt_vec_tail_store(void* dst, const uint64_t* word,
                                         size_t bytes) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)word;
    if (bytes & 4) {
        *(snrt_vec_u32_alias*)d = *(const snrt_vec_u32_alias*)s;
        d += 4;
        s += 4;
    }
    if (bytes & 2) {
        *(snrt_vec_u16_alias*)d = *(const snrt_vec_u16_alias*)s;
        d += 2;
        s += 2;
    }
    if (bytes & 1) *d = *s;
}

/**
 * @brief Fence at the end of an element-wise function.
 * @details Empty with FREP: snrt_vec_stream_deinit() has waited for the stream,
 *          and the partial word is read back by integer loads, which wait for
 *          its FP store. Without FREP, nothing waits for the fsd stores.
 */
SNRT_VEC_INLINE void snrt_vec_final_fence() {
#ifndef SNRT_SUPPORTS_FREP
    snrt_fpu_fence();
#endif
}
