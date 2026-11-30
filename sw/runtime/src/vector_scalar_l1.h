/**
 * @file
 * @brief Element-wise vector-scalar operations on data in L1: c = a <op> *s
 *        for add, sub, mul, div, min and max.
 * @details Each operation comes in six functions:
 *          - snrt_vs_<op>_core_l1: on the calling core;
 *          - snrt_vs_<op>_l1: on the eight compute cores;
 *          - snrt_vs_<op>_auto_l1: on core 0 alone or on the eight cores,
 *            chosen by the length (snrt_vec_min_words_multicore());
 *          - snrt_vs_<op>_padded_core_l1, _padded_l1 and _padded_auto_l1: the
 *            same, with n in words, for buffers the caller has padded to whole
 *            words; the lanes after the last element are computed and stored.
 *
 *          Common rules:
 *          - a and c are in L1 and eight-byte aligned; c may equal a, otherwise
 *            the buffers do not overlap; s is naturally aligned;
 *          - SSR is disabled on entry; the current rounding mode is used, and
 *            for FP16 and FP8 the format-mode settings must match the data;
 *          - on return, the calling core's stores are complete;
 *          - every core of the cluster calls the eight-core and auto functions
 *            with the same arguments; the DMA core returns at once; there is
 *            no barrier inside;
 *          - give the precision as a compile-time constant: a run-time one
 *            works, but inlines the code of every precision;
 *          - the partial last word is computed whole: the lanes after the n-th
 *            element are not stored, but can set the FP exception flags.
 *
 *          Layout: the distance between a and c does not matter.
 */

#pragma once

#include <string.h>

#include "snitch_cluster_cfg.h"
#include "vector_common.h"

//==============================================================================
// Implementation, shared by all the operations
//==============================================================================

typedef enum {
    SNRT_VS_ADD,
    SNRT_VS_SUB,
    SNRT_VS_MUL,
    SNRT_VS_DIV,
    SNRT_VS_MIN,
    SNRT_VS_MAX
} snrt_vs_op_t;

// Load one scalar element into an FP register, using a load of exactly the
// element size (the other bits of the register are not used by the .r forms).
#define SNRT_VS_LOAD_ASM(instruction, scalar, s) \
    asm volatile(instruction " %[r], 0(%[p])\n"  \
                 : [ r ] "=f"(scalar)            \
                 : [ p ] "r"(s)                  \
                 : "memory")

// Hardware loop over a stream: ft1 = instruction(ft0, scalar). ft0 streams the
// source words and ft1 streams the destination words. The .r forms use the low
// lane of `scalar` for every lane. words > 0.
#define SNRT_VS_LOOP_ASM(instruction, words, scalar)   \
    asm volatile(                                      \
        "frep.o %[n_frep], 1, 0, 0 \n"                 \
        instruction " ft1, ft0, %[s] \n"               \
        :                                              \
        : [ n_frep ] "r"(words - 1), [ s ] "f"(scalar) \
        : "ft0", "ft1", "ft2", "memory")

// One word, without streaming: out = instruction(in, scalar).
#define SNRT_VS_WORD_ASM(instruction, in, out, scalar)            \
    do {                                                          \
        double v_, o_;                                            \
        asm volatile(                                             \
            "fld %[v], 0(%[in]) \n"                               \
            instruction " %[o], %[v], %[s] \n"                    \
            "fsd %[o], 0(%[out]) \n"                              \
            : [ v ] "=&f"(v_), [ o ] "=&f"(o_)                    \
            : [ in ] "r"(in), [ out ] "r"(out), [ s ] "f"(scalar) \
            : "ft0", "ft1", "ft2", "memory");                     \
    } while (0)

/**
 * @brief Whether @p op exists for @p precision: all but FP8 division (the FP
 *        backend has no FP8 divider).
 */
SNRT_VEC_INLINE bool snrt_vs_supported(snrt_vs_op_t op, precision_t precision) {
    if (!snrt_vec_is_valid_precision(precision)) return false;
    if (op == SNRT_VS_DIV && precision == FP8) return false;
    return true;
}

/**
 * @brief The element at @p s, in the low bits of an FP register.
 */
SNRT_VEC_INLINE double snrt_vs_load(const void* s, precision_t precision) {
    double scalar = 0.0;
    SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_LOAD_ASM, "fld", "flw", "flh",
                              "flb", scalar, s);
    return scalar;
}

/**
 * @brief The FREP loop of @p op over the streams: the scalar instruction for
 *        FP64, the packed .r one (the scalar in every lane) for the others.
 * @pre The streams are set up (snrt_vec_stream_init_1in_1out()); words > 0.
 */
SNRT_VEC_INLINE void snrt_vs_loop(snrt_vs_op_t op, precision_t precision,
                                  size_t words, double scalar) {
    switch (op) {
        case SNRT_VS_ADD:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_LOOP_ASM, "fadd.d",
                                      "vfadd.r.s", "vfadd.r.h", "vfadd.r.b",
                                      words, scalar);
            break;
        case SNRT_VS_SUB:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_LOOP_ASM, "fsub.d",
                                      "vfsub.r.s", "vfsub.r.h", "vfsub.r.b",
                                      words, scalar);
            break;
        case SNRT_VS_MUL:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_LOOP_ASM, "fmul.d",
                                      "vfmul.r.s", "vfmul.r.h", "vfmul.r.b",
                                      words, scalar);
            break;
        case SNRT_VS_MIN:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_LOOP_ASM, "fmin.d",
                                      "vfmin.r.s", "vfmin.r.h", "vfmin.r.b",
                                      words, scalar);
            break;
        case SNRT_VS_MAX:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_LOOP_ASM, "fmax.d",
                                      "vfmax.r.s", "vfmax.r.h", "vfmax.r.b",
                                      words, scalar);
            break;
        case SNRT_VS_DIV:
            // No FP8 here: vfdiv.r.b is not supported (see snrt_vs_supported).
            switch (precision) {
                case FP64:
                    SNRT_VS_LOOP_ASM("fdiv.d", words, scalar);
                    break;
                case FP32:
                    SNRT_VS_LOOP_ASM("vfdiv.r.s", words, scalar);
                    break;
                case FP16:
                    SNRT_VS_LOOP_ASM("vfdiv.r.h", words, scalar);
                    break;
                default:
                    break;
            }
            break;
    }
}

/**
 * @brief out = in <op> scalar for one word, without streams. @p out may equal
 *        @p in.
 */
SNRT_VEC_INLINE void snrt_vs_word(snrt_vs_op_t op, precision_t precision,
                                  const void* in, void* out, double scalar) {
    switch (op) {
        case SNRT_VS_ADD:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_WORD_ASM, "fadd.d",
                                      "vfadd.r.s", "vfadd.r.h", "vfadd.r.b", in,
                                      out, scalar);
            break;
        case SNRT_VS_SUB:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_WORD_ASM, "fsub.d",
                                      "vfsub.r.s", "vfsub.r.h", "vfsub.r.b", in,
                                      out, scalar);
            break;
        case SNRT_VS_MUL:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_WORD_ASM, "fmul.d",
                                      "vfmul.r.s", "vfmul.r.h", "vfmul.r.b", in,
                                      out, scalar);
            break;
        case SNRT_VS_MIN:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_WORD_ASM, "fmin.d",
                                      "vfmin.r.s", "vfmin.r.h", "vfmin.r.b", in,
                                      out, scalar);
            break;
        case SNRT_VS_MAX:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VS_WORD_ASM, "fmax.d",
                                      "vfmax.r.s", "vfmax.r.h", "vfmax.r.b", in,
                                      out, scalar);
            break;
        case SNRT_VS_DIV:
            // No FP8 here: vfdiv.r.b is not supported (see snrt_vs_supported).
            switch (precision) {
                case FP64:
                    SNRT_VS_WORD_ASM("fdiv.d", in, out, scalar);
                    break;
                case FP32:
                    SNRT_VS_WORD_ASM("vfdiv.r.s", in, out, scalar);
                    break;
                case FP16:
                    SNRT_VS_WORD_ASM("vfdiv.r.h", in, out, scalar);
                    break;
                default:
                    break;
            }
            break;
    }
}

/**
 * @brief @p op on @p words words, @p stride_bytes apart: streamed with FREP,
 *        word by word without.
 */
SNRT_VEC_INLINE void snrt_vs_words(snrt_vs_op_t op, precision_t precision,
                                   const void* a, void* c, size_t words,
                                   size_t stride_bytes, double scalar) {
#ifdef SNRT_SUPPORTS_FREP
    snrt_vec_stream_init_1in_1out(a, c, words, stride_bytes);
    snrt_vs_loop(op, precision, words, scalar);
    snrt_vec_stream_deinit();
#else
    for (size_t i = 0; i < words; ++i)
        snrt_vs_word(op, precision, (const uint8_t*)a + i * stride_bytes,
                     (uint8_t*)c + i * stride_bytes, scalar);
#endif
}

/**
 * @brief Implementation of every function of this file, for core @p core of
 *        2^@p cores_log2 (one core alone: 0, 0).
 * @details Split and partial word as in snrt_vv_impl(), with one input stream.
 * @note With constant core, cores_log2 and padded, the code folds.
 */
SNRT_VEC_INLINE bool snrt_vs_impl(snrt_vs_op_t op, const void* a, const void* s,
                                  void* c, size_t n, precision_t precision,
                                  size_t core, size_t cores_log2,
                                  bool padded) {
    if (!snrt_vs_supported(op, precision)) return false;
    if (core >= ((size_t)1 << cores_log2)) return true;

    const size_t lanes_log2 = snrt_vec_lanes_log2(precision);
    const size_t words = padded ? n : n >> lanes_log2;
    const size_t tail = padded ? 0 : n & (((size_t)1 << lanes_log2) - 1);
    const size_t count = snrt_vec_split_interleaved(words, core, cores_log2);
    const size_t offset = core * sizeof(uint64_t);
    const size_t stride = sizeof(uint64_t) << cores_log2;

    // No partial word: as in snrt_vv_impl().
    if (tail == 0) {
        if (count == 0) return true;
        snrt_vs_words(op, precision, (const uint8_t*)a + offset,
                      (uint8_t*)c + offset, count, stride,
                      snrt_vs_load(s, precision));
        snrt_vec_final_fence();
        return true;
    }

    const bool tail_here = snrt_vec_tail_owner(words, cores_log2) == core;
    if (count == 0 && !tail_here) return true;

    const double scalar = snrt_vs_load(s, precision);

    // The partial word first, as in snrt_vv_impl().
    const size_t tail_offset = words * sizeof(uint64_t);
    uint64_t out;
    if (tail_here)
        snrt_vs_word(op, precision, (const uint8_t*)a + tail_offset, &out,
                     scalar);

    if (count > 0)
        snrt_vs_words(op, precision, (const uint8_t*)a + offset,
                      (uint8_t*)c + offset, count, stride, scalar);

    if (tail_here)
        snrt_vec_tail_store((uint8_t*)c + tail_offset, &out,
                            tail * (size_t)precision);
    snrt_vec_final_fence();
    return true;
}

/**
 * @brief As snrt_vv_auto_run(), for snrt_vs_impl().
 */
SNRT_VEC_INLINE bool snrt_vs_auto_run(snrt_vs_op_t op, const void* a,
                                      const void* s, void* c, size_t n,
                                      precision_t precision, bool multi,
                                      bool padded) {
    const size_t core = snrt_vec_core_idx();
    if (multi)
        return snrt_vs_impl(op, a, s, c, n, precision, core,
                            SNRT_VEC_COMPUTE_CORES_LOG2, padded);
    if (core != 0) return snrt_vs_supported(op, precision);
    return snrt_vs_impl(op, a, s, c, n, precision, 0, 0, padded);
}

/**
 * @brief Implementation of the _auto functions, as snrt_vv_auto_impl().
 */
SNRT_VEC_INLINE bool snrt_vs_auto_impl(snrt_vs_op_t op,
                                       snrt_vec_cost_class_t cls, const void* a,
                                       const void* s, void* c, size_t n,
                                       precision_t precision, bool padded) {
    const bool multi = snrt_vec_use_multicore(cls, n, precision, padded);
    const size_t lanes_log2 = snrt_vec_lanes_log2(precision);
    if (padded || (n & (((size_t)1 << lanes_log2) - 1)) == 0)
        return snrt_vs_auto_run(op, a, s, c, padded ? n : n >> lanes_log2,
                                precision, multi, true);
    return snrt_vs_auto_run(op, a, s, c, n, precision, multi, false);
}

#undef SNRT_VS_LOAD_ASM
#undef SNRT_VS_LOOP_ASM
#undef SNRT_VS_WORD_ASM

//==============================================================================
// Public functions
//==============================================================================

//------------------------------------------------------------------------------
// Addition
//------------------------------------------------------------------------------

/**
 * @brief c[i] = a[i] + *s for i in [0, n), on the calling core.
 * @param a Input vector.
 * @param s The scalar: one element of the precision.
 * @param c Output vector; may equal a.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a and c are in L1, eight-byte aligned, and cover n elements.
 */
SNRT_VEC_INLINE bool snrt_vs_add_core_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_ADD, a, s, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vs_add_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_add_l1(const void* a, const void* s, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_ADD, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vs_add_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_add_padded_core_l1(const void* a, const void* s,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vs_impl(SNRT_VS_ADD, a, s, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vs_add_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_add_padded_l1(const void* a, const void* s,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vs_impl(SNRT_VS_ADD, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vs_add_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vs_add_auto_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_ADD, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vs_add_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_add_padded_auto_l1(const void* a, const void* s,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_ADD, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Subtraction
//------------------------------------------------------------------------------

/**
 * @brief c[i] = a[i] - *s for i in [0, n), on the calling core.
 * @param a Input vector.
 * @param s The scalar: one element of the precision.
 * @param c Output vector; may equal a.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a and c are in L1, eight-byte aligned, and cover n elements.
 */
SNRT_VEC_INLINE bool snrt_vs_sub_core_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_SUB, a, s, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vs_sub_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_sub_l1(const void* a, const void* s, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_SUB, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vs_sub_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_sub_padded_core_l1(const void* a, const void* s,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vs_impl(SNRT_VS_SUB, a, s, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vs_sub_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_sub_padded_l1(const void* a, const void* s,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vs_impl(SNRT_VS_SUB, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vs_sub_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vs_sub_auto_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_SUB, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vs_sub_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_sub_padded_auto_l1(const void* a, const void* s,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_SUB, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Multiplication
//------------------------------------------------------------------------------

/**
 * @brief c[i] = a[i] * *s for i in [0, n), on the calling core.
 * @param a Input vector.
 * @param s The scalar: one element of the precision.
 * @param c Output vector; may equal a.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a and c are in L1, eight-byte aligned, and cover n elements.
 */
SNRT_VEC_INLINE bool snrt_vs_mul_core_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MUL, a, s, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vs_mul_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_mul_l1(const void* a, const void* s, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MUL, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vs_mul_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_mul_padded_core_l1(const void* a, const void* s,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MUL, a, s, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vs_mul_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_mul_padded_l1(const void* a, const void* s,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MUL, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vs_mul_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vs_mul_auto_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_MUL, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vs_mul_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_mul_padded_auto_l1(const void* a, const void* s,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_MUL, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Division
//------------------------------------------------------------------------------

/**
 * @brief c[i] = a[i] / *s for i in [0, n), on the calling core.
 * @param a Input vector.
 * @param s The scalar: one element of the precision.
 * @param c Output vector; may equal a.
 * @param n Number of elements.
 * @param precision FP64, FP32 or FP16 (FP8 has no divider).
 * @return False if the precision is not supported.
 * @pre a and c are in L1, eight-byte aligned, and cover n elements.
 */
SNRT_VEC_INLINE bool snrt_vs_div_core_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_DIV, a, s, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vs_div_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_div_l1(const void* a, const void* s, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_DIV, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vs_div_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_div_padded_core_l1(const void* a, const void* s,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vs_impl(SNRT_VS_DIV, a, s, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vs_div_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_div_padded_l1(const void* a, const void* s,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vs_impl(SNRT_VS_DIV, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vs_div_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vs_div_auto_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_DIV, SNRT_VEC_COST_DIV, a, s, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vs_div_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_div_padded_auto_l1(const void* a, const void* s,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_DIV, SNRT_VEC_COST_DIV, a, s, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Minimum
//------------------------------------------------------------------------------

/**
 * @brief c[i] = min(a[i], *s) for i in [0, n), on the calling core.
 * @param a Input vector.
 * @param s The scalar: one element of the precision.
 * @param c Output vector; may equal a.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a and c are in L1, eight-byte aligned, and cover n elements.
 * @note NaNs and signed zeros follow the min and max of the FP backend;
 *       nothing is rounded.
 */
SNRT_VEC_INLINE bool snrt_vs_min_core_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MIN, a, s, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vs_min_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_min_l1(const void* a, const void* s, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MIN, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vs_min_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_min_padded_core_l1(const void* a, const void* s,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MIN, a, s, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vs_min_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_min_padded_l1(const void* a, const void* s,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MIN, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vs_min_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vs_min_auto_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_MIN, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vs_min_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_min_padded_auto_l1(const void* a, const void* s,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_MIN, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Maximum
//------------------------------------------------------------------------------

/**
 * @brief c[i] = max(a[i], *s) for i in [0, n), on the calling core.
 * @param a Input vector.
 * @param s The scalar: one element of the precision.
 * @param c Output vector; may equal a.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a and c are in L1, eight-byte aligned, and cover n elements.
 * @note NaNs and signed zeros follow the min and max of the FP backend;
 *       nothing is rounded.
 */
SNRT_VEC_INLINE bool snrt_vs_max_core_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MAX, a, s, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vs_max_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_max_l1(const void* a, const void* s, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MAX, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vs_max_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_max_padded_core_l1(const void* a, const void* s,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MAX, a, s, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vs_max_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vs_max_padded_l1(const void* a, const void* s,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vs_impl(SNRT_VS_MAX, a, s, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vs_max_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vs_max_auto_l1(const void* a, const void* s, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_MAX, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vs_max_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vs_max_padded_auto_l1(const void* a, const void* s,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vs_auto_impl(SNRT_VS_MAX, SNRT_VEC_COST_SIMPLE, a, s, c, n,
                             precision, true);
}
