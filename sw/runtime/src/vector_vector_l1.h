/**
 * @file
 * @brief Element-wise vector-vector operations on data in L1: c = a <op> b for
 *        add, sub, mul, div, min and max, and z = alpha * x + y (axpy).
 * @details Each operation comes in six functions:
 *          - snrt_vv_<op>_core_l1: on the calling core;
 *          - snrt_vv_<op>_l1: on the eight compute cores;
 *          - snrt_vv_<op>_auto_l1: on core 0 alone or on the eight cores,
 *            chosen by the length (snrt_vec_min_words_multicore());
 *          - snrt_vv_<op>_padded_core_l1, _padded_l1 and _padded_auto_l1: the
 *            same, with n in words, for buffers the caller has padded to whole
 *            words; the lanes after the last element are computed and stored.
 *
 *          Common rules:
 *          - the pointers are in L1 and eight-byte aligned; the output pointer
 *            may equal an input pointer, otherwise the buffers do not overlap;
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
 *          Layout, eight cores: to avoid bank conflicts, put b 16 words
 *          (modulo 32) after a; c can be anywhere.
 */

#pragma once

#include <string.h>

#include "snitch_cluster_cfg.h"
#include "vector_common.h"
#include "vector_scalar_l1.h"  // snrt_vs_load, to load the scalar of axpy

//==============================================================================
// Implementation, shared by all the operations
//==============================================================================

typedef enum {
    SNRT_VV_ADD,
    SNRT_VV_SUB,
    SNRT_VV_MUL,
    SNRT_VV_DIV,
    SNRT_VV_MIN,
    SNRT_VV_MAX,
} snrt_vv_op_t;

// Hardware loop over three streams: ft2 = instruction(ft0, ft1). ft0 and ft1
// stream the two source vectors and ft2 streams the destination. words > 0.
#define SNRT_VV_LOOP_ASM(instruction, words) \
    asm volatile(                            \
        "frep.o %[n_frep], 1, 0, 0 \n"       \
        instruction " ft2, ft0, ft1 \n"      \
        :                                    \
        : [ n_frep ] "r"(words - 1)          \
        : "ft0", "ft1", "ft2", "memory")

// One word, without streaming: out = instruction(in0, in1).
#define SNRT_VV_WORD_ASM(instruction, in0, in1, out)               \
    do {                                                           \
        double x_, y_, o_;                                         \
        asm volatile(                                              \
            "fld %[x], 0(%[in0]) \n"                               \
            "fld %[y], 0(%[in1]) \n"                               \
            instruction " %[o], %[x], %[y] \n"                     \
            "fsd %[o], 0(%[out]) \n"                               \
            : [ x ] "=&f"(x_), [ y ] "=&f"(y_), [ o ] "=&f"(o_)    \
            : [ in0 ] "r"(in0), [ in1 ] "r"(in1), [ out ] "r"(out) \
            : "ft0", "ft1", "ft2", "memory");                      \
    } while (0)

/**
 * @brief Whether @p op exists for @p precision: all but FP8 division (the FP
 *        backend has no FP8 divider).
 */
SNRT_VEC_INLINE bool snrt_vv_supported(snrt_vv_op_t op, precision_t precision) {
    if (!snrt_vec_is_valid_precision(precision)) return false;
    if (op == SNRT_VV_DIV && precision == FP8) return false;
    return true;
}

/**
 * @brief The FREP loop of @p op over the streams: the scalar instruction for
 *        FP64, the packed one for the other precisions.
 * @pre The streams are set up (snrt_vec_stream_init_2in_1out()); words > 0.
 */
SNRT_VEC_INLINE void snrt_vv_loop(snrt_vv_op_t op, precision_t precision,
                                  size_t words) {
    switch (op) {
        case SNRT_VV_ADD:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_LOOP_ASM, "fadd.d",
                                      "vfadd.s", "vfadd.h", "vfadd.b", words);
            break;
        case SNRT_VV_SUB:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_LOOP_ASM, "fsub.d",
                                      "vfsub.s", "vfsub.h", "vfsub.b", words);
            break;
        case SNRT_VV_MUL:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_LOOP_ASM, "fmul.d",
                                      "vfmul.s", "vfmul.h", "vfmul.b", words);
            break;
        case SNRT_VV_DIV:
            // No FP8 here: vfdiv.b is not supported (see snrt_vv_supported).
            switch (precision) {
                case FP64:
                    SNRT_VV_LOOP_ASM("fdiv.d", words);
                    break;
                case FP32:
                    SNRT_VV_LOOP_ASM("vfdiv.s", words);
                    break;
                case FP16:
                    SNRT_VV_LOOP_ASM("vfdiv.h", words);
                    break;
                default:
                    break;
            }
            break;
        case SNRT_VV_MIN:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_LOOP_ASM, "fmin.d",
                                      "vfmin.s", "vfmin.h", "vfmin.b", words);
            break;
        case SNRT_VV_MAX:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_LOOP_ASM, "fmax.d",
                                      "vfmax.s", "vfmax.h", "vfmax.b", words);
            break;
    }
}

/**
 * @brief out = in0 <op> in1 for one word, without streams. @p out may equal
 *        @p in0 or @p in1.
 */
SNRT_VEC_INLINE void snrt_vv_word(snrt_vv_op_t op, precision_t precision,
                                  const void* in0, const void* in1, void* out) {
    switch (op) {
        case SNRT_VV_ADD:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_WORD_ASM, "fadd.d",
                                      "vfadd.s", "vfadd.h", "vfadd.b", in0, in1,
                                      out);
            break;
        case SNRT_VV_SUB:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_WORD_ASM, "fsub.d",
                                      "vfsub.s", "vfsub.h", "vfsub.b", in0, in1,
                                      out);
            break;
        case SNRT_VV_MUL:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_WORD_ASM, "fmul.d",
                                      "vfmul.s", "vfmul.h", "vfmul.b", in0, in1,
                                      out);
            break;
        case SNRT_VV_DIV:
            // No FP8 here: vfdiv.b is not supported (see snrt_vv_supported).
            switch (precision) {
                case FP64:
                    SNRT_VV_WORD_ASM("fdiv.d", in0, in1, out);
                    break;
                case FP32:
                    SNRT_VV_WORD_ASM("vfdiv.s", in0, in1, out);
                    break;
                case FP16:
                    SNRT_VV_WORD_ASM("vfdiv.h", in0, in1, out);
                    break;
                default:
                    break;
            }
            break;
        case SNRT_VV_MIN:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_WORD_ASM, "fmin.d",
                                      "vfmin.s", "vfmin.h", "vfmin.b", in0, in1,
                                      out);
            break;
        case SNRT_VV_MAX:
            SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_VV_WORD_ASM, "fmax.d",
                                      "vfmax.s", "vfmax.h", "vfmax.b", in0, in1,
                                      out);
            break;
    }
}

/**
 * @brief @p op on @p words words, @p stride_bytes apart: streamed with FREP,
 *        word by word without.
 */
SNRT_VEC_INLINE void snrt_vv_words(snrt_vv_op_t op, precision_t precision,
                                   const void* a, const void* b, void* c,
                                   size_t words, size_t stride_bytes) {
#ifdef SNRT_SUPPORTS_FREP
    snrt_vec_stream_init_2in_1out(a, b, c, words, stride_bytes);
    snrt_vv_loop(op, precision, words);
    snrt_vec_stream_deinit();
#else
    for (size_t i = 0; i < words; ++i)
        snrt_vv_word(op, precision, (const uint8_t*)a + i * stride_bytes,
                     (const uint8_t*)b + i * stride_bytes,
                     (uint8_t*)c + i * stride_bytes);
#endif
}

/**
 * @brief Implementation of every function of this file but axpy, for core
 *        @p core of 2^@p cores_log2 (one core alone: 0, 0).
 * @details Core c takes the words c, c + cores, c + 2*cores, ...
 *          (snrt_vec_split_interleaved()); the partial word goes to
 *          snrt_vec_tail_owner(). With @p padded, n is in words and there is
 *          no partial word. A core outside the range (the DMA core) does
 *          nothing.
 *
 *          The partial word is computed before the stream, from the vectors
 *          into a temporary, so its FPU latency overlaps the stream set-up;
 *          its n elements are stored after the stream (snrt_vec_tail_store()).
 *          Reading the whole word is safe: the vectors are aligned and in L1.
 *          Its instructions must not use ft0 to ft2, which become streams
 *          while they may still execute: hence the clobbers of the word macros.
 * @note With constant core, cores_log2 and padded, the code folds.
 */
SNRT_VEC_INLINE bool snrt_vv_impl(snrt_vv_op_t op, const void* a, const void* b,
                                  void* c, size_t n, precision_t precision,
                                  size_t core, size_t cores_log2,
                                  bool padded) {
    if (!snrt_vv_supported(op, precision)) return false;
    if (core >= ((size_t)1 << cores_log2)) return true;

    const size_t lanes_log2 = snrt_vec_lanes_log2(precision);
    const size_t words = padded ? n : n >> lanes_log2;
    const size_t tail = padded ? 0 : n & (((size_t)1 << lanes_log2) - 1);

    // Words core, core + cores, ... below `words`.
    const size_t count = snrt_vec_split_interleaved(words, core, cores_log2);
    const size_t offset = core * sizeof(uint64_t);
    const size_t stride = sizeof(uint64_t) << cores_log2;

    // No partial word: one test, then the code of the padded functions, which
    // needs no temporary on the stack.
    if (tail == 0) {
        if (count > 0)
            snrt_vv_words(op, precision, (const uint8_t*)a + offset,
                          (const uint8_t*)b + offset, (uint8_t*)c + offset,
                          count, stride);
        snrt_vec_final_fence();
        return true;
    }

    // The partial word first (see above); it is stored after the stream.
    const bool tail_here = snrt_vec_tail_owner(words, cores_log2) == core;
    const size_t tail_offset = words * sizeof(uint64_t);
    uint64_t out;
    if (tail_here)
        snrt_vv_word(op, precision, (const uint8_t*)a + tail_offset,
                     (const uint8_t*)b + tail_offset, &out);

    if (count > 0)
        snrt_vv_words(op, precision, (const uint8_t*)a + offset,
                      (const uint8_t*)b + offset, (uint8_t*)c + offset, count,
                      stride);

    if (tail_here)
        snrt_vec_tail_store((uint8_t*)c + tail_offset, &out,
                            tail * (size_t)precision);
    snrt_vec_final_fence();
    return true;
}

/**
 * @brief Run snrt_vv_impl() on eight cores if @p multi, else on core 0 alone,
 *        with a constant core count, so that it folds.
 */
SNRT_VEC_INLINE bool snrt_vv_auto_run(snrt_vv_op_t op, const void* a,
                                      const void* b, void* c, size_t n,
                                      precision_t precision, bool multi,
                                      bool padded) {
    const size_t core = snrt_vec_core_idx();
    if (multi)
        return snrt_vv_impl(op, a, b, c, n, precision, core,
                            SNRT_VEC_COMPUTE_CORES_LOG2, padded);
    if (core != 0) return snrt_vv_supported(op, precision);
    return snrt_vv_impl(op, a, b, c, n, precision, 0, 0, padded);
}

/**
 * @brief Implementation of the _auto functions: picks one core or eight, then
 *        snrt_vv_auto_run().
 * @details The partial word is tested first: without one, the padded code
 *          runs (n in words), so a whole-word call takes one branch before
 *          the folded code. The choice of cores is the one of the general
 *          function.
 */
SNRT_VEC_INLINE bool snrt_vv_auto_impl(snrt_vv_op_t op,
                                       snrt_vec_cost_class_t cls, const void* a,
                                       const void* b, void* c, size_t n,
                                       precision_t precision, bool padded) {
    const bool multi = snrt_vec_use_multicore(cls, n, precision, padded);
    const size_t lanes_log2 = snrt_vec_lanes_log2(precision);
    if (padded || (n & (((size_t)1 << lanes_log2) - 1)) == 0)
        return snrt_vv_auto_run(op, a, b, c, padded ? n : n >> lanes_log2,
                                precision, multi, true);
    return snrt_vv_auto_run(op, a, b, c, n, precision, multi, false);
}

#undef SNRT_VV_LOOP_ASM
#undef SNRT_VV_WORD_ASM

//==============================================================================
// Public functions
//==============================================================================

//------------------------------------------------------------------------------
// Addition
//------------------------------------------------------------------------------

/**
 * @brief c[i] = a[i] + b[i] for i in [0, n), on the calling core.
 * @param a First input vector.
 * @param b Second input vector.
 * @param c Output vector; may equal a or b.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a, b and c are in L1, eight-byte aligned, and cover n elements.
 */
SNRT_VEC_INLINE bool snrt_vv_add_core_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_ADD, a, b, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vv_add_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_add_l1(const void* a, const void* b, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_ADD, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vv_add_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_add_padded_core_l1(const void* a, const void* b,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vv_impl(SNRT_VV_ADD, a, b, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vv_add_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_add_padded_l1(const void* a, const void* b,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vv_impl(SNRT_VV_ADD, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vv_add_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vv_add_auto_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_ADD, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vv_add_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_add_padded_auto_l1(const void* a, const void* b,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_ADD, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Subtraction
//------------------------------------------------------------------------------

/**
 * @brief c[i] = a[i] - b[i] for i in [0, n), on the calling core.
 * @param a First input vector.
 * @param b Second input vector.
 * @param c Output vector; may equal a or b.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a, b and c are in L1, eight-byte aligned, and cover n elements.
 */
SNRT_VEC_INLINE bool snrt_vv_sub_core_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_SUB, a, b, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vv_sub_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_sub_l1(const void* a, const void* b, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_SUB, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vv_sub_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_sub_padded_core_l1(const void* a, const void* b,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vv_impl(SNRT_VV_SUB, a, b, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vv_sub_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_sub_padded_l1(const void* a, const void* b,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vv_impl(SNRT_VV_SUB, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vv_sub_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vv_sub_auto_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_SUB, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vv_sub_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_sub_padded_auto_l1(const void* a, const void* b,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_SUB, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Multiplication
//------------------------------------------------------------------------------

/**
 * @brief c[i] = a[i] * b[i] for i in [0, n), on the calling core.
 * @param a First input vector.
 * @param b Second input vector.
 * @param c Output vector; may equal a or b.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a, b and c are in L1, eight-byte aligned, and cover n elements.
 */
SNRT_VEC_INLINE bool snrt_vv_mul_core_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MUL, a, b, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vv_mul_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_mul_l1(const void* a, const void* b, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MUL, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vv_mul_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_mul_padded_core_l1(const void* a, const void* b,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MUL, a, b, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vv_mul_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_mul_padded_l1(const void* a, const void* b,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MUL, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vv_mul_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vv_mul_auto_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_MUL, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vv_mul_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_mul_padded_auto_l1(const void* a, const void* b,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_MUL, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Division
//------------------------------------------------------------------------------

/**
 * @brief c[i] = a[i] / b[i] for i in [0, n), on the calling core.
 * @param a Dividend vector.
 * @param b Divisor vector.
 * @param c Output vector; may equal a or b.
 * @param n Number of elements.
 * @param precision FP64, FP32 or FP16 (FP8 has no divider).
 * @return False if the precision is not supported.
 * @pre a, b and c are in L1, eight-byte aligned, and cover n elements.
 */
SNRT_VEC_INLINE bool snrt_vv_div_core_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_DIV, a, b, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vv_div_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_div_l1(const void* a, const void* b, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_DIV, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vv_div_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_div_padded_core_l1(const void* a, const void* b,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vv_impl(SNRT_VV_DIV, a, b, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vv_div_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_div_padded_l1(const void* a, const void* b,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vv_impl(SNRT_VV_DIV, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vv_div_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vv_div_auto_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_DIV, SNRT_VEC_COST_DIV, a, b, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vv_div_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_div_padded_auto_l1(const void* a, const void* b,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_DIV, SNRT_VEC_COST_DIV, a, b, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Minimum
//------------------------------------------------------------------------------

/**
 * @brief c[i] = min(a[i], b[i]) for i in [0, n), on the calling core.
 * @param a First input vector.
 * @param b Second input vector.
 * @param c Output vector; may equal a or b.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a, b and c are in L1, eight-byte aligned, and cover n elements.
 * @note NaNs and signed zeros follow the min and max of the FP backend;
 *       nothing is rounded.
 */
SNRT_VEC_INLINE bool snrt_vv_min_core_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MIN, a, b, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vv_min_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_min_l1(const void* a, const void* b, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MIN, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vv_min_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_min_padded_core_l1(const void* a, const void* b,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MIN, a, b, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vv_min_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_min_padded_l1(const void* a, const void* b,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MIN, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vv_min_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vv_min_auto_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_MIN, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vv_min_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_min_padded_auto_l1(const void* a, const void* b,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_MIN, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// Maximum
//------------------------------------------------------------------------------

/**
 * @brief c[i] = max(a[i], b[i]) for i in [0, n), on the calling core.
 * @param a First input vector.
 * @param b Second input vector.
 * @param c Output vector; may equal a or b.
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre a, b and c are in L1, eight-byte aligned, and cover n elements.
 * @note NaNs and signed zeros follow the min and max of the FP backend;
 *       nothing is rounded.
 */
SNRT_VEC_INLINE bool snrt_vv_max_core_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MAX, a, b, c, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vv_max_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_max_l1(const void* a, const void* b, void* c,
                                    size_t n, precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MAX, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vv_max_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_max_padded_core_l1(const void* a, const void* b,
                                                 void* c, size_t n,
                                                 precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MAX, a, b, c, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vv_max_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_max_padded_l1(const void* a, const void* b,
                                            void* c, size_t n,
                                            precision_t precision) {
    return snrt_vv_impl(SNRT_VV_MAX, a, b, c, n, precision, snrt_vec_core_idx(),
                        SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vv_max_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vv_max_auto_l1(const void* a, const void* b, void* c,
                                         size_t n, precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_MAX, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, false);
}

/**
 * @brief Like snrt_vv_max_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_max_padded_auto_l1(const void* a, const void* b,
                                                void* c, size_t n,
                                                precision_t precision) {
    return snrt_vv_auto_impl(SNRT_VV_MAX, SNRT_VEC_COST_SIMPLE, a, b, c, n,
                             precision, true);
}

//------------------------------------------------------------------------------
// axpy
//------------------------------------------------------------------------------

// axpy has a scalar operand and, in the packed precisions, two instructions
// per word, so it has its own code. Two, because vfmac accumulates into its
// destination and a stream register is read or written, never both: y cannot
// stream in and out of one register. FP64 has fmadd.d, with three separate
// operands.
//
// Each add depends on its multiply: the packed loop issues SNRT_AXPY_UNROLL
// multiplies into separate temporaries, then their adds, to hide the FPU
// latency. SNRT_AXPY_UNROLL must match the instructions of
// SNRT_AXPY_LOOP_GROUPS_ASM.
#define SNRT_AXPY_UNROLL 4

// FP64: ft2 = ft0 * scalar + ft1, one fused instruction per word. words > 0.
#define SNRT_AXPY_LOOP_FP64_ASM(words, scalar)         \
    asm volatile(                                      \
        "frep.o %[n_frep], 1, 0, 0 \n"                 \
        "fmadd.d ft2, ft0, %[s], ft1 \n"               \
        :                                              \
        : [ n_frep ] "r"(words - 1), [ s ] "f"(scalar) \
        : "ft0", "ft1", "ft2", "memory")

// Packed: ft2 = ft0 * scalar + ft1, SNRT_AXPY_UNROLL words per iteration
// through the temporaries ft3 to ft6, groups iterations. groups > 0.
#define SNRT_AXPY_LOOP_GROUPS_ASM(mul, add, groups, scalar)          \
    asm volatile(                                                    \
        "frep.o %[n_frep], 8, 0, 0 \n"                               \
        mul " ft3, ft0, %[s] \n"                                     \
        mul " ft4, ft0, %[s] \n"                                     \
        mul " ft5, ft0, %[s] \n"                                     \
        mul " ft6, ft0, %[s] \n"                                     \
        add " ft2, ft3, ft1 \n"                                      \
        add " ft2, ft4, ft1 \n"                                      \
        add " ft2, ft5, ft1 \n"                                      \
        add " ft2, ft6, ft1 \n"                                      \
        :                                                            \
        : [ n_frep ] "r"(groups - 1), [ s ] "f"(scalar)              \
        : "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "memory")

// Packed: one word per iteration, for the words after the last group. rem > 0.
#define SNRT_AXPY_LOOP_REST_ASM(mul, add, rem, scalar) \
    asm volatile(                                      \
        "frep.o %[n_frep], 2, 0, 0 \n"                 \
        mul " ft3, ft0, %[s] \n"                       \
        add " ft2, ft3, ft1 \n"                        \
        :                                              \
        : [ n_frep ] "r"(rem - 1), [ s ] "f"(scalar)   \
        : "ft0", "ft1", "ft2", "ft3", "memory")

// One word, without streaming: out = scalar * in0 + in1.
#define SNRT_AXPY_WORD_ASM(mul, add, in0, in1, out, scalar)         \
    do {                                                            \
        double x_, y_, t_, o_;                                      \
        asm volatile(                                               \
            "fld %[x], 0(%[in0]) \n"                                \
            "fld %[y], 0(%[in1]) \n"                                \
            mul " %[t], %[x], %[s] \n"                              \
            add " %[o], %[t], %[y] \n"                              \
            "fsd %[o], 0(%[out]) \n"                                \
            : [ x ] "=&f"(x_), [ y ] "=&f"(y_), [ t ] "=&f"(t_),    \
              [ o ] "=&f"(o_)                                       \
            : [ in0 ] "r"(in0), [ in1 ] "r"(in1), [ out ] "r"(out), \
              [ s ] "f"(scalar)                                     \
            : "ft0", "ft1", "ft2", "memory");                       \
    } while (0)

// The same, in FP64 (a fused multiply-add).
#define SNRT_AXPY_WORD_FP64_ASM(in0, in1, out, scalar)              \
    do {                                                            \
        double x_, y_, o_;                                          \
        asm volatile(                                               \
            "fld %[x], 0(%[in0]) \n"                                \
            "fld %[y], 0(%[in1]) \n"                                \
            "fmadd.d %[o], %[x], %[s], %[y] \n"                     \
            "fsd %[o], 0(%[out]) \n"                                \
            : [ x ] "=&f"(x_), [ y ] "=&f"(y_), [ o ] "=&f"(o_)     \
            : [ in0 ] "r"(in0), [ in1 ] "r"(in1), [ out ] "r"(out), \
              [ s ] "f"(scalar)                                     \
            : "ft0", "ft1", "ft2", "memory");                       \
    } while (0)

// Expands ASM(mul, add, ...) with the (multiply, add) instructions of the
// packed precision `precision`, followed by the other arguments.
#define SNRT_AXPY_BY_PACKED_PRECISION(precision, ASM, ...) \
    switch (precision) {                                   \
        case FP32:                                         \
            ASM("vfmul.r.s", "vfadd.s", __VA_ARGS__);      \
            break;                                         \
        case FP16:                                         \
            ASM("vfmul.r.h", "vfadd.h", __VA_ARGS__);      \
            break;                                         \
        case FP8:                                          \
            ASM("vfmul.r.b", "vfadd.b", __VA_ARGS__);      \
            break;                                         \
        default:                                           \
            break;                                         \
    }

/**
 * @brief Run the hardware loops of axpy over the streams.
 * @pre The three streams are set up (snrt_vec_stream_init_2in_1out(x, y, z,
 *      words, stride)) and words > 0.
 */
SNRT_VEC_INLINE void snrt_vv_axpy_loop(precision_t precision, size_t words,
                                       double scalar) {
    if (precision == FP64) {
        SNRT_AXPY_LOOP_FP64_ASM(words, scalar);
        return;
    }
    const size_t groups = words / SNRT_AXPY_UNROLL;
    const size_t rem = words % SNRT_AXPY_UNROLL;
    if (groups > 0)
        SNRT_AXPY_BY_PACKED_PRECISION(precision, SNRT_AXPY_LOOP_GROUPS_ASM,
                                      groups, scalar);
    if (rem > 0)
        SNRT_AXPY_BY_PACKED_PRECISION(precision, SNRT_AXPY_LOOP_REST_ASM, rem,
                                      scalar);
}

/**
 * @brief out = scalar * in0 + in1 for one 64-bit word, without streaming.
 * @param out May equal in1.
 */
SNRT_VEC_INLINE void snrt_vv_axpy_word(precision_t precision, const void* in0,
                                       const void* in1, void* out,
                                       double scalar) {
    if (precision == FP64) {
        SNRT_AXPY_WORD_FP64_ASM(in0, in1, out, scalar);
        return;
    }
    SNRT_AXPY_BY_PACKED_PRECISION(precision, SNRT_AXPY_WORD_ASM, in0, in1, out,
                                  scalar);
}

/**
 * @brief axpy on @p words words, @p stride_bytes apart: streamed with FREP,
 *        word by word without.
 */
SNRT_VEC_INLINE void snrt_vv_axpy_words(precision_t precision, const void* x,
                                        const void* y, void* z, size_t words,
                                        size_t stride_bytes, double scalar) {
#ifdef SNRT_SUPPORTS_FREP
    snrt_vec_stream_init_2in_1out(x, y, z, words, stride_bytes);
    snrt_vv_axpy_loop(precision, words, scalar);
    snrt_vec_stream_deinit();
#else
    for (size_t i = 0; i < words; ++i)
        snrt_vv_axpy_word(precision, (const uint8_t*)x + i * stride_bytes,
                          (const uint8_t*)y + i * stride_bytes,
                          (uint8_t*)z + i * stride_bytes, scalar);
#endif
}

#undef SNRT_AXPY_LOOP_FP64_ASM
#undef SNRT_AXPY_LOOP_GROUPS_ASM
#undef SNRT_AXPY_LOOP_REST_ASM
#undef SNRT_AXPY_WORD_ASM
#undef SNRT_AXPY_WORD_FP64_ASM
#undef SNRT_AXPY_BY_PACKED_PRECISION

/**
 * @brief Implementation of the axpy functions, split as in snrt_vv_impl().
 */
SNRT_VEC_INLINE bool snrt_vv_axpy_impl(const void* alpha, const void* x,
                                       const void* y, void* z, size_t n,
                                       precision_t precision, size_t core,
                                       size_t cores_log2, bool padded) {
    if (!snrt_vec_is_valid_precision(precision)) return false;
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
        snrt_vv_axpy_words(precision, (const uint8_t*)x + offset,
                           (const uint8_t*)y + offset, (uint8_t*)z + offset,
                           count, stride, snrt_vs_load(alpha, precision));
        snrt_vec_final_fence();
        return true;
    }

    const bool tail_here = snrt_vec_tail_owner(words, cores_log2) == core;
    if (count == 0 && !tail_here) return true;

    const double scalar = snrt_vs_load(alpha, precision);

    // The partial word first, as in snrt_vv_impl().
    const size_t tail_offset = words * sizeof(uint64_t);
    uint64_t out;
    if (tail_here)
        snrt_vv_axpy_word(precision, (const uint8_t*)x + tail_offset,
                          (const uint8_t*)y + tail_offset, &out, scalar);

    if (count > 0)
        snrt_vv_axpy_words(precision, (const uint8_t*)x + offset,
                           (const uint8_t*)y + offset, (uint8_t*)z + offset,
                           count, stride, scalar);

    if (tail_here)
        snrt_vec_tail_store((uint8_t*)z + tail_offset, &out,
                            tail * (size_t)precision);
    snrt_vec_final_fence();
    return true;
}

/**
 * @brief As snrt_vv_auto_run(), for snrt_vv_axpy_impl().
 */
SNRT_VEC_INLINE bool snrt_vv_axpy_auto_run(const void* alpha, const void* x,
                                           const void* y, void* z, size_t n,
                                           precision_t precision, bool multi,
                                           bool padded) {
    const size_t core = snrt_vec_core_idx();
    if (multi)
        return snrt_vv_axpy_impl(alpha, x, y, z, n, precision, core,
                                 SNRT_VEC_COMPUTE_CORES_LOG2, padded);
    if (core != 0) return snrt_vec_is_valid_precision(precision);
    return snrt_vv_axpy_impl(alpha, x, y, z, n, precision, 0, 0, padded);
}

/**
 * @brief Implementation of the axpy _auto functions, as snrt_vv_auto_impl().
 */
SNRT_VEC_INLINE bool snrt_vv_axpy_auto_impl(const void* alpha, const void* x,
                                            const void* y, void* z, size_t n,
                                            precision_t precision,
                                            bool padded) {
    const bool multi =
        snrt_vec_use_multicore(SNRT_VEC_COST_AXPY, n, precision, padded);
    const size_t lanes_log2 = snrt_vec_lanes_log2(precision);
    if (padded || (n & (((size_t)1 << lanes_log2) - 1)) == 0)
        return snrt_vv_axpy_auto_run(alpha, x, y, z,
                                     padded ? n : n >> lanes_log2, precision,
                                     multi, true);
    return snrt_vv_axpy_auto_run(alpha, x, y, z, n, precision, multi, false);
}

/**
 * @brief z[i] = alpha * x[i] + y[i] for i in [0, n), on the calling core.
 * @param alpha The scalar: one element of the precision, naturally aligned.
 * @param x Vector multiplied by alpha.
 * @param y Vector added.
 * @param z Output vector; may equal x or y (y for the usual in-place axpy).
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @return False if the precision is not supported.
 * @pre x, y and z are in L1, eight-byte aligned, and cover n elements.
 * @note FP64 is fused (one rounding); the packed precisions round the product,
 *       then the sum.
 */
SNRT_VEC_INLINE bool snrt_vv_axpy_core_l1(const void* alpha, const void* x,
                                          const void* y, void* z, size_t n,
                                          precision_t precision) {
    return snrt_vv_axpy_impl(alpha, x, y, z, n, precision, 0, 0, false);
}

/**
 * @brief Like snrt_vv_axpy_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_axpy_l1(const void* alpha, const void* x,
                                     const void* y, void* z, size_t n,
                                     precision_t precision) {
    return snrt_vv_axpy_impl(alpha, x, y, z, n, precision, snrt_vec_core_idx(),
                             SNRT_VEC_COMPUTE_CORES_LOG2, false);
}

/**
 * @brief Like snrt_vv_axpy_core_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_axpy_padded_core_l1(const void* alpha,
                                                 const void* x, const void* y,
                                                 void* z, size_t n,
                                                 precision_t precision) {
    return snrt_vv_axpy_impl(alpha, x, y, z, n, precision, 0, 0, true);
}

/**
 * @brief Like snrt_vv_axpy_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_vv_axpy_padded_l1(const void* alpha, const void* x,
                                            const void* y, void* z, size_t n,
                                            precision_t precision) {
    return snrt_vv_axpy_impl(alpha, x, y, z, n, precision, snrt_vec_core_idx(),
                             SNRT_VEC_COMPUTE_CORES_LOG2, true);
}

/**
 * @brief Like snrt_vv_axpy_core_l1(), on one core or eight, chosen by the
 *        length.
 */
SNRT_VEC_INLINE bool snrt_vv_axpy_auto_l1(const void* alpha, const void* x,
                                          const void* y, void* z, size_t n,
                                          precision_t precision) {
    return snrt_vv_axpy_auto_impl(alpha, x, y, z, n, precision, false);
}

/**
 * @brief Like snrt_vv_axpy_auto_l1(), with n in words, on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_vv_axpy_padded_auto_l1(const void* alpha,
                                                 const void* x, const void* y,
                                                 void* z, size_t n,
                                                 precision_t precision) {
    return snrt_vv_axpy_auto_impl(alpha, x, y, z, n, precision, true);
}
