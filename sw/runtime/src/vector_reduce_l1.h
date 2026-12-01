/**
 * @file
 * @brief Dot product of two vectors in L1.
 * @details Six functions, as for the element-wise operations:
 *          - snrt_dot_core_l1: on the calling core;
 *          - snrt_dot_l1: on the eight compute cores, with a scratch buffer
 *            for their partial results (snrt_vec_reduce_scratch_bytes());
 *          - snrt_dot_auto_l1: on core 0 alone or on the eight cores, chosen
 *            by the length (snrt_vec_min_words_multicore());
 *          - snrt_dot_padded_core_l1, _padded_l1 and _padded_auto_l1: the
 *            same, for buffers the caller has padded to whole words, the
 *            padding being zero in at least one vector.
 *
 *          Common rules:
 *          - a and b are in L1 and eight-byte aligned; result is naturally
 *            aligned, and only its element is written;
 *          - SSR is disabled on entry; the current rounding mode is used;
 *          - on return, the result is stored; with the eight-core and auto
 *            functions, it is visible to every core;
 *          - every core of the cluster calls the eight-core and auto functions
 *            with the same arguments, the DMA core included: they contain
 *            barriers;
 *          - give the precision and the accumulation as compile-time
 *            constants: run-time values work, but inline the code of every
 *            configuration;
 *          - the additions are not in sequential order (four accumulators per
 *            core, then the lanes, then the cores as a tree): the result can
 *            differ in the last bits, and depends on the number of cores.
 *
 *          Accumulation (snrt_acc_t), in the precision of the data or one step
 *          wider with the expanding instructions:
 *
 *          | data | SNRT_ACC_SAME | SNRT_ACC_WIDE                       |
 *          | ---- | ------------- | ----------------------------------- |
 *          | FP64 | FP64          | not supported                       |
 *          | FP32 | FP32          | not supported                       |
 *          | FP16 | FP16          | FP32                                |
 *          | FP8  | FP8           | FP16, lanes combined in FP32; FP32  |
 *
 *          The result has the precision of snrt_dot_result_precision().
 *
 *          Layout, eight cores: to avoid bank conflicts, put b a multiple of 8
 *          words (ideally 16) after a.
 */

#pragma once

#include "snitch_cluster_cfg.h"
#include "sync_decls.h"
#include "vector_common.h"

//==============================================================================
// Implementation
//==============================================================================

/**
 * @brief Precision in which the products are accumulated.
 */
typedef enum {
    SNRT_ACC_SAME,  ///< the precision of the data
    SNRT_ACC_WIDE   ///< the next wider precision, with expanding instructions
} snrt_acc_t;

/**
 * @brief Whether the dot product exists for @p precision and @p acc (see the
 *        table in the file description).
 */
SNRT_VEC_INLINE bool snrt_dot_supported(precision_t precision, snrt_acc_t acc) {
    if (!snrt_vec_is_valid_precision(precision)) return false;
    if (acc == SNRT_ACC_WIDE) return precision == FP16 || precision == FP8;
    return acc == SNRT_ACC_SAME;
}

/**
 * @brief Precision of the result of a dot product.
 * @pre snrt_dot_supported(precision, acc).
 */
SNRT_VEC_INLINE precision_t snrt_dot_result_precision(precision_t precision,
                                                      snrt_acc_t acc) {
    return acc == SNRT_ACC_WIDE ? FP32 : precision;
}

// Words per iteration of the main loop, one accumulator each: the multiply-add
// latency is hidden by that many independent accumulations. Must match the
// instructions of SNRT_DOT_LOOP_GROUPS_ASM and SNRT_DOT_LOOP_GROUPS_FP64_ASM.
#define SNRT_DOT_UNROLL 4

// Four independent accumulators, a0 ... a3, one per hardware-loop instruction.
// groups > 0.
#define SNRT_DOT_LOOP_GROUPS_ASM(instruction, groups, a0, a1, a2, a3)        \
    asm volatile(                                                            \
        "frep.o %[n_frep], 4, 0, 0 \n"                                       \
        instruction " %[a0], ft0, ft1 \n"                                    \
        instruction " %[a1], ft0, ft1 \n"                                    \
        instruction " %[a2], ft0, ft1 \n"                                    \
        instruction " %[a3], ft0, ft1 \n"                                    \
        : [ a0 ] "+f"(a0), [ a1 ] "+f"(a1), [ a2 ] "+f"(a2), [ a3 ] "+f"(a3) \
        : [ n_frep ] "r"(groups - 1)                                         \
        : "ft0", "ft1", "ft2", "memory")

// The words that do not fill a group of four, one per iteration, into a0.
// rem > 0.
#define SNRT_DOT_LOOP_REST_ASM(instruction, rem, a0) \
    asm volatile(                                    \
        "frep.o %[n_frep], 1, 0, 0 \n"               \
        instruction " %[a0], ft0, ft1 \n"            \
        : [ a0 ] "+f"(a0)                            \
        : [ n_frep ] "r"(rem - 1)                    \
        : "ft0", "ft1", "ft2", "memory")

// One word, without streaming: a0 = instruction(*in0, *in1, a0).
#define SNRT_DOT_WORD_ASM(instruction, in0, in1, a0)            \
    do {                                                        \
        double x_, y_;                                          \
        asm volatile(                                           \
            "fld %[x], 0(%[in0]) \n"                            \
            "fld %[y], 0(%[in1]) \n"                            \
            instruction " %[a0], %[x], %[y] \n"                 \
            : [ a0 ] "+f"(a0), [ x ] "=&f"(x_), [ y ] "=&f"(y_) \
            : [ in0 ] "r"(in0), [ in1 ] "r"(in1)                \
            : "memory");                                        \
    } while (0)

// The same in FP64: a fused multiply-add into its fourth operand.
#define SNRT_DOT_WORD_FP64_ASM(in0, in1, a0)                    \
    do {                                                        \
        double x_, y_;                                          \
        asm volatile(                                           \
            "fld %[x], 0(%[in0]) \n"                            \
            "fld %[y], 0(%[in1]) \n"                            \
            "fmadd.d %[a0], %[x], %[y], %[a0] \n"               \
            : [ a0 ] "+f"(a0), [ x ] "=&f"(x_), [ y ] "=&f"(y_) \
            : [ in0 ] "r"(in0), [ in1 ] "r"(in1)                \
            : "memory");                                        \
    } while (0)

// FP64: the fused multiply-add accumulates into its fourth operand.
#define SNRT_DOT_LOOP_GROUPS_FP64_ASM(groups, a0, a1, a2, a3)                \
    asm volatile(                                                            \
        "frep.o %[n_frep], 4, 0, 0 \n"                                       \
        "fmadd.d %[a0], ft0, ft1, %[a0] \n"                                  \
        "fmadd.d %[a1], ft0, ft1, %[a1] \n"                                  \
        "fmadd.d %[a2], ft0, ft1, %[a2] \n"                                  \
        "fmadd.d %[a3], ft0, ft1, %[a3] \n"                                  \
        : [ a0 ] "+f"(a0), [ a1 ] "+f"(a1), [ a2 ] "+f"(a2), [ a3 ] "+f"(a3) \
        : [ n_frep ] "r"(groups - 1)                                         \
        : "ft0", "ft1", "ft2", "memory")

#define SNRT_DOT_LOOP_REST_FP64_ASM(rem, a0) \
    asm volatile(                            \
        "frep.o %[n_frep], 1, 0, 0 \n"       \
        "fmadd.d %[a0], ft0, ft1, %[a0] \n"  \
        : [ a0 ] "+f"(a0)                    \
        : [ n_frep ] "r"(rem - 1)            \
        : "ft0", "ft1", "ft2", "memory")

// dst = dst + src (the accumulators are combined in the accumulator format).
#define SNRT_DOT_ADD_ASM(instruction, dst, src)     \
    asm volatile(instruction " %[d], %[d], %[s] \n" \
                 : [ d ] "+f"(dst)                  \
                 : [ s ] "f"(src))

// d = instruction(d, s): the reductions of the lanes of a word (vfsum,
// vfsumex), where d is a zeroed accumulator.
#define SNRT_DOT_LANES_ASM(instruction, d, s) \
    asm volatile(instruction " %[d], %[s] \n" \
                 : [ d ] "+f"(d)              \
                 : [ s ] "f"(s))

// Store the low element of a register, with a store of exactly its size.
#define SNRT_DOT_STORE_ASM(instruction, value, result) \
    asm volatile(instruction " %[v], 0(%[p]) \n"       \
                 :                                     \
                 : [ v ] "f"(value), [ p ] "r"(result) \
                 : "memory")

/**
 * @brief Add two accumulators of the given accumulator precision:
 *        dst = dst + src, in every lane.
 */
SNRT_VEC_INLINE void snrt_dot_add(precision_t acc_precision, double* dst_p,
                                  double src) {
    double dst = *dst_p;
    SNRT_VEC_ASM_BY_PRECISION(acc_precision, SNRT_DOT_ADD_ASM, "fadd.d",
                              "vfadd.s", "vfadd.h", "vfadd.b", dst, src);
    *dst_p = dst;
}

/**
 * @brief Store the element in the low bits of @p value at @p result, with a
 *        store of exactly its size.
 */
SNRT_VEC_INLINE void snrt_dot_store(precision_t precision, void* result,
                                    double value) {
    SNRT_VEC_ASM_BY_PRECISION(precision, SNRT_DOT_STORE_ASM, "fsd", "fsw",
                              "fsh", "fsb", value, result);
}

/**
 * @brief Sum the lanes of an accumulator word into one element, in the low
 *        bits of the returned register.
 * @details Each vfsum adds adjacent lanes (the result lane j is the sum of
 *          lanes 2j and 2j + 1), so a word of 2^k lanes takes k steps. The
 *          expanding sum, used for FP8 with wide accumulation, goes from FP16
 *          lanes to FP32 lanes, and one more step finishes it.
 */
SNRT_VEC_INLINE double snrt_dot_lanes(precision_t precision, snrt_acc_t acc,
                                      double a0) {
    double d = 0.0, s = a0;
    if (precision == FP64) return a0;
    if (acc == SNRT_ACC_WIDE && precision == FP8) {
        SNRT_DOT_LANES_ASM("vfsumex.s.h", d,
                           s);  // 4 FP16 lanes -> 2 FP32 lanes
        s = d;
        d = 0.0;
        SNRT_DOT_LANES_ASM("vfsum.s", d, s);
        return d;
    }
    switch (acc == SNRT_ACC_WIDE ? FP32 : precision) {
        case FP32:  // 2 lanes
            SNRT_DOT_LANES_ASM("vfsum.s", d, s);
            break;
        case FP16:  // 4 lanes
            SNRT_DOT_LANES_ASM("vfsum.h", d, s);
            s = d;
            d = 0.0;
            SNRT_DOT_LANES_ASM("vfsum.h", d, s);
            break;
        case FP8:  // 8 lanes
            SNRT_DOT_LANES_ASM("vfsum.b", d, s);
            s = d;
            d = 0.0;
            SNRT_DOT_LANES_ASM("vfsum.b", d, s);
            s = d;
            d = 0.0;
            SNRT_DOT_LANES_ASM("vfsum.b", d, s);
            break;
        default:
            break;
    }
    return d;
}

/**
 * @brief Hardware loops of the dot product over two streams, into the four
 *        accumulators.
 */
SNRT_VEC_INLINE void snrt_dot_loop(precision_t precision, snrt_acc_t acc,
                                   size_t words, double* a0_p, double* a1_p,
                                   double* a2_p, double* a3_p) {
    double a0 = *a0_p, a1 = *a1_p, a2 = *a2_p, a3 = *a3_p;
    const size_t groups = words / SNRT_DOT_UNROLL;
    const size_t rem = words % SNRT_DOT_UNROLL;
    if (precision == FP64) {
        if (groups > 0) SNRT_DOT_LOOP_GROUPS_FP64_ASM(groups, a0, a1, a2, a3);
        if (rem > 0) SNRT_DOT_LOOP_REST_FP64_ASM(rem, a0);
    } else if (acc == SNRT_ACC_WIDE && precision == FP16) {
        if (groups > 0)
            SNRT_DOT_LOOP_GROUPS_ASM("vfdotpex.s.h", groups, a0, a1, a2, a3);
        if (rem > 0) SNRT_DOT_LOOP_REST_ASM("vfdotpex.s.h", rem, a0);
    } else if (acc == SNRT_ACC_WIDE && precision == FP8) {
        if (groups > 0)
            SNRT_DOT_LOOP_GROUPS_ASM("vfdotpex.h.b", groups, a0, a1, a2, a3);
        if (rem > 0) SNRT_DOT_LOOP_REST_ASM("vfdotpex.h.b", rem, a0);
    } else if (precision == FP32) {
        if (groups > 0)
            SNRT_DOT_LOOP_GROUPS_ASM("vfmac.s", groups, a0, a1, a2, a3);
        if (rem > 0) SNRT_DOT_LOOP_REST_ASM("vfmac.s", rem, a0);
    } else if (precision == FP16) {
        if (groups > 0)
            SNRT_DOT_LOOP_GROUPS_ASM("vfmac.h", groups, a0, a1, a2, a3);
        if (rem > 0) SNRT_DOT_LOOP_REST_ASM("vfmac.h", rem, a0);
    } else {
        if (groups > 0)
            SNRT_DOT_LOOP_GROUPS_ASM("vfmac.b", groups, a0, a1, a2, a3);
        if (rem > 0) SNRT_DOT_LOOP_REST_ASM("vfmac.b", rem, a0);
    }
    *a0_p = a0;
    *a1_p = a1;
    *a2_p = a2;
    *a3_p = a3;
}

/**
 * @brief One word, without streaming: a0 = a0 + (in0 . in1) in the lanes.
 */
SNRT_VEC_INLINE void snrt_dot_word(precision_t precision, snrt_acc_t acc,
                                   const void* in0, const void* in1,
                                   double* a0_p) {
    double a0 = *a0_p;
    if (precision == FP64) {
        SNRT_DOT_WORD_FP64_ASM(in0, in1, a0);
    } else if (acc == SNRT_ACC_WIDE && precision == FP16) {
        SNRT_DOT_WORD_ASM("vfdotpex.s.h", in0, in1, a0);
    } else if (acc == SNRT_ACC_WIDE && precision == FP8) {
        SNRT_DOT_WORD_ASM("vfdotpex.h.b", in0, in1, a0);
    } else if (precision == FP32) {
        SNRT_DOT_WORD_ASM("vfmac.s", in0, in1, a0);
    } else if (precision == FP16) {
        SNRT_DOT_WORD_ASM("vfmac.h", in0, in1, a0);
    } else if (precision == FP8) {
        SNRT_DOT_WORD_ASM("vfmac.b", in0, in1, a0);
    }
    *a0_p = a0;
}

/**
 * @brief Add the products of @p words words, @p stride_bytes apart, to the
 *        accumulators: streamed with FREP, word by word into a0 without.
 */
SNRT_VEC_INLINE void snrt_dot_words(precision_t precision, snrt_acc_t acc,
                                    const void* a, const void* b, size_t words,
                                    size_t stride_bytes, double* a0_p,
                                    double* a1_p, double* a2_p, double* a3_p) {
#ifdef SNRT_SUPPORTS_FREP
    snrt_vec_stream_init_2in(a, b, words, stride_bytes);
    snrt_dot_loop(precision, acc, words, a0_p, a1_p, a2_p, a3_p);
    snrt_vec_stream_deinit();
#else
    (void)a1_p, (void)a2_p, (void)a3_p;
    for (size_t i = 0; i < words; ++i)
        snrt_dot_word(precision, acc, (const uint8_t*)a + i * stride_bytes,
                      (const uint8_t*)b + i * stride_bytes, a0_p);
#endif
}

#undef SNRT_DOT_UNROLL
#undef SNRT_DOT_LOOP_GROUPS_ASM
#undef SNRT_DOT_LOOP_REST_ASM
#undef SNRT_DOT_WORD_ASM
#undef SNRT_DOT_WORD_FP64_ASM
#undef SNRT_DOT_LOOP_GROUPS_FP64_ASM
#undef SNRT_DOT_LOOP_REST_FP64_ASM
#undef SNRT_DOT_ADD_ASM
#undef SNRT_DOT_LANES_ASM
#undef SNRT_DOT_STORE_ASM

/**
 * @brief Dot product of one core's part, stored at @p result: @p words whole
 *        words, @p stride_bytes apart, plus the partial word at @p tail_a and
 *        @p tail_b if @p tail_bytes > 0.
 * @details The partial word is loaded into zero-padded words
 *          (snrt_vec_tail_load()): its padding lanes must add zero to the sum.
 */
SNRT_VEC_INLINE void snrt_dot_slice(const void* a, const void* b, void* result,
                                    size_t words, size_t stride_bytes,
                                    const void* tail_a, const void* tail_b,
                                    size_t tail_bytes, precision_t precision,
                                    snrt_acc_t acc) {
    // Accumulator precision: the data, or the next wider one.
    const precision_t acc_precision =
        (acc == SNRT_ACC_WIDE) ? (precision == FP16 ? FP32 : FP16) : precision;

    // Zero is all-zero bits in every format.
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;

    if (words > 0)
        snrt_dot_words(precision, acc, a, b, words, stride_bytes, &a0, &a1, &a2,
                       &a3);

    if (tail_bytes > 0) {
        uint64_t in0, in1;
        snrt_vec_tail_load(&in0, tail_a, tail_bytes);
        snrt_vec_tail_load(&in1, tail_b, tail_bytes);
        snrt_dot_word(precision, acc, &in0, &in1, &a0);
    }

    // Combine the four accumulators, then the lanes.
    snrt_dot_add(acc_precision, &a0, a1);
    snrt_dot_add(acc_precision, &a2, a3);
    snrt_dot_add(acc_precision, &a0, a2);
    const double value = snrt_dot_lanes(precision, acc, a0);

    snrt_dot_store(snrt_dot_result_precision(precision, acc), result, value);
    snrt_fpu_fence();
}

/**
 * @brief Add the eight partial results in @p slots (one word per core, the
 *        value in the low lane, the rest zero) and store the sum at @p result.
 * @details As a tree: the first level is four independent additions, so only
 *          three additions wait for each other. Waits for the FPU, so the
 *          result is stored on return.
 */
SNRT_VEC_INLINE void snrt_dot_combine8(const uint64_t* slots,
                                       precision_t precision, void* result) {
    double p0, p1, p2, p3, p4, p5, p6, p7;
    asm volatile(
        "fld %0, 0(%8) \n fld %1, 8(%8) \n fld %2, 16(%8) \n"
        "fld %3, 24(%8) \n fld %4, 32(%8) \n fld %5, 40(%8) \n"
        "fld %6, 48(%8) \n fld %7, 56(%8) \n"
        : "=&f"(p0), "=&f"(p1), "=&f"(p2), "=&f"(p3), "=&f"(p4), "=&f"(p5),
          "=&f"(p6), "=&f"(p7)
        : "r"(slots)
        : "memory");
    snrt_dot_add(precision, &p0, p1);
    snrt_dot_add(precision, &p2, p3);
    snrt_dot_add(precision, &p4, p5);
    snrt_dot_add(precision, &p6, p7);
    snrt_dot_add(precision, &p0, p2);
    snrt_dot_add(precision, &p4, p6);
    snrt_dot_add(precision, &p0, p4);
    snrt_dot_store(precision, result, p0);
    snrt_fpu_fence();
}

static_assert(SNRT_VEC_COMPUTE_CORES == 8,
              "the combine function is written for eight cores");

/**
 * @brief Implementation of every dot function, for core @p core of
 *        2^@p cores_log2 (one core alone: 0, 0).
 * @details Core c takes the words c, c + cores, ...
 *          (snrt_vec_split_interleaved()); the partial word goes to
 *          snrt_vec_tail_owner(). With @p padded, the partial word is computed
 *          whole, as a full word. On one core, the result is stored directly.
 *          On several, each core stores its part in its slot of @p scratch;
 *          after a barrier, core 0 adds them (snrt_dot_combine8()), and a
 *          second barrier makes the result visible to every core. A core
 *          outside the range (the DMA core) only takes part in the barriers.
 * @note With constant core, cores_log2 and padded, the code folds.
 */
SNRT_VEC_INLINE bool snrt_dot_impl(const void* a, const void* b, void* result,
                                   void* scratch, size_t n,
                                   precision_t precision, snrt_acc_t acc,
                                   size_t core, size_t cores_log2,
                                   bool padded) {
    if (!snrt_dot_supported(precision, acc)) return false;

    const size_t lanes_log2 = snrt_vec_lanes_log2(precision);
    const size_t words =
        (n + (padded ? ((size_t)1 << lanes_log2) - 1 : 0)) >> lanes_log2;
    const size_t tail = padded ? 0 : n & (((size_t)1 << lanes_log2) - 1);
    const bool multi = cores_log2 != 0;
    uint64_t* slots = (uint64_t*)scratch;

    if (core < ((size_t)1 << cores_log2)) {
        // Words core, core + cores, ... below `words`.
        const size_t count =
            snrt_vec_split_interleaved(words, core, cores_log2);
        const size_t tail_bytes =
            tail > 0 && snrt_vec_tail_owner(words, cores_log2) == core
                ? tail * (size_t)precision
                : 0;
        const size_t tail_offset = words * sizeof(uint64_t);
        const size_t offset = core * sizeof(uint64_t);
        void* out = result;
        if (multi) {
            // The combine adds whole words lane by lane: zero the slot first.
            ((volatile uint32_t*)&slots[core])[0] = 0;
            ((volatile uint32_t*)&slots[core])[1] = 0;
            out = &slots[core];
        }
        snrt_dot_slice(
            (const uint8_t*)a + offset, (const uint8_t*)b + offset, out, count,
            sizeof(uint64_t) << cores_log2, (const uint8_t*)a + tail_offset,
            (const uint8_t*)b + tail_offset, tail_bytes, precision, acc);
    }
    if (!multi) return true;

    snrt_cluster_hw_barrier();
    if (core == 0)
        snrt_dot_combine8(slots, snrt_dot_result_precision(precision, acc),
                          result);
    snrt_cluster_hw_barrier();
    return true;
}

/**
 * @brief Implementation of the _auto functions: snrt_dot_impl() on eight cores
 *        if @p multi, else on core 0 alone followed by a barrier, so that the
 *        result is visible to every core as with eight cores.
 */
SNRT_VEC_INLINE bool snrt_dot_auto_run(const void* a, const void* b,
                                       void* result, void* scratch, size_t n,
                                       precision_t precision, snrt_acc_t acc,
                                       bool multi, bool padded) {
    const size_t core = snrt_vec_core_idx();
    if (multi)
        return snrt_dot_impl(a, b, result, scratch, n, precision, acc, core,
                             SNRT_VEC_COMPUTE_CORES_LOG2, padded);
    // Unsupported: every core returns before the barrier, as with eight cores.
    if (!snrt_dot_supported(precision, acc)) return false;
    if (core == 0)
        snrt_dot_impl(a, b, result, scratch, n, precision, acc, 0, 0, padded);
    snrt_cluster_hw_barrier();
    return true;
}

//==============================================================================
// Public functions
//==============================================================================

/**
 * @brief Bytes of scratch memory that the eight-core and auto functions need.
 */
SNRT_VEC_INLINE size_t snrt_vec_reduce_scratch_bytes() {
    return SNRT_VEC_COMPUTE_CORES * sizeof(uint64_t);
}

/**
 * @brief result = sum of a[i] * b[i] for i in [0, n), on the calling core.
 * @param a First vector.
 * @param b Second vector.
 * @param result Where the result is written: one element of
 *               snrt_dot_result_precision().
 * @param n Number of elements.
 * @param precision FP64, FP32, FP16 or FP8.
 * @param acc Accumulation (see the file description).
 * @return False if the dot product does not exist for precision and acc
 *         (snrt_dot_supported()).
 * @pre a and b are in L1, eight-byte aligned, and cover n elements.
 */
SNRT_VEC_INLINE bool snrt_dot_core_l1(const void* a, const void* b,
                                      void* result, size_t n,
                                      precision_t precision, snrt_acc_t acc) {
    return snrt_dot_impl(a, b, result, NULL, n, precision, acc, 0, 0, false);
}

/**
 * @brief Like snrt_dot_core_l1(), on the eight compute cores.
 * @param scratch At least snrt_vec_reduce_scratch_bytes() bytes of L1,
 *                eight-byte aligned, for the partial results (overwritten).
 */
SNRT_VEC_INLINE bool snrt_dot_l1(const void* a, const void* b, void* result,
                                 void* scratch, size_t n, precision_t precision,
                                 snrt_acc_t acc) {
    return snrt_dot_impl(a, b, result, scratch, n, precision, acc,
                         snrt_vec_core_idx(), SNRT_VEC_COMPUTE_CORES_LOG2,
                         false);
}

/**
 * @brief Like snrt_dot_l1(), on one core or eight, chosen by the vec length.
 */
SNRT_VEC_INLINE bool snrt_dot_auto_l1(const void* a, const void* b,
                                      void* result, void* scratch, size_t n,
                                      precision_t precision, snrt_acc_t acc) {
    return snrt_dot_auto_run(
        a, b, result, scratch, n, precision, acc,
        snrt_vec_use_multicore(SNRT_VEC_COST_DOT, n, precision, false), false);
}

/**
 * @brief Like snrt_dot_core_l1(), on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_dot_padded_core_l1(const void* a, const void* b,
                                             void* result, size_t n,
                                             precision_t precision,
                                             snrt_acc_t acc) {
    return snrt_dot_impl(a, b, result, NULL, n, precision, acc, 0, 0, true);
}

/**
 * @brief Like snrt_dot_padded_core_l1(), on the eight compute cores.
 */
SNRT_VEC_INLINE bool snrt_dot_padded_l1(const void* a, const void* b,
                                        void* result, void* scratch, size_t n,
                                        precision_t precision,
                                        snrt_acc_t acc) {
    return snrt_dot_impl(a, b, result, scratch, n, precision, acc,
                         snrt_vec_core_idx(), SNRT_VEC_COMPUTE_CORES_LOG2,
                         true);
}

/**
 * @brief Like snrt_dot_auto_l1(), on padded buffers.
 */
SNRT_VEC_INLINE bool snrt_dot_padded_auto_l1(const void* a, const void* b,
                                             void* result, void* scratch,
                                             size_t n, precision_t precision,
                                             snrt_acc_t acc) {
    return snrt_dot_auto_run(
        a, b, result, scratch, n, precision, acc,
        snrt_vec_use_multicore(SNRT_VEC_COST_DOT, n, precision, true), true);
}
