/**
 * @file
 * @brief Shared helpers for the Snitch vector operations (vector_*.h).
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
 * @brief Inlining of the helpers and of the dot product, always.
 * @details When the precision and the mode are constants at the call site, the
 *          choices made on them in the code disappear, and the result is as
 *          good as a function written for that precision. When they are
 *          run-time values, the code is inlined with the choices in it.
 */
#define SNRT_VEC_INLINE static inline __attribute__((always_inline))

/**
 * @brief Number of compute cores of the cluster, as a compile-time constant,
 *        from the cluster configuration. Same value as
 *        snrt_cluster_compute_core_num().
 * @details The runtime functions (snrt_cluster_core_idx() and the like) are
 *          defined inline in team.h, which snrt.h includes. This header does
 *          not include snrt.h (the runtime headers avoid including it, to
 *          prevent circular includes), so it only sees their declarations when
 *          it is included first; then each use would be a call to the
 *          out-of-line copy, and the core count would not be a constant. The
 *          helpers below do not depend on the include order.
 */
#define SNRT_VEC_COMPUTE_CORES \
    (SNRT_CLUSTER_CORE_NUM - SNRT_CLUSTER_DM_CORE_NUM)

/**
 * @brief Base-2 logarithm of SNRT_VEC_COMPUTE_CORES: the multicore functions
 *        split the words with shifts and masks, so the number of compute cores
 *        must be a power of two (eight in the current configuration).
 */
#define SNRT_VEC_COMPUTE_CORES_LOG2 3
static_assert(SNRT_VEC_COMPUTE_CORES == (1 << SNRT_VEC_COMPUTE_CORES_LOG2),
              "the multicore vector functions are written for eight cores");

/**
 * @brief Index of the calling core within the cluster (0 ... cores - 1),
 *        read from the hart id. Same value as snrt_cluster_core_idx().
 * @details With a single cluster, the index is the hart id minus the first
 *          hart id; with several clusters, it is taken modulo the number of
 *          cores of a cluster (a constant, so a multiplication, not a
 *          division).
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
 * @brief True on the compute cores (not on the DMA core). Same value as
 *        snrt_is_compute_core().
 */
SNRT_VEC_INLINE bool snrt_vec_is_compute_core() {
    return snrt_vec_core_idx() < SNRT_VEC_COMPUTE_CORES;
}

/**
 * @brief Check that a precision is one of FP64, FP32, FP16 or FP8.
 */
SNRT_VEC_INLINE bool snrt_vec_precision_valid(precision_t precision) {
    return precision == FP64 || precision == FP32 || precision == FP16 ||
           precision == FP8;
}

/**
 * @brief Base-2 logarithm of snrt_vec_lanes(): FP64 = 0, FP32 = 1, FP16 = 2,
 *        FP8 = 3.
 * @details Comparisons, no table: constant data is linked into L3, and a load
 *          from it stalls about ten cycles. Folds to a constant when the
 *          precision is known at compile time.
 * @pre The precision is valid (see snrt_vec_precision_valid()).
 */
SNRT_VEC_INLINE unsigned snrt_vec_lanes_log2(precision_t precision) {
    return precision == FP64 ? 0u : precision == FP32 ? 1u
                                  : precision == FP16 ? 2u : 3u;
}

/**
 * @brief Number of elements of a given precision in one 64-bit word: 1, 2, 4
 *        or 8. A power of two, so a vector of n elements has
 *        n >> snrt_vec_lanes_log2() whole words and n & (lanes - 1) elements
 *        left over, without any division.
 * @pre The precision is valid (see snrt_vec_precision_valid()).
 */
SNRT_VEC_INLINE size_t snrt_vec_lanes(precision_t precision) {
    return (size_t)1 << snrt_vec_lanes_log2(precision);
}

/**
 * @brief Classes of element-wise operations with the same crossover between
 *        one core and eight cores.
 * @details Eight cores cost a few cycles more than one for the set-up, and
 *          save (words per core) * (cycles per word of the operation); the
 *          length where they start to pay depends on the cycles per word.
 */
typedef enum {
    SNRT_VEC_COST_SIMPLE,  // add, sub, mul, min, max: one cycle per word
    SNRT_VEC_COST_DIV,     // division: several cycles per word
    SNRT_VEC_COST_AXPY     // axpy: one cycle per word in FP64, two when packed
} snrt_vec_cost_class_t;

/**
 * @brief Length, in 64-bit words, from which the automatic functions use the
 *        eight compute cores instead of one.
 * @details Measured with `vector_*_crossover_latency_l1` (lengths 1 to 24
 *          words, FP64 to FP8, whole and with a partial word, data that is
 *          not zero: division is faster on zeros), after the partial-word
 *          change of 2026-11-25 (see snrt_vec_tail_store()). The value of a
 *          class is the threshold with the fewest cycles lost, summed over all
 *          the measured lengths and precisions of the class, against always
 *          picking the faster of the one-core and eight-core functions. Losses
 *          left (cycles, summed over about 100 lengths): simple ops general
 *          237 (the best value, 20, would save 45 of them: the curve is flat
 *          from 16 to 21), padded 2; division 22 and 0; axpy FP64 0; packed
 *          axpy general 174, padded 9. The general functions are irregular
 *          with a partial word: on eight cores it is done by a core that has
 *          no whole word, for free, while there are fewer than 8 words (a
 *          crossover of 2 to 6 words), and after the whole words of one core
 *          from 8 words on. See paper_notes/ELEMENTWISE_LATENCY.md, section 11.
 */
SNRT_VEC_INLINE size_t snrt_vec_min_words_multicore(snrt_vec_cost_class_t cls,
                                               precision_t precision,
                                               bool padded) {
    if (cls == SNRT_VEC_COST_DIV) return 4;
    if (cls == SNRT_VEC_COST_AXPY) return precision == FP64 ? 13 : 6;
    return padded ? 13 : 16;
}

/**
 * @brief Whether the automatic functions use the eight compute cores (true) or
 *        one core (false) for a vector of n elements.
 * @details True from snrt_vec_min_words_multicore() words. With padded set, n
 *          is a number of words; otherwise a partial last word counts as a
 *          word.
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

/// Base-2 logarithm of the number of cores chosen by snrt_vec_use_multicore():
/// SNRT_VEC_COMPUTE_CORES_LOG2 (eight cores) or 0 (one core).
#define SNRT_VEC_MULTICORE_LOG2(CLS, N, PRECISION, PADDED) \
    (snrt_vec_use_multicore(CLS, N, PRECISION, PADDED)     \
         ? (size_t)SNRT_VEC_COMPUTE_CORES_LOG2             \
         : (size_t)0)

/**
 * @brief Split @p words 64-bit words among @p cores cores, in order.
 * @details Core i gets a contiguous range. The first (words % cores) cores get
 *          one word more than the others, so all words are covered and the
 *          ranges differ in size by at most one word.
 * @param words Total number of words.
 * @param core Index of this core among the participating cores.
 * @param cores Number of participating cores.
 * @param first Output: index of the first word assigned to this core.
 * @param count Output: number of words assigned to this core (may be zero).
 */
SNRT_VEC_INLINE void snrt_vec_split(size_t words, size_t core, size_t cores,
                                  size_t* first, size_t* count) {
    const size_t base = words / cores;
    const size_t rem = words % cores;
    *count = base + (core < rem ? 1 : 0);
    *first = core * base + (core < rem ? core : rem);
}

/**
 * @brief snrt_vec_split() for a number of cores that is a power of two, given
 *        as its base-2 logarithm: shifts and masks, no division.
 * @param words Number of words to divide.
 * @param core Index of the calling core, in [0, 2^cores_log2).
 * @param cores_log2 Base-2 logarithm of the number of cores.
 * @param first Output: index of the first word of the core.
 * @param count Output: number of words of the core.
 */
SNRT_VEC_INLINE void snrt_vec_split_log2(size_t words, size_t core,
                                         size_t cores_log2, size_t* first,
                                         size_t* count) {
    const size_t base = words >> cores_log2;
    const size_t rem = words & (((size_t)1 << cores_log2) - 1);
    *count = base + (core < rem ? 1 : 0);
    *first = core * base + (core < rem ? core : rem);
}

/**
 * @brief Start streaming: SSR data mover 0 reads @p words words from @p src
 *        and data mover 1 writes @p words words to @p dst, with @p stride_bytes
 *        between consecutive words of each.
 * @details The streams are consumed by a hardware loop (frep) that reads ft0
 *          and writes ft1. Call snrt_vec_stream_end() afterwards.
 * @pre words > 0, both pointers are eight-byte aligned and the stride is a
 *      multiple of eight bytes.
 */
SNRT_VEC_INLINE void snrt_vec_stream_begin_strided(const void* src, void* dst,
                                                   size_t words,
                                                   size_t stride_bytes) {
    snrt_ssr_loop_1d(SNRT_SSR_DM0, words, stride_bytes);
    snrt_ssr_loop_1d(SNRT_SSR_DM1, words, stride_bytes);
    snrt_ssr_read(SNRT_SSR_DM0, SNRT_SSR_1D, (void*)src);
    snrt_ssr_write(SNRT_SSR_DM1, SNRT_SSR_1D, dst);
    snrt_ssr_enable();
}

/**
 * @brief snrt_vec_stream_begin_strided() with consecutive words.
 */
SNRT_VEC_INLINE void snrt_vec_stream_begin(const void* src, void* dst,
                                           size_t words) {
    snrt_vec_stream_begin_strided(src, dst, words, sizeof(uint64_t));
}

/**
 * @brief Start streaming: SSR data movers 0 and 1 read @p words words from
 *        @p src0 and @p src1, and data mover 2 writes @p words words to
 *        @p dst, with @p stride_bytes between consecutive words of each.
 * @details The streams are consumed by a hardware loop (frep) that reads ft0
 *          and ft1 and writes ft2. Call snrt_vec_stream_end() afterwards.
 * @pre words > 0, all the pointers are eight-byte aligned and the stride is a
 *      multiple of eight bytes.
 */
SNRT_VEC_INLINE void snrt_vec_stream_begin_2in_strided(const void* src0,
                                                       const void* src1,
                                                       void* dst, size_t words,
                                                       size_t stride_bytes) {
    snrt_ssr_loop_1d(SNRT_SSR_DM_ALL, words, stride_bytes);
    snrt_ssr_read(SNRT_SSR_DM0, SNRT_SSR_1D, (void*)src0);
    snrt_ssr_read(SNRT_SSR_DM1, SNRT_SSR_1D, (void*)src1);
    snrt_ssr_write(SNRT_SSR_DM2, SNRT_SSR_1D, dst);
    snrt_ssr_enable();
}

/**
 * @brief snrt_vec_stream_begin_2in_strided() with consecutive words.
 */
SNRT_VEC_INLINE void snrt_vec_stream_begin_2in(const void* src0,
                                               const void* src1, void* dst,
                                               size_t words) {
    snrt_vec_stream_begin_2in_strided(src0, src1, dst, words,
                                      sizeof(uint64_t));
}

/**
 * @brief Start streaming: SSR data movers 0 and 1 read @p words words from
 *        @p src0 and @p src1, with @p stride_bytes between consecutive words.
 *        Nothing is written.
 * @details The streams are consumed by a hardware loop (frep) that reads ft0
 *          and ft1. Call snrt_vec_stream_end() afterwards.
 * @pre words > 0, both pointers are eight-byte aligned and the stride is a
 *      multiple of eight bytes.
 */
SNRT_VEC_INLINE void snrt_vec_stream_begin_2read_strided(const void* src0,
                                                         const void* src1,
                                                         size_t words,
                                                         size_t stride_bytes) {
    snrt_ssr_loop_1d(SNRT_SSR_DM0, words, stride_bytes);
    snrt_ssr_loop_1d(SNRT_SSR_DM1, words, stride_bytes);
    snrt_ssr_read(SNRT_SSR_DM0, SNRT_SSR_1D, (void*)src0);
    snrt_ssr_read(SNRT_SSR_DM1, SNRT_SSR_1D, (void*)src1);
    snrt_ssr_enable();
}

/**
 * @brief snrt_vec_stream_begin_2read_strided() with consecutive words.
 */
SNRT_VEC_INLINE void snrt_vec_stream_begin_2read(const void* src0,
                                                 const void* src1,
                                                 size_t words) {
    snrt_vec_stream_begin_2read_strided(src0, src1, words, sizeof(uint64_t));
}

// Accesses of a given size through any type, to copy the bytes of the elements.
typedef uint32_t __attribute__((may_alias, aligned(4))) snrt_u32_alias;
typedef uint16_t __attribute__((may_alias, aligned(2))) snrt_u16_alias;

/**
 * @brief The first @p bytes (1 to 7) bytes of a vector's partial last word, in
 *        a word that is otherwise zero, so the partial word can be processed
 *        like a whole one (the dot product: the zero lanes add nothing).
 * @details The whole aligned word is read with two integer loads (the vector
 *          is eight-byte aligned and in L1, so the word exists and reading it
 *          has no effect), the bytes after the vector are masked off, and the
 *          two halves are stored into @p word. No branch: with a constant
 *          precision most of the masks fold (FP32: bytes is always 4). It
 *          replaced a copy of 4, 2 and 1 bytes, each taken if its bit is set
 *          in @p bytes (2026-11-25). No function call: a call to memcpy would
 *          make the whole function non-leaf, and the compiler would then save
 *          and restore a dozen registers at every call, even when there is no
 *          partial word.
 * @param word Output, eight-byte aligned.
 * @param src Pointer to the partial word, eight-byte aligned, in L1.
 * @param bytes Bytes of the partial word that belong to the vector, 1 to 7.
 */
SNRT_VEC_INLINE void snrt_vec_tail_load(uint64_t* word, const void* src,
                                        size_t bytes) {
    const uint32_t lo = ((const snrt_u32_alias*)src)[0];
    const uint32_t hi = ((const snrt_u32_alias*)src)[1];
    const uint32_t bits = (uint32_t)bytes * 8;
    // bits < 32: keep the low `bits` bits of lo; otherwise all of lo and the
    // low bits - 32 of hi.
    const uint32_t lo_mask = bits >= 32 ? ~0u : (1u << bits) - 1;
    const uint32_t hi_mask = bits > 32 ? (1u << (bits - 32)) - 1 : 0u;
    ((snrt_u32_alias*)word)[0] = lo & lo_mask;
    ((snrt_u32_alias*)word)[1] = hi & hi_mask;
}

/**
 * @brief Copy the first @p bytes (0 to 7) bytes of a word to a vector's partial
 *        last word, so that nothing outside the vector is written.
 * @details The element-wise functions compute the partial last word whole:
 *          they read the input words whole, straight from the vectors (no
 *          temporary copy), because the vectors are eight-byte aligned and in
 *          L1, so the whole word exists and reading it has no effect. The lanes
 *          after the n-th element are computed from whatever follows the
 *          vector and thrown away here. The partial word is also computed
 *          BEFORE the whole words: its loads, operation and store to the
 *          temporary word go into the FPU queue, and the integer loads that
 *          read the result back (here) come after the stream, so the FPU
 *          latency of the partial word overlaps the stream set-up instead of
 *          stalling the core. Its instructions must not use ft0 to ft2 (the
 *          stream registers: the streams are turned on while the FPU may still
 *          be executing them), hence the clobbers in the word macros.
 *          Measured (2026-11-25, warm, up to 256 words), against copying the
 *          inputs into zero-padded temporary words after the stream: a call
 *          with a partial word is 17 to 67 cycles faster on one core (median
 *          FP32 22, FP16 33, FP8 36) and 5 to 70 on eight; a call on whole
 *          words 2 to 9 faster (the second fence, SNRT_VEC_FINAL_FENCE()).
 *          The dot product still loads its partial word through
 *          snrt_vec_tail_load(): its sum needs the zeros.
 * @param dst Pointer to the bytes, four-byte aligned.
 * @param word Source, eight-byte aligned.
 */
SNRT_VEC_INLINE void snrt_vec_tail_store(void* dst, const uint64_t* word,
                                         size_t bytes) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)word;
    if (bytes & 4) {
        *(snrt_u32_alias*)d = *(const snrt_u32_alias*)s;
        d += 4;
        s += 4;
    }
    if (bytes & 2) {
        *(snrt_u16_alias*)d = *(const snrt_u16_alias*)s;
        d += 2;
        s += 2;
    }
    if (bytes & 1) *d = *s;
}

/**
 * @brief The fence at the end of an element-wise function, after its last FP
 *        store.
 * @details With FREP it is empty: snrt_vec_stream_end() has already waited for
 *          the stream, and the partial word, if any, is read back from its
 *          temporary word by integer loads, which the core holds until the FP
 *          store to that address has retired (its consistency address queue,
 *          `caq` in snitch.sv). A second fence cost 4 to 5 cycles per call.
 *          Without FREP the words are stored by fsd, which nothing waits for:
 *          a real fence.
 */
#ifdef SNRT_SUPPORTS_FREP
#define SNRT_VEC_FINAL_FENCE() ((void)0)
#else
#define SNRT_VEC_FINAL_FENCE() snrt_fpu_fence()
#endif

/**
 * @brief Wait for the FP pipeline to drain and turn the streams off.
 */
SNRT_VEC_INLINE void snrt_vec_stream_end() {
    snrt_fpu_fence();
    snrt_ssr_disable();
}
