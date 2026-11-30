// Cycles of the dot product on one core (snrt_dot_core_l1, called by core 0,
// then a barrier), on eight cores (snrt_dot_l1) and automatic
// (snrt_dot_auto_l1), and of their padded versions, for every precision
// (timing only, not a pass/fail test; the correctness test is
// vector_dot_cores_l1.c). See
// paper_notes/BANK_CONFLICTS.md section 6d.
//
// Constant precision and mode, data in L1, a warm-up call, the mean of REPS
// calls on core 0, all cores calling. Each table has:
//  - rows of a whole number of words (length in 64-bit words): the general
//    function has no partial word there and only carries the tail code unused,
//    so the padded function's gain on these rows is the cost of that code;
//  - rows with a partial last word (words + 1 element, and words + the most
//    elements that still leave the word partial): the general function gets
//    the vector as it is, the padded function gets it padded by the caller to
//    one more word (words + 1). These are the rows that show what padding
//    saves for a vector that needs it.
// The data are 0x3C bytes: normal numbers in every format.

#include "snrt.h"
#include "vector_reduce_l1.h"
#include <stdint.h>
#include <stdio.h>

// Words of the longest vector: 2096, plus one word for the padded vector with
// a partial word.
#define MAXW 2097
#define REPS 8

#define ALLOC(type, count) \
    ((type*)snrt_l1_alloc_cluster_local((count) * sizeof(type), 8))

// Lengths of the timing table, in words.
static const unsigned time_words[] = {
    8,   12,  16,  24,  32,  40,   48,   64,   75,   96,   128, 160,
    192, 256, 333, 384, 512, 700, 768, 1024, 1536, 2048, 2096};
#define N_TIME (sizeof(time_words) / sizeof(time_words[0]))

// One call: MODE 0 one core, 1 eight cores, 2 automatic; the general function
// (n elements) or the padded one (n words). Constants, so that each timed
// function holds only the code of the function it times.
template <precision_t P, snrt_acc_t M, unsigned MODE, bool PADDED>
static inline __attribute__((always_inline)) void dot_call(
    const uint8_t* a, const uint8_t* b, void* scratch, uint8_t* res,
    size_t n) {
    const unsigned mode = MODE;
    const bool padded = PADDED;
    if (mode == 0) {
        if (snrt_cluster_core_idx() == 0) {
            if (padded)
                snrt_dot_padded_core_l1(a, b, res, n, P, M);
            else
                snrt_dot_core_l1(a, b, res, n, P, M);
        }
        snrt_cluster_hw_barrier();
    } else if (mode == 1) {
        if (padded)
            snrt_dot_padded_l1(a, b, res, scratch, n, P, M);
        else
            snrt_dot_l1(a, b, res, scratch, n, P, M);
    } else {
        if (padded)
            snrt_dot_padded_auto_l1(a, b, res, scratch, n, P, M);
        else
            snrt_dot_auto_l1(a, b, res, scratch, n, P, M);
    }
}

// Cycles of one call, mean of REPS, as seen by core 0.
template <precision_t P, snrt_acc_t M, unsigned MODE, bool PADDED>
__attribute__((noinline)) static unsigned time_one(const uint8_t* a,
                                                   const uint8_t* b,
                                                   void* scratch, uint8_t* res,
                                                   size_t n) {
    dot_call<P, M, MODE, PADDED>(a, b, scratch, res, n);  // warm-up
    snrt_cluster_hw_barrier();
    const uint32_t t0 = snrt_mcycle();
    for (int r = 0; r < REPS; ++r)
        dot_call<P, M, MODE, PADDED>(a, b, scratch, res, n);
    const uint32_t t1 = snrt_mcycle();
    return (t1 - t0 + REPS / 2) / REPS;
}

// time_one() for a mode and variant known at run time.
template <precision_t P, snrt_acc_t M>
static unsigned time_call(unsigned mode, bool padded, const uint8_t* a,
                          const uint8_t* b, void* scratch, uint8_t* res,
                          size_t n) {
    switch (mode * 2 + (padded ? 1 : 0)) {
        case 0:
            return time_one<P, M, 0, false>(a, b, scratch, res, n);
        case 1:
            return time_one<P, M, 0, true>(a, b, scratch, res, n);
        case 2:
            return time_one<P, M, 1, false>(a, b, scratch, res, n);
        case 3:
            return time_one<P, M, 1, true>(a, b, scratch, res, n);
        case 4:
            return time_one<P, M, 2, false>(a, b, scratch, res, n);
        default:
            return time_one<P, M, 2, true>(a, b, scratch, res, n);
    }
}

template <precision_t P, snrt_acc_t M>
static void time_config(const char* name, uint8_t* a, uint8_t* b,
                        void* scratch, uint8_t* res) {
    const size_t lanes = 8 / (size_t)P;
    const int core0 = snrt_cluster_core_idx() == 0;
    if (core0) {
        printf("%s\n", name);
        printf("  words   1 core   8 cores      auto   1 padded  8 padded"
               "     pauto\n");
    }
    for (unsigned w = 0; w < N_TIME; ++w) {
        const size_t n = time_words[w] * lanes;
        unsigned t[6];
        for (unsigned m = 0; m < 3; ++m) {
            t[m] = time_call<P, M>(m, false, a, b, scratch, res, n);
            // Whole words, through the function for whole words.
            t[3 + m] =
                time_call<P, M>(m, true, a, b, scratch, res, time_words[w]);
        }
        if (core0)
            printf("  %5u  %7u   %7u   %7u   %8u  %8u  %8u\n", time_words[w],
                   t[0], t[1], t[2], t[3], t[4], t[5]);
    }
    // Vectors with a partial last word: the general function gets `words`
    // words plus 1 element, and plus the most elements that still leave the
    // word partial; the padded function gets the vector as the caller would
    // pad it, one word more (`words + 1`). The rows above have no partial
    // word, so the general function only carries the (unused) tail code there.
    if (lanes > 1) {
        if (core0)
            printf("  with a partial word (words+elements; padded: words+1)\n");
        static const unsigned tail_words[2] = {16, 1024};
        for (unsigned w = 0; w < 2; ++w)
            for (unsigned k = 0; k < 2; ++k) {
                const size_t extra = k == 0 ? 1 : lanes - 1;
                if (k == 1 && extra == 1) continue;  // FP32: same as k = 0
                const size_t n = tail_words[w] * lanes + extra;
                unsigned t[6];
                for (unsigned m = 0; m < 3; ++m) {
                    t[m] = time_call<P, M>(m, false, a, b, scratch, res, n);
                    t[3 + m] = time_call<P, M>(m, true, a, b, scratch, res,
                                               tail_words[w] + 1);
                }
                if (core0)
                    printf("  %4u+%ue %6u   %7u   %7u   %8u  %8u  %8u\n",
                           tail_words[w], (unsigned)extra, t[0], t[1], t[2],
                           t[3], t[4], t[5]);
            }
    }
    if (core0) printf("\n");
}

int main() {
    uint8_t* a = ALLOC(uint8_t, MAXW * 8);
    uint8_t* b = ALLOC(uint8_t, MAXW * 8);
    void* scratch =
        snrt_l1_alloc_cluster_local(snrt_vec_reduce_scratch_bytes(), 8);
    uint8_t* res = ALLOC(uint8_t, 16);

    const unsigned core = snrt_cluster_core_idx();
    const unsigned cores = snrt_cluster_compute_core_num();

    if (snrt_is_compute_core()) {
        volatile uint64_t* pa = (volatile uint64_t*)a;
        volatile uint64_t* pb = (volatile uint64_t*)b;
        for (unsigned i = core; i < MAXW; i += cores) {
            pa[i] = 0x3C3C3C3C3C3C3C3Cull;  // normal numbers in every format
            pb[i] = 0x3C3C3C3C3C3C3C3Cull;
        }
    }
    snrt_cluster_hw_barrier();

    if (core == 0) {
        printf("Cycles of one call, all cores calling (timed on core 0), "
               "length in 64-bit words\n");
        // The distance between the vectors changes the bank conflicts (see
        // BANK_CONFLICTS.md): print it, in words and modulo 32 (the banks).
        printf("a at 0x%x (bank %u), b at 0x%x (bank %u), b - a = %d words "
               "(mod 32: %d)\n\n",
               (unsigned)(uintptr_t)a, (unsigned)(((uintptr_t)a >> 3) & 31),
               (unsigned)(uintptr_t)b, (unsigned)(((uintptr_t)b >> 3) & 31),
               (int)(((intptr_t)b - (intptr_t)a) / 8),
               (int)((((intptr_t)b - (intptr_t)a) / 8) & 31));
    }
    time_config<FP64, SNRT_ACC_SAME>("FP64", a, b, scratch, res);
    time_config<FP32, SNRT_ACC_SAME>("FP32", a, b, scratch, res);
    time_config<FP16, SNRT_ACC_SAME>("FP16", a, b, scratch, res);
    time_config<FP16, SNRT_ACC_WIDE>("FP16 wide", a, b, scratch, res);
    time_config<FP8, SNRT_ACC_SAME>("FP8", a, b, scratch, res);
    time_config<FP8, SNRT_ACC_WIDE>("FP8 wide", a, b, scratch, res);
    return 0;
}
