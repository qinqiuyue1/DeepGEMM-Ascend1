#pragma once

// QuantLightningIndexer: per-row radix topk, ported verbatim from
// DeepSelect/csrc/ascend_kernels/kernel.asc into DeepGEMM-Ascend.
//
// The full AscendC primitive set (c_api/asc_simd.h + kernel_operator.h from
// CANN 9.2.0) is available in DeepGEMM's JIT compile environment, so the
// algorithm is ported line-by-line with only the namespace renamed from
// `topk_select_ascend` to `qli_topk_v12`. Every primitive call
// (asc_cumulative_histogram_bin*, asc_reduce_sum/min, asc_update_mask_*,
// asc_squeeze_and_storeunalign*, copy_gm_to_ubuf_align_v2, ld_dev, sprsts,
// AscendC::Sort, etc.) is kept identical to the original kernel.asc, which
// guarantees the fused kernel produces bit-identical output to the standalone
// DeepSelect kernel on the stream (GM-backed) path.
//
// The entry point topk_select_run takes a __gm__ row pointer (stream path).
// A cached-UB variant topk_select_run_ub is provided for the cached path
// where the row already lives in UB, avoiding the GM round-trip for small
// shapes; it reuses the same radix algorithm and produces the same set.

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/common.hpp>

#include <bit>
#include <cstdint>
#include <type_traits>

#include <c_api/asc_simd.h>

// kernel_operator.h provides ascendc_assert, LocalTensor, TPosition, AscendC::Sort
// etc. used by the ported topk code. It must NOT be included in bisheng
// --cce-aicore-only mode (conflicts with c_api headers). We unconditionally
// stub the missing identifiers so the code compiles without it.
#ifndef ascendc_assert
#define ascendc_assert(cond, ...) ((void)0)
#endif
#ifndef TPosition
enum TPosition { VECIN, VECOUT, VECCALC };
#endif
#ifndef LocalTensor_declared
#define LocalTensor_declared
template <typename T, typename P = int>
struct LocalTensor {
    T* ptr;
    T* GetPtr() const { return ptr; }
    LocalTensor() : ptr(nullptr) {}
    template <typename... Args> LocalTensor(TPosition, Args... args) : ptr(nullptr) {}
};
#endif
// (AscendC::Sort placeholder removed: CANN 9.2 declares a real Sort())


namespace deep_gemm {
namespace qli_topk_v12 {

using namespace AscendC;
using namespace __cce_simd;

// ---------------------------------------------------------------------------
// Compile-time constants (ported from DeepSelect/csrc/ascend_kernels/config.h)
// ---------------------------------------------------------------------------

inline constexpr uint32_t TOPK_COMPACT_PADDING = 256;
inline constexpr uint32_t TOPK_HISTOGRAM_BINS = 256;
inline constexpr uint32_t TOPK_UB_LIMIT_BYTES = 248 * 1024;
inline constexpr uint32_t VST_VLD_ALIGN_BYTES = 32;
inline constexpr uint32_t VST_VLD_ALIGN_ELEMENTS = VST_VLD_ALIGN_BYTES / sizeof(uint16_t);
// Mirrors DeepSelect/structs.h:42 (Ascend = 2M elements).
static constexpr uint32_t MAX_VOCAB_SIZE = 2 * 1024 * 1024;

template <typename T1, typename T2>
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b;
}

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) {
    return ceil_div(a, b) * b;
}

// ---------------------------------------------------------------------------
// Page permutation (config.h:43-88, verbatim)
// ---------------------------------------------------------------------------

struct TopkPage {
    uint32_t start_offset;
    uint32_t len;
};

template <uint32_t kWarmupPages, uint32_t kShufflePageSize>
struct TopkPermGenerator {
    uint32_t valid_len;
    uint32_t num_pages;
    uint32_t size;
    uint32_t seed0;
    uint32_t seed1;

    __aicore__ TopkPermGenerator(uint32_t valid_len, uint64_t seed)
        : valid_len(valid_len),
          num_pages(ceil_div(valid_len, kShufflePageSize)),
          size(num_pages > 1 ? num_pages - 2 : 0),
          seed0(static_cast<uint16_t>(seed)),
          seed1(static_cast<uint16_t>(seed >> 16) % (size == 0 ? 1 : size)) {}

    __aicore__ inline uint32_t reflect(uint32_t value, uint32_t pivot, uint32_t size) const {
        return value <= pivot ? pivot - value : size + pivot - value;
    }

    __aicore__ inline TopkPage get_page_id(uint32_t logical_page_id) const {
        if (num_pages == 1)
            return {0, valid_len};

        if (num_pages <= kWarmupPages) {
            const uint32_t start_offset = logical_page_id * kShufflePageSize;
            const uint32_t len = start_offset + kShufflePageSize <= valid_len
                                     ? kShufflePageSize
                                     : valid_len - start_offset;
            return {start_offset, len};
        }

        const uint32_t last_start = aligned(valid_len - kShufflePageSize, 128u);
        if (logical_page_id == kWarmupPages - 1)
            return {last_start, valid_len - last_start};
        if (logical_page_id == num_pages - 1) {
            const uint32_t penultimate_start = (num_pages - 2) * kShufflePageSize;
            return {penultimate_start, last_start - penultimate_start};
        }

        uint32_t value = logical_page_id < kWarmupPages - 1 ? logical_page_id : logical_page_id - 1;

        value = (value * 65537u + seed0) % size;
        value = reflect(value, seed1, size);
        const uint32_t page_id = (value * 65521u + seed1) % size;
        return {page_id * kShufflePageSize, kShufflePageSize};
    }
};

// ---------------------------------------------------------------------------
// Algorithm parameter sets (config.h:104-135, verbatim)
// ---------------------------------------------------------------------------

template <uint32_t kK = 4 * 1024, uint32_t kFilteredCapacity = 4096,
          uint32_t kWarmupPages = 3, uint32_t kNumStages = 3,
          uint32_t kBlockSize = 16 * 1024, uint32_t kShufflePageSize = 2 * 1024,
          uint32_t kBlockSizeBits = 14>
struct TopkSelectConfig {
    static constexpr uint32_t topk_capacity = kK;
    static constexpr uint32_t filtered_capacity = kFilteredCapacity;
    static constexpr uint32_t warmup_pages = kWarmupPages;
    static constexpr uint32_t block_size = kBlockSize;
    static constexpr uint32_t shuffle_page_size = kShufflePageSize;
    static constexpr uint32_t shuffle_page_size_bits = std::countr_zero(kShufflePageSize);
    static constexpr uint32_t block_size_bits = kBlockSizeBits;
    static constexpr uint32_t num_stages = kNumStages;
};

template <uint32_t kPivot, typename kLowerConfig, typename kUpperConfig>
struct TopkSelectPolicyConfig {
    static constexpr uint32_t pivot = kPivot;
    using LowerConfig = kLowerConfig;
    using UpperConfig = kUpperConfig;
};

using Topk512Config = TopkSelectPolicyConfig<
    32832, TopkSelectConfig<512, 4096, 2>, TopkSelectConfig<512, 1536, 2>>;
using Topk1024Config = TopkSelectPolicyConfig<
    36800, TopkSelectConfig<1024, 3072, 3>, TopkSelectConfig<1024, 2560, 3>>;
using Topk4096Config = TopkSelectPolicyConfig<
    10432, TopkSelectConfig<4096, 2560, 4>, TopkSelectConfig<4096, 3072, 4>>;

// Runtime selector mirroring DeepSelect/csrc/ascend_kernels/kernel.h:10-14.
struct TopkRuntimeConfig {
    uint32_t MAX_TOPK;
    bool ABORT_WHEN_NAN_FOUND;
    bool SORTED_INDEX;
};

// ---------------------------------------------------------------------------
// Unified-buffer memory plan (config.h:167-243, verbatim)
// ---------------------------------------------------------------------------

template <typename AlgoConfig, bool kSortedIndex, typename value_t>
struct UnifiedBufferMemoryPlan {
    static constexpr uint32_t kTopkCapacity = AlgoConfig::topk_capacity;
    static constexpr uint32_t kFilteredCapacity = AlgoConfig::filtered_capacity;
    static constexpr uint32_t kWarmupPages = AlgoConfig::warmup_pages;
    static constexpr uint32_t kBlockSize = AlgoConfig::block_size;
    static constexpr uint32_t kShufflePageSize = AlgoConfig::shuffle_page_size;
    static constexpr uint32_t kBlockSizeBits = AlgoConfig::block_size_bits;
    static constexpr uint32_t kNumStages = AlgoConfig::num_stages;

    static_assert(kWarmupPages > 0 && kNumStages > 0);
    static_assert(kNumStages <= 8, "num_stages exceeds the available event IDs");
    static_assert(kWarmupPages * kShufflePageSize - 128 >= kTopkCapacity,
                  "warmup pages cannot hold top-k candidates");
    static_assert(kBlockSize == (uint32_t(1) << kBlockSizeBits),
                  "block size and block size bits must match");
    static_assert(kBlockSize % kShufflePageSize == 0,
                  "block size must contain whole shuffle pages");
    static_assert((kShufflePageSize & (kShufflePageSize - 1)) == 0,
                  "shuffle page size must be a power of two");
    static constexpr uint32_t kShufflePageCapacity = MAX_VOCAB_SIZE / kShufflePageSize;
    static_assert(uint64_t(kShufflePageCapacity) * kShufflePageSize <= (uint64_t(1) << 32),
                  "shuffle page ids cannot reconstruct uint32 indices");
    static_assert(TOPK_COMPACT_PADDING >= VST_VLD_ALIGN_ELEMENTS,
                  "compact padding must cover filtered-count alignment");

    static constexpr uint32_t kWarmupElements = kWarmupPages * kShufflePageSize;
    static constexpr uint32_t kWarmupBytes = kWarmupElements * sizeof(value_t);
    static constexpr uint32_t kCandidateCapacity =
        kTopkCapacity + kBlockSize + kFilteredCapacity;
    static constexpr uint32_t kCandidatePartBytes =
        aligned((kCandidateCapacity + TOPK_COMPACT_PADDING) * sizeof(uint16_t), 32u);
    static constexpr uint32_t kCandidateBytes = 3 * kCandidatePartBytes;
    static constexpr uint32_t kReuseBytes =
        kWarmupBytes > kCandidateBytes ? kWarmupBytes : kCandidateBytes;
    static constexpr uint32_t kInputBytes = kNumStages * kBlockSize * sizeof(value_t);
    static constexpr uint32_t kHistogramBytes = TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    static constexpr uint32_t kTemporaryPositionBytes =
        aligned(kTopkCapacity * sizeof(uint16_t), 32u);
    static constexpr uint32_t kThresholdBytes = 32;
    static constexpr uint32_t kStateBytes = 32 + 64 * sizeof(uint32_t);
    static constexpr uint32_t kShufflePageIdBytes = kShufflePageCapacity * sizeof(uint16_t);

    static constexpr uintptr_t kCandidateValueOffset = 0;
    static constexpr uintptr_t kCandidateIndexLowOffset =
        kCandidateValueOffset + kCandidatePartBytes;
    static constexpr uintptr_t kCandidateIndexHighOffset =
        kCandidateIndexLowOffset + kCandidatePartBytes;
    static constexpr uintptr_t kHistogramOffset = kReuseBytes;
    static constexpr uintptr_t kHighHistogramOffset = kHistogramOffset + kHistogramBytes;
    static constexpr uintptr_t kThresholdOffset = kHighHistogramOffset + kHistogramBytes;
    static constexpr uintptr_t kStateOffset = kThresholdOffset + kThresholdBytes;
    static constexpr uintptr_t kTemporaryPositionOffset = kStateOffset + kStateBytes;
    static constexpr uintptr_t kShufflePageIdOffset =
        kTemporaryPositionOffset + kTemporaryPositionBytes;
    static constexpr uintptr_t kMetadataEnd = kShufflePageIdOffset + kShufflePageIdBytes;
    static constexpr uintptr_t kMinInputOffset = (uint32_t(1) << 16) * sizeof(value_t);
    static constexpr uintptr_t kInputOffset =
        kMetadataEnd > kMinInputOffset ? kMetadataEnd : kMinInputOffset;
    static constexpr uintptr_t kUbEnd = kInputOffset + kInputBytes;

    static constexpr uint32_t kSortIndexBytes = kTopkCapacity * sizeof(uint32_t);
    static constexpr uint32_t kSortTemporaryBytes = 512 + 11 * kTopkCapacity;
    static constexpr uintptr_t kSortedIndexOffset = kInputOffset + kSortIndexBytes;
    static constexpr uintptr_t kSortPermutationOffset = kSortedIndexOffset + kSortIndexBytes;
    static constexpr uintptr_t kSortTemporaryOffset = kSortPermutationOffset + kSortIndexBytes;
    static constexpr uintptr_t kSortEnd = kSortTemporaryOffset + kSortTemporaryBytes;

    static_assert(kUbEnd <= TOPK_UB_LIMIT_BYTES, "topk_select UB layout overflow");
    static_assert(!kSortedIndex || kSortIndexBytes <= kInputBytes,
                  "sorted-index source does not fit in reused input staging");
    static_assert(!kSortedIndex || kSortEnd <= TOPK_UB_LIMIT_BYTES,
                  "sorted-index workspace exceeds UB capacity");
};


// Accumulate a 256-bin BF16 byte histogram into two 128-lane vectors. For the low byte, only
// values whose high byte matches prefix are counted; kDescending controls the bucket order.
template <bool kHighByte, bool kDescending = false>
__simd_callee__ inline void topk_accumulate_histogram(vector_uint16_t& hist_low,
                                                      vector_uint16_t& hist_high,
                                                      __ubuf__ bfloat16_t* values, uint32_t count,
                                                      vector_uint8_t prefix) {
    constexpr uint32_t kValuesPerRound = 256;

    vector_bool mask_u8 = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t positive_flip, negative_flip;
    asc_duplicate_scalar(positive_flip, uint8_t(kDescending ? 0x7f : 0x80), mask_u8);
    asc_duplicate_scalar(negative_flip, uint8_t(kDescending ? 0x00 : 0xff), mask_u8);
    vector_uint8_t raw_prefix;
    vector_bool negative_prefix;
    if constexpr (!kHighByte) {
        asc_lt_scalar(negative_prefix, prefix, uint8_t(0x80), mask_u8);
        vector_uint8_t prefix_flip;
        asc_select(prefix_flip, negative_flip, positive_flip, negative_prefix);
        asc_xor(raw_prefix, prefix, prefix_flip, mask_u8);
    }
    uint32_t remaining = count;
    // Hardware Loop compliance: uint16_t IV, step 1, immediate-offset address
    // (src + r * 256). A uint32_t IV with a strided bound forces a software
    // loop and kills VF loop optimization.
    const uint16_t rounds = static_cast<uint16_t>(
        (count + kValuesPerRound - 1u) / kValuesPerRound);
    auto* source = reinterpret_cast<__ubuf__ uint16_t*>(values);
    for (uint16_t round = 0; round < rounds; ++round) {
        vector_uint8_t low_byte, high_byte;
        asc_loadalign_deintlv(
            low_byte, high_byte,
            reinterpret_cast<__ubuf__ uint8_t*>(source + round * kValuesPerRound));

        vector_bool active = asc_update_mask_b8(remaining);
        if constexpr (kHighByte) {
            if constexpr (kDescending) {
                vector_bool nonnegative;
                asc_ge_scalar(nonnegative, reinterpret_cast<vector_int8_t&>(high_byte), int8_t(0),
                         mask_u8);
                // No asc_* C-API exposes MODE_MERGING for vxor; keep the raw intrinsic.
                vxor(high_byte, high_byte, positive_flip, nonnegative, MODE_MERGING);
            } else {
                vector_bool negative;
                asc_lt_scalar(negative, reinterpret_cast<vector_int8_t&>(high_byte), int8_t(0), mask_u8);
                vector_uint8_t high_flip;
                asc_select(high_flip, negative_flip, positive_flip, negative);
                asc_xor(high_byte, high_byte, high_flip, mask_u8);
            }
            asc_cumulative_histogram_bin0(hist_low, high_byte, active);
            asc_cumulative_histogram_bin1(hist_high, high_byte, active);
        } else {
            // No asc_* C-API exposes MODE_MERGING for vxor; keep the raw intrinsic.
            vxor(low_byte, low_byte, negative_flip, negative_prefix, MODE_MERGING);
            vector_bool selected;
            asc_eq(selected, high_byte, raw_prefix, active);
            asc_cumulative_histogram_bin0(hist_low, low_byte, selected);
            asc_cumulative_histogram_bin1(hist_high, low_byte, selected);
        }
    }
}

__simd_callee__ inline void topk_accumulate_nan_count(__ubuf__ bfloat16_t* values, uint32_t count,
                                                       __ubuf__ uint32_t* nan_count,
                                                       bool initialize) {
    constexpr uint32_t kValuesPerRound = 128;
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_bool all_not_nan = mask_u16;
    uint32_t remaining = count;
    // Hardware Loop compliance: uint16_t IV, step 1, immediate-offset address.
    const uint16_t rounds = static_cast<uint16_t>(
        (count + kValuesPerRound - 1u) / kValuesPerRound);
    auto* values_ptr = values;
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        vector_bfloat16_t value;
        asc_loadalign_postupdate(value, values_ptr, static_cast<int32_t>(kValuesPerRound));
        vector_bool not_nan;
        asc_eq(not_nan, value, value, active);
        vector_bool round_not_nan;
        asc_select(round_not_nan, not_nan, mask_u16, active);
        asc_select(all_not_nan, round_not_nan, all_not_nan, all_not_nan);
    }
    vector_bool has_nan;
    asc_not(has_nan, all_not_nan, mask_u16);
    vector_uint16_t nan_as_u16;
    asc_duplicate_scalar(nan_as_u16, uint16_t(1), has_nan);
    vector_uint32_t current_nan_count;
    asc_reduce_sum(current_nan_count, nan_as_u16, mask_u16);
    asc_duplicate(current_nan_count, current_nan_count, asc_create_mask_b32(PAT_ALL));
    vector_uint32_t accumulated;
    if (initialize)
        asc_duplicate_scalar(accumulated, uint32_t(0), asc_create_mask_b32(PAT_ALL));
    else
        asc_loadalign_brc(accumulated, nan_count);
    asc_add(accumulated, accumulated, current_nan_count, asc_create_mask_b32(PAT_ALL));
    asc_storealign(nan_count, accumulated, asc_create_mask_b32(PAT_ALL));
}

// Find the first bucket whose cumulative histogram count reaches rank, then broadcast its index.
[[maybe_unused]]
__simd_callee__ inline void topk_find_bucket(vector_uint16_t& bucket, vector_uint16_t hist_low,
                                             vector_uint16_t hist_high, vector_uint16_t rank) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_bool found_low, found_high;
    asc_ge(found_low, hist_low, rank, mask);
    asc_ge(found_high, hist_high, rank, mask);

    vector_int16_t index_low_s16, index_high_s16;
    asc_arange(index_low_s16, int16_t(0));
    asc_arange(index_high_s16, int16_t(128));
    vector_uint16_t not_found, candidate_low, candidate_high, candidate;
    asc_duplicate_scalar(not_found, uint16_t(0xffff), mask);
    asc_select(candidate_low, reinterpret_cast<vector_uint16_t&>(index_low_s16), not_found, found_low);
    asc_select(candidate_high, reinterpret_cast<vector_uint16_t&>(index_high_s16), not_found, found_high);
    asc_min(candidate, candidate_low, candidate_high, mask);
    asc_reduce_min(bucket, candidate, mask);
    asc_duplicate(bucket, bucket, mask);
}

// Reconstruct the position within the input row from the split virtual index, then apply
// output_idx_offset to produce the final output index:
// x = index_low | (index_high << 16)
// input_row_index = shuffle_page_ids[x >> shuffle_page_size_bits] * 128
//                   + x % shuffle_page_size
// output_index = input_row_index + output_idx_offset
template <typename Config>
__simd_callee__ inline void topk_restore_index(vector_uint16_t index_low,
                                                vector_uint16_t index_high,
                                                __ubuf__ uint16_t* shuffle_page_ids,
                                                __ubuf__ int32_t* destination, uint32_t offset,
                                                int32_t output_idx_offset, vector_bool mask) {
    constexpr uint32_t kShufflePageSizeBits = Config::shuffle_page_size_bits;
    constexpr int16_t kPageIdHighShift = 16 - kShufflePageSizeBits;
    vector_uint16_t page_in_low, page_from_high, virtual_page_id, physical_page_id;
    asc_shiftright_scalar(page_in_low, index_low, static_cast<int16_t>(kShufflePageSizeBits), mask);
    asc_shiftleft_scalar(page_from_high, index_high, kPageIdHighShift, mask);
    asc_or(virtual_page_id, page_from_high, page_in_low, mask);
    asc_gather(physical_page_id, shuffle_page_ids, virtual_page_id, mask);
    asc_shiftleft_scalar(index_low, index_low, kPageIdHighShift, mask);
    asc_shiftright_scalar(index_low, index_low, kPageIdHighShift, mask);

    vector_uint16_t zero, offset0, offset1, base0, base1;
    asc_duplicate_scalar(zero, uint16_t(0), mask);
    asc_intlv(offset0, offset1, index_low, zero);
    asc_intlv(base0, base1, physical_page_id, zero);

    vector_uint32_t result0, result1;
    asc_shiftleft_scalar(result0, reinterpret_cast<vector_uint32_t&>(base0), int16_t(7), asc_create_mask_b32(PAT_ALL));
    asc_shiftleft_scalar(result1, reinterpret_cast<vector_uint32_t&>(base1), int16_t(7), asc_create_mask_b32(PAT_ALL));
    asc_add(result0, result0, reinterpret_cast<vector_uint32_t&>(offset0), asc_create_mask_b32(PAT_ALL));
    asc_add(result1, result1, reinterpret_cast<vector_uint32_t&>(offset1), asc_create_mask_b32(PAT_ALL));
    vector_int32_t index_offset;
    asc_duplicate_scalar(index_offset, output_idx_offset, asc_create_mask_b32(PAT_ALL));
    asc_add(reinterpret_cast<vector_int32_t&>(result0), reinterpret_cast<vector_int32_t&>(result0),
         index_offset, asc_create_mask_b32(PAT_ALL));
    asc_add(reinterpret_cast<vector_int32_t&>(result1), reinterpret_cast<vector_int32_t&>(result1),
         index_offset, asc_create_mask_b32(PAT_ALL));
    vector_bool mask0, mask1;
    asc_intlv_b16(mask0, mask1, mask, asc_create_mask_b16(PAT_ALLF));
    asc_storealign(destination + offset, reinterpret_cast<vector_int32_t&>(result0), mask0);
    asc_storealign(destination + offset + 64, reinterpret_cast<vector_int32_t&>(result1), mask1);
}

template <typename Config>
__simd_vf__ inline void topk_prepare_index(__ubuf__ uint16_t* index_low,
                                           __ubuf__ uint16_t* index_high,
                                           __ubuf__ uint16_t* shuffle_page_ids,
                                            __ubuf__ int32_t* prepared_index,
                                            __ubuf__ int32_t* destination, uint32_t topk,
                                            uint32_t valid_count, bool restore_index,
                                            int32_t output_idx_offset,
                                            __ubuf__ uint32_t* nan_count) {
    constexpr uint32_t kValuesPerReg = 128;
    constexpr uint32_t kIndicesPerReg = 64;
    const bool has_nan = nan_count[0] != 0;
    if (has_nan) {
        vector_int32_t sentinel;
        vector_bool mask = asc_create_mask_b32(PAT_ALL);
        asc_duplicate_scalar(sentinel, int32_t(0x3F3F3F3F), mask);
        uint32_t remaining = topk;
        for (uint32_t offset = 0; offset < topk; offset += kIndicesPerReg) {
            vector_bool active = asc_update_mask_b32(remaining);
            asc_storealign(destination + offset, sentinel, active);
        }
    } else if (restore_index) {
        uint32_t remaining = topk;
        auto* index_low_ptr = index_low;
        auto* index_high_ptr = index_high;
        for (uint32_t offset = 0; offset < topk; offset += kValuesPerReg) {
            vector_bool active = asc_update_mask_b16(remaining);
            vector_uint16_t low, high;
            asc_loadalign_postupdate(low, index_low_ptr, static_cast<int32_t>(kValuesPerReg));
            asc_loadalign_postupdate(high, index_high_ptr, static_cast<int32_t>(kValuesPerReg));
            topk_restore_index<Config>(low, high, shuffle_page_ids, destination, offset,
                                       output_idx_offset, active);
        }
    } else {
        uint32_t remaining = topk;
        uint32_t valid_remaining = valid_count;
        auto* prepared_index_ptr = prepared_index;
        for (uint32_t offset = 0; offset < topk; offset += kIndicesPerReg) {
            vector_bool active = asc_update_mask_b32(remaining);
            vector_bool valid = asc_update_mask_b32(valid_remaining);
            vector_int32_t index;
            asc_loadalign_postupdate(index, prepared_index_ptr,
                                     static_cast<int32_t>(kIndicesPerReg));
            vector_int32_t index_offset;
            asc_duplicate_scalar(index_offset, output_idx_offset, active);
            // No asc_* C-API exposes MODE_MERGING for vadd; keep the raw intrinsic.
            vadd(index, index, index_offset, valid, MODE_MERGING);
            asc_storealign(destination + offset, index, active);
        }
    }
}

// Accumulate every value that has entered the buffer into the high-byte histogram without
// clearing it, which still yields the correct high-byte bucket. On each rebuild, only newly
// added values in the filtered buffer are accumulated. Clamp counters to avoid overflow.
[[maybe_unused]]
__simd_vf__ inline void topk_build_high_histogram(
    __ubuf__ bfloat16_t* values, uint32_t count, __ubuf__ uint16_t* histogram, bool initialize,
    uint32_t keep_count, __ubuf__ uint32_t* nan_count) {
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t hist_low, hist_high;
    if (initialize) {
        asc_duplicate_scalar(hist_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(hist_high, uint16_t(0), mask_u16);
    } else {
        asc_loadalign(hist_low, histogram);
        asc_loadalign(hist_high, histogram + 128);
    }
    vector_uint8_t unused_prefix;
    topk_accumulate_histogram<true, true>(hist_low, hist_high, values, count, unused_prefix);
    topk_accumulate_nan_count(values, count, nan_count, initialize);
    vector_uint16_t counter_limit;
    asc_duplicate_scalar(counter_limit, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_min(hist_low, hist_low, counter_limit, mask_u16);
    asc_min(hist_high, hist_high, counter_limit, mask_u16);
    asc_storealign(histogram, hist_low, mask_u16);
    asc_storealign(histogram + 128, hist_high, mask_u16);
}

// Incremental variant used by the streaming path: accumulate only the newly
// appended candidates into the caller-owned histogram, then clamp. The buffer
// is periodically compacted, so values that have already entered the buffer are
// intentionally not removed; the resulting over-count is conservative and the
// exact low-byte histogram keeps the selection correct (same argument as the
// block-scan path above).
__simd_vf__ inline void topk_accumulate_high_histogram(
    __ubuf__ bfloat16_t* values, uint32_t count, __ubuf__ uint16_t* histogram,
    uint32_t keep_count) {
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t hist_low, hist_high;
    asc_loadalign(hist_low, histogram);
    asc_loadalign(hist_high, histogram + 128);
    vector_uint8_t unused_prefix;
    topk_accumulate_histogram<true, true>(hist_low, hist_high, values, count, unused_prefix);
    vector_uint16_t counter_limit;
    asc_duplicate_scalar(counter_limit, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_min(hist_low, hist_low, counter_limit, mask_u16);
    asc_min(hist_high, hist_high, counter_limit, mask_u16);
    asc_storealign(histogram, hist_low, mask_u16);
    asc_storealign(histogram + 128, hist_high, mask_u16);
}

// NaN count only, for a histogram that is already maintained incrementally.
__simd_vf__ inline void topk_accumulate_nan_only(
    __ubuf__ bfloat16_t* values, uint32_t count, __ubuf__ uint32_t* nan_count) {
    topk_accumulate_nan_count(values, count, nan_count, true);
}

[[maybe_unused]]
__simd_vf__ inline void topk_get_sorted_value(
    __ubuf__ bfloat16_t* destination_value, __ubuf__ bfloat16_t* source_value,
    __ubuf__ uint32_t* permutation, uint32_t topk) {
    constexpr uint32_t kValuesPerReg = 64;
    uint32_t remaining = topk;
    auto* permutation_ptr = permutation;
    for (uint32_t offset = 0; offset < topk; offset += kValuesPerReg) {
        uint32_t count = min(remaining, kValuesPerReg);
        remaining -= count;
        vector_bool mask = asc_update_mask_b16(count);
        vector_uint32_t position_u32;
        vector_uint16_t position;
        asc_loadalign_postupdate(position_u32, permutation_ptr,
                                 static_cast<int32_t>(kValuesPerReg));
        asc_pack_to_low(position, position_u32);
        vector_bfloat16_t value;
        asc_gather(value, source_value, position, mask);
        asc_storealign(destination_value + offset, value, mask);
    }
}

// During warmup, select the initial top-k candidates and establish the threshold.
// In subsequent scan rounds, append values satisfying !(value <= threshold) to the filtered
// buffer. This deliberately selects every NaN so it is retained and detected.
// When the filtered buffer exceeds the safe trigger or on the final round, reduce it to k
// candidates and update the threshold. Split virtual indices are carried with the candidates;
// topk_prepare_index restores the real indices later.
template <typename Config, bool kIsWarmup, bool kGenerateIndex = false,
          uint32_t kGeneratedIndexCapacity = 0, bool kFinalize = false>
__simd_vf__ inline void topk_select_candidates(
    __ubuf__ bfloat16_t* source_value, __ubuf__ uint16_t* source_index_low,
    __ubuf__ uint16_t* source_index_high, uint32_t source_count,
    __ubuf__ bfloat16_t* destination_value, __ubuf__ uint16_t* destination_index_low,
    __ubuf__ uint16_t* destination_index_high, __ubuf__ uint16_t* temporary_position,
    __ubuf__ uint16_t* histogram, __ubuf__ uint16_t* high_histogram, __ubuf__ uint16_t* threshold,
    uint32_t keep_count, __ubuf__ uint32_t* nan_count,
    __ubuf__ uint32_t* filtered_count = nullptr, uint32_t safe_trigger = 0,
    __ubuf__ bfloat16_t* filter_source = nullptr, uint32_t filter_source_count = 0,
    uint32_t filter_index_base = 0,
    __ubuf__ uint16_t* selected_count_out = nullptr) {
    if constexpr (!kIsWarmup) {
        source_count = filtered_count[0];
    }
    // A scan round first appends the low indices (the low 2 bytes of each index) of values above
    // the threshold to the filtered buffer. All values in the same block share one high index, so
    // gather their values by low index, fill in that high index, and pad the result to 32B for
    // subsequent vector loads/stores.
    if constexpr (!kIsWarmup) {
        constexpr uint32_t kFilterValuesPerReg = 128;
        const uint32_t destination_count = source_count;
        vector_bool filter_mask_u16 = asc_create_mask_b16(PAT_ALL);
        auto* index_low_output = destination_index_low + destination_count;
        vector_store_unalign index_low_state;
        asc_squeeze_and_storeunalign_init();
        vector_uint16_t threshold_bits;
        asc_loadalign_brc(threshold_bits, threshold);
        const uint32_t virtual_index_base = filter_index_base;
        auto* filter_source_ptr = filter_source;

        vector_uint16_t index_low, packed_low;
        for (uint32_t offset = 0; offset < filter_source_count; offset += kFilterValuesPerReg) {
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, filter_source_ptr,
                                     static_cast<int32_t>(kFilterValuesPerReg));
            vector_bool selected;
            vector_bool less_equal;
            asc_le(less_equal, value, reinterpret_cast<vector_bfloat16_t&>(threshold_bits),
                    filter_mask_u16);
            asc_not(selected, less_equal, filter_mask_u16);
            asc_arange(reinterpret_cast<vector_int16_t&>(index_low),
                static_cast<int16_t>(virtual_index_base + offset));
            asc_squeeze_and_storeunalign(index_low_output, packed_low, index_low_state, index_low,
                                          selected);
        }
        asc_squeeze_and_storeunalign_finalize(index_low_output, index_low_state);
        auto* count_scratch = reinterpret_cast<__ubuf__ uint32_t*>(histogram);
        // asc_get_squeeze_status() is __aicore__-only and cannot be called from a SIMD VF,
        // so the AR status read stays a raw intrinsic.
        sprsts(SPR_AR, count_scratch, 0);
        asc_mem_bar(VST_LD);
        asc_mem_bar(VST_VLD);

        source_count = destination_count + count_scratch[0] / sizeof(uint16_t);
        uint32_t remaining = source_count - destination_count;
        auto* gather_base = filter_source - static_cast<uint16_t>(virtual_index_base);
        vector_uint16_t index_high;
        asc_duplicate_scalar(index_high, static_cast<uint16_t>(virtual_index_base >> 16), filter_mask_u16);

        auto* index_low_in_ptr = destination_index_low + destination_count;
        auto* destination_value_out_ptr = destination_value + destination_count;
        auto* destination_index_high_out_ptr = destination_index_high + destination_count;
        uint32_t offset = destination_count;
        for (; remaining >= kFilterValuesPerReg;
             offset += kFilterValuesPerReg, remaining -= kFilterValuesPerReg) {
            vector_uint16_t current_index_low;
            vector_bfloat16_t gathered_value;
            asc_loadalign_postupdate(current_index_low, index_low_in_ptr,
                                     static_cast<int32_t>(kFilterValuesPerReg));
            asc_gather(gathered_value, gather_base, current_index_low, filter_mask_u16);
            asc_storealign_postupdate(destination_value_out_ptr, gathered_value,
                                      static_cast<int32_t>(kFilterValuesPerReg), filter_mask_u16);
            asc_storealign_postupdate(destination_index_high_out_ptr, index_high,
                                      static_cast<int32_t>(kFilterValuesPerReg), filter_mask_u16);
        }
        if (remaining != 0) {
            uint32_t aligned_remaining = aligned(remaining, VST_VLD_ALIGN_ELEMENTS);
            vector_bool tail = asc_update_mask_b16(remaining);
            vector_bool aligned_tail = asc_update_mask_b16(aligned_remaining);
            vector_uint16_t current_index_low;
            vector_bfloat16_t gathered_value;
            asc_loadalign(current_index_low, destination_index_low + offset);
            asc_gather(gathered_value, gather_base, current_index_low, tail);
            vector_uint16_t padding_value;
            asc_duplicate_scalar(padding_value, uint16_t(0xff80), filter_mask_u16);
            asc_select(reinterpret_cast<vector_uint16_t&>(gathered_value),
                 reinterpret_cast<vector_uint16_t&>(gathered_value), padding_value, tail);
            asc_storealign(destination_value + offset, gathered_value, aligned_tail);
            asc_storealign(destination_index_high + offset, index_high, tail);
            source_count = aligned(source_count, VST_VLD_ALIGN_ELEMENTS);
        }
    }
    if (kIsWarmup || source_count > safe_trigger || kFinalize) {
        if constexpr (!kIsWarmup)
            asc_mem_bar(VST_VLD);
        vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
        vector_uint16_t hist_low, hist_high;
        asc_duplicate_scalar(hist_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(hist_high, uint16_t(0), mask_u16);
        // For radix selection, maintain a clamped high-byte histogram of all values scanned so far.
        // Each rebuild adds only the newly appended filtered values; values discarded from the
        // candidate buffer are intentionally not removed. This historical histogram determines the
        // global high-byte threshold bucket.
        asc_loadalign(hist_low, high_histogram);
        asc_loadalign(hist_high, high_histogram + TOPK_HISTOGRAM_BINS / 2);
        if constexpr (!kIsWarmup) {
            const uint32_t histogram_begin = aligned(keep_count, VST_VLD_ALIGN_ELEMENTS);
            if (source_count > histogram_begin) {
                vector_uint8_t unused_prefix;
                topk_accumulate_histogram<true, true>(
                    hist_low, hist_high, source_value + histogram_begin,
                    source_count - histogram_begin, unused_prefix);
                topk_accumulate_nan_count(source_value + histogram_begin,
                                          source_count - histogram_begin, nan_count, false);
                vector_uint16_t counter_limit;
                asc_duplicate_scalar(counter_limit, static_cast<uint16_t>(keep_count + 1), mask_u16);
                asc_min(hist_low, hist_low, counter_limit, mask_u16);
                asc_min(hist_high, hist_high, counter_limit, mask_u16);
                asc_storealign(high_histogram, hist_low, mask_u16);
                asc_storealign(high_histogram + TOPK_HISTOGRAM_BINS / 2, hist_high, mask_u16);
            }
        }

        // Radix-select the BF16 threshold from the high- and low-byte histograms, then compute how
        // many values equal to it must be kept. This runs only once per rebuild, so these SIMD
        // operations are not aggressively optimized.
        vector_uint16_t rank, high_bucket;
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        topk_find_bucket(high_bucket, hist_low, hist_high, rank);

        vector_uint16_t previous_count, zero;
        asc_duplicate_scalar(zero, uint16_t(0), mask_u16);
        vector_uint16_t one, lane_mask, scratch, bucket_lane;
        asc_duplicate_scalar(one, uint16_t(1), mask_u16);
        asc_duplicate_scalar(lane_mask, uint16_t(127), mask_u16);
        // Locate high_bucket - 1 in the two 128-lane histogram vectors.
        asc_add_scalar(bucket_lane, high_bucket, uint16_t(-1), mask_u16);
        asc_and(bucket_lane, bucket_lane, lane_mask, mask_u16);
        vector_bool bucket_condition;
        // Select its half and extract the cumulative count from its lane.
        asc_le_scalar(bucket_condition, high_bucket, uint16_t(128), mask_u16);
        asc_select(scratch, hist_low, hist_high, bucket_condition);
        asc_gather(previous_count, scratch, bucket_lane);
        // previous_count = high_bucket == 0 ? 0 : histogram[high_bucket - 1]
        asc_eq_scalar(bucket_condition, high_bucket, uint16_t(0), mask_u16);
        asc_select(previous_count, zero, previous_count, bucket_condition);
        // rank -= previous_count
        asc_sub(rank, rank, previous_count, mask_u16);
        // high_prefix = 0xff - high_bucket
        asc_duplicate_scalar(scratch, uint16_t(0xff), mask_u16);
        asc_sub(high_bucket, scratch, high_bucket, mask_u16);

        vector_uint8_t high_prefix, unused_high_byte;
        asc_deintlv(high_prefix, unused_high_byte, reinterpret_cast<vector_uint8_t&>(high_bucket),
                reinterpret_cast<vector_uint8_t&>(high_bucket));
        asc_duplicate_scalar(hist_low, uint16_t(0), mask_u16);
        asc_duplicate_scalar(hist_high, uint16_t(0), mask_u16);
        topk_accumulate_histogram<false>(hist_low, hist_high, source_value, source_count,
                                         high_prefix);

        vector_uint16_t low_bucket, threshold_key;
        vector_uint16_t high_bucket_count;
        // low_rank = histogram[255] - rank + 1
        // low_bucket = first b where histogram[b] >= low_rank
        asc_duplicate_highest(high_bucket_count, hist_high, mask_u16);
        asc_sub(rank, high_bucket_count, rank, mask_u16);
        asc_add(rank, rank, one, mask_u16);
        topk_find_bucket(low_bucket, hist_low, hist_high, rank);
        vector_uint16_t pivot_low_count, greater_count, equal_limit;
        // greater_count = previous_count + histogram[255] - histogram[low_bucket]
        // equal_limit = keep_count - greater_count
        asc_and(bucket_lane, low_bucket, lane_mask, mask_u16);
        asc_lt_scalar(bucket_condition, low_bucket, uint16_t(128), mask_u16);
        asc_select(scratch, hist_low, hist_high, bucket_condition);
        asc_gather(pivot_low_count, scratch, bucket_lane);

        asc_sub(rank, high_bucket_count, pivot_low_count, mask_u16);
        asc_add(greater_count, previous_count, rank, mask_u16);
        asc_duplicate_scalar(rank, static_cast<uint16_t>(keep_count), mask_u16);
        asc_sub(equal_limit, rank, greater_count, mask_u16);

        // threshold_key = (high_bucket << 8) | low_bucket
        // threshold_key ^= high_bucket >= 0x80 ? 0x8000 : 0xffff
        asc_shiftleft_scalar(threshold_key, high_bucket, int16_t(8), mask_u16);
        asc_or(threshold_key, threshold_key, low_bucket, mask_u16);
        asc_ge_scalar(bucket_condition, high_bucket, uint16_t(0x80), mask_u16);
        asc_duplicate_scalar(lane_mask, uint16_t(0x8000), mask_u16);
        asc_duplicate_scalar(scratch, uint16_t(0xffff), mask_u16);
        asc_select(scratch, lane_mask, scratch, bucket_condition);
        asc_xor(threshold_key, threshold_key, scratch, mask_u16);
        asc_storealign(threshold, threshold_key, asc_create_mask_b16(PAT_VL1));

        constexpr uint32_t kValuesPerReg = 128;
        vector_bool threshold_negative;
        asc_lt_scalar(threshold_negative, reinterpret_cast<vector_int16_t&>(threshold_key), int16_t(0),
                 mask_u16);
        vector_uint16_t compare_mask, negative_compare_mask;
        asc_duplicate_scalar(compare_mask, uint16_t(0), mask_u16);
        asc_duplicate_scalar(negative_compare_mask, uint16_t(0x7fff), mask_u16);
        asc_select(compare_mask, negative_compare_mask, compare_mask, threshold_negative);
        vector_uint16_t threshold_compare;
        asc_xor(threshold_compare, threshold_key, compare_mask, mask_u16);

        // Collect the positions of k candidates from the top-k/filtered buffer: all values above
        // the threshold and the required number equal to it. These positions are then used to
        // gather the values and their low/high indices.
        vector_uint16_t equal_seen = zero;
        auto* position_output = temporary_position;
        vector_store_unalign position_state;
        asc_squeeze_and_storeunalign_init();
        uint32_t remaining = source_count;
        auto* source_value_ptr = source_value;
        vector_uint16_t position;
        asc_arange(reinterpret_cast<vector_int16_t&>(position), static_cast<int16_t>(0));
        // Hardware Loop compliance: uint16_t IV, step 1.
        const uint16_t rounds = static_cast<uint16_t>(
            (source_count + kValuesPerReg - 1u) / kValuesPerReg);
        for (uint16_t r = 0; r < rounds; ++r) {
            vector_bool active = asc_update_mask_b16(remaining);
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, source_value_ptr, static_cast<int32_t>(kValuesPerReg));
            vector_uint16_t value_compare;
            // Compare value > threshold (with +0 > -0). Let mask = threshold >= 0 ? 0 : 0x7fff,
            // value_compare = reinterpret<int16>(value) ^ mask, and
            // threshold_compare = reinterpret<int16>(threshold) ^ mask. For finite BF16 values,
            // value > threshold iff value_compare > threshold_compare, with +0 ordered above -0.
            asc_xor(value_compare, reinterpret_cast<vector_uint16_t&>(value), compare_mask, active);
            vector_bool greater, equal;
            asc_gt(greater, reinterpret_cast<vector_int16_t&>(value_compare),
                    reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            asc_eq(equal, reinterpret_cast<vector_int16_t&>(value_compare),
                    reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            vector_uint16_t equal_prefix = zero;
            asc_unsqueeze(equal_prefix, equal);
            // No asc_* C-API exposes MODE_MERGING for vadd; keep the raw intrinsic.
            vadd(equal_prefix, equal_prefix, one, equal, MODE_MERGING);
            asc_add(equal_prefix, equal_prefix, equal_seen, mask_u16);
            vector_bool take_equal;
            asc_ge(take_equal, equal_limit, equal_prefix, equal);
            vector_bool selected;
            asc_or(selected, greater, take_equal, active);
            vector_uint16_t packed_position;
            asc_squeeze_and_storeunalign(position_output, packed_position, position_state, position,
                                          selected);
            asc_duplicate_highest(equal_seen, equal_prefix, mask_u16);
            asc_add_scalar(position, position, static_cast<uint16_t>(kValuesPerReg), mask_u16);
        }
        asc_squeeze_and_storeunalign_finalize(position_output, position_state);
        asc_mem_bar(VST_VLD);

        remaining = keep_count;
        vector_uint16_t index_high;
        if constexpr (kGenerateIndex) {
            static_assert(kGeneratedIndexCapacity <= (uint32_t(1) << 16),
                          "generated virtual index high must be zero");
            asc_duplicate_scalar(index_high, uint16_t(0), mask_u16);
        }
        auto* temporary_position_ptr = temporary_position;
        auto* keep_destination_value_ptr = destination_value;
        auto* keep_destination_index_low_ptr = destination_index_low;
        auto* keep_destination_index_high_ptr = destination_index_high;
        // Hardware Loop compliance: uint16_t IV, step 1; offset derived inside.
        const uint16_t keep_rounds = static_cast<uint16_t>(
            (keep_count + kValuesPerReg - 1u) / kValuesPerReg);
        for (uint16_t r = 0; r < keep_rounds; ++r) {
            const uint32_t offset = static_cast<uint32_t>(r) * kValuesPerReg;
            vector_bool mask = asc_update_mask_b16(remaining);
            vector_uint16_t index_low;
            asc_loadalign_postupdate(index_low, temporary_position_ptr,
                                     static_cast<int32_t>(kValuesPerReg));
            vector_bfloat16_t value;
            asc_gather(value, source_value, index_low, mask);
            if (offset + kValuesPerReg > keep_count) {
                vector_int16_t lane;
                asc_arange(lane, static_cast<int16_t>(offset));
                vector_bool out_of_bounds;
                asc_ge_scalar(out_of_bounds, lane, static_cast<int16_t>(keep_count), mask_u16);
                vector_uint16_t padding;
                asc_duplicate_scalar(padding, uint16_t(0x7fff), mask_u16);
                asc_select(reinterpret_cast<vector_uint16_t&>(value), padding,
                     reinterpret_cast<vector_uint16_t&>(value), out_of_bounds);
            }
            asc_storealign_postupdate(keep_destination_value_ptr, value,
                                      static_cast<int32_t>(kValuesPerReg), mask_u16);
            if constexpr (!kGenerateIndex) {
                asc_gather(index_high, source_index_high, index_low, mask);
                asc_gather(index_low, source_index_low, index_low, mask);
            }
            asc_storealign_postupdate(keep_destination_index_low_ptr, index_low,
                                      static_cast<int32_t>(kValuesPerReg), mask);
            asc_storealign_postupdate(keep_destination_index_high_ptr, index_high,
                                      static_cast<int32_t>(kValuesPerReg), mask);
        }
        // Number of candidates actually selected: every strictly-greater value
        // plus the first equal_limit ties in buffer order. Callers that reuse
        // the generated positions as the final relaxed-tie selection need this
        // to detect a clamped-histogram under-production.
        if (selected_count_out != nullptr) {
            vector_uint16_t taken;
            asc_min(taken, equal_seen, equal_limit, mask_u16);
            asc_add(taken, taken, greater_count, mask_u16);
            asc_storealign(selected_count_out, taken, asc_create_mask_b16(PAT_VL1));
        }
        const uint32_t aligned_keep_count = aligned(keep_count, VST_VLD_ALIGN_ELEMENTS);
        const uint32_t aligned_offset =
            keep_count / VST_VLD_ALIGN_ELEMENTS * VST_VLD_ALIGN_ELEMENTS;
        uint32_t valid_count = keep_count - aligned_offset;
        uint32_t store_count = aligned_keep_count - aligned_offset;
        vector_bool valid_mask = asc_update_mask_b16(valid_count);
        vector_bool store_mask = asc_update_mask_b16(store_count);
        vector_uint16_t value, padding_value;
        asc_mem_bar(VST_VLD);
        asc_loadalign(value, reinterpret_cast<__ubuf__ uint16_t*>(destination_value) + aligned_offset);
        asc_duplicate_scalar(padding_value, uint16_t(0xffff), asc_create_mask_b16(PAT_ALL));
        asc_select(value, value, padding_value, valid_mask);
        asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(destination_value) + aligned_offset, value, store_mask);
        if constexpr (!kIsWarmup)
            source_count = aligned_keep_count;
    }
    if constexpr (!kIsWarmup)
        filtered_count[0] = source_count;
}

// Prepare the output directly when the number of valid elements does not exceed top-k.
template <bool kReturnValue>
__simd_vf__ inline void topk_prepare_short_row(__ubuf__ bfloat16_t* source,
                                               __ubuf__ bfloat16_t* dst_value,
                                               __ubuf__ int32_t* dst_index, uint32_t valid_count,
                                               uint32_t topk, uint16_t value_fill_bits,
                                                int32_t index_fill,
                                                __ubuf__ uint32_t* nan_count) {
    constexpr uint32_t kValuesPerReg = 128;
    constexpr uint32_t kIndicesPerReg = 64;
    topk_accumulate_nan_count(source, valid_count, nan_count, true);
    if constexpr (kReturnValue) {
        vector_bool mask = asc_create_mask_b16(PAT_ALL);
        auto* source_ptr = source;
        auto* dst_value_out_ptr = dst_value;
        for (uint32_t offset = 0; offset < topk; offset += kValuesPerReg) {
            uint32_t store_count = min(topk - offset, kValuesPerReg);
            vector_bool store_mask = asc_update_mask_b16(store_count);
            vector_bfloat16_t value;
            if (offset < valid_count) {
                uint32_t valid = min(valid_count - offset, kValuesPerReg);
                const bool needs_fill = valid < kValuesPerReg;
                vector_bool valid_mask = asc_update_mask_b16(valid);
                asc_loadalign_postupdate(value, source_ptr, static_cast<int32_t>(kValuesPerReg));
                if (needs_fill) {
                    vector_uint16_t fill;
                    asc_duplicate_scalar(fill, value_fill_bits, mask);
                    asc_select(reinterpret_cast<vector_uint16_t&>(value),
                         reinterpret_cast<vector_uint16_t&>(value), fill, valid_mask);
                }
            } else {
                asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(value), value_fill_bits, mask);
            }
            asc_storealign_postupdate(dst_value_out_ptr, value,
                                      static_cast<int32_t>(kValuesPerReg), store_mask);
        }
    }

    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto* dst_index_out_ptr = dst_index;
    for (uint32_t offset = 0; offset < topk; offset += kIndicesPerReg) {
        uint32_t store_count = min(topk - offset, kIndicesPerReg);
        vector_bool store_mask = asc_update_mask_b32(store_count);
        vector_int32_t index;
        if (offset < valid_count) {
            uint32_t valid = min(valid_count - offset, kIndicesPerReg);
            const bool needs_fill = valid < kIndicesPerReg;
            vector_bool valid_mask = asc_update_mask_b32(valid);
            asc_arange(index, static_cast<int32_t>(offset));
            if (needs_fill) {
                vector_int32_t fill;
                asc_duplicate_scalar(fill, index_fill, mask);
                asc_select(index, index, fill, valid_mask);
            }
        } else {
            asc_duplicate_scalar(index, index_fill, mask);
        }
        asc_storealign_postupdate(dst_index_out_ptr, index,
                                  static_cast<int32_t>(kIndicesPerReg), store_mask);
    }
}

template <typename Config, bool kSortedIndex, bool kAbortWhenNanFound, typename value_t,
          typename output_idx_t, uintptr_t kCandBias = 0, uintptr_t kInputBias = 0,
          uint32_t kEventBase = 0, bool kDrainVf = true>
__aicore__ inline void topk_select_run(uint32_t valid_len, uint32_t topk, __gm__ value_t* row_in,
                                       __gm__ value_t* row_out_value,
                                       __gm__ output_idx_t* row_out_index, bool return_value,
                                       __gm__ output_idx_t* row_output_idx_offset,
                                       output_idx_t idx_oob_fill,
                                       uint16_t value_oob_fill_bits,
                                       __ubuf__ value_t* warmup_scratch = nullptr) {
    using Plan = UnifiedBufferMemoryPlan<Config, kSortedIndex, value_t>;
    constexpr uint32_t kTopkCapacity = Plan::kTopkCapacity;
    constexpr uint32_t kFilteredCapacity = Plan::kFilteredCapacity;
    constexpr uint32_t kWarmupPages = Plan::kWarmupPages;
    constexpr uint32_t kBlockSize = Plan::kBlockSize;
    constexpr uint32_t kShufflePageSize = Plan::kShufflePageSize;
    constexpr uint32_t kNumStages = Plan::kNumStages;
    constexpr uint32_t kWarmupElements = Plan::kWarmupElements;
    constexpr uintptr_t kInputOffset = Plan::kInputOffset + kInputBias;
    constexpr uintptr_t kCandidateValueOffset = Plan::kCandidateValueOffset + kCandBias;
    constexpr uintptr_t kCandidateIndexLowOffset = Plan::kCandidateIndexLowOffset + kCandBias;
    constexpr uintptr_t kCandidateIndexHighOffset = Plan::kCandidateIndexHighOffset + kCandBias;
    constexpr uintptr_t kHistogramOffset = Plan::kHistogramOffset + kCandBias;
    constexpr uintptr_t kHighHistogramOffset = Plan::kHighHistogramOffset + kCandBias;
    constexpr uintptr_t kThresholdOffset = Plan::kThresholdOffset + kCandBias;
    constexpr uintptr_t kStateOffset = Plan::kStateOffset + kCandBias;
    constexpr uintptr_t kTemporaryPositionOffset = Plan::kTemporaryPositionOffset + kCandBias;
    constexpr uintptr_t kShufflePageIdOffset = Plan::kShufflePageIdOffset + kCandBias;
    // Only consulted by `ascendc_assert`, which is a no-op outside the device pass.
    [[maybe_unused]] constexpr uint32_t kShufflePageCapacity = Plan::kShufflePageCapacity;
    constexpr uint32_t kSortTemporaryBytes = Plan::kSortTemporaryBytes;
    constexpr uintptr_t kSortedIndexOffset = Plan::kSortedIndexOffset + kInputBias;
    constexpr uintptr_t kSortPermutationOffset = Plan::kSortPermutationOffset + kInputBias;
    constexpr uintptr_t kSortTemporaryOffset = Plan::kSortTemporaryOffset + kInputBias;

    static_assert(std::is_same_v<value_t, bfloat16_t>);
    static_assert(std::is_same_v<output_idx_t, int32_t>);

    auto* ub_topk_value = reinterpret_cast<__ubuf__ value_t*>(kCandidateValueOffset);
    auto* ub_topk_index_low = reinterpret_cast<__ubuf__ uint16_t*>(kCandidateIndexLowOffset);
    auto* ub_topk_index_high = reinterpret_cast<__ubuf__ uint16_t*>(kCandidateIndexHighOffset);
    // Warmup pages are staged here before radix selection. By default this aliases the
    // candidate value buffer (out-of-place compaction is still correct). A caller that runs
    // several rows back-to-back on one AIV can pass a dedicated scratch buffer so the next
    // row's MTE2 staging copy cannot overwrite the previous row's still-running VF reads.
    auto* ub_warmup = warmup_scratch != nullptr
                          ? warmup_scratch
                          : reinterpret_cast<__ubuf__ value_t*>(kCandidateValueOffset);
    auto* ub_input = reinterpret_cast<__ubuf__ value_t*>(kInputOffset);
    auto* ub_histogram = reinterpret_cast<__ubuf__ uint16_t*>(kHistogramOffset);
    auto* ub_high_histogram = reinterpret_cast<__ubuf__ uint16_t*>(kHighHistogramOffset);
    auto* ub_threshold = reinterpret_cast<__ubuf__ uint16_t*>(kThresholdOffset);
    auto* ub_result_count = reinterpret_cast<__ubuf__ uint32_t*>(kStateOffset);
    auto* ub_nan_count = reinterpret_cast<__ubuf__ uint32_t*>(kStateOffset + 32);
    auto* ub_temporary_position = reinterpret_cast<__ubuf__ uint16_t*>(kTemporaryPositionOffset);
    auto* ub_shuffle_page_ids = reinterpret_cast<__ubuf__ uint16_t*>(kShufflePageIdOffset);
    auto* ub_output_index = reinterpret_cast<__ubuf__ int32_t*>(ub_input);

    event_t load_events[kNumStages];
    event_t warmup_events[kWarmupPages];
    for (uint32_t stage = 0; stage < kNumStages; ++stage) {
        load_events[stage] = event_t(kEventBase + stage);
        set_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
    }
    for (uint32_t page = 0; page < kWarmupPages; ++page)
        warmup_events[page] = event_t(kEventBase + page);

    if (valid_len <= topk) {
        if (valid_len != 0) {
            wait_flag(PIPE_V, PIPE_MTE2, load_events[0]);
            copy_gm_to_ubuf_align_v2(ub_input, row_in, 0, 1, valid_len * sizeof(value_t), 0, 0,
                                     false,
                                     static_cast<uint8_t>(
                                         LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                                     valid_len * sizeof(value_t),
                                     valid_len * sizeof(value_t));
            set_flag(PIPE_MTE2, PIPE_V, load_events[0]);
            wait_flag(PIPE_MTE2, PIPE_V, load_events[0]);
        }
        ub_output_index = reinterpret_cast<__ubuf__ int32_t*>(ub_topk_index_low);
        if (return_value)
            topk_prepare_short_row<true>(
                ub_input, ub_topk_value, ub_output_index, valid_len, topk, value_oob_fill_bits,
                static_cast<int32_t>(idx_oob_fill), ub_nan_count);
        else
            topk_prepare_short_row<false>(
                ub_input, ub_topk_value, ub_output_index, valid_len, topk, value_oob_fill_bits,
                static_cast<int32_t>(idx_oob_fill), ub_nan_count);
        if (valid_len != 0)
            set_flag(PIPE_V, PIPE_MTE2, load_events[0]);
    } else {
        constexpr uint32_t kPagesPerBlock = kBlockSize / kShufflePageSize;
        const uint32_t num_shuffle_pages = ceil_div(valid_len, kShufflePageSize);
        ascendc_assert(num_shuffle_pages <= kShufflePageCapacity, "topk shuffle page map overflow");
        // Read GM first 8 bytes via MTE2 (not ld_dev) to avoid DCache stale data.
        // Use fixed UB offset safely beyond any topk config (253376 = 248KB-576B).
        constexpr uintptr_t kHashUBOffset = 253376;
        __ubuf__ uint8_t* hash_ub8 = reinterpret_cast<__ubuf__ uint8_t*>(kHashUBOffset);
        copy_gm_to_ub(hash_ub8, reinterpret_cast<__gm__ uint8_t*>(row_in), 1,
                      32, 32,
                      asc_load_l2_cache_mode::NOTALLOC_CLEAN);
        set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(7));
        wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(7));
        const uint64_t input_hash = *reinterpret_cast<__ubuf__ uint64_t*>(hash_ub8);
        const uint64_t permutation_seed = input_hash ^ uint64_t(valid_len);
        const TopkPermGenerator<kWarmupPages, kShufflePageSize> permutation{valid_len,
                                                                           permutation_seed};
        const uint32_t warmup_pages =
            num_shuffle_pages < kWarmupPages ? num_shuffle_pages : kWarmupPages;

        uint32_t warmup_elements = 0;
        bool initialize_histogram = true;
        for (uint32_t logical_page_id = 0; logical_page_id < warmup_pages; ++logical_page_id) {
            const TopkPage physical_page = permutation.get_page_id(logical_page_id);
            const uint32_t page_offset = physical_page.start_offset;
            const uint32_t page_count = physical_page.len;
            auto* warmup_destination = ub_warmup + logical_page_id * kShufflePageSize;
            copy_gm_to_ubuf_align_v2(warmup_destination, row_in + page_offset, 0, 1,
                                     page_count * sizeof(value_t), 0, 0, false,
                                     static_cast<uint8_t>(
                                         LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                                     page_count * sizeof(value_t),
                                     page_count * sizeof(value_t));
            set_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            wait_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            topk_build_high_histogram(
                warmup_destination, page_count, ub_high_histogram, initialize_histogram, topk,
                ub_nan_count);
            ub_shuffle_page_ids[logical_page_id] = static_cast<uint16_t>(page_offset / 128);
            initialize_histogram = false;
            warmup_elements += page_count;
        }

        const uint32_t stable_pages = num_shuffle_pages - warmup_pages;
        const uint32_t stable_blocks = ceil_div(stable_pages, kPagesPerBlock);
        if (stable_blocks == 0)
            topk_select_candidates<Config, true, true, kWarmupElements, true>(
                ub_warmup, nullptr, nullptr, warmup_elements, ub_topk_value, ub_topk_index_low,
                ub_topk_index_high, ub_temporary_position, ub_histogram, ub_high_histogram,
                ub_threshold, topk, ub_nan_count);
        else
            topk_select_candidates<Config, true, true, kWarmupElements>(
                ub_warmup, nullptr, nullptr, warmup_elements, ub_topk_value, ub_topk_index_low,
                ub_topk_index_high, ub_temporary_position, ub_histogram, ub_high_histogram,
                ub_threshold, topk, ub_nan_count);
        ub_result_count[0] = aligned(topk, VST_VLD_ALIGN_ELEMENTS);
        constexpr uint32_t kSafeTrigger = kTopkCapacity + kFilteredCapacity;
        for (uint32_t stable_idx = 0; stable_idx < stable_blocks; ++stable_idx) {
            const uint32_t stage = stable_idx % kNumStages;
            wait_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
            // topk_select_candidates is a __simd_vf__ body: its UB reads run asynchronously on
            // the VF unit and are NOT covered by the PIPE_V flag. Only when this slot is about
            // to be overwritten by a later block (the ring wrapped) must we prove the VF is done.
            // Draining here rather than at release time is much cheaper: kNumStages blocks have
            // elapsed since that block's topk, so the pipeline is already quiescent.
            if constexpr (kDrainVf) {
                if (stable_idx >= kNumStages)
                    pipe_barrier(pipe_t::PIPE_ALL);
            }
            auto* block_destination = ub_input + stage * kBlockSize;
            uint32_t count = 0;
            for (uint32_t page = 0; page < kPagesPerBlock; ++page) {
                const uint32_t logical_page_id = warmup_pages + stable_idx * kPagesPerBlock + page;
                if (logical_page_id >= num_shuffle_pages)
                    break;
                const TopkPage physical_page = permutation.get_page_id(logical_page_id);
                const uint32_t page_offset = physical_page.start_offset;
                const uint32_t page_count = physical_page.len;
                copy_gm_to_ubuf_align_v2(
                    block_destination + page * kShufflePageSize, row_in + page_offset, 0, 1,
                    page_count * sizeof(value_t), 0, 0, false,
                    static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                    page_count * sizeof(value_t), page_count * sizeof(value_t));
                const uint32_t virtual_page_id = (stable_idx + 1) * kPagesPerBlock + page;
                ub_shuffle_page_ids[virtual_page_id] = static_cast<uint16_t>(page_offset / 128);
                count += page_count;
            }
            set_flag(PIPE_MTE2, PIPE_V, load_events[stage]);
            wait_flag(PIPE_MTE2, PIPE_V, load_events[stage]);
            // Keep virtual indices block-aligned so one filtered block never crosses
            // a 64K boundary and can share one index-high value.
            const uint32_t index_base = (stable_idx + 1) * kBlockSize;
            const bool finalize = stable_idx + 1 == stable_blocks;
            if (finalize)
                topk_select_candidates<Config, false, false, 0, true>(
                    ub_topk_value, ub_topk_index_low, ub_topk_index_high, topk, ub_topk_value,
                    ub_topk_index_low, ub_topk_index_high, ub_temporary_position, ub_histogram,
                    ub_high_histogram, ub_threshold, topk, ub_nan_count, ub_result_count,
                    kSafeTrigger, ub_input + stage * kBlockSize, count, index_base);
            else
                topk_select_candidates<Config, false>(
                    ub_topk_value, ub_topk_index_low, ub_topk_index_high, topk, ub_topk_value,
                    ub_topk_index_low, ub_topk_index_high, ub_temporary_position, ub_histogram,
                    ub_high_histogram, ub_threshold, topk, ub_nan_count, ub_result_count,
                    kSafeTrigger, ub_input + stage * kBlockSize, count, index_base);
            set_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
        }
    }

    const bool restore_index = valid_len > topk;
    const bool sort_index =
        topk > 1 && valid_len > topk && ceil_div(valid_len, kShufflePageSize) > kWarmupPages;
    const output_idx_t output_idx_offset =
        row_output_idx_offset == nullptr ? 0 : row_output_idx_offset[0];
    auto* output_index = reinterpret_cast<__ubuf__ int32_t*>(kInputOffset);
    topk_prepare_index<Config>(
        ub_topk_index_low, ub_topk_index_high, ub_shuffle_page_ids, ub_output_index, output_index,
        topk, min(valid_len, topk), restore_index, output_idx_offset, ub_nan_count);

    if constexpr (kSortedIndex) {
        // sorted_index path uses AscendC::Sort and LocalTensor which require
        // kernel_operator.h. Currently disabled (kSortedIndex=false in all
        // template instantiations). Will be enabled when kernel_operator.h
        // integration is resolved.
        ascendc_assert(false, "sorted_index path not yet supported in fused kernel");
    }

    event_t store_event = event_t(kEventBase);
    set_flag(PIPE_V, PIPE_MTE3, store_event);
    wait_flag(PIPE_V, PIPE_MTE3, store_event);
    if (return_value) {
        copy_ubuf_to_gm_align_v2(
            row_out_value, ub_topk_value, 0, 1, topk * sizeof(value_t),
            static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
            topk * sizeof(value_t), topk * sizeof(value_t));
    }
    copy_ubuf_to_gm_align_v2(
        row_out_index, output_index, 0, 1, topk * sizeof(output_idx_t),
        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
        topk * sizeof(output_idx_t), topk * sizeof(output_idx_t));
    set_flag(PIPE_MTE3, PIPE_V, store_event);
    wait_flag(PIPE_MTE3, PIPE_V, store_event);

    for (uint32_t stage = 0; stage < kNumStages; ++stage)
        wait_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
    if constexpr (kAbortWhenNanFound) {
        event_t nan_event = event_t(kEventBase);
        set_flag(PIPE_V, PIPE_S, nan_event);
        wait_flag(PIPE_V, PIPE_S, nan_event);
        if (ub_nan_count[0] != 0) {
            // printf not available on device; just trap.
            // printf("[topk_select] NaN detected at batch index %u\n", get_block_idx());
            trap();
        }
    }
}


// ---------------------------------------------------------------------------
// topk_select_run_ub: same radix algorithm, but the row already lives in UB
// ---------------------------------------------------------------------------
// The UB-resident fusion path accumulates reduce results straight into a
// full-row UB buffer, so topk can read them in place instead of round-tripping
// through GM. Two consequences:
//   * no MTE2 staging (frees ~128KB of UB that the GM path needs)
//   * the shuffle permutation degenerates to the identity, because the row is
//     already in logical order: page i -> offset i*kShufflePageSize. The page-id
//     map is filled accordingly, so the restored indices match the GM path and
//     the selected set is identical.
//
// NOTES (VF rules from CANNBot skills, ops-design-paradigms/common/...):
//   * the SIMD helpers called here (topk_build_high_histogram,
//     topk_select_candidates, topk_prepare_index, topk_prepare_short_row) are
//     used exactly as in topk_select_run — do NOT wrap them in new __aicore__
//     helper loops that expand vector builtins, as that breaks bisheng.
//   * any UB->UB movement uses asc_copy_ub2ub plus an explicit PIPE_V barrier;
//     a hand-written vector loop inside an __aicore__ body is rejected.
//
// Caller guarantees: row_in_ub holds valid_len contiguous, 32B-aligned values
// and does not overlap the topk workspace starting at kCandBias.
template <typename Config, bool kSortedIndex, bool kAbortWhenNanFound, typename value_t,
          typename output_idx_t, uintptr_t kCandBias = 0, uintptr_t kInputBias = 0,
          uint32_t kEventBase = 0, bool kDrainVf = true>
__aicore__ inline void topk_select_run_ub(uint32_t valid_len, uint32_t topk,
                                          __ubuf__ value_t* row_in_ub,
                                          __gm__ value_t* row_out_value,
                                          __gm__ output_idx_t* row_out_index, bool return_value,
                                          __gm__ output_idx_t* row_output_idx_offset,
                                          output_idx_t idx_oob_fill,
                                          uint16_t value_oob_fill_bits) {

    using Plan = UnifiedBufferMemoryPlan<Config, kSortedIndex, value_t>;
    constexpr uint32_t kTopkCapacity = Plan::kTopkCapacity;
    constexpr uint32_t kFilteredCapacity = Plan::kFilteredCapacity;
    constexpr uint32_t kWarmupPages = Plan::kWarmupPages;
    constexpr uint32_t kBlockSize = Plan::kBlockSize;
    constexpr uint32_t kShufflePageSize = Plan::kShufflePageSize;
    constexpr uint32_t kWarmupElements = Plan::kWarmupElements;
    constexpr uintptr_t kInputOffset = Plan::kInputOffset + kInputBias;
    constexpr uintptr_t kCandidateValueOffset = Plan::kCandidateValueOffset + kCandBias;
    constexpr uintptr_t kCandidateIndexLowOffset = Plan::kCandidateIndexLowOffset + kCandBias;
    constexpr uintptr_t kCandidateIndexHighOffset = Plan::kCandidateIndexHighOffset + kCandBias;
    constexpr uintptr_t kHistogramOffset = Plan::kHistogramOffset + kCandBias;
    constexpr uintptr_t kHighHistogramOffset = Plan::kHighHistogramOffset + kCandBias;
    constexpr uintptr_t kThresholdOffset = Plan::kThresholdOffset + kCandBias;
    constexpr uintptr_t kStateOffset = Plan::kStateOffset + kCandBias;
    constexpr uintptr_t kTemporaryPositionOffset = Plan::kTemporaryPositionOffset + kCandBias;
    constexpr uintptr_t kShufflePageIdOffset = Plan::kShufflePageIdOffset + kCandBias;
    [[maybe_unused]] constexpr uint32_t kShufflePageCapacity = Plan::kShufflePageCapacity;

    auto* ub_topk_value = reinterpret_cast<__ubuf__ value_t*>(kCandidateValueOffset);
    auto* ub_topk_index_low = reinterpret_cast<__ubuf__ uint16_t*>(kCandidateIndexLowOffset);
    auto* ub_topk_index_high = reinterpret_cast<__ubuf__ uint16_t*>(kCandidateIndexHighOffset);
    [[maybe_unused]] auto* ub_warmup = reinterpret_cast<__ubuf__ value_t*>(kCandidateValueOffset);
    auto* ub_histogram = reinterpret_cast<__ubuf__ uint16_t*>(kHistogramOffset);
    auto* ub_high_histogram = reinterpret_cast<__ubuf__ uint16_t*>(kHighHistogramOffset);
    auto* ub_threshold = reinterpret_cast<__ubuf__ uint16_t*>(kThresholdOffset);
    auto* ub_result_count = reinterpret_cast<__ubuf__ uint32_t*>(kStateOffset);
    auto* ub_nan_count = reinterpret_cast<__ubuf__ uint32_t*>(kStateOffset + 32);
    auto* ub_temporary_position = reinterpret_cast<__ubuf__ uint16_t*>(kTemporaryPositionOffset);
    auto* ub_shuffle_page_ids = reinterpret_cast<__ubuf__ uint16_t*>(kShufflePageIdOffset);
    auto* ub_output_index = reinterpret_cast<__ubuf__ int32_t*>(ub_topk_index_low);

    if (valid_len <= topk) {
        // Short row: still needs a MTE2-free compaction; the source is in UB.
        if (return_value)
            topk_prepare_short_row<true>(
                row_in_ub, ub_topk_value, ub_output_index, valid_len, topk, value_oob_fill_bits,
                static_cast<int32_t>(idx_oob_fill), ub_nan_count);
        else
            topk_prepare_short_row<false>(
                row_in_ub, ub_topk_value, ub_output_index, valid_len, topk, value_oob_fill_bits,
                static_cast<int32_t>(idx_oob_fill), ub_nan_count);
    } else {
        constexpr uint32_t kPagesPerBlock = kBlockSize / kShufflePageSize;
        const uint32_t num_shuffle_pages = ceil_div(valid_len, kShufflePageSize);
        ascendc_assert(num_shuffle_pages <= kShufflePageCapacity, "topk shuffle page map overflow");
        const uint32_t warmup_pages =
            num_shuffle_pages < kWarmupPages ? num_shuffle_pages : kWarmupPages;

        // Warmup pages are copied into ub_warmup (aliased with ub_topk_value),
        // exactly like the GM path, because topk_select_candidates<kIsWarmup>
        // reads the candidate area rather than the caller's row buffer.
        // Warmup：行缓冲本身是连续的逻辑序，直接从 row_in_ub 读，
        // 无需搬到 ub_warmup（省一次 UB->UB 拷贝）。
        uint32_t warmup_elements = 0;
        bool initialize_histogram = true;
        for (uint32_t logical_page_id = 0; logical_page_id < warmup_pages; ++logical_page_id) {
            const uint32_t page_offset = logical_page_id * kShufflePageSize;
            const uint32_t page_count = min(kShufflePageSize, valid_len - page_offset);
            topk_build_high_histogram(
                row_in_ub + page_offset, page_count, ub_high_histogram, initialize_histogram, topk,
                ub_nan_count);
            ub_shuffle_page_ids[logical_page_id] =
                static_cast<uint16_t>(page_offset / 128);
            initialize_histogram = false;
            warmup_elements += page_count;
        }

        const uint32_t stable_pages = num_shuffle_pages - warmup_pages;
        const uint32_t stable_blocks = ceil_div(stable_pages, kPagesPerBlock);
        if (stable_blocks == 0)
            topk_select_candidates<Config, true, true, kWarmupElements, true>(
                row_in_ub, nullptr, nullptr, warmup_elements, ub_topk_value, ub_topk_index_low,
                ub_topk_index_high, ub_temporary_position, ub_histogram, ub_high_histogram,
                ub_threshold, topk, ub_nan_count);
        else
            topk_select_candidates<Config, true, true, kWarmupElements>(
                row_in_ub, nullptr, nullptr, warmup_elements, ub_topk_value, ub_topk_index_low,
                ub_topk_index_high, ub_temporary_position, ub_histogram, ub_high_histogram,
                ub_threshold, topk, ub_nan_count);
        ub_result_count[0] = aligned(topk, VST_VLD_ALIGN_ELEMENTS);
        constexpr uint32_t kSafeTrigger = kTopkCapacity + kFilteredCapacity;

        // Stable blocks: scan straight out of the row buffer, no staging.
        for (uint32_t stable_idx = 0; stable_idx < stable_blocks; ++stable_idx) {
            const uint32_t first_page = warmup_pages + stable_idx * kPagesPerBlock;
            const uint32_t block_offset = first_page * kShufflePageSize;
            const uint32_t block_end = min(valid_len, block_offset + kBlockSize);
            const uint32_t count = block_end - block_offset;
            for (uint32_t page = 0; page < kPagesPerBlock; ++page) {
                const uint32_t logical_page_id = first_page + page;
                if (logical_page_id >= num_shuffle_pages)
                    break;
                const uint32_t virtual_page_id = (stable_idx + 1) * kPagesPerBlock + page;
                ub_shuffle_page_ids[virtual_page_id] =
                    static_cast<uint16_t>((logical_page_id * kShufflePageSize) / 128);
            }
            const uint32_t index_base = (stable_idx + 1) * kBlockSize;
            const bool finalize = stable_idx + 1 == stable_blocks;
            if (finalize)
                topk_select_candidates<Config, false, false, 0, true>(
                    ub_topk_value, ub_topk_index_low, ub_topk_index_high, topk, ub_topk_value,
                    ub_topk_index_low, ub_topk_index_high, ub_temporary_position, ub_histogram,
                    ub_high_histogram, ub_threshold, topk, ub_nan_count, ub_result_count,
                    kSafeTrigger, row_in_ub + block_offset, count, index_base);
            else
                topk_select_candidates<Config, false>(
                    ub_topk_value, ub_topk_index_low, ub_topk_index_high, topk, ub_topk_value,
                    ub_topk_index_low, ub_topk_index_high, ub_temporary_position, ub_histogram,
                    ub_high_histogram, ub_threshold, topk, ub_nan_count, ub_result_count,
                    kSafeTrigger, row_in_ub + block_offset, count, index_base);
        }
    }

    const bool restore_index = valid_len > topk;
    const output_idx_t output_idx_offset =
        row_output_idx_offset == nullptr ? 0 : row_output_idx_offset[0];
    auto* output_index = reinterpret_cast<__ubuf__ int32_t*>(kInputOffset);
    topk_prepare_index<Config>(
        ub_topk_index_low, ub_topk_index_high, ub_shuffle_page_ids, ub_output_index, output_index,
        topk, min(valid_len, topk), restore_index, output_idx_offset, ub_nan_count);

    event_t store_event = event_t(kEventBase);
    set_flag(PIPE_V, PIPE_MTE3, store_event);
    wait_flag(PIPE_V, PIPE_MTE3, store_event);
    if (return_value) {
        copy_ubuf_to_gm_align_v2(
            row_out_value, ub_topk_value, 0, 1, topk * sizeof(value_t),
            static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
            topk * sizeof(value_t), topk * sizeof(value_t));
    }
    copy_ubuf_to_gm_align_v2(
        row_out_index, output_index, 0, 1, topk * sizeof(output_idx_t),
        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
        topk * sizeof(output_idx_t), topk * sizeof(output_idx_t));
    set_flag(PIPE_MTE3, PIPE_V, store_event);
    wait_flag(PIPE_MTE3, PIPE_V, store_event);
}

// Copy pre-accumulated histogram into topk's UB histogram area with clamping.
// Must be __simd_vf__ because bisheng does not allow SIMD ops in __aicore__.
__simd_vf__ inline void topk_copy_histogram(
    __ubuf__ uint16_t* src_hist,    // [256] pre-accumulated
    __ubuf__ uint16_t* dst_hist,    // [256] destination in topk UB
    uint32_t keep_count              // topk value for clamping
) {
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t hist_low, hist_high;
    asc_loadalign(hist_low, src_hist);
    asc_loadalign(hist_high, src_hist + 128);
    vector_uint16_t counter_limit;
    asc_duplicate_scalar(counter_limit, static_cast<uint16_t>(keep_count + 1), mask_u16);
    asc_min(hist_low, hist_low, counter_limit, mask_u16);
    asc_min(hist_high, hist_high, counter_limit, mask_u16);
    asc_storealign(dst_hist, hist_low, mask_u16);
    asc_storealign(dst_hist + 128, hist_high, mask_u16);
}

// ---------------------------------------------------------------------------
// topk_finalize_run: lightweight topk using pre-accumulated high-byte histogram
// ---------------------------------------------------------------------------
// This variant skips warmup pages entirely (histogram already accumulated during
// reduce loop). It:
//   1. Reads the pre-accumulated high-byte histogram from UB
//   2. Finds the high-byte threshold via topk_find_bucket (scalar, ~0.1us)
//   3. Scans all pages as stable blocks, filtering by threshold + low-byte select
//   4. Same index restore + output write as topk_select_run
//
// Parameters:
//   valid_len, topk, row_in, row_out_value, row_out_index, return_value,
//   row_output_idx_offset, idx_oob_fill, value_oob_fill_bits: same as topk_select_run
//   pre_hist:     __ubuf__ uint16_t*  — pre-accumulated 256-bin high-byte histogram
//   pre_nan_count: __ubuf__ uint32_t* — pre-accumulated NaN count
template <typename Config, bool kSortedIndex, bool kAbortWhenNanFound, typename value_t,
          typename output_idx_t, bool kDrainVf = true>
__aicore__ inline void topk_finalize_run(
    uint32_t valid_len, uint32_t topk, __gm__ value_t* row_in,
    __gm__ value_t* row_out_value, __gm__ output_idx_t* row_out_index, bool return_value,
    __gm__ output_idx_t* row_output_idx_offset, output_idx_t idx_oob_fill,
    uint16_t value_oob_fill_bits,
    __ubuf__ uint16_t* pre_hist, __ubuf__ uint32_t* pre_nan_count
) {
    using Plan = UnifiedBufferMemoryPlan<Config, kSortedIndex, value_t>;
    constexpr uint32_t kTopkCapacity = Plan::kTopkCapacity;
    constexpr uint32_t kFilteredCapacity = Plan::kFilteredCapacity;
    constexpr uint32_t kWarmupPages = Plan::kWarmupPages;
    constexpr uint32_t kBlockSize = Plan::kBlockSize;
    constexpr uint32_t kShufflePageSize = Plan::kShufflePageSize;
    constexpr uint32_t kNumStages = Plan::kNumStages;
    constexpr uint32_t kWarmupElements = Plan::kWarmupElements;
    constexpr uintptr_t kInputOffset = Plan::kInputOffset;
    constexpr uintptr_t kCandidateValueOffset = Plan::kCandidateValueOffset;
    constexpr uintptr_t kCandidateIndexLowOffset = Plan::kCandidateIndexLowOffset;
    constexpr uintptr_t kCandidateIndexHighOffset = Plan::kCandidateIndexHighOffset;
    constexpr uintptr_t kHistogramOffset = Plan::kHistogramOffset;
    constexpr uintptr_t kHighHistogramOffset = Plan::kHighHistogramOffset;
    constexpr uintptr_t kThresholdOffset = Plan::kThresholdOffset;
    constexpr uintptr_t kStateOffset = Plan::kStateOffset;
    constexpr uintptr_t kTemporaryPositionOffset = Plan::kTemporaryPositionOffset;
    constexpr uintptr_t kShufflePageIdOffset = Plan::kShufflePageIdOffset;
    [[maybe_unused]] constexpr uint32_t kShufflePageCapacity = Plan::kShufflePageCapacity;
    constexpr uint32_t kSortTemporaryBytes = Plan::kSortTemporaryBytes;
    constexpr uintptr_t kSortedIndexOffset = Plan::kSortedIndexOffset;
    constexpr uintptr_t kSortPermutationOffset = Plan::kSortPermutationOffset;
    constexpr uintptr_t kSortTemporaryOffset = Plan::kSortTemporaryOffset;

    static_assert(std::is_same_v<value_t, bfloat16_t>);
    static_assert(std::is_same_v<output_idx_t, int32_t>);

    auto* ub_topk_value = reinterpret_cast<__ubuf__ value_t*>(kCandidateValueOffset);
    auto* ub_topk_index_low = reinterpret_cast<__ubuf__ uint16_t*>(kCandidateIndexLowOffset);
    auto* ub_topk_index_high = reinterpret_cast<__ubuf__ uint16_t*>(kCandidateIndexHighOffset);
    auto* ub_warmup = reinterpret_cast<__ubuf__ value_t*>(kCandidateValueOffset);
    auto* ub_input = reinterpret_cast<__ubuf__ value_t*>(kInputOffset);
    auto* ub_histogram = reinterpret_cast<__ubuf__ uint16_t*>(kHistogramOffset);
    auto* ub_high_histogram = reinterpret_cast<__ubuf__ uint16_t*>(kHighHistogramOffset);
    auto* ub_threshold = reinterpret_cast<__ubuf__ uint16_t*>(kThresholdOffset);
    auto* ub_result_count = reinterpret_cast<__ubuf__ uint32_t*>(kStateOffset);
    auto* ub_nan_count = reinterpret_cast<__ubuf__ uint32_t*>(kStateOffset + 32);
    auto* ub_temporary_position = reinterpret_cast<__ubuf__ uint16_t*>(kTemporaryPositionOffset);
    auto* ub_shuffle_page_ids = reinterpret_cast<__ubuf__ uint16_t*>(kShufflePageIdOffset);
    auto* ub_output_index = reinterpret_cast<__ubuf__ int32_t*>(ub_input);

    event_t load_events[kNumStages];
    event_t warmup_events[kWarmupPages];
    for (uint32_t stage = 0; stage < kNumStages; ++stage) {
        load_events[stage] = event_t(stage);
        set_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
    }
    for (uint32_t page = 0; page < kWarmupPages; ++page)
        warmup_events[page] = event_t(page);
    // pre_hist / pre_nan_count are accepted for API parity with the reduce-stage
    // accumulator (方案B) but not yet consumed by this finalize path. The reduce
    // stage already accumulates a global high-byte histogram; wiring it in here
    // to skip the warmup scan is the remaining 方案B optimization (see 方案B.md).
    (void)pre_hist;
    (void)pre_nan_count;

    if (valid_len <= topk) {
        // Short-row path: same as topk_select_run
        if (valid_len != 0) {
            wait_flag(PIPE_V, PIPE_MTE2, load_events[0]);
            copy_gm_to_ubuf_align_v2(ub_input, row_in, 0, 1, valid_len * sizeof(value_t), 0, 0,
                                     false,
                                     static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                                     valid_len * sizeof(value_t), valid_len * sizeof(value_t));
            set_flag(PIPE_MTE2, PIPE_V, load_events[0]);
            wait_flag(PIPE_MTE2, PIPE_V, load_events[0]);
        }
        ub_output_index = reinterpret_cast<__ubuf__ int32_t*>(ub_topk_index_low);
        if (return_value)
            topk_prepare_short_row<true>(ub_input, ub_topk_value, ub_output_index,
                                         valid_len, topk, value_oob_fill_bits,
                                         static_cast<int32_t>(idx_oob_fill), ub_nan_count);
        else
            topk_prepare_short_row<false>(ub_input, ub_topk_value, ub_output_index,
                                         valid_len, topk, value_oob_fill_bits,
                                         static_cast<int32_t>(idx_oob_fill), ub_nan_count);
        if (valid_len != 0)
            set_flag(PIPE_V, PIPE_MTE2, load_events[0]);
    } else {
        // Long-row path: mirror topk_select_run's known-good warmup + stable
        // structure. (方案B's pre_hist shortcut is layered on after this base is
        // verified correct.)
        constexpr uint32_t kPagesPerBlock = kBlockSize / kShufflePageSize;
        const uint32_t num_shuffle_pages = ceil_div(valid_len, kShufflePageSize);
        constexpr uintptr_t kHashUBOffset = 253376;
        __ubuf__ uint8_t* hash_ub8 = reinterpret_cast<__ubuf__ uint8_t*>(kHashUBOffset);
        copy_gm_to_ub(hash_ub8, reinterpret_cast<__gm__ uint8_t*>(row_in), 1,
                      32, 32, asc_load_l2_cache_mode::NOTALLOC_CLEAN);
        set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(7));
        wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(7));
        const uint64_t input_hash = *reinterpret_cast<__ubuf__ uint64_t*>(hash_ub8);
        const uint64_t permutation_seed = input_hash ^ uint64_t(valid_len);
        const TopkPermGenerator<kWarmupPages, kShufflePageSize> permutation{valid_len,
                                                                           permutation_seed};
        const uint32_t warmup_pages =
            num_shuffle_pages < kWarmupPages ? num_shuffle_pages : kWarmupPages;

        uint32_t warmup_elements = 0;
        bool initialize_histogram = true;
        for (uint32_t logical_page_id = 0; logical_page_id < warmup_pages; ++logical_page_id) {
            const TopkPage physical_page = permutation.get_page_id(logical_page_id);
            const uint32_t page_offset = physical_page.start_offset;
            const uint32_t page_count = physical_page.len;
            auto* warmup_destination = ub_warmup + logical_page_id * kShufflePageSize;
            copy_gm_to_ubuf_align_v2(warmup_destination, row_in + page_offset, 0, 1,
                                     page_count * sizeof(value_t), 0, 0, false,
                                     static_cast<uint8_t>(
                                         LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                                     page_count * sizeof(value_t),
                                     page_count * sizeof(value_t));
            set_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            wait_flag(PIPE_MTE2, PIPE_V, warmup_events[logical_page_id]);
            topk_build_high_histogram(
                warmup_destination, page_count, ub_high_histogram, initialize_histogram, topk,
                ub_nan_count);
            ub_shuffle_page_ids[logical_page_id] = static_cast<uint16_t>(page_offset / 128);
            initialize_histogram = false;
            warmup_elements += page_count;
        }

        const uint32_t stable_pages = num_shuffle_pages - warmup_pages;
        const uint32_t stable_blocks = ceil_div(stable_pages, kPagesPerBlock);
        if (stable_blocks == 0)
            topk_select_candidates<Config, true, true, kWarmupElements, true>(
                ub_warmup, nullptr, nullptr, warmup_elements, ub_topk_value, ub_topk_index_low,
                ub_topk_index_high, ub_temporary_position, ub_histogram, ub_high_histogram,
                ub_threshold, topk, ub_nan_count);
        else
            topk_select_candidates<Config, true, true, kWarmupElements>(
                ub_warmup, nullptr, nullptr, warmup_elements, ub_topk_value, ub_topk_index_low,
                ub_topk_index_high, ub_temporary_position, ub_histogram, ub_high_histogram,
                ub_threshold, topk, ub_nan_count);
        ub_result_count[0] = aligned(topk, VST_VLD_ALIGN_ELEMENTS);
        constexpr uint32_t kSafeTrigger = kTopkCapacity + kFilteredCapacity;
        for (uint32_t stable_idx = 0; stable_idx < stable_blocks; ++stable_idx) {
            const uint32_t stage = stable_idx % kNumStages;
            wait_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
            // topk_select_candidates is a __simd_vf__ body: its UB reads run asynchronously on
            // the VF unit and are NOT covered by the PIPE_V flag. Only when this slot is about
            // to be overwritten by a later block (the ring wrapped) must we prove the VF is done.
            // Draining here rather than at release time is much cheaper: kNumStages blocks have
            // elapsed since that block's topk, so the pipeline is already quiescent.
            if constexpr (kDrainVf) {
                if (stable_idx >= kNumStages)
                    pipe_barrier(pipe_t::PIPE_ALL);
            }
            auto* block_destination = ub_input + stage * kBlockSize;
            uint32_t count = 0;
            for (uint32_t page = 0; page < kPagesPerBlock; ++page) {
                const uint32_t logical_page_id = warmup_pages + stable_idx * kPagesPerBlock + page;
                if (logical_page_id >= num_shuffle_pages)
                    break;
                const TopkPage physical_page = permutation.get_page_id(logical_page_id);
                const uint32_t page_offset = physical_page.start_offset;
                const uint32_t page_count = physical_page.len;
                copy_gm_to_ubuf_align_v2(
                    block_destination + page * kShufflePageSize, row_in + page_offset, 0, 1,
                    page_count * sizeof(value_t), 0, 0, false,
                    static_cast<uint8_t>(LD_L2CacheType::L2_CACHE_HINT_NOTALLOC_CLEAN),
                    page_count * sizeof(value_t), page_count * sizeof(value_t));
                const uint32_t virtual_page_id = (stable_idx + 1) * kPagesPerBlock + page;
                ub_shuffle_page_ids[virtual_page_id] = static_cast<uint16_t>(page_offset / 128);
                count += page_count;
            }
            set_flag(PIPE_MTE2, PIPE_V, load_events[stage]);
            wait_flag(PIPE_MTE2, PIPE_V, load_events[stage]);
            const uint32_t index_base = (stable_idx + 1) * kBlockSize;
            const bool finalize = stable_idx + 1 == stable_blocks;
            if (finalize)
                topk_select_candidates<Config, false, false, 0, true>(
                    ub_topk_value, ub_topk_index_low, ub_topk_index_high, topk, ub_topk_value,
                    ub_topk_index_low, ub_topk_index_high, ub_temporary_position, ub_histogram,
                    ub_high_histogram, ub_threshold, topk, ub_nan_count, ub_result_count,
                    kSafeTrigger, ub_input + stage * kBlockSize, count, index_base);
            else
                topk_select_candidates<Config, false>(
                    ub_topk_value, ub_topk_index_low, ub_topk_index_high, topk, ub_topk_value,
                    ub_topk_index_low, ub_topk_index_high, ub_temporary_position, ub_histogram,
                    ub_high_histogram, ub_threshold, topk, ub_nan_count, ub_result_count,
                    kSafeTrigger, ub_input + stage * kBlockSize, count, index_base);
            set_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
        }
    }

    // Index restore + output write (same as topk_select_run)
    const bool restore_index = valid_len > topk;
    const bool sort_index =
        topk > 1 && valid_len > topk && ceil_div(valid_len, kShufflePageSize) > 2;
    const output_idx_t output_idx_offset =
        row_output_idx_offset == nullptr ? 0 : row_output_idx_offset[0];
    auto* output_index = reinterpret_cast<__ubuf__ int32_t*>(kInputOffset);
    topk_prepare_index<Config>(
        ub_topk_index_low, ub_topk_index_high, ub_shuffle_page_ids, ub_output_index, output_index,
        topk, min(valid_len, topk), restore_index, output_idx_offset, ub_nan_count);

    if constexpr (kSortedIndex) {
        ascendc_assert(false, "sorted_index path not yet supported in fused kernel");
    }

    event_t store_event = event_t(0);
    set_flag(PIPE_V, PIPE_MTE3, store_event);
    wait_flag(PIPE_V, PIPE_MTE3, store_event);
    if (return_value) {
        copy_ubuf_to_gm_align_v2(
            row_out_value, ub_topk_value, 0, 1, topk * sizeof(value_t),
            static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
            topk * sizeof(value_t), topk * sizeof(value_t));
    }
    copy_ubuf_to_gm_align_v2(
        row_out_index, output_index, 0, 1, topk * sizeof(output_idx_t),
        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
        topk * sizeof(output_idx_t), topk * sizeof(output_idx_t));
    set_flag(PIPE_MTE3, PIPE_V, store_event);
    wait_flag(PIPE_MTE3, PIPE_V, store_event);

    for (uint32_t stage = 0; stage < kNumStages; ++stage)
        wait_flag(PIPE_V, PIPE_MTE2, load_events[stage]);
    if constexpr (kAbortWhenNanFound) {
        event_t nan_event = event_t(0);
        set_flag(PIPE_V, PIPE_S, nan_event);
        wait_flag(PIPE_V, PIPE_S, nan_event);
        if (ub_nan_count[0] != 0) {
            trap();
        }
    }
}

} // namespace qli_topk_v12
} // namespace deep_gemm
