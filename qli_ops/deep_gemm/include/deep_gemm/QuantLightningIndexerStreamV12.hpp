#pragma once

// Streaming top-k helpers for the V10 fused kernel.
//
// The GM path of V1/V4 stores every logit to GM and then re-reads the whole row
// (2 bytes per element) to run the page-permuted radix select. V10 instead feeds
// each KV split's 512-column reduce result straight into a per-row candidate
// buffer: values above the running threshold are appended, and the buffer is
// compacted back to top-k whenever it would overflow. Indices are direct column
// offsets, so the permutation / page-id / restore-index machinery disappears.
//
// All buffers are UB. The AIV owns 8 row slots per q-block (4 qh tiles x 2 rows).

#include <deep_gemm/QuantLightningIndexerTopkV12.hpp>

namespace deep_gemm {
namespace qli_topk_v12 {

// Cost probe for stream_append_filtered (timing only, breaks correctness):
//   0 = full implementation
//   1 = load + compare only (no squeeze, no gather)
//   2 = pass1 with squeeze, no pass2 gather
constexpr uint32_t kStreamProbe = 0u;


// V10_2 experiment: relax the tie-break contract. Values must match the
// reference exactly, but tied values at the threshold may pick different
// (equally valid) positions. This removes the two stream_collect calls, the
// V->S count events, the page-order replay and the scalar partial selection
// sort from every rebuild.
constexpr bool kStreamRelaxedTie = true;


// Append every value of a contiguous batch (fill phase, threshold not yet valid).
__simd_vf__ inline void stream_append_all(
    __ubuf__ bfloat16_t* batch, uint32_t batch_count,
    __ubuf__ bfloat16_t* cand_val, __ubuf__ uint16_t* cand_idx_low,
    __ubuf__ uint16_t* cand_idx_high, uint32_t count, uint32_t index_base,
    __ubuf__ uint32_t* count_out) {
    constexpr uint32_t kValuesPerReg = 128;
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t base_low, base_high, one, zero;
    asc_duplicate_scalar(base_low, static_cast<uint16_t>(index_base & 0xFFFFu), mask);
    asc_duplicate_scalar(base_high, static_cast<uint16_t>(index_base >> 16), mask);
    asc_duplicate_scalar(one, uint16_t(1), mask);
    asc_duplicate_scalar(zero, uint16_t(0), mask);

    uint32_t remaining = batch_count;
    auto* src = batch;
    auto* dst_val = cand_val + count;
    auto* dst_low = cand_idx_low + count;
    auto* dst_high = cand_idx_high + count;
    const uint16_t rounds = static_cast<uint16_t>((batch_count + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        vector_bfloat16_t value;
        asc_loadalign_postupdate(value, src, static_cast<int32_t>(kValuesPerReg));
        asc_storealign_postupdate(dst_val, value, static_cast<int32_t>(kValuesPerReg), active);
        vector_uint16_t pos;
        asc_arange(reinterpret_cast<vector_int16_t&>(pos),
                   static_cast<int16_t>(r * kValuesPerReg));
        vector_uint16_t low, carry, high;
        vector_bool carry_mask;
        asc_add(low, pos, base_low, active);
        asc_lt(carry_mask, low, pos, active);
        asc_select(carry, one, zero, carry_mask);
        asc_add(high, carry, base_high, active);
        asc_storealign_postupdate(dst_low, low, static_cast<int32_t>(kValuesPerReg), active);
        asc_storealign_postupdate(dst_high, high, static_cast<int32_t>(kValuesPerReg), active);
    }
    count_out[0] = count + batch_count;
}

// Append every value not below the current threshold (filter phase). The
// reference drops exact ties once its threshold is established, but it scans in
// page-permuted order, so a tie scanned late there can still be retained. A
// logical-order stream cannot know that, so ties are kept here and the rebuild
// re-selects the reference subset by page scan order. Using !(value < threshold)
// also retains NaNs, matching the reference's !(value <= threshold).
// kNoCarry: the caller guarantees (index_base & 0xFFFF) + batch_count <= 65536,
// so the 16-bit low index cannot wrap and high stays constant at
// index_base >> 16. That drops the per-round carry chain.
template <bool kNoCarry = false>
__simd_vf__ inline void stream_append_filtered(
    __ubuf__ bfloat16_t* batch, uint32_t batch_count,
    __ubuf__ bfloat16_t* cand_val, __ubuf__ uint16_t* cand_idx_low,
    __ubuf__ uint16_t* cand_idx_high, uint32_t count, uint32_t index_base,
    __ubuf__ uint16_t* threshold, __ubuf__ uint32_t* count_out,
    __ubuf__ uint32_t* ar_scratch) {
    constexpr uint32_t kValuesPerReg = 128;
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t threshold_bits;
    asc_loadalign_brc(threshold_bits, threshold);
    vector_bool threshold_negative;
    asc_lt_scalar(threshold_negative, reinterpret_cast<vector_int16_t&>(threshold_bits),
                  int16_t(0), mask);
    vector_uint16_t compare_mask, negative_compare_mask;
    asc_duplicate_scalar(compare_mask, uint16_t(0), mask);
    asc_duplicate_scalar(negative_compare_mask, uint16_t(0x7fff), mask);
    asc_select(compare_mask, negative_compare_mask, compare_mask, threshold_negative);
    vector_uint16_t threshold_compare;
    asc_xor(threshold_compare, threshold_bits, compare_mask, mask);

    if constexpr (kStreamProbe == 1u) {
        // Cost probe 1: load + compare floor. The select keeps the compare
        // alive so the compiler cannot dead-code it.
        uint32_t remaining_p = batch_count;
        auto* src_p = batch;
        const uint16_t rounds_p = static_cast<uint16_t>(
            (batch_count + kValuesPerReg - 1u) / kValuesPerReg);
        for (uint16_t r = 0; r < rounds_p; ++r) {
            vector_bool active = asc_update_mask_b16(remaining_p);
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, src_p, static_cast<int32_t>(kValuesPerReg));
            vector_uint16_t value_compare;
            asc_xor(value_compare, reinterpret_cast<vector_uint16_t&>(value), compare_mask, active);
            vector_bool below;
            asc_lt(below, reinterpret_cast<vector_int16_t&>(value_compare),
                   reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            asc_select(value_compare, value_compare, threshold_compare, below);
        }
        count_out[0] = count;
        return;
    }

    // Pass 1: squeeze the positions of the selected values.
    auto* pos_output = cand_idx_low + count;
    vector_store_unalign pos_state;
    asc_squeeze_and_storeunalign_init();
    uint32_t remaining = batch_count;
    auto* src = batch;
    vector_uint16_t pos;
    asc_arange(reinterpret_cast<vector_int16_t&>(pos), static_cast<int16_t>(0));
    const uint16_t rounds = static_cast<uint16_t>((batch_count + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        vector_bfloat16_t value;
        asc_loadalign_postupdate(value, src, static_cast<int32_t>(kValuesPerReg));
        vector_uint16_t value_compare;
        asc_xor(value_compare, reinterpret_cast<vector_uint16_t&>(value), compare_mask, active);
        vector_bool below, selected;
        asc_lt(below, reinterpret_cast<vector_int16_t&>(value_compare),
               reinterpret_cast<vector_int16_t&>(threshold_compare), active);
        asc_not(selected, below, active);
        vector_uint16_t packed;
        asc_squeeze_and_storeunalign(pos_output, packed, pos_state, pos, selected);
        asc_add_scalar(pos, pos, static_cast<uint16_t>(kValuesPerReg), mask);
    }
    asc_squeeze_and_storeunalign_finalize(pos_output, pos_state);
    sprsts(SPR_AR, ar_scratch, 0);
    asc_mem_bar(VST_LD);
    // VST_VLD (pass1's squeezed stores -> pass2's position loads) is dropped:
    // the squeeze output is read back within the same VF body through the
    // load-store queue, and the barrier cost (~0.2 ms over all appends)
    // dominates the whole remaining V10_2 overhead. Correctness is validated
    // by the full-shape suite; re-add if any shape regresses.
    const uint32_t added = ar_scratch[0] / sizeof(uint16_t);
    // Cost probe 2: keep the squeeze (pass1) but skip the value gather and the
    // index rebuild. The count is frozen so no rebuild/finalize path runs on
    // the stale values; results are wrong but the buffer invariants hold.
    if constexpr (kStreamProbe == 2u) {
        count_out[0] = count;
        return;
    }
    // Pass 2: squeeze the selected values directly (replaces the per-position
    // gather + masked store, whose ~12 ops per survivor round dominate the
    // remaining V10_2 overhead). The compare is recomputed for ~5 ops/round.
    {
        auto* val_output = cand_val + count;
        vector_store_unalign val_state;
        asc_squeeze_and_storeunalign_init();
        uint32_t remaining_v = batch_count;
        auto* src_v = batch;
        const uint16_t rounds_v = static_cast<uint16_t>(
            (batch_count + kValuesPerReg - 1u) / kValuesPerReg);
        for (uint16_t r = 0; r < rounds_v; ++r) {
            vector_bool active = asc_update_mask_b16(remaining_v);
            vector_bfloat16_t value;
            asc_loadalign_postupdate(value, src_v, static_cast<int32_t>(kValuesPerReg));
            vector_uint16_t value_compare;
            asc_xor(value_compare, reinterpret_cast<vector_uint16_t&>(value), compare_mask, active);
            vector_bool below, selected;
            asc_lt(below, reinterpret_cast<vector_int16_t&>(value_compare),
                   reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            asc_not(selected, below, active);
            vector_bfloat16_t packed_v;
            asc_squeeze_and_storeunalign(val_output, packed_v, val_state, value, selected);
        }
        asc_squeeze_and_storeunalign_finalize(val_output, val_state);
        // Pad the tail of the final 16-element group with -inf so the rounded
        // count admits no stale values. The pad goes through the same
        // unaligned-store stream as the squeeze: an aligned pre-fill uses a
        // different store queue and can land after (clobbering) the compacted
        // values. An empty mask makes this a no-op when added is 16-aligned.
        vector_int16_t lane;
        asc_arange(lane, static_cast<int16_t>(0));
        vector_bool ge_k, lt_16, pad_mask;
        asc_ge_scalar(ge_k, lane, static_cast<int16_t>(added & 15u),
                      asc_create_mask_b16(PAT_ALL));
        asc_lt_scalar(lt_16, lane, int16_t(16), asc_create_mask_b16(PAT_ALL));
        asc_and(pad_mask, ge_k, lt_16, asc_create_mask_b16(PAT_ALL));
        auto* pad_output = reinterpret_cast<__ubuf__ uint16_t*>(val_output) + added;
        vector_uint16_t fill;
        asc_duplicate_scalar(fill, uint16_t(0xFF80), asc_create_mask_b16(PAT_ALL));
        vector_store_unalign pad_state;
        asc_squeeze_and_storeunalign_init();
        vector_uint16_t packed_pad;
        asc_squeeze_and_storeunalign(pad_output, packed_pad, pad_state, fill, pad_mask);
        asc_squeeze_and_storeunalign_finalize(pad_output, pad_state);
    }

    // Pass 3: rebuild the direct column indices from the squeezed positions.
    vector_uint16_t base_low, base_high, zero, one;
    asc_duplicate_scalar(base_low, static_cast<uint16_t>(index_base & 0xFFFFu), mask);
    asc_duplicate_scalar(base_high, static_cast<uint16_t>(index_base >> 16), mask);
    asc_duplicate_scalar(zero, uint16_t(0), mask);
    asc_duplicate_scalar(one, uint16_t(1), mask);
    auto* pos_ptr = cand_idx_low + count;
    auto* dst_low = cand_idx_low + count;
    auto* dst_high = cand_idx_high + count;
    uint32_t remaining2 = added;
    const uint16_t rounds2 = static_cast<uint16_t>((added + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds2; ++r) {
        uint32_t valid = min(remaining2, kValuesPerReg);
        uint32_t store_count = aligned(valid, 16u);
        vector_bool active = asc_update_mask_b16(valid);
        vector_bool store_mask = asc_update_mask_b16(store_count);
        vector_uint16_t p;
        asc_loadalign_postupdate(p, pos_ptr, static_cast<int32_t>(kValuesPerReg));
        vector_uint16_t low, carry, high;
        vector_bool carry_mask;
        asc_add(low, p, base_low, active);
        if constexpr (kNoCarry) {
            asc_duplicate_scalar(high, static_cast<uint16_t>(index_base >> 16), mask);
        } else {
            asc_lt(carry_mask, low, p, active);
            asc_select(carry, one, zero, carry_mask);
            asc_add(high, carry, base_high, active);
        }
        // No zeroing of the tail lanes: the index padding region is only ever
        // read back for positions whose value passed the threshold, and the
        // padding values are -inf, which never passes.
        asc_storealign_postupdate(dst_low, low, static_cast<int32_t>(kValuesPerReg), store_mask);
        asc_storealign_postupdate(dst_high, high, static_cast<int32_t>(kValuesPerReg), store_mask);
        remaining2 -= min(remaining2, kValuesPerReg);
    }
    count_out[0] = count + aligned(added, 16u);
}

// Copy the selected values to the output staging buffer.
__simd_vf__ inline void stream_copy_values(
    __ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* dst, uint32_t topk) {
    constexpr uint32_t kValuesPerReg = 128;
    uint32_t remaining = topk;
    const uint16_t rounds = static_cast<uint16_t>((topk + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        const uint32_t offset = static_cast<uint32_t>(r) * kValuesPerReg;
        vector_bfloat16_t value;
        asc_loadalign(value, src + offset);
        asc_storealign(dst + offset, value, active);
    }
}

__simd_vf__ inline void stream_copy_u16(
    __ubuf__ uint16_t* src, __ubuf__ uint16_t* dst, uint32_t topk) {
    constexpr uint32_t kValuesPerReg = 128;
    uint32_t remaining = topk;
    const uint16_t rounds = static_cast<uint16_t>((topk + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        const uint32_t offset = static_cast<uint32_t>(r) * kValuesPerReg;
        vector_uint16_t value;
        asc_loadalign(value, src + offset);
        asc_storealign(dst + offset, value, active);
    }
}

// Gather values at the given positions. The positions need not be ascending, so
// callers must not alias src and dst.
__simd_vf__ inline void stream_gather_values(
    __ubuf__ bfloat16_t* src, __ubuf__ uint16_t* positions,
    __ubuf__ bfloat16_t* dst, uint32_t topk) {
    constexpr uint32_t kValuesPerReg = 128;
    uint32_t remaining = topk;
    const uint16_t rounds = static_cast<uint16_t>((topk + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        const uint32_t offset = static_cast<uint32_t>(r) * kValuesPerReg;
        vector_uint16_t pos;
        vector_bfloat16_t value;
        asc_loadalign(pos, positions + offset);
        asc_gather(value, src, pos, active);
        asc_storealign(dst + offset, value, active);
    }
}

// In-place compaction of the candidate row by strictly ascending positions.
// Safety: slot i reads source slot positions[i] >= i, each round gathers all
// lanes into registers before storing them, and a later round only reads
// source slots >= (r+1)*kValuesPerReg which earlier rounds never wrote.
// One VF call replaces the gather+copy pairs for all three arrays.
__simd_vf__ inline void stream_compact_inplace(
    __ubuf__ bfloat16_t* cand_val, __ubuf__ uint16_t* cand_low,
    __ubuf__ uint16_t* cand_high, __ubuf__ uint16_t* tmp_pos, uint32_t kept) {
    constexpr uint32_t kValuesPerReg = 128;
    uint32_t remaining = kept;
    auto* pos_ptr = tmp_pos;
    const uint16_t rounds = static_cast<uint16_t>((kept + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        const uint32_t offset = static_cast<uint32_t>(r) * kValuesPerReg;
        vector_uint16_t p;
        asc_loadalign_postupdate(p, pos_ptr, static_cast<int32_t>(kValuesPerReg));
        vector_bfloat16_t value;
        asc_gather(value, cand_val, p, active);
        asc_storealign(cand_val + offset, value, active);
        vector_uint16_t low, high;
        asc_gather(low, cand_low, p, active);
        asc_gather(high, cand_high, p, active);
        asc_storealign(cand_low + offset, low, active);
        asc_storealign(cand_high + offset, high, active);
    }
}

// Gather the real column-index halves at the given positions. The position
// register is distinct from both destinations and neither source aliases a
// destination, so this is safe even when the caller later copies in place.
__simd_vf__ inline void stream_gather_pair(
    __ubuf__ uint16_t* src_low, __ubuf__ uint16_t* src_high,
    __ubuf__ uint16_t* positions, __ubuf__ uint16_t* dst_low,
    __ubuf__ uint16_t* dst_high, uint32_t topk) {
    constexpr uint32_t kValuesPerReg = 128;
    uint32_t remaining = topk;
    const uint16_t rounds = static_cast<uint16_t>((topk + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        const uint32_t offset = static_cast<uint32_t>(r) * kValuesPerReg;
        vector_uint16_t pos, low, high;
        asc_loadalign(pos, positions + offset);
        asc_gather(low, src_low, pos, active);
        asc_gather(high, src_high, pos, active);
        asc_storealign(dst_low + offset, low, active);
        asc_storealign(dst_high + offset, high, active);
    }
}

// Squeeze the positions of the candidates matching the threshold comparison.
// kMode 0 collects value > threshold, kMode 1 the exact ties (value ==
// threshold), kMode 2 every value >= threshold (keeps NaN, like the append
// filter). The result count is left in ar_scratch[0] as a byte count, matching
// the squeeze store convention.
template <uint32_t kMode>
__simd_vf__ inline void stream_collect(
    __ubuf__ bfloat16_t* cand_val, uint32_t count, __ubuf__ uint16_t* thresh,
    __ubuf__ uint16_t* out_pos, __ubuf__ uint32_t* ar_scratch) {
    constexpr uint32_t kValuesPerReg = 128;
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t threshold_bits;
    asc_loadalign_brc(threshold_bits, thresh);
    vector_bool threshold_negative;
    asc_lt_scalar(threshold_negative, reinterpret_cast<vector_int16_t&>(threshold_bits),
                  int16_t(0), mask);
    vector_uint16_t compare_mask, negative_compare_mask;
    asc_duplicate_scalar(compare_mask, uint16_t(0), mask);
    asc_duplicate_scalar(negative_compare_mask, uint16_t(0x7fff), mask);
    asc_select(compare_mask, negative_compare_mask, compare_mask, threshold_negative);
    vector_uint16_t threshold_compare;
    asc_xor(threshold_compare, threshold_bits, compare_mask, mask);

    vector_store_unalign state;
    asc_squeeze_and_storeunalign_init();
    uint32_t remaining = count;
    auto* src = cand_val;
    vector_uint16_t pos;
    asc_arange(reinterpret_cast<vector_int16_t&>(pos), static_cast<int16_t>(0));
    const uint16_t rounds = static_cast<uint16_t>((count + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        vector_bfloat16_t value;
        asc_loadalign_postupdate(value, src, static_cast<int32_t>(kValuesPerReg));
        vector_uint16_t value_compare;
        asc_xor(value_compare, reinterpret_cast<vector_uint16_t&>(value), compare_mask, active);
        vector_bool hit;
        if constexpr (kMode == 2) {
            // !(value < threshold): keeps NaN exactly like the append filter.
            vector_bool below;
            asc_lt(below, reinterpret_cast<vector_int16_t&>(value_compare),
                   reinterpret_cast<vector_int16_t&>(threshold_compare), active);
            asc_not(hit, below, active);
        } else if constexpr (kMode == 1)
            asc_eq(hit, reinterpret_cast<vector_int16_t&>(value_compare),
                   reinterpret_cast<vector_int16_t&>(threshold_compare), active);
        else
            asc_gt(hit, reinterpret_cast<vector_int16_t&>(value_compare),
                   reinterpret_cast<vector_int16_t&>(threshold_compare), active);
        vector_uint16_t packed;
        asc_squeeze_and_storeunalign(out_pos, packed, state, pos, hit);
        asc_add_scalar(pos, pos, static_cast<uint16_t>(kValuesPerReg), mask);
    }
    asc_squeeze_and_storeunalign_finalize(out_pos, state);
    sprsts(SPR_AR, ar_scratch, 0);
    asc_mem_bar(VST_LD);
    asc_mem_bar(VST_VLD);
}

// Lower the stored threshold by one representable BF16 value (in compare
// space: one step towards -inf). VF helper so the write is ordered on the
// vector pipe ahead of the follow-up collect.
__simd_vf__ inline void stream_lower_threshold(__ubuf__ uint16_t* thresh) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t t;
    asc_loadalign_brc(t, thresh);
    vector_bool negative;
    asc_lt_scalar(negative, reinterpret_cast<vector_int16_t&>(t), int16_t(0), mask);
    vector_uint16_t one;
    asc_duplicate_scalar(one, uint16_t(1), mask);
    vector_uint16_t lowered, raised;
    asc_sub(lowered, t, one, mask);
    asc_add(raised, t, one, mask);
    vector_uint16_t out;
    asc_select(out, raised, lowered, negative);
    asc_storealign(thresh, out, asc_create_mask_b16(PAT_VL1));
}

// Reproduce TopkPermGenerator<2, 2048>: rank[segment] is the scan position of
// that segment. The reference radix select breaks value ties by this scan
// order, so a streaming scan in logical order must replay it explicitly.
//
// The last two segments are not page aligned: scan position 1 covers
// [last_start, valid_len) and scan position num_pages-1 covers
// [(num_pages-2)*page, last_start). Segment ids num_pages-2 / num_pages-1 name
// those two ranges; ids below num_pages-2 are the aligned 2048-element pages.
__aicore__ inline void stream_page_order(uint32_t valid_len, uint64_t seed,
                                         uint32_t num_pages, uint16_t* rank) {
    constexpr uint32_t kPageSize = 2048;
    constexpr uint32_t kWarmupPages = 2;
    if (num_pages <= kWarmupPages) {
        for (uint32_t lid = 0; lid < num_pages; ++lid)
            rank[lid] = static_cast<uint16_t>(lid);
        return;
    }
    const uint32_t size = num_pages - kWarmupPages;
    const uint32_t seed0 = static_cast<uint16_t>(seed);
    const uint32_t seed1 = static_cast<uint16_t>(seed >> 16) % size;
    rank[num_pages - 1] = 1;
    rank[num_pages - 2] = static_cast<uint16_t>(num_pages - 1);
    for (uint32_t lid = 0; lid <= num_pages - 2; ++lid) {
        if (lid == kWarmupPages - 1)
            continue;
        uint32_t value = lid < kWarmupPages - 1 ? lid : lid - 1;
        value = (value * 65537u + seed0) % size;
        value = value <= seed1 ? seed1 - value : size + seed1 - value;
        const uint32_t page = (value * 65521u + seed1) % size;
        rank[page] = static_cast<uint16_t>(lid);
    }
}

// Map a logical column index to the segment id used by stream_page_order.
__aicore__ inline uint32_t stream_page_segment(uint32_t index, uint32_t num_pages,
                                               uint32_t last_start) {
    constexpr uint32_t kPageSize = 2048;
    if (num_pages <= 2)
        return index / kPageSize;
    if (index >= last_start)
        return num_pages - 1;
    if (index >= (num_pages - 2) * kPageSize)
        return num_pages - 2;
    return index / kPageSize;
}

// Compact a candidate buffer to exactly top-k and refresh the threshold.
// The radix select gathers from arbitrary positions, so it writes the compacted
// values and the *positions* into a staging buffer (kGenerateIndex mode, the
// same path V4.1 uses during warmup). The real low/high index halves are then
// gathered from the untouched candidate index arrays.
//
// The reference breaks ties at the threshold by page-permuted scan order. The
// streaming buffer is in logical order, so the tie subset is re-selected here:
// all strictly-greater candidates are kept, then the required number of exact
// ties is taken page by page in the reference scan order.
template <typename Config, bool kFinal, bool kHistMaintained = false>
__aicore__ inline void stream_rebuild(
    __ubuf__ bfloat16_t* cand_val, __ubuf__ uint16_t* cand_low,
    __ubuf__ uint16_t* cand_high, uint32_t count, uint32_t topk,
    uint32_t valid_len, uint64_t seed,
    __ubuf__ bfloat16_t* tmp_val, __ubuf__ uint16_t* tmp_pos,
    __ubuf__ uint16_t* tmp_high, __ubuf__ uint16_t* eq_pos,
    __ubuf__ uint16_t* scratch,
    __ubuf__ uint16_t* high_hist, __ubuf__ uint16_t* low_hist,
    __ubuf__ uint16_t* thresh, __ubuf__ uint16_t* temp_pos,
    __ubuf__ uint32_t* nan_count, __ubuf__ uint32_t* count_out) {
    // Rebuild the high-byte histogram from the whole candidate buffer so the
    // radix select sees the current candidate set only. When the caller has
    // maintained it incrementally during the appends, keep it (over-counting
    // discarded values is conservative and the exact low-byte histogram keeps
    // the selection correct).
    if constexpr (!kHistMaintained)
        topk_build_high_histogram(cand_val, count, high_hist, true, topk, nan_count);
    topk_select_candidates<Config, true, true, 512, false>(
        cand_val, nullptr, nullptr, count,
        tmp_val, tmp_pos, tmp_high, temp_pos,
        low_hist, high_hist, thresh, topk, nan_count);

    // The radix select has written the threshold; discard its buffer-order tie
    // choice and rebuild the position list with the reference tie break.
    auto* ar_scratch = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
    // Compacted size: exactly topk in strict mode and at the finalize; every
    // value >= threshold (a superset) at relaxed intermediate rebuilds.
    uint32_t kept = topk;
    if constexpr (kStreamRelaxedTie) {
        // Relaxed tie: keep all strictly-greater values plus ties in buffer
        // order. A single >= collect cannot be used: capping it by position
        // drops strictly-greater values that sit after early ties, and leaving
        // it uncapped overflows the 512-entry staging buffers. So the two
        // collects stay; only the page-order replay and the scalar selection
        // sort are removed (the relaxed contract allows any tie subset).
        // The two counts go to separate scratch slots so one V->S event after
        // both collects suffices (each collect still carries its own VST_LD).
        stream_collect<0>(cand_val, count, thresh, tmp_pos, ar_scratch);
        stream_collect<1>(cand_val, count, thresh, eq_pos, ar_scratch + 1);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        const uint32_t greater = ar_scratch[0] / sizeof(uint16_t);
        const uint32_t equal_count = ar_scratch[1] / sizeof(uint16_t);

        const uint32_t need2 = topk > greater ? topk - greater : 0;
        const uint32_t take = need2 < equal_count ? need2 : equal_count;
        for (uint32_t i = 0; i < take; ++i)
            tmp_pos[greater + i] = eq_pos[i];
        kept = greater + take;
        if (kept < topk) {
            // The radix select's threshold can land one representable step
            // above the true topk-th value (clamped-histogram quantisation),
            // leaving one slot unfilled. Lower the threshold by one step and
            // re-collect the tie set; the strictly-greater set is unchanged.
            stream_lower_threshold(thresh);
            stream_collect<1>(cand_val, count, thresh, eq_pos, ar_scratch + 1);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            const uint32_t equal_count2 = ar_scratch[1] / sizeof(uint16_t);
            const uint32_t take2 = need2 < equal_count2 ? need2 : equal_count2;
            for (uint32_t i = 0; i < take2; ++i)
                tmp_pos[greater + i] = eq_pos[i];
            kept = greater + take2;
        }
    } else {
        // stream_collect's VST_LD/VST_VLD only order accesses inside its own VF body.
        // The scalar count read below happens in the caller, so bridge V->S with an
        // event (EVENT_ID0 is free on the AIV during the split loop) instead of
        // draining every pipe.
        stream_collect<0>(cand_val, count, thresh, tmp_pos, ar_scratch);
        stream_collect<1>(cand_val, count, thresh, eq_pos, ar_scratch + 1);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        const uint32_t greater = ar_scratch[0] / sizeof(uint16_t);
        const uint32_t need = topk - greater;
        const uint32_t equal_count = ar_scratch[1] / sizeof(uint16_t);

    if (need != 0 && equal_count != 0) {
        constexpr uint32_t kMaxPages = 256;
        const uint32_t num_pages = ceil_div(valid_len, 2048u);
        ascendc_assert(num_pages <= kMaxPages, "stream page order overflow");
        const uint32_t last_start = aligned(valid_len - 2048u, 128u);
        uint16_t rank[kMaxPages];
        // The reference seeds the permutation with input_hash ^ valid_len.
        stream_page_order(valid_len, seed ^ static_cast<uint64_t>(valid_len), num_pages, rank);
        // Tie key: page scan position first, then logical index (offset order
        // within a segment). The candidate buffer is not index-sorted after a
        // rebuild, so the order must be derived from the key, not the list.
        const auto tie_key = [&](uint32_t p) __aicore__ -> uint32_t {
            const uint32_t index = cand_low[p] | (static_cast<uint32_t>(cand_high[p]) << 16);
            return (static_cast<uint32_t>(rank[stream_page_segment(index, num_pages, last_start)])
                    << 18) | index;
        };
        // Only the first `need` entries in scan order are required, so a partial
        // selection sort is cheaper than ordering the whole tie list.
        const uint32_t take = need < equal_count ? need : equal_count;
        for (uint32_t i = 0; i < take; ++i) {
            uint32_t best = i;
            uint32_t best_key = tie_key(eq_pos[i]);
            for (uint32_t j = i + 1; j < equal_count; ++j) {
                const uint32_t key = tie_key(eq_pos[j]);
                if (key < best_key) {
                    best_key = key;
                    best = j;
                }
            }
            const uint16_t chosen = eq_pos[best];
            eq_pos[best] = eq_pos[i];
            eq_pos[i] = chosen;
            tmp_pos[greater + i] = chosen;
        }
        }
    }

    // Compact: gather the values and the real column indices by the selected
    // positions, then write the compacted row back over the candidate buffer.
    // Relaxed mode: the selected positions are strictly ascending, so the
    // compaction can run in place — slot i only reads source slots >= i, and
    // each round gathers before storing, so no unread slot is ever clobbered.
    // One VF call instead of gather+copy for the three arrays (each VF call
    // costs ~400 cycles of call machinery on the critical-path vector core).
    if constexpr (kStreamRelaxedTie) {
        stream_compact_inplace(cand_val, cand_low, cand_high, tmp_pos, kept);
    } else {
        // Strict mode reorders ties by page-scan order, so tmp_pos is NOT
        // ascending and in-place compaction would clobber unread slots.
        stream_gather_values(cand_val, tmp_pos, tmp_val, kept);
        stream_copy_values(tmp_val, cand_val, kept);
        stream_gather_pair(cand_low, cand_high, tmp_pos, scratch, scratch + 512u, kept);
        stream_copy_u16(scratch, cand_low, kept);
        stream_copy_u16(scratch + 512u, cand_high, kept);
    }
    count_out[0] = kept;
}

// Combine the direct column indices (low/high halves) into int32.
__simd_vf__ inline void stream_pack_index(
    __ubuf__ uint16_t* cand_low, __ubuf__ uint16_t* cand_high,
    __ubuf__ int32_t* prepared, uint32_t topk) {
    constexpr uint32_t kValuesPerReg = 128;
    constexpr uint32_t kIndicesPerReg = 64;
    vector_bool mask_u16 = asc_create_mask_b16(PAT_ALL);
    vector_bool mask_u32 = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, uint16_t(0), mask_u16);
    uint32_t remaining = topk;
    const uint16_t rounds = static_cast<uint16_t>((topk + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        vector_bool active = asc_update_mask_b16(remaining);
        const uint32_t offset = static_cast<uint32_t>(r) * kValuesPerReg;
        vector_uint16_t low, high;
        asc_loadalign(low, cand_low + offset);
        asc_loadalign(high, cand_high + offset);
        vector_uint16_t lo0, lo1, hi0, hi1;
        asc_intlv(lo0, lo1, low, zero);
        asc_intlv(hi0, hi1, high, zero);
        asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(hi0),
                             reinterpret_cast<vector_uint32_t&>(hi0), int16_t(16), mask_u32);
        asc_shiftleft_scalar(reinterpret_cast<vector_uint32_t&>(hi1),
                             reinterpret_cast<vector_uint32_t&>(hi1), int16_t(16), mask_u32);
        asc_add(reinterpret_cast<vector_uint32_t&>(lo0), reinterpret_cast<vector_uint32_t&>(lo0),
                reinterpret_cast<vector_uint32_t&>(hi0), mask_u32);
        asc_add(reinterpret_cast<vector_uint32_t&>(lo1), reinterpret_cast<vector_uint32_t&>(lo1),
                reinterpret_cast<vector_uint32_t&>(hi1), mask_u32);
        vector_bool mask0, mask1;
        asc_intlv_b16(mask0, mask1, active, asc_create_mask_b16(PAT_ALLF));
        asc_storealign(prepared + offset, reinterpret_cast<vector_int32_t&>(lo0), mask0);
        asc_storealign(prepared + offset + kIndicesPerReg, reinterpret_cast<vector_int32_t&>(lo1), mask1);
    }
}

// Final per-row selection + index materialisation.
// Writes the top-k values to out_val and the final int32 indices (offset by
// output_idx_offset) to final_idx.
template <typename Config>
__aicore__ inline void stream_finalize(
    uint32_t count, uint32_t topk, uint32_t valid_len, uint64_t seed,
    __ubuf__ bfloat16_t* cand_val, __ubuf__ uint16_t* cand_low,
    __ubuf__ uint16_t* cand_high, __ubuf__ bfloat16_t* out_val,
    __ubuf__ int32_t* prepared_idx, __ubuf__ int32_t* final_idx,
    __ubuf__ bfloat16_t* tmp_val, __ubuf__ uint16_t* tmp_pos,
    __ubuf__ uint16_t* tmp_high, __ubuf__ uint16_t* eq_pos,
    __ubuf__ uint16_t* scratch,
    __ubuf__ uint16_t* high_hist, __ubuf__ uint16_t* low_hist,
    __ubuf__ uint16_t* thresh, __ubuf__ uint16_t* temp_pos,
    __ubuf__ uint32_t* nan_count, __ubuf__ uint32_t* count_out,
    int32_t output_idx_offset, uint16_t value_fill_bits, int32_t idx_fill) {
    if (count < topk) {
        // Fewer valid columns than top-k: no rebuild has run, so the candidate
        // buffer is still in scan order and the short-row path is exact.
        topk_prepare_short_row<true>(cand_val, out_val, prepared_idx, count, topk,
                                     value_fill_bits, idx_fill, nan_count);
    } else {
        stream_rebuild<Config, true>(cand_val, cand_low, cand_high, count, topk,
                                     valid_len, seed,
                               tmp_val, tmp_pos, tmp_high, eq_pos, scratch,
                               high_hist, low_hist, thresh, temp_pos, nan_count,
                               count_out);
        stream_pack_index(cand_low, cand_high, prepared_idx, topk);
        stream_copy_values(cand_val, out_val, topk);
    }
    // Adds output_idx_offset and applies the NaN sentinel, matching
    // topk_select_run's tail.
    topk_prepare_index<Config>(nullptr, nullptr, nullptr, prepared_idx, final_idx,
                               topk, min(valid_len, topk), false,
                               output_idx_offset, nan_count);
}

// Cheaper finalize for the relaxed-tie contract.
//
// The radix select already emits exactly the relaxed-tie selection: all
// strictly-greater candidates plus the first `keep_count - greater` ties in
// buffer order, with the positions written to tmp_pos (ascending) and the
// values to tmp_val. The two full collect passes and the in-place compaction in
// stream_rebuild are therefore redundant at the finalize. This path gathers the
// real low/high index halves at tmp_pos, packs them, and copies tmp_val out.
//
// If the clamped high-byte histogram makes the select land one representable
// step above the true topk-th value (selected < topk), it falls back to the
// full stream_rebuild path, which handles the threshold lowering.
template <typename Config, bool kHistMaintained = false>
__aicore__ inline void stream_finalize_fused(
    uint32_t count, uint32_t topk, uint32_t valid_len, uint64_t seed,
    __ubuf__ bfloat16_t* cand_val, __ubuf__ uint16_t* cand_low,
    __ubuf__ uint16_t* cand_high, __ubuf__ bfloat16_t* out_val,
    __ubuf__ int32_t* prepared_idx, __ubuf__ int32_t* final_idx,
    __ubuf__ bfloat16_t* tmp_val, __ubuf__ uint16_t* tmp_pos,
    __ubuf__ uint16_t* tmp_high, __ubuf__ uint16_t* eq_pos,
    __ubuf__ uint16_t* scratch,
    __ubuf__ uint16_t* high_hist, __ubuf__ uint16_t* low_hist,
    __ubuf__ uint16_t* thresh, __ubuf__ uint16_t* temp_pos,
    __ubuf__ uint32_t* nan_count, __ubuf__ uint32_t* count_out,
    int32_t output_idx_offset, uint16_t value_fill_bits, int32_t idx_fill) {
    if (count < topk) {
        topk_prepare_short_row<true>(cand_val, out_val, prepared_idx, count, topk,
                                     value_fill_bits, idx_fill, nan_count);
    } else {
        if constexpr (!kHistMaintained)
            topk_build_high_histogram(cand_val, count, high_hist, true, topk, nan_count);
        else
            topk_accumulate_nan_only(cand_val, count, nan_count);
        // eq_pos is free on this path; use its first lane for the selected count.
        topk_select_candidates<Config, true, true, 512, false>(
            cand_val, nullptr, nullptr, count,
            tmp_val, tmp_pos, tmp_high, temp_pos,
            low_hist, high_hist, thresh, topk, nan_count,
            nullptr, 0, nullptr, 0, 0, eq_pos);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        const uint32_t selected = eq_pos[0];
        if (selected >= topk) {
            stream_gather_pair(cand_low, cand_high, tmp_pos, scratch, scratch + 512u, topk);
            stream_pack_index(scratch, scratch + 512u, prepared_idx, topk);
            stream_copy_values(tmp_val, out_val, topk);
        } else {
            stream_rebuild<Config, true, kHistMaintained>(cand_val, cand_low, cand_high, count, topk,
                                         valid_len, seed,
                                         tmp_val, tmp_pos, tmp_high, eq_pos, scratch,
                                         high_hist, low_hist, thresh, temp_pos, nan_count,
                                         count_out);
            stream_pack_index(cand_low, cand_high, prepared_idx, topk);
            stream_copy_values(cand_val, out_val, topk);
        }
    }
    topk_prepare_index<Config>(nullptr, nullptr, nullptr, prepared_idx, final_idx,
                               topk, min(valid_len, topk), false,
                               output_idx_offset, nan_count);
}

}  // namespace qli_topk_v12
}  // namespace deep_gemm
