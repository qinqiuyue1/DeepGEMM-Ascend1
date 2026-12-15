#pragma once

#include "./mqa_topk_select.hpp"

namespace deep_gemm::mqa_online {
using namespace __cce_simd;

constexpr uint32_t k = 512;
constexpr uint32_t kCapacity = 1536;
constexpr uint32_t kLanes = 128;

struct alignas(32) Row {
    uint16_t keys[kCapacity];
    uint16_t indices[kCapacity];
    uint16_t threshold[8];
    uint32_t count;
};

struct alignas(32) Scratch {
    uint16_t positions[k], keys[k], indices[k];
    uint16_t values[k];
    uint32_t squeezed_bytes[8];
    int32_t packed[k];
};

// Keep short rows in the original two-byte index layout. Longer rows carry
// the upper 16 bits through every compaction alongside the lower half.
struct alignas(32) WideRow : Row {
    uint16_t upper_indices[kCapacity];
};

struct alignas(32) WideScratch : Scratch {
    uint16_t upper_indices[k];
};

template <bool Wide>
using RowFor = std::conditional_t<Wide, WideRow, Row>;

template <bool Wide>
using ScratchFor = std::conditional_t<Wide, WideScratch, Scratch>;

static_assert(sizeof(Row) == 6176);
static_assert(sizeof(WideRow) == sizeof(Row) + kCapacity * sizeof(uint16_t));

__simd_callee__ inline void make_key(vector_uint16_t& key, vector_uint16_t bits,
                                    vector_uint16_t flip, vector_uint16_t zero) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_bool negative;
    vector_uint16_t transform;
    asc_lt_scalar(negative, reinterpret_cast<vector_int16_t&>(bits), int16_t(0), all);
    asc_select(transform, zero, flip, negative);
    asc_xor(key, bits, transform, all);
}

template <bool Wide>
__simd_vf__ inline void reset(__ubuf__ RowFor<Wide>* row) {
    vector_uint16_t threshold;
    asc_duplicate_scalar(threshold, uint16_t(0xffff), asc_create_mask_b16(PAT_ALL));
    asc_storealign_1st(row->threshold, threshold);
    row->count = 0;
    asc_mem_bar(VST_VLD);
}

// select_positions returns exactly k positions, including the quota of scores
// equal to the boundary. Their worst key is the safe cutoff for later tiles.
template <bool Wide>
__simd_callee__ inline void compact(__ubuf__ RowFor<Wide>* row, __ubuf__ ScratchFor<Wide>* tmp, uint32_t count) {
    const auto all = asc_create_mask_b16(PAT_ALL);
    mqa_topk::select_positions(row->keys, tmp->positions, count, k);
    vector_uint16_t worst;
    asc_duplicate_scalar(worst, uint16_t(0), all);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        vector_uint16_t pos, keys, indices;
        asc_loadalign(pos, tmp->positions + off);
        asc_gather(keys, row->keys, pos, all);
        asc_gather(indices, row->indices, pos, all);
        asc_storealign(tmp->keys + off, keys, all);
        asc_storealign(tmp->indices + off, indices, all);
        if constexpr (Wide) {
            vector_uint16_t upper;
            asc_gather(upper, row->upper_indices, pos, all);
            asc_storealign(tmp->upper_indices + off, upper, all);
        }
        asc_max(worst, worst, keys, all);
    }
    asc_reduce_max(worst, worst, all);
    asc_storealign_1st(row->threshold, worst);
    asc_mem_bar(VST_VLD);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        vector_uint16_t keys, indices;
        asc_loadalign(keys, tmp->keys + off);
        asc_loadalign(indices, tmp->indices + off);
        asc_storealign(row->keys + off, keys, all);
        asc_storealign(row->indices + off, indices, all);
        if constexpr (Wide) {
            vector_uint16_t upper;
            asc_loadalign(upper, tmp->upper_indices + off);
            asc_storealign(row->upper_indices + off, upper, all);
        }
    }
    asc_mem_bar(VST_VLD);
}

// line is a 32-byte-aligned score tile. Only [offset, offset+count) is valid.
// The caller sends each tile once and count never exceeds 512.
template <bool Wide>
__simd_vf__ inline void consume(__ubuf__ RowFor<Wide>* row, __ubuf__ ScratchFor<Wide>* tmp,
                               __ubuf__ bfloat16_t* line, uint32_t offset,
                               uint32_t count, uint32_t relative_base) {
    if (!count)
        return;
    uint32_t kept = row->count;
    if (kept + count > kCapacity) {
        compact<Wide>(row, tmp, kept);
        kept = k;
    }

    auto* raw = reinterpret_cast<__ubuf__ uint16_t*>(line);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t threshold, flip, zero, position;
    asc_loadalign_brc(threshold, row->threshold);
    asc_duplicate_scalar(flip, uint16_t(0x7fff), all);
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_arange(reinterpret_cast<vector_int16_t&>(position), int16_t(offset));
    auto* src = raw + offset;
    vector_load_unalign input_state;
    asc_loadunalign_pre(input_state, src);
    vector_store_unalign position_state;
    auto* positions_out = tmp->positions;
    asc_squeeze_and_storeunalign_init();
    uint32_t remaining = count;
    #pragma unroll 1
    for (uint32_t off = 0; off < count; off += kLanes) {
        vector_uint16_t bits, key, packed;
        vector_bool keep;
        auto active = asc_update_mask_b16(remaining);
        asc_loadunalign_postupdate(bits, input_state, src, kLanes);
        make_key(key, bits, flip, zero);
        asc_lt(keep, key, threshold, active);
        asc_squeeze_and_storeunalign(positions_out, packed, position_state, position, keep);
        asc_add_scalar(position, position, uint16_t(kLanes), all);
    }
    asc_squeeze_and_storeunalign_finalize(positions_out, position_state);
    asc_storealign_squeeze_status(tmp->squeezed_bytes);
    asc_mem_bar(VST_VLD);
    asc_mem_bar(VST_LD);
    const uint32_t found = tmp->squeezed_bytes[0] / sizeof(uint16_t);
    if (found) {
        vector_store_unalign key_state, index_state;
        auto* key_out = row->keys + kept;
        auto* index_out = row->indices + kept;
        vector_store_unalign upper_state;
        __ubuf__ uint16_t* upper_out = nullptr;
        vector_uint16_t base_high, next_high;
        if constexpr (Wide) {
            upper_out = row->upper_indices + kept;
            asc_duplicate_scalar(base_high, uint16_t(relative_base >> 16), all);
            asc_add_scalar(next_high, base_high, uint16_t(1), all);
        }
        remaining = found;
        #pragma unroll 1
        for (uint32_t off = 0; off < found; off += kLanes) {
            auto active = asc_update_mask_b16(remaining);
            vector_uint16_t pos, bits, key, index;
            asc_loadalign(pos, tmp->positions + off);
            asc_gather(bits, raw, pos, active);
            make_key(key, bits, flip, zero);
            asc_add_scalar(index, pos, uint16_t(relative_base - offset), all);
            const uint32_t n = found - off < kLanes ? found - off : kLanes;
            asc_storeunalign_postupdate(key_out, key_state, key, n);
            asc_storeunalign_postupdate(index_out, index_state, index, n);
            if constexpr (Wide) {
                // index = low16(relative_base + (pos - offset)). The increment
                // is at most 511, so at most one carry can occur in this tile.
                vector_bool carry;
                vector_uint16_t upper;
                asc_lt_scalar(carry, index, uint16_t(relative_base), active);
                asc_select(upper, next_high, base_high, carry);
                asc_storeunalign_postupdate(upper_out, upper_state, upper, n);
            }
        }
        asc_storeunalign_post(key_out, key_state, 0);
        asc_storeunalign_post(index_out, index_state, 0);
        if constexpr (Wide)
            asc_storeunalign_post(upper_out, upper_state, 0);
        asc_mem_bar(VST_VLD);
    }
    row->count = kept + found;
}

template <bool Wide>
__simd_vf__ inline void pack(__ubuf__ RowFor<Wide>* row, __ubuf__ ScratchFor<Wide>* tmp) {
    uint32_t valid = row->count;
    if (valid > k) {
        compact<Wide>(row, tmp, valid);
        valid = k;
    }
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto wide = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero, low_fill, high_fill;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_duplicate_scalar(low_fill, uint16_t(0xffff), all);
    asc_duplicate_scalar(high_fill, uint16_t(0x7fff), all);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        const auto active = asc_update_mask_b16(valid);
        vector_uint16_t low, high, first, second;
        asc_loadalign(low, row->indices + off);
        asc_select(low, low, low_fill, active);
        if constexpr (Wide) {
            asc_loadalign(high, row->upper_indices + off);
            asc_select(high, high, high_fill, active);
        } else {
            asc_select(high, zero, high_fill, active);
        }
        asc_intlv(first, second, low, high);
        asc_storealign(tmp->packed + off, reinterpret_cast<vector_int32_t&>(first), wide);
        asc_storealign(tmp->packed + off + kLanes / 2, reinterpret_cast<vector_int32_t&>(second), wide);
    }
}

template <bool Wide>
__aicore__ inline void finish(__ubuf__ RowFor<Wide>* row, __ubuf__ ScratchFor<Wide>* tmp, __gm__ int32_t* dst) {
    pack<Wide>(row, tmp);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
    constexpr uint32_t bytes = k * sizeof(int32_t);
    asc_copy_ub2gm_align(dst, tmp->packed, 1, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
}

// Pack the indices and de-transform the retained keys back to bf16 bits in
// the same VF pass. The original bits are the inverse of make_key: an int16-
// negative key carries unflipped bits, otherwise xor the sign bit. The tail
// beyond `count` uses the -inf sentinel, matching DeepSelect's default
// value_oob_fill_value.
template <bool Wide>
__simd_vf__ inline void pack_and_values(__ubuf__ RowFor<Wide>* row, __ubuf__ ScratchFor<Wide>* tmp) {
    uint32_t valid = row->count;
    if (valid > k) {
        compact<Wide>(row, tmp, valid);
        valid = k;
    }
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto wide = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t zero, low_fill, high_fill, flip, v_fill, transform;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_duplicate_scalar(low_fill, uint16_t(0xffff), all);
    asc_duplicate_scalar(high_fill, uint16_t(0x7fff), all);
    asc_duplicate_scalar(flip, uint16_t(0x7fff), all);
    asc_duplicate_scalar(v_fill, uint16_t(0xFF80), all);
    #pragma unroll
    for (uint32_t off = 0; off < k; off += kLanes) {
        const auto active = asc_update_mask_b16(valid);
        vector_uint16_t low, high, first, second;
        asc_loadalign(low, row->indices + off);
        asc_select(low, low, low_fill, active);
        if constexpr (Wide) {
            asc_loadalign(high, row->upper_indices + off);
            asc_select(high, high, high_fill, active);
        } else {
            asc_select(high, zero, high_fill, active);
        }
        asc_intlv(first, second, low, high);
        asc_storealign(tmp->packed + off, reinterpret_cast<vector_int32_t&>(first), wide);
        asc_storealign(tmp->packed + off + kLanes / 2, reinterpret_cast<vector_int32_t&>(second), wide);

        vector_uint16_t key, bits, out_bits;
        asc_loadalign(key, row->keys + off);
        vector_bool negative;
        asc_lt_scalar(negative, reinterpret_cast<vector_int16_t&>(key), int16_t(0), all);
        asc_select(transform, zero, flip, negative);
        asc_xor(bits, key, transform, all);
        asc_select(out_bits, bits, v_fill, active);
        asc_storealign(tmp->values + off, out_bits, all);
    }
}

template <bool Wide>
__aicore__ inline void finish_values(__ubuf__ RowFor<Wide>* row, __ubuf__ ScratchFor<Wide>* tmp,
                                     __gm__ int32_t* dst, __gm__ bfloat16_t* dst_values) {
    pack_and_values<Wide>(row, tmp);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
    constexpr uint32_t idx_bytes = k * sizeof(int32_t);
    constexpr uint32_t val_bytes = k * sizeof(bfloat16_t);
    asc_copy_ub2gm_align(dst, tmp->packed, 1, idx_bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                         idx_bytes, idx_bytes);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint16_t*>(dst_values), tmp->values, 1, val_bytes,
                         asc_store_l2_cache_mode::NOTALLOC_CLEAN, val_bytes, val_bytes);
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
}
} // namespace deep_gemm::mqa_online
