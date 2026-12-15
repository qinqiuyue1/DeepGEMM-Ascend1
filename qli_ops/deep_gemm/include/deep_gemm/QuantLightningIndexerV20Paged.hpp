#pragma once

// QuantLightningIndexerV14: full-row uniform sampling gate + exact rescan.
// ---------------------------------------------------------------------------
// 相对 V12（前缀 warm window 当样本）的改动：
//   1. 采样阶段（sample pre-pass）：AIC 按均匀间隔只算 S 个 KV split
//      （S = num_splits/32，夹到 [1,8]，样本约占整行 3%），AIV 用 gate=-inf
//      把这些 split 的值直接 append 进该行的候选区（v14_append_all），
//      然后跑一次 rank=gate_rank 的 radix select 得到 gate：
//        gate_rank = ceil(kV14Target * sample_n * 17 / (16 * valid_len))
//      这就是 CUDA persistent_epoch 的“全行均匀抽样 + 相对直方图定 gate”。
//      采样 split 的 QK 只算这一次：主扫描会跳过它们（v14_is_sample_split）。
//   2. 定 gate 时把候选区压成样本的 top-gate_rank（gate 以上的样本值全在其中），
//      与 CUDA 用同一 gate 重扫采样 split 等价，从而保留
//      “候选数 < topk ⇒ 需要精确重扫”的判据。
//   3. 主扫描阶段：不再有 warm window / phase 0，每个未采样 split 直接按 gate
//      过滤 append（与 V10_2 的 phase 1 相同）。候选均值 ≈ target*17/16。
//   4. 块尾 stream_finalize 重建直方图并选真正 top-k。若某行最终候选数 < topk
//      且 valid_len >= topk（gate 估高、真 top-k 被丢），主 kernel 把该行最后一个
//      output_indices 改写成 INT_MAX（走 MTE3 输出通道；AIV 标量 GM store 对
//      host 不可见）；合法短行用 INT_MAX-1 区分。
//   5. host 兜底：strided D2H 读 output_indices 的最后一列，发现 INT_MAX 就整题
//      重跑 V13（精确）。采样只在 S2 > 16384 时启用，所以更小的 shape 不做检查。
//
// 与 CUDA 的差异：CUDA 的 rescan 是 dense fp32 重扫 + 分段 merge；这里直接
// 复用 V13 的流式 top-k（gate=-inf）做精确重扫，结果等价。

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/common.hpp>
#include <deep_gemm/mqa_logits.hpp>
#include <deep_gemm/QuantLightningIndexerTopkV12.hpp>
#include <deep_gemm/QuantLightningIndexerStreamV12.hpp>
#include <deep_gemm/scheduler/mqa_logits.hpp>
#include <deep_gemm/scheduler/paged_mqa_logits.hpp>

namespace deep_gemm {

// ---- V14 sampling helpers --------------------------------------------------

// Uniform split sample: sample j sits at the centre of the j-th of S equal
// partitions, so the probes span the WHOLE row. The previous two-phase variant
// divided by 2*num_sample and therefore only ever covered the first half of the
// row (S=3 -> 16%/33%/50%, S=2 -> 25%/50%), leaving the tail unsampled.
// Both the AIC and the AIV evaluate this with the same integer math, so their
// iteration sequences stay identical without any extra communication.
__aicore__ inline uint32_t v14_sample_split(uint32_t j, uint32_t num_splits,
                                            uint32_t num_sample) {
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(2u * j + 1u) * num_splits) / (2u * num_sample));
}

// True when split j was already consumed by the sample pre-pass. The main scan
// skips these splits so their QK is not recomputed.
__aicore__ inline bool v14_is_sample_split(uint32_t j, uint32_t num_splits,
                                           uint32_t num_sample) {
    for (uint32_t s = 0; s < num_sample; ++s) {
        if (v14_sample_split(s, num_splits, num_sample) == j)
            return true;
    }
    return false;
}

// Split index at processed step ``step``: the sample pre-pass runs the
// uniform sample splits first, then the main scan runs every remaining split
// in increasing order. The paged SF lookahead must follow this same order,
// otherwise a sampled split's K is paired with an earlier split's scale page.
__aicore__ inline uint32_t v14_processed_split(uint32_t step, uint32_t num_splits,
                                               uint32_t num_sample) {
    if (step < num_sample)
        return v14_sample_split(step, num_splits, num_sample);
    uint32_t j = step - num_sample;
    for (uint32_t u = 0; u < num_sample; ++u) {
        if (v14_sample_split(u, num_splits, num_sample) <= j)
            ++j;
    }
    return j;
}

// Sample budget: ~1/64 of the row, at least one split and at most 8 (4096
// keys). Rows with > 128 splits (S2 > 65536) use 1/85 so that 131072 samples
// 3 splits = 1536 values, which fits the per-row candidate buffer (1888) and
// runs the sample pre-pass without a stream_rebuild. A uniform three-sample
// budget for 32768/65536 was also measured: it removed the expected per-row
// rebuild but was ~0.5-0.6% slower because the extra sample append/histogram
// cost more than the rebuild, so the divisor-based budget is kept. Rows of at
// most two splits (S2 <= 1024) skip sampling and run the exact gate=-inf path;
// everything longer samples, matching CUDA's length-based gate trigger. The
// rescan is a device-side second launch, so the old host readback cost that
// motivated a higher cutoff no longer applies.
__aicore__ inline uint32_t v14_num_sample(uint32_t num_splits) {
    // CUDA gates every row longer than sample_target (1024 keys); match that by
    // sampling whenever the row spans at least three splits. Rows of one or two
    // splits are too short for a 512-key sample to beat the exact scan.
    if (num_splits <= 2u)
        return 0u;
    // Three-sample budgets for 32768/65536 were measured slightly slower than
    // the 1/64 budget (extra sample append/histogram outweighed the removed
    // rebuild), so keep the original divisor-based budget. Exception: rows of
    // 3..63 splits (1024 < S2 < 32768, e.g. 16384) take TWO samples. The
    // single-sample gate there sees only 512 values (the noisiest quantile
    // estimate of any tier) and the 1433 core trace measured ~6 mid-loop
    // rebuilds per row at 16384; doubling the sample halves the estimate's
    // sigma for +0.4% QK on this tier only.
    // Since the main scan now skips every sampled split, the saving is exactly
    // the sampled key count, so the budget wants to be as large as the
    // per-row candidate buffer allows: 3 x 512 = 1536 <= 1888 means the
    // pre-pass never rebuilds. Going past it (e.g. 7 splits at 131072) costs
    // ~2 rebuilds and measured 0.8% SLOWER, so 3 is the sweet spot on every
    // tier.
    uint32_t s = 3u;
    if (s > num_splits)
        s = num_splits;
    return s;
}

// True when the previous main pass flagged this q-block for exact rescan. The
// flag array holds 64B per q-block (two 32B AIV cells); only lanes 0..7 of each
// cell are used, so the first 4 u32 words of each cell cover every flag. Both
// the AIC and both AIVs evaluate this identically, so the rescan kernel skips
// the same q-blocks on every core and its split/event chains stay balanced.
__aicore__ inline bool v14_block_flagged(__gm__ uint8_t* fail_flags,
                                         uint32_t q_block_idx) {
    // The flags were written by the previous launch. Invalidate this core's
    // data cache line first so the AIC and both AIVs observe the same values
    // (a stale per-core view would make them skip different q-blocks and
    // desync the split/event chains).
    __asc_aicore::asc_dcci_single(
        reinterpret_cast<__gm__ void*>(fail_flags + q_block_idx * 64u));
    const __gm__ uint32_t* f =
        reinterpret_cast<const __gm__ uint32_t*>(fail_flags + q_block_idx * 64u);
    const uint32_t acc = f[0] | f[1] | f[2] | f[3] |
                         f[8] | f[9] | f[10] | f[11];
    return acc != 0u;
}

// ---- V14 file-local VF helpers (no shared state) ---------------------------

// Contiguous u16 copy in 128-lane rounds; asc_update_mask_b16 consumes the
// remaining count by 128 per call (same pattern as stream_compact_inplace).
__simd_vf__ inline void v14_copy_u16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src,
                                     uint32_t elems) {
    constexpr uint32_t kValuesPerReg = 128;
    uint32_t remaining = elems;
    for (uint32_t off = 0; off < elems; off += kValuesPerReg) {
        vector_bool active = asc_update_mask_b16(remaining);
        vector_uint16_t data;
        asc_loadalign_postupdate(data, src, static_cast<int32_t>(kValuesPerReg));
        asc_storealign(dst + off, data, active);
    }
}

// Append every value of a sample split to the candidate buffer. The sample
// pre-pass runs with a -inf gate, so nothing is filtered: copy the values,
// generate the 16-bit index split, and pad the 16-element tail with -inf
// exactly like stream_append_filtered. This keeps the sample pass close to the
// raw-copy cost while leaving a buffer the main pass can extend in place.
__simd_vf__ inline void v14_append_all(
    __ubuf__ bfloat16_t* batch, uint32_t batch_count,
    __ubuf__ bfloat16_t* cand_val, __ubuf__ uint16_t* cand_idx_low,
    __ubuf__ uint16_t* cand_idx_high, uint32_t count, uint32_t index_base,
    __ubuf__ uint32_t* count_out) {
    constexpr uint32_t kValuesPerReg = 128;
    vector_bool all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t base_low, base_high, zero, one;
    asc_duplicate_scalar(base_low, static_cast<uint16_t>(index_base & 0xFFFFu), all);
    asc_duplicate_scalar(base_high, static_cast<uint16_t>(index_base >> 16), all);
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_duplicate_scalar(one, uint16_t(1), all);
    vector_uint16_t fill_inf;
    asc_duplicate_scalar(fill_inf, uint16_t(0xFF80), all);
    auto* dst_val = cand_val + count;
    auto* dst_low = cand_idx_low + count;
    auto* dst_high = cand_idx_high + count;
    uint32_t remaining = batch_count;
    auto* src = batch;
    vector_uint16_t pos;
    asc_arange(reinterpret_cast<vector_int16_t&>(pos), static_cast<int16_t>(0));
    const uint16_t rounds = static_cast<uint16_t>((batch_count + kValuesPerReg - 1u) / kValuesPerReg);
    for (uint16_t r = 0; r < rounds; ++r) {
        const uint32_t valid = min(remaining, kValuesPerReg);
        const uint32_t store_count = aligned(valid, 16u);
        // asc_update_mask_b16 consumes its (non-const) argument, so feed it
        // copies and keep valid/store_count for the pad mask and the cursor.
        uint32_t active_lanes = valid;
        uint32_t store_lanes = store_count;
        vector_bool active = asc_update_mask_b16(active_lanes);
        vector_bool store_mask = asc_update_mask_b16(store_lanes);
        vector_bfloat16_t value;
        asc_loadalign_postupdate(value, src, static_cast<int32_t>(kValuesPerReg));
        vector_uint16_t value_u16;
        value_u16 = reinterpret_cast<vector_uint16_t&>(value);
        // Full rounds (the common case: every split is 512 keys) need no tail
        // padding, so skip the mask construction and store the raw values.
        if (valid == kValuesPerReg) {
            asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(dst_val), value_u16, all);
        } else {
            // Pad the lanes between valid and store_count with -inf so the
            // rounded count never admits stale values.
            vector_int16_t lane;
            asc_arange(lane, static_cast<int16_t>(0));
            vector_bool ge_v, lt_s, pad_mask;
            asc_ge_scalar(ge_v, lane, static_cast<int16_t>(valid), all);
            asc_lt_scalar(lt_s, lane, static_cast<int16_t>(store_count), all);
            asc_and(pad_mask, ge_v, lt_s, all);
            vector_uint16_t out_u16;
            asc_select(out_u16, fill_inf, value_u16, pad_mask);
            asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(dst_val), out_u16, store_mask);
        }
        dst_val += kValuesPerReg;
        vector_uint16_t low, carry, high;
        vector_bool carry_mask;
        asc_add(low, pos, base_low, active);
        asc_lt(carry_mask, low, pos, active);
        asc_select(carry, one, zero, carry_mask);
        asc_add(high, carry, base_high, active);
        if (valid == kValuesPerReg) {
            asc_storealign_postupdate(dst_low, low, static_cast<int32_t>(kValuesPerReg), all);
            asc_storealign_postupdate(dst_high, high, static_cast<int32_t>(kValuesPerReg), all);
        } else {
            asc_storealign_postupdate(dst_low, low, static_cast<int32_t>(kValuesPerReg), store_mask);
            asc_storealign_postupdate(dst_high, high, static_cast<int32_t>(kValuesPerReg), store_mask);
        }
        asc_add_scalar(pos, pos, static_cast<uint16_t>(kValuesPerReg), all);
        remaining -= valid;
    }
    count_out[0] = count + aligned(batch_count, 16u);
}

// Mark a row whose gate under-produced. The filtered append pads its 16-element
// tail with bf16 -inf, so a row can end with a padded count >= topk while fewer
// than topk real candidates exist. In that case the last 128 selected values
// contain at least one -inf; rewrite the last output index with INT_MAX so the
// host reruns the row with the exact kernel. Rows with valid_len < topk are
// legitimately short and keep the INT_MAX-1 sentinel written by finalize.
// Runs on the VF unit right after stream_finalize, so it sees its stores.
__simd_vf__ inline void v14_mark_underproduced(__ubuf__ bfloat16_t* out_val,
                                               __ubuf__ int32_t* out_idx,
                                               __ubuf__ uint16_t* flag_cell, uint32_t slot,
                                               uint32_t topk, uint32_t valid_len) {
    if (valid_len < topk)
        return;
    constexpr uint32_t kValuesPerReg = 128;
    vector_bool all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t values;
    asc_loadalign(values, reinterpret_cast<__ubuf__ uint16_t*>(out_val + topk - kValuesPerReg));
    vector_bool is_inf;
    asc_eq_scalar(is_inf, values, uint16_t(0xFF80), all);
    vector_uint16_t zero, one, prefix;
    asc_duplicate_scalar(zero, uint16_t(0), all);
    asc_duplicate_scalar(one, uint16_t(1), all);
    prefix = zero;
    vadd(prefix, prefix, one, is_inf, MODE_MERGING);
    vector_uint16_t total;
    asc_duplicate_highest(total, prefix, all);
    vector_bool under;
    asc_ge_scalar(under, total, uint16_t(1), all);
    // Rewrite index topk-1 with INT_MAX. asc_storealign needs a 32B-aligned
    // address, so write back the 8-index (32B) group that contains it, changing
    // only its two u16 halves.
    const uint32_t group_base = (topk - 1u) & ~7u;          // 8 indices = 32B
    const uint32_t lane_lo = 2u * ((topk - 1u) - group_base);
    const uint32_t lane_hi = lane_lo + 1u;
    auto* idx_u16 = reinterpret_cast<__ubuf__ uint16_t*>(out_idx);
    vector_uint16_t cur;
    asc_loadalign(cur, idx_u16 + 2u * group_base);
    vector_int16_t lane;
    asc_arange(lane, static_cast<int16_t>(0));
    vector_bool is_lo, is_hi, m_lo, m_hi;
    asc_eq_scalar(is_lo, lane, static_cast<int16_t>(lane_lo), all);
    asc_eq_scalar(is_hi, lane, static_cast<int16_t>(lane_hi), all);
    asc_and(m_lo, is_lo, under, all);
    asc_and(m_hi, is_hi, under, all);
    vector_uint16_t lo, hi, nv;
    asc_duplicate_scalar(lo, uint16_t(0xFFFF), all);
    asc_duplicate_scalar(hi, uint16_t(0x7FFF), all);
    asc_select(nv, lo, cur, m_lo);
    asc_select(nv, hi, nv, m_hi);
    uint32_t group = 16u;
    asc_storealign(idx_u16 + 2u * group_base, nv, asc_update_mask_b16(group));
    // Publish the flag into lane `slot` of the per-AIV cell. The cell is
    // cleared once per q-block and copied to GM with a single MTE3, so the
    // host reads a contiguous byte array instead of a strided index column.
    vector_uint16_t cell, flag_val, new_cell;
    asc_loadalign(cell, flag_cell);
    asc_select(flag_val, one, zero, under);
    vector_bool is_slot;
    asc_eq_scalar(is_slot, lane, static_cast<int16_t>(slot), all);
    asc_select(new_cell, flag_val, cell, is_slot);
    // asc_update_mask_b16 consumes its argument, so use a fresh lane count
    // (the `group` above was already consumed by the index store).
    uint32_t flag_lanes = 16u;
    asc_storealign(flag_cell, new_cell, asc_update_mask_b16(flag_lanes));
}

// Zero the per-AIV fail-flag cell before the q-block's finalize loop.
__simd_vf__ inline void v14_clear_cell(__ubuf__ uint16_t* flag_cell) {
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, uint16_t(0), asc_create_mask_b16(PAT_ALL));
    uint32_t group = 16u;
    asc_storealign(flag_cell, zero, asc_update_mask_b16(group));
}

// Copy the 2-byte radix threshold bits from the select workspace into a
// per-slot threshold cell (V10_2 layout, 32B per slot).
__simd_vf__ inline void v14_copy_threshold(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src) {
    vector_uint16_t thresh_bits;
    asc_loadalign(thresh_bits, src);
    asc_storealign(dst, thresh_bits, asc_create_mask_b16(PAT_VL1));
}

// Derive a safe gate from the sample's high-byte histogram: locate the bucket
// holding the gate_rank-th largest sample value and use that bucket's lower
// bound as the gate. Every value >= the exact gate_rank-th value survives (the
// lower bound only adds boundary ties), so the gate stays safe. The bucket's
// cumulative count is the number of survivors; the caller uses it to fall back
// to the exact radix select when the boundary bucket is too wide.
__simd_vf__ inline void v14_gate_lower_bound(
    __ubuf__ uint16_t* histogram, uint32_t gate_rank,
    __ubuf__ uint16_t* out_thresh, __ubuf__ uint16_t* out_count) {
    vector_bool mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t hist_low, hist_high;
    asc_loadalign(hist_low, histogram);
    asc_loadalign(hist_high, histogram + 128);
    vector_uint16_t rank, bucket;
    asc_duplicate_scalar(rank, static_cast<uint16_t>(gate_rank), mask);
    qli_topk_v12::topk_find_bucket(bucket, hist_low, hist_high, rank);

    // Cumulative count at the threshold bucket = survivors above its lower bound.
    vector_uint16_t lane_mask, lane, scratch, count;
    asc_duplicate_scalar(lane_mask, uint16_t(127), mask);
    asc_and(lane, bucket, lane_mask, mask);
    vector_bool in_low;
    asc_lt_scalar(in_low, bucket, uint16_t(128), mask);
    asc_select(scratch, hist_low, hist_high, in_low);
    asc_gather(count, scratch, lane);

    // Descending bucket b maps back to the raw high byte: b < 128 (non-negative)
    // -> 0x7f - b, else b. The bucket's smallest value uses low byte 0x00 for
    // non-negative and 0xff for negative (larger magnitude is smaller).
    vector_uint16_t raw_high, positive_high, low_byte, zero, ff, threshold;
    asc_duplicate_scalar(scratch, uint16_t(0x7f), mask);
    asc_sub(positive_high, scratch, bucket, mask);
    asc_select(raw_high, positive_high, bucket, in_low);
    asc_duplicate_scalar(zero, uint16_t(0), mask);
    asc_duplicate_scalar(ff, uint16_t(0xff), mask);
    asc_select(low_byte, zero, ff, in_low);
    asc_shiftleft_scalar(threshold, raw_high, int16_t(8), mask);
    asc_or(threshold, threshold, low_byte, mask);

    asc_storealign(out_thresh, threshold, asc_create_mask_b16(PAT_VL1));
    asc_storealign(out_count, count, asc_create_mask_b16(PAT_VL1));
}

// Pad the compacted value tail with -inf up to the 16-element (32B) boundary.
// stream_append_filtered's index rebuild uses aligned loads/stores at
// cand_* + count, so the seeded count must stay 16-element aligned; the -inf
// pad never passes the gate and therefore never reaches the output.
__simd_vf__ inline void v14_pad_value_tail(__ubuf__ bfloat16_t* cand_val, uint32_t kept) {
    const uint32_t tail = kept & 15u;
    if (tail == 0u)
        return;
    const uint32_t base = kept - tail;
    vector_bool all = asc_create_mask_b16(PAT_ALL);
    vector_int16_t lane;
    asc_arange(lane, static_cast<int16_t>(0));
    vector_bool ge_tail;
    asc_ge_scalar(ge_tail, lane, static_cast<int16_t>(tail), all);
    vector_uint16_t value, fill_inf;
    asc_duplicate_scalar(fill_inf, uint16_t(0xFF80), all);
    asc_loadalign(value, reinterpret_cast<__ubuf__ uint16_t*>(cand_val + base));
    asc_select(value, fill_inf, value, ge_tail);
    uint32_t store_lanes = 16u;
    asc_storealign(reinterpret_cast<__ubuf__ uint16_t*>(cand_val + base), value,
                   asc_update_mask_b16(store_lanes));
}

// V14: uniform-sample gate streaming top-k. The AIC side is byte-identical to
// V1/V4 except for the sample pre-pass split order; the AIV side never stores
// logits to GM. Each KV split's 512-column reduce result is filtered directly
// into a per-row candidate buffer.
template <
    bool kIsFP4,
    uint32_t kNumHeads, uint32_t kHeadDim,
    uint32_t kSplitKV, uint32_t kMadM, uint32_t kNumCDStages,
    uint32_t kNumQStages, uint32_t kNumKVStages, uint32_t kNumAccumStages,
    uint32_t kNumLogitsStages,
    uint32_t kPageSize,
    bool kUseAscendKVLayout,
    uintptr_t kStreamBase,
    uint32_t kStreamCap,
    bool kRescanMode,
    typename MakeScheduler
>
__aicore__ inline void mqa_logits_core_stream_v14_impl(
    gm_ptr<uint8_t, Major::K> q,
    gm_ptr<uint8_t, Major::K> kv,
    __gm__ int16_t* sf_q,
    __gm__ int16_t* sf_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    gm_ptr<bfloat16_t, Major::K> output_values,
    gm_ptr<int32_t, Major::K> output_indices,
    __gm__ uint8_t* fail_flags,
    uint32_t topk,
    const MakeScheduler& make_scheduler
) {
    using Scheduler = decltype(make_scheduler(block_idx));
    constexpr bool kIsPaged = kPageSize != 0;
    static_assert(kNumKVStages % 2 == 0, "SF stages alternate between two AIVs");
    static_assert(kSplitKV == 512, "MQA logits kernel expects bf16 SPLIT_KV=512");
    static_assert(kNumHeads >= 4 && kNumHeads <= 64 && kNumHeads % 4 == 0,
                  "Number of heads must be a multiple of 4 in [4, 64]");
    static_assert(kHeadDim == 64 || kHeadDim == 128, "Unsupported head dimension");
    using qk_dtype_t = std::conditional_t<kIsFP4, float4_e2m1x2_t, float8_e4m3_t>;

    constexpr uint32_t kNumVecElems = asc_get_vf_len() / sizeof(bfloat16_t);
    constexpr uint32_t MAD_M = kMadM;
    constexpr uint32_t MAD_M_PADDED = aligned(MAD_M, FRAC_MN);
    constexpr uint32_t MAD_N = kSplitKV;
    constexpr uint32_t MAD_K = kHeadDim;
    // Fixed 8-tile specialization: L0A capacity cap (8 * MAD_M_PADDED * D * 1B <= 64KB); runtime trims usage
    constexpr uint32_t kNumQHTilesPerBlock = 8;
    constexpr uint32_t kNumQHRowsPerBlock = kNumQHTilesPerBlock * MAD_M;
    constexpr uint32_t kNumPaddedQHRowsPerBlock = kNumQHTilesPerBlock * MAD_M_PADDED;
    constexpr uint32_t kNumQTokensPerBlock = kNumQHRowsPerBlock / kNumHeads;
    constexpr uint32_t kNumQTokensPerTile = MAD_M / kNumHeads;
    constexpr uint32_t kSFPairs = kHeadDim / MX_SF_DIVISOR;
    constexpr uint32_t kNumQHRTilesPerAIV = kNumQHTilesPerBlock / 2;
    static_assert(kNumQHRowsPerBlock % kNumHeads == 0, "QH block must contain full query/head groups");
    static_assert(kNumCDStages == 2 || kNumCDStages == 4, "MQA logits currently supports 2 or 4 CD stages");
    static_assert(MAD_M % kNumHeads == 0, "MAD_M must contain full query/head groups");
    static_assert(kNumQTokensPerTile > 0, "AIV score slice must contain at least one query");
    static_assert(kSplitKV != 512 || kNumCDStages == 2, "SPLIT_KV=512 expects 2 CD stages to fit L0C");

    // ---- uniform-sample gate top-k workspace (per AIV) ----------------------
    // V14 has no warm window: every split is reduced into the staging slot.
    // The sample phase appends its splits (values + indices) straight into the
    // row's candidate region with a -inf gate, then compacts it to the sample's
    // top-gate_rank; the main pass extends the same region, skipping the
    // sampled splits so their QK is not recomputed.
    constexpr uint32_t kStreamRows = kNumQHRTilesPerAIV * kNumQTokensPerTile;   // 8
    constexpr uint32_t kStreamMaxTopk = 512;
    // Global candidate target for the gate: 2x topk, matching the CUDA
    // persistent_epoch gate's margin. Expected survivors after the whole row
    // are kV14Target*17/16 = 1088 < kStreamCap, so mid-loop rebuilds vanish.
    constexpr uint32_t kV14Target = 1024u;
    // Head keys of a sample split that the main scan skips (already appended
    // by the pre-pass). Must keep the tail a multiple of 128 for the AIV
    // reduce's lane grouping.
    constexpr uint32_t kV14HoleKeys = 384u;
    static_assert(kV14HoleKeys % 128u == 0u && kV14HoleKeys < kSplitKV,
                  "hole must leave a 128-aligned tail");
    // Per-row sample buffer capacity. 8 sample splits x 512 keys = 4096, which
    // must stay below the slot region element count (4608).
    constexpr uint32_t kV14SampleCap = 4096u;
    static_assert(kStreamCap >= kStreamMaxTopk + 1024u, "stream cap too small");
    static_assert((kStreamCap % 16u) == 0u, "stream cap must keep 32B alignment");
    // Per-slot region = [cand_val | cand_low | cand_high], each part cap*2B.
    constexpr uintptr_t kSlotRegionBytes = 3u * kStreamCap * sizeof(uint16_t);
    static_assert(kV14SampleCap * sizeof(bfloat16_t) <= kSlotRegionBytes,
                  "V14 sample buffer must fit one slot region");
    static_assert((kSlotRegionBytes % 32u) == 0u, "slot region must keep 32B alignment");
    constexpr uint32_t kSlotRegionElems =
        static_cast<uint32_t>(kSlotRegionBytes / sizeof(uint16_t));           // 4608
    constexpr uintptr_t kStreamSlots = kStreamBase;
    constexpr uintptr_t kStreamTmpVal =
        kStreamSlots + kStreamRows * kSlotRegionBytes;
    constexpr uintptr_t kStreamTmpLow =
        kStreamTmpVal + kStreamMaxTopk * sizeof(bfloat16_t);
    constexpr uintptr_t kStreamTmpHigh =
        kStreamTmpLow + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kStreamHighHist =
        kStreamTmpHigh + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kStreamThresh =
        kStreamHighHist + kStreamRows * qli_topk_v12::TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    constexpr uintptr_t kStreamCount = kStreamThresh + kStreamRows * 32u;
    constexpr uintptr_t kStreamLowHist = kStreamCount + kStreamRows * 32u;
    constexpr uintptr_t kStreamTempPos =
        kStreamLowHist + qli_topk_v12::TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    constexpr uintptr_t kStreamPrepIdx = kStreamTempPos + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kStreamOutVal = kStreamPrepIdx + kStreamMaxTopk * sizeof(int32_t);
    constexpr uintptr_t kStreamNanCount = kStreamOutVal + kStreamMaxTopk * sizeof(bfloat16_t);
    constexpr uintptr_t kStreamArScratch = kStreamNanCount + 32u;
    // Positions of the candidates exactly equal to the threshold, in logical
    // order. The tie subset is re-selected from these in page-scan order.
    constexpr uintptr_t kStreamEqPos = kStreamArScratch + 32u;
    // kStreamFinalIdx (512 x int32 = 2KB) aliases eq_pos: finalize runs only
    // after the last rebuild, when eq_pos is idle (eq_pos holds 1888 x u16,
    // comfortably over 512 x i32). Frees 2KB for the 4th logits stage.
    constexpr uintptr_t kStreamFinalIdx = kStreamEqPos;
    constexpr uintptr_t kStreamEnd = kStreamEqPos + kStreamCap * sizeof(uint16_t);
    // Sample-phase select workspace: candidate output (value + raw low/high
    // index), radix histograms and the threshold. The temporary-position slot
    // is NOT re-allocated: the sample select and the streaming collect are
    // mutually exclusive (the sample select runs before the main pass, and the
    // block-tail finalize runs after all appends), so it reuses kStreamTempPos.
    constexpr uintptr_t kSelVal = kStreamEnd;
    constexpr uintptr_t kSelLow = kSelVal + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kSelHigh = kSelLow + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kSelLowHist =
        kSelHigh + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kSelHighHist =
        kSelLowHist + qli_topk_v12::TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    constexpr uintptr_t kSelThresh =
        kSelHighHist + qli_topk_v12::TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    constexpr uintptr_t kV14End = kSelThresh + 32u;
    // 32B cell holding one fail flag per AIV row (lanes 0..kStreamRows-1).
    // Written once per q-block via MTE3 into a contiguous GM array, so the host
    // reads a small contiguous buffer instead of a strided index column.
    constexpr uintptr_t kV14FailCell = kV14End;
    static_assert(kV14FailCell + 32u <= qli_topk_v12::TOPK_UB_LIMIT_BYTES, "V14 stream UB overflow");
    static_assert(kNumQTokensPerBlock * 32u <= kStreamRows * kSlotRegionBytes,
                  "fail staging must fit the candidate region");

    constexpr l1_ptr<qk_dtype_t, Major::K> l1q(kNumPaddedQHRowsPerBlock, kHeadDim, 0);
    constexpr l1_ptr<qk_dtype_t, Major::K> l1kv(kSplitKV, kHeadDim, l1q.offset(kNumQStages));
    constexpr l1_ptr<int16_t> l1_sf_q(kNumPaddedQHRowsPerBlock, kSFPairs, l1kv.offset(kNumKVStages));
    constexpr l1_ptr<int16_t> l1_sf_kv(kSplitKV, kSFPairs, l1_sf_q.offset(kNumQStages));
    constexpr l1_ptr<int16_t> l1_sf_q_tiles(MAD_M_PADDED, kSFPairs, l1_sf_q.addr);
    constexpr l0a_ptr<qk_dtype_t> l0a(MAD_M_PADDED, MAD_K);
    constexpr l0b_ptr<qk_dtype_t> l0b(MAD_N, MAD_K);
    constexpr l0c_ptr<float> l0c(MAD_M_PADDED, MAD_N);

    constexpr uint32_t kNumWeightStages = 2;
    constexpr ub_ptr<bfloat16_t> ub_accum(MAD_M_PADDED, MAD_N, 0);
    constexpr ub_ptr<bfloat16_t> ub_weights(kNumQTokensPerBlock, kNumHeads, ub_accum.offset(kNumAccumStages));
    constexpr ub_ptr<bfloat16_t> ub_logits(kNumQTokensPerTile, MAD_N, ub_weights.offset(kNumWeightStages));

    constexpr ub_ptr<bfloat16_t> ub_logits_head(1, asc_get_vf_len() / sizeof(bfloat16_t),
                                                    ub_logits.offset(kNumLogitsStages));
    // One row per Q block; the 8-element pad keeps each buffer 32B-aligned
    // (paged H=64 blocks hold a single token, so the raw count may not).
    constexpr ub_ptr<uint32_t> ub_seq_start(1, aligned(kNumQTokensPerBlock, 8), ub_logits_head.offset(1));
    constexpr ub_ptr<uint32_t> ub_seq_end(1, aligned(kNumQTokensPerBlock, 8), ub_seq_start.offset(1));
    constexpr uint32_t kNumSFUBStages = kNumKVStages / 2;
    constexpr ub_ptr<int16_t> ub_sf_kv(kIsPaged ? kSplitKV : 0, kSFPairs, ub_seq_end.offset(1));

    static_assert(l1_sf_kv.offset(kNumKVStages) <= L1SizeBytes, "L1 overflow");
    static_assert(l0a.offset(kNumQHTilesPerBlock) <= L0ASizeBytes, "L0A overflow");
    static_assert(l0b.offset(1) <= L0BSizeBytes, "L0B overflow");
    static_assert(l0c.offset(kNumCDStages) <= L0CSizeBytes, "L0C overflow");
    static_assert(ub_logits.offset(kNumLogitsStages) <= UBSizeBytes, "UB overflow");
    static_assert(ub_logits_head.offset(1) <= UBSizeBytes, "UB overflow");
    static_assert(ub_seq_end.offset(1) <= UBSizeBytes, "UB overflow");
    static_assert(ub_sf_kv.offset(kNumSFUBStages) <= UBSizeBytes, "UB overflow");
    static_assert(!kIsPaged || kNumAccumStages + kNumKVStages <= 16, "Scale flag overflow");

    auto scheduler = make_scheduler(block_idx);
    const gm_ptr<int16_t, Major::MN> sf_q_t(scheduler.get_q_sf_stride(), reinterpret_cast<uintptr_t>(sf_q));
    const gm_ptr<qk_dtype_t, Major::K> q_t(q.stride_outer, q.addr, q.stride_batch);
    const gm_ptr<qk_dtype_t, Major::K> kv_t(kv.stride_outer, kv.addr, kv.stride_batch);
    uint32_t q_block_idx, kv_token_base, num_kv_splits;
    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();

        constexpr uint32_t kQEventBase = 0;
        constexpr uint32_t kKVEventBase = kNumQStages;
        set_flags<PIPE_M, PIPE_MTE1, 2>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumQStages, kQEventBase>();
        set_flags<PIPE_MTE1, PIPE_MTE2, kNumKVStages, kKVEventBase>();
        // Scale slots retain their AIV owner across query blocks.
        if constexpr (kIsPaged)
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++stage_idx)
                set_intra_block(PIPE_MTE1, (stage_idx ^ 1u) & 1u, kNumAccumStages + stage_idx);

        uint32_t q_stage_idx = 0;
        uint32_t kv_stage_idx = 0;
        uint32_t cd_stage_idx = 0;
        while (scheduler.next_q_block(q_block_idx, kv_token_base, num_kv_splits)) {
            const uint32_t q_base = scheduler.get_q_base(q_block_idx);
            // Paged scheduling is per request, so its q_block_idx restarts at 0
            // for every request and is not unique across the launch. Key the
            // fail-flag cell by the block's first token instead: unique for
            // both schedulers, and equal to q_block_idx * kNumQTokensPerBlock
            // in the dense case, so rescan still skips the same set on AIC and
            // both AIVs.
            const uint32_t flag_idx = kIsPaged ? q_base : q_block_idx;
            // Rescan kernel: only redo q-blocks the main pass flagged. The
            // flag array is stable (written by the previous launch, same
            // stream), so the AIC and both AIVs skip the same set.
            if constexpr (kRescanMode) {
                if (!v14_block_flagged(fail_flags, flag_idx))
                    continue;
            }
            const uint32_t num_q_tokens_in_block = scheduler.get_num_q_tokens_in_block(q_block_idx);
            const uint32_t num_qh_rows_in_block = num_q_tokens_in_block * kNumHeads;
            const uint32_t num_qh_tiles_in_block = ceil_div(num_qh_rows_in_block, MAD_M);

            asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kQEventBase + q_stage_idx));
            if constexpr (MAD_M == MAD_M_PADDED) {
                fill_mn_tail_block(l1q[q_stage_idx], num_qh_rows_in_block, aligned(num_qh_rows_in_block, FRAC_MN));
                copy_gm_to_l1(l1q[q_stage_idx], q_t.index(q_base * kNumHeads, 0), num_qh_rows_in_block, kHeadDim,
                              asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                copy_gm_to_l1_mx(l1_sf_q[q_stage_idx], sf_q_t.index(q_base * kNumHeads, 0), num_qh_rows_in_block,
                                 kSFPairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            } else {
                const l1_ptr<qk_dtype_t> l1q_m_tiles(MAD_M_PADDED, get_frac_k<qk_dtype_t>(), l1q[q_stage_idx].addr);
                for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++qh_tile_idx) {
                    const uint32_t qh_base = qh_tile_idx * MAD_M;
                    const uint32_t num_m_rows = min(MAD_M, num_qh_rows_in_block - qh_base);
                    const uint32_t sf_q_tile_idx = q_stage_idx * kNumQHTilesPerBlock + qh_tile_idx;
                    const auto q_tile = l1q_m_tiles[qh_tile_idx].as_mad_aligned(kNumPaddedQHRowsPerBlock, kHeadDim);
                    const auto sf_q_tile = l1_sf_q_tiles[sf_q_tile_idx];
                    fill_mn_tail_block(q_tile, num_m_rows, MAD_M_PADDED);
                    copy_gm_to_l1(q_tile, q_t.index(q_base * kNumHeads + qh_base, 0), num_m_rows, kHeadDim,
                                  asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    copy_gm_to_l1_mx(sf_q_tile, sf_q_t.index(q_base * kNumHeads + qh_base, 0), num_m_rows, kSFPairs,
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                }
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kQEventBase + q_stage_idx));

            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kQEventBase + q_stage_idx));
            asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID1);
            for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++qh_tile_idx) {
                const uint32_t qh_base = qh_tile_idx * MAD_M;
                const uint32_t qh_padded_base = qh_tile_idx * MAD_M_PADDED;
                const uint32_t num_m_rows = min(MAD_M, num_qh_rows_in_block - qh_base);
                const auto l0a_tile = l0a[qh_tile_idx].as_mad_aligned(num_m_rows, MAD_K);
                copy_l1_to_l0a(l0a_tile, l1q[q_stage_idx], qh_padded_base, 0);
                copy_l1_to_l0a_mx(l0a_tile, l1_sf_q[q_stage_idx], qh_padded_base, 0, MAD_K);
            }
            asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID1);

            // GM-backed tile check; the AIV branch defines the UB-backed twin
            const auto is_tile_active = [&](uint32_t q_tile_base, uint32_t kv_idx, uint32_t kv_end) __aicore__ -> bool {
                for (uint32_t q_idx = q_tile_base; q_idx < min(q_tile_base + kNumQTokensPerTile, num_q_tokens_in_block); ++q_idx) {
                    const uint32_t row = q_base + q_idx;
                    if constexpr (kIsPaged) {
                        if (kv_idx < scheduler.context_lens[row])
                            return true;
                    } else if (kv_idx < scheduler.cu_seq_len_k_end[row] &&
                               scheduler.cu_seq_len_k_start[row] < kv_end) {
                        return true;
                    }
                }
                return false;
            };

            asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID1);
            // Sample pre-pass first (uniformly spaced splits), then the full
            // row. The AIV evaluates the same sequence, so no extra handshake
            // is needed: it knows how many leading iterations are samples.
            const uint32_t num_sample = kRescanMode ? 0u : v14_num_sample(num_kv_splits);
            uint32_t sample_idx[8];
            for (uint32_t s = 0; s < num_sample; ++s)
                sample_idx[s] = v14_sample_split(s, num_kv_splits, num_sample);
            const auto process_split = [&](uint32_t kv_split_idx, bool holed) __aicore__ {
                // A sample split's head kV14HoleKeys were already appended by
                // the pre-pass, so the main scan skips them. The tail stays a
                // multiple of 128 (kV14HoleKeys = 256 -> 256 = 2x128), which the
                // AIV reduce needs.
                const uint32_t kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx)
                                        + (holed ? kV14HoleKeys : 0u);
                const uint32_t actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx)
                                           - (holed ? kV14HoleKeys : 0u);
                const uint32_t issued_n = aligned(actual_kv, kNumVecElems);
                asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kKVEventBase + kv_stage_idx));
                fill_mn_tail_block(l1kv[kv_stage_idx], actual_kv, issued_n);
                if constexpr (kIsPaged) {
                    const asc_load_l2_cache_mode kv_load_hint = scheduler.has_multiple_q_blocks()
                        ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
                    const uint32_t num_pages = ceil_div(actual_kv, kPageSize);
                    for (uint32_t compact_page = 0; compact_page < num_pages; compact_page += 2) {
                        uint32_t first_page, page_gap;
                        const uint32_t num_batch = scheduler.get_physical_page_batch(kv_token_base, kv_split_idx, compact_page, num_pages, first_page, page_gap);
                        const auto page_src = kv_t + scheduler.get_kv_page_offset_bytes(first_page);
                        const auto page_dst = l1kv[kv_stage_idx].offset_bytes(compact_page * kPageSize * 32u);
                        const uint32_t valid_rows = min(kPageSize, actual_kv - compact_page * kPageSize);
                        copy_gm_to_l1<kUseAscendKVLayout>(page_dst, page_src, valid_rows, kHeadDim, kv_load_hint,
                                                          num_batch, kPageSize,
                                                          page_gap * scheduler.kv_page_stride_bytes);
                    }
                } else {
                    const gm_ptr<int16_t, Major::MN> sf_kv_t(scheduler.get_kv_sf_stride(), reinterpret_cast<uintptr_t>(sf_kv));
                    copy_gm_to_l1(l1kv[kv_stage_idx], kv_t.index(kv_idx, 0), actual_kv, kHeadDim,
                                  asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    copy_gm_to_l1_mx(l1_sf_kv[kv_stage_idx], sf_kv_t.index(kv_idx, 0), actual_kv, kSFPairs,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kKVEventBase + kv_stage_idx));
                asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(kKVEventBase + kv_stage_idx));

                asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
                const auto l0b_tile = l0b.as_mad_aligned(issued_n, MAD_K);
                copy_l1_to_l0b(l0b_tile, l1kv[kv_stage_idx], 0, 0);
                if constexpr (kIsPaged)
                    wait_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kNumAccumStages + kv_stage_idx);
                copy_l1_to_l0b_mx(l0b_tile, l1_sf_kv[kv_stage_idx], 0, 0, MAD_K);
                if constexpr (kIsPaged)
                    set_intra_block(PIPE_MTE1, (kv_stage_idx ^ 1u) & 1u, kNumAccumStages + kv_stage_idx);
                asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
                asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);

                // Alternate an unpaired tile between AIVs across KV splits.
                // Paged top-k: keep each qh tile on the same AIV for every KV split.
            // The alternating form is only safe when a row's logits are written
            // to GM; V14's fused candidate buffer must stay on one AIV per row.
            const uint32_t owner_offset =
                kIsPaged ? 0u : (num_qh_tiles_in_block & kv_split_idx & 1u);
                for (uint32_t qh_tile_idx = 0; qh_tile_idx < num_qh_tiles_in_block; ++qh_tile_idx) {
                    const uint32_t qh_base = qh_tile_idx * MAD_M;
                    const uint32_t q_tile_base = qh_base / kNumHeads;
                    // Skip tiles with no row window overlapping this split
                    if (!is_tile_active(q_tile_base, kv_idx, kv_idx + actual_kv))
                        continue;
                    const uint32_t num_m_rows = min(MAD_M, num_qh_rows_in_block - qh_base);
                    const auto l0c_tile = l0c[cd_stage_idx].as_mad_aligned(num_m_rows, issued_n);
                    const uint32_t accum_owner = (qh_tile_idx + owner_offset) & 1u;
                    const uint32_t accum_stage_idx = ((kv_split_idx * num_qh_tiles_in_block + qh_tile_idx) / 2) % kNumAccumStages;
                    mad(l0c_tile, l0a[qh_tile_idx], l0b_tile, num_m_rows, issued_n, MAD_K,
                        asc_unit_flag_mode::ENABLE_UPDATE, true);
                    wait_intra_block(PIPE_FIX, static_cast<uint8_t>(accum_owner),
                                     static_cast<uint8_t>(accum_stage_idx));
                    const auto accum_tile = ub_accum[accum_stage_idx].as_mad_aligned(num_m_rows, issued_n);
                    copy_l0c_to_ub(accum_tile, l0c_tile, num_m_rows, issued_n, asc_dual_dst_mode::DUAL_DST_DISABLE,
                                   accum_owner, infer_quant_mode<bfloat16_t, float>(), true, false,
                                   asc_unit_flag_mode::ENABLE_UPDATE);
                    set_intra_block(PIPE_FIX, accum_owner, accum_stage_idx);
                    cd_stage_idx = (cd_stage_idx + 1) % kNumCDStages;
                }
                asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
                asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kKVEventBase + kv_stage_idx));
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            };
            for (uint32_t s = 0; s < num_sample; ++s)
                process_split(sample_idx[s], false);
            // Main scan walks only the non-sampled splits: the sample splits'
            // values were appended whole by the pre-pass, so their QK is not
            // recomputed. Both cores evaluate the same sequence, keeping the
            // accum/event chains balanced.
            {
                uint32_t next_sample = 0;
                for (uint32_t m = 0; m < num_kv_splits - num_sample; ++m) {
                    uint32_t kv_split_idx = m + next_sample;
                    while (next_sample < num_sample && sample_idx[next_sample] <= kv_split_idx) {
                        ++kv_split_idx;
                        ++next_sample;
                    }
                    process_split(kv_split_idx, false);
                }
            }
            asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID1);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kQEventBase + q_stage_idx));
            q_stage_idx = (q_stage_idx + 1) % kNumQStages;
        }
    } else {
        // V20-paged enables this branch. The AIV page plumbing already exists
        // (prefetch_sf_kv / publish_sf_kv / reversed_pairs / reduce<kPageSize>),
        // so paged KV is a supported mode instead of a compile-time rejection.
        const uint32_t sub_id = asc_get_sub_block_id();
        constexpr uint32_t kSFLoadEventIdx = kNumWeightStages;
        constexpr uint32_t kSFStoreEventIdx = kNumLogitsStages + 1;
        static_assert(!kIsPaged || kSFStoreEventIdx + kNumSFUBStages <= 8, "Scale event overflow");
        // Release accum stage on PIPE_V so it is not serialized behind the append.
        set_intra_blocks<PIPE_V, kNumAccumStages>(static_cast<uint8_t>(sub_id));
        set_flags<PIPE_V, PIPE_MTE2, kNumWeightStages>();
        if constexpr (kIsPaged)
            set_flags<PIPE_MTE3, PIPE_MTE2, kNumSFUBStages, kSFLoadEventIdx>();

        // Count-readback flags: one event per qh tile, base 4 (Stage1 uses 0..3).
        constexpr uint32_t kStreamCountEventBase = 4u;
        constexpr uint32_t kStreamStoreEvent = 4u;
        static_assert(kStreamCountEventBase + kNumQHRTilesPerAIV <= 8, "count event overflow");

        // Streaming candidate state. The radix selection itself is reused from
        // QuantLightningIndexer.hpp; only the data feed changes.
        using StreamAlgo = qli_topk_v12::TopkSelectConfig<512, 4096, 2, 4, 8192, 2048, 13>;
        // Incremental high-byte histogram. Measured ~1% slower on
        // 131072/65536/32768: each flush is its own VF call (~400 cycles), and
        // the finalize's single pass over the ~1088 survivors is cheaper than
        // spreading it over the scan. Kept behind a flag for experiments.
        constexpr bool kIncrementalHist = false;
        // Per-slot candidate regions: [val | low | high], stride kSlotRegionElems.
        __ubuf__ bfloat16_t* ub_cand_val = reinterpret_cast<__ubuf__ bfloat16_t*>(kStreamSlots);
        __ubuf__ uint16_t* ub_cand_low =
            reinterpret_cast<__ubuf__ uint16_t*>(kStreamSlots + kStreamCap * sizeof(uint16_t));
        __ubuf__ uint16_t* ub_cand_high =
            reinterpret_cast<__ubuf__ uint16_t*>(kStreamSlots + 2u * kStreamCap * sizeof(uint16_t));
        __ubuf__ bfloat16_t* ub_tmp_val = reinterpret_cast<__ubuf__ bfloat16_t*>(kStreamTmpVal);
        __ubuf__ uint16_t* ub_tmp_low = reinterpret_cast<__ubuf__ uint16_t*>(kStreamTmpLow);
        __ubuf__ uint16_t* ub_tmp_high = reinterpret_cast<__ubuf__ uint16_t*>(kStreamTmpHigh);
        __ubuf__ uint16_t* ub_high_hist = reinterpret_cast<__ubuf__ uint16_t*>(kStreamHighHist);
        __ubuf__ uint16_t* ub_thresh = reinterpret_cast<__ubuf__ uint16_t*>(kStreamThresh);
        __ubuf__ uint32_t* ub_count = reinterpret_cast<__ubuf__ uint32_t*>(kStreamCount);
        __ubuf__ uint16_t* ub_low_hist = reinterpret_cast<__ubuf__ uint16_t*>(kStreamLowHist);
        __ubuf__ uint16_t* ub_temp_pos = reinterpret_cast<__ubuf__ uint16_t*>(kStreamTempPos);
        __ubuf__ int32_t* ub_prep_idx = reinterpret_cast<__ubuf__ int32_t*>(kStreamPrepIdx);
        __ubuf__ int32_t* ub_final_idx = reinterpret_cast<__ubuf__ int32_t*>(kStreamFinalIdx);
        __ubuf__ bfloat16_t* ub_out_val = reinterpret_cast<__ubuf__ bfloat16_t*>(kStreamOutVal);
        __ubuf__ uint32_t* ub_nan_count = reinterpret_cast<__ubuf__ uint32_t*>(kStreamNanCount);
        __ubuf__ uint32_t* ub_ar_scratch = reinterpret_cast<__ubuf__ uint32_t*>(kStreamArScratch);
        __ubuf__ uint16_t* ub_eq_pos = reinterpret_cast<__ubuf__ uint16_t*>(kStreamEqPos);
        __ubuf__ uint16_t* ub_fail_cell = reinterpret_cast<__ubuf__ uint16_t*>(kV14FailCell);

        uint32_t logits_stage_idx = 0;
        uint32_t weight_stage_idx = 0;
        uint32_t kv_stage_idx = 0;
        uint32_t stream_count[kStreamRows] = {};
        // Number of values collected per row during the sample pre-pass.
        uint32_t sample_count[kStreamRows] = {};
        // Scalar mirror of each row's candidate count. The sample pre-pass
        // maintains it exactly (append-all has a deterministic count), so the
        // gate does not have to read back the asynchronously written ub_count.
        uint32_t cand_count[kStreamRows] = {};
        // First 8 bytes of each row's valid logits; seeds the reference page
        // permutation used only to break ties at the top-k threshold.
        // V14 is relaxed-tie only; the seed stays zero and is passed on for
        // stream_rebuild signature compatibility.
        uint64_t stream_seed[kStreamRows] = {};
        // Keep the SF producer ahead across requests; the consumer retains its own cursor.
        auto sf_scheduler = scheduler;
        uint32_t sf_q_block_idx = 0, sf_kv_token_base = 0, num_sf_splits = 0, sf_split_idx = 0;
        uint32_t sf_num_pages[kNumSFUBStages] = {};
        const auto prefetch_sf_kv = [&](uint32_t kv_stage_idx) __aicore__ {
            if constexpr (kIsPaged) {
                const uint32_t sf_stage_idx = kv_stage_idx / 2;
                if (sf_split_idx == num_sf_splits) {
                    if (!sf_scheduler.next_q_block(sf_q_block_idx, sf_kv_token_base, num_sf_splits)) {
                        // An empty future slot issues no copy or ready notification.
                        if (sub_id == ((kv_stage_idx ^ 1u) & 1u)) sf_num_pages[sf_stage_idx] = 0;
                        return;
                    }
                    sf_split_idx = 0;
                }
                // Both AIVs advance; only the owner transfers this stage.
                // Follow the processed-split order (samples first, then the
                // main scan), not the raw 0,1,2,... index.
                const uint32_t step = sf_split_idx++;
                const uint32_t kv_split_idx = v14_processed_split(
                    step, num_sf_splits, v14_num_sample(num_sf_splits));
                if (sub_id != ((kv_stage_idx ^ 1u) & 1u)) return;
                const uint32_t num_pages = ceil_div(
                    sf_scheduler.get_num_kv_block_tokens(sf_kv_token_base, kv_split_idx), kPageSize);
                sf_num_pages[sf_stage_idx] = num_pages;
                const asc_load_l2_cache_mode sf_load_hint = sf_scheduler.has_multiple_q_blocks()
                    ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(kSFLoadEventIdx + sf_stage_idx));
                for (uint32_t compact_page = 0; compact_page < num_pages; compact_page += 2) {
                    uint32_t first_page, page_gap;
                    const uint32_t num_batch = sf_scheduler.get_physical_page_batch(
                        sf_kv_token_base, kv_split_idx, compact_page, num_pages, first_page, page_gap);
                    const auto sf_page_src = reinterpret_cast<__gm__ int16_t*>(
                        reinterpret_cast<uintptr_t>(sf_kv) + sf_scheduler.get_kv_page_offset_bytes(first_page));
                    copy_gm_to_ub(ub_sf_kv[sf_stage_idx].ptr() + compact_page * kPageSize * kSFPairs,
                        sf_page_src, num_batch, kPageSize * kSFPairs,
                        page_gap * sf_scheduler.kv_page_stride_bytes, sf_load_hint);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(kSFLoadEventIdx + sf_stage_idx));
            }
        };
        const auto publish_sf_kv = [&](uint32_t kv_stage_idx) __aicore__ {
            if constexpr (kIsPaged) {
                if (sub_id != ((kv_stage_idx ^ 1u) & 1u)) return;
                const uint32_t sf_stage_idx = kv_stage_idx / 2;
                const uint32_t num_pages = sf_num_pages[sf_stage_idx];
                if (!num_pages) return;
                asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(kSFLoadEventIdx + sf_stage_idx));
                if constexpr (!kUseAscendKVLayout && kSFPairs == 2)
                    vf_mqa_logits_pack_scales(ub_sf_kv[sf_stage_idx].ptr(), num_pages * kPageSize * kSFPairs);
                asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(kSFStoreEventIdx + sf_stage_idx));
                asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(kSFStoreEventIdx + sf_stage_idx));
                wait_intra_block(PIPE_MTE3, sub_id, kNumAccumStages + kv_stage_idx);
                asc_copy_ub2l1(l1_sf_kv[kv_stage_idx].ptr(), ub_sf_kv[sf_stage_idx].ptr(),
                    num_pages * kPageSize * kSFPairs * sizeof(int16_t));
                set_intra_block(PIPE_MTE3, sub_id, kNumAccumStages + kv_stage_idx);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(kSFLoadEventIdx + sf_stage_idx));
            }
        };
        if constexpr (kIsPaged) {
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++stage_idx)
                prefetch_sf_kv(stage_idx);
            for (uint32_t stage_idx = 0; stage_idx < kNumKVStages; ++stage_idx)
                publish_sf_kv(stage_idx);
        }

        while (scheduler.next_q_block(q_block_idx, kv_token_base, num_kv_splits)) {
            const uint32_t q_base = scheduler.get_q_base(q_block_idx);
            // Paged scheduling is per request, so its q_block_idx restarts at 0
            // for every request and is not unique across the launch. Key the
            // fail-flag cell by the block's first token instead: unique for
            // both schedulers, and equal to q_block_idx * kNumQTokensPerBlock
            // in the dense case, so rescan still skips the same set on AIC and
            // both AIVs.
            const uint32_t flag_idx = kIsPaged ? q_base : q_block_idx;
            // Rescan kernel: only redo q-blocks the main pass flagged. The
            // flag array is stable (written by the previous launch, same
            // stream), so the AIC and both AIVs skip the same set.
            if constexpr (kRescanMode) {
                if (!v14_block_flagged(fail_flags, flag_idx))
                    continue;
            }
            const uint32_t num_q_tokens_in_block = scheduler.get_num_q_tokens_in_block(q_block_idx);
            const uint32_t num_qh_rows_in_block = num_q_tokens_in_block * kNumHeads;
            const uint32_t num_qh_tiles_in_block = ceil_div(num_qh_rows_in_block, MAD_M);
            // The previous q-block's finalize is a chain of __simd_vf__ bodies whose
            // scalar stores (count_out) must land before the reset below. A V->S
            // event orders the whole VF chain ahead of the scalar writes without
            // stalling MTE2/MTE3. Event 4 is free here: the loop below waits every
            // count event before finalize and the store event is drained per row.
            set_flag(PIPE_V, PIPE_S, static_cast<event_t>(kStreamCountEventBase));
            wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(kStreamCountEventBase));
            // Fresh streaming state for this q-block. The pre-set flags make the
            // first split's count readback a no-op.
            for (uint32_t s = 0; s < kStreamRows; ++s) {
                stream_count[s] = 0;
                sample_count[s] = 0;
                cand_count[s] = 0;
                stream_seed[s] = 0;
                ub_count[s * 8u] = 0;
                // The sample pre-pass appends with a -inf gate (every value
                // passes); the gate derived from it overwrites this cell.
                ub_thresh[s * 16u] = 0xFF80u;
                if constexpr (kIncrementalHist) {
                    // [1] tracks how much of the candidate buffer the
                    // incremental high-byte histogram already covers.
                    ub_count[s * 8u + 1u] = 0;
                    // Clear this row's high-byte histogram (and its NaN count)
                    // so the appends can accumulate into it incrementally.
                    qli_topk_v12::topk_build_high_histogram(
                        ub_cand_val + s * kSlotRegionElems, 0u,
                        ub_high_hist + s * qli_topk_v12::TOPK_HISTOGRAM_BINS,
                        true, topk, ub_nan_count);
                }
            }
            for (uint32_t t = 0; t < kNumQHRTilesPerAIV; ++t)
                set_flag(PIPE_V, PIPE_S, static_cast<event_t>(kStreamCountEventBase + t));
            // Per-Q-block seq bounds via MTE2, reused across all KV splits
            if constexpr (kIsPaged) {
                copy_gm_to_ub(ub_seq_end.ptr(), scheduler.context_lens + q_base, 1, num_q_tokens_in_block,
                              num_q_tokens_in_block * sizeof(uint32_t), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            } else {
                copy_gm_to_ub(ub_seq_start.ptr(), scheduler.cu_seq_len_k_start + q_base, 1, num_q_tokens_in_block,
                              num_q_tokens_in_block * sizeof(uint32_t), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                copy_gm_to_ub(ub_seq_end.ptr(), scheduler.cu_seq_len_k_end + q_base, 1, num_q_tokens_in_block,
                              num_q_tokens_in_block * sizeof(uint32_t), asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            }
            // Scalar UB reads run on PIPE_S, outside the V/MTE2/MTE3 event triads; order them
            // after the seq copies with a (MTE2, PIPE_S) flag pair (set/wait share arg order).
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            // UB-backed seq bounds; serve the tile check and store paths
            const auto seq_ks = [&](uint32_t q_in_block) __aicore__ -> uint32_t {
                return kIsPaged ? 0u : ub_seq_start.ptr()[q_in_block];
            };
            const auto seq_ke = [&](uint32_t q_in_block) __aicore__ -> uint32_t {
                return ub_seq_end.ptr()[q_in_block];
            };
            const auto is_tile_active = [&](uint32_t q_tile_base, uint32_t kv_idx, uint32_t kv_end) __aicore__ -> bool {
                for (uint32_t q_idx = q_tile_base; q_idx < min(q_tile_base + kNumQTokensPerTile, num_q_tokens_in_block); ++q_idx) {
                    if (kv_idx >= seq_ke(q_idx))
                        continue;
                    if constexpr (kIsPaged)
                        return true;
                    else if (seq_ks(q_idx) < kv_end)
                        return true;
                }
                return false;
            };
            // Turn the uniform sample into the row's gate. gate_rank is the
            // expected sample rank of the row's global kV14Target-th value:
            //   gate_rank = ceil(kV14Target * sample_n * 17 / (16 * valid_len))
            // The 17/16 factor is the same over-allocation CUDA uses. Rows
            // whose sample already covers the whole row, or whose sample is
            // too short, run with gate = -inf (exact path).
            const auto v14_gate_from_sample = [&](uint32_t slot, uint32_t valid_len) __aicore__ {
                // The sample pre-pass already appended its splits (with a -inf
                // gate, so every value passed) into this slot's candidate
                // region. Derive the gate from the live candidate buffer and
                // keep it: the main pass extends it instead of restarting.
                const uint32_t sample_n = sample_count[slot];
                const uint32_t count = cand_count[slot];
                __ubuf__ bfloat16_t* sample = reinterpret_cast<__ubuf__ bfloat16_t*>(
                    kStreamSlots + slot * kSlotRegionBytes);
                auto* row_high_hist = ub_high_hist + slot * qli_topk_v12::TOPK_HISTOGRAM_BINS;
                auto* count_out = ub_count + slot * 8u;
                if constexpr (kIncrementalHist) {
                    // Flush the sample values appended by the pre-pass into the
                    // incremental histogram before the buffer is compacted.
                    if (count > count_out[1]) {
                        qli_topk_v12::topk_accumulate_high_histogram(
                            sample + count_out[1], count - count_out[1], row_high_hist, topk);
                        count_out[1] = count;
                    }
                }
                __ubuf__ uint16_t* cand_low = ub_cand_low + slot * kSlotRegionElems;
                __ubuf__ uint16_t* cand_high = ub_cand_high + slot * kSlotRegionElems;
                __ubuf__ bfloat16_t* sel_val = reinterpret_cast<__ubuf__ bfloat16_t*>(kSelVal);
                __ubuf__ uint16_t* sel_low = reinterpret_cast<__ubuf__ uint16_t*>(kSelLow);
                __ubuf__ uint16_t* sel_high = reinterpret_cast<__ubuf__ uint16_t*>(kSelHigh);
                __ubuf__ uint16_t* sel_temp_pos = ub_temp_pos;
                __ubuf__ uint16_t* sel_low_hist = reinterpret_cast<__ubuf__ uint16_t*>(kSelLowHist);
                __ubuf__ uint16_t* sel_high_hist = reinterpret_cast<__ubuf__ uint16_t*>(kSelHighHist);
                __ubuf__ uint16_t* sel_thresh = reinterpret_cast<__ubuf__ uint16_t*>(kSelThresh);
                bool use_gate = (sample_n >= topk) && (valid_len > sample_n) && (count > 0u);
                uint32_t gate_rank = 0u;
                if (use_gate) {
                    gate_rank = static_cast<uint32_t>(
                        (static_cast<uint64_t>(kV14Target) * sample_n * 17u
                         + 16ull * valid_len - 1ull) / (16ull * valid_len));
                    if (gate_rank == 0u)
                        gate_rank = 1u;
                    if (gate_rank > topk)
                        gate_rank = topk;
                    // The 17/16 formula margin is NOT by itself a sufficient
                    // safety margin for the bucket-lower-bound gate: two
                    // experiments both failed the 49-shape sweep at 65536+.
                    // (1) floor-aligning 17 -> 16 dropped the margin entirely.
                    // (2) using the exact rank (no rounding) also failed at
                    //     4096x65536 / 8192x65536 / 4096x131072, even though
                    //     the linear-filter branch keeps 17/16 intact: the
                    //     bucket lower bound plus the 1/sqrt(sample_n) sample
                    //     noise can still push the retained set above the true
                    //     top-k threshold often enough to matter at 64k+ rows.
                    // Rounding UP to a 16 boundary adds a full extra bucket of
                    // headroom (17 -> 32, 13 -> 16) and passes everything; the
                    // per-row rebuild it can cause is cheaper than the silent
                    // value loss. Keep the round-up.
                    gate_rank = aligned(gate_rank, 16u);
                    if (gate_rank >= count)
                        use_gate = false;
                }
                if (use_gate) {
                    ub_nan_count[0] = 0;
                    // Unclamped histogram (keep_count = count) so the bucket's
                    // cumulative count is the true survivor count.
                    qli_topk_v12::topk_build_high_histogram(
                        sample, count, sel_high_hist, true, count, ub_nan_count);
                    // The count goes to the 32B-aligned ar_scratch cell (the
                    // scalar read below happens before stream_collect reuses it).
                    __ubuf__ uint16_t* count_cell =
                        reinterpret_cast<__ubuf__ uint16_t*>(ub_ar_scratch);
                    v14_gate_lower_bound(sel_high_hist, gate_rank, sel_thresh, count_cell);
                    // The count write is on the vector pipe; bridge to scalar.
                    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                    const uint32_t bucket_count = count_cell[0];
                    // V19_6 experiment: force the exact-rank gate (the existing
                    // fallback) instead of the coarse bucket lower bound, so the
                    // gate keeps ~gate_rank candidates instead of ~17x that.
                    const bool kV14ExactGate = (valid_len <= 32768u);
                    if (!kV14ExactGate && bucket_count + 16u <= kStreamCap) {
                        // Gate = lower bound of the threshold bucket. A single
                        // linear filter plus an in-place compaction replaces the
                        // full radix select; the retained set is a superset of
                        // the exact top-gate_rank and fits the candidate buffer.
                        __ubuf__ uint16_t* gate_thresh = ub_thresh + slot * 16u;
                        v14_copy_threshold(gate_thresh, sel_thresh);
                        qli_topk_v12::stream_collect<2>(
                            sample, count, gate_thresh, ub_eq_pos, ub_ar_scratch);
                        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                        const uint32_t kept = ub_ar_scratch[0] / sizeof(uint16_t);
                        qli_topk_v12::stream_compact_inplace(
                            sample, cand_low, cand_high, ub_eq_pos, kept);
                        v14_pad_value_tail(sample, kept);
                        const uint32_t padded = aligned(kept, 16u);
                        ub_count[slot * 8u] = padded;
                        cand_count[slot] = padded;
                        if constexpr (kIncrementalHist) {
                            // The sample histogram counted every sampled value,
                            // but the discarded ones may sit above the eventual
                            // top-k threshold when the gate over-estimates.
                            // Rebuild over the compacted survivors only so the
                            // over-count cannot corrupt the select.
                            qli_topk_v12::topk_build_high_histogram(
                                sample, padded, row_high_hist, true, topk, ub_nan_count);
                            count_out[1] = padded;
                        }
                    } else {
                        // Wide boundary bucket (heavy ties): the linear filter
                        // could overflow the candidate buffer, so fall back to
                        // the exact radix select.
                        qli_topk_v12::topk_select_candidates<StreamAlgo, true, false, 0, true>(
                            sample, cand_low, cand_high, count,
                            sel_val, sel_low, sel_high, sel_temp_pos,
                            sel_low_hist, sel_high_hist, sel_thresh, gate_rank, ub_nan_count);
                        v14_copy_threshold(ub_thresh + slot * 16u, sel_thresh);
                        // Keep only the sample's top-gate_rank values: every
                        // sample value above the gate is among them, and the
                        // main pass appends every remaining value >= gate.
                        v14_copy_u16(reinterpret_cast<__ubuf__ uint16_t*>(sample),
                                     reinterpret_cast<__ubuf__ uint16_t*>(sel_val), gate_rank);
                        v14_copy_u16(cand_low, sel_low, gate_rank);
                        v14_copy_u16(cand_high, sel_high, gate_rank);
                        ub_count[slot * 8u] = gate_rank;
                        cand_count[slot] = gate_rank;
                        if constexpr (kIncrementalHist) {
                            qli_topk_v12::topk_build_high_histogram(
                                sample, gate_rank, row_high_hist, true, topk, ub_nan_count);
                            count_out[1] = gate_rank;
                        }
                    }
                } else {
                    // bf16 -inf: every finite value passes the filter. The
                    // candidate buffer already holds every sample value.
                    ub_thresh[slot * 16u] = 0xFF80u;
                    ub_count[slot * 8u] = cand_count[slot];
                }
            };

            // Feed one row's slice of the current KV split. Every split is a
            // filtered append (V10_2's phase 1); the gate was fixed by the
            // sample pre-pass, so there is no warm window or transition.
            const auto v14_row_step = [&](uint32_t slot, uint32_t q_in_block, uint32_t count,
                                          __ubuf__ bfloat16_t* stage, uint32_t q_local,
                                          uint32_t kv_idx, uint32_t actual_kv,
                                          event_t count_event) __aicore__ {
                (void)count_event;
                const uint32_t ks = seq_ks(q_in_block);
                const uint32_t ke = seq_ke(q_in_block);
                const uint32_t begin = max(kv_idx, ks);
                const uint32_t end = min(kv_idx + actual_kv, ke);
                if (begin >= end)
                    return;
                const uint32_t n = end - begin;
                const uint32_t index_base = begin - ks;
                const uint32_t row_valid_len = ke > ks ? ke - ks : 0;
                __ubuf__ bfloat16_t* cand_val = ub_cand_val + slot * kSlotRegionElems;
                __ubuf__ uint16_t* cand_low = ub_cand_low + slot * kSlotRegionElems;
                __ubuf__ uint16_t* cand_high = ub_cand_high + slot * kSlotRegionElems;
                auto* high_hist = ub_high_hist + slot * qli_topk_v12::TOPK_HISTOGRAM_BINS;
                auto* thresh = ub_thresh + slot * 16u;
                auto* count_out = ub_count + slot * 8u;
                if constexpr (kIncrementalHist) {
                    // Accumulate the incremental high-byte histogram over the
                    // candidates appended by earlier splits, in 256-value
                    // batches. The count readback is already ordered by
                    // count_event.
                    if (count >= count_out[1] + 256u) {
                        qli_topk_v12::topk_accumulate_high_histogram(
                            cand_val + count_out[1], count - count_out[1], high_hist, topk);
                        count_out[1] = count;
                    }
                }
                // +16 covers the 32B tail padding of the filtered append.
                if (count + n + 16u > kStreamCap) {
                    if constexpr (kIncrementalHist) {
                        if (count > count_out[1]) {
                            qli_topk_v12::topk_accumulate_high_histogram(
                                cand_val + count_out[1], count - count_out[1], high_hist, topk);
                            count_out[1] = count;
                        }
                    }
                    qli_topk_v12::stream_rebuild<StreamAlgo, false, kIncrementalHist>(
                        cand_val, cand_low, cand_high, count, topk,
                        row_valid_len, stream_seed[slot],
                        ub_tmp_val,
                        ub_tmp_low,
                        ub_tmp_high, ub_eq_pos,
                        reinterpret_cast<__ubuf__ uint16_t*>(ub_prep_idx),
                        high_hist, ub_low_hist, thresh, ub_temp_pos, ub_nan_count, count_out);
                    count = topk;
                    if constexpr (kIncrementalHist) {
                        // The compacted head is a subset of the values already
                        // counted; resume from the new count.
                        count_out[1] = count;
                    }
                }
                {
                    auto* batch = stage + q_local * kSplitKV + (begin - kv_idx);
                    if (((index_base & 0xFFFFu) + n) <= 65536u)
                        qli_topk_v12::stream_append_filtered<true>(
                            batch, n, cand_val, cand_low, cand_high,
                            count, index_base, thresh, count_out, ub_ar_scratch);
                    else
                        qli_topk_v12::stream_append_filtered<>(
                            batch, n, cand_val, cand_low, cand_high,
                            count, index_base, thresh, count_out, ub_ar_scratch);
                }
            };

            // Sample pre-pass: append this row's slice of a sampled split into
            // its candidate region with a -inf gate (every value passes). The
            // main scan then skips this split, so its QK is computed only once.
            const auto v14_sample_append = [&](uint32_t slot, uint32_t q_in_block,
                                               __ubuf__ bfloat16_t* stage, uint32_t q_local,
                                               uint32_t kv_idx, uint32_t actual_kv) __aicore__ {
                uint32_t count = cand_count[slot];
                const uint32_t ks = seq_ks(q_in_block);
                const uint32_t ke = seq_ke(q_in_block);
                const uint32_t begin = max(kv_idx, ks);
                const uint32_t end = min(kv_idx + actual_kv, ke);
                if (begin >= end)
                    return;
                const uint32_t n = end - begin;
                const uint32_t index_base = begin - ks;
                const uint32_t row_valid_len = ke > ks ? ke - ks : 0;
                // True sample length drives the gate rank; it is independent of
                // how many values the candidate buffer currently holds.
                if (sample_count[slot] < kV14SampleCap)
                    sample_count[slot] = min(kV14SampleCap, sample_count[slot] + n);
                __ubuf__ bfloat16_t* cand_val = ub_cand_val + slot * kSlotRegionElems;
                __ubuf__ uint16_t* cand_low = ub_cand_low + slot * kSlotRegionElems;
                __ubuf__ uint16_t* cand_high = ub_cand_high + slot * kSlotRegionElems;
                auto* high_hist = ub_high_hist + slot * qli_topk_v12::TOPK_HISTOGRAM_BINS;
                auto* thresh = ub_thresh + slot * 16u;
                auto* count_out = ub_count + slot * 8u;
                if constexpr (kIncrementalHist) {
                    if (count >= count_out[1] + 256u) {
                        qli_topk_v12::topk_accumulate_high_histogram(
                            cand_val + count_out[1], count - count_out[1], high_hist, topk);
                        count_out[1] = count;
                    }
                }
                // +16 covers the 32B tail padding of the append.
                if (count + n + 16u > kStreamCap) {
                    if constexpr (kIncrementalHist) {
                        if (count > count_out[1]) {
                            qli_topk_v12::topk_accumulate_high_histogram(
                                cand_val + count_out[1], count - count_out[1], high_hist, topk);
                            count_out[1] = count;
                        }
                    }
                    qli_topk_v12::stream_rebuild<StreamAlgo, false, kIncrementalHist>(
                        cand_val, cand_low, cand_high, count, topk,
                        row_valid_len, stream_seed[slot],
                        ub_tmp_val, ub_tmp_low, ub_tmp_high, ub_eq_pos,
                        reinterpret_cast<__ubuf__ uint16_t*>(ub_prep_idx),
                        high_hist, ub_low_hist, thresh, ub_temp_pos, ub_nan_count, count_out);
                    count = topk;
                    if constexpr (kIncrementalHist)
                        count_out[1] = count;
                }
                auto* batch = stage + q_local * kSplitKV + (begin - kv_idx);
                v14_append_all(batch, n, cand_val, cand_low, cand_high, count, index_base, count_out);
                cand_count[slot] = count + aligned(n, 16u);
            };
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(weight_stage_idx));
            copy_gm_to_ub(ub_weights[weight_stage_idx].ptr(), weights.index(q_base, 0).ptr(), num_q_tokens_in_block,
                          kNumHeads, weights.stride_outer * sizeof(bfloat16_t),
                          asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(weight_stage_idx));
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(weight_stage_idx));
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

            const uint32_t num_sample = kRescanMode ? 0u : v14_num_sample(num_kv_splits);
            uint32_t sample_idx[8];
            for (uint32_t s = 0; s < num_sample; ++s)
                sample_idx[s] = v14_sample_split(s, num_kv_splits, num_sample);
            const auto process_split = [&](uint32_t kv_split_idx, int32_t append_mode,
                                           bool holed) __aicore__ {
                // append_mode: 0 = normal filtered append (main scan),
                //              1 = sample pre-pass append (-inf gate),
                //              2 = consume-only (main scan re-runs a sample
                //                  split: its QK must be recomputed for the
                //                  accum handshake, but its values were already
                //                  appended during the pre-pass, so appending
                //                  again would duplicate them in the candidate
                //                  buffer and corrupt the select's counts).
                if constexpr (kIsPaged)
                    prefetch_sf_kv(kv_stage_idx);
                const uint32_t kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx)
                                        + (holed ? kV14HoleKeys : 0u);
                const uint32_t actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx)
                                           - (holed ? kV14HoleKeys : 0u);
                const uint32_t issued_n = aligned(actual_kv, kNumVecElems);
                uint32_t reversed_pairs = 0;
                if constexpr (kIsPaged) {
                    const uint32_t num_pages = ceil_div(actual_kv, kPageSize);
                    for (uint32_t compact_page = 0; compact_page + 1 < num_pages; compact_page += 2) {
                        const uint32_t physical_page = scheduler.get_physical_page(kv_token_base, kv_split_idx, compact_page);
                        const uint32_t partner_physical_page = scheduler.get_physical_page(kv_token_base, kv_split_idx, compact_page + 1);
                        reversed_pairs |= static_cast<uint32_t>(physical_page > partner_physical_page)
                                          << (compact_page / 2);
                    }
                }
                // Paged top-k: keep each qh tile on the same AIV for every KV split.
            // The alternating form is only safe when a row's logits are written
            // to GM; V14's fused candidate buffer must stay on one AIV per row.
            const uint32_t owner_offset =
                kIsPaged ? 0u : (num_qh_tiles_in_block & kv_split_idx & 1u);
                for (uint32_t qh_tile_idx = sub_id ^ owner_offset; qh_tile_idx < num_qh_tiles_in_block; qh_tile_idx += 2) {
                    const uint32_t qh_base = qh_tile_idx * MAD_M;
                    const uint32_t q_tile_base = qh_base / kNumHeads;
                    const uint32_t ts_ = (qh_tile_idx - sub_id) / 2;
                    const uint32_t slot0 = ts_ * kNumQTokensPerTile;
                    const event_t count_event = static_cast<event_t>(kStreamCountEventBase + ts_);
                    // Mirror the AIC's skip: run only when a row window overlaps this split.
                    if (is_tile_active(q_tile_base, kv_idx, kv_idx + actual_kv)) {
                        const uint32_t accum_stage_idx = ((kv_split_idx * num_qh_tiles_in_block + qh_tile_idx) / 2) % kNumAccumStages;
                        wait_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                        const auto ub_logits_stage = ub_logits[logits_stage_idx];
                        auto score = ub_accum[accum_stage_idx].ptr();
                        auto weight = ub_weights[weight_stage_idx].ptr();
                        // Every row reduces into the staging slot; the sample
                        // collect and the filtered append both read it there.
                        for (uint32_t q_local = 0; q_local < kNumQTokensPerTile;) {
                            const uint32_t q_idx = q_tile_base + q_local;
                            if (q_idx >= num_q_tokens_in_block)
                                break;
                            constexpr uint32_t kElemsPerReg = asc_get_vf_len() / sizeof(bfloat16_t);
                            const uint32_t groups = issued_n / kElemsPerReg;
                            const bool pair_candidate =
                                q_local + 1 < kNumQTokensPerTile && q_idx + 1 < num_q_tokens_in_block;
                            if (pair_candidate) {
                                // Staging row stride is kSplitKV, so two rows can be reduced at once.
                                auto* row_line2 = ub_logits_stage.ptr() + q_local * kSplitKV;
                                switch (groups) {
                                    case 1: vf_mqa_logits_reduce<kPageSize, kElemsPerReg, kNumHeads, kSplitKV, 2>(
                                                score, weight, row_line2, q_local, q_idx, reversed_pairs); break;
                                    case 2: vf_mqa_logits_reduce<kPageSize, 2 * kElemsPerReg, kNumHeads, kSplitKV, 2>(
                                                score, weight, row_line2, q_local, q_idx, reversed_pairs); break;
                                    case 3: vf_mqa_logits_reduce<kPageSize, 3 * kElemsPerReg, kNumHeads, kSplitKV, 2>(
                                                score, weight, row_line2, q_local, q_idx, reversed_pairs); break;
                                    case 4: vf_mqa_logits_reduce<kPageSize, 4 * kElemsPerReg, kNumHeads, kSplitKV, 2>(
                                                score, weight, row_line2, q_local, q_idx, reversed_pairs); break;
                                    default: ascendc_assert(false, "Unsupported issued_n in V14 reduce");
                                }
                                q_local += 2;
                                continue;
                            }
                            auto* row_line = ub_logits_stage.ptr() + q_local * kSplitKV;
                            switch (groups) {
                                case 1: vf_mqa_logits_reduce<kPageSize, kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                case 2: vf_mqa_logits_reduce<kPageSize, 2 * kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                case 3: vf_mqa_logits_reduce<kPageSize, 3 * kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                case 4: vf_mqa_logits_reduce<kPageSize, 4 * kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                default: ascendc_assert(false, "Unsupported issued_n in V14 reduce");
                            }
                            q_local += 1;
                        }
                        // Release accum on PIPE_V: V-pipe order guarantees it runs after the reduce.
                        set_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                        // Counts written by this tile's appends in the previous split.
                        wait_flag(PIPE_V, PIPE_S, count_event);
                        if (append_mode == 1) {
                            v14_sample_append(slot0, q_tile_base, ub_logits_stage.ptr(), 0,
                                              kv_idx, actual_kv);
                            if (q_tile_base + 1 < num_q_tokens_in_block)
                                v14_sample_append(slot0 + 1, q_tile_base + 1,
                                                  ub_logits_stage.ptr(), 1, kv_idx, actual_kv);
                        } else if (append_mode == 0) {
                            const uint32_t c0 = ub_count[slot0 * 8u];
                            const uint32_t c1 = ub_count[(slot0 + 1u) * 8u];
                            v14_row_step(slot0, q_tile_base, c0, ub_logits_stage.ptr(), 0, kv_idx,
                                         actual_kv, count_event);
                            if (q_tile_base + 1 < num_q_tokens_in_block)
                                v14_row_step(slot0 + 1, q_tile_base + 1, c1, ub_logits_stage.ptr(), 1,
                                             kv_idx, actual_kv, count_event);
                        }
                        // append_mode == 2: consume-only.
                        logits_stage_idx = (logits_stage_idx + 1) % kNumLogitsStages;
                    } else {
                        // Keep the set/wait chain balanced even when the tile is idle.
                        wait_flag(PIPE_V, PIPE_S, count_event);
                    }
                    set_flag(PIPE_V, PIPE_S, count_event);
                }
                if constexpr (kIsPaged)
                    publish_sf_kv(kv_stage_idx);
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            };
            for (uint32_t s = 0; s < num_sample; ++s)
                process_split(sample_idx[s], 1, false);

            // Phase boundary: the sample pre-pass is complete, so every row of
            // this AIV derives its gate exactly once, before any filtered
            // append. Runs even for rows whose first main split is inactive, so
            // no row is left with an unset threshold. With no sampling the
            // reset already left gate = -inf, so this is unnecessary.
            if (num_sample > 0u) {
                for (uint32_t ts = 0; ts < kNumQHRTilesPerAIV; ++ts) {
                    const uint32_t qh_tile_g = sub_id + 2 * ts;
                    if (qh_tile_g >= num_qh_tiles_in_block)
                        break;
                    const event_t gate_event = static_cast<event_t>(kStreamCountEventBase + ts);
                    // The last sample append's count_out write is still in
                    // flight; order it ahead of the scalar readback the gate
                    // needs, then re-arm the per-tile count chain.
                    wait_flag(PIPE_V, PIPE_S, gate_event);
                    const uint32_t q_tile_g = (qh_tile_g * MAD_M) / kNumHeads;
                    for (uint32_t q_local = 0; q_local < kNumQTokensPerTile; ++q_local) {
                        const uint32_t q_in_block = q_tile_g + q_local;
                        if (q_in_block >= num_q_tokens_in_block)
                            break;
                        const uint32_t slot = ts * kNumQTokensPerTile + q_local;
                        const uint32_t ks_g = seq_ks(q_in_block);
                        const uint32_t ke_g = seq_ke(q_in_block);
                        v14_gate_from_sample(slot, ke_g > ks_g ? ke_g - ks_g : 0u);
                    }
                    set_flag(PIPE_V, PIPE_S, gate_event);
                }
            }

            // Main scan walks only the non-sampled splits, mirroring the AIC:
            // the sample splits' values are already in the candidate region, so
            // their QK is not recomputed at all. The running pointer maps the
            // m-th non-sample split in O(1) amortized, and both cores evaluate
            // the same sequence, so the accum chain stays balanced.
            {
                uint32_t next_sample = 0;
                for (uint32_t m = 0; m < num_kv_splits - num_sample; ++m) {
                    uint32_t kv_split_idx = m + next_sample;
                    while (next_sample < num_sample && sample_idx[next_sample] <= kv_split_idx) {
                        ++kv_split_idx;
                        ++next_sample;
                    }
                    process_split(kv_split_idx, 0, false);
                }
            }
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(weight_stage_idx));
            weight_stage_idx = (weight_stage_idx + 1) % kNumWeightStages;

            // Wait for the last split's appends, then read every row's count.
            for (uint32_t t = 0; t < kNumQHRTilesPerAIV; ++t)
                wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(kStreamCountEventBase + t));
            for (uint32_t s = 0; s < kStreamRows; ++s)
                stream_count[s] = ub_count[s * 8u];

            // The main launch always publishes this q-block's cell (zero when
            // nothing is sampled) so the rescan launch never reads
            // uninitialized flags. The rescan launch must not overwrite them.
            if constexpr (!kRescanMode)
                v14_clear_cell(ub_fail_cell);
            for (uint32_t ts = 0; ts < kNumQHRTilesPerAIV; ++ts) {
                const uint32_t qh_tile_idx = sub_id + 2 * ts;
                if (qh_tile_idx >= num_qh_tiles_in_block)
                    break;
                const uint32_t q_tile_base = (qh_tile_idx * MAD_M) / kNumHeads;
                for (uint32_t q_local = 0; q_local < kNumQTokensPerTile; ++q_local) {
                    const uint32_t q_in_block = q_tile_base + q_local;
                    if (q_in_block >= num_q_tokens_in_block)
                        break;
                    const uint32_t ks = seq_ks(q_in_block);
                    const uint32_t ke = seq_ke(q_in_block);
                    const uint32_t valid_len = ke > ks ? ke - ks : 0;
                    const uint32_t row = q_base + q_in_block;
                    const uint32_t slot = ts * kNumQTokensPerTile + q_local;
                    // Rows with no valid column still go through finalize so the
                    // output is fully defined. They use the "short row" index
                    // sentinel, which the host ignores when deciding whether
                    // the exact recovery pass is needed.
                    __ubuf__ bfloat16_t* cand_val = ub_cand_val + slot * kSlotRegionElems;
                    __ubuf__ uint16_t* cand_low = ub_cand_low + slot * kSlotRegionElems;
                    __ubuf__ uint16_t* cand_high = ub_cand_high + slot * kSlotRegionElems;
                    auto* high_hist = ub_high_hist + slot * qli_topk_v12::TOPK_HISTOGRAM_BINS;
                    auto* thresh = ub_thresh + slot * 16u;
                    auto* count_out = ub_count + slot * 8u;
                    if constexpr (kIncrementalHist) {
                        // Flush the incremental high-byte histogram over the
                        // tail appended since the last batch.
                        if (stream_count[slot] > count_out[1]) {
                            qli_topk_v12::topk_accumulate_high_histogram(
                                cand_val + count_out[1], stream_count[slot] - count_out[1],
                                high_hist, topk);
                            count_out[1] = stream_count[slot];
                        }
                    }
                    qli_topk_v12::stream_finalize_fused<StreamAlgo, kIncrementalHist>(
                        stream_count[slot], topk, valid_len, stream_seed[slot],
                        cand_val, cand_low, cand_high,
                        ub_out_val, ub_prep_idx, ub_final_idx,
                        ub_tmp_val,
                        ub_tmp_low,
                        ub_tmp_high, ub_eq_pos,
                        reinterpret_cast<__ubuf__ uint16_t*>(ub_prep_idx),
                        high_hist, ub_low_hist,
                        thresh, ub_temp_pos, ub_nan_count, count_out,
                        static_cast<int32_t>(ks), static_cast<uint16_t>(0xFF80),
                        // A row with fewer than topk valid columns keeps the
                        // "short row" sentinel INT_MAX-1 so the host ignores it;
                        // a row that has enough columns but under-produced keeps
                        // INT_MAX (shifted by ks inside topk_prepare_index).
                        (valid_len >= topk) ? static_cast<int32_t>(2147483647)
                                            : static_cast<int32_t>(2147483646));
                    // Same VF chain as finalize, so the stores are ordered ahead
                    // of the V->MTE3 event below. The exact (gate = -inf) path
                    // cannot under-produce, so the marker is only needed when
                    // sampling is active.
                    if (num_sample > 0u)
                        v14_mark_underproduced(ub_out_val, ub_final_idx, ub_fail_cell, slot,
                                               topk, valid_len);
                    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(kStreamStoreEvent));
                    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(kStreamStoreEvent));
                    if (output_values.ptr() != nullptr) {   // return_values=False
                    copy_ubuf_to_gm_align_v2(
                        output_values.index(row, 0).ptr(), ub_out_val, 0, 1,
                        topk * sizeof(bfloat16_t),
                        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                        topk * sizeof(bfloat16_t), topk * sizeof(bfloat16_t));
                    }
                    copy_ubuf_to_gm_align_v2(
                        output_indices.index(row, 0).ptr(), ub_final_idx, 0, 1,
                        topk * sizeof(int32_t),
                        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                        topk * sizeof(int32_t), topk * sizeof(int32_t));
                    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kStreamStoreEvent));
                    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kStreamStoreEvent));
                }
            }
            // One 32B MTE3 per AIV per q-block publishes the row flags into a
            // contiguous GM array (4 bytes per q-token). The per-row V->MTE3
            // sync above already drained the marker VFs; this only needs the
            // write itself plus a drain before the next q-block clears the cell.
            if constexpr (!kRescanMode) {
                copy_ubuf_to_gm_align_v2(
                    fail_flags + flag_idx * 64u + sub_id * 32u, ub_fail_cell, 0, 1, 32,
                    static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV), 32, 32);
                set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kStreamStoreEvent));
                wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kStreamStoreEvent));
            }
        }
    }
}

// Stage1 的完整 UB 占用。必须包含 ub_logits staging 与 ub_logits_head：
// 它们物理上位于 weights_end 与 seq 数组之间，漏算会让候选簇与之重叠
// （UB 驻留路径不用 staging 所以不暴露，GM 路径一用就 507015）。
template <uint32_t kNumHeads_, uint32_t kHeadDim_, uint32_t kMadM_, uint32_t kNumAccumStages_,
          uint32_t kNumLogitsStages_>
__aicore__ constexpr uintptr_t v14_stage1_ub_end_full() {
    constexpr uint32_t MAD_N = 512;
    constexpr uint32_t MAD_M_PADDED = aligned(kMadM_, FRAC_MN);
    constexpr uint32_t kNumQTokensPerBlock = 8 * kMadM_ / kNumHeads_;
    constexpr uint32_t kNumQTokensPerTile = kMadM_ / kNumHeads_;
    constexpr uintptr_t accum_end = kNumAccumStages_ * MAD_M_PADDED * MAD_N * sizeof(bfloat16_t);
    constexpr uintptr_t weights_end = accum_end + 2 * kNumQTokensPerBlock * kNumHeads_ * sizeof(bfloat16_t);
    constexpr uintptr_t logits_end =
        weights_end + kNumQTokensPerTile * MAD_N * sizeof(bfloat16_t) * kNumLogitsStages_;
    constexpr uintptr_t head_end =
        logits_end + 256u;   // ub_logits_head: 1 行 = vf_len(256) 字节
    return head_end + 2 * aligned(kNumQTokensPerBlock, 8u) * sizeof(uint32_t);
}

template <
    bool kIsFP4,
    uint32_t kNumHeads, uint32_t kHeadDim,
    uint32_t kSplitKV, uint32_t kMadM, uint32_t kNumCDStages,
    uint32_t kNumQStages, uint32_t kNumKVStages, uint32_t kNumAccumStages,
    uint32_t kNumLogitsStages,
    uint32_t kNumCores,
    uint32_t kTopkTier,
    uint32_t kS2Max,              // 上游给定的 S2 上界（决定行跨度）
    bool kAbortWhenNanFound,
    bool kSortedIndex,
    bool kRescanMode
>
__global__ __mix__(1, 2) void mqa_logits_topk_v14_impl(
    uint32_t num_q_tokens, uint32_t num_kv_tokens,
    gm_ptr<uint8_t, Major::K> q, gm_ptr<uint8_t, Major::K> kv,
    __gm__ int16_t* sf_q, __gm__ int16_t* sf_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    gm_ptr<bfloat16_t, Major::K> output_values,
    gm_ptr<int32_t, Major::K> output_indices,
    __gm__ uint8_t* fail_flags,
    __gm__ uint32_t* cu_seq_len_k_start, __gm__ uint32_t* cu_seq_len_k_end,
    uint32_t logits_stride, uint32_t output_values_stride, uint32_t output_indices_stride,
    uint32_t topk
) {
    asc_init();
    static_assert(kTopkTier <= 512, "V14 sampling-gate topk supports topk <= 512");
    static_assert(!kSortedIndex, "V14 does not support sorted_index");
    static_assert(!kAbortWhenNanFound, "V14 does not support abort_when_nan_found");
    (void)logits_stride;
    (void)output_values_stride;
    (void)output_indices_stride;
    constexpr uint32_t kNumQTokensPerBlock = 8 * kMadM / kNumHeads;
    // topk 512 + 1024 filtered slack minimum (same as V12/V13).
    // 2048 was tested and does not fit the UB budget (static assert fires at
    // JIT time), so keep 1888.
    constexpr uint32_t kStreamCap = 1888u;
    constexpr uintptr_t kStreamBase = aligned(
        v14_stage1_ub_end_full<kNumHeads, kHeadDim, kMadM, kNumAccumStages, kNumLogitsStages>(),
        32u);

    const auto make_scheduler = [&](uint32_t core_id) __aicore__ {
        return MQALogitsScheduler<kNumQTokensPerBlock, kSplitKV, kNumCores>(
            core_id, num_q_tokens, num_kv_tokens,
            cu_seq_len_k_start, cu_seq_len_k_end, kNumHeads);
    };

    mqa_logits_core_stream_v14_impl<
        kIsFP4, kNumHeads, kHeadDim, kSplitKV, kMadM,
        kNumCDStages, kNumQStages, kNumKVStages, kNumAccumStages,
        kNumLogitsStages, 0u, false,
        kStreamBase, kStreamCap, kRescanMode,
        decltype(make_scheduler)>(
        q, kv, sf_q, sf_kv, weights, logits, output_values, output_indices, fail_flags, topk,
        make_scheduler);
}

// Decode-only scheduler for the fused paged top-k. One request (one query
// token) is one q-block, assigned to cores round-robin. This differs from
// PagedMQALogitsScheduler, which splits one row's KV range across cores for
// the logits kernel: V14's streaming top-k keeps a row's whole candidate
// buffer on one AIV, so a row must be scanned entirely by its owner core.
template <uint32_t kNumQTokensPerBlock, uint32_t kSplitKV, uint32_t kPageSize,
          uint32_t kNumHeads, uint32_t kNumCores, bool kRescanMode>
struct PagedTopkScheduler {
    uint32_t current_q_block_idx;
    uint32_t num_q_tokens;
    __gm__ uint32_t* context_lens;
    __gm__ uint32_t* block_table;
    uint32_t block_table_row_stride;
    uint64_t kv_page_stride_bytes;
    __gm__ uint8_t* fail_flags;
    uint32_t group_tokens;
    uint32_t current_q_token = 0;
    uint32_t current_context_len = 0;
    uint32_t current_group = 1;

    __aicore__ PagedTopkScheduler(
        uint32_t core_id, uint32_t num_q_tokens,
        __gm__ uint32_t* context_lens, __gm__ uint32_t* block_table,
        uint32_t block_table_row_stride, uint64_t kv_page_stride_bytes,
        __gm__ uint8_t* fail_flags, uint32_t group_tokens
    ):
        current_q_block_idx(core_id),
        num_q_tokens(num_q_tokens),
        context_lens(context_lens),
        block_table(block_table),
        block_table_row_stride(block_table_row_stride),
        kv_page_stride_bytes(kv_page_stride_bytes),
        fail_flags(fail_flags),
        group_tokens(group_tokens) {
        // Cores must start on distinct 16-token q-blocks; core_id alone only
        // partitions correctly when group_tokens == 1.
        current_q_block_idx = core_id * group_tokens;
    }

    __aicore__ bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_token_base,
                                 uint32_t& num_kv_splits) {
        // Rescan skips unflagged tokens here rather than in the AIC/AIV loops:
        // the SF prefetch scheduler consumes this same sequence, so skipping
        // inside next_q_block keeps the L1 SF lookahead aligned with the first
        // token that is actually processed.
        while (current_q_block_idx < num_q_tokens) {
            const uint32_t q = current_q_block_idx;
            current_q_block_idx += kNumCores * group_tokens;
            if constexpr (kRescanMode) {
                if (!v14_block_flagged(fail_flags, q))
                    continue;
            }
            q_block_idx = q;
            current_q_token = q;
            // group_tokens > 1 is only valid when the grouped tokens share the
            // same block-table row and context length (the shared-KV contract).
            current_context_len = context_lens[q];
            current_group = min(group_tokens, num_q_tokens - q);
            kv_token_base = 0;
            num_kv_splits = ceil_div(current_context_len, kSplitKV);
            return true;
        }
        return false;
    }

    __aicore__ uint32_t get_q_base(uint32_t q_block_idx) const {
        return q_block_idx;
    }
    __aicore__ uint32_t get_num_q_tokens_in_block(uint32_t) const {
        return current_group;
    }
    __aicore__ bool has_multiple_q_blocks() const {
        return false;
    }
    __aicore__ uint32_t get_q_sf_stride() const {
        return num_q_tokens * kNumHeads;
    }
    __aicore__ uint32_t get_kv_token_offset(uint32_t kv_token_base, uint32_t split_idx) const {
        return kv_token_base + split_idx * kSplitKV;
    }
    __aicore__ uint32_t get_num_kv_block_tokens(uint32_t kv_token_base, uint32_t split_idx) const {
        const uint32_t offset = get_kv_token_offset(kv_token_base, split_idx);
        return offset < current_context_len ? min(kSplitKV, current_context_len - offset) : 0u;
    }
    __aicore__ uint32_t get_physical_page(uint32_t kv_token_base, uint32_t split_idx,
                                          uint32_t compact_page) const {
        const uint32_t logical_page_idx =
            get_kv_token_offset(kv_token_base, split_idx) / kPageSize + compact_page;
        return block_table[static_cast<uint64_t>(current_q_token) * block_table_row_stride +
                           logical_page_idx];
    }
    __aicore__ uint32_t get_physical_page_batch(uint32_t kv_token_base, uint32_t split_idx,
                                                uint32_t compact_page, uint32_t num_pages,
                                                uint32_t& first_page, uint32_t& page_gap) const {
        const uint32_t num_batch = min(2u, num_pages - compact_page);
        const uint32_t page0 = get_physical_page(kv_token_base, split_idx, compact_page);
        const uint32_t page1 = num_batch == 2
            ? get_physical_page(kv_token_base, split_idx, compact_page + 1) : page0;
        first_page = min(page0, page1);
        page_gap = page0 > page1 ? page0 - page1 : page1 - page0;
        return num_batch;
    }
    __aicore__ uint64_t get_kv_page_offset_bytes(uint32_t physical_page) const {
        return physical_page * kv_page_stride_bytes;
    }
};

// V20-paged: the same sampling-gate streaming top-k as
// mqa_logits_topk_v14_impl, but the right matrix (index K) is read from the
// DSV4.1 packed index cache instead of a dense [num_kv, D] tensor:
//
//   page p, row r data  : fused_kv + p * kv_page_stride_bytes + r * (D/2)
//   page p, row r scale : sf_kv    + p * kv_page_stride_bytes + r * sf_bytes
//   logical KV index    : p * kPageSize + r
//
// context_lens / block_table / request_indices / schedule are exactly the
// tensors produced by DSV4.1's prepare_mqalogits_prep +
// get_paged_mqa_logits_metadata. Decode only: one block-table row per query
// token (the model's _dense_mqalogits_indices is guarded by num_prefills == 0).
template <
    bool kIsFP4,
    uint32_t kNumHeads, uint32_t kHeadDim,
    uint32_t kPageSize,
    uint32_t kSplitKV, uint32_t kMadM, uint32_t kNumCDStages,
    uint32_t kNumQStages, uint32_t kNumKVStages, uint32_t kNumAccumStages,
    uint32_t kNumLogitsStages,
    uint32_t kNumCores,
    uint32_t kTopkTier,
    uint32_t kS2Max,
    bool kAbortWhenNanFound,
    bool kSortedIndex,
    bool kRescanMode
>
__global__ __mix__(1, 2) void mqa_logits_topk_v20_paged_impl(
    uint32_t num_q_tokens,
    uint32_t block_table_row_stride, uint64_t kv_page_stride_bytes,
    gm_ptr<uint8_t, Major::K> q, gm_ptr<uint8_t, Major::K> kv,
    __gm__ int16_t* sf_q, __gm__ int16_t* sf_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    gm_ptr<bfloat16_t, Major::K> output_values,
    gm_ptr<int32_t, Major::K> output_indices,
    __gm__ uint8_t* fail_flags,
    __gm__ uint32_t* context_lens,
    __gm__ uint32_t* block_table,
    uint32_t group_tokens,
    uint32_t topk
) {
    asc_init();
    static_assert(kIsFP4, "DSV4.1 index cache is packed MXFP4");
    static_assert(kPageSize == 64 || kPageSize == 128, "V20 paged supports page size 64/128");
    static_assert(kSplitKV % kPageSize == 0, "SPLIT_KV must contain complete pages");
    static_assert(kSplitKV / kPageSize <= 8, "page reorder supports at most 8 pages per split");
    static_assert(kTopkTier <= 512, "V20 sampling-gate topk supports topk <= 512");
    static_assert(!kSortedIndex, "V20 does not support sorted_index");
    static_assert(!kAbortWhenNanFound, "V20 does not support abort_when_nan_found");
    (void)kNumCores;
    (void)kS2Max;

    constexpr uint32_t kNumQTokensPerBlock = 8 * kMadM / kNumHeads;
    constexpr uint32_t kStreamCap = 1888u;
    // The core places ub_sf_kv right after ub_seq_end. kStreamBase must start
    // after that buffer; otherwise the AIV SF staging
    // (kSplitKV * kSFPairs * kNumSFUBStages int16 entries) would overlap the
    // streaming candidate region. This is why the dense entry can use
    // v14_stage1_ub_end_full() directly while the paged entry cannot.
    constexpr uint32_t kSFPairs = kHeadDim / MX_SF_DIVISOR;
    constexpr uint32_t kNumSFUBStages = kNumKVStages / 2;
    constexpr uintptr_t kSFUBBytes = static_cast<uintptr_t>(kSplitKV) * kSFPairs *
                                     sizeof(int16_t) * kNumSFUBStages;
    constexpr uintptr_t kStreamBase = aligned(
        v14_stage1_ub_end_full<kNumHeads, kHeadDim, kMadM, kNumAccumStages, kNumLogitsStages>() +
            kSFUBBytes,
        32u);
    static_assert((kStreamBase % 32u) == 0u, "stream workspace must keep 32B alignment");
    static_assert(kSFUBBytes > 0u, "paged SF staging must reserve UB");

    const auto make_scheduler = [&](uint32_t core_id) __aicore__ {
        return PagedTopkScheduler<kNumQTokensPerBlock, kSplitKV, kPageSize, kNumHeads, kNumCores, kRescanMode>(
            core_id, num_q_tokens, context_lens, block_table,
            block_table_row_stride, kv_page_stride_bytes, fail_flags, group_tokens);
    };

    mqa_logits_core_stream_v14_impl<
        kIsFP4, kNumHeads, kHeadDim, kSplitKV, kMadM,
        kNumCDStages, kNumQStages, kNumKVStages, kNumAccumStages,
        kNumLogitsStages, kPageSize, false,
        kStreamBase, kStreamCap, kRescanMode,
        decltype(make_scheduler)>(
        q, kv, sf_q, sf_kv, weights, logits, output_values, output_indices, fail_flags, topk,
        make_scheduler);
}

} // namespace deep_gemm
