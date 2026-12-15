#pragma once

// QuantLightningIndexerV12: sampling-gate top-k (V11_2 + prefix-sample gate).
// ---------------------------------------------------------------------------
// AIV 分支改动（相对 V11_2）：
//   1. 前 kV12Window 个有效列仍走 V4 式行缓冲（reduce 直写，无 append），
//      这一窗口同时充当 gate 的样本（零额外 QK 成本）。
//   2. 窗口满时不再取窗口内的 top-k，而是按整行目标数估计一个更紧的 gate：
//        gate_rank = ceil(kV12Target * window * 17 / (16 * valid_len))
//        gate_rank = min(gate_rank, topk)        // 短行退化为 V11 行为
//      用 gate_rank 跑一次 radix select，得到的阈值就是 gate。
//   3. 之后每个 split 只 append > gate 的值；survivors ≈ kV12Target*17/16
//      < kStreamCap，mid-loop rebuild 基本消失。
//   4. 块尾 stream_finalize 内部重建一次直方图并选出真正 top-k（“最后做一次
//      直方图”），所以 gate 偏松/偏紧只影响候选数量，不影响最终选择质量。
//   5. 有效列不足窗口的行不进流式，块尾直接 select -> stream_finalize（V4 行为）。
// 全部 topk 相关逻辑拷贝自 V11 的 TopkV12.hpp / StreamV12.hpp，
// 不与 V11/V10 文件发生任何 include/符号耦合。
//
// 与 CUDA persistent_epoch 的差异：CUDA 用整行均匀抽样（sample_tiles*256），
// 这里用前 kV12Window 列这个连续前缀做样本。好处是不增加任何 QK/搬运；
// 代价是样本有偏，靠 kV12Target=2*topk 和 17/16 余量兜底。

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/common.hpp>
#include <deep_gemm/mqa_logits.hpp>
#include <deep_gemm/QuantLightningIndexerTopkV12.hpp>
#include <deep_gemm/QuantLightningIndexerStreamV12.hpp>
#include <deep_gemm/scheduler/mqa_logits.hpp>

namespace deep_gemm {

// ---- V12 file-local VF helpers (no shared state) ---------------------------

// Contiguous u16 copy in 128-lane rounds; asc_update_mask_b16 consumes the
// remaining count by 128 per call (same pattern as stream_compact_inplace).
__simd_vf__ inline void v12_copy_u16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src,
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

// Copy the 2-byte radix threshold bits from the select workspace into a
// per-slot threshold cell (V10_2 layout, 32B per slot).
__simd_vf__ inline void v12_copy_threshold(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src) {
    vector_uint16_t thresh_bits;
    asc_loadalign(thresh_bits, src);
    asc_storealign(dst, thresh_bits, asc_create_mask_b16(PAT_VL1));
}

// Raw-seed a row that never filled the warm window: candidates = the row
// buffer itself, index = position. Rows shorter than top-k then go through
// stream_finalize unchanged, exactly like V10_2's un-warmed short rows.
__simd_vf__ inline void v12_seed_positions(__ubuf__ uint16_t* cand_low,
                                            __ubuf__ uint16_t* cand_high,
                                            uint32_t count) {
    constexpr uint32_t kValuesPerReg = 128;
    uint32_t remaining = count;
    vector_bool mask_all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t zero;
    asc_duplicate_scalar(zero, uint16_t(0), mask_all);
    for (uint32_t off = 0; off < count; off += kValuesPerReg) {
        vector_bool active = asc_update_mask_b16(remaining);
        vector_int16_t pos;
        asc_arange(pos, static_cast<int16_t>(off));
        asc_storealign(cand_low + off, reinterpret_cast<vector_uint16_t&>(pos), active);
        asc_storealign(cand_high + off, zero, active);
    }
}

// V12: sampling-gate streaming top-k. The AIC side is byte-identical to V1/V4;
// the AIV side
// no longer stores logits to GM and re-reads them. Each KV split's 512-column
// reduce result is filtered directly into a per-row candidate buffer.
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
    typename MakeScheduler
>
__aicore__ inline void mqa_logits_core_stream_v12_impl(
    gm_ptr<uint8_t, Major::K> q,
    gm_ptr<uint8_t, Major::K> kv,
    __gm__ int16_t* sf_q,
    __gm__ int16_t* sf_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    gm_ptr<bfloat16_t, Major::K> output_values,
    gm_ptr<int32_t, Major::K> output_indices,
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

    // ---- sampling-gate top-k workspace (per AIV) ----------------------------
    // V12: phase 0 buffers each row's first kV12Window valid columns in a
    // V4-style row buffer that ALIASES the front of the row's own candidate
    // region (values only, index = position). That window doubles as the gate
    // sample. When it fills, one radix select at gate_rank (not topk) yields
    // the gate threshold and a small candidate set; the rest of the row
    // streams through filtered appends. Rows whose valid_len never reaches the
    // window finish straight from the select (V4 behaviour) and never enter
    // the streaming machinery.
    constexpr uint32_t kStreamRows = kNumQHRTilesPerAIV * kNumQTokensPerTile;   // 8
    constexpr uint32_t kStreamMaxTopk = 512;
    // Global candidate target for the gate: 2x topk, matching the CUDA
    // persistent_epoch gate's margin. Expected survivors after the whole row
    // are kV12Target*17/16 = 1088 < kStreamCap, so mid-loop rebuilds vanish.
    constexpr uint32_t kV12Target = 1024u;
    // Knob experiment 2026-11-12: window 4096->5120, cap 1536->1888 (UB slack
    // 9.9KB after the raise; region 3*1888*2 = 11328B >= (5120+512)*2).
    constexpr uint32_t kV12Window = 5120u;
    static_assert(kStreamCap >= kStreamMaxTopk + 1024u, "stream cap too small");
    static_assert((kStreamCap % 16u) == 0u, "stream cap must keep 32B alignment");
    // Per-slot region = [cand_val | cand_low | cand_high], each part cap*2B.
    // The phase-0 row buffer aliases the region front; a boundary split may
    // spill (kV12Window + kSplitKV) elements, so the region must cover it.
    constexpr uintptr_t kSlotRegionBytes = 3u * kStreamCap * sizeof(uint16_t);
    static_assert((kV12Window + kSplitKV) * sizeof(bfloat16_t) <= kSlotRegionBytes,
                  "V12 row window must fit one slot region");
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
    // Phase-0 select workspace: candidate output (value + raw low/high index),
    // radix histograms and the threshold. The temporary-position slot is NOT
    // re-allocated: the select and the streaming collect are mutually
    // exclusive (a row in transition has not entered the streaming phase yet,
    // and the block-tail finalize runs after all appends), so the select
    // reuses kStreamTempPos. Saves 1KB, which the 4th logits staging stage
    // (see attention.hpp) consumes.
    constexpr uintptr_t kSelVal = kStreamEnd;
    constexpr uintptr_t kSelLow = kSelVal + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kSelHigh = kSelLow + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kSelLowHist =
        kSelHigh + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kSelHighHist =
        kSelLowHist + qli_topk_v12::TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    constexpr uintptr_t kSelThresh =
        kSelHighHist + qli_topk_v12::TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    constexpr uintptr_t kV12End = kSelThresh + 32u;
    static_assert(kV12End <= qli_topk_v12::TOPK_UB_LIMIT_BYTES, "V12 stream UB overflow");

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
            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
                const uint32_t kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx);
                const uint32_t actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx);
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
                const uint32_t owner_offset = num_qh_tiles_in_block & kv_split_idx & 1;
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
            }
            asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID1);
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(kQEventBase + q_stage_idx));
            q_stage_idx = (q_stage_idx + 1) % kNumQStages;
        }
    } else {
        static_assert(!kIsPaged, "V12 sampling-gate topk supports non-paged KV only");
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

        uint32_t logits_stage_idx = 0;
        uint32_t weight_stage_idx = 0;
        uint32_t kv_stage_idx = 0;
        uint32_t stream_count[kStreamRows] = {};
        // First 8 bytes of each row's valid logits; seeds the reference page
        // permutation used only to break ties at the top-k threshold.
        // V12 is relaxed-tie only; the seed stays zero and is passed on for
        // stream_rebuild signature compatibility.
        uint64_t stream_seed[kStreamRows] = {};
        // False while the row still buffers raw values in its V4-style row
        // buffer (phase 0); true once the warmup select has handed the
        // candidates over to the streaming machinery (phase 1).
        bool stream_started[kStreamRows] = {};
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
                const uint32_t kv_split_idx = sf_split_idx++;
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
                stream_seed[s] = 0;
                stream_started[s] = false;
                ub_count[s * 8u] = 0;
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
            // V12 gate transition: one radix select over the row buffer (count
            // valid values) at rank gate_rank instead of topk. gate_rank is the
            // expected number of this window's values above the row's global
            // kV12Target-th largest value, so the resulting threshold is a
            // tighter gate than the window's own top-k. The 17/16 factor is
            // the same over-allocation the CUDA sampling gate uses. Short rows
            // (valid_len <= ~2*window) clamp to topk and behave like V11.
            const auto v12_transition = [&](uint32_t slot, uint32_t count, uint32_t valid_len) __aicore__ -> uint32_t {
                __ubuf__ bfloat16_t* rowbuf = reinterpret_cast<__ubuf__ bfloat16_t*>(
                    kStreamSlots + slot * kSlotRegionBytes);
                __ubuf__ bfloat16_t* sel_val = reinterpret_cast<__ubuf__ bfloat16_t*>(kSelVal);
                __ubuf__ uint16_t* sel_low = reinterpret_cast<__ubuf__ uint16_t*>(kSelLow);
                __ubuf__ uint16_t* sel_high = reinterpret_cast<__ubuf__ uint16_t*>(kSelHigh);
                // Reuses the streaming temp-position slot (see layout note:
                // select and streaming collect are mutually exclusive).
                __ubuf__ uint16_t* sel_temp_pos = ub_temp_pos;
                __ubuf__ uint16_t* sel_low_hist = reinterpret_cast<__ubuf__ uint16_t*>(kSelLowHist);
                __ubuf__ uint16_t* sel_high_hist = reinterpret_cast<__ubuf__ uint16_t*>(kSelHighHist);
                __ubuf__ uint16_t* sel_thresh = reinterpret_cast<__ubuf__ uint16_t*>(kSelThresh);
                // ceil(kV12Target * count * 17 / (16 * valid_len)); valid_len > 0
                // here because the caller only enters the streaming phase for
                // rows with at least kV12Window valid columns.
                uint32_t gate_rank = static_cast<uint32_t>(
                    (static_cast<uint64_t>(kV12Target) * count * 17u
                     + 16ull * valid_len - 1ull) / (16ull * valid_len));
                if (gate_rank == 0u)
                    gate_rank = 1u;
                // sel_* buffers hold topk entries; longer rows get the tighter
                // gate, short rows fall back to V11's top-k handoff.
                if (gate_rank > topk)
                    gate_rank = topk;
                // stream_append_filtered's pass-3 uses aligned loads/stores at
                // cand_* + count, so the candidate count must stay 32B (16
                // elements) aligned. V11 always had count = topk = 512; the
                // gate makes it arbitrary, so round it up here.
                gate_rank = aligned(gate_rank, 16u);
                ub_nan_count[0] = 0;
                // One full-count histogram pass: build_high rounds internally,
                // so no page splitting is needed (run_ub splits only because its
                // warmup pages double as the page-id bookkeeping).
                qli_topk_v12::topk_build_high_histogram(
                    rowbuf, count, sel_high_hist, true, gate_rank, ub_nan_count);
                qli_topk_v12::topk_select_candidates<StreamAlgo, true, true, kV12Window, true>(
                    rowbuf, nullptr, nullptr, count,
                    sel_val, sel_low, sel_high, sel_temp_pos,
                    sel_low_hist, sel_high_hist, sel_thresh, gate_rank, ub_nan_count);
                __ubuf__ bfloat16_t* cand_val = ub_cand_val + slot * kSlotRegionElems;
                __ubuf__ uint16_t* cand_low = ub_cand_low + slot * kSlotRegionElems;
                __ubuf__ uint16_t* cand_high = ub_cand_high + slot * kSlotRegionElems;
                v12_copy_u16(reinterpret_cast<__ubuf__ uint16_t*>(cand_val),
                             reinterpret_cast<__ubuf__ uint16_t*>(sel_val), gate_rank);
                v12_copy_u16(cand_low, sel_low, gate_rank);
                v12_copy_u16(cand_high, sel_high, gate_rank);
                v12_copy_u16(ub_high_hist + slot * qli_topk_v12::TOPK_HISTOGRAM_BINS,
                             sel_high_hist, qli_topk_v12::TOPK_HISTOGRAM_BINS);
                v12_copy_threshold(ub_thresh + slot * 16u, sel_thresh);
                ub_count[slot * 8u] = gate_rank;
                stream_count[slot] = gate_rank;
                stream_started[slot] = true;
                return gate_rank;
            };

            // Rows that never filled the window: hand their raw buffered
            // values straight to the streaming finalize (index = position).
            const auto v12_seed_raw = [&](uint32_t slot, uint32_t count) __aicore__ {
                __ubuf__ bfloat16_t* rowbuf = reinterpret_cast<__ubuf__ bfloat16_t*>(
                    kStreamSlots + slot * kSlotRegionBytes);
                __ubuf__ bfloat16_t* cand_val = ub_cand_val + slot * kSlotRegionElems;
                __ubuf__ uint16_t* cand_low = ub_cand_low + slot * kSlotRegionElems;
                __ubuf__ uint16_t* cand_high = ub_cand_high + slot * kSlotRegionElems;
                v12_copy_u16(reinterpret_cast<__ubuf__ uint16_t*>(cand_val),
                             reinterpret_cast<__ubuf__ uint16_t*>(rowbuf), count);
                v12_seed_positions(cand_low, cand_high, count);
                stream_count[slot] = count;
            };

            // Feed one row's slice of the current KV split. Phase 0 rows keep
            // buffering raw values in the row buffer (the reduce wrote them
            // there directly); the split that overflows the window runs the
            // warmup select and switches the row to the streaming phase.
            // Phase 1 rows filter-append exactly like V10_2.
            const auto v12_row_step = [&](uint32_t slot, uint32_t q_in_block, uint32_t count,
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
                if (!stream_started[slot]) {
                    // Phase 0: the reduce wrote this split's logits straight
                    // into the row buffer; nothing to do until the window
                    // overflows. At the overflow split one warmup select hands
                    // the top-k, threshold and histogram over to the
                    // streaming state, then the overflow slice itself (still
                    // parked in the region tail) is appended like any split.
                    if (end - ks < kV12Window)
                        return;
                    const uint32_t gate_rank = v12_transition(slot, kV12Window, row_valid_len);
                    const uint32_t over = static_cast<uint32_t>(end - ks) - kV12Window;
                    if (over > 0) {
                        __ubuf__ bfloat16_t* over_src = reinterpret_cast<__ubuf__ bfloat16_t*>(
                            kStreamSlots + slot * kSlotRegionBytes) + kV12Window;
                        qli_topk_v12::stream_append_filtered<true>(
                            over_src, over, cand_val, cand_low, cand_high,
                            gate_rank, kV12Window, thresh, count_out, ub_ar_scratch);
                    }
                    return;
                }
                // Phase 1: identical to V10_2. +16 covers the 32B tail
                // padding of the filtered append.
                if (count + n + 16u > kStreamCap) {
                    qli_topk_v12::stream_rebuild<StreamAlgo, false>(
                        cand_val, cand_low, cand_high, count, topk,
                        row_valid_len, stream_seed[slot],
                        ub_tmp_val,
                        ub_tmp_low,
                        ub_tmp_high, ub_eq_pos,
                        reinterpret_cast<__ubuf__ uint16_t*>(ub_prep_idx),
                        high_hist, ub_low_hist, thresh, ub_temp_pos, ub_nan_count, count_out);
                    count = topk;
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
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(weight_stage_idx));
            copy_gm_to_ub(ub_weights[weight_stage_idx].ptr(), weights.index(q_base, 0).ptr(), num_q_tokens_in_block,
                          kNumHeads, weights.stride_outer * sizeof(bfloat16_t),
                          asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(weight_stage_idx));
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(weight_stage_idx));
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++kv_split_idx) {
                if constexpr (kIsPaged)
                    prefetch_sf_kv(kv_stage_idx);
                const uint32_t kv_idx = scheduler.get_kv_token_offset(kv_token_base, kv_split_idx);
                const uint32_t actual_kv = scheduler.get_num_kv_block_tokens(kv_token_base, kv_split_idx);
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
                const uint32_t owner_offset = num_qh_tiles_in_block & kv_split_idx & 1;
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
                        // Phase-0 rows reduce straight into their row buffer
                        // (V4-style, index = position); phase-1 and inactive
                        // rows go to the staging slot the append consumes.
                        // Pairing is only legal when both rows target staging.
                        const auto row_use_rowbuf = [&](uint32_t slot, uint32_t q_in_block,
                                                        uint32_t* begin_out) __aicore__ -> bool {
                            if (stream_started[slot])
                                return false;
                            const uint32_t ks2 = seq_ks(q_in_block);
                            const uint32_t ke2 = seq_ke(q_in_block);
                            const uint32_t b2 = kv_idx > ks2 ? kv_idx : ks2;
                            const uint32_t e2 = min(kv_idx + actual_kv, ke2);
                            if (b2 >= e2)
                                return false;
                            *begin_out = b2 - ks2;
                            return true;
                        };
                        for (uint32_t q_local = 0; q_local < kNumQTokensPerTile;) {
                            const uint32_t q_idx = q_tile_base + q_local;
                            if (q_idx >= num_q_tokens_in_block)
                                break;
                            constexpr uint32_t kElemsPerReg = asc_get_vf_len() / sizeof(bfloat16_t);
                            const uint32_t groups = issued_n / kElemsPerReg;
                            uint32_t w0 = 0;
                            const bool rb0 = row_use_rowbuf(slot0 + q_local, q_idx, &w0);
                            const bool pair_candidate =
                                q_local + 1 < kNumQTokensPerTile && q_idx + 1 < num_q_tokens_in_block;
                            uint32_t w1 = 0;
                            const bool rb1 = pair_candidate
                                ? row_use_rowbuf(slot0 + q_local + 1u, q_idx + 1u, &w1)
                                : false;
                            if (pair_candidate && !rb0 && !rb1) {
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
                                    default: ascendc_assert(false, "Unsupported issued_n in V12 reduce");
                                }
                                q_local += 2;
                                continue;
                            }
                            auto* row_line = rb0
                                ? reinterpret_cast<__ubuf__ bfloat16_t*>(
                                      kStreamSlots + (slot0 + q_local) * kSlotRegionBytes) + w0
                                : ub_logits_stage.ptr() + q_local * kSplitKV;
                            switch (groups) {
                                case 1: vf_mqa_logits_reduce<kPageSize, kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                case 2: vf_mqa_logits_reduce<kPageSize, 2 * kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                case 3: vf_mqa_logits_reduce<kPageSize, 3 * kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                case 4: vf_mqa_logits_reduce<kPageSize, 4 * kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                default: ascendc_assert(false, "Unsupported issued_n in V12 reduce");
                            }
                            q_local += 1;
                        }
                        // Release accum on PIPE_V: V-pipe order guarantees it runs after the reduce.
                        set_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                        // Counts written by this tile's appends in the previous split.
                        wait_flag(PIPE_V, PIPE_S, count_event);
                        const uint32_t c0 = ub_count[slot0 * 8u];
                        const uint32_t c1 = ub_count[(slot0 + 1u) * 8u];
                        v12_row_step(slot0, q_tile_base, c0, ub_logits_stage.ptr(), 0, kv_idx,
                                     actual_kv, count_event);
                        if (q_tile_base + 1 < num_q_tokens_in_block)
                            v12_row_step(slot0 + 1, q_tile_base + 1, c1, ub_logits_stage.ptr(), 1,
                                         kv_idx, actual_kv, count_event);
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
            }
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(weight_stage_idx));
            weight_stage_idx = (weight_stage_idx + 1) % kNumWeightStages;

            // Wait for the last split's appends, then read every row's count.
            for (uint32_t t = 0; t < kNumQHRTilesPerAIV; ++t)
                wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(kStreamCountEventBase + t));
            for (uint32_t s = 0; s < kStreamRows; ++s)
                stream_count[s] = ub_count[s * 8u];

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
                    if (valid_len == 0)
                        continue;
                    const uint32_t row = q_base + q_in_block;
                    const uint32_t slot = ts * kNumQTokensPerTile + q_local;
                    __ubuf__ bfloat16_t* cand_val = ub_cand_val + slot * kSlotRegionElems;
                    __ubuf__ uint16_t* cand_low = ub_cand_low + slot * kSlotRegionElems;
                    __ubuf__ uint16_t* cand_high = ub_cand_high + slot * kSlotRegionElems;
                    auto* high_hist = ub_high_hist + slot * qli_topk_v12::TOPK_HISTOGRAM_BINS;
                    auto* thresh = ub_thresh + slot * 16u;
                    auto* count_out = ub_count + slot * 8u;
                    if (!stream_started[slot]) {
                        // Rows that never overflowed the warm window finish
                        // straight from the row buffer: a final select (or a
                        // raw seed when shorter than top-k) feeds the very
                        // same stream_finalize every other row takes.
                        if (valid_len <= topk)
                            v12_seed_raw(slot, valid_len);
                        else
                            (void)v12_transition(slot, valid_len, valid_len);
                    }
                    qli_topk_v12::stream_finalize<StreamAlgo>(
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
                        static_cast<int32_t>(2147483647));
                    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(kStreamStoreEvent));
                    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(kStreamStoreEvent));
                    copy_ubuf_to_gm_align_v2(
                        output_values.index(row, 0).ptr(), ub_out_val, 0, 1,
                        topk * sizeof(bfloat16_t),
                        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                        topk * sizeof(bfloat16_t), topk * sizeof(bfloat16_t));
                    copy_ubuf_to_gm_align_v2(
                        output_indices.index(row, 0).ptr(), ub_final_idx, 0, 1,
                        topk * sizeof(int32_t),
                        static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                        topk * sizeof(int32_t), topk * sizeof(int32_t));
                    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kStreamStoreEvent));
                    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kStreamStoreEvent));
                }
            }
        }
    }
}

// Stage1 的完整 UB 占用。必须包含 ub_logits staging 与 ub_logits_head：
// 它们物理上位于 weights_end 与 seq 数组之间，漏算会让候选簇与之重叠
// （UB 驻留路径不用 staging 所以不暴露，GM 路径一用就 507015）。
template <uint32_t kNumHeads_, uint32_t kHeadDim_, uint32_t kMadM_, uint32_t kNumAccumStages_,
          uint32_t kNumLogitsStages_>
__aicore__ constexpr uintptr_t v12_stage1_ub_end_full() {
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
    bool kSortedIndex
>
__global__ __mix__(1, 2) void mqa_logits_topk_v12_impl(
    uint32_t num_q_tokens, uint32_t num_kv_tokens,
    gm_ptr<uint8_t, Major::K> q, gm_ptr<uint8_t, Major::K> kv,
    __gm__ int16_t* sf_q, __gm__ int16_t* sf_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    gm_ptr<bfloat16_t, Major::K> output_values,
    gm_ptr<int32_t, Major::K> output_indices,
    __gm__ uint32_t* cu_seq_len_k_start, __gm__ uint32_t* cu_seq_len_k_end,
    uint32_t logits_stride, uint32_t output_values_stride, uint32_t output_indices_stride,
    uint32_t topk
) {
    asc_init();
    static_assert(kTopkTier <= 512, "V12 sampling-gate topk supports topk <= 512");
    static_assert(!kSortedIndex, "V12 does not support sorted_index");
    static_assert(!kAbortWhenNanFound, "V12 does not support abort_when_nan_found");
    (void)logits_stride;
    (void)output_values_stride;
    (void)output_indices_stride;
    (void)logits;
    constexpr uint32_t kNumQTokensPerBlock = 8 * kMadM / kNumHeads;
    // topk 512 + 1024 filtered slack minimum; raised 1536->1888 together with
    // the 5120 window (knob experiment) — region must cover window + spill.
    constexpr uint32_t kStreamCap = 1888u;
    constexpr uintptr_t kStreamBase = aligned(
        v12_stage1_ub_end_full<kNumHeads, kHeadDim, kMadM, kNumAccumStages, kNumLogitsStages>(),
        32u);

    const auto make_scheduler = [&](uint32_t core_id) __aicore__ {
        return MQALogitsScheduler<kNumQTokensPerBlock, kSplitKV, kNumCores>(
            core_id, num_q_tokens, num_kv_tokens,
            cu_seq_len_k_start, cu_seq_len_k_end, kNumHeads);
    };

    mqa_logits_core_stream_v12_impl<
        kIsFP4, kNumHeads, kHeadDim, kSplitKV, kMadM,
        kNumCDStages, kNumQStages, kNumKVStages, kNumAccumStages,
        kNumLogitsStages, 0u, false,
        kStreamBase, kStreamCap,
        decltype(make_scheduler)>(
        q, kv, sf_q, sf_kv, weights, logits, output_values, output_indices, topk,
        make_scheduler);
}

} // namespace deep_gemm
