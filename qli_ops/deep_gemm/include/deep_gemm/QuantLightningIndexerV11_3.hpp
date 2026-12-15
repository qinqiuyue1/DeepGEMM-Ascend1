#pragma once

// QuantLightningIndexerV11 -> V11_3 閸欐ü缍嬮敍姘￥ warm 缁愭褰涢惃鍕嚱濞翠礁绱?online top-k閵?// ---------------------------------------------------------------------------
// 閻╃顕?V11_2 閻ㄥ嫭鏁奸崝顭掔礄2026-12-08閿涘绱?//   1. 閸掔娀娅?phase-0 鐞涘瞼绱﹂崘?/ v11_transition / v11_seed_raw閿涙碍鐦＄悰灞肩矤缁?0 娑?//      KV split 鐠у嘲姘ㄧ挧浼存閸婅壈绻冨?+ squeeze 鏉╄棄濮為敍鍫滅瑢 vgpt kOnline 閸氬矁濡總蹇ョ礆
//   2. 闂冨牆鈧厧鍨垫慨瀣娑?閺堚偓瀹?閿涘潌f16 娴ｅ秴鐎?0xFF80 = -inf閿涙岸鏁崺鐔枫亣闁?瀹割喖鍨庨弫甯礉
//      妫ｆ牜澧?512 閺夆€冲弿閺€璁圭礆
//   3. 濮圭姵寮?1888 閸?stream_rebuild閿涘牆甯囬崶?512 + 闂冨牆鈧吋鏁圭槐褝绱氶崘宥堢箖濠娿倛鎷烽崝鐙呯礉
//      娑?V11_2 閻?phase-1 鐎瑰苯鍙忛崥灞肩婵傛婧€閸?//   4. 濮圭姴顔愰柌?UB 鐢啫鐪?count 娴滃娆㈤柧鎯у弿闁劋绗夐崝顭掔幢reduce 娑撳秴鍟€閸掑棙绁﹂敍灞句航鐠?//      staging 濡叉枻绱欓崣顖涗划婢?2 鐞涘矂鍘ょ€?reduce 韫囶偉鐭惧鍕剁礆
//   5. 閸ф鐔敍姘辩叚鐞涘矉绱檝alid_len <= topk閿涘娲块幒?seed閿涘潟ndex=position閿涘绱?//      闂€鑳攽鐠?stream_finalize 閳ユ柡鈧?娑?V11_2 閻╃鎮撻惃鍕暪鐏?//
// VF 鐟欏嫬鍨崣鍌濃偓?CANNBot skills:
//   ops/ops-design-paradigms/references/paradigms/common/vf-programming-rules.md

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/common.hpp>
#include <deep_gemm/mqa_logits.hpp>
#include <deep_gemm/QuantLightningIndexerTopkV11.hpp>
#include <deep_gemm/QuantLightningIndexerStreamV11.hpp>
#include <deep_gemm/mqa_topk_select_v113.hpp>
#include <deep_gemm/online_select_v113.hpp>
#include <deep_gemm/scheduler/mqa_logits.hpp>

namespace deep_gemm {

// ---- V11 file-local VF helpers (no shared state) ---------------------------

// Contiguous u16 copy in 128-lane rounds; asc_update_mask_b16 consumes the
// remaining count by 128 per call (same pattern as stream_compact_inplace).
__simd_vf__ inline void v11_copy_u16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src,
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
__simd_vf__ inline void v11_copy_threshold(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src) {
    vector_uint16_t thresh_bits;
    asc_loadalign(thresh_bits, src);
    asc_storealign(dst, thresh_bits, asc_create_mask_b16(PAT_VL1));
}

// V11: hybrid warmup streaming top-k. The AIC side is byte-identical to V1/V4;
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
__aicore__ inline void mqa_logits_core_stream_impl(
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

    // ---- V11_3o (vgpt online machine) workspace (per AIV) ---------------------
    // The V11_3o variant REPLACES the V11 streaming selection machinery with
    // the vgpt kOnline ecosystem, transplanted whole: per-row mqa_online::Row
    // (keys/indices/threshold/count, capacity 1536) + one shared Scratch.
    // Rows+scratch fit inside the old three-array candidate region (8*11328B
    // = 90KB >= 8*6176B + 6160B = 55KB), so every downstream offset keeps its
    // value and the UB layout is untouched.
    constexpr uint32_t kStreamRows = kNumQHRTilesPerAIV * kNumQTokensPerTile;   // 8
    constexpr uint32_t kStreamMaxTopk = 512;
    constexpr uint32_t kOnlineCap = mqa_online::kCapacity;                     // 1536
    using OnlineRow = mqa_online::RowFor<false>;
    using OnlineScratch = mqa_online::ScratchFor<false>;
    constexpr uintptr_t kOnlineRowsBase = kStreamBase;
    constexpr uintptr_t kOnlineScratchBase =
        kOnlineRowsBase + kStreamRows * sizeof(OnlineRow);
    static_assert(kOnlineScratchBase + sizeof(OnlineScratch) <=
                      kStreamBase + kStreamRows * 3u * kStreamCap * sizeof(uint16_t),
                  "online machine must fit the old candidate region");
    // The legacy V11 streaming workspace (tmp/hist/thresh/count/eq_pos...)
    // starts AFTER the old candidate region exactly as before 閳?its offsets
    // stay valid; only the candidate three-array region is reused for Rows.
    constexpr uintptr_t kStreamTmpVal =
        kStreamBase + kStreamRows * 3u * kStreamCap * sizeof(uint16_t);
    constexpr uintptr_t kStreamTmpLow =
        kStreamTmpVal + kStreamMaxTopk * sizeof(bfloat16_t);
    constexpr uintptr_t kStreamTmpHigh =
        kStreamTmpLow + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kStreamHighHist =
        kStreamTmpHigh + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kStreamThresh =
        kStreamHighHist + kStreamRows * qli_topk::TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    constexpr uintptr_t kStreamCount = kStreamThresh + kStreamRows * 32u;
    constexpr uintptr_t kStreamLowHist = kStreamCount + kStreamRows * 32u;
    constexpr uintptr_t kStreamTempPos =
        kStreamLowHist + qli_topk::TOPK_HISTOGRAM_BINS * sizeof(uint16_t);
    constexpr uintptr_t kStreamPrepIdx = kStreamTempPos + kStreamMaxTopk * sizeof(uint16_t);
    constexpr uintptr_t kStreamOutVal = kStreamPrepIdx + kStreamMaxTopk * sizeof(int32_t);
    constexpr uintptr_t kStreamNanCount = kStreamOutVal + kStreamMaxTopk * sizeof(bfloat16_t);
    constexpr uintptr_t kStreamArScratch = kStreamNanCount + 32u;
    constexpr uintptr_t kStreamEqPos = kStreamArScratch + 32u;
    constexpr uintptr_t kStreamFinalIdx = kStreamEqPos;
    constexpr uintptr_t kStreamEnd = kStreamEqPos + kStreamCap * sizeof(uint16_t);
    static_assert(kStreamEnd <= qli_topk::TOPK_UB_LIMIT_BYTES, "V11_3 stream UB overflow");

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
        static_assert(!kIsPaged, "V11 hybrid warmup topk supports non-paged KV only");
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
        using StreamAlgo = qli_topk::TopkSelectConfig<512, 4096, 2, 4, 8192, 2048, 13>;
        // V11_3o: the candidate three-array region is now the online Rows +
        // Scratch; the legacy per-slot array pointers are gone. All legacy
        // downstream offsets (tmp/hist/thresh/...) are unchanged.
        __ubuf__ bfloat16_t* ub_tmp_val = reinterpret_cast<__ubuf__ bfloat16_t*>(kStreamTmpVal);
        __ubuf__ uint16_t* ub_tmp_low = reinterpret_cast<__ubuf__ uint16_t*>(kStreamTmpLow);
        __ubuf__ uint16_t* ub_tmp_high = reinterpret_cast<__ubuf__ uint16_t*>(kStreamTmpHigh);
        __ubuf__ uint16_t* ub_high_hist = reinterpret_cast<__ubuf__ uint16_t*>(kStreamHighHist);
        __ubuf__ uint16_t* ub_thresh = reinterpret_cast<__ubuf__ uint16_t*>(kStreamThresh);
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
                // First 8 bytes of each row's valid logits; seeds the reference page
        // permutation used only to break ties at the top-k threshold.
        // V11 is relaxed-tie only; the seed stays zero and is passed on for
        // stream_rebuild signature compatibility.
                // V11_3: no phase machine 閳?every row streams from split 0.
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
            // V11_3o: reset each online Row (threshold worst, count 0) 閳?the
            // vgpt ecosystem keeps per-row state inside the Row itself.
            {
                auto* rows = reinterpret_cast<__ubuf__ OnlineRow*>(kOnlineRowsBase);
                for (uint32_t s = 0; s < kStreamRows; ++s) {
                    mqa_online::reset<false>(rows + s);
                }
            }
            // V11_3p: the per-tile V->S count-event chain is gone — consume
            // keeps each row's count inside the Row, so no readback flags are
            // needed at any q-block/split boundary.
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
            // V11_3o: no transition / no seed machinery 閳?every row streams
            // from split 0 through the transplanted vgpt online machine.

            // Feed one row's slice of the current KV split through
            // mqa_online::consume: one full-column filter sweep, survivors
            // appended, compaction handled inside when the pool would
            // overflow (kept + count > 1536).
            const auto v11_row_step = [&](uint32_t slot, uint32_t q_in_block,
                                          __ubuf__ bfloat16_t* stage, uint32_t q_local,
                                          uint32_t kv_idx, uint32_t actual_kv) __aicore__ {
                const uint32_t ks = seq_ks(q_in_block);
                const uint32_t ke = seq_ke(q_in_block);
                const uint32_t begin = max(kv_idx, ks);
                const uint32_t end = min(kv_idx + actual_kv, ke);
                if (begin >= end)
                    return;
                auto* rows = reinterpret_cast<__ubuf__ OnlineRow*>(kOnlineRowsBase);
                auto* scratch = reinterpret_cast<__ubuf__ OnlineScratch*>(kOnlineScratchBase);
                auto* line = stage + q_local * kSplitKV + (begin - kv_idx);
                mqa_online::consume<false>(
                    rows + slot, scratch, line,
                    begin - kv_idx,                    // offset within the split
                    end - begin,                       // count
                    begin - ks);                       // relative_base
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
                    // Mirror the AIC's skip: run only when a row window overlaps this split.
                    if (is_tile_active(q_tile_base, kv_idx, kv_idx + actual_kv)) {
                        const uint32_t accum_stage_idx = ((kv_split_idx * num_qh_tiles_in_block + qh_tile_idx) / 2) % kNumAccumStages;
                        wait_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                        const auto ub_logits_stage = ub_logits[logits_stage_idx];
                        auto score = ub_accum[accum_stage_idx].ptr();
                        auto weight = ub_weights[weight_stage_idx].ptr();
                        // V11_3: every row reduces into the staging slot 閳?the
                        // paired 2-row fast path is always legal.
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
                                    default: ascendc_assert(false, "Unsupported issued_n in V11 reduce");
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
                                default: ascendc_assert(false, "Unsupported issued_n in V11 reduce");
                            }
                            q_local += 1;
                        }
                        // Release accum on PIPE_V: V-pipe order guarantees it runs after the reduce.
                        set_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                        v11_row_step(slot0, q_tile_base, ub_logits_stage.ptr(), 0, kv_idx,
                                     actual_kv);
                        if (q_tile_base + 1 < num_q_tokens_in_block)
                            v11_row_step(slot0 + 1, q_tile_base + 1, ub_logits_stage.ptr(), 1,
                                         kv_idx, actual_kv);
                        logits_stage_idx = (logits_stage_idx + 1) % kNumLogitsStages;
                    }
                }
                if constexpr (kIsPaged)
                    publish_sf_kv(kv_stage_idx);
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            }
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(weight_stage_idx));
            weight_stage_idx = (weight_stage_idx + 1) % kNumWeightStages;

            // V11_3p: no count readback — every row's count lives in its Row.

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
                    // V11_3p: ONE fused VF body produces the packed int32 indices and the
                    // bf16 values (de-transformed keys, -inf padding), then a
                    // single MTE3 phase drains both to GM.
                    {
                        auto* rows = reinterpret_cast<__ubuf__ OnlineRow*>(kOnlineRowsBase);
                        auto* scratch = reinterpret_cast<__ubuf__ OnlineScratch*>(kOnlineScratchBase);
                        auto* online_row = rows + slot;
                        mqa_online::pack_and_values(
                            online_row, scratch,
                            reinterpret_cast<__ubuf__ uint16_t*>(ub_out_val));
                        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(kStreamStoreEvent));
                        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(kStreamStoreEvent));
                        copy_ubuf_to_gm_align_v2(
                            output_indices.index(row, 0).ptr(), scratch->packed, 0, 1,
                            topk * sizeof(int32_t),
                            static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                            topk * sizeof(int32_t), topk * sizeof(int32_t));
                        if (output_values.ptr() != nullptr) {
                            copy_ubuf_to_gm_align_v2(
                                output_values.index(row, 0).ptr(), ub_out_val, 0, 1,
                                topk * sizeof(bfloat16_t),
                                static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                                topk * sizeof(bfloat16_t), topk * sizeof(bfloat16_t));
                        }
                        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kStreamStoreEvent));
                        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kStreamStoreEvent));
                    }
                }
            }
        }
    }
}

// Stage1 閻ㄥ嫬鐣弫?UB 閸楃姷鏁ら妴鍌氱箑妞よ瀵橀崥?ub_logits staging 娑?ub_logits_head閿?// 鐎瑰啩婊戦悧鈺冩倞娑撳﹣缍呮禍?weights_end 娑?seq 閺佹壆绮嶆稊瀣？閿涘本绱＄粻妞剧窗鐠佲晛鈧瑩鈧鐨ｆ稉搴濈闁插秴褰?// 閿涘湶B 妞硅崵鏆€鐠侯垰绶炴稉宥囨暏 staging 閹碘偓娴犮儰绗夐弳鎾苟閿涘瓘M 鐠侯垰绶炴稉鈧悽銊ユ皑 507015閿涘鈧?
template <uint32_t kNumHeads_, uint32_t kHeadDim_, uint32_t kMadM_, uint32_t kNumAccumStages_,
          uint32_t kNumLogitsStages_>
__aicore__ constexpr uintptr_t v10_stage1_ub_end_full() {
    constexpr uint32_t MAD_N = 512;
    constexpr uint32_t MAD_M_PADDED = aligned(kMadM_, FRAC_MN);
    constexpr uint32_t kNumQTokensPerBlock = 8 * kMadM_ / kNumHeads_;
    constexpr uint32_t kNumQTokensPerTile = kMadM_ / kNumHeads_;
    constexpr uintptr_t accum_end = kNumAccumStages_ * MAD_M_PADDED * MAD_N * sizeof(bfloat16_t);
    constexpr uintptr_t weights_end = accum_end + 2 * kNumQTokensPerBlock * kNumHeads_ * sizeof(bfloat16_t);
    constexpr uintptr_t logits_end =
        weights_end + kNumQTokensPerTile * MAD_N * sizeof(bfloat16_t) * kNumLogitsStages_;
    constexpr uintptr_t head_end =
        logits_end + 256u;   // ub_logits_head: 1 鐞?= vf_len(256)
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
    uint32_t kS2Max,              // 娑撳﹥鐖剁紒娆忕暰閻?S2 娑撳﹦鏅敍鍫濆枀鐎规俺顢戠捄銊ュ閿?
    bool kAbortWhenNanFound,
    bool kSortedIndex
>
__global__ __mix__(1, 2) void mqa_logits_topk_v11_3_impl(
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
    static_assert(kTopkTier <= 512, "V11_3 pure-streaming topk supports topk <= 512");
    static_assert(!kSortedIndex, "V11 does not support sorted_index");
    static_assert(!kAbortWhenNanFound, "V11 does not support abort_when_nan_found");
    (void)logits_stride;
    (void)output_values_stride;
    (void)output_indices_stride;
    (void)logits;
    constexpr uint32_t kNumQTokensPerBlock = 8 * kMadM / kNumHeads;
    // Pool-size sweep 2026-12-08 (closed): 1536 slower (+25us), 1888 baseline,
    // 2112/2304 exceed the 248KB UB assert 閳?1888 is at the physical ceiling.
    constexpr uint32_t kStreamCap = 1888u;
    constexpr uintptr_t kStreamBase = aligned(
        v10_stage1_ub_end_full<kNumHeads, kHeadDim, kMadM, kNumAccumStages, kNumLogitsStages>(),
        32u);

    const auto make_scheduler = [&](uint32_t core_id) __aicore__ {
        return MQALogitsScheduler<kNumQTokensPerBlock, kSplitKV, kNumCores>(
            core_id, num_q_tokens, num_kv_tokens,
            cu_seq_len_k_start, cu_seq_len_k_end, kNumHeads);
    };

    mqa_logits_core_stream_impl<
        kIsFP4, kNumHeads, kHeadDim, kSplitKV, kMadM,
        kNumCDStages, kNumQStages, kNumKVStages, kNumAccumStages,
        kNumLogitsStages, 0u, false,
        kStreamBase, kStreamCap,
        decltype(make_scheduler)>(
        q, kv, sf_q, sf_kv, weights, logits, output_values, output_indices, topk,
        make_scheduler);
}

} // namespace deep_gemm
