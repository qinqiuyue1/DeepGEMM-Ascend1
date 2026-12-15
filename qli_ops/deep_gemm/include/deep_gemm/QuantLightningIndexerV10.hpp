#pragma once

// QuantLightningIndexerV4: V1 原样 + 块尾 UB topk
// ---------------------------------------------------------------------------
// AIV 分支改动：
//   1. reduce 之后额外用 vf_ub_copy 把结果写进行缓冲（原来只写 ub_logits staging）
//   2. 块尾对本 AIV 的 8 行调用 run_topk（读行缓冲，topk_select_run_ub）
// GM store 与全部 event/flag 握手保持 V1 原样，因此不会改变 AIC 侧时序。
//
// VF 规则参考 CANNBot skills:
//   ops/ops-design-paradigms/references/paradigms/common/vf-programming-rules.md

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/common.hpp>
#include <deep_gemm/mqa_logits.hpp>
#include <deep_gemm/QuantLightningIndexer.hpp>
#include <deep_gemm/QuantLightningIndexerStream.hpp>
#include <deep_gemm/scheduler/mqa_logits.hpp>

namespace deep_gemm {

// V10: streaming top-k. The AIC side is byte-identical to V1/V4; the AIV side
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

    // ---- streaming top-k workspace (per AIV) --------------------------------
    constexpr uint32_t kStreamRows = kNumQHRTilesPerAIV * kNumQTokensPerTile;   // 8
    constexpr uint32_t kStreamMaxTopk = 512;
    static_assert(kStreamCap >= kStreamMaxTopk + 1024u, "stream cap too small");
    static_assert((kStreamCap % 16u) == 0, "stream cap must keep 32B alignment");
    constexpr uintptr_t kStreamCandVal = kStreamBase;
    constexpr uintptr_t kStreamCandLow =
        kStreamCandVal + kStreamRows * kStreamCap * sizeof(bfloat16_t);
    constexpr uintptr_t kStreamCandHigh =
        kStreamCandLow + kStreamRows * kStreamCap * sizeof(uint16_t);
    constexpr uintptr_t kStreamTmpVal =
        kStreamCandHigh + kStreamRows * kStreamCap * sizeof(uint16_t);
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
    constexpr uintptr_t kStreamFinalIdx = kStreamPrepIdx + kStreamMaxTopk * sizeof(int32_t);
    constexpr uintptr_t kStreamOutVal = kStreamFinalIdx + kStreamMaxTopk * sizeof(int32_t);
    constexpr uintptr_t kStreamNanCount = kStreamOutVal + kStreamMaxTopk * sizeof(bfloat16_t);
    constexpr uintptr_t kStreamArScratch = kStreamNanCount + 32u;
    // Positions of the candidates exactly equal to the threshold, in logical
    // order. The tie subset is re-selected from these in page-scan order.
    constexpr uintptr_t kStreamEqPos = kStreamArScratch + 32u;
    constexpr uintptr_t kStreamEnd = kStreamEqPos + kStreamCap * sizeof(uint16_t);
    static_assert(kStreamEnd <= qli_topk::TOPK_UB_LIMIT_BYTES, "V10 stream UB overflow");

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
        static_assert(!kIsPaged, "V10 streaming topk supports non-paged KV only");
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
        __ubuf__ bfloat16_t* ub_cand_val = reinterpret_cast<__ubuf__ bfloat16_t*>(kStreamCandVal);
        __ubuf__ uint16_t* ub_cand_low = reinterpret_cast<__ubuf__ uint16_t*>(kStreamCandLow);
        __ubuf__ uint16_t* ub_cand_high = reinterpret_cast<__ubuf__ uint16_t*>(kStreamCandHigh);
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
        uint64_t stream_seed[kStreamRows] = {};
        // False until the first select has run; the fill phase keeps raw values
        // until the candidate buffer is full so that select sees kStreamCap values.
        bool stream_warmed[kStreamRows] = {};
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
                stream_warmed[s] = false;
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
            // Feed one row's slice of the current KV split into its candidate buffer.
            const auto stream_append_row = [&](uint32_t slot, uint32_t q_in_block, uint32_t count,
                                               __ubuf__ bfloat16_t* stage, uint32_t q_local,
                                               uint32_t kv_idx, uint32_t actual_kv,
                                               event_t count_event) __aicore__ {
                const uint32_t ks = seq_ks(q_in_block);
                const uint32_t ke = seq_ke(q_in_block);
                const uint32_t begin = max(kv_idx, ks);
                const uint32_t end = min(kv_idx + actual_kv, ke);
                if (begin >= end)
                    return;
                const uint32_t n = end - begin;
                const uint32_t index_base = begin - ks;
                const uint32_t row_valid_len = ke > ks ? ke - ks : 0;
                auto* batch = stage + q_local * kSplitKV + (begin - kv_idx);
                if (count == 0 && !qli_topk::kStreamRelaxedTie) {
                    // The reference seeds its page permutation with the first 8
                    // bytes of the row's valid logits; the first append starts
                    // exactly at that column. The reduce VF that produced this
                    // staging row is still in flight, so order its stores ahead of
                    // the scalar seed read with the tile's V->S event.
                    set_flag(PIPE_V, PIPE_S, count_event);
                    wait_flag(PIPE_V, PIPE_S, count_event);
                    const auto* seed_bits = reinterpret_cast<__ubuf__ uint16_t*>(batch);
                    uint64_t seed = 0;
                    for (int32_t t = 3; t >= 0; --t)
                        seed = (seed << 16) | seed_bits[t];
                    stream_seed[slot] = seed;
                }
                auto* cand_val = ub_cand_val + slot * kStreamCap;
                auto* cand_low = ub_cand_low + slot * kStreamCap;
                auto* cand_high = ub_cand_high + slot * kStreamCap;
                auto* high_hist = ub_high_hist + slot * qli_topk::TOPK_HISTOGRAM_BINS;
                auto* thresh = ub_thresh + slot * 16u;
                auto* count_out = ub_count + slot * 8u;
                if (!stream_warmed[slot]) {
                    // Warm up on raw values until the candidate buffer is full.
                    // A first select over kStreamCap values gives a much tighter
                    // threshold than one over only topk, which cuts the number of
                    // (expensive) rebuilds for the rest of the row.
                    if (count + n > kStreamCap) {
                        qli_topk::stream_rebuild<StreamAlgo, false>(
                            cand_val, cand_low, cand_high, count, topk,
                            row_valid_len, stream_seed[slot],
                            ub_tmp_val,
                            ub_tmp_low,
                            ub_tmp_high, ub_eq_pos,
                            reinterpret_cast<__ubuf__ uint16_t*>(ub_prep_idx),
                            high_hist, ub_low_hist, thresh, ub_temp_pos, ub_nan_count, count_out);
                        stream_warmed[slot] = true;
                        count = topk;
                        // base_low + n <= 65536 means the low index cannot wrap,
                        // so the append can skip the carry chain.
                        if (((index_base & 0xFFFFu) + n) <= 65536u)
                            qli_topk::stream_append_filtered<true>(
                                batch, n, cand_val, cand_low, cand_high,
                                count, index_base, thresh, count_out, ub_ar_scratch);
                        else
                            qli_topk::stream_append_filtered<>(
                                batch, n, cand_val, cand_low, cand_high,
                                count, index_base, thresh, count_out, ub_ar_scratch);
                    } else {
                        qli_topk::stream_append_all(batch, n, cand_val, cand_low, cand_high, count,
                                                    index_base, count_out);
                        if (count + n >= kStreamCap) {
                            qli_topk::stream_rebuild<StreamAlgo, false>(
                                cand_val, cand_low, cand_high, count + n, topk,
                                row_valid_len, stream_seed[slot],
                                ub_tmp_val,
                                ub_tmp_low,
                                ub_tmp_high, ub_eq_pos,
                                reinterpret_cast<__ubuf__ uint16_t*>(ub_prep_idx),
                                high_hist, ub_low_hist, thresh, ub_temp_pos, ub_nan_count, count_out);
                            stream_warmed[slot] = true;
                            stream_count[slot] = topk;
                        }
                    }
                } else {
                    // +16 covers the 32B tail padding of the filtered append.
                    if (count + n + 16u > kStreamCap) {
                        qli_topk::stream_rebuild<StreamAlgo, false>(
                            cand_val, cand_low, cand_high, count, topk,
                            row_valid_len, stream_seed[slot],
                            ub_tmp_val,
                            ub_tmp_low,
                            ub_tmp_high, ub_eq_pos,
                            reinterpret_cast<__ubuf__ uint16_t*>(ub_prep_idx),
                            high_hist, ub_low_hist, thresh, ub_temp_pos, ub_nan_count, count_out);
                        count = topk;
                    }
                    if (((index_base & 0xFFFFu) + n) <= 65536u)
                        qli_topk::stream_append_filtered<true>(
                            batch, n, cand_val, cand_low, cand_high,
                            count, index_base, thresh, count_out, ub_ar_scratch);
                    else
                        qli_topk::stream_append_filtered<>(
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
                        for (uint32_t q_local = 0; q_local < kNumQTokensPerTile;) {
                            const uint32_t q_idx = q_tile_base + q_local;
                            if (q_idx >= num_q_tokens_in_block)
                                break;
                            constexpr uint32_t kElemsPerReg = asc_get_vf_len() / sizeof(bfloat16_t);
                            const uint32_t groups = issued_n / kElemsPerReg;
                            // Staging row stride is kSplitKV, so two rows can be reduced at once.
                            if (q_local + 1 < kNumQTokensPerTile && q_idx + 1 < num_q_tokens_in_block) {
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
                                    default: ascendc_assert(false, "Unsupported issued_n in V10 reduce");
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
                                default: ascendc_assert(false, "Unsupported issued_n in V10 reduce");
                            }
                            q_local += 1;
                        }
                        // Release accum on PIPE_V: V-pipe order guarantees it runs after the reduce.
                        set_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                        // Counts written by this tile's appends in the previous split.
                        wait_flag(PIPE_V, PIPE_S, count_event);
                        const uint32_t c0 = ub_count[slot0 * 8u];
                        const uint32_t c1 = ub_count[(slot0 + 1u) * 8u];
                        stream_append_row(slot0, q_tile_base, c0, ub_logits_stage.ptr(), 0, kv_idx,
                                          actual_kv, count_event);
                        if (q_tile_base + 1 < num_q_tokens_in_block)
                            stream_append_row(slot0 + 1, q_tile_base + 1, c1, ub_logits_stage.ptr(), 1,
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
                    auto* cand_val = ub_cand_val + slot * kStreamCap;
                    auto* cand_low = ub_cand_low + slot * kStreamCap;
                    auto* cand_high = ub_cand_high + slot * kStreamCap;
                    auto* high_hist = ub_high_hist + slot * qli_topk::TOPK_HISTOGRAM_BINS;
                    auto* thresh = ub_thresh + slot * 16u;
                    auto* count_out = ub_count + slot * 8u;
                    qli_topk::stream_finalize<StreamAlgo>(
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
__global__ __mix__(1, 2) void mqa_logits_topk_v10_impl(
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
    static_assert(kTopkTier <= 512, "V10 streaming topk supports topk <= 512");
    static_assert(!kSortedIndex, "V10 does not support sorted_index");
    static_assert(!kAbortWhenNanFound, "V10 does not support abort_when_nan_found");
    (void)logits_stride;
    (void)output_values_stride;
    (void)output_indices_stride;
    (void)logits;
    constexpr uint32_t kNumQTokensPerBlock = 8 * kMadM / kNumHeads;
    // topk 512 + 1024 filtered slack. Shrunk from 2560 to isolate the cap
    // penalty on the cheap-rebuild V10_2 build before re-testing a second
    // accum stage (which costs 64 KB of UB).
    constexpr uint32_t kStreamCap = 1952u;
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
