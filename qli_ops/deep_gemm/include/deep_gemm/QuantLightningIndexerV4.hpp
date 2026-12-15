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
#include <deep_gemm/scheduler/mqa_logits.hpp>

namespace deep_gemm {

template <
    bool kIsFP4,
    uint32_t kNumHeads, uint32_t kHeadDim,
    uint32_t kSplitKV, uint32_t kMadM, uint32_t kNumCDStages,
    uint32_t kNumQStages, uint32_t kNumKVStages, uint32_t kNumAccumStages,
    uint32_t kNumLogitsStages,
    uint32_t kPageSize,
    bool kUseAscendKVLayout,
    uintptr_t kRowBufOffset,
    uint32_t kRowStride,
    bool kUbResident,
    uint32_t kTopkEventBase,
    typename MakeScheduler,
    typename RunTopk,
    typename RunTopkGm
>
__aicore__ inline void mqa_logits_core_ub_impl(
    gm_ptr<uint8_t, Major::K> q,
    gm_ptr<uint8_t, Major::K> kv,
    __gm__ int16_t* sf_q,
    __gm__ int16_t* sf_kv,
    gm_ptr<bfloat16_t, Major::K> weights,
    gm_ptr<bfloat16_t, Major::K> logits,
    const MakeScheduler& make_scheduler,
    const RunTopk& run_topk,
    const RunTopkGm& run_topk_gm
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
        const uint32_t sub_id = asc_get_sub_block_id();
        constexpr uint32_t kSFLoadEventIdx = kNumWeightStages;
        constexpr uint32_t kSFStoreEventIdx = kNumLogitsStages + 1;
        static_assert(!kIsPaged || kSFStoreEventIdx + kNumSFUBStages <= 8, "Scale event overflow");
        // Release accum stage on PIPE_V so it is not serialized behind the GM store.
        set_intra_blocks<PIPE_V, kNumAccumStages>(static_cast<uint8_t>(sub_id));
        set_flags<PIPE_MTE3, PIPE_V, kNumLogitsStages>();
        // Keep the shared head scratch single-buffered across MTE3 stores.
        static_assert(kNumLogitsStages < 8, "Scratch event id must fit the 8-id flag space");
        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(kNumLogitsStages));
        set_flags<PIPE_V, PIPE_MTE2, kNumWeightStages>();
        if constexpr (kIsPaged)
            set_flags<PIPE_MTE3, PIPE_MTE2, kNumSFUBStages, kSFLoadEventIdx>();

        uint32_t logits_stage_idx = 0;
        uint32_t weight_stage_idx = 0;
        uint32_t kv_stage_idx = 0;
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
                    // Mirror the AIC's skip: run only when a row window overlaps this split
                    if (!is_tile_active(q_tile_base, kv_idx, kv_idx + actual_kv))
                        continue;
                    const uint32_t accum_stage_idx = ((kv_split_idx * num_qh_tiles_in_block + qh_tile_idx) / 2) % kNumAccumStages;
                    wait_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(logits_stage_idx));
                    const auto ub_logits_stage = ub_logits[logits_stage_idx];
                    auto score = ub_accum[accum_stage_idx].ptr();
                    auto weight = ub_weights[weight_stage_idx].ptr();
                    for (uint32_t q_local = 0; q_local < kNumQTokensPerTile;) {
                        const uint32_t q_idx = q_tile_base + q_local;
                        if (q_idx >= num_q_tokens_in_block)
                            break;
                        // 直接写行缓冲：vf_mqa_logits_reduce 只写 `line`，
                        // 用 reduce<1>（单 query）保证不跨行步进，每行可独立定位。
                        const uint32_t ts_ = (qh_tile_idx - sub_id) / 2;
                        __ubuf__ bfloat16_t* row_line;
                        if constexpr (kUbResident) {
                            row_line = reinterpret_cast<__ubuf__ bfloat16_t*>(kRowBufOffset)
                                       + (ts_ * kNumQTokensPerTile + q_local) * kRowStride
                                       + kv_idx;
                        } else {
                            // GM 回退：写 staging，稍后 store 到 GM
                            row_line = ub_logits_stage.ptr() + q_local * kSplitKV;
                        }
                        {
                            constexpr uint32_t kElemsPerReg = asc_get_vf_len() / sizeof(bfloat16_t);
                            const uint32_t groups = issued_n / kElemsPerReg;
                            switch (groups) {
                                case 1: vf_mqa_logits_reduce<kPageSize, kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                case 2: vf_mqa_logits_reduce<kPageSize, 2 * kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                case 3: vf_mqa_logits_reduce<kPageSize, 3 * kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                case 4: vf_mqa_logits_reduce<kPageSize, 4 * kElemsPerReg, kNumHeads, kSplitKV, 1>(
                                            score, weight, row_line, q_local, q_idx, reversed_pairs); break;
                                default: ascendc_assert(false, "Unsupported issued_n in V4 reduce");
                            }
                        }
                        q_local += 1;
                    }
                    // Release accum on PIPE_V: V-pipe order guarantees it runs after the reduce
                    // that consumed ub_accum, so no extra V->MTE3 done-fence is needed.
                    set_intra_block(PIPE_V, static_cast<uint8_t>(sub_id), static_cast<uint8_t>(accum_stage_idx));
                    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(logits_stage_idx));

                    // Store current logits directly.
                    // MTE3 needs a 32B-aligned UB source, so the unaligned head of a
                    // row range is staged through the aligned head scratch first.
                    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(logits_stage_idx));
                    for (uint32_t q_store = 0; q_store < kNumQTokensPerTile; ++q_store) {
                        const uint32_t q_in_block = q_tile_base + q_store;
                        if (q_in_block >= num_q_tokens_in_block)
                            break;
                        const uint32_t row = q_base + q_in_block;
                        const uint32_t ks = seq_ks(q_in_block);
                        const uint32_t ke = seq_ke(q_in_block);
                        const uint32_t store_begin = max(kv_idx, ks);
                        const uint32_t store_end = min(kv_idx + actual_kv, ke);
                        if (store_begin >= store_end)
                            continue;
                        const uint32_t dst_col = store_begin - ks;
                        // 源改为行缓冲同一位置（reduce 已直接写入那里）
                        const uint32_t ts_store = (qh_tile_idx - sub_id) / 2;
                        __ubuf__ bfloat16_t* line;
                        uint32_t line_base;
                        if constexpr (kUbResident) {
                            line = reinterpret_cast<__ubuf__ bfloat16_t*>(kRowBufOffset)
                                   + (ts_store * kNumQTokensPerTile + q_store) * kRowStride + kv_idx;
                            line_base = kv_idx;
                        } else {
                            // reduce 从 staging 行首写起，元素 0 对应 token kv_idx
                            line = ub_logits_stage.ptr() + q_store * kSplitKV;
                            line_base = kv_idx;
                        }
                        mqa_logits_store<kNumLogitsStages>(logits.index(row, dst_col).ptr(),
                                                           line + store_begin - line_base, ub_logits_head.ptr(),
                                                           store_end - store_begin);
                    }
                    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(logits_stage_idx));
                    logits_stage_idx = (logits_stage_idx + 1) % kNumLogitsStages;
                }
                if constexpr (kIsPaged)
                    publish_sf_kv(kv_stage_idx);
                kv_stage_idx = (kv_stage_idx + 1) % kNumKVStages;
            }
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(weight_stage_idx));
            weight_stage_idx = (weight_stage_idx + 1) % kNumWeightStages;

            if constexpr (!kUbResident) {
                // GM 路径：块尾 topk 要走 MTE2 回读 logits，
                // 必须等本 block 所有 split 的 MTE3 store 全部落地。
                for (uint32_t k = 0; k < kNumLogitsStages; ++k) {
                    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(k));
                }
                for (uint32_t k = 0; k < kNumLogitsStages; ++k) {
                    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(k));
                }
            }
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
                    if constexpr (kUbResident) {
                        auto* row_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(kRowBufOffset)
                                       + (ts * kNumQTokensPerTile + q_local) * kRowStride;
                        run_topk(row_ub, row, ks, valid_len);
                    } else {
                        // 块内循环：本 block 的 S2 列已全部落 GM，直接做 topk
                        run_topk_gm(logits.index(row, 0).ptr(), row, ks, valid_len);
                    }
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
__aicore__ constexpr uintptr_t v4_stage1_ub_end_full() {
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
__global__ __mix__(1, 2) void mqa_logits_topk_v4_impl(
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
    constexpr uint32_t kNumQTokensPerBlock = 8 * kMadM / kNumHeads;
    constexpr uint32_t kNumQTokensPerTile = kMadM / kNumHeads;
    constexpr uint32_t kNumQHRTilesPerAIV = 8 / 2;
    constexpr uint32_t kRowsPerAiv = kNumQHRTilesPerAIV * kNumQTokensPerTile;   // 8
    // 行跨度必须按 kNumVecElems(=128) 对齐：reduce 写入 issued_n = aligned(actual_kv,128)，
    // 末 split 不足 128 时会写到 actual_kv 之后。若行跨度只按 64 对齐，
    // 这段补齐数据会溢出到下一行，污染该行的 logits。
    constexpr uint32_t kRowStride = aligned(kS2Max, 128u);

    // topk 配置按 S2 选择：行缓冲越大，topk 工作区就要越小。
    //   S2 <= 2048 -> block=16384（最优）, stages=3
    //   S2 <= 4096 -> block= 8192, stages=4
    static constexpr uint32_t kPivot = 32832u;
    static constexpr uint32_t kTopkBlock = kS2Max <= 2048u ? 16384u : 8192u;
    static constexpr uint32_t kTopkStages = kS2Max <= 2048u ? 3u : 4u;
    static constexpr uint32_t kTopkBits = kS2Max <= 2048u ? 14u : 13u;
    using LowerAlgo = qli_topk::TopkSelectConfig<512, 4096, 2, kTopkStages, kTopkBlock, 2048, kTopkBits>;
    using UpperAlgo = qli_topk::TopkSelectConfig<512, 1536, 2, kTopkStages, kTopkBlock, 2048, kTopkBits>;
    using LowerPlan = qli_topk::UnifiedBufferMemoryPlan<LowerAlgo, kSortedIndex, bfloat16_t>;
    using UpperPlan = qli_topk::UnifiedBufferMemoryPlan<UpperAlgo, kSortedIndex, bfloat16_t>;

    // 布局：Stage1 | candidate 簇 | (无 input staging) | 行缓冲
    constexpr uintptr_t kStage1End = v4_stage1_ub_end_full<
        kNumHeads, kHeadDim, kMadM, kNumAccumStages, kNumLogitsStages>();
    constexpr uintptr_t kCandBias = aligned(kStage1End, 32u);
    constexpr uintptr_t kCandEnd =
        kCandBias + (LowerPlan::kMetadataEnd > UpperPlan::kMetadataEnd
                         ? LowerPlan::kMetadataEnd : UpperPlan::kMetadataEnd);
    // topk 的 output_index 写在其 kInputOffset(=128KB 起)。候选簇上移后可能与它重叠，
    // 因此把整条 input 簇再往上推 kInputBias，保证互不覆盖。
    constexpr uintptr_t kInputBias =
        kCandEnd > LowerPlan::kInputOffset ? aligned(kCandEnd - LowerPlan::kInputOffset, 32u) : 0u;
    constexpr uintptr_t kInputBase = LowerPlan::kInputOffset + kInputBias;
    // topk_select_run_ub 会在 kInputOffset 处写 output_index（topk * 4 字节），
    // 行缓冲必须跳过这段，否则大 S2 时会互相覆盖。
    constexpr uintptr_t kOutIndexBytes = kTopkTier * sizeof(int32_t);
    constexpr uintptr_t kInputReserved =
        kInputBase + (kOutIndexBytes > 2048u ? kOutIndexBytes : 2048u);
    // 行缓冲 32B 对齐
    constexpr uintptr_t kRowBufOffset = aligned(kInputReserved, 32u);
    // 行缓冲剩余空间能容纳的最大 S2（8 行共享）
    constexpr uintptr_t kRowBufAvail = qli_topk::TOPK_UB_LIMIT_BYTES - kRowBufOffset;
    constexpr uint32_t kRowStrideCap = static_cast<uint32_t>(
        (kRowBufAvail / (kRowsPerAiv * sizeof(bfloat16_t))) / 128u * 128u);
    // S2 能被 UB 容纳 -> 驻留；否则块内循环落 GM
    constexpr bool kUbResident = (kS2Max <= kRowStrideCap);
    // topk 内部用 event 0..3（load）与 0..1（warmup），需整体偏移避开 Stage1。
    // Stage1 的 AIV 侧占用：weight_stage(0,1)、logits_stage(0..kNumLogitsStages-1)、EVENT_ID0。
    constexpr uint32_t kTopkEventBase = 4u;
    // 驻留时行跨度按 S2；GM 路径不需要行缓冲，取最小值
    constexpr uint32_t kRowStrideUsed = kUbResident ? aligned(kS2Max, 128u) : 128u;
    constexpr uint32_t kRowBufBytes = kRowsPerAiv * kRowStrideUsed * sizeof(bfloat16_t);
    constexpr uintptr_t kUbEnd = kRowBufOffset + kRowBufBytes;
    static_assert(kUbEnd <= qli_topk::TOPK_UB_LIMIT_BYTES, "V4 UB overflow");
    // Dedicated warmup staging for the GM topk path (several rows run
    // back-to-back on one AIV; aliasing the candidate region lets the next
    // row's MTE2 page staging clobber the previous row's running VF reads).
    constexpr uint32_t kWarmupScratchElems =
        LowerPlan::kWarmupElements > UpperPlan::kWarmupElements
            ? LowerPlan::kWarmupElements : UpperPlan::kWarmupElements;
    constexpr uintptr_t kWarmupScratchOffset = aligned(kUbEnd, 32u);
    constexpr uintptr_t kWarmupScratchEnd =
        kWarmupScratchOffset + kWarmupScratchElems * sizeof(bfloat16_t);
    static_assert(kUbResident || kWarmupScratchEnd <= qli_topk::TOPK_UB_LIMIT_BYTES,
                  "V4 warmup scratch UB overflow");


    const auto make_scheduler = [&](uint32_t core_id) __aicore__ {
        return MQALogitsScheduler<kNumQTokensPerBlock, kSplitKV, kNumCores>(
            core_id, num_q_tokens, num_kv_tokens,
            cu_seq_len_k_start, cu_seq_len_k_end, kNumHeads);
    };

    // 每行 topk：数据已在 UB（row_ub），走 _ub 变体，零 MTE2。
    const auto run_topk = [&](__ubuf__ bfloat16_t* row_ub, uint32_t row,
                              uint32_t ks, uint32_t valid_len) __aicore__ {
        auto* row_val = output_values.index(row, 0).ptr();
        auto* row_idx = output_indices.index(row, 0).ptr();
        auto* row_ks = reinterpret_cast<__gm__ int32_t*>(cu_seq_len_k_start + row);
        if (valid_len <= kPivot)
            qli_topk::topk_select_run_ub<
                LowerAlgo, kSortedIndex, kAbortWhenNanFound, bfloat16_t, int32_t, kCandBias, kInputBias, 4>(
                valid_len, topk, row_ub, row_val, row_idx, (output_values.ptr() != nullptr), row_ks,
                static_cast<int32_t>(2147483647), static_cast<uint16_t>(0xFF80));
        else
            qli_topk::topk_select_run_ub<
                UpperAlgo, kSortedIndex, kAbortWhenNanFound, bfloat16_t, int32_t, kCandBias, kInputBias, 4>(
                valid_len, topk, row_ub, row_val, row_idx, (output_values.ptr() != nullptr), row_ks,
                static_cast<int32_t>(2147483647), static_cast<uint16_t>(0xFF80));
    };

    // GM 版 topk：大 S2 时 logits 已在本 block 内落到 GM，直接从 GM 读。
    // event 基址偏移，避开 Stage1 已占用的 0..3。
    const auto run_topk_gm = [&](__gm__ bfloat16_t* row_in, uint32_t row,
                                 uint32_t ks, uint32_t valid_len) __aicore__ {
        // The warmup staging of topk_select_run aliases the candidate buffer;
        // without draining the previous row's VF reads the next row's MTE2
        // copy can clobber them (shows up as a handful of wrong rows).
        pipe_barrier(pipe_t::PIPE_ALL);
        auto* row_val = output_values.index(row, 0).ptr();
        auto* row_idx = output_indices.index(row, 0).ptr();
        auto* row_ks = reinterpret_cast<__gm__ int32_t*>(cu_seq_len_k_start + row);
        (void)ks;
        if (valid_len <= kPivot)
            qli_topk::topk_select_run<
                LowerAlgo, kSortedIndex, kAbortWhenNanFound, bfloat16_t, int32_t,
                kCandBias, kInputBias, kTopkEventBase>(
                valid_len, topk, row_in, row_val, row_idx, (output_values.ptr() != nullptr), row_ks,
                static_cast<int32_t>(2147483647), static_cast<uint16_t>(0xFF80));
        else
            qli_topk::topk_select_run<
                UpperAlgo, kSortedIndex, kAbortWhenNanFound, bfloat16_t, int32_t,
                kCandBias, kInputBias, kTopkEventBase>(
                valid_len, topk, row_in, row_val, row_idx, (output_values.ptr() != nullptr), row_ks,
                static_cast<int32_t>(2147483647), static_cast<uint16_t>(0xFF80));
    };

    mqa_logits_core_ub_impl<
        kIsFP4, kNumHeads, kHeadDim, kSplitKV, kMadM,
        kNumCDStages, kNumQStages, kNumKVStages, kNumAccumStages,
        kNumLogitsStages, 0u, false,
        kRowBufOffset, kRowStrideUsed, kUbResident, kTopkEventBase,
        decltype(make_scheduler), decltype(run_topk), decltype(run_topk_gm)>(
        q, kv, sf_q, sf_kv, weights, logits, make_scheduler, run_topk, run_topk_gm);
}

} // namespace deep_gemm
