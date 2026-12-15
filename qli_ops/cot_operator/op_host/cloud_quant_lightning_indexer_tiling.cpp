/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cloud_quant_lightning_indexer_tiling.cpp
 * \brief tiling of cloud_quant_lightning_indexer (V11_2 dense MXFP4 QLI + topk)
 */
#include "cloud_quant_lightning_indexer_tiling.h"
#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "../../../common/inc/error_util.h"

namespace optiling {
namespace {
constexpr uint32_t QLI_IN_QUERY = 0;
constexpr uint32_t QLI_IN_QUERY_SCALE = 1;
constexpr uint32_t QLI_IN_KEY = 2;
constexpr uint32_t QLI_IN_KEY_SCALE = 3;
constexpr uint32_t QLI_IN_WEIGHTS = 4;
constexpr uint32_t QLI_IN_K_START = 5;
constexpr uint32_t QLI_IN_K_END = 6;
constexpr int64_t QLI_ATTR_TOPK = 0;
constexpr int64_t QLI_ATTR_MAX_SEQLEN_K = 1;
constexpr int64_t QLI_ATTR_RETURN_VALUES = 2;
constexpr int64_t QLI_ATTR_ALGORITHM = 3;
// The V11_2 kernel is instantiated with kNumCores = 32 (Ascend 950 AIC count).
constexpr uint32_t QLI_CORE_NUM = 32;

inline bool ShapeValid(const gert::StorageShape* shape)
{
    if (shape == nullptr) {
        return false;
    }
    const gert::Shape& s = shape->GetStorageShape();
    for (size_t i = 0; i < s.GetDimNum(); ++i) {
        if (s.GetDim(i) <= 0) {
            return false;
        }
    }
    return true;
}

inline int64_t Dim(const gert::StorageShape* shape, size_t idx)
{
    return shape->GetStorageShape().GetDim(idx);
}
} // namespace

ge::graphStatus TilingForCloudQuantLightningIndexer(gert::TilingContext* context)
{
    OP_CHECK_IF(
        context == nullptr, OPS_REPORT_VECTOR_INNER_ERR("CloudQuantLightningIndexer", "Tiling context is null."),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* qShape = context->GetInputShape(QLI_IN_QUERY);
    const gert::StorageShape* qsfShape = context->GetInputShape(QLI_IN_QUERY_SCALE);
    const gert::StorageShape* kShape = context->GetInputShape(QLI_IN_KEY);
    const gert::StorageShape* ksfShape = context->GetInputShape(QLI_IN_KEY_SCALE);
    const gert::StorageShape* wShape = context->GetInputShape(QLI_IN_WEIGHTS);
    OP_CHECK_IF(
        !ShapeValid(qShape) || !ShapeValid(qsfShape) || !ShapeValid(kShape) || !ShapeValid(ksfShape) ||
            !ShapeValid(wShape),
        OPS_LOG_E("CloudQuantLightningIndexer", "input shape is invalid"), return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OPS_LOG_E("CloudQuantLightningIndexer", "attrs is null"), return ge::GRAPH_FAILED);
    const int64_t* topkPtr = attrs->GetInt(QLI_ATTR_TOPK);
    const int64_t* maxSeqlenKPtr = attrs->GetInt(QLI_ATTR_MAX_SEQLEN_K);
    const int64_t* algorithmPtr = attrs->GetInt(QLI_ATTR_ALGORITHM);
    OP_CHECK_IF(
        topkPtr == nullptr || maxSeqlenKPtr == nullptr,
        OPS_LOG_E("CloudQuantLightningIndexer", "required attrs are null"), return ge::GRAPH_FAILED);
    const uint32_t algorithm = algorithmPtr == nullptr ? 0u : static_cast<uint32_t>(*algorithmPtr);
    OP_CHECK_IF(
        algorithm > 1u, OPS_LOG_E("CloudQuantLightningIndexer", "algorithm must be 0 (V11_2) or 1 (vgpt)"),
        return ge::GRAPH_FAILED);

    const uint32_t numQTokens = static_cast<uint32_t>(Dim(qShape, 0));
    const uint32_t numHeads = static_cast<uint32_t>(Dim(qShape, 1));
    const uint32_t headDimStorage = static_cast<uint32_t>(Dim(qShape, 2));
    const uint32_t numKvTokens = static_cast<uint32_t>(Dim(kShape, 0));
    const uint32_t topk = static_cast<uint32_t>(*topkPtr);
    uint32_t maxSeqlenK = static_cast<uint32_t>(*maxSeqlenKPtr);
    if (maxSeqlenK == 0) {
        maxSeqlenK = numKvTokens;
    }

    OP_CHECK_IF(
        numHeads != 32 || headDimStorage != 64,
        OPS_LOG_E(
            "CloudQuantLightningIndexer", "V11_2 expects MXFP4 H=32 D=128 (storage 64), got H=%u D=%u", numHeads,
            headDimStorage * 2u),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        topk == 0 || topk > 512, OPS_LOG_E("CloudQuantLightningIndexer", "topk must be in (0, 512]"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (topk % 16u) != 0, OPS_LOG_E("CloudQuantLightningIndexer", "topk must be a multiple of 16"),
        return ge::GRAPH_FAILED);
    // The vgpt select kernel keeps only topk=512 active rows and uses the
    // compact/online selection states; require the dense-tail Q>=128 path.
    OP_CHECK_IF(
        algorithm == 1u && (topk != 512u || numQTokens < 4u * QLI_CORE_NUM),
        OPS_LOG_E("CloudQuantLightningIndexer", "vgpt algorithm requires topk=512 and Q>=128"),
        return ge::GRAPH_FAILED);

    CloudQuantLightningIndexerTilingData tiling;
    tiling.set_numQTokens(numQTokens);
    tiling.set_numKvTokens(numKvTokens);
    tiling.set_numHeads(numHeads);
    tiling.set_headDim(headDimStorage * 2u);
    tiling.set_topk(topk);
    tiling.set_weightsStride(numHeads);
    tiling.set_outputValuesStride(topk);
    tiling.set_outputIndicesStride(topk);
    tiling.set_maxSeqlenK(maxSeqlenK);
    tiling.set_usedCoreNum(QLI_CORE_NUM);

    OP_CHECK_IF(
        context->GetRawTilingData() == nullptr,
        OPS_LOG_E("CloudQuantLightningIndexer", "raw tiling data is null"), return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(QLI_CORE_NUM);
    // 0: V11_2; 1: vgpt compact (KV<=8192, MAD_M=64); 2: vgpt long row (KV>8192, MAD_M=32).
    uint32_t tilingKey = 0u;
    if (algorithm == 1u) {
        tilingKey = numKvTokens <= 8192u ? 1u : 2u;
    }
    context->SetTilingKey(tilingKey);

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(
        workspaceSizes == nullptr, OPS_LOG_E("CloudQuantLightningIndexer", "workspace ptr is null"),
        return ge::GRAPH_FAILED);
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForCloudQuantLightningIndexer(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CloudQuantLightningIndexer)
    .Tiling(TilingForCloudQuantLightningIndexer)
    .TilingParse<CloudQuantLightningIndexerCompileInfo>(TilingPrepareForCloudQuantLightningIndexer);
} // namespace optiling
