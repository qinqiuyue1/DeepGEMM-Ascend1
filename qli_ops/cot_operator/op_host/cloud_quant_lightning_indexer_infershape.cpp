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
 * \file cloud_quant_lightning_indexer_infershape.cpp
 * \brief shape/dtype inference of cloud_quant_lightning_indexer
 */
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "../../../common/inc/error_util.h"

using namespace ge;

namespace ops {
namespace {
constexpr uint32_t QLI_IN_QUERY = 0;
constexpr uint32_t QLI_IN_WEIGHTS = 4;
constexpr uint32_t QLI_ATTR_TOPK = 0;
} // namespace

static ge::graphStatus InferShapeCloudQuantLightningIndexer(gert::InferShapeContext* context)
{
    OP_CHECK_IF(
        context == nullptr, OP_LOGE("CloudQuantLightningIndexer", "InferShapeContext is nullptr!"),
        return ge::GRAPH_FAILED);
    const gert::Shape* qShape = context->GetInputShape(QLI_IN_QUERY);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    OP_CHECK_IF(
        qShape->GetDimNum() != 3,
        OP_LOGE(context, "query must be [T, H, D/2] for packed MXFP4, got %zu dims", qShape->GetDimNum()),
        return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* topk = attrs->GetInt(QLI_ATTR_TOPK);
    OP_CHECK_NULL_WITH_CONTEXT(context, topk);

    gert::Shape* idxShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxShape);
    gert::Shape* valShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, valShape);

    idxShape->SetDimNum(2);
    idxShape->SetDim(0, qShape->GetDim(0));
    idxShape->SetDim(1, *topk);
    *valShape = *idxShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeCloudQuantLightningIndexer(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(
        context == nullptr, OP_LOGE("CloudQuantLightningIndexer", "InferDataTypeContext is nullptr!"),
        return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CloudQuantLightningIndexer)
    .InferShape(InferShapeCloudQuantLightningIndexer)
    .InferDataType(InferDataTypeCloudQuantLightningIndexer);
} // namespace ops
