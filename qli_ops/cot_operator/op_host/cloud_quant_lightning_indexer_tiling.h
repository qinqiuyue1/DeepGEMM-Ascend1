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
 * \file cloud_quant_lightning_indexer_tiling.h
 * \brief tiling data of cloud_quant_lightning_indexer (V11_2 dense MXFP4 QLI + topk)
 */
#ifndef CLOUD_QUANT_LIGHTNING_INDEXER_TILING_H
#define CLOUD_QUANT_LIGHTNING_INDEXER_TILING_H

#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "exe_graph/runtime/tiling_parse_context.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(CloudQuantLightningIndexerTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numQTokens);
TILING_DATA_FIELD_DEF(uint32_t, numKvTokens);
TILING_DATA_FIELD_DEF(uint32_t, numHeads);
TILING_DATA_FIELD_DEF(uint32_t, headDim);
TILING_DATA_FIELD_DEF(uint32_t, topk);
TILING_DATA_FIELD_DEF(uint32_t, weightsStride);
TILING_DATA_FIELD_DEF(uint32_t, outputValuesStride);
TILING_DATA_FIELD_DEF(uint32_t, outputIndicesStride);
TILING_DATA_FIELD_DEF(uint32_t, maxSeqlenK);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CloudQuantLightningIndexer, CloudQuantLightningIndexerTilingData)

struct CloudQuantLightningIndexerCompileInfo {};
} // namespace optiling

#endif // CLOUD_QUANT_LIGHTNING_INDEXER_TILING_H
