/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in
 * the root of the software repository for the full text of the License.
 */
/*!
 * \file cloud_quant_lightning_indexer_proto.h
 * \brief graph prototype of CloudQuantLightningIndexer
 */
#ifndef OPS_TRANSFORMER_CLOUD_QUANT_LIGHTNING_INDEXER_PROTO_H_
#define OPS_TRANSFORMER_CLOUD_QUANT_LIGHTNING_INDEXER_PROTO_H_
#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Fused MXFP4 QLI scoring + streaming TopK (V11_2 dense path).
*
* @par Inputs:
* @li query: packed MXFP4 query, uint8 [T, H, D/2].
* @li query_scale: int16 [T*H, D/64] packed column-major (stride(0)=1).
* @li key: packed MXFP4 key, uint8 [S2, D/2].
* @li key_scale: int16 [S2, D/64] packed column-major (stride(0)=1).
* @li weights: bfloat16 [T, H].
* @li cu_seq_len_k_start: int32 [T].
* @li cu_seq_len_k_end: int32 [T].
*
* @par Outputs:
* @li topk_indices: int32 [T, topk].
* @li topk_values: bfloat16 [T, topk].
*
* @par Attributes:
* @li topk: Optional int, default 512, must be a multiple of 16 and <= 512.
* @li max_seqlen_k: Optional int, default 0 (use key dim0).
* @li return_values: Optional bool, default true.
*
* @par Third-party framework compatibility:
* New operator CloudQuantLightningIndexer.
*/
REG_OP(CloudQuantLightningIndexer)
    .INPUT(query, TensorType({DT_UINT8}))
    .INPUT(query_scale, TensorType({DT_INT16}))
    .INPUT(key, TensorType({DT_UINT8}))
    .INPUT(key_scale, TensorType({DT_INT16}))
    .INPUT(weights, TensorType({DT_BF16}))
    .INPUT(cu_seq_len_k_start, TensorType({DT_INT32}))
    .INPUT(cu_seq_len_k_end, TensorType({DT_INT32}))
    .OUTPUT(topk_indices, TensorType({DT_INT32}))
    .OUTPUT(topk_values, TensorType({DT_BF16}))
    .ATTR(topk, Int, 512)
    .ATTR(max_seqlen_k, Int, 0)
    .ATTR(return_values, Bool, true)
    .ATTR(algorithm, Int, 0)
    .OP_END_FACTORY_REG(CloudQuantLightningIndexer)
} // namespace ge

#endif // OPS_TRANSFORMER_CLOUD_QUANT_LIGHTNING_INDEXER_PROTO_H_
