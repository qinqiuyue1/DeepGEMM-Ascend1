/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/library.h>
#include <torch/extension.h>
#include "function.h"

TORCH_LIBRARY(cloud_ops_turbo, m)
{
    m.def("cloud_mish(Tensor x) -> Tensor");
    m.def("rms_norm(Tensor x, Tensor gamma, float epsilon=0.000001) -> (Tensor y, Tensor rstd)");
    m.def(
        "cloud_grid_sampler2d_grad(Tensor grad, Tensor x, Tensor grid, int interpolation, int padding, bool align) -> "
        "(Tensor, Tensor)");
    m.def("cloud_rmsnorm_silu(Tensor x, Tensor weight, Tensor z, float? eps=None) -> Tensor");
    m.def("cloud_sparse_conv2d("
          "Tensor indices, "
          "int[] kernel_size, "
          "int[] stride, "
          "int[] padding, "
          "int out_channel, "
          "int[] outSpatialShape, "
          "int batch_size"
          ") -> (Tensor, Tensor)");
    m.def("cloud_to_sparse2d("
          "Tensor features, "
          "Tensor weight, "
          "Tensor unique_indices_offset, "
          "Tensor sorted_idx_to_former_indices, "
          "Tensor outidx_pair"
          ") -> (Tensor, Tensor)");
    m.def("cloud_unique_voxel("
          "Tensor voxels"
          ") -> (int,Tensor,Tensor,Tensor,Tensor)");
    m.def("cloud_scatter_max_v3(Tensor src, Tensor index, Tensor? out) -> Tensor");
    m.def("cloud_grid_sampler3d_grad(Tensor grad, Tensor x, Tensor grid, int interpolation, int padding, bool align) "
          "-> (Tensor, Tensor)");
    m.def("cloud_futr3d_target_single("
          "Tensor pos_inds, "
          "Tensor pos_assigned_gt_inds, "
          "Tensor pos_gt_bboxes, "
          "Tensor bbox_pred, "
          "Tensor gt_bboxes, "
          "Tensor gt_labels, "
          "int num_classes, "
          "int code_size, "
          "bool dist_loss_weight, "
          "bool has_train_label_weights, "
          "Tensor? train_label_weights=None"
          ") -> (Tensor, Tensor?, Tensor, Tensor)");
    m.def("cloud_dynamic_quant(Tensor x, Tensor? smooth_scales=None, Tensor? group_index=None, "
          "int? dst_type=2, bool? "
          "is_symmetrical=True, int? quant_mode=0, bool? transpose=False, Tensor? real_row=None) -> Tensor[]");
    m.def("cloud_dynamic_quant_backward(Tensor self) -> (Tensor, Tensor)");
    m.def("cloud_qr(Tensor a) -> (Tensor, Tensor)");
    m.def("cloud_block_quant_transpose(Tensor x, Tensor? xm=None, int? block_size=128, bool? is_query=False, float? "
          "sm_scale=0.0, int? dst_type=2, str? input_layout='BSND', Tensor? xv=None) -> Tensor[]");
    m.def("cloud_block_quant(Tensor x, Tensor? xm=None, int? block_size=128, bool? is_query=False, float? "
          "sm_scale=0.0, int? dst_type=2, str? input_layout='BNSD') -> Tensor[]");
    m.def("cloud_recompute_wu(Tensor k, Tensor v, Tensor A, Tensor beta, Tensor g, Tensor chunk_offsets, bool? "
          "transpose_beta=False, int? chunk_size=64) -> Tensor[]");
    m.def("cloud_solve_tril(Tensor a, Tensor chunk_offsets) -> Tensor");
    m.def("cloud_mega_moe(Tensor x, Tensor topk_idx, Tensor topk_weights, Tensor l1_weights, Tensor l2_weights, "
          "Tensor? shared_l1_weights=None, Tensor? shared_l2_weights=None, int num_shared_experts=0, "
          "float activation_clamp=7.0) -> (Tensor, Tensor)");
    m.def("cloud_solve_inv(Tensor x) -> Tensor");
    m.def("cloud_add_rms_norm_bias_dynamic_quant(Tensor x1, Tensor x2, Tensor gamma, Tensor? beta=None, float? "
          "epsilon=1e-8) -> (Tensor, Tensor, Tensor)");
    m.def("cloud_chunk_scaled_dot_kkt(Tensor k, Tensor beta, Tensor g_cumsum, Tensor chunk_offsets, "
          "int? chunk_size=64, bool? transpose_beta=False) -> Tensor");
    m.def("cloud_chunk_scaled_dot_kkt_v2(Tensor k, Tensor q, Tensor beta, Tensor g_cumsum, Tensor chunk_offsets, "
          "int? chunk_size=64) -> (Tensor, Tensor)");
    m.def("cloud_chunk_fwd_o(Tensor q, Tensor k, Tensor v, Tensor h, Tensor g, Tensor chunk_offsets, float? scale, "
          "int? chunk_size) -> Tensor");
    m.def("cloud_chunk_fwdo_v2(Tensor q, Tensor aqk, Tensor v, Tensor h, Tensor g, Tensor chunk_offsets, float? scale, "
          "int? chunk_size) -> Tensor");
    m.def("cloud_rmsnorm_rope(Tensor qkv, Tensor gamma1, Tensor gamma2, Tensor cos, Tensor sin, int numQueryHead, int "
          "numKeyHead, int headSize, float epsilon) -> (Tensor, Tensor, Tensor)");
    m.def("cloud_subm_sparse_conv2d(Tensor feature, Tensor indices, Tensor map1, Tensor map2, int[] kernel_size, int "
          "in_channels, int[] out_spatial_shape, int batch_size, float sparse_rate) -> (Tensor, Tensor)");
    m.def("cloud_swi_glu_dynamic_quant(Tensor x) -> Tensor[]");
    m.def("cloud_apply_rotary(Tensor(a!) x, Tensor cos, Tensor sin, Tensor? cumulativeSeqLens, Tensor? seqLenOffsets, "
          "bool "
          "isInterleaved, bool isInplace, bool isConjugate, int? maxSeqLen, int? seqLenOffset) -> Tensor");
    m.def("cloud_apply_rotary_backward(Tensor(a!) x, Tensor cos, Tensor sin, Tensor? cumulativeSeqLens, Tensor? "
          "seqLenOffsets, "
          "bool isInterleaved, bool isInplace, bool isConjugate, int? maxSeqLen, int? seqLenOffset) -> Tensor");
    m.def("cloud_dynamic_scatter(Tensor feats, Tensor coors, Tensor prefixSumPointPerVoxel, Tensor argsortCoor, "
          "int numVoxels, str reduceType) -> (Tensor, Tensor)");
    m.def("cloud_dynamic_scatter_grad(Tensor gradPointFeats, Tensor gradVoxelFeats, Tensor "
          "prefixSumPointPerVoxel, Tensor argsortCoor, Tensor compareMask, str reduceType) -> ()");
    m.def("cloud_causal_conv1d_update(Tensor x, Tensor weight, Tensor(a!) conv_state, "
          "                         Tensor? bias=None, "
          "                         Tensor? query_start_loc=None, "
          "                         Tensor? cache_indices=None, "
          "                         Tensor? num_accepted_tokens=None, "
          "                         int? activation_mode=None, "
          "                         int? pad_slot_id=None"
          ") -> Tensor");
    m.def("cloud_causal_conv1d_fn(Tensor x, Tensor weight, Tensor(a!) conv_state, "
          "                      Tensor? bias=None, "
          "                      Tensor? query_start_loc=None, "
          "                      Tensor? cache_indices=None, "
          "                      Tensor? initial_state_mode=None, "
          "                      int? activation_mode=None, "
          "                      int? pad_slot_id=None"
          ") -> Tensor");
    m.def("rms_norm_ext(Tensor x, Tensor gamma, float epsilon=0.000001) -> (Tensor y, Tensor rstd)");
    m.def("cloud_bev_pool_v1(Tensor feat, Tensor geom_feat, int b, int d, int h, int w, int c) -> Tensor");
    m.def("cloud_bev_pool_v1_grad(Tensor grad_out, Tensor geom_feat, int b, int d, int h, int w, int c) -> Tensor");
    m.def("cloud_bev_pool_v3(Tensor depth, Tensor feat, Tensor ranks_depth, Tensor ranks_feat, Tensor ranks_bev, int[] "
          "bev_feat_shape) -> Tensor");
    m.def("cloud_bev_pool_v3_grad(Tensor gradOut, Tensor depth, Tensor feat, Tensor ranksDepth, Tensor ranksFeat, "
          "Tensor ranksBev) -> (Tensor, Tensor)");
    m.def("cloud_grid_sample(Tensor input, Tensor grid, str mode, str padding_mode, bool align_corners) -> Tensor");
    m.def("cloud_hard_voxelize(Tensor points, float voxel_x, float voxel_y, float voxel_z, float x_min, float y_min, "
          "float z_min, float x_max, float y_max, float z_max, int max_points, int max_voxels) -> (Tensor, Tensor, "
          "Tensor, Tensor)");
    m.def("cloud_linalg_det(Tensor x, Tensor? out=None) -> Tensor");
    m.def("cloud_lu_solve(Tensor lu, Tensor piv, Tensor b, bool? left=True, bool? adjoint=False, Tensor? out=None) -> "
          "Tensor");
    m.def("cloud_multi_scale_deformable_attn(Tensor value, Tensor spatial_shapes, Tensor level_start_index, Tensor "
          "sampling_loc, Tensor attn_weight) -> Tensor");
    m.def("cloud_multi_scale_deformable_attn_grad(Tensor value, Tensor spatial_shapes, Tensor level_start_index, "
          "Tensor sampling_loc, Tensor attn_weight, Tensor grad_output) -> (Tensor, Tensor, Tensor)");
    m.def("cloud_unique_v3(Tensor input, bool sorted=True, bool return_inverse=False, bool return_counts=False) -> "
          "(Tensor, Tensor, Tensor, Tensor)");
    m.def("cloud_unique_voxel_v2(Tensor voxels) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("cloud_refline_head_get_target_single("
          "Tensor bboxPred, "
          "Tensor gtBboxes, "
          "Tensor ptsPred, "
          "Tensor gtLabels, "
          "Tensor posAssignedGtInds, "
          "Tensor posInds, "
          "Tensor gtShiftsPts, "
          "Tensor gtRoutesVecsValid, "
          "Tensor posGtBboxes, "
          "int routeClassNum, "
          "Tensor? orderIndex"
          ") -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("cloud_quant_batch_matmul(Tensor x1, Tensor x2, Tensor scale, Tensor? offset=None,"
          "Tensor? bias=None, Tensor? pertoken_scale=None, Tensor? actual_size=None, int output_dtype=None)"
          " -> Tensor");
    m.def("cloud_matmul(Tensor x1, Tensor x2, Tensor? bias=None, Tensor? offset_w=None, Tensor? actual_size=None,"
          "bool? transpose_x1=False, bool? transpose_x2=False, int? offset_x=0, int? dtype=None) -> Tensor");
    m.def("cloud_transpose_batch_mat_mul(Tensor x1, Tensor x2, Tensor? bias=None, Tensor? scale=None,"
          "int[]? perm_x1=None, int[]? perm_x2=None, int[]? perm_y=None, int? batch_split_factor=1)"
          " -> Tensor");
    m.def("cloud_transpose_batch_mat_mul_backward(Tensor self) -> (Tensor, Tensor)");
    m.def("cloud_sparse_inverse_conv3d(Tensor features, Tensor origin_indices, Tensor unique_indices_offset, Tensor "
          "sorted_idx_to_former_indices, int[] kernel_size, int in_channels) -> Tensor");
    m.def("cloud_sparse_matmul(Tensor features,Tensor weight, Tensor unique_indices_offset, Tensor "
          "sorted_idx_to_former_indices, Tensor outidx_pair) -> (Tensor, Tensor)");
    m.def("cloud_subm_sparse_conv2d_with_matmul(Tensor feature, Tensor weight, Tensor indices, Tensor indicesOffset, "
          "Tensor "
          "map1, Tensor map2, int[] kernel_size, int in_channels, int out_channels, int[] out_spatial_shape, int "
          "batch_size, int with_key) -> (Tensor, Tensor)");
    m.def("cloud_scatter_mean(Tensor src, Tensor indices, Tensor? out=None, int? dim=None, int? dim_size=None)"
          " -> (Tensor out, Tensor count)");
    m.def("cloud_norm_silu(Tensor hidden, Tensor weight, int blockSize, float eps) -> Tensor[]");
    m.def(
        "cloud_norm_silu_grad(Tensor gradOutput, Tensor siluInput, Tensor hidden, Tensor weight, Tensor variance, int "
        "blockSize) -> Tensor[]");
    m.def("cloud_split_rms_mrope_gate(Tensor qkv, Tensor q_gamma, Tensor k_gamma, Tensor rope_cos_sin, Tensor "
          "position, int q_head_num, int "
          "k_head_num, int head_dim) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("cloud_nms_rotated(Tensor boxes, float iou_threshold) -> (Tensor, Tensor)");
    m.def("cloud_sparse_inverse_conv3d_with_matmul(Tensor features,Tensor weight, Tensor origin_indices, Tensor "
          "unique_indices_offset, Tensor sorted_idx_to_former_indices) -> Tensor");
    m.def("cloud_sparse_inverse_conv3d_grad(Tensor features, Tensor weight, Tensor grad_out_features, Tensor "
          "unique_indices_offset, Tensor "
          "sorted_idx_to_former_indices) -> (Tensor, Tensor)");
    m.def("cloud_batch_norm(Tensor x, Tensor weight, Tensor bias, Tensor? running_mean=None, Tensor? running_var=None,"
          "bool? is_training=False, float? momentum=0.1, float? epsilon=1e-5) -> Tensor[]");
    m.def("cloud_batch_norm_grad(Tensor grad_output, Tensor input, Tensor weight, Tensor? running_mean, Tensor? "
          "running_var, Tensor save_mean, Tensor save_invstd, bool? is_training, float? epsilon, bool[3] "
          "output_mask) -> Tensor[]");
    m.def("cloud_compute_slot_mapping("
          "Tensor query_start_loc, "
          "Tensor positions, "
          "Tensor block_table, "
          "Tensor(a!) slot_mapping, "
          "int num_tokens, "
          "int max_num_tokens, "
          "int block_table_stride, "
          "int block_size, "
          "int total_cp_world_size, "
          "int total_cp_rank, "
          "int cp_kv_cache_interleave_size, "
          "int pad_id"
          ") -> ()");
    m.def("cloud_split_l2norm(Tensor qkv, int nk, int nv, float? eps=1e-6) -> Tensor[]");
    m.def("cloud_chunk_gated_delta_rule_fwd_h(Tensor k, Tensor w, Tensor u, Tensor g, Tensor? initial_state, Tensor? "
          "cu_seqlens, Tensor? chunk_indices, bool? output_final_state=False, int? chunk_size=64) -> (Tensor, Tensor, "
          "Tensor)");
    m.def("cloud_grouped_matmul_swiglu_quant_v2(Tensor x, Tensor[] weight, Tensor[] weight_scale, Tensor x_scale,"
          "Tensor group_list, *, Tensor? smooth_scale=None, Tensor[]? weight_assist_matrix=None, Tensor? bias=None,"
          "int? dequant_mode=0, int? dequant_dtype=0, int? quant_mode=0, int? quant_dtype=1, int? group_list_type=0,"
          "int[]? tuning_config=None, int? x_dtype=0, int? weight_dtype=0, int? weight_scale_dtype=0,"
          "int? x_scale_dtype=0) -> (Tensor, Tensor)");
    m.def("cloud_nms3d_filter(Tensor boxes, float threshold) -> (Tensor, Tensor)");
    m.def("cloud_ingroup_inds(Tensor group_inds) -> Tensor");
    m.def("cloud_recurrent_gated_delta_rule(Tensor mixed_qkv, Tensor(a!) state, Tensor beta, "
          "Tensor actual_seq_lengths, Tensor ssm_state_indices, Tensor g, int nk, int nv, float scale, "
          "Tensor? num_accepted_tokens=None) -> Tensor");
    m.def("cloud_recurrent_gated_delta_rule_functional(Tensor mixed_qkv, Tensor state, Tensor beta, "
          "Tensor actual_seq_lengths, Tensor ssm_state_indices, Tensor g, int nk, int nv, float scale, "
          "Tensor? num_accepted_tokens=None) -> Tensor[]");
    m.def("cloud_max_pool2d(Tensor x, int kernel_size=3, int stride=2, int padding=1) -> Tensor");
    m.def("cloud_group_norm_silu(Tensor x, Tensor gamma, Tensor beta, int numGroups, float eps) -> Tensor[]");
    m.def("linalg.solve_triangular(Tensor A, Tensor B, bool upper, bool? left=True, bool? unitriangular=False) -> "
          "Tensor");
    m.def("cloud_conv2d(Tensor x, Tensor weight, Tensor? bias, int[] stride, int[] "
          "padding, int[] dilation, bool "
          "transposed, int groups) -> Tensor ");
    m.def("cloud_conv2d_backward(Tensor grad_output, Tensor x, Tensor weight, "
          "int[]? bias_sizes_opt, int[] stride, "
          "int[] padding, int[] dilation, bool transposed, int[] output_padding, "
          "int groups, bool[3] output_mask) -> "
          "Tensor []");
    m.def("cloud_lightning_indexer(Tensor query, Tensor key, Tensor weights, "
          "Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_key, "
          "Tensor block_table, *, str? layout_query='TND', str? layout_key='PA_BSND', "
          "int? sparse_count=2048, int? sparse_mode=3, "
          "int? pre_tokens=9223372036854775807, int? next_tokens=9223372036854775807, "
          "bool? return_value=False) -> (Tensor[])");
    m.def("cloud_quant_lightning_indexer(Tensor query, Tensor query_scale, Tensor key, Tensor key_scale, "
          "Tensor weights, Tensor cu_seq_len_k_start, Tensor cu_seq_len_k_end, *, "
          "int? topk=512, int? max_seqlen_k=0, bool? return_values=True, "
          "int? algorithm=0) -> (Tensor[])");
    m.def("cloud_quant_lightning_v2(Tensor query, Tensor query_scale, Tensor key, Tensor key_scale, "
          "Tensor weights, Tensor cu_seq_len_k_start, Tensor cu_seq_len_k_end, "
          "int? topk=512, int? max_seqlen_k=0) -> Tensor[]");
    m.def("cloud_fused_gdn_gating(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float? beta=1.0, float? "
          "threshold=20.0) -> Tensor[]");
    m.def("sage_attention(Tensor q, Tensor k, Tensor v, int num_heads, "
          "Tensor? atten_mask=None, int[]? actual_seq_lengths=None, int[]? actual_seq_lengths_kv=None, "
          "Tensor? deq_scale1=None, Tensor? deq_scalek=None, float? scale_value=0.0, int? pre_tokens=214748647, "
          "int? next_tokens=0, str? input_layout='BNSD', int? num_key_value_heads=0, int? sparse_mode=0, "
          "int? inner_precise=1) -> Tensor");
    m.def("cloud_dcnv3(Tensor input, Tensor offset, Tensor mask, int[] kernel_size, int[] stride, int[] padding, "
          "int[] dilation, int groups, int group_channels, float offset_scale=1.0) -> Tensor");
    m.def("cloud_conv_bn_eval(Tensor running_var, Tensor bias_on_the_fly, Tensor bn_weight, Tensor bn_bias, Tensor "
          "running_mean, Tensor weight_on_the_fly, float eps=1e-6) -> Tensor");
    m.def("cloud_boxes_overlap_bev(Tensor boxes_a, Tensor boxes_b, int format_flag, "
          "int unit_flag, bool clockwise, int mode_flag, bool aligned, float margin) -> Tensor");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("cloud_mish", &CloudMishImplNpu, "cloud_mish");
    m.def("rms_norm", &CloudRmsNormImplNpu, "rms norm");
    m.def("cloud_grid_sampler2d_grad", &CloudGridSampler2dGradImplNpu, "cloud_grid_sampler2d_grad");
    m.def("cloud_rmsnorm_silu", &CloudRmsnormSiluNpu, "cloud_rmsnorm_silu");
    m.def("cloud_sparse_conv2d", &CloudSparseConv2dImplNpu, "cloud_sparse_conv2d");
    m.def("cloud_to_sparse2d", &CloudToSparse2dImplNpu, "cloud_to_sparse2d");
    m.def("cloud_unique_voxel", &CloudUniqueVoxelImplNpu, "cloud_unique_voxel");
    m.def("cloud_scatter_max_v3", &CloudScatterMaxV3ImplNpu, "cloud_scatter_max_v3");
    m.def("cloud_grid_sampler3d_grad", &CloudGridSampler3dGradImplNpu, "cloud_grid_sampler3d_grad");
    m.def("cloud_futr3d_target_single", &CloudFutr3dTargetSingleImplNpu, "cloud_futr3d_target_single");
    m.def("cloud_dynamic_quant", &CloudDynamicQuantImplAutograd, "cloud_dynamic_quant");
    m.def("cloud_qr", &CloudQrImplNpu, "cloud_qr");
    m.def("cloud_block_quant_transpose", &CloudBlockQuantTransposeImplNpu, "cloud_block_quant_transpose");
    m.def("cloud_block_quant", &CloudBlockQuantImplNpu, "cloud_block_quant");
    m.def("cloud_recompute_wu", &CloudRecomputeWuImplNpu, "cloud_recompute_wu");
    m.def("cloud_solve_tril", &CloudSolveTrilImplNpu, "cloud_solve_tril");
    m.def("cloud_solve_inv", &CloudSolveInvImplAutograd, "cloud_solve_inv");
    m.def(
        "cloud_add_rms_norm_bias_dynamic_quant", &CloudAddRmsNormBiasDynamicQuantImplNpu,
        "cloud_add_rms_norm_bias_dynamic_quant");
    m.def("cloud_chunk_scaled_dot_kkt", &CloudChunkScaledDotKKTImplNpu, "cloud_chunk_scaled_dot_kkt");
    m.def("cloud_chunk_scaled_dot_kkt_v2", &CloudChunkScaledDotKktV2ImplNpu, "cloud_chunk_scaled_dot_kkt_v2");
    m.def("cloud_chunk_fwd_o", &CloudChunkFwdOImplNpu, "cloud_chunk_fwd_o");
    m.def("cloud_chunk_fwdo_v2", &CloudChunkFwdoV2ImplNpu, "cloud_chunk_fwdo_v2");
    m.def("cloud_rmsnorm_rope", &CloudRmsnormRopeImplNpu, "cloud_rmsnorm_rope");
    m.def("cloud_subm_sparse_conv2d", &CloudSubmSparseConv2dImplNpu, "cloud_subm_sparse_conv2d");
    m.def("cloud_swi_glu_dynamic_quant", &CloudSwiGluDynamicQuantNpu, "cloud_swi_glu_dynamic_quant");
    m.def("cloud_apply_rotary", &CloudApplyRotaryImplAutograd, "cloud_apply_rotary");
    m.def("cloud_dynamic_scatter", &CloudDynamicScatterImplNpu, "cloud dynamic scatter");
    m.def("cloud_dynamic_scatter_grad", &CloudDynamicScatterGradImplNpu, "cloud dynamic scatter grad");
    m.def("cloud_causal_conv1d_update", &CloudCausalConv1dUpdateImplNpu, "cloud_causal_conv1d_update");
    m.def("cloud_causal_conv1d_fn", &CloudCausalConv1dFnImplNpu, "cloud_causal_conv1d_fn");
    m.def("rms_norm_ext", &CloudRmsNormExtImplNpu, "rms norm ext");
    m.def("cloud_bev_pool_v1", &CloudBevPoolV1ImplNpu, "cloud_bev_pool_v1");
    m.def("cloud_bev_pool_v1_grad", &CloudBevPoolV1GradImplNpu, "cloud_bev_pool_v1_grad");
    m.def("cloud_bev_pool_v3", &CloudBevPoolV3ImplNpu, "cloud_bev_pool_v3");
    m.def("cloud_bev_pool_v3_grad", &CloudBevPoolV3GradImplNpu, "cloud_bev_pool_v3_grad");
    m.def("cloud_grid_sample", &CloudGridSampleImplNpu, "cloud_grid_sample");
    m.def("cloud_hard_voxelize", &CloudHardVoxelizeImplNpu, "cloud_hard_voxelize");
    m.def("cloud_linalg_det", &CloudLinalgDetImplNpu, "cloud_linalg_det");
    m.def("cloud_lu_solve", &CloudLuSolveImplNpu, "cloud_lu_solve");
    m.def(
        "cloud_multi_scale_deformable_attn", &CloudMultiScaleDeformableAttnImplNpu,
        "cloud_multi_scale_deformable_attn");
    m.def(
        "cloud_multi_scale_deformable_attn_grad", &CloudMultiScaleDeformableAttnGradImplNpu,
        "cloud_multi_scale_deformable_attn_grad");
    m.def(
        "cloud_unique_v3", &CloudUniqueV3ImplNpu, "cloud_unique_v3", py::arg("input"),
        py::arg("sorted").noconvert() = true, py::arg("return_inverse").noconvert() = false,
        py::arg("return_counts").noconvert() = false);
    m.def("cloud_unique_voxel_v2", &CloudUniqueVoxelV2ImplNpu, "cloud_unique_voxel_v2");
    m.def(
        "cloud_refline_head_get_target_single", &CloudReflineHeadGetTargetSingleImplNpu,
        "cloud_refline_head_get_target_single");
    m.def("cloud_quant_batch_matmul", &CloudQuantBatchMatmulV3ImplNpu, "cloud_quant_batch_matmul");
    m.def("cloud_matmul", &CloudMatMulImplNpu, "cloud_matmul");
    m.def("cloud_transpose_batch_mat_mul", &CloudTransposeBatchMatMulAutograd, "cloud_transpose_batch_mat_mul");
    m.def("cloud_unique_mapping", &CloudUniqueMappingImplNpu, "cloud_unique_mapping");
    m.def("cloud_unique_voxel_dim", &CloudUniqueVoxelDimImplNpu, "cloud_unique_voxel_dim");
    m.def("cloud_sparse_inverse_conv3d", &CloudSparseInverseConv3dImplNpu, "cloud_sparse_inverse_conv3d");
    m.def("cloud_sparse_matmul", &CloudSparseMatmulImplNpu, "cloud_sparse_matmul");
    m.def(
        "cloud_subm_sparse_conv2d_with_matmul", &CloudSubmSparseConv2dWithMatmulImplNpu,
        "cloud_subm_sparse_conv2d_with_matmul");
    m.def("cloud_scatter_mean", &CloudScatterMeanImplNpu, "cloud scatter mean");
    m.def("cloud_norm_silu", &CloudNormSiluImplAutograd, "cloud_norm_silu");
    m.def("cloud_split_rms_mrope_gate", &CloudSplitRmsMropeGateImplNpu, "cloud_split_rms_mrope_gate");
    m.def("cloud_nms_rotated", &CloudNmsRotatedImplNpu, "cloud_nms_rotated");
    m.def(
        "cloud_sparse_inverse_conv3d_with_matmul", &CloudSparseInverseConv3dWithMatmulImplNpu,
        "cloud_sparse_inverse_conv3d_with_matmul");
    m.def("cloud_sparse_inverse_conv3d_grad", &CloudSparseInverseConv3dGradImplNpu, "cloud_sparse_inverse_conv3d_grad");
    m.def("cloud_batch_norm", &CloudBatchNormAutograd, "cloud batch norm");
    m.def("cloud_compute_slot_mapping", &CloudComputeSlotMappingImplNpu, "cloud_compute_slot_mapping");
    m.def("cloud_split_l2norm", &CloudSplitL2normNpu, "cloud_split_l2norm");
    m.def(
        "cloud_chunk_gated_delta_rule_fwd_h", &CloudChunkGatedDeltaRuleFwdHImplNpu,
        "cloud_chunk_gated_delta_rule_fwd_h");
    m.def(
        "cloud_grouped_matmul_swiglu_quant_v2", &CloudGroupedMatmulSwigluQuantV2ImplNpu,
        "cloud_grouped_matmul_swiglu_quant_v2");
    m.def("cloud_nms3d_filter", &CloudNms3dFilterImplNpu, "cloud_nms3d_filter");
    m.def("cloud_ingroup_inds", &CloudIngroupIndsImplNpu, "cloud_ingroup_inds");
    m.def("cloud_recurrent_gated_delta_rule", &CloudRecurrentGatedDeltaRuleImplNpu, "cloud_recurrent_gated_delta_rule");
    m.def(
        "cloud_recurrent_gated_delta_rule_functional", &CloudRecurrentGatedDeltaRuleImplFunctional,
        "cloud_recurrent_gated_delta_rule_functional");
    m.def("sage_attention", &SageAttentionImplNpu, "sage_attention");
    m.def("cloud_max_pool2d", &CloudMaxPool2dImplNpu, "cloud_max_pool2d");
    m.def("cloud_group_norm_silu", &CloudGroupNormSiluImplNpu, "cloud_group_norm_silu");
    py::module_ linalg = m.def_submodule("linalg");
    linalg.def("solve_triangular", &CloudSolveTriangularAutograd, "solve_triangular");

    m.def("cloud_conv2d", &CloudConv2DImplAutograd, "cloud_conv2d");
    m.def("cloud_lightning_indexer", &CloudLightningIndexerImplNpu, "cloud_lightning_indexer");
    m.def("cloud_quant_lightning_indexer", &CloudQuantLightningIndexerImplNpu,
          py::arg("query"), py::arg("query_scale"), py::arg("key"), py::arg("key_scale"),
          py::arg("weights"), py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"),
          py::arg("topk") = 512, py::arg("max_seqlen_k") = 0, py::arg("return_values") = true,
          py::arg("algorithm") = 0, "cloud_quant_lightning_indexer");
    m.def(
        "cloud_quant_lightning_v2", &CloudQuantLightningV2ImplNpu, "cloud_quant_lightning_v2",
        py::arg("query"), py::arg("query_scale"), py::arg("key"), py::arg("key_scale"), py::arg("weights"),
        py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("topk") = 512,
        py::arg("max_seqlen_k") = 0);
    m.def("cloud_fused_gdn_gating", &CloudFusedGdnGatingImplNpu, "cloud_fused_gdn_gating");
    m.def("cloud_dcnv3", &CloudDcnv3ImplNpu, "cloud_dcnv3 deformable convolution v3");
    m.def("cloud_conv_bn_eval", &CloudConvBnEvalImplNpu, "cloud_conv_bn_eval");
    m.def("cloud_boxes_overlap_bev", &CloudBoxesOverlapBevImplNpu, "cloud_boxes_overlap_bev");
    m.def("cloud_mega_moe", &CloudMegaMoeImplNpu, "cloud_mega_moe");
}
