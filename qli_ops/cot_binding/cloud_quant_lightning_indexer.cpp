/**
 * cloud_quant_lightning_indexer 绑定(host 优化版):
 * - 手动展开 EXEC_NPU_CMD, 去掉宏内每次的 InitHugeMem 等查询
 * - 输入 at::Tensor 的 aclTensor descriptor 按张量身份缓存
 *   (key: data_ptr + sizes + strides + dtype; 输入不变 → 命中)
 * - GetWorkspaceSize 仍每次调(tiling+executor 由 CANN 框架管理, 不能跨调用复用)
 */
#include <torch/extension.h>
#include <unordered_map>
#include "pytorch_npu_helper.hpp"
using namespace at;
using tensor_list = std::vector<at::Tensor>;

namespace {

struct AclTensorKey {
    void* ptr;
    c10::SmallVector<int64_t, 5> sizes;
    c10::SmallVector<int64_t, 5> strides;
    int64_t dtype;
};

// 简化 key 哈希: ptr + dtype + sizes
inline bool KeyEq(const at::Tensor& t, const AclTensorKey& k)
{
    return t.data_ptr() == k.ptr && static_cast<int64_t>(t.scalar_type()) == k.dtype &&
           t.sizes().equals(k.sizes) && t.strides().equals(k.strides);
}

// cache: 由 data_ptr 索引(冲突概率忽略; 命中时逐字段校验)
std::unordered_map<void*, std::pair<AclTensorKey, aclTensor*>> g_desc_cache;

inline aclTensor* CachedConvertType(const at::Tensor& t)
{
    if (!t.defined()) {
        return nullptr;
    }
    void* p = t.data_ptr();
    auto it = g_desc_cache.find(p);
    if (it != g_desc_cache.end() && KeyEq(t, it->second.first)) {
        return it->second.second;
    }
    if (it != g_desc_cache.end()) {
        // 同地址但属性变了: 释放旧 descriptor 后重建
        auto destroyFn = GET_OP_API_FUNC(aclDestroyTensor);
        if (destroyFn) {
            destroyFn(it->second.second);
        }
        g_desc_cache.erase(it);
    }
    aclTensor* desc = ConvertType(t);
    AclTensorKey key{p, c10::SmallVector<int64_t, 5>(t.sizes().begin(), t.sizes().end()),
                    c10::SmallVector<int64_t, 5>(t.strides().begin(), t.strides().end()),
                    static_cast<int64_t>(t.scalar_type())};
    g_desc_cache.emplace(p, std::make_pair(key, desc));
    return desc;
}

} // namespace

tensor_list CloudQuantLightningIndexerImplNpu(
    const at::Tensor& query, const at::Tensor& query_scale, const at::Tensor& key, const at::Tensor& key_scale,
    const at::Tensor& weights, const at::Tensor& cu_seq_len_k_start, const at::Tensor& cu_seq_len_k_end,
    c10::optional<int64_t> topk, c10::optional<int64_t> max_seqlen_k, c10::optional<bool> return_values,
    c10::optional<int64_t> algorithm)
{
    TORCH_CHECK(query.defined() && query.dim() == 3, "query must be [T, H, D/2]");
    TORCH_CHECK(key.defined() && key.dim() == 2, "key must be [S2, D/2]");
    TORCH_CHECK(weights.defined() && weights.dim() == 2, "weights must be [T, H]");

    const int64_t topk_val = topk.value_or(512);
    const int64_t max_seqlen_k_val = max_seqlen_k.value_or(0);
    const bool return_values_val = return_values.value_or(true);
    const int64_t algorithm_val = algorithm.value_or(0);

    const int64_t num_q_tokens = query.size(0);
    at::SmallVector<int64_t, 4> out_size = {num_q_tokens, topk_val};
    at::Tensor topk_indices = at::empty(out_size, torch::TensorOptions().dtype(torch::kInt32).device(query.device()));
    at::Tensor topk_values =
        at::empty(out_size, torch::TensorOptions().dtype(torch::kBFloat16).device(query.device()));

    // ---- 手动展开 EXEC_NPU_CMD(aclnnCloudQuantLightningIndexer, ...) ----
    static const auto getWorkspaceSizeFuncAddr =
        GetOpApiFuncAddr("aclnnCloudQuantLightningIndexerGetWorkspaceSize");
    static const auto opApiFuncAddr = GetOpApiFuncAddr("aclnnCloudQuantLightningIndexer");
    TORCH_CHECK(getWorkspaceSizeFuncAddr != nullptr && opApiFuncAddr != nullptr,
                "aclnnCloudQuantLightningIndexer api not found");

    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    uint64_t workspace_size = 0;
    uint64_t* workspace_size_addr = &workspace_size;
    aclOpExecutor* executor = nullptr;
    aclOpExecutor** executor_addr = &executor;

    // 输入描述符走缓存; 输出张量每次新建(内容每次都要新写)
    aclTensor* q_desc = CachedConvertType(query);
    aclTensor* qsf_desc = CachedConvertType(query_scale);
    aclTensor* k_desc = CachedConvertType(key);
    aclTensor* ksf_desc = CachedConvertType(key_scale);
    aclTensor* w_desc = CachedConvertType(weights);
    aclTensor* ks_desc = CachedConvertType(cu_seq_len_k_start);
    aclTensor* ke_desc = CachedConvertType(cu_seq_len_k_end);
    aclTensor* idx_desc = ConvertType(topk_indices);
    aclTensor* val_desc = ConvertType(topk_values);

    // GetWorkspaceSize(tiling + executor 构建, 框架要求每次)
    auto wsFn = reinterpret_cast<int (*)(const aclTensor*, const aclTensor*, const aclTensor*,
        const aclTensor*, const aclTensor*, const aclTensor*, const aclTensor*, int64_t, int64_t, bool, int64_t,
        const aclTensor*, const aclTensor*, uint64_t*, aclOpExecutor**)>(getWorkspaceSizeFuncAddr);
    auto ws_status = wsFn(q_desc, qsf_desc, k_desc, ksf_desc, w_desc, ks_desc, ke_desc,
                          topk_val, max_seqlen_k_val, return_values_val, algorithm_val, idx_desc, val_desc,
                          workspace_size_addr, executor_addr);
    TORCH_CHECK(ws_status == 0, "GetWorkspaceSize failed: ", aclGetRecentErrMsg());

    void* workspace_addr = nullptr;
    if (workspace_size != 0) {
        at::TensorOptions options = at::TensorOptions(torch_npu::utils::get_npu_device_type());
        auto workspace_tensor = at::empty({workspace_size}, options.dtype(at::kByte));
        workspace_addr = const_cast<void*>(workspace_tensor.storage().data());
    }

    // 执行(kernel 异步投递)
    auto runFn = reinterpret_cast<int (*)(void*, uint64_t, aclOpExecutor*, const aclrtStream)>(opApiFuncAddr);
    auto api_ret = runFn(workspace_addr, workspace_size, executor, acl_stream);
    TORCH_CHECK(api_ret == 0, "aclnnCloudQuantLightningIndexer failed: ", aclGetRecentErrMsg());

    // 输出 descriptor 由 executor 持有引用, 此处只释放本轮新建的两个
    auto destroyFn = GET_OP_API_FUNC(aclDestroyTensor);
    if (destroyFn) {
        destroyFn(idx_desc);
        destroyFn(val_desc);
    }

    tensor_list ret = {topk_indices, topk_values};
    return ret;
}

TORCH_LIBRARY_IMPL(cloud_ops_turbo, PrivateUse1, m)
{
    m.impl("cloud_quant_lightning_indexer", &CloudQuantLightningIndexerImplNpu);
}
