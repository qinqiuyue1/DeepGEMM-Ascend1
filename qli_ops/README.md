# QLI 算子族迁移说明（qqy_qli 分支）

本分支迁移三个已在 129（Ascend950DT, CANN 9.2.0）验证过的 QLI（Quant Lightning Indexer）
实现，均处理 fp4 打包输入（H=32, D=128, topk=512, causal ke）：

## 1. v11_2（`qli_ops/deep_gemm/include/deep_gemm/QuantLightningIndexerV11*.hpp`）
- dense MXFP4 QLI + 流式 topk（小池 1880/行 + warm 窗口 5120 + 高频 rebuild）
- API 入口：`qli_ops/csrc/apis/attention.hpp` 的 `fp8_fp4_mqa_logits_topk_v11`
- 验证结论（vs deep_gemm 原版同源）：kernel 逐位同速（S1=4K 六档 ratio 0.999-1.000），
  精度 8×2048 / 128×8192 / 128×32768 / S1=4K 全七档 max_diff=0.0000、idx_equal=100%

## 2. v20（同目录 `QuantLightningIndexerV20Paged.hpp` + V12/V14 头）
- V20 paged 变体（V12 stream + V12 topk 配套），流式 gate（采样/warm 列）+ append + finalize
- API 入口：`fp8_fp4_mqa_logits_topk_v14`（双 launch：主 kernel + rescan）
- 验证结论（42 档 kernel 口径）：全面快于未融合（最大 -56% @32K×4K），大 N 档与未融合持平

## 3. vgpt(values)（`qli_ops/cot_operator/op_kernel/qli_vgpt/`）
- 三路径自适应（紧凑整行 / 在线 1536 池 / 8192 双 bank）+ 硬件累积直方图
- 同时带出 cot 标准算子壳（op_graph/op_host/op_kernel + tiling 三段）与
  torch 绑定（`qli_ops/cot_binding/`，含 host 优化版 aclTensor 缓存）
- 验证结论（42 档 kernel 口径）：全档无一输给未融合（最大 -75% @32K×4K），
  精度 7/7 max_diff=0.000000

## 目录结构
```
qli_ops/
├── deep_gemm/include/deep_gemm/QuantLightningIndexer*.hpp   ← V11/V12/V13/V14/V20 内核全家（含 .bak_exact 可忽略）
├── csrc/apis/attention.hpp                                   ← v11/v14/v20 的 host API 入口
├── cot_operator/                                             ← cot 仓标准算子版（v11_2 内核 + vgpt(values)）
│   ├── CMakeLists.txt / op_graph / op_host（tiling 三段）
│   └── op_kernel/{qli_v11/, qli_vgpt/, cloud_quant_lightning_indexer.cpp}
└── cot_binding/                                              ← torch 绑定（registration + host 优化版绑定）
```

## 注意
- `cot_operator/op_kernel/compat/` 的 deep_gemm 兼容层头未随本次打包（体积原因），
  编译 cot 版时需从 deep_gemm include 树（本仓 main 分支即有）自行 include
- 测量口径与全部数据：`ssh129/mega_v25/三版kernel耗时42档_20261215.xlsx`
- 迁移指南（含坑清单）：`ssh129/mega_v25/DeepSeek算子迁移cot仓指南.md`
