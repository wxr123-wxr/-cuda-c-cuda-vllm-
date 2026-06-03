# Phase 11A 设计：Llama 兼容主线

阶段文档命名日：2026-05-08

适用范围：`mytrue_vllm/`

阶段主题：在保持 `Phase 10A` 已有 packed-prefill / paged attention / specialized-kernel 能力不回退的前提下，为工程补齐 `Llama` 架构兼容能力，并为后续 `CUDA Graph` 阶段预留稳定边界。

## 1. 当前状态与核心缺口

截至 `Phase 10A`，工程已经具备：

- `Qwen2.5-0.5B-Instruct` 的真实权重加载与单机推理主链路
- `PagedKVCache`、`chunked prefill`、`continuous batching`
- `serial|group|cuda` 三条 packed-prefill 执行路径
- `baseline|auto|specialized` 的 packed paged attention CUDA kernel mode
- 完整的 trace、JSON、benchmark、focused tests 收口

但当前代码结构仍然明显偏向单模型族实现：

- `ModelRunner` 直接持有 `QwenModel`
- `weight_loader` 只提供 `QwenWeights` / `LoadQwenWeights(...)`
- `DecoderLayer::Load(...)` 直接接收 `QwenLayerWeights`
- `LoadModelConfig(...)` 只解析通用数值字段，没有显式模型族语义

这意味着当前工程虽然已经是一个“高性能 Qwen 推理原型”，但距离项目描述中的“兼容 Llama 与 Qwen 架构”仍有真实缺口。

因此，下一阶段最重要的事情不是继续追求更激进的 kernel 融合，而是先把：

- `模型族兼容性`
- `主链路抽象边界`
- `Llama 最小可验证支持`

补齐到可以诚实写进项目描述、并且可回归验证的状态。

## 2. 为什么先做 Llama，而不是先做 CUDA Graph 或整层 fused

当前有三个候选方向：

- `Llama` 兼容
- `CUDA Graph`
- 整层 `fused`

它们的重要程度并不相同。

### 方案 A：先做 Llama 兼容

优点：

- 直接补齐项目描述里已经明确写出的能力
- 修复“工程现状”和“简历叙事”之间最大的结构性缺口
- 能推动当前 `Qwen-only` 代码走向更健康的模型族边界
- 为后续 `CUDA Graph`、更深的 kernel 优化提供更稳定的抽象层

缺点：

- 需要触碰 `ModelRunner`、`weight_loader`、模型接口边界
- 不是最直接的吞吐优化项

### 方案 B：先做 CUDA Graph

优点：

- 更快增强“高性能推理框架”的性能故事
- 和当前已观察到的 launch-bound 场景非常契合

缺点：

- 项目描述中的 `Llama` 兼容缺口仍然保留
- 如果在 `Qwen-only` 结构上先做 graph capture，后面再抽象模型族时容易返工

### 方案 C：直接做整层 fused

优点：

- 技术上最激进，理论性能上限最高

缺点：

- 风险最高
- 当前工程还没有完成 `Llama` 兼容和 `CUDA Graph` 基础
- 极易把现有正确性链路、trace 语义和可回归性一并打散

## 3. 推荐结论

推荐采用：

- `Phase 11A`：先做 `Llama` 兼容
- `Phase 11B`：再做 `CUDA Graph`
- `整层 fused` 暂不纳入当前阶段

理由很明确：

1. `Llama` 是项目描述中已经承诺的能力，优先级最高。
2. `CUDA Graph` 是值得做的性能强化项，但更适合作为兼容性补齐之后的下一步。
3. 整层 `fused` 更适合作为后续性能冲顶阶段，而不是当前最近一步。

本设计文档只覆盖 `Phase 11A`。

## 4. Phase 11A 目标

`Phase 11A` 的目标不是泛化出一个“支持任意 HuggingFace 模型”的大而全框架，而是在当前 repo 现实基础上，完成以下可验证结果：

- 工程能识别 `Qwen` 与 `Llama` 两类模型族
- `ModelRunner` / `GPUWorker` / `LLMEngine` 主链路不再硬编码依赖 `QwenModel`
- 为 `Llama` 提供一条与当前 `Qwen` 等价的最小推理主链路
- 保持现有 paged attention、packed-prefill、specialized kernel、batch trace 语义不回退
- 对 `Llama` 提供最小可回归测试和最小真实或 toy fixture 验证

换句话说，`Phase 11A` 完成后，仓库应从：

- “一个针对 Qwen 深度优化的推理原型”

推进到：

- “一个兼容 Qwen 与 Llama 两类 decoder-only 架构、并已具备 Phase 10A packed attention specialized-kernel 能力的轻量推理引擎”

## 5. 非目标

`Phase 11A` 明确不包含：

- quantization
- multi-GPU
- 整层 fused
- CUDA Graph capture / replay
- 新的顶层 packed-prefill execution backend
- 为所有 Llama 变体做大规模兼容矩阵
- 对外宣称完整复现简历中的最终吞吐数字

这一步只解决“兼容性主线”和“模型族边界”。

## 6. 设计方案

### 6.1 方案对比

#### 方案 1：在现有 `QwenModel` / `weight_loader` 里直接塞 `Llama` 分支

做法：

- 在 `QwenModel::Load(...)` 内部根据 `config.json` 分支处理
- 在 `LoadQwenWeights(...)` 里兼容 `Llama` 命名
- 保持 `ModelRunner` 继续直接持有 `QwenModel`

优点：

- 改动看起来最少

缺点：

- 语义错误，`QwenModel` 会变成事实上的“万能模型类”
- 会持续污染类型边界
- 后续 `CUDA Graph`、测试矩阵、trace 解释都会变得更绕

不推荐。

#### 方案 2：建立最小模型族抽象，`Qwen` 和 `Llama` 并行实现

做法：

- 引入一个面向 runtime 的统一模型接口
- 保留 `QwenModel`
- 新增 `LlamaModel`
- `ModelRunner` 只依赖抽象接口，不再直接依赖 `QwenModel`
- 两个模型共享尽可能多的底层层实现、KV cache、attention kernel、trace 链路

优点：

- 边界清晰
- 能兼容当前工程规模
- 为后续 `CUDA Graph` 留出稳定接口

缺点：

- 需要做一轮接口抽象和权重类型整理

推荐。

#### 方案 3：直接抽成“大一统 DecoderOnlyModel”

做法：

- 把 `QwenModel` 重构成完全通用的 `DecoderOnlyModel`
- 用大量配置驱动差异

优点：

- 长远看最统一

缺点：

- 当前阶段风险过高
- 抽象过早，很容易把具体差异隐藏成模糊的“配置魔法”

当前阶段不推荐。

### 6.2 推荐方案

采用 `方案 2`：

- 做一层最小模型族抽象
- `Qwen` 与 `Llama` 平行存在
- 共享 `DecoderLayer`、KV cache、attention kernel、scheduler、trace、benchmark
- 将模型族差异限制在：
  - `config.json` 解析
  - 权重命名映射
  - 外层模型装配

## 7. 架构设计

### 7.1 引入模型族语义

建议在 `ModelConfig` 中引入显式模型族字段，例如：

```cpp
enum class ModelFamily : std::int32_t {
  kUnknown = 0,
  kQwen = 1,
  kLlama = 2,
};
```

`LoadModelConfig(...)` 不再只负责读取数值配置，还负责识别模型族。识别信号优先来自：

- `config.json` 的 `model_type`
- 或 `architectures`

推荐语义：

- `qwen2` / `Qwen2ForCausalLM` -> `kQwen`
- `llama` / `LlamaForCausalLM` -> `kLlama`

如果识别不到，则 fail-closed，而不是静默按 `Qwen` 走。

### 7.2 建立统一模型接口

建议引入一个 runtime 侧抽象接口，例如：

```cpp
class CausalLMModel {
 public:
  virtual ~CausalLMModel() = default;
  virtual void Load(const std::string& model_dir) = 0;
  virtual ModelStepOutput ForwardPrefillArgmax(...) = 0;
  virtual ModelStepOutput ForwardPrefillChunkArgmax(...) = 0;
  virtual std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmax(...) = 0;
  virtual std::vector<ModelStepOutput> ForwardPackedPrefillGroupArgmaxDevice(...) = 0;
  virtual ModelStepOutput ForwardDecodeArgmax(...) = 0;
  virtual const ModelConfig& config() const = 0;
};
```

然后：

- `QwenModel` 实现该接口
- `LlamaModel` 实现该接口
- `ModelRunner` 持有 `std::unique_ptr<CausalLMModel>`

这样做的关键收益是：

- `ModelRunner`、`GPUWorker`、`LLMEngine` 不需要知道“当前到底是 Qwen 还是 Llama”
- packed-prefill、paged attention、specialized kernel 的上层 orchestration 可以保持不变

### 7.3 权重类型与加载边界

当前 `QwenWeights` / `QwenLayerWeights` 命名已经说明它们不是长期通用边界。

推荐做法不是“强行让 `QwenWeights` 同时装 Llama”，而是拆成：

- 共享的 `DecoderLayerWeights`
- `QwenWeights`
- `LlamaWeights`
- 对应的独立 loader：
  - `LoadQwenWeights(...)`
  - `LoadLlamaWeights(...)`

其中共享层权重应至少覆盖：

- `input_norm`
- `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`
- `post_attention_norm`
- `gate_proj`
- `up_proj`
- `down_proj`

原因是当前 `DecoderLayer` 的数学结构对 `Qwen` 和 `Llama` 高度共通，而差异更多体现在：

- tensor 命名
- 某些 bias 是否存在
- 外层 embedding / final norm / lm_head 装配

### 7.4 模型层复用策略

推荐尽量复用现有：

- `DecoderLayer`
- `PagedKVCache` / `ContinuousKVCache`
- `PagedAttention`
- packed-prefill 三条执行路径
- Phase 10A specialized kernel dispatch

`Phase 11A` 不应该为了支持 `Llama` 去复制一套 attention kernel 或 KV cache 实现。

这一步的核心原则是：

- 模型族差异在“装配层”
- 核心算子链路继续共用

## 8. Llama 与 Qwen 差异处理原则

`Phase 11A` 不追求覆盖所有细枝末节差异，而是优先处理当前最关键、最常见、最影响主链路正确性的几类差异：

### 8.1 config 识别差异

要支持：

- `model_type`
- `architectures`
- `num_attention_heads`
- `num_key_value_heads`
- `rope_theta`
- `rms_norm_eps`

并确保 `Llama` 配置不会被误识别为 `Qwen`。

### 8.2 权重命名差异

要支持 `Llama` 的常见 HuggingFace safetensors 键命名：

- `model.embed_tokens.weight`
- `model.layers.{i}.self_attn.q_proj.weight`
- `model.layers.{i}.self_attn.k_proj.weight`
- `model.layers.{i}.self_attn.v_proj.weight`
- `model.layers.{i}.self_attn.o_proj.weight`
- `model.layers.{i}.input_layernorm.weight`
- `model.layers.{i}.post_attention_layernorm.weight`
- `model.layers.{i}.mlp.gate_proj.weight`
- `model.layers.{i}.mlp.up_proj.weight`
- `model.layers.{i}.mlp.down_proj.weight`
- `model.norm.weight`
- `lm_head.weight`

### 8.3 bias 处理差异

当前 `Qwen` 路径已经允许 `q_proj_bias` / `k_proj_bias` / `v_proj_bias` 可选存在。

这对 `Llama` 是有利的，因为标准 `Llama` 通常没有这些 bias。

因此 `Phase 11A` 的原则应是：

- 保持 bias 字段可选
- 不因 `Llama` 无 bias 而复制另一套 decoder layer

### 8.4 RoPE 与 attention 差异

`Phase 11A` 默认假设：

- 当前 repo 的 RoPE、attention、KV head/group 逻辑已经足以支撑首版 `Llama` 主链路

如果实际接入时发现有细节差异，则优先做：

- 小范围配置化
- 或局部 family-aware 分支

而不是立刻重写算子链。

## 9. 数据流设计

`Phase 11A` 后的加载与执行流程建议变成：

1. `LoadModelConfig(config.json)` 读取配置并识别 `ModelFamily`
2. `ModelRunner::Load(model_dir)` 根据 `ModelFamily` 创建具体模型实例
3. 具体模型实例调用对应的权重 loader
4. 共享 `DecoderLayer` 与底层 CUDA / paged / packed-prefill 链路完成执行
5. 上层 `GPUWorker` / `LLMEngine` / CLI / trace / benchmark 不感知模型族差异

这条链路的关键是：

- 模型族判断只发生在加载期
- 推理运行期尽量保持统一

## 10. 错误处理与 fail-closed 约束

`Phase 11A` 应延续当前工程一贯的 fail-closed 风格。

至少应保证以下行为：

- `config.json` 无法识别模型族 -> 明确报错
- `Llama` 缺失关键 tensor -> 明确报错
- tensor shape 与 `ModelConfig` 不一致 -> 明确报错
- 当前仅实现首版 `Llama` 兼容时，不支持的变体 -> 明确报错

不允许：

- 静默把 `Llama` 当成 `Qwen`
- 静默 fallback 到错误的权重映射

## 11. 测试策略

`Phase 11A` 至少要补齐三层测试。

### 11.1 配置与加载测试

目标：

- 验证 `ModelFamily` 识别正确
- 验证 `LoadLlamaWeights(...)` 的键映射和 shape 基本正确

推荐：

- 新增最小 `toy_llama` fixture
- 新增 config/loader 单测

### 11.2 运行链路测试

目标：

- 单请求 prefill / decode 能跑通
- batch path 不因模型族抽象而回退
- packed-prefill、trace、JSON 语义继续保持

推荐：

- 复制现有 `toy_qwen` 的最小测试模式，新增 `toy_llama`
- 至少覆盖：
  - `ModelRunner`
  - `GPUWorker`
  - `LLMEngine`

### 11.3 Python integration 与参考对齐

目标：

- 对 `Llama` 做最小端到端正确性验证

推荐：

- 新增一个小型 `Llama` integration case
- 若真实模型太重，可优先用 toy fixture 或超小 HF Llama 变体

`Phase 11A` 不要求对所有主流 Llama 变体做大矩阵回归，但至少需要一条可信的端到端样例。

## 12. 成功标准

当以下条件满足时，可认为 `Phase 11A` 完成：

- `Qwen` 现有 focused tests 全部保持通过
- `Llama` 模型族可被正确识别
- 至少一条 `Llama` 单请求主链路跑通
- 至少一条 `Llama` batch 或 trace 路径回归通过
- 现有 Phase 10A packed-prefill / specialized-kernel 功能对 `Qwen` 不回退
- README / docs / summary 能诚实写出“兼容 Qwen 与 Llama 架构”

## 13. 与 Phase 11B 的衔接

`Phase 11A` 完成后，再进入 `Phase 11B: CUDA Graph` 会更稳。

原因是：

- 到那时 runtime 的模型族边界已经稳定
- `CUDA Graph` 可以只关注 capture/replay 的形状与执行路径约束
- 不必在 graph 引入后再重构模型抽象

因此 `Phase 11A` 的收口目标不是“性能数字最大化”，而是：

- 先把模型族兼容性和系统边界做扎实
- 为 `CUDA Graph` 阶段打基础

## 14. 阶段边界总结

`Phase 11A` 完成后，我们应能诚实地说：

- 该工程已从 `Qwen-only` 原型，推进为 `Qwen + Llama` 双模型族兼容的轻量推理引擎
- `Phase 10A` 的 specialized packed attention kernel 能力继续保留
- runtime / scheduler / paged KV / packed-prefill / trace / benchmark 体系没有因模型族扩展而回退

但仍不能说：

- 已完成 `CUDA Graph`
- 已完成整层 `fused`
- 已完成 quantization
- 已完成 multi-GPU
- 已完整复现简历中的所有最终性能结论
