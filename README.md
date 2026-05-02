# Neuronpedia + 开源 SAE 权重

> **目标**: 学会使用 Neuronpedia 平台，加载 GPT-4 SAE 及各种开源 SAE 权重
> **覆盖模型**: Llama 3, Qwen 3, DeepSeek V4, Gemma 4 + GPT-4

---

## 学习路线

### Phase 1: Neuronpedia 基础

[Neuronpedia](https://www.neuronpedia.org/) 是开放的 SAE 特征浏览器：
- 浏览数百万个 SAE 特征
- 自动生成特征解释
- 查看最大激活示例

```python
# Neuronpedia API — 直接查询特征
import requests

# 获取特征信息
resp = requests.get(
    "https://neuronpedia.org/api/feature/gpt2-small/8-res-jb/1234"
)
feature_data = resp.json()
print(feature_data["explanations"])
```

### Phase 2: 通过 SAELens 加载 Neuronpedia SAE

```python
from sae_lens import SAE

# SAELens 内置的 Neuronpedia 链接
sae, cfg_dict, sparsity = SAE.from_pretrained(
    release="gpt2-small-res-jb",
    sae_id="blocks.8.hook_resid_pre",
)

# Neuronpedia URL 格式:
# https://neuronpedia.org/{model}/{layer}-{sae_set}/{feature_id}
# 例如: https://neuronpedia.org/gpt2-small/8-res-jb/1234
```

### Phase 3: 加载各大模型的开源 SAE

#### LlamaScope (Llama 3)
```python
sae = SAE.from_pretrained(
    release="llama-scope-8b",
    sae_id="blocks.12.hook_resid_post",
    device="cuda",
)
```

#### Gemma Scope (Gemma 2/3)
```python
sae = SAE.from_pretrained(
    release="gemma-scope-2-9b-pt-res",
    sae_id="blocks.12.hook_resid_post",
)
```

#### QwenScope (Qwen 3)
```python
sae = SAE.from_pretrained(
    release="qwen-scope-8b",
    sae_id="blocks.12.hook_resid_post",
)
```

#### DeepSeek SAE
```python
sae = SAE.from_pretrained(
    release="deepseek-r1-sae",
    sae_id="blocks.12.hook_resid_post",
)
```

### Phase 4: GPT-4 SAE（OpenAI）

OpenAI 论文 [Scaling and Evaluating Sparse Autoencoders](https://cdn.openai.com/papers/sparse-autoencoders.pdf):
- 训练了 **16M latent** SAE on GPT-4
- 权重**未开源**（截至2026）
- 但可以通过 Neuronpedia **浏览已公开的特征**

替代方案：使用 GPT-2 Small / Gemma 2 的 SAE 权重学习方法论

### Phase 5: 开源 SAE 权重汇总

| 套件 | 模型 | SAE 宽度 | 层 | 来源 |
|------|------|---------|-----|------|
| **Gemma Scope 2** | Gemma 3 4B/12B/27B | 16k-262k | 全部 | `google/gemma-scope-2` |
| **Gemma Scope** | Gemma 2 2B/9B/27B | 16k-1M | 全部 | `google/gemma-scope` |
| **LlamaScope** | Llama 3.1 8B | 32k-131k | 全部 | `fnlp/Llama3_1-8B-Base-LXA` |
| **QwenScope** | Qwen 3 系列 | 32k-128k | 全部 | `Qwen/SAE-Res` |
| **DeepSeek SAE** | DeepSeek R1 系列 | 多种 | 部分 | `deepseek_r1` conversion |
| **OpenAI SAE** | GPT-4 | 16M | N/A | ⚠️ 仅论文 |
| **GPT-2 SAE** | GPT-2 Small | 多种 | 全部 | `jbloom/GPT2-Small` |

---

## Neuronpedia 开源项目

Neuronpedia 本身是**开源**的：
```bash
git clone https://github.com/hijohnnylin/neuronpedia.git
```

- 代码: https://github.com/hijohnnylin/neuronpedia
- 官网: https://www.neuronpedia.org/
- Colab: [neuronpedia_explorer.ipynb](https://colab.research.google.com/github/Nix07/neural-mechanics-web/blob/main/labs/week2/neuronpedia_explorer.ipynb)
