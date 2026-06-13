# SFT Training Data Generation Pipeline

自动化SFT训练数据生成系统，支持数学推理和工具调用两个场景。

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 设置API Key

```bash
export OPENAI_API_KEY="your-api-key"
# 如果使用兼容API（如vLLM、DeepSeek等）
export OPENAI_API_BASE="https://your-api-endpoint/v1"
```

### 运行

```bash
# 生成数学推理数据（默认10000条）
python main.py --scenario math --target 10000

# 生成工具调用数据
python main.py --scenario tool_calling --target 10000

# 使用自定义模型和并发数
python main.py --scenario math --model deepseek-chat --concurrency 30 --target 5000

# 从断点续传
python main.py --scenario math --checkpoint-dir checkpoints
```

### 全部参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--scenario` | math | 场景：math / tool_calling |
| `--target` | 10000 | 目标数据量 |
| `--concurrency` | 20 | 最大并发数 |
| `--model` | gpt-4o | 生成用模型 |
| `--api-base` | OpenAI | API地址 |
| `--output-dir` | output | 输出目录 |
| `--checkpoint-dir` | checkpoints | 断点目录 |
| `--augmentation-ratio` | 0.3 | 增强数据占比 |
| `--dedup-threshold` | 0.95 | 去重相似度阈值 |
| `--seed` | 42 | 随机种子 |

## 项目结构

```
datapipeline/
├── main.py                    # 入口文件
├── config.py                  # 全局配置
├── pipeline.py                # 主流水线编排
├── requirements.txt
├── prompts/
│   ├── math_prompts.py        # 数学推理prompt
│   └── tool_calling_prompts.py # 工具调用prompt
├── generators/
│   ├── base.py                # 生成器基类
│   ├── math_generator.py      # 数学数据生成器
│   ├── tool_calling_generator.py # 工具调用生成器
│   └── augmentor.py           # 数据增强模块
├── quality/
│   └── checker.py             # 质检+去重+难度平衡
├── utils/
│   └── api_client.py          # 异步API客户端
├── output/                    # 生成结果
└── checkpoints/               # 断点文件
```

## 流水线架构

```
┌────────────────────────────────────────────────────────────┐
│                     Pipeline Orchestrator                    │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  Phase 1: Seed Generation (70%)                            │
│  ┌──────────┐    ┌──────────┐    ┌──────────────────┐    │
│  │ Prompt   │───▶│ Async    │───▶│ Quality Checker  │    │
│  │ Builder  │    │ API x20  │    │ (format/answer/  │    │
│  └──────────┘    └──────────┘    │  length/dedup)   │    │
│                                   └──────────────────┘    │
│                                            │               │
│  Phase 2: Augmentation (30%)               ▼               │
│  ┌──────────────────────────┐    ┌──────────────────┐    │
│  │ Rewrite / Upgrade        │───▶│ Quality Checker  │    │
│  │ (change nums/scenario)   │    │ (same pipeline)  │    │
│  └──────────────────────────┘    └──────────────────┘    │
│                                            │               │
│  Phase 3: Output                           ▼               │
│  ┌──────────────────────────────────────────────────┐    │
│  │ Shuffle → Split (8:1:1) → JSON → Quality Report  │    │
│  └──────────────────────────────────────────────────┘    │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

## 质检逻辑

### 格式校验
- `<think>...</think>` 标签完整性
- `<answer>...</answer>` 标签完整性
- 数学场景：answer必须包含数值
- 工具调用场景：必须包含 `<tool_call>` 标签

### 答案验证（数学场景）
- 提取推理链中的计算步骤
- 用Python子进程执行验证最终答案的一致性
- 5秒超时保护

### 去重
- 使用text-embedding-3-small生成embedding
- FAISS IndexFlatIP做余弦相似度检索
- 阈值0.95以上判定为重复

### 难度平衡
- 实时监控easy/medium/hard比例
- 动态调整生成请求的难度参数
- 目标：各难度33%均匀分布

## 输出格式

### Alpaca格式（兼容LLaMA-Factory、Firefly等框架）

```json
[
  {
    "instruction": "小明有5个苹果，小红给了他3个，后来他吃了2个。请问小明现在有几个苹果？",
    "input": "",
    "output": "<think>\n第一步：小明初始有5个苹果\n第二步：小红给了3个，5+3=8个\n第三步：吃了2个，8-2=6个\n</think>\n<answer>6</answer>"
  }
]
```

### 输出文件
- `output/math_train.json` - 训练集 (80%)
- `output/math_val.json` - 验证集 (10%)
- `output/math_test.json` - 测试集 (10%)
- `output/math_report.json` - 质量报告

## 成本估算

### 按GPT-4o计费 (2024价格)

| 指标 | 数值 |
|------|------|
| 每条数据平均input tokens | ~500 |
| 每条数据平均output tokens | ~800 |
| 质检通过率（预估） | ~60% |
| 实际需生成数量 | ~16,700条 |
| 增强数据API调用 | ~5,000次 |
| Embedding调用 | ~16,700次 |

**Token消耗估算：**

| 项目 | Input Tokens | Output Tokens | 费用(USD) |
|------|-------------|---------------|-----------|
| Seed生成 (batch=5) | 500×3,340次=1.67M | 800×5×3,340次=13.4M | $2.50 + $40.10 |
| 增强生成 | 800×5,000次=4M | 800×5,000次=4M | $10.00 + $12.00 |
| Embedding | 200×16,700次=3.34M | - | $0.07 |
| **合计** | ~9M | ~17.4M | **~$64.67** |

> 注：以上基于GPT-4o ($2.50/1M input, $10/1M output) + text-embedding-3-small ($0.02/1M tokens)

### 使用开源模型（如DeepSeek-V3）可降低至 ~$5-10

### 降低成本建议
1. 使用更便宜的模型（DeepSeek-V3、Qwen2.5-72B等）
2. 提高batch_size（每次生成更多条）
3. 调低augmentation_ratio
4. 先用小规模测试质检通过率，优化prompt后再大规模生成

## 断点续传

系统每生成100条数据自动保存checkpoint：
- `checkpoints/checkpoint_meta.json` - 进度元数据
- `checkpoints/checkpoint_data.jsonl` - 已通过质检的数据

重新运行相同命令即可从断点恢复。

## 扩展

### 添加新场景
1. 在 `prompts/` 下创建新的prompt文件
2. 在 `generators/` 下创建对应的generator类（继承BaseGenerator）
3. 在 `config.py` 中添加scenario选项
4. 在 `pipeline.py` 中注册新generator

### 自定义质检规则
在 `quality/checker.py` 的 `check_item` 方法中添加新的检查逻辑。
