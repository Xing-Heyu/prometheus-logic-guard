# Prometheus LogicGuard - 项目指南

## 项目概述

Prometheus LogicGuard 是一个**可插拔的 Transformer 逻辑质控插件**，用于检测和修正 AI 生成文本中的逻辑矛盾。

**核心特点：**
- 非侵入式设计，不修改主模型代码/权重
- 神经符号混合架构（规则引擎 + 语义向量 + 对抗验证）
- 多专家并行会诊系统
- 经验记忆与持续学习能力
- 双引擎异步处理，支持流式生成场景

---

## 系统架构

### 核心处理流程

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         LogicGuard.inspect(text)                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 1: Intuition Check                                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  IntuitionChannel                                                    │   │
│  │  ├── SemanticEncoder (384-dim vector)                               │   │
│  │  ├── ExperienceMemory (JSON Store + numpy Index)                    │   │
│  │  └── Vector Search (cosine similarity)                              │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                    similarity > 0.85? → Return immediately                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 2: Certainty Grading                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  CertaintyGrader                                                     │   │
│  │  ├── Phase 1: Hard Rule Matching (CommonsenseKB)                    │   │
│  │  └── Phase 2: Soft Judgment (Discriminator + ReflectionLoop)        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                    Certainty: Verified / Speculative / Unknown              │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 3: Meta-Cognitive Routing                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  MetaCognitiveRouter                                                 │   │
│  │  ├── Category Vectors (6 domains)                                    │   │
│  │  ├── Keyword Boost (config-driven)                                   │   │
│  │  └── Softmax Normalization (temp=0.3)                                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                    Route to: Physics / Geography / Emotion / Logic          │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 4: Parallel Expert Consultation                                       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  ParallelConsultationEngine (ThreadPoolExecutor, max_workers=4)      │   │
│  │  ├── NSPhysicsExpert (edibility, flammability, freezability, etc.)  │   │
│  │  ├── NSGeographyExpert (location, distance, motion feasibility)      │   │
│  │  ├── NSEmotionExpert (contradictory emotions, social norms)          │   │
│  │  └── NSLogicExpert (time order, causal logic)                        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                    Weighted Voting Arbitration                               │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 5: Adversarial Validation                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  AdversarialLoop                                                     │   │
│  │  ├── CounterfactualGenerator (replace entity, add context, reverse) │   │
│  │  ├── NeuralSymbolicHiveInspector (re-inspect with all experts)      │   │
│  │  └── Arbitration (score >= 0.5 → APPROVED)                          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                    Generate Corrections (if APPROVED)                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STAGE 6: Experience Storage                                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  ExperienceWriter                                                    │   │
│  │  ├── JSONL Archive (weekly files)                                    │   │
│  │  ├── Pickle Snapshot (fast load)                                     │   │
│  │  └── Index Update (semantic + inverted)                              │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
                            InspectionResult
```

---

## 目录结构

```
prometheus_guard/
├── __init__.py              # 全局Encoder单例 + 公共API导出
├── guard.py                 # 核心编排器 LogicGuard
├── schemas.py               # 数据结构定义
├── config.py                # 配置加载器
├── config.yaml              # 全局配置文件
├── encoder.py               # 语义编码器 + 判别器
├── router.py                # 元认知路由器 + 并行会诊引擎
├── certainty.py             # 认知边界标记器
├── commonsense.py           # 常识知识库
├── adversarial.py           # 对抗循环 + 反事实生成器
├── signals.py               # 双引擎系统 + 信号队列
├── reflection.py            # Reflexion风格反思循环
├── self_play.py             # 自博弈训练数据生成
├── evolution.py             # DGM风格进化循环
├── exceptions.py            # 自定义异常
├── logger.py                # 日志系统
├── py.typed                 # 类型提示标记
│
├── experts/                 # 专家系统模块
│   ├── __init__.py
│   ├── base.py              # 专家基类 NeuralSymbolicExpert
│   ├── physics.py           # 物理常识专家
│   ├── geography.py         # 地理空间专家
│   ├── emotion.py           # 情感心理专家
│   └── logic.py             # 形式逻辑专家
│
├── memory/                  # 记忆系统模块
│   ├── __init__.py
│   ├── core.py              # 经验条目、记忆库、直觉通道、终身学习器
│   ├── indexer.py           # 语义索引器 + 倒排索引
│   ├── retriever.py         # 经验检索器
│   ├── writer.py            # 经验写入器
│   └── cleaner.py           # 经验清理器
│
└── data/                    # 数据文件
    ├── physics_rules.yaml       # 物理规则
    ├── geography_rules.yaml     # 地理规则 + 距离数据库
    ├── emotion_rules.yaml       # 情感规则
    ├── logic_rules.yaml         # 逻辑规则
    ├── router_keywords.json     # 路由关键词
    ├── semantic_conflicts.json  # 不可能概念
    ├── entities.json            # 已知实体
    ├── relations.json           # 已知关系
    └── commonsense_cache.json   # ConceptNet缓存
```

---

## 核心类说明

### 1. LogicGuard (guard.py)

主入口类，编排所有组件。

```python
class LogicGuard:
    def __init__(self, config_path=None, memory_dir=None, verbose=False)
    def inspect(self, text: str) -> Dict              # 核心检查接口
    def intercept(self, token: str, context="")       # 流式拦截接口
    def get_growth_report(self) -> Dict               # 获取成长报告
    def trigger_evolution(self) -> Dict               # 触发自进化
    def generate_self_play_data(self, num_pairs=500)  # 生成训练数据
```

### 2. MetaCognitiveRouter (router.py)

元认知路由器，负责分配专家。

```python
class MetaCognitiveRouter:
    def __init__(self, encoder, config)
    def route_and_dispatch(self, text, certainty_info) -> List[ExpertJudgment]
    
class ParallelConsultationEngine:
    def __init__(self, experts, config)
    def parallel_consult(self, text, routed_experts) -> List[ExpertJudgment]
```

### 3. NeuralSymbolicExpert (experts/base.py)

专家基类，所有领域专家继承此类。

```python
class NeuralSymbolicExpert:
    def __init__(self, name, domain, rules_path, encoder, config)
    def inspect(self, text: str) -> ExpertJudgment
    def _rule_based_inspect(self, text) -> List[Issue]
    def _semantic_inspect(self, text) -> List[Issue]
    def query_other_expert(self, expert_name, query) -> Any
```

### 4. CertaintyGrader (certainty.py)

认知边界标记器，判断陈述的确定性。

```python
class CertaintyGrader:
    def grade(self, text, entities, relations) -> CertaintyInfo
    def _hard_rule_phase(self, text, entities, relations) -> CertaintyInfo
    def _soft_judgment_phase(self, text, certainty_info) -> CertaintyInfo
```

### 5. AdversarialLoop (adversarial.py)

对抗验证循环，生成和验证修正。

```python
class AdversarialLoop:
    def run(self, text, issues, experts) -> AdversarialResult
    def _generate_counterfactuals(self, text, issues) -> List[Counterfactual]
    def _arbitrate(self, proposals) -> ArbitrationResult

class CounterfactualGenerator:
    def generate(self, text, issues) -> List[Counterfactual]
```

### 6. ExperienceMemory (memory/core.py)

经验记忆系统核心。

```python
class ExperienceMemory:
    def __init__(self, storage_dir, config)
    def store(self, entry: ExperienceEntry)
    def retrieve_similar(self, text, top_k=5) -> List[ExperienceEntry]
    def get_high_value_samples(self, n=10) -> List[ExperienceEntry]

class IntuitionChannel:
    def check_intuition(self, text) -> Optional[InspectionResult]

class LifelongLearner:
    def __init__(self, guard, config)
    def start_background_learning(self)
    def replay_experiences(self, batch_size=5)
```

### 7. DualEngineSystem (signals.py)

双引擎异步系统，支持流式处理。

```python
class DualEngineSystem:
    def __init__(self, config)
    def start(self)
    def stop(self)
    def process_fragment(self, fragment) -> Optional[InterceptSignal]

class MainEngine:
    def process(self, text) -> str

class SubEngine:
    def analyze_async(self, text)
    def send_signal(self, signal_type, message, confidence, suggested_fix=None)
```

---

## 配置说明

### config.yaml

```yaml
routing:
  complexity_threshold: 0.3    # 触发检查的复杂度阈值
  top_k_experts: 3             # 咨询的专家数量
  min_expert_score: 0.05       # 激活专家的最低分数

adversarial:
  score_threshold: 0.5         # 批准修正的阈值
  num_proposals: 3             # 修正提案数量
  collaboration_max_rounds: 3  # 跨专家通信轮数

discriminator:
  reliability_threshold: 0.5   # 需要二次意见的阈值

intuition:
  threshold: 0.85              # 直觉模式的相似度阈值
  min_similarity: 0.3          # 检索的最低相似度

memory:
  tune_check_interval: 10      # 学习检查间隔（秒）
  min_experiences_for_tune: 3  # 调优前的最小经验数
  tune_batch_size: 5           # 学习批次大小

certainty:
  accuracy_threshold: 0.8      # Verified状态所需的准确率

encoder:
  model_name: all-MiniLM-L6-v2 # Sentence Transformer模型

experience_memory:
  storage_dir: "data/experience"
  max_entries: 100000          # 最大存储条目
  decay_factor: 0.995          # 权重衰减因子
  min_weight: 0.1              # 淘汰前的最小权重
  trigger_count: 1000          # 触发清理的写入次数
  top_k_retrieval: 5           # 每次检索的结果数
  semantic_threshold: 0.3      # 检索的语义阈值
  fusion_weights:
    semantic: 0.5              # 语义搜索权重
    entity: 0.3                # 实体搜索权重
    type: 0.2                  # 类型搜索权重

logging:
  level: "WARNING"             # 日志级别
  log_file: null               # 日志文件路径
```

---

## 扩展指南

### 添加新专家

1. 创建新的专家类，继承 `NeuralSymbolicExpert`：

```python
# prometheus_guard/experts/medical.py
from .base import NeuralSymbolicExpert

class NSMedicalExpert(NeuralSymbolicExpert):
    def __init__(self, encoder, config):
        super().__init__(
            name="MedicalExpert",
            domain="medical_commonsense",
            rules_path="data/medical_rules.yaml",
            encoder=encoder,
            config=config
        )
    
    def _domain_specific_check(self, text: str) -> List[Issue]:
        issues = []
        # 添加医学特定的检测逻辑
        return issues
```

2. 创建规则配置文件：

```yaml
# prometheus_guard/data/medical_rules.yaml
symptoms:
  contradiction_pairs:
    - [发烧, 体温过低]
    - [高血压, 低血压]
  
medications:
  contraindications:
    - [阿司匹林, 抗凝血药]
```

3. 注册到专家系统：

```python
# prometheus_guard/experts/__init__.py
from .medical import NSMedicalExpert

EXPERT_REGISTRY['medical'] = NSMedicalExpert
```

### 添加新规则

编辑对应的规则文件：

```yaml
# prometheus_guard/data/physics_rules.yaml
actions:
  edibility:
    food_items:
      - 苹果
      - 米饭
      - 牛肉
      - 新增食物项  # 添加新项
```

### 扩展常识库

```json
// prometheus_guard/data/commonsense_cache.json
{
  "新实体": {
    "IsA": ["类别"],
    "CapableOf": ["能力"],
    "HasProperty": ["属性"]
  }
}
```

---

## 测试

### 运行测试

```bash
# 运行所有测试
python -m pytest test_*.py -v

# 运行特定测试
python -m pytest test_guard.py -v
python -m pytest test_experts.py -v
python -m pytest test_memory.py -v
python -m pytest test_router.py -v
python -m pytest test_integration.py -v
```

### 测试覆盖

| 测试文件 | 覆盖模块 |
|---------|---------|
| test_guard.py | LogicGuard 核心功能 |
| test_experts.py | 专家系统 |
| test_memory.py | 记忆系统 |
| test_router.py | 路由系统 |
| test_encoder.py | 语义编码器 |
| test_certainty_grader.py | 确定性评估 |
| test_commonsense.py | 常识知识库 |
| test_adversarial.py | 对抗验证 |
| test_integration.py | 集成测试 |

---

## 性能优化建议

1. **Encoder 模型**：首次加载需要下载 `all-MiniLM-L6-v2`（约 90MB），建议预下载
2. **内存占用**：经验索引使用 numpy 数组，建议设置 `max_entries` 限制
3. **并发安全**：多实例使用时，设置不同的 `memory_dir`
4. **流式场景**：使用 `intercept()` 接口而非 `inspect()`

---

## 已知限制

1. **中文优化**：规则库主要针对中文，英文支持有限
2. **专业领域**：医学、法律、金融等领域知识库待扩展
3. **复杂推理**：多跳推理和隐含假设检测能力有限
4. **实时性**：首次初始化较重（加载模型），后续调用较快

---

## 致谢

本项目融合了以下研究思想：

- **Reflexion**: Generate→Evaluate→Reflect 循环
- **DGM (Darwin Gödel Machine)**: Try→Evaluate→Retain 进化
- **R-Zero**: 自博弈训练数据生成
- **Sophia**: 系统身份与能力追踪
- **Neural-Symbolic AI**: 神经网络与符号推理结合
