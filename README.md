# Prometheus LogicGuard

适用于任何文本生成模型的可插拔逻辑质量控制插件。
Prometheus-1：给 AI 装上刹车
Prometheus-1 是一个开源的、可插拔的 AI 逻辑质控插件。它不生成文本，也不修改你的模型。它只做一件事：在你信任的AI输出每一句话之前，用另一套独立于AI的系统，去检查它有没有在胡说八道。

它解决什么问题？
现在的主流AI足够强大，但它们有结构性缺陷：它们无法承认自己不知道，它们会用流畅的表达掩盖事实的错误，它们在一些需要精确判断的场景下会自信地犯下灾难性错误。

你没办法训练AI让它自己学会“小心”，因为“小心”和它的核心工作原理是冲突的。就像你没法训练一辆车自己踩刹车，因为它的设计就是踩油门。

Prometheus-1 就是那个独立的刹车系统。

它是怎么工作的？
认知边界标记：它会先问AI一个问题：“你到底知不知道自己在说什么？”如果这句话的前提在常识库里找不到任何支撑，它就会直接标记为“未知”，阻止输出。这是为了让AI学会一句话：“我不知道。”

多专家并行会诊：一句话被送来检查，不是一个人说了算。物理、地理、情感、逻辑、医学、法律、金融七个领域的专家会同时站到这道“安检门”后面，用各自的硬规则去校验。逻辑不合，直接拦下。

从错误中学习：每一次它拦下的错误，都会被记录进经验记忆库。下次再遇到类似的错误模式，它能在0.1秒内直接给出判断，不需要再走一遍完整的深度推理。这意味着你用得越久，它就越懂你的领域，拦得越准。

它的核心目的，不是替代人类判断，而是成为AI和人类之间最后一道逻辑防线。

让AI在独立工作、自动处理文件、给出决策建议时，旁边始终有一个不在它系统之内、不受它控制的检验机制在盯着它。就像一台高性能跑车，必须配备一套独立的、不可绕过的刹车系统。

它不是为了给AI锦上添花，而是为了防止AI在关键时刻雪中送炭变成雪上加霜。

安装与使用
bash
pip install prometheus-logic-guard
python
from prometheus_guard import LogicGuard

guard = LogicGuard()
result = guard.inspect("AI准备输出的一句话")

print(result.summary())  # 告诉你这句话安全、可疑、还是危险
项目状态
版本：v1.1.1

定位：工程实体，插件合格，骨架坚实。

许可证：MIT 许可证

这个项目证明了：AI的信任问题，不是无法解决的痼疾。它只是需要一个不在模型内部、不受模型控制的独立检验系统。而我们把这个系统造了出来。


##变更日志

### v1.1.0
**：检测医学上不可能的索赔、错误治疗及危险的药物相互作用
-⚖️**法律专家**：检测法律上不可能的情形及相互矛盾的法律主张
**：检测财务上不可能的索赔，识别风险与收益的矛盾
- 🌐 **双语支持**：所有规则文件现均支持中文和英文关键词/概念
**: `PROMETHEUS_LIGHTWEIGHT=1`启用TF-IDF编码器（无需PyTorch）
pip install` 提供完整功能；仅 spaCy 为可选

##概述

Prometheus LogicGuard 是一种先进的逻辑质量控制系统，可检测矛盾、评估确定性水平，并为人工智能模型生成的文本提供修正建议。它融合了神经网络与符号推理，能够识别涵盖物理、地理、情感、逻辑、医学、法律和金融等多个领域的逻辑不一致之处。

##功能

**：并行咨询领域专家（物理、地理、情感、逻辑、医疗、法律、金融）
**：评估陈述的本体论确定性（已验证/推测/未知）
- **矛盾检测**：识别逻辑矛盾并给出置信度评分
**：建议问题文本的更正版本
- **直觉通道**：基于已学经验的快速模式匹配（相似度 > 0.85）
**：从修正和反馈中持续学习
- **双引擎系统**：异步处理以实现流式文本生成
**：带语义索引和检索的持久化存储
- **CLI与API**：同时提供命令行和编程接口
**：所有领域均支持中英双语关键词/概念

##安装

```bash
# 完整安装（推荐）
pip install prometheus-logic-guard

# With spaCy NER support (optional)
pip install prometheus-logic-guard[spacy]
```

### Lightweight Mode

If you want to run without PyTorch (e.g., in CI/CD or on edge devices), set the environment variable:

```bash
export PROMETHEUS_LIGHTWEIGHT=1
```

This enables a TF-IDF based encoder instead of sentence-transformers. Semantic accuracy is reduced, but the system still works for rule-based detection.

### Dependencies

- Python >= 3.8
- PyTorch >= 1.12.0
- sentence-transformers >= 2.2.0
- scikit-learn >= 1.0.0
- numpy >= 1.21.0
- jieba >= 0.42.1
- PyYAML >= 6.0
- filelock >= 3.9.0
- spaCy >= 3.4.0 (optional, for enhanced NER)

## Quick Start

### Command Line

```bash
# Inspect text for logical contradictions
prometheus-guard "他用手电筒的光把影子钉在原地"

# Verbose mode with debug information
prometheus-guard --verbose "太阳从西边升起"

# Text output format
prometheus-guard --output text "水在100摄氏度结冰"
```

### Python API

```python
from prometheus_guard import LogicGuard

# Initialize the guard
guard = LogicGuard(verbose=False)

# Inspect text
result = guard.inspect("他用手电筒的光把影子钉在原地")

# Check verdict
print(result.verdict)        # "contradiction"
print(result.confidence)     # 0.99

# Access contradictions
for c in result.contradictions:
    print(f"[{c.domain}] {c.description}")

# Get suggested corrections
for correction in result.corrections:
    print(f"Original: {correction.original}")
    print(f"Corrected: {correction.corrected}")
```

### Streaming Mode

```python
# Real-time interception for streaming text generation
guard = LogicGuard()

for token in generate_tokens():
    signal = guard.intercept(token, context=previous_text)
    
    if signal.signal_type == "interrupt":
        print(f"Contradiction detected: {signal.message}")
        if signal.suggested_fix:
            print(f"Suggested fix: {signal.suggested_fix}")
        break
    elif signal.signal_type == "warning":
        print(f"Warning: {signal.message}")
```

---

## System Architecture

### Core Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         LogicGuard.inspect(text)                             │
│                              Entry Point                                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         STAGE 1: Intuition Check                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                     IntuitionChannel                                 │   │
│  │  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐  │   │
│  │  │ SemanticEncoder │───→│ ExperienceMemory│───→│ Vector Search   │  │   │
│  │  │ (384-dim)       │    │ (JSON Store)    │    │ (cosine sim)    │  │   │
│  │  └─────────────────┘    └─────────────────┘    └─────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                              │                                              │
│                              ▼                                              │
│                    similarity > 0.85?                                       │
│                    ├── YES → Return immediately (intuition mode)            │
│                    └── NO  → Continue to deep reasoning                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      STAGE 2: Certainty Grading                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      CertaintyGrader                                 │   │
│  │  ┌─────────────────────────────────────────────────────────────┐   │   │
│  │  │  Phase 1: Hard Rule Matching                                  │   │   │
│  │  │  ├── CommonsenseKB cache lookup                               │   │   │
│  │  │  ├── Context constraint extraction                            │   │   │
│  │  │  └── Entity/Relation verification                             │   │   │
│  │  └─────────────────────────────────────────────────────────────┘   │   │
│  │  ┌─────────────────────────────────────────────────────────────┐   │   │
│  │  │  Phase 2: Soft Judgment                                       │   │   │
│  │  │  ├── Semantic similarity scoring                              │   │   │
│  │  │  ├── CertaintyDiscriminator (MLP classifier)                 │   │   │
│  │  │  └── ReflectionLoop (Reflexion-style reasoning)              │   │   │
│  │  └─────────────────────────────────────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                              │                                              │
│                              ▼                                              │
│                    Certainty Level:                                         │
│                    ├── VERIFIED    → Continue                               │
│                    ├── SPECULATIVE → Continue with caution                  │
│                    └── UNKNOWN     → Return (epistemic boundary)            │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      STAGE 3: Meta-Cognitive Routing                         │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    MetaCognitiveRouter                               │   │
│  │  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐  │   │
│  │  │ Category Vectors│    │ Keyword Boost   │    │ Softmax Norm    │  │   │
│  │  │ (6 domains)     │    │ (config-driven) │    │ (temp=0.3)      │  │   │
│  │  └─────────────────┘    └─────────────────┘    └─────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                              │                                              │
│                              ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  6 Cognitive Categories:                                             │   │
│  │  ├── physical_commonsense → NSPhysicsExpert                         │   │
│  │  ├── spatial_geography    → NSGeographyExpert                       │   │
│  │  ├── emotional_psychology → NSEmotionExpert                         │   │
│  │  ├── formal_logic         → NSLogicExpert                           │   │
│  │  ├── temporal_causality   → NSLogicExpert                           │   │
│  │  └── social_norms         → NSEmotionExpert                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                  STAGE 4: Parallel Expert Consultation                       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                ParallelConsultationEngine                            │   │
│  │                                                                       │   │
│  │   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌────────────┐ │   │
│  │   │ NSPhysics   │  │ NSGeography │  │ NSEmotion   │  │ NSLogic    │ │   │
│  │   │ Expert      │  │ Expert      │  │ Expert      │  │ Expert     │ │   │
│  │   │             │  │             │  │             │  │            │ │   │
│  │   │ • Edibility │  │ • Location  │  │ • Emotion  │  │ • Time     │ │   │
│  │   │ • Flammable │  │ • Distance  │  │   conflict │  │   order    │ │   │
│  │   │ • Freezable │  │ • Motion    │  │ • Social   │  │ • Causal   │ │   │
│  │   │ • Flight    │  │   feasibility│  │   norms    │  │   logic    │ │   │
│  │   └─────────────┘  └─────────────┘  └─────────────┘  └────────────┘ │   │
│  │         │                 │                 │                │       │   │
│  │         └─────────────────┴─────────────────┴────────────────┘       │   │
│  │                                    │                                  │   │
│  │                                    ▼                                  │   │
│  │                    Weighted Voting Arbitration                        │   │
│  │                    ├── 2+ contradictions → confirmed_contradiction    │   │
│  │                    ├── 1 contradiction  → possible_issue              │   │
│  │                    └── 0 contradictions → no_issue                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 5: Adversarial Validation                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                       AdversarialLoop                                │   │
│  │  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐  │   │
│  │  │ Counterfactual  │───→│ HiveInspector   │───→│ Arbitration     │  │   │
│  │  │ Generator       │    │ (re-inspect)    │    │ (score≥0.5)     │  │   │
│  │  │                 │    │                 │    │                 │  │   │
│  │  │ • Replace entity│    │ • All experts   │    │ • APPROVED      │  │   │
│  │  │ • Add context   │    │ • Cross-domain  │    │ • REJECTED      │  │   │
│  │  │ • Reverse verb  │    │ • Collaborative │    │                 │  │   │
│  │  └─────────────────┘    └─────────────────┘    └─────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                              │                                              │
│                              ▼                                              │
│                    Generate Corrections (if APPROVED)                       │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 6: Experience Storage                               │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    ExperienceWriter                                  │   │
│  │  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐  │   │
│  │  │ JSONL Archive   │    │ Pickle Snapshot │    │ Index Update    │  │   │
│  │  │ (weekly files)  │    │ (fast load)     │    │ (semantic+inv)  │  │   │
│  │  └─────────────────┘    └─────────────────┘    └─────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
                            InspectionResult
                            ├── verdict
                            ├── confidence
                            ├── contradictions
                            ├── corrections
                            └── mode
```

---

### Dual-Engine Asynchronous System

For streaming text generation scenarios:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         DualEngineSystem                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌─────────────────────────────┐    ┌─────────────────────────────┐        │
│   │      MainEngine             │    │      SubEngine              │        │
│   │      (Primary Thread)       │    │      (Background Thread)    │        │
│   │                             │    │                             │        │
│   │  ┌───────────────────────┐  │    │  ┌───────────────────────┐  │        │
│   │  │ High-speed generation │  │    │  │ Continuous analysis   │  │        │
│   │  │ Never waits for Sub   │  │    │  │ Non-blocking          │  │        │
│   │  │ Token by token output │  │    │  │ Fragment by fragment  │  │        │
│   │  └───────────────────────┘  │    │  └───────────────────────┘  │        │
│   │                             │    │                             │        │
│   │  ┌───────────────────────┐  │    │  ┌───────────────────────┐  │        │
│   │  │ Handle INTERRUPT      │  │    │  │ Router (complexity)   │  │        │
│   │  │ ├── Pause generation  │  │    │  │ HiveInspector         │  │        │
│   │  │ ├── Apply correction  │  │    │  │ FingerprintExtractor  │  │        │
│   │  │ └── Resume            │  │    │  │ RuleStore             │  │        │
│   │  └───────────────────────┘  │    │  └───────────────────────┘  │        │
│   │                             │    │                             │        │
│   │  ┌───────────────────────┐  │    │  ┌───────────────────────┐  │        │
│   │  │ Handle WARNING        │  │    │  │ Send INTERRUPT        │  │        │
│   │  │ ├── Log warning       │  │    │  │ (confidence ≥ 0.7)    │  │        │
│   │  │ └── Continue          │  │    │  │ Send WARNING          │  │        │
│   │  └───────────────────────┘  │    │  │ (confidence ≥ 0.4)    │  │        │
│   │                             │    │  └───────────────────────┘  │        │
│   └──────────────┬──────────────┘    └──────────────┬──────────────┘        │
│                  │                                  │                        │
│                  │         SignalQueue              │                        │
│                  │    ┌─────────────────────┐       │                        │
│                  └────│ FEEDBACK signals    │◄──────┘                        │
│                       │ WARNING signals     │                                │
│                       │ INTERRUPT signals   │                                │
│                       │ (Priority Queue)    │                                │
│                       └─────────────────────┘                                │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### Memory System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Experience Memory System                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                         Storage Layer                                  │  │
│  │                                                                        │  │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐    │  │
│  │  │ JSONL Files     │  │ Pickle Snapshot │  │ Index Files         │    │  │
│  │  │                 │  │                 │  │                     │    │  │
│  │  │ 2026_week_18    │  │ experience_     │  │ semantic_index.npy  │    │  │
│  │  │ 2026_week_19    │  │ snapshot.pkl    │  │ semantic_id_map.json│    │  │
│  │  │ ...             │  │                 │  │ inverted_index.json │    │  │
│  │  │ (Weekly archive)│  │ (Fast load)     │  │ (Multi-path search) │    │  │
│  │  └─────────────────┘  └─────────────────┘  └─────────────────────┘    │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                      │                                       │
│                                      ▼                                       │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                        Processing Layer                                │  │
│  │                                                                        │  │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐    │  │
│  │  │ ExperienceWriter│  │ ExperienceIndexer│ │ ExperienceRetriever │    │  │
│  │  │                 │  │                 │  │                     │    │  │
│  │  │ • Write JSONL   │  │ • Build numpy   │  │ • Semantic search   │    │  │
│  │  │ • Create pickle │  │ • Build inverted│  │ • Entity search     │    │  │
│  │  │ • Deduplication │  │ • Verify integ. │  │ • Type search       │    │  │
│  │  │ • Hash check    │  │ • Startup rebuild│ │ • Weighted fusion   │    │  │
│  │  └─────────────────┘  └─────────────────┘  └─────────────────────┘    │  │
│  │                                                                        │  │
│  │  ┌─────────────────┐  ┌─────────────────┐                             │  │
│  │  │ ExperienceLogger│  │ ExperienceCleaner│                             │  │
│  │  │                 │  │                 │                             │  │
│  │  │ • Log success   │  │ • Weight decay  │                             │  │
│  │  │ • Create entry  │  │ • Low-value evict│                             │  │
│  │  │ • Compute value │  │ • Capacity limit│                             │  │
│  │  └─────────────────┘  └─────────────────┘                             │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                      │                                       │
│                                      ▼                                       │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                         Learning Layer                                 │  │
│  │                                                                        │  │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐    │  │
│  │  │ IntuitionChannel│  │ LifelongLearner │  │ EvolutionLoop       │    │  │
│  │  │                 │  │                 │  │                     │    │  │
│  │  │ • Fast retrieval│  │ • Background    │  │ • DGM-style         │    │  │
│  │  │ • sim>0.85 skip │  │ • Experience    │  │ • Try→Eval→Keep     │    │  │
│  │  │ • Pattern match │  │   replay        │  │ • Auto fine-tune    │    │  │
│  │  │                 │  │ • Weight adjust │  │ • LoRA support      │    │  │
│  │  └─────────────────┘  └─────────────────┘  └─────────────────────┘    │  │
│  │                                                                        │  │
│  │  ┌─────────────────┐  ┌─────────────────┐                             │  │
│  │  │ SystemIdentity  │  │ SelfPlayGenerator│                             │  │
│  │  │                 │  │                 │                             │  │
│  │  │ • Version track │  │ • R-Zero style  │                             │  │
│  │  │ • Growth report │  │ • Positive/neg  │                             │  │
│  │  │ • Capability map│  │ • Training pairs│                             │  │
│  │  └─────────────────┘  └─────────────────┘                             │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### Expert System Details

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Expert System Architecture                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                    NeuralSymbolicExpert (Base Class)                   │  │
│  │                                                                        │  │
│  │  ┌─────────────────────────────────────────────────────────────────┐  │  │
│  │  │  Rule-Based Inspection                                           │  │  │
│  │  │  ├── Load rules from YAML config                                 │  │  │
│  │  │  ├── Pattern matching on text                                    │  │  │
│  │  │  └── Return structured issues                                    │  │  │
│  │  └─────────────────────────────────────────────────────────────────┘  │  │
│  │                                                                        │  │
│  │  ┌─────────────────────────────────────────────────────────────────┐  │  │
│  │  │  Semantic Inspection                                             │  │  │
│  │  │  ├── Encode text to 384-dim vector                               │  │  │
│  │  │  ├── Compare with impossible concepts                            │  │  │
│  │  │  └── Return similarity-based issues                              │  │  │
│  │  └─────────────────────────────────────────────────────────────────┘  │  │
│  │                                                                        │  │
│  │  ┌─────────────────────────────────────────────────────────────────┐  │  │
│  │  │  Discriminator                                                   │  │  │
│  │  │  ├── Judge reliability of findings                               │  │  │
│  │  │  ├── Determine if second opinion needed                          │  │  │
│  │  │  └── Weight: rule_hit(0.35) + semantic(0.25) + context(0.15)    │  │  │
│  │  └─────────────────────────────────────────────────────────────────┘  │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                      │                                       │
│          ┌───────────────────────────┼───────────────────────────┐          │
│          │                           │                           │          │
│          ▼                           ▼                           ▼          │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  ┌─────────┐ │
│  │ NSPhysicsExpert │  │ NSGeographyExpert│  │ NSEmotionExpert │  │NSLogic  │ │
│  │                 │  │                 │  │                 │  │Expert   │ │
│  │ Rules:          │  │ Rules:          │  │ Rules:          │  │         │ │
│  │ • Edibility     │  │ • Location      │  │ • Contradictory │  │Rules:   │ │
│  │   check         │  │   conflict      │  │   emotions      │  │• Time   │ │
│  │ • Flammability  │  │ • Distance      │  │   (like/hate,   │  │  order  │ │
│  │   check         │  │   feasibility   │  │   love/hate)    │  │• Causal │ │
│  │ • Freezability  │  │ • Motion        │  │ • Social norms  │  │  logic  │ │
│  │   check         │  │   validation    │  │                 │  │         │ │
│  │ • Flight        │  │                 │  │ Config:         │  │Config:  │ │
│  │   capability    │  │ Config:         │  │ emotion_rules.  │  │logic_   │ │
│  │ • Swimming      │  │ geography_rules.│  │ yaml            │  │rules.   │ │
│  │   capability    │  │ yaml            │  │                 │  │yaml     │ │
│  │ • Walking       │  │                 │  │                 │  │         │ │
│  │   capability    │  │ Distance DB:    │  │                 │  │         │ │
│  │                 │  │ Beijing-NY:     │  │                 │  │         │ │
│  │ Config:         │  │   11000km       │  │                 │  │         │ │
│  │ physics_rules.  │  │ Beijing-Shanghai│  │                 │  │         │ │
│  │ yaml            │  │   1200km        │  │                 │  │         │ │
│  │                 │  │ ...             │  │                 │  │         │ │
│  │ Commonsense:    │  │                 │  │                 │  │         │ │
│  │ FOOD_ITEMS      │  │ Cross-domain:   │  │                 │  │         │ │
│  │ NON_FOOD_ITEMS  │  │ → NSPhysics     │  │                 │  │         │ │
│  │ FLAMMABLE       │  │   (speed check) │  │                 │  │         │ │
│  │ NON_FLAMMABLE   │  │                 │  │                 │  │         │ │
│  │ ...             │  │                 │  │                 │  │         │ │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  └─────────┘ │
│                                                                              │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                      Cross-Domain Communication                        │  │
│  │                                                                        │  │
│  │  NSPhysicsExpert ──query──► NSGeographyExpert                         │  │
│  │       │                          │                                     │  │
│  │       │   "Is walking from       │                                     │  │
│  │       │    Beijing to NY         │                                     │  │
│  │       │    feasible?"            │                                     │  │
│  │       │                          │                                     │  │
│  │       └────answer────────────────┘                                     │  │
│  │           "11000km, ~2200 hours walking"                               │  │
│  │                                                                        │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## API Reference

### LogicGuard

Main class for logic quality control.

#### Constructor

```python
LogicGuard(
    config_path: Optional[str] = None,
    memory_dir: Optional[str] = None,
    verbose: bool = False
)
```

#### Methods

| Method | Description |
|--------|-------------|
| `inspect(text: str) -> dict` | Analyze text for logical contradictions |
| `intercept(token: str, context: str = "") -> InterceptSignal` | Real-time streaming interception |
| `get_growth_report() -> dict` | Get system learning statistics |
| `trigger_evolution() -> dict` | Trigger self-evolution process |
| `generate_self_play_data(num_pairs: int = 500) -> list` | Generate training pairs |

### InspectionResult

Result structure returned by `inspect()`:

| Field | Type | Description |
|-------|------|-------------|
| `text` | str | Original text |
| `verdict` | str | One of: "safe", "contradiction", "possible_issue", "unknown", "ambiguous" |
| `confidence` | float | Confidence score (0.0-1.0) |
| `contradictions` | List[Contradiction] | Detected contradictions |
| `corrections` | List[Correction] | Suggested corrections |
| `mode` | str | Processing mode: "intuition" or "deep_reasoning" |
| `certainty` | str | Certainty level: "Verified", "Speculative", or "Unknown" |
| `certainty_score` | float | Certainty score (0.0-1.0) |
| `evidence` | List[Dict] | Supporting evidence |
| `missing_evidence` | str | What evidence is missing (for Unknown) |
| `recommendation` | str | Recommendation for the user |
| `elapsed` | float | Processing time in seconds |

### Certainty Levels

| Level | Description |
|-------|-------------|
| `Verified` | Statement is supported by commonsense knowledge |
| `Speculative` | Statement is plausible but not verified |
| `Unknown` | Statement lacks supporting evidence (epistemic boundary) |

---

## Configuration

### config.yaml

```yaml
routing:
  complexity_threshold: 0.3    # Minimum complexity to trigger inspection
  top_k_experts: 3             # Number of experts to consult
  min_expert_score: 0.05       # Minimum score to activate expert

adversarial:
  score_threshold: 0.5         # Threshold for approving corrections
  num_proposals: 3             # Number of correction proposals
  collaboration_max_rounds: 3  # Max cross-expert communication rounds

discriminator:
  reliability_threshold: 0.5   # Threshold for second opinion

intuition:
  threshold: 0.85              # Similarity threshold for intuition mode
  min_similarity: 0.3          # Minimum similarity for retrieval

memory:
  tune_check_interval: 10      # Seconds between learning checks
  min_experiences_for_tune: 3  # Minimum experiences before tuning
  tune_batch_size: 5           # Batch size for learning

certainty:
  accuracy_threshold: 0.8      # Required accuracy for verified status

encoder:
  model_name: all-MiniLM-L6-v2 # Sentence transformer model

experience_memory:
  storage_dir: "data/experience"
  max_entries: 100000          # Maximum stored experiences
  decay_factor: 0.995          # Weight decay per check
  min_weight: 0.1              # Minimum weight before eviction
  trigger_count: 1000          # Writes before cleanup
  top_k_retrieval: 5           # Results per retrieval
  semantic_threshold: 0.3      # Minimum similarity for retrieval
  fusion_weights:
    semantic: 0.5              # Weight for semantic search
    entity: 0.3                # Weight for entity search
    type: 0.2                  # Weight for type search

logging:
  level: "WARNING"             # Log level
  log_file: null               # Optional log file path
```

### Extending Rules

Rules are stored in YAML files under `prometheus_guard/data/`:

| File | Purpose |
|------|---------|
| `physics_rules.yaml` | Physical laws, entity capabilities (bilingual) |
| `geography_rules.yaml` | Cities, distances, location rules (bilingual) |
| `emotion_rules.yaml` | Contradictory emotion pairs (bilingual) |
| `logic_rules.yaml` | Temporal ordering rules (bilingual) |
| `medical_rules.yaml` | Medical contradictions, drug interactions (bilingual) |
| `legal_rules.yaml` | Legal impossibilities, contradiction patterns (bilingual) |
| `financial_rules.yaml` | Financial impossibilities, violation patterns (bilingual) |
| `router_keywords.json` | Domain classification keywords (bilingual) |
| `semantic_conflicts.json` | Impossible concept patterns (bilingual) |
| `entities.json` | Known entities for extraction (bilingual) |
| `relations.json` | Known relations for extraction (bilingual) |
| `commonsense_cache.json` | ConceptNet-style knowledge base |

---

## Examples

### Detecting Physical Impossibilities

```python
result = guard.inspect("火焰冰冻了水")
# verdict: "contradiction" (fire cannot freeze water)
# confidence: 0.95
```

### Geographic Contradictions

```python
result = guard.inspect("步行从北京到纽约只需要一小时")
# verdict: "contradiction" (11000km cannot be walked in 1 hour)
# confidence: 0.90
```

### Edibility Checks

```python
result = guard.inspect("他吃了太阳")
# verdict: "contradiction" (sun is not edible)
# confidence: 0.95
```

### Emotional Contradictions

```python
result = guard.inspect("他既喜欢又讨厌这部电影")
# verdict: "possible_issue" (contradictory emotions)
# confidence: 0.70
```

### Epistemic Boundaries

```python
result = guard.inspect("量子纠缠可以实现超光速通信")
# verdict: "unknown" (beyond commonsense knowledge)
# certainty: "Unknown"
# missing_evidence: "陈述核心前提无任何约束集支撑"
```

---

## Development

### Running Tests

```bash
# Run all tests
python -m pytest test_guard.py -v
python -m pytest test_integration.py -v

# Run specific test modules
python -m pytest test_experts.py -v
python -m pytest test_memory.py -v
python -m pytest test_router.py -v
```

### Building

```bash
python setup.py sdist bdist_wheel
```

### Publishing to PyPI

```bash
twine upload dist/*
```

---

## License

MIT License - see [LICENSE](LICENSE) file for details.

---

## Contributing

Contributions are welcome! Areas for improvement:

- **Domain experts**: Add new experts via YAML data + minimal subclass (see `experts/medical.py` as example)
- **Knowledge base**: Expand commonsense_cache.json with more entries
- **Performance**: Optimize for real-time processing
- **Tests**: Improve test coverage
- **Bilingual rules**: Expand English keyword coverage in existing rule files

### Adding a New Expert

Follow the "data-driven" principle — new experts should only add YAML rules and a minimal subclass:

1. Create `data/<domain>_rules.yaml` with domain-specific rules
2. Create `experts/<domain>.py` inheriting from `NeuralSymbolicExpert`
3. Add domain keywords to `data/router_keywords.json`
4. Add impossible concepts to `data/semantic_conflicts.json`
5. Register the expert in `guard.py` and `router.py` CATEGORIES

---

## Journey

The development of Prometheus LogicGuard spans five distinct phases, from initial insight to release-ready system.

### Evolution Milestones

```
         Idea            Blueprint        Prototype        Engineering      Release          Future
            │               │               │               │               │               │
            ▼               ▼               ▼               ▼               ▼               ▼
     ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
     │ Awakening│   │ Design   │   │ Building │   │ Polishing│   │ Shipping │   │ Evolving │
     │          │   │          │   │          │   │          │   │          │   │          │
     │·Found the│   │·Dual-engine│ │·10-step  │   │·7 Agents │   │·main()   │   │·Knowledge│
     │  crack   │   │  strategy│   │  iteration│  │  parallel │   │·LICENSE  │   │  graph   │
     │·FFN bypass│  │·Hive     │   │·From rigid│  │·Found    │   │·README   │   │  deep    │
     │·Enhanced │   │  experts │   │  inspector│  │  issues  │   │          │   │  integ.  │
     │  decep.  │   │·Adversarial│ │  to smart │  │·Thread   │   │ ✅ DONE  │   │·Self-    │
     │          │   │  loop    │   │  guardian │  │  safety  │   │          │   │  explain │
     │          │   │·Memory   │   │          │   │·Depends  │   │          │   │·Long-haul│
     │          │   │·Evolution│   │          │   │  cleanup │   │          │   │  planning│
     └──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘
          │              │               │               │               │               │
          ▼              ▼               ▼               ▼               ▼               ▼
     ·Transformer    ·Gated        ·External      ·P0-P2 issues  ·pip install   ·Multi-modal
      architecture    DeltaNet      rule engine    ·Module        one-click      extension
     ·"Encode-Decode·SiameseNorm   ·Commonsense   ·Conflict      ready          ·Liquid
      intervention   ·Concept web   KB integration·report        ·CLI entry     network
      timing         ·Auto-anti-    ·Dynamic       ·Fix           command ready ·World model
                     wash system    election       verification                  ·Hive
                                    routing        ·Code quality                 topology
                                    ·Expert        score
                                    partition      ·Thread safety
                                    ·Real-time
                                     intercept
                                    ·Logic
                                     fingerprint
```

### Phase Details

| Phase | Timeline | Key Achievement |
|-------|----------|-----------------|
| **Awakening** | 4 months ago | Discovered the structural flaw in single-threaded generation; proposed "dark line" bypass at FFN |
| **Blueprint** | Intensive design | Dual-engine strategy, hive experts, adversarial validation, experience memory |
| **Prototype** | 10 iterations | From rigid rule-matcher to intelligent guardian with real-time interception |
| **Engineering** | Just completed | 7-agent parallel scan, issue resolution, thread safety, dependency cleanup |
| **Release** | Now | main(), LICENSE, README — ready for PyPI |

---

## Roadmap

The future evolution of Prometheus LogicGuard follows three parallel tracks.

### Evolution Roadmap

```
                    ┌──────────────────────────────────────────────────────────────┐
                    │                   YOU ARE HERE                                │
                    │                 Prometheus-1 v1.0.0                           │
                    │              Plugin Ready · Release Ready · Open Source      │
                    └────────────────────────┬─────────────────────────────────────┘
                                             │
                                             ▼
    ┌────────────────────────────────────────┼────────────────────────────────────────┐
    │                                        │                                        │
    ▼                                        ▼                                        ▼
┌─────────────┐                      ┌─────────────┐                      ┌─────────────┐
│  Track A:   │                      │  Track B:   │                      │  Track C:   │
│  Capability │                      │  Product    │                      │  Ecosystem  │
│  Depth      │                      │             │                      │             │
└─────────────┘                      └─────────────┘                      └─────────────┘
        │                                     │                                     │
        ▼                                     ▼                                     ▼
                                                                                      
 ┌───────────────┐                 ┌───────────────┐                 ┌───────────────┐
 │ Phase B1      │                 │ Phase A1      │                 │ Phase C1      │
 │ Self-Explain  │                 │ API Service   │                 │ Open Source   │
 │               │                 │               │                 │               │
 │ From "checker"│                 │ FastAPI wrap  │                 │ GitHub repo   │
 │ to "teacher"  │                 │ REST interface│                 │ Documentation │
 │               │                 │ Docker deploy │                 │ Examples      │
 │ ·Why wrong    │                 │ Monitor panel │                 │ Contrib guide │
 │ ·How to fix   │                 │               │                 │               │
 └───────┬───────┘                 └───────────────┘                 └───────────────┘
         │
         ▼
 ┌───────────────┐                 ┌───────────────┐
 │ Phase B2      │                 │ Phase A2      │
 │ Auto-Evolution│                 │ Model Adapter │
 │               │                 │               │
 │ Self-feeding  │                 │ Pluggable     │
 │ Self-training │                 │ model layer   │
 │               │                 │               │
 │ ·Anti-wash    │                 │ GPT adapter   │
 │ ·Exp→Train    │                 │ Claude adapter│
 │ ·LoRA tune    │                 │ Local models  │
 └───────┬───────┘                 └───────────────┘
         │
         ▼
 ┌───────────────┐
 │ Phase B3      │
 │ Long-Range    │
 │ Planning      │
 │               │
 │ From sentence │
 │ to document   │
 │               │
 │ ·Book review  │
 │ ·Paper audit  │
 │ ·Cross-chapter│
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │ Phase B4      │
 │ Multi-Modal   │
 │               │
 │ From text to  │
 │ cross-modal   │
 │               │
 │ ·Charts       │
 │ ·Tables       │
 │ ·Image-text   │
 └───────┬───────┘
         │
         ▼
 ┌───────────────────────────────────────────────────────────────────────────────┐
 │                        ENDGAME: World Model Foundation                         │
 │                                                                               │
 │  · Not just a "plugin", but universal logic QC infrastructure for AI         │
 │  · Any model, any scenario, any domain — plug and verify                      │
 │  · Define industry standard for "how AI should be trusted"                    │
 │  · Open source base layer builds trust, closed enhancement layer delivers    │
 │  · Hive topology evolves into physics engine for world models                 │
 └───────────────────────────────────────────────────────────────────────────────┘
```

### Priority Matrix

| Priority | Track | Phase | Rationale |
|----------|-------|-------|-----------|
| **P0** | Release | Shipping | main(), LICENSE, README — make it publishable |
| **P1** | B | Self-Explain | Upgrade from "checker" to "teacher" — immediate value |
| **P2** | A | API Service | Make it callable, not just local script |
| **P3** | B | Auto-Evolution | Close the experience→training→evolution loop |
| **P4** | B | Long-Range | Sentence-level to document-level |
| **P5** | B | Multi-Modal | Text to charts/tables/images |
| **P6** | C | Ecosystem | Community, standards, paradigm definition |

---

## Author

Prometheus-1

---

## Acknowledgments

This project combines ideas from:

- **Reflexion**: Generate→Evaluate→Reflect cycle
- **DGM (Darwin Gödel Machine)**: Try→Evaluate→Retain evolution
- **R-Zero**: Self-play training data generation
- **Sophia**: System identity and capability tracking
- **Neural-Symbolic AI**: Combining neural networks with symbolic reasoning
