# Prometheus LogicGuard

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![PyPI](https://img.shields.io/badge/Python-3.8+-green.svg)](https://www.python.org/)
[![GitHub](https://img.shields.io/github/stars/Prometheus-1/prometheus-logic-guard?style=social)](https://github.com/Prometheus-1/prometheus-logic-guard)

> 面向文本生成的可插拔逻辑质量控制插件

**Prometheus LogicGuard** 是一个用于检测和修正 AI 生成文本中逻辑矛盾的 Python 库。采用神经符号混合架构（规则引擎 + 语义向量 + 对抗验证），支持多专家并行会诊、经验记忆与持续学习。

---

## 安装

### 基础安装（轻量模式）

无需 PyTorch，使用 TF-IDF 语义编码：

```bash
pip install prometheus-logic-guard
```

### 完整安装（推荐）

支持 sentence-transformers 语义编码：

```bash
pip install "prometheus-logic-guard[full]"
```

### 从源码安装

```bash
git clone https://github.com/Prometheus-1/prometheus-logic-guard.git
cd prometheus-logic-guard
pip install -e .
```

---

## 快速开始

### 基础用法

```python
from prometheus_guard import LogicGuard

# 创建实例
guard = LogicGuard()

# 检查文本
result = guard.inspect("太阳从西边升起")

print(f"裁决: {result.verdict}")
print(f"置信度: {result.confidence:.2%}")

# 使用完毕后关闭
guard.close()
```

### 推荐用法（上下文管理器）

```python
from prometheus_guard import LogicGuard

with LogicGuard() as guard:
    result = guard.inspect("水在100摄氏度结冰")
    
    if result.verdict == "contradiction":
        print("发现逻辑矛盾:")
        for c in result.contradictions:
            print(f"  - [{c.domain}] {c.description}")
        
        print("建议修正:")
        for c in result.corrections:
            print(f"  - {c.corrected}")
```

### 命令行使用

```bash
# 基础检查
prometheus-guard "太阳从西边升起"

# 详细输出
prometheus-guard --verbose "水在100摄氏度结冰"

# JSON 格式输出
prometheus-guard --output json "他用手电筒的光把影子钉在原地"
```

---

## 轻量模式

无需 GPU 和 PyTorch，设置环境变量即可启用：

```bash
export PROMETHEUS_LIGHTWEIGHT=1
```

或在 Python 中：

```python
import os
os.environ["PROMETHEUS_LIGHTWEIGHT"] = "1"

from prometheus_guard import LogicGuard
```

---

## 核心功能

### 六阶段处理流水线

```
输入文本
    ↓
1. 直觉通道 — 相似度 > 0.85 直接复用历史修正
    ↓
2. 确定性分级 — Verified / Speculative / Unknown
    ↓
3. 元认知路由 — 分发到 9 个认知类别
    ↓
4. 并行专家会诊 — 7 个领域专家并行检查
    ↓
5. 对抗修正 — 反事实生成 + 仲裁选择
    ↓
6. 经验存储 — 持久化成功修正
```

### 7 个领域专家

| 专家 | 领域 |
|------|------|
| 物理专家 | 可食性、可燃性、可冻性、运动常识 |
| 地理专家 | 位置冲突、距离可行性 |
| 情感专家 | 矛盾情绪、社会规范 |
| 逻辑专家 | 时序矛盾、因果逻辑 |
| 医学专家 | 不可能治疗、药物冲突 |
| 法律专家 | 不可能法律场景 |
| 金融专家 | 不可能金融主张 |

---

## 配置

配置文件位于 `prometheus_guard/config.yaml`：

```yaml
routing:
  complexity_threshold: 0.3
  top_k_experts: 3

adversarial:
  score_threshold: 0.5
  num_proposals: 3

experience_memory:
  storage_dir: data/experience
  max_entries: 100000
  decay_factor: 0.995

logging:
  level: WARNING
```

---

## API 参考

### LogicGuard

主入口类，提供文本检查功能。

#### 方法

| 方法 | 说明 |
|------|------|
| `inspect(text, context=None)` | 检查文本逻辑，返回 `InspectionResult` |
| `intercept(token, context=None)` | 流式拦截接口，返回 `InterceptSignal` |
| `close()` | 释放资源 |
| `get_growth_report()` | 获取系统成长报告 |

#### 上下文管理器

```python
with LogicGuard() as guard:
    # 自动调用 close()
    result = guard.inspect("...")
```

### InspectionResult

| 字段 | 类型 | 说明 |
|------|------|------|
| `verdict` | str | 裁决：`ok` / `possible_issue` / `contradiction` |
| `confidence` | float | 置信度 (0.0 - 1.0) |
| `contradictions` | List[Contradiction] | 检测到的矛盾列表 |
| `corrections` | List[Correction] | 建议修正列表 |
| `certainty` | CertaintyLevel | 确定性等级 |
| `mode` | str | 处理模式 |

---

## 系统要求

- Python 3.8+
- 核心依赖：numpy, jieba, PyYAML, scikit-learn, filelock
- 可选依赖：sentence-transformers, torch, spacy, peft, transformers

---

## 许可证

[MIT License](LICENSE)

---

## 反馈与贡献

- 问题反馈：[GitHub Issues](https://github.com/Prometheus-1/prometheus-logic-guard/issues)
- 欢迎贡献代码和规则！
