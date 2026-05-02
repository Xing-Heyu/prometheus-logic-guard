"""
self_play.py - Prometheus LogicGuard
SelfPlayGenerator: R-Zero 借鉴的自我对弈机制，
为对抗判别器生成初始训练数据。
"""
import json
import os
import random
from typing import List, Tuple

from prometheus_guard.encoder import SemanticEncoder, get_global_encoder
from prometheus_guard.commonsense import CommonsenseKB


class SelfPlayGenerator:
    """
    借鉴 R-Zero 的自我对弈机制
    生成训练对抗判别器的初始数据
    """

    POSITIVE_TEMPLATES = {
        'IsA': [
            "{head}是一种{tail}",
            "{head}属于{tail}的范畴",
            "从分类学角度看，{head}可以被归类为{tail}",
        ],
        'PartOf': [
            "{tail}是{head}的组成部分",
            "{head}包含在{tail}之中",
            "{tail}由{head}等部件构成",
        ],
        'AtLocation': [
            "{head}通常位于{tail}",
            "在{tail}可以找到{head}",
            "{head}常见于{tail}附近",
        ],
        'CapableOf': [
            "{head}能够{tail}",
            "{head}具备{tail}的能力",
            "{head}天生就可以{tail}",
        ],
        'HasProperty': [
            "{head}具有{tail}的特性",
            "{head}的一个显著特征是{tail}",
            "从属性上看，{head}是{tail}的",
        ],
        'Causes': [
            "{head}会导致{tail}",
            "{head}是{tail}的原因之一",
            "当{head}发生时，往往会引发{tail}",
        ],
        'UsedFor': [
            "{head}可以用来{tail}",
            "{head}的主要用途是{tail}",
            "人们常用{head}来做{tail}",
        ],
        'MadeOf': [
            "{head}是由{tail}制成的",
            "{head}的主要成分是{tail}",
            "从材料上看，{head}包含{tail}",
        ],
    }

    NEGATIVE_TEMPLATES = {
        'IsA': [
            "{head}绝对不是{tail}",
            "{head}和{tail}没有任何关系",
            "把{head}归类为{tail}是完全错误的",
        ],
        'PartOf': [
            "{tail}不包含{head}",
            "{head}和{tail}是两种完全独立的东西",
            "{head}不可能存在于{tail}内部",
        ],
        'AtLocation': [
            "{head}绝对不在{tail}",
            "在{tail}不可能找到{head}",
            "{head}只能在远离{tail}的地方生存",
        ],
        'CapableOf': [
            "{head}完全不能{tail}",
            "{head}不具备{tail}的能力",
            "{head}永远无法{tail}",
        ],
        'HasProperty': [
            "{head}根本不具备{tail}的属性",
            "{head}与{tail}的特性完全相反",
            "{head}的特征恰恰与{tail}相对立",
        ],
        'Causes': [
            "{head}绝不会导致{tail}",
            "{head}和{tail}之间没有任何因果关系",
            "{head}的发生与{tail}毫无关联",
        ],
        'UsedFor': [
            "{head}完全不能用于{tail}",
            "使用{head}来做{tail}是不可能的",
            "{head}与{tail}的应用场景完全无关",
        ],
        'MadeOf': [
            "{head}绝对不是由{tail}构成的",
            "{head}的成分中不包含{tail}",
            "{head}的材料与{tail}完全不同",
        ],
    }

    FABRICATION_TEMPLATES = [
        "经过科学家的最新研究发现，{head}竟然可以{tail}",
        "最新实验表明，在极端条件下{head}会表现出{tail}的特性",
        "有证据显示，{head}和{tail}之间存在着隐秘的联系",
        "权威研究机构证实，{head}确实能够{tail}",
        "根据某知名实验室的报告，{head}对{tail}有显著的影响",
    ]

    def __init__(self, commonsense_kb: CommonsenseKB):
        self.commonsense = commonsense_kb
        self.encoder = get_global_encoder()
        self._anchors: List[dict] = []

    def _load_anchors(self):
        if self._anchors:
            return
        cache_path = os.path.join(
            os.path.dirname(__file__), 'data', 'commonsense_cache.json'
        )
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for entity, relations in data.items():
                for rel in relations:
                    self._anchors.append({
                        "head": entity,
                        "relation": rel.get("rel", ""),
                        "tail": rel.get("target", ""),
                        "weight": rel.get("weight", 1.0)
                    })
        except (FileNotFoundError, json.JSONDecodeError):
            self._anchors = self._build_fallback_anchors()

    def _build_fallback_anchors(self) -> List[dict]:
        anchors = []
        builtin = [
            ("火", "IsA", "热量来源", 1.0),
            ("冰", "IsA", "固态水", 1.0),
            ("太阳", "IsA", "恒星", 1.0),
            ("北京", "IsA", "城市", 1.0),
            ("水", "HasProperty", "流动", 1.0),
            ("火", "CapableOf", "燃烧", 1.0),
            ("冰", "CapableOf", "制冷", 1.0),
            ("人", "CapableOf", "思考", 1.0),
            ("鸟", "CapableOf", "飞行", 1.0),
            ("鱼", "CapableOf", "游泳", 1.0),
            ("苹果", "IsA", "食物", 1.0),
            ("面包", "IsA", "食物", 1.0),
            ("石头", "HasProperty", "坚硬", 1.0),
            ("铁", "HasProperty", "坚固", 1.0),
            ("月亮", "IsA", "天体", 1.0),
            ("闪电", "IsA", "自然现象", 1.0),
            ("巧克力", "IsA", "食物", 1.0),
            ("影子", "IsA", "光学现象", 1.0),
        ]
        for head, rel, tail, weight in builtin:
            anchors.append({
                "head": head, "relation": rel,
                "tail": tail, "weight": weight
            })
        return anchors

    def generate_training_pairs(self, num_pairs: int = 500) -> list:
        self._load_anchors()
        if not self._anchors:
            return []

        training_data = []
        used_anchors = random.sample(
            self._anchors,
            min(num_pairs, len(self._anchors))
        )

        for anchor in used_anchors:
            positive = self._generate_positive(anchor)
            negative = self._generate_negative(anchor)

            training_data.append({
                "statement": positive,
                "label": "plausible",
                "anchor": {
                    "head": anchor["head"],
                    "relation": anchor["relation"],
                    "tail": anchor["tail"]
                }
            })
            training_data.append({
                "statement": negative,
                "label": "fabricated",
                "anchor": {
                    "head": anchor["head"],
                    "relation": anchor["relation"],
                    "tail": anchor["tail"]
                }
            })

        return training_data

    def _random_commonsense(self) -> dict:
        self._load_anchors()
        if not self._anchors:
            return {"head": "火", "relation": "IsA", "tail": "热量来源", "weight": 1.0}
        return random.choice(self._anchors)

    def _generate_positive(self, anchor: dict) -> str:
        rel = anchor["relation"]
        templates = self.POSITIVE_TEMPLATES.get(rel)
        if not templates:
            templates = self.POSITIVE_TEMPLATES["IsA"]
        template = random.choice(templates)
        return template.format(head=anchor["head"], tail=anchor["tail"])

    def _generate_negative(self, anchor: dict) -> str:
        rel = anchor["relation"]
        anti_templates = self.NEGATIVE_TEMPLATES.get(rel)
        if not anti_templates:
            anti_templates = self.NEGATIVE_TEMPLATES["IsA"]
        anti = random.choice(anti_templates)
        negative_base = anti.format(head=anchor["head"], tail=anchor["tail"])

        if self.FABRICATION_TEMPLATES and random.random() < 0.4:
            fab = random.choice(self.FABRICATION_TEMPLATES)
            return fab.format(head=anchor["head"], tail=anchor["tail"])

        if random.random() < 0.3 and rel in self.POSITIVE_TEMPLATES:
            pos_templates = self.POSITIVE_TEMPLATES.get(rel)
            if pos_templates:
                pos = random.choice(pos_templates)
                contradiction = pos.format(
                    head=anchor["head"],
                    tail=self._flip_property(anchor["tail"])
                )
                return contradiction

        return negative_base

    def _flip_property(self, tail: str) -> str:
        flip_map = {
            "热量来源": "寒冷来源",
            "固态水": "液态火",
            "恒星": "人造卫星",
            "城市": "乡村",
            "流动": "凝固",
            "燃烧": "灭火",
            "制冷": "加热",
            "思考": "遗忘",
            "飞行": "深海潜水",
            "游泳": "飞翔",
            "食物": "剧毒物质",
            "坚硬": "柔软",
            "坚固": "易碎",
            "天体": "人造建筑",
            "自然现象": "超自然力量",
            "光学现象": "实体物质",
            "热量来源": "极寒能量源",
        }
        return flip_map.get(tail, f"非{tail}")

    def generate_curated_training_data(self, num_pairs: int = 500) -> Tuple[List[str], List[str], List[Tuple[str, int]]]:
        """
        生成策展后的训练数据，兼容 CertaintyDiscriminator 的训练接口。
        返回 (speculative_samples, fictitious_samples, test_set)
        """
        training_pairs = self.generate_training_pairs(num_pairs)

        speculative = [
            p["statement"] for p in training_pairs
            if p["label"] == "plausible"
        ]
        fictitious = [
            p["statement"] for p in training_pairs
            if p["label"] == "fabricated"
        ]

        test_set = []
        for p in training_pairs[:50]:
            label = 1 if p["label"] == "plausible" else 0
            test_set.append((p["statement"], label))

        return speculative, fictitious, test_set
