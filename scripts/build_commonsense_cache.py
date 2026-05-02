#!/usr/bin/env python3
"""
build_commonsense_cache.py - One-time ConceptNet extraction for Prometheus-1.
Extracts commonsense relations for target vocabulary into local JSON cache.

Usage:
    python scripts/build_commonsense_cache.py

Requires:
    pip install conceptnet-lite
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

TARGET_VOCABULARY = [
    # Action verbs
    '吃', '喝', '走', '跑', '飞', '游泳', '呼吸', '燃烧', '冻结', '融化',
    '推', '拉', '扔', '接', '说', '听', '看', '写', '读', '买', '卖',
    '给', '拿', '送', '开', '关',
    # Physical entities
    '火', '冰', '水', '空气', '光', '影子', '声音', '石头', '木头', '金属',
    '玻璃', '布', '纸',
    # Spatial entities
    '城市', '国家', '北京', '上海', '纽约', '伦敦', '中国', '美国', '日本',
    '英国', '法国', '德国',
    # Emotion concepts
    '爱', '恨', '害怕', '高兴', '悲伤', '愤怒', '惊讶',
    # Time concepts
    '秒', '分钟', '小时', '天', '周', '月', '年',
    '早上', '中午', '晚上', '春天', '夏天', '秋天', '冬天',
    # Cognitive concepts
    '知道', '相信', '怀疑', '忘记', '记得', '理解', '误解', '证明', '反驳',
    # Additional key entities
    '太阳', '月亮', '恒星', '行星', '食物', '人类', '鸟', '鱼',
    '闪电', '雪山', '岩浆', '火焰', '冰箱',
]

TARGET_RELATIONS = [
    'IsA', 'PartOf', 'AtLocation', 'CapableOf',
    'HasProperty', 'Causes', 'CausesDesire',
    'MadeOf', 'HasPrerequisite', 'UsedFor',
]

WEIGHT_THRESHOLD = 2.0

OUTPUT_PATH = os.path.join(
    os.path.dirname(__file__), '..', 'prometheus_guard', 'data', 'commonsense_cache.json'
)


def build_cache():
    """Extract commonsense relations from ConceptNet and save to JSON cache."""
    try:
        from conceptnet_lite import Label, edges_for
    except ImportError:
        print("Error: conceptnet-lite not installed.")
        print("Install with: pip install conceptnet-lite")
        sys.exit(1)

    print(f"Target vocabulary: {len(TARGET_VOCABULARY)} words")
    print(f"Target relations: {TARGET_RELATIONS}")
    print(f"Weight threshold: >= {WEIGHT_THRESHOLD}")
    print()

    cache = {}
    total_entries = 0

    for word in TARGET_VOCABULARY:
        relations_list = []
        try:
            label = Label.get(text=word, language='zh')
            if label is None:
                print(f"  [{word}] Label not found in ConceptNet, skipping")
                continue

            for rel_type in TARGET_RELATIONS:
                edges = edges_for(label, same_language=True, filter=lambda e: (
                    e.relation.name == f'/r/{rel_type}' and
                    e.weight >= WEIGHT_THRESHOLD
                ))
                for edge in edges.list(value=100):
                    target_text = edge.end.text if edge.end.language == 'zh' else edge.end.text
                    relations_list.append({
                        'rel': rel_type,
                        'target': target_text,
                        'weight': round(float(edge.weight), 1),
                    })

            cache[word] = relations_list
            total_entries += len(relations_list)
            print(f"  [{word}] Found {len(relations_list)} relations")

        except Exception as e:
            print(f"  [{word}] Error: {e}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

    words_with_data = sum(1 for v in cache.values() if v)
    print(f"\nDone! {total_entries} total relations across {words_with_data}/{len(TARGET_VOCABULARY)} words")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == '__main__':
    build_cache()
