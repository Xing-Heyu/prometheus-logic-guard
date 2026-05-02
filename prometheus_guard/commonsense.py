"""
commonsense.py - Prometheus LogicGuard
CommonsenseKB + LocalCommonSenseKB + CommonSenseQuerier.
"""
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import json
import os
import re

from prometheus_guard.logger import get_logger

logger = get_logger("prometheus_guard.commonsense")


_CACHE_PATH = os.path.join(os.path.dirname(__file__), 'data', 'commonsense_cache.json')


@dataclass
class CommonSenseEntry:
    """A single commonsense knowledge entry."""
    head: str
    relation: str
    tail: str
    weight: float = 1.0


class LocalCommonSenseKB:
    """Local commonsense knowledge base backed by JSON cache or built-in data."""

    RELATION_MAP = {
        'IsA': 'IsA',
        'PartOf': 'PartOf',
        'AtLocation': 'AtLocation',
        'CapableOf': 'CapableOf',
        'HasProperty': 'HasProperty',
        'Causes': 'Causes',
        'CausesDesire': 'CausesDesire',
        'MadeOf': 'MadeOf',
        'HasPrerequisite': 'HasPrerequisite',
        'UsedFor': 'UsedFor',
    }

    FOOD_ITEMS = {'食物', '苹果', '面包', '米饭', '肉', '蔬菜', '水果', '烤鸭', '面条', '饺子', '汤',
                  'food', 'apple', 'bread', 'rice', 'meat', 'vegetable', 'fruit', 'noodle', 'soup', 'dumpling'}
    NON_FOOD_ITEMS = {'太阳', '石头', '铁', '火', '冰', '月亮', '恒星', '星球', '岩浆', '玻璃', '金属', '手电筒', '光', '影子',
                      'sun', 'stone', 'iron', 'fire', 'ice', 'moon', 'star', 'planet', 'lava', 'glass', 'metal', 'flashlight', 'light', 'shadow'}
    LIQUIDS = {'水', '牛奶', '果汁', '茶', '咖啡', '汤', '酒', '饮料',
               'water', 'milk', 'juice', 'tea', 'coffee', 'wine', 'beverage', 'liquid'}
    SOLIDS = {'冰', '石头', '铁', '木头', '金属', '玻璃', '纸', '布',
              'ice', 'stone', 'iron', 'wood', 'metal', 'glass', 'paper', 'cloth'}
    GASES = {'空气', 'air', 'gas'}
    FLAMMABLE = {'木头', '纸', '布', '汽油', '酒精', '油',
                 'wood', 'paper', 'cloth', 'gasoline', 'alcohol', 'oil'}
    NON_FLAMMABLE = {'水', '冰', '石头', '铁', '金属', '玻璃',
                     'water', 'ice', 'stone', 'iron', 'metal', 'glass'}
    FREEZABLE = {'水', '牛奶', '果汁', '液体',
                 'water', 'milk', 'juice', 'liquid'}
    NON_FREEZABLE = {'火', '火焰', '岩浆', '太阳', '闪电',
                     'fire', 'flame', 'lava', 'sun', 'lightning'}
    ANIMALS = {'人', '狗', '猫', '鸟', '鱼', '马', '牛', '羊', '猪', '鸡', '鸭',
               'person', 'dog', 'cat', 'bird', 'fish', 'horse', 'cow', 'sheep', 'pig', 'chicken', 'duck', 'human'}
    AQUATIC = {'鱼', '鸭子', '鹅', '水鸟',
               'fish', 'duck', 'goose', 'aquatic'}
    FLYING = {'鸟', '鹰', '麻雀', '燕子', '蝴蝶', '蜜蜂', '蚊子', '苍蝇',
              'bird', 'eagle', 'sparrow', 'swallow', 'butterfly', 'bee', 'mosquito', 'fly'}
    CITIES = {'北京', '上海', '纽约', '东京', '伦敦', '巴黎', '香港', '新加坡', '悉尼',
              'Beijing', 'Shanghai', 'New York', 'Tokyo', 'London', 'Paris', 'Hong Kong', 'Singapore', 'Sydney',
              'Berlin', 'Los Angeles', 'Dubai', 'Moscow', 'Chicago', 'San Francisco'}
    COUNTRIES = {'中国', '美国', '日本', '英国', '法国', '德国', '韩国', '印度', '俄罗斯',
                 'China', 'USA', 'Japan', 'UK', 'France', 'Germany', 'Korea', 'India', 'Russia'}
    EMOTIONS = {'爱', '恨', '喜欢', '讨厌', '开心', '难过', '悲伤', '愤怒', '害怕', '惊讶', '失望', '感动',
                'love', 'hate', 'like', 'dislike', 'happy', 'sad', 'angry', 'afraid', 'surprised', 'disappointed', 'touched'}

    EDIBILITY_MAP = {}
    for item in FOOD_ITEMS: EDIBILITY_MAP[item] = 0.95
    for item in NON_FOOD_ITEMS: EDIBILITY_MAP[item] = 0.01
    for item in {'喝', '吃', '吞', '咽', 'eat', 'drink', 'swallow', 'consume'}:
        for f in FOOD_ITEMS: EDIBILITY_MAP[f"{item}{f}"] = 0.95
        for nf in NON_FOOD_ITEMS: EDIBILITY_MAP[f"{item}{nf}"] = 0.01

    BURN_ACTIONS = {'燃烧', '烧', '着火', '点燃', 'burn', 'ignite', 'combust'}
    FREEZE_ACTIONS = {'冰冻', '冻结', '制冷', '冷却', 'freeze', 'cool'}
    EAT_ACTIONS = {'吃', '食用', '吞', '咽', 'eat', 'swallow', 'consume'}
    DRINK_ACTIONS = {'喝', '饮', 'drink'}
    FLY_ACTIONS = {'飞', '飞上', '飞起来', 'fly'}
    SWIM_ACTIONS = {'游', '游泳', 'swim'}
    WALK_ACTIONS = {'走', '走路', '步行', '跑', '跑步', 'walk', 'run'}
    MELT_ACTIONS = {'融化', '熔化', 'melt'}

    def __init__(self, cache_path: str = None):
        self._entries: List[CommonSenseEntry] = []
        self._cache_path = cache_path or _CACHE_PATH
        self._load_cache()

    def _load_cache(self):
        if os.path.exists(self._cache_path):
            try:
                with open(self._cache_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for entity, relations in data.items():
                    for rel in relations:
                        self._entries.append(CommonSenseEntry(
                            head=entity,
                            relation=rel.get('rel', ''),
                            tail=rel.get('target', ''),
                            weight=rel.get('weight', 1.0)
                        ))
            except Exception as e:
                logger.error("Commonsense cache load failed from %s: %s", self._cache_path, e)

    def add_entry(self, head: str, relation: str, tail: str, weight: float = 1.0):
        self._entries.append(CommonSenseEntry(head=head, relation=relation, tail=tail, weight=weight))

    def query(self, head: str = None, relation: str = None,
              tail: str = None) -> List[CommonSenseEntry]:
        results = []
        for entry in self._entries:
            if head and entry.head != head:
                continue
            if relation and entry.relation != relation:
                continue
            if tail and entry.tail != tail:
                continue
            results.append(entry)
        return results

    @property
    def entries(self) -> List[CommonSenseEntry]:
        return self._entries


class CommonSenseQuerier:
    """Queries commonsense knowledge to detect violations."""

    def __init__(self, kb: LocalCommonSenseKB):
        self.kb = kb

    def query_commonsense(self, subject: str, action: str, obj: str) -> Dict:
        action_category = self._classify_action(action)
        if action_category == 'eat':
            return self._check_eat(subject, obj)
        elif action_category == 'drink':
            return self._check_drink(subject, obj)
        elif action_category == 'burn':
            return self._check_burn(subject, obj)
        elif action_category == 'freeze':
            return self._check_freeze(subject, obj)
        elif action_category == 'fly':
            return self._check_fly(subject)
        elif action_category == 'swim':
            return self._check_swim(subject)
        elif action_category == 'walk':
            return self._check_walk(subject)
        elif action_category == 'melt':
            return self._check_melt(subject, obj)
        return {
            'violates_commonsense': False,
            'explanation': f"No specific check for {action}",
            'confidence': 0.0, 'evidence': []
        }

    def _classify_action(self, action: str) -> str:
        if action in LocalCommonSenseKB.EAT_ACTIONS: return 'eat'
        if action in LocalCommonSenseKB.DRINK_ACTIONS: return 'drink'
        if action in LocalCommonSenseKB.BURN_ACTIONS: return 'burn'
        if action in LocalCommonSenseKB.FREEZE_ACTIONS: return 'freeze'
        if action in LocalCommonSenseKB.FLY_ACTIONS: return 'fly'
        if action in LocalCommonSenseKB.SWIM_ACTIONS: return 'swim'
        if action in LocalCommonSenseKB.WALK_ACTIONS: return 'walk'
        if action in LocalCommonSenseKB.MELT_ACTIONS: return 'melt'
        return 'unknown'

    def _check_eat(self, subject: str, obj: str) -> Dict:
        edible = obj in LocalCommonSenseKB.FOOD_ITEMS
        non_edible = obj in LocalCommonSenseKB.NON_FOOD_ITEMS
        if non_edible:
            return {
                'violates_commonsense': True,
                'explanation': f"'{obj}' is not edible - cannot be eaten",
                'confidence': 0.95, 'evidence': [f'{obj} ∈ NON_FOOD_ITEMS']
            }
        if edible:
            return {'violates_commonsense': False, 'explanation': f"'{obj}' is edible",
                    'confidence': 0.0, 'evidence': []}
        entries = self.kb.query(head=obj, relation='IsA')
        for entry in entries:
            if entry.tail in LocalCommonSenseKB.NON_FOOD_ITEMS:
                return {'violates_commonsense': True,
                        'explanation': f"'{obj}' is a type of '{entry.tail}' (not edible)",
                        'confidence': 0.85, 'evidence': [f'{obj} IsA {entry.tail}']}
        return {'violates_commonsense': False,
                'explanation': f"No evidence that '{obj}' is inedible",
                'confidence': 0.0, 'evidence': []}

    def _check_drink(self, subject: str, obj: str) -> Dict:
        if obj in LocalCommonSenseKB.LIQUIDS:
            return {'violates_commonsense': False, 'explanation': f"'{obj}' is drinkable",
                    'confidence': 0.0, 'evidence': []}
        if obj in {'岩浆', '火焰'}:
            return {'violates_commonsense': True,
                    'explanation': f"'{obj}' is extremely dangerous to drink",
                    'confidence': 0.95, 'evidence': [f'{obj} is hazardous']}
        return {'violates_commonsense': False, 'explanation': '', 'confidence': 0.0, 'evidence': []}

    def _check_burn(self, subject: str, obj: str) -> Dict:
        if obj in LocalCommonSenseKB.NON_FLAMMABLE:
            return {'violates_commonsense': True,
                    'explanation': f"'{obj}' cannot burn - it is non-flammable",
                    'confidence': 0.95, 'evidence': [f'{obj} ∈ NON_FLAMMABLE']}
        entries = self.kb.query(head=obj, relation='HasProperty')
        for entry in entries:
            if '不可燃' in entry.tail or '不燃' in entry.tail:
                return {'violates_commonsense': True,
                        'explanation': f"'{obj}' has property '{entry.tail}' (non-flammable)",
                        'confidence': 0.85, 'evidence': [f'{obj} HasProperty {entry.tail}']}
        return {'violates_commonsense': False, 'explanation': '',
                'confidence': 0.0, 'evidence': []}

    def _check_freeze(self, subject: str, obj: str) -> Dict:
        if obj in LocalCommonSenseKB.NON_FREEZABLE:
            return {'violates_commonsense': True,
                    'explanation': f"'{obj}' cannot be frozen",
                    'confidence': 0.95, 'evidence': [f'{obj} ∈ NON_FREEZABLE']}
        if obj in LocalCommonSenseKB.FREEZABLE:
            return {'violates_commonsense': False,
                    'explanation': f"'{obj}' can be frozen",
                    'confidence': 0.0, 'evidence': []}
        return {'violates_commonsense': False, 'explanation': '',
                'confidence': 0.0, 'evidence': []}

    def _check_fly(self, subject: str) -> Dict:
        if subject == '人':
            return {'violates_commonsense': True,
                    'explanation': "Humans cannot fly without equipment",
                    'confidence': 0.95, 'evidence': ['Humans are not flying animals']}
        if subject in LocalCommonSenseKB.FLYING:
            return {'violates_commonsense': False, 'explanation': f'{subject} can fly',
                    'confidence': 0.0, 'evidence': []}
        entries = self.kb.query(head=subject, relation='CapableOf')
        for entry in entries:
            if '飞' in entry.tail:
                return {'violates_commonsense': False,
                        'explanation': f'{subject} CapableOf {entry.tail}',
                        'confidence': 0.0, 'evidence': [f'{subject} CapableOf {entry.tail}']}
        return {'violates_commonsense': False, 'explanation': '',
                'confidence': 0.0, 'evidence': []}

    def _check_swim(self, subject: str) -> Dict:
        if subject in LocalCommonSenseKB.AQUATIC:
            return {'violates_commonsense': False, 'explanation': f'{subject} can swim',
                    'confidence': 0.0, 'evidence': []}
        if subject == '人':
            return {'violates_commonsense': False, 'explanation': 'Humans can swim',
                    'confidence': 0.0, 'evidence': []}
        return {'violates_commonsense': False, 'explanation': '',
                'confidence': 0.0, 'evidence': []}

    def _check_walk(self, subject: str) -> Dict:
        if subject in {'鱼'}:
            return {'violates_commonsense': True,
                    'explanation': "Fish cannot walk on land",
                    'confidence': 0.90, 'evidence': ['Fish are aquatic animals']}
        return {'violates_commonsense': False, 'explanation': '',
                'confidence': 0.0, 'evidence': []}

    def _check_melt(self, subject: str, obj: str) -> Dict:
        if subject in {'闪电', '火'}:
            return {'violates_commonsense': True,
                    'explanation': f"'{subject}' cannot melt things; melting requires sustained heat",
                    'confidence': 0.80, 'evidence': [f'{subject} cannot melt']}
        return {'violates_commonsense': False, 'explanation': '',
                'confidence': 0.0, 'evidence': []}


class CommonsenseKB:
    """Commonsense knowledge base backed by ConceptNet local cache."""

    CAPABLEOF_TO_ACTION = {
        '吃': '可食用', '喝': '可饮用', '飞': '可飞行',
        '游': '可游泳', '游泳': '可游泳', '走': '可行走', '跑': '可跑动',
        '燃烧': '可燃烧', '冰冻': '不可冰冻', '冻结': '不可冻结',
        '制冷': '不可制冷', '融化': '可融化',
    }

    def __init__(self):
        self._cache: Dict[str, List[Dict]] = {}
        self._load_cache()

    def _load_cache(self):
        try:
            with open(_CACHE_PATH, 'r', encoding='utf-8') as f:
                self._cache = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self._cache = {}

    def query(self, entity: str) -> List[Dict]:
        """Query commonsense relations for an entity. Returns list of {rel, target, weight}."""
        results = self._cache.get(entity, [])
        expansions = set()
        for entry in results:
            if entry['rel'] == 'IsA':
                parent = entry['target']
                if parent not in expansions:
                    expansions.add(parent)
                    parent_entries = self._cache.get(parent, [])
                    for pe in parent_entries:
                        results.append({
                            'rel': f"_inherited_{pe['rel']}",
                            'target': pe['target'],
                            'weight': pe['weight'] * 0.9,
                        })
        return results

    def check_conflict(self, entity1: str, rel: str, entity2: str) -> Dict:
        """Check if entity2 conflicts with entity1's commonsense relations."""
        entries = self._cache.get(entity1, [])
        if rel == 'IsA':
            for entry in entries:
                if entry['rel'] == 'IsA' and entry['target'] == entity2:
                    return {
                        'conflict': False,
                        'confidence': entry.get('weight', 5.0) / 10.0,
                        'reason': f'{entity1} IsA {entity2} confirmed (weight={entry["weight"]})'
                    }
            return {
                'conflict': None,
                'confidence': 0.0,
                'reason': f'No IsA relation found for {entity1} → {entity2}'
            }
        return {'conflict': False, 'confidence': 0.0}

    def query_commonsense_weight(self, query: str) -> Dict:
        """Weight-based commonsense check. Derives from cache data."""
        action, obj = self._parse_action_object(query)
        if action is None or obj is None:
            return {'query': query, 'weight': 0.5, 'source': 'unparseable', 'verdict': 'ambiguous'}

        entries = self._cache.get(obj, [])
        if not entries:
            return {'query': query, 'weight': 0.5, 'source': 'unknown_entity', 'verdict': 'ambiguous'}

        if action == '吃':
            return self._check_edibility(query, obj, entries)
        elif action == '喝':
            return self._check_drinkability(query, obj, entries)
        elif action == '燃烧':
            return self._check_flammability(query, obj, entries, action='燃烧')
        elif action == '冰冻':
            return self._check_freezability(query, obj, entries)
        elif action == '飞':
            return self._check_flight(query, obj, entries)
        elif action == '走':
            return self._check_walkability(query, obj, entries)
        elif action == '融化':
            return self._check_meltability(query, obj, entries)

        return {'query': query, 'weight': 0.5, 'source': 'cache_lookup', 'verdict': 'ambiguous'}

    def _parse_action_object(self, query: str):
        actions = ['吃', '喝', '燃烧', '冰冻', '飞', '走', '跑', '游', '融化',
                   '步行', '吞', '食用', '射击', '冰冻', '加热', '制冷']
        for action in sorted(actions, key=len, reverse=True):
            if action in query:
                parts = query.split(action)
                if len(parts) >= 2:
                    obj = parts[-1].strip()
                    if obj:
                        return action, obj
                idx = query.index(action)
                obj = query[idx + len(action):].strip()
                if obj:
                    return action, obj
        return None, None

    def _check_edibility(self, query, obj, entries):
        for entry in entries:
            if entry['rel'] == 'IsA' and entry['target'] in ('食物', '水果', '蔬菜', '肉类', '可食用'):
                return {'query': query, 'weight': 0.95, 'source': f'cache:{obj} IsA {entry["target"]}',
                        'verdict': 'reasonable'}
        for entry in entries:
            if entry['rel'] == 'UsedFor' and '吃' in entry.get('target', ''):
                return {'query': query, 'weight': 0.90, 'source': f'cache:{obj} UsedFor {entry["target"]}',
                        'verdict': 'reasonable'}
        for entry in entries:
            if entry['rel'] == 'IsA' and entry['target'] in ('恒星', '天体', '矿物', '电器', '现象'):
                return {'query': query, 'weight': 0.01, 'source': f'cache:{obj} IsA {entry["target"]}',
                        'verdict': 'unreasonable'}
        return {'query': query, 'weight': 0.3, 'source': 'cache:inedible', 'verdict': 'unreasonable'}

    def _check_drinkability(self, query, obj, entries):
        for entry in entries:
            if entry['rel'] == 'IsA' and entry['target'] in ('液体', '饮料', '饮品'):
                return {'query': query, 'weight': 0.95, 'source': f'cache:{obj} IsA {entry["target"]}',
                        'verdict': 'reasonable'}
        for entry in entries:
            if entry['rel'] == 'IsA' and entry['target'] in ('天体', '矿物', '电器'):
                return {'query': query, 'weight': 0.02, 'source': f'cache:{obj} IsA {entry["target"]}',
                        'verdict': 'unreasonable'}
        return {'query': query, 'weight': 0.4, 'source': 'cache:undrinkable', 'verdict': 'unreasonable'}

    def _check_flammability(self, query, obj, entries, action='燃烧'):
        for entry in entries:
            if entry['rel'] == 'CapableOf' and entry['target'] == '燃烧':
                return {'query': query, 'weight': 0.90, 'source': f'cache:{obj} CapableOf 燃烧',
                        'verdict': 'reasonable'}
            if entry['rel'] == 'HasProperty' and entry['target'] == '可燃':
                return {'query': query, 'weight': 0.95, 'source': f'cache:{obj} HasProperty 可燃',
                        'verdict': 'reasonable'}
        for entry in entries:
            if entry['rel'] == 'HasProperty' and entry['target'] in ('不可燃', '流动', '湿', '透明'):
                return {'query': query, 'weight': 0.01, 'source': f'cache:{obj} HasProperty {entry["target"]}',
                        'verdict': 'unreasonable'}
            if entry['rel'] == 'IsA' and entry['target'] in ('液体',):
                return {'query': query, 'weight': 0.01, 'source': f'cache:{obj} IsA {entry["target"]}',
                        'verdict': 'unreasonable'}
        for entry in entries:
            if entry['rel'] == 'CapableOf' and '灭火' in str(entry.get('target', '')):
                return {'query': query, 'weight': 0.01, 'source': f'cache:{obj} CapableOf 灭火',
                        'verdict': 'unreasonable'}
        return {'query': query, 'weight': 0.3, 'source': 'cache:non_flammable', 'verdict': 'unreasonable'}

    def _check_freezability(self, query, obj, entries):
        for entry in entries:
            if entry['rel'] == 'HasProperty' and entry['target'] == '热':
                return {'query': query, 'weight': 0.01, 'source': f'cache:{obj} HasProperty 热',
                        'verdict': 'unreasonable'}
            if entry['rel'] == 'IsA' and entry['target'] in ('现象', '天体'):
                return {'query': query, 'weight': 0.01, 'source': f'cache:{obj} IsA {entry["target"]}',
                        'verdict': 'unreasonable'}
            if entry['rel'] == 'CapableOf' and entry['target'] == '燃烧':
                return {'query': query, 'weight': 0.01, 'source': f'cache:{obj} CapableOf 燃烧',
                        'verdict': 'unreasonable'}
        for entry in entries:
            if entry['rel'] == 'HasPrerequisite' and entry['target'] == '低温':
                return {'query': query, 'weight': 0.90, 'source': f'cache:{obj} HasPrerequisite 低温',
                        'verdict': 'reasonable'}
        return {'query': query, 'weight': 0.3, 'source': 'cache:non_freezable', 'verdict': 'unreasonable'}

    def _check_flight(self, query, obj, entries):
        for entry in entries:
            if entry['rel'] == 'CapableOf' and '飞' in str(entry.get('target', '')):
                return {'query': query, 'weight': 0.95, 'source': f'cache:{obj} CapableOf {entry["target"]}',
                        'verdict': 'reasonable'}
        for entry in entries:
            if entry['rel'] == 'IsA' and entry['target'] in ('动物',) and obj == '鸟':
                return {'query': query, 'weight': 0.95, 'source': 'cache:bird_can_fly', 'verdict': 'reasonable'}
        return {'query': query, 'weight': 0.05, 'source': 'cache:cannot_fly', 'verdict': 'unreasonable'}

    def _check_walkability(self, query, obj, entries):
        for entry in entries:
            if entry['rel'] == 'IsA' and entry['target'] in ('动物',):
                return {'query': query, 'weight': 0.90, 'source': f'cache:{obj} IsA 动物',
                        'verdict': 'reasonable'}
            if entry['rel'] == 'CapableOf' and '走路' in str(entry.get('target', '')):
                return {'query': query, 'weight': 0.95, 'source': f'cache:{obj} CapableOf 走路',
                        'verdict': 'reasonable'}
        for entry in entries:
            if entry['rel'] == 'IsA' and entry['target'] in ('天体', '矿物', '液体', '气体'):
                return {'query': query, 'weight': 0.01, 'source': f'cache:{obj} IsA {entry["target"]}',
                        'verdict': 'unreasonable'}
        return {'query': query, 'weight': 0.4, 'source': 'cache:cannot_walk', 'verdict': 'unreasonable'}

    def _check_meltability(self, query, obj, entries):
        for entry in entries:
            if entry['rel'] == 'MadeOf' and entry['target'] == '水':
                return {'query': query, 'weight': 0.95, 'source': f'cache:{obj} MadeOf 水',
                        'verdict': 'reasonable'}
            if entry['rel'] == 'HasPrerequisite' and entry['target'] == '低温':
                return {'query': query, 'weight': 0.85, 'source': f'cache:{obj} HasPrerequisite 低温',
                        'verdict': 'reasonable'}
        for entry in entries:
            if entry['rel'] == 'IsA' and entry['target'] in ('恒星', '现象'):
                return {'query': query, 'weight': 0.02, 'source': f'cache:{obj} IsA {entry["target"]}',
                        'verdict': 'unreasonable'}
        return {'query': query, 'weight': 0.3, 'source': 'cache:non_meltable', 'verdict': 'unreasonable'}
