# -*- coding: utf-8 -*-
"""
景点介绍服务：用 DeepSeek 生成景点介绍 + 注意事项
带缓存，同一景点只调用一次
"""
import json
from pathlib import Path
from typing import Dict, Optional

_CACHE_FILE = Path(__file__).resolve().parent.parent / 'data' / 'demo_assets' / 'poi_intro_cache.json'
_cache: Dict[str, Dict] = {}

_SYSTEM = """你是一个专业的江苏省旅游导游。请为以下景点生成简短介绍。

严格输出 JSON：
{
  "intro": "2-3句话的景点介绍，生动有趣",
  "tips": "1-2条实用注意事项",
  "best_season": "最佳游览季节",
  "highlight": "一句话亮点推荐"
}

要求：语言亲切自然，像朋友推荐一样。不要生硬的百科风格。"""


def _load_cache():
    global _cache
    if not _cache and _CACHE_FILE.exists():
        try:
            _cache = json.loads(_CACHE_FILE.read_text(encoding='utf-8'))
        except Exception:
            _cache = {}


def _save_cache():
    try:
        _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_FILE.write_text(
            json.dumps(_cache, ensure_ascii=False, indent=2),
            encoding='utf-8'
        )
    except Exception:
        pass


def get_poi_intro(name: str, city: str = "",
                  culture: str = "", price: float = 0) -> Dict:
    """
    获取景点介绍，优先缓存，其次 LLM，最后 fallback
    """
    _load_cache()
    key = name.strip()
    if key in _cache:
        return _cache[key]

    result = _fetch_from_llm(name, city, culture, price)
    if result:
        _cache[key] = result
        _save_cache()
        return result

    return _fallback_intro(name, city, culture, price)


def _fetch_from_llm(name, city, culture, price) -> Optional[Dict]:
    try:
        from .llm_client import chat_json, is_available
        if not is_available():
            return None
        culture_clean = culture.replace('Cultural Attribute=', '')
        user_msg = (
            f"景点名称：{name}\n"
            f"所在城市：{city}\n"
            f"文化属性：{culture_clean}\n"
            f"门票价格：{'免费' if price == 0 else f'{price:.0f}元'}"
        )
        return chat_json(_SYSTEM, user_msg, temperature=0.7)
    except Exception:
        return None


def _fallback_intro(name, city, culture, price) -> Dict:
    culture_clean = culture.replace('Cultural Attribute=', '')
    price_text = '免费开放' if price == 0 else f'门票{price:.0f}元'
    return {
        'intro': f'{name}位于{city}，是一处{culture_clean}类景点，{price_text}。',
        'tips': '建议穿舒适的鞋子，带好防晒用品。',
        'best_season': '四季皆宜',
        'highlight': f'{city}值得一去的好地方',
    }
