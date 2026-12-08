# -*- coding: utf-8 -*-
"""
统一 LLM 客户端：封装 DeepSeek API（OpenAI 兼容）
失败时 fallback 到规则模式
"""
import os
import json
from pathlib import Path
from typing import Optional, Dict, Any

# 加载 .env
_env_path = Path(__file__).resolve().parent.parent / '.env'
if _env_path.exists():
    for line in _env_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            os.environ.setdefault(k.strip(), v.strip())

_API_KEY = os.getenv('DEEPSEEK_API_KEY', '')
_BASE_URL = os.getenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com')
_MODEL = os.getenv('DEEPSEEK_MODEL', 'deepseek-chat')

_client = None


def _get_client():
    global _client
    if _client is not None:
        return _client
    if not _API_KEY:
        raise RuntimeError(
            "DEEPSEEK_API_KEY 未设置。"
            "请在 matchrip_agent_demo/.env 中配置。"
        )
    try:
        from openai import OpenAI
    except ImportError:
        raise RuntimeError(
            "需要安装 openai 库: pip install openai"
        )
    _client = OpenAI(api_key=_API_KEY, base_url=_BASE_URL)
    return _client


def chat_text(system_prompt: str, user_prompt: str,
              temperature: float = 0.3,
              timeout: int = 15,
              history: list = None) -> Optional[str]:
    """
    调用 LLM 返回纯文本
    失败返回 None（调用方自行 fallback）
    history: 对话历史 [{'role': 'user'/'assistant', 'content': '...'}]
    """
    try:
        client = _get_client()
        messages = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})
        resp = client.chat.completions.create(
            model=_MODEL,
            messages=messages,
            temperature=temperature,
            timeout=timeout,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"[LLM] chat_text failed: {e}")
        return None


def chat_json(system_prompt: str, user_prompt: str,
              temperature: float = 0.1,
              timeout: int = 15,
              history: list = None) -> Optional[Dict]:
    """
    调用 LLM 返回 JSON dict
    失败返回 None
    """
    text = chat_text(system_prompt, user_prompt,
                     temperature=temperature, timeout=timeout,
                     history=history)
    if text is None:
        return None
    # 提取 JSON（兼容 markdown code block）
    text = text.strip()
    if text.startswith('```'):
        lines = text.split('\n')
        lines = [l for l in lines if not l.strip().startswith('```')]
        text = '\n'.join(lines)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 尝试找第一个 { 到最后一个 }
        start = text.find('{')
        end = text.rfind('}')
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end+1])
            except json.JSONDecodeError:
                pass
        print(f"[LLM] JSON parse failed: {text[:200]}")
        return None


def is_available() -> bool:
    """检查 LLM 是否可用"""
    return bool(_API_KEY)
