# -*- coding: utf-8 -*-
"""
NNU旅行社 - FastAPI 后端
包装现有 agent/services 层，为纯前端 SPA 提供 REST API
"""
import sys
import secrets
from collections import OrderedDict
from threading import Lock
from time import monotonic
import numpy as np
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'matchrip_agent_demo'))

app = FastAPI(title="NNU旅行社 API")
store = None
sessions = OrderedDict()
session_lock = Lock()
# 模型在推理时暂存当前图的上下文。请求按序使用同一份模型权重。
model_lock = Lock()
SESSION_TTL = 3600
MAX_SESSIONS = 128


def current_agent(request: Request, response: Response):
    from matchrip_agent_demo.agent.graph import MatchripAgent
    now = monotonic()
    token = request.cookies.get('matchrip_session')
    with session_lock:
        while sessions and next(iter(sessions.values()))[0] <= now:
            sessions.popitem(last=False)
        existing = sessions.pop(token, None)
        if existing:
            agent = existing[1]
        else:
            token = secrets.token_urlsafe(32)
            agent = MatchripAgent(store)
            if len(sessions) >= MAX_SESSIONS:
                sessions.popitem(last=False)
        sessions[token] = (now + SESSION_TTL, agent)
    response.set_cookie('matchrip_session', token, max_age=SESSION_TTL,
                        httponly=True, secure=request.url.scheme == 'https', samesite='lax')
    response.headers['Cache-Control'] = 'no-store'
    return agent


class ChatRequest(BaseModel):
    message: str


class SurveyRequest(BaseModel):
    profile: dict


def _json_safe(obj):
    """递归处理 numpy 类型，确保 JSON 可序列化"""
    import math
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(i) for i in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


@app.on_event("startup")
def startup():
    global store
    from matchrip_agent_demo.services.artifact_loader import load_artifacts
    print("[API] Loading artifacts...")
    store = load_artifacts()
    print("[API] Ready.")


@app.get("/")
def index():
    html = Path(__file__).parent / "static" / "index.html"
    return FileResponse(str(html), media_type="text/html")


@app.post("/api/chat")
def chat(req: ChatRequest, agent=Depends(current_agent)):
    try:
        with model_lock:
            result = agent.process(req.message)
        return _json_safe(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"response_text": f"推荐服务出错: {e}", "route": None,
                "explanation": None, "action": "error"}


@app.post("/api/survey")
def survey(req: SurveyRequest, agent=Depends(current_agent)):
    with model_lock:
        agent.set_survey_profile(req.profile)
    return {"ok": True}


@app.post("/api/reset")
def reset(agent=Depends(current_agent)):
    with model_lock:
        agent.reset()
    return {"ok": True}


@app.get("/api/status")
def status(agent=Depends(current_agent)):
    with model_lock:
        parsed = getattr(agent.state, 'parsed_request', {})
        route = agent.state.current_route or None
        explanation = agent.state.explanation or None
        return _json_safe({
            "parsed_request": parsed,
            "has_route": bool(route),
            "has_explanation": bool(explanation),
            "route": route,
            "explanation": explanation,
        })


@app.get("/api/pois")
def pois(city: Optional[str] = None, culture: Optional[str] = None,
         grade: Optional[str] = None, search: Optional[str] = None,
         price_min: float = Query(0), price_max: float = Query(300)):
    filtered = store.poi_index
    if search:
        # 模糊搜索景点名
        kw = search.strip().lower()
        filtered = [p for p in filtered if kw in p['name'].lower()]
        return _json_safe(filtered[:20])
    if city:
        filtered = [p for p in filtered if p['city'] == city]
    if culture:
        filtered = [p for p in filtered if culture in p.get('culture', '')]
    if grade:
        filtered = [p for p in filtered if grade in p.get('grade', '')]
    filtered = [p for p in filtered if price_min <= p.get('price', 0) <= price_max]
    return _json_safe(filtered)


@app.get("/api/pois/cities")
def poi_cities():
    return sorted(set(p['city'] for p in store.poi_index))


@app.get("/api/poi/{name}/intro")
def poi_intro(name: str):
    try:
        from matchrip_agent_demo.services.poi_intro_service import get_poi_intro
        poi = next((p for p in store.poi_index if p['name'] == name), None)
        if not poi:
            return {"intro": f"{name}是一处值得游览的景点。", "tips": "", "best_season": "", "highlight": ""}
        result = get_poi_intro(name, poi.get('city', ''),
                               poi.get('culture', ''), poi.get('price', 0))
        return result
    except Exception as e:
        print(f"[API] poi_intro error: {e}")
        return {"intro": f"{name}是一处值得游览的景点。", "tips": "", "best_season": "", "highlight": ""}


@app.get("/api/heatmap")
def heatmap():
    hm = store.sd_heatmap
    if not hm:
        return {"error": "no heatmap data"}
    from matchrip_agent_demo.services.explanation_service import USER_TYPE_LABELS, ROUTE_TYPE_LABELS
    return _json_safe({
        "user_types": [USER_TYPE_LABELS.get(t, f"类型{t}") for t in hm['user_types']],
        "route_types": [ROUTE_TYPE_LABELS.get(t, f"类型{t}") for t in hm['route_types']],
        "probability_matrix": hm['probability_matrix'],
        "lift_matrix": hm.get('lift_matrix', []),
    })


# 静态文件
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# assets 目录（logo等）
assets_dir = Path(__file__).parent / "assets"
if assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
