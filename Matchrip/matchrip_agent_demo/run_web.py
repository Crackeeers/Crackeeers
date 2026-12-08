# -*- coding: utf-8 -*-
"""启动 NNU旅行社 纯前端版本"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn
if __name__ == "__main__":
    uvicorn.run("matchrip_agent_demo.api_server:app",
                host=os.environ.get("MATCHRIP_HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "7860")))
