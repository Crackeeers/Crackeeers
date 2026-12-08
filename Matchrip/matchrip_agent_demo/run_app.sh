#!/bin/bash
echo "========================================"
echo " MATCHRIP 智能旅游路线推荐系统"
echo "========================================"
echo ""

cd "$(dirname "$0")/.."

echo "[1/2] 检查依赖..."
python3 -c "import streamlit; import torch; print('OK')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "缺少依赖，正在安装..."
    pip install -r matchrip_agent_demo/requirements.txt
fi

echo "[2/2] 启动系统..."
echo "浏览器将自动打开 http://localhost:8501"
echo "按 Ctrl+C 停止"
echo ""
python3 -m streamlit run matchrip_agent_demo/app.py --server.port 8501
