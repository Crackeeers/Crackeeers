FROM python:3.11-slim
WORKDIR /app
ENV MATCHRIP_HOST=0.0.0.0
COPY requirements.txt .
RUN python -m pip install --no-cache-dir "torch>=2.5.1,<3" --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 7860
CMD ["python", "matchrip_agent_demo/run_web.py"]
