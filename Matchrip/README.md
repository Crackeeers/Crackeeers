# Matchrip 个性化旅游线路推荐智能体

告诉 Matchrip「我想在南京玩一天，喜欢文化和美食，请推荐 3 个景点」。它会从景点库中选出行程，结合你的偏好解释推荐理由，还可以根据新条件调整路线。

[在线体验](https://huggingface.co/spaces/Crackeeers/NNU-Travel-Agent) · [产品演示](https://www.modelscope.cn/studios/Crackers/Bingran-Portfolio?mode=full&app_path=%2Fmatchrip-demo.html)

## 项目与模型

王炳然担任国家级大学生创新训练计划项目第一负责人，独立完成 MultiGraph-GatedGraph-TransLSTM 模型设计、实验实现和前后端开发，开发过程中使用 Claude Code 与 Codex。团队成员协助数据收集和材料填报。

这个演示版包含江苏 13 个城市的 727 个景点、模型权重、五类景点关系图和三类游客的群体画像。每次推荐根据当前会话输入生成兴趣向量。公开数据只保留游客类型的汇总统计。

原部署包的权重文件提供 86 组参数，其余 16 组由原有模型代码在启动时初始化。

## 本地运行

Windows 安装 Python 后，完整解压并双击本目录的 `一键启动.bat`。第一次运行需要联网安装依赖。也可以在本目录使用 Python 3.11 或 3.12 手动启动。

```sh
python -m venv .venv
```

在 macOS 或 Linux 执行 `source .venv/bin/activate`，在 Windows 命令提示符执行 `.venv\Scripts\activate`。然后运行以下命令。

```sh
python -m pip install -r requirements.txt
python matchrip_agent_demo/run_web.py
```

服务启动后在浏览器打开 <http://127.0.0.1:7860>。首次载入模型需要一些时间。停止服务可按 Ctrl+C。

## 对话与数据

本地模式可通过规则解析出行需求并用推荐模型生成行程。要启用 DeepSeek 语言理解，可把 `matchrip_agent_demo/.env.example` 复制为同目录的 `.env`，在本机填写自己的 `DEEPSEEK_API_KEY`。启用后，发起模型调用的对话内容会发送给所配置的服务商。

网页会话各自保存临时偏好与路线，空闲一小时后失效。展示版不写入问卷或行为日志。模型和景点数据位于 `matchrip_agent_demo/data/demo_assets/`，路线生成实现位于 `src/generation/`，智能体工作流位于 `matchrip_agent_demo/agent/`。
