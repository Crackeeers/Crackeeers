# 中文游记行程链提取

**V2.4** · [技能入口](SKILL.md) · [城市链规则](references/flow.md) · [证据校验](references/upgrade.md)

从中文游记中恢复作者实际经历的旅行。按独立行程切分，每次停靠记录地名、角色、段号与原文短引。将出发、游览、住宿、中转和返程按时间顺序组织为城市访问序列，保留离开后的回访。

例如，从南京出发，在昆明换机，在大理游洱海并住两晚，回到南京。停靠链为南京 → 昆明 → 大理 → 南京。在 297 城视图中，大理所在的自治州保留为断点，昆明与南京之间不新增直达记录。

## 城市链提取精度

![300 篇开发参照游记、六种方法的节点 F1、有向边 F1、序列 Dice 和整链完全匹配率](figures/accuracy.png)

300 篇携程游记参与过规则开发。此处按统一的 337 单元名录复算六种方法的归档预测，采用地名修复前的结果。V2.4 紧凑模式整链匹配 222 篇（74.00%），同一基础模型使用常规指令时匹配 141 篇（47.00%）。在至少两个可识别站次的 106 篇中，两者分别匹配 55 篇和 27 篇。该结果用于开发对照，未进行独立盲测。

[评测口径](references/evaluation.md) · [结果 CSV](evals/benchmark.csv) · [计分脚本](scripts/benchmark.py) · [图形源码](scripts/plot_accuracy.py)

## 使用方法

将本目录保存至本地，进入 travelogue-itinerary-extraction 目录。紧凑模式和精度计分可以直接运行。完整节点模式另需从[已发布的 V2.3 资源包](./travelogue-itinerary-extraction-v2.3.zip)复制 assets 下的名录、映射表与 source 目录，保留本版 examples 和脚本。语言模型依照 SKILL.md 生成结构化记录，离线程序使用 Python 3.9 或更高版本。紧凑城市链与完整节点模式分别使用 flow_audit.py 和 check.py。

```bash
python scripts/test_flow.py
python scripts/test_benchmark.py
python scripts/flow_audit.py assets/examples/flow.jsonl
# 以下命令需要地名表
python scripts/test_contract.py
python scripts/test_map.py
python scripts/map_nodes.py assets/examples/input.jsonl mapped.jsonl review.csv
python scripts/check.py mapped.jsonl --views
```

按[评测规程](references/evaluation.md)准备自有配对结果，在本地执行 `python scripts/benchmark.py predictions.csv scores.csv`。图形脚本读取公开汇总表，另需 Matplotlib 与中文字体。仓库仅提供合成用例和聚合指标，未公开游记正文或逐篇预测。

部分地名候选由 [Zheng 等公开数据](https://doi.org/10.6084/m9.figshare.30184726)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）整理。处理原始资源时请先遮盖联系方式。详见[地理映射](references/geography.md)。
