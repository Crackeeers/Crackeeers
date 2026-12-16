# 中文游记行程链提取

[下载 V2.3 完整包](https://github.com/Crackeeers/Crackeeers/raw/main/skills/travelogue-itinerary-extraction/travelogue-itinerary-extraction-v2.3.zip) · [提取规则](SKILL.md) · [行为评测用例](evals/evals.json)

本目录供在线阅读。**运行时请下载并解压完整包**，其中包含地名候选表、映射源表与复核清单。打开解压后的 `travelogue-itinerary-extraction/SKILL.md`，按任务选择规则。

## 一次旅行如何表示

> 从南京出发，在昆明换机，在大理游洱海并住两晚，回到南京。

对应的主链为南京（出发）→ 昆明（中转）→ 大理（游览、住宿）→ 南京（返程）。这条记录包含三个不同的停靠城市，明确游览的目的地只有一个。切换到 297 城口径时，大理所在的自治州留下断点，避免推断出昆明直接返回南京。

## 离线验证

语言模型负责阅读游记并生成结构化结果。Python 3.9+ 脚本负责地名匹配和结果校验。在完整包的技能目录运行以下命令。

```bash
python scripts/test_contract.py
python scripts/test_map.py
python scripts/map_nodes.py assets/examples/input.jsonl mapped.jsonl review.csv
python scripts/check.py mapped.jsonl --views
```

示例使用合成数据。离线测试覆盖结构、证据引用和城市口径转换。真实游记提取准确率仍待人工标注评估。公开版已遮盖一条酒店名称中的疑似电话号码。

地名候选来源及使用限制见[地理映射说明](references/geography.md)。部分候选来自 [Zheng 等的公开数据](https://doi.org/10.6084/m9.figshare.30184726)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），经整理用于地名匹配。
