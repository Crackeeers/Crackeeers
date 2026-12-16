# 模型输出与批次交付

## 模型指令与数据契约

调用时把本节及第一节作为语义规则，另附带编号的来源文本。每篇只返回一个严格 JSON 对象，禁止 Markdown、NaN、重复键、解释尾文。首轮输出不生成行政代码、距离、季节、网络边或统计结果。下列最小示例为合成数据。

```json
{"note_id":"demo","status":"actual","flags":[],"trips":[{"trip_id":"demo-01","context":{},"nodes":[{"id":"n1","place":"杭州","roles":["visit"],"evidence":[["P1","在杭州游览西湖"]]}],"pois":[],"legs":[]}]}
```

- 根字段固定为 note_id、status（actual/non_trip/review）、flags（字符串数组）、trips。actual 至少一趟，non_trip 为空，review 必须说明原因。每趟含 trip_id、context、nodes、pois、legs。ID 在所属层级唯一，数组依旅行顺序排列。缺失数组用 []，未知标量用 null。下列可选字段未给出均按未知处理，导出时补空列。无事实依据不填“否”。
- context 为字段名到事实对象的映射。每个事实写成 {"value":3,"evidence":[["P2","我们一共三人"]]}。可加 unit、precision、confidence、conflict、alternatives、missing_reason。证据为 [来源键,逐字短引] 数组。每条证据须支持具体断言。日期精度保留到原文所给年月日，不填默认月份或年份。冲突时原值分别留存，无法裁定则 value=null 并在 flags 记录。提取置信度不能替代人工准确率。
- 核心情境字段为 origin_city、return_city、departure_date、return_date、trip_days、trip_complete、trip_scope、travel_with、group_size、per_capita_cost、total_cost、transport_modes、self_driving、organization_type。扩展字段为 residence_city、trip_nights、has_children、has_elderly、travel_budget、travel_purpose、previous_visit、plan_change。出游动机和决策仅收明确自述。逐趟归属不明的整篇元数据不能复制到多趟旅行。
- 同伴保留原词，另归独自、情侣或夫妻、朋友、亲子、与父母、其他家庭、同事或团队、混合、未知。人数含作者，同行关系不推出人数或年龄。组织方式区分自由行、跟团、半自由行、定制、其他或未知。交通方式可多选，分清自驾、租车自驾、包车、高铁动车、普通火车、飞机、客运、轮船、骑行、徒步。仅“坐车”不判自驾。
- 费用注明币种、每人或全团、全程或分段、预算或实付。未说明单位和范围时保留原词，禁止默认人民币或人均。零值复核，住宿晚数与游玩天数分开。携程 depart_time 缺失不能用 publish_time 或旧 travel_time 补齐。旧 travel_type 无可靠字典时不编码。
- nodes 元素必含 id、place、roles、evidence。pois 必含 id、node_id、place、evidence，仅记录实际访问的景点或活动场所。legs 必含 id、from_id、to_id、evidence，仅记录有移动证据的相邻停靠段，索引到同一趟的节点。只有顺序时不虚构移动段。多次访问同城用不同 ID。
- 三类元素均可带 facts，结构同 context。节点字段为 province、city、county、visit_day、visit_date、arrival_time、leave_time、stay_duration、overnight、overnight_nights、actual_visit。景点字段为 poi_type、activity_type、visit_day、visit_duration、actual_visit、cross_boundary。移动段字段为 from_place、to_place、transport_mode、departure_time、arrival_time、travel_duration、transport_cost、transfer_flag。具体活动与资源分类分别存储，资源分类字典另行定版。每个角色必须有相应原文支持。
## 输出和复核

建议按 note_id → trip_id → 节点或移动段 ID 关联八张逻辑表。01_notes 保存采集键、来源、元数据及正文索引；02_trips 保存独立旅行、情境及缺失状态；03_city_visits 是唯一主链的长表，保存每次停靠、顺序、角色及证据索引；04_poi_visits 保存景点及所属节点；05_movements 保存有证据的移动；06_evidence 保存实体ID、字段路径、来源键、短引及冲突；07_city_mapping 保存地名、代码、候选、名录版本和依据；08_quality_audit 保存状态、错误、复核、模型与资源版本。正文、作者标识和短引限制在内部复核文件，外发版脱敏。脚本默认仅负责离线核验与输出带属性的唯一主链，不生成全部八表。

旧 V3Flow 四字段模型输出和九列 CSV 保持原样作为对照。旧列顺序为 is_actual_trip,true_chain,confidence,notes,chain_len,qc_flags,needs_review,doc_id,raw_response。新版结构与旧解析器不兼容。按 note_id 关联，拆分多趟后不可串成一条旧链。旧 true_chain 是模型结果，不当真值。禁止将旧脚本的失败空链当真实单城。默认关闭模型纠错；如专门测试，仅按明确错误回查一次，保留两次结果，仍有冲突转人工。
