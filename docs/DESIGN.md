# 壁球馆玻壁球场精排与墙速打散及除湿窗重排引擎设计文档

## 1. 项目定位与核心目标

- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：纯 Python 3.11 标准库实现的壁球场馆推荐精排与重排后端服务，结合 SQLite WAL 事务版本仓与哈希链审计账本，保障球场物理安全、墙速分组多样性及除湿保养时间窗零冲突。
- 目标场景：壁球俱乐部订场系统为不同水平会员（`pro_psa` / `club_a` / `intermediate_b` / `beginner_c`）及球点弹速偏好（双黄点/单黄点/红点/蓝点）输出兼具安全性、墙速打散度与除湿可用性的玻壁球场终排单。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `player_ctx_prep` | 会员档位、球点温度兼容与遥测接入校验 | `CLI demo` / `POST /api/rank/slate` | `src/squash_court_rank/player_ctx_prep/service.py` | `tests/test_player_ctx_prep.py` |
| `bounce_welford_norm` | 玻璃反弹速度与露点湿度 Welford 单趟归一化 | `SquashRankingPipeline.rank_booking_request` | `src/squash_court_rank/bounce_welford_norm/service.py` | `tests/test_bounce_welford_norm.py` |
| `court_safety_ranker` | 批不变安全精排、平移 Softmax、温度校准与 OOD 拒判 | `CLI calibrate` / `POST /api/rank/batch-check` | `src/squash_court_rank/court_safety_ranker/service.py` | `tests/test_court_safety_ranker.py` |
| `wallspeed_div_mixer` | 墙速与玻璃透光滑动窗打散及最大余额配额守恒 | `SquashRankingPipeline.rank_booking_request` | `src/squash_court_rank/wallspeed_div_mixer/service.py` | `tests/test_wallspeed_div_mixer.py` |
| `dehumid_maint_rerank` | UTC 半开区间 `[start, end)` 除湿窗剔除与时效重排 | `SquashRankingPipeline.rank_booking_request` | `src/squash_court_rank/dehumid_maint_rerank/service.py` | `tests/test_dehumid_maint_rerank.py` |
| `squash_policy_vault` | WAL `BEGIN IMMEDIATE` 乐观锁策略发布、回滚与配置广播 | `CLI policy-publish` / `POST /api/policy/publish` | `src/squash_court_rank/squash_policy_vault/service.py` | `tests/test_squash_policy_vault.py` |
| `court_rank_ledger` | SHA-256 哈希链账本记录、篡改核验与原子 JSON 导出 | `CLI ledger-verify` / `POST /api/ledger/export` | `src/squash_court_rank/court_rank_ledger/service.py` | `tests/test_court_rank_ledger.py` |
| `squash_eval_suite` | 离线 NDCG@k、ILD 多样性与保养窗合规对比评测 | `CLI eval` / `POST /api/eval/run` | `src/squash_court_rank/squash_eval_suite/service.py` | `tests/test_squash_eval_suite.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 除湿窗端点与订场起止重合 | 半开/全闭混用导致边界误踢或重复占用 | 统一归约至 UTC 纪元秒并使用半开区间 `[start, end)` 严格不等式判交 | `src/squash_court_rank/dehumid_maint_rerank/service.py` | `tests/test_dehumid_maint_rerank.py::TestDehumidMaintRerank::test_boundary_touch_not_excluded` |
| 墙速配额非整除导致总坑位漂移 | 各自四舍五入使总和偏离目标坑位数 | 采用最大余额法分配余数并处理缺货容量重分配守恒 | `src/squash_court_rank/wallspeed_div_mixer/service.py` | `tests/test_wallspeed_div_mixer.py::TestWallSpeedDivMixer::test_largest_remainder_sum_conservation` |
| 并发修改墙速配额或保养窗 | 陈旧版本后写入覆盖最新生效配置 | SQLite `BEGIN IMMEDIATE` 事务内校验 `expected_version` 不匹配即回滚报错 | `src/squash_court_rank/squash_policy_vault/service.py` | `tests/test_squash_policy_vault.py::TestSquashPolicyVault::test_stale_version_conflict_rejected` |
| 极端打分分值 `±500` 上溢下溢 | 直接指数运算产生 `inf` 或 `nan` | 减去最大值平移计算 LogSumExp 与 Softmax，并对标高精度 Decimal 基线 | `src/squash_court_rank/court_safety_ranker/service.py` | `tests/test_court_safety_ranker.py::TestCourtSafetyRanker::test_extreme_logits_vs_decimal_oracle` |
| 传感器基线大偏移 `1e5` 与零方差 | `E[x^2]-E[x]^2` 出现负方差或除零崩溃 | Welford 单趟在线增量均值与 `M2`，`eps` 置于 `sqrt(var + eps)` 内部 | `src/squash_court_rank/bounce_welford_norm/service.py` | `tests/test_bounce_welford_norm.py::TestBounceWelfordNorm::test_large_offset_cancellation_and_zero_variance` |
| 未校准高置信放行分布外结露异常 | 对高湿低露点裕度或平直异常分给出虚高概率 | 温度缩放降低 ECE，并结合 Helmholtz 自由能与露点裕度阈值显式拒判 | `src/squash_court_rank/court_safety_ranker/service.py` | `tests/test_court_safety_ranker.py::TestCourtSafetyRanker::test_temperature_calibration_and_ood_rejection` |
| 异长请求拼批填充干扰打分 | 批统计或未掩码填充位污染单条样本得分 | 推理期锁定基线统计，逐样本独立构分并在掩码位跳过 | `src/squash_court_rank/court_safety_ranker/service.py` | `tests/test_court_safety_ranker.py::TestCourtSafetyRanker::test_batch_invariance_with_padding_mask` |
| 策略换版后下游沿用旧缓存及 DAG 成环 | 新策略生效但精排或保养表未刷新或配置成环 | 发布前执行有向图环检测；发布/回滚后按 `config_hash` 联动清空下游缓存 | `src/squash_court_rank/squash_policy_vault/service.py` | `tests/test_end_to_end.py::TestEndToEndPipeline::test_policy_publish_invalidates_downstream_caches` |

## 4. 核心一致性与工程不变式

- **依赖有向无环与模块隔离**：八个功能子包彼此独立封装契约与实现，模块间零循环引用，由 `pipeline.py` 按单向阶段顺序串联调用。
- **版本单调与失效联动**：策略版本号严格单调递增，所有阶段响应携带生效 `config_hash`，任意发布或回滚动作均同步触发精排器、混排器、除湿重排器与账本摘要缓存刷新。
- **存储故障安全降级**：当配置路径不可写时，存储层自动降级至内存事务模式并标记 `memory_fallback`，保障服务进程与单测在受限文件系统中正常启动并维持版本锁语义。

## 5. 当前范围与运行边界

- 纯 Python 3.11 标准库离线运行，不依赖第三方数值包或外部在线服务。
- 当前精排打分与温度校准面向单场馆多翼玻壁球场实时候选队列（单次请求上限 2MB JSON），不涉及跨城市多场馆分布式分片调度。
