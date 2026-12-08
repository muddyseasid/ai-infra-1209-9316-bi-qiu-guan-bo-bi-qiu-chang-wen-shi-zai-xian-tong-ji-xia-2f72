> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 壁球馆玻壁球场精排与墙速打散及除湿窗重排引擎 (`squash_court_rank`)

基于 Python 3.11 纯标准库实现的壁球俱乐部玻壁球场精排与重排引擎，面向会员订场请求完成多维度质量校验、Welford 在线特征归一化、批不变安全精排校准、墙速分组均衡打散与冷凝除湿保养半开窗剔除，并支持乐观锁策略版本发布、哈希链防篡改账本与离线评测套件。

## 快速启动

### 本地运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行 CLI 子命令

```bash
# 标准订场精排重排示例
PYTHONPATH=src python3 -m squash_court_rank.cli demo

# 脏遥测与除湿窗边界退化场景
PYTHONPATH=src python3 -m squash_court_rank.cli degraded

# 离线 NDCG@k / ILD / 保养窗合规评测
PYTHONPATH=src python3 -m squash_court_rank.cli eval

# 温度缩放校准检测
PYTHONPATH=src python3 -m squash_court_rank.cli calibrate
```

### 启动 HTTP JSON 服务（默认容器端口 8000，Compose 映射 `23316:8000`）

```bash
PYTHONPATH=src python3 -m squash_court_rank.server --host 0.0.0.0 --port 8000
```

或使用 Docker Compose 一键启动：

```bash
docker compose up --build -d
curl -s http://127.0.0.1:23316/healthz
```

## 核心接口概览

| 接口 | 说明 |
|---|---|
| `GET /healthz` | 服务存活检查、存储模式与当前生效策略指纹 |
| `GET /routes` | 全部 HTTP 路由清单 |
| `GET /api/policy/active` | 查询当前生效墙速配额与除湿保养策略 |
| `POST /api/policy/publish` | 基于乐观锁版本号发布新策略并广播缓存失效 |
| `POST /api/policy/rollback` | 回滚生效策略版本并同步刷新下游缓存 |
| `POST /api/rank/slate` | 执行候选接入、归一化、精排、打散、除湿重排与账本落盘 |
| `POST /api/rank/batch-check` | 校验 `batch=1` 与填充批推理结果一致性 |
| `GET /api/ledger/verify` | 校验 SHA-256 哈希链账本完整性 |
| `POST /api/ledger/export` | 原子写入并落盘导出 JSON 账本 |
| `POST /api/eval/run` | 运行离线 NDCG@k、ILD 多样性与窗合规评测 |

## 目录结构

- `src/squash_court_rank/player_ctx_prep/`：会员技能档位、球点温度与玻壁球场遥测校验
- `src/squash_court_rank/bounce_welford_norm/`：Welford 单趟在线均值方差归一化与 Chan 并行归并
- `src/squash_court_rank/court_safety_ranker/`：批不变单样本精排、平移 Softmax、温度缩放校准与 Helmholtz 自由能 OOD 拒判
- `src/squash_court_rank/wallspeed_div_mixer/`：墙速分组最大余额配额守恒与滑动窗多样打散
- `src/squash_court_rank/dehumid_maint_rerank/`：UTC 半开区间 `[start, end)` 除湿保养窗剔除与擦干时效重排
- `src/squash_court_rank/squash_policy_vault/`：SQLite WAL 乐观锁策略仓、阶段 DAG 环检测与 `config_hash` 失效广播
- `src/squash_court_rank/court_rank_ledger/`：SHA-256 哈希链排单账本、篡改检验与原子导出
- `src/squash_court_rank/squash_eval_suite/`：离线 NDCG@k、组内多样性 ILD 与保养窗合规率评测
- `configs/`：`squash_policy.json` 与 `squash_seed.json`
- `sample_data/`：正常、退化与评测基准 JSON 样例
- `docs/`：`DESIGN.md` 与 `SPEC.md`
