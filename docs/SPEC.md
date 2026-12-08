# `squash_court_rank` 技术规格契约 (`SPEC.md`)

## 1. 输入数据契约与合法域

### 1.1 会员订场上下文 (`PlayerBookingContext`)

| 字段 | 类型 | 合法域与约束 |
|---|---|---|
| `request_id` | `str` | 非空请求标识 |
| `player_id` | `str` | 非空会员编号 |
| `skill_tier` | `str` | 枚举：`pro_psa`, `club_a`, `intermediate_b`, `beginner_c` |
| `preferred_ball_dot` | `str` | 枚举：`double_yellow`, `single_yellow`, `red_dot`, `blue_dot` |
| `requested_slot_utc` | `str` | ISO-8601 时间戳（支持 `Z` 与 `±HH:MM` 偏移，统一归约至 UTC） |
| `slot_duration_min` | `int` | `1 <= slot_duration_min <= 240` |
| `warm_up_temp_c` | `float` | 有限浮点数，`5.0 <= warm_up_temp_c <= 45.0` |

### 1.2 玻壁球场候选对象 (`GlassCourtCandidate`)

| 字段 | 类型 | 合法域与单位 |
|---|---|---|
| `court_id` | `str` | 非空唯一场地编号（重复编号按首条保留，后续记入 `ERR_DUPLICATE_COURT_ID`） |
| `wall_speed_class` | `str` | 枚举：`slow_high_grip`, `medium_tour`, `fast_slick` |
| `glass_tint_grade` | `str` | 枚举：`clear_anti_glare`, `frosted_privacy`, `cobalt_broadcast` |
| `rebound_cor_ms` | `float` | 有限值，支持 `1e5` 高基线偏移传感器读数 |
| `panel_temp_c` / `dew_point_c` | `float` | 有限值（摄氏度），衍生 `dew_margin_c = panel_temp_c - dew_point_c` |
| `rel_humidity_pct` | `float` | 有限值，`0.0 <= rel_humidity_pct <= 100.0` |
| `surface_friction_idx` | `float` | 有限值，`0.0 < surface_friction_idx <= 2.0` |
| `base_relevance_logit` | `float` | 有限值，支持 `±500` 极端分布输入 |

## 2. 核心数学公式与数值容限

### 2.1 Welford 单趟在线归约与方差保护

对输入观测序列 $\{x_i\}_{i=1}^n$，递推更新：

$$\delta_i = x_i - \mu_{i-1}, \quad \mu_i = \mu_{i-1} + \frac{\delta_i}{i}, \quad M_{2,i} = M_{2,i-1} + \delta_i (x_i - \mu_i)$$

方差 $\sigma^2 = \max(0, M_{2,n} / n)$（$n < 2$ 时取 $0$），标准差 $\sigma_\epsilon = \sqrt{\sigma^2 + \epsilon}$（$\epsilon = 10^{-8}$）。相对 56 位十进制高精度参考基线误差满足 $|\mu_{\text{welford}} - \mu_{\text{dec}}| < 10^{-9}$ 且不产生负方差。

### 2.2 平移稳定 Softmax 与 Helmholtz 自由能拒判

对三维状态向量 $z \in \mathbb{R}^3$（适打、轻度结露、滑移高危）与温度 $T > 0$，取最大值平移 $m = \max_j (z_j / T)$：

$$\text{LogSumExp}(z / T) = m + \ln \sum_{j} \exp\left(\frac{z_j}{T} - m\right), \quad p_j = \frac{\exp(z_j / T - m)}{\sum_k \exp(z_k / T - m)}$$

相对 60 位高精度 `Decimal` 参考基线在 `±500` 极端输入下的逐元素最大绝对误差 `< 1e-6`。Helmholtz 自由能定义为：

$$E(z; T) = -T \cdot \text{LogSumExp}(z / T)$$

当 $E(z; T) > \theta_{\text{ood}}$ 或 `dew_margin_c < min_dew_margin_c` 或 `telemetry_l2_norm > max_telemetry_l2_norm` 或 `|base_relevance_logit| >= 100` 时，标记 `ood_rejected = true` 并附带显式原因码。

### 2.3 批不变性与掩码规则

`batch=1` 逐条推理与 `batch=N` 动态填充批推理在非填充有效位上的 `fine_score`、`helmholtz_energy` 与 `calibrated_probs` 最大绝对误差 `< 1e-6`。

### 2.4 最大余额法墙速配额守恒

给定墙速比例 $\{w_c\}$ 与目标槽位数 $K$，先取整 $q_c^{(0)} = \lfloor \frac{w_c}{\sum w} K \rfloor$，再按小数余额 $r_c$ 降序逐一分配余数 $K - \sum q_c^{(0)}$；若某类可用场地不足，截断至可用上限并将缺口按余额顺延分配，严格满足 $\sum_c q_c = \min(K, N_{\text{avail}})$。

### 2.5 半开 UTC 除湿保养窗判交

订场区间 $[s_{\text{req}}, e_{\text{req}})$ 与保养区间 $[s_{\text{win}}, e_{\text{win}})$ 重叠当且仅当：

$$s_{\text{req}} < e_{\text{req}} \;\land\; s_{\text{win}} < e_{\text{win}} \;\land\; s_{\text{req}} < e_{\text{win}} \;\land\; s_{\text{win}} < e_{\text{req}}$$

相切端点（例如保养于 `14:00:00Z` 结束且订场于 `14:00:00Z` 开始）判定为不重叠。

## 3. 错误码与 HTTP 状态码表

| 码值 | 触发场景 | HTTP 状态码 |
|---|---|---|
| `BAD_REQUEST` | JSON 语法错误、非对象请求体、缺少必填参数、DAG 策略成环 | `400` |
| `STALE_VERSION` | 策略发布或回滚传入过期 `expected_version` | `409` |
| `NOT_FOUND` | 未知路由或回滚目标版本号不存在 | `404` |
| `ERR_MISSING_COURT_ID` | 候选场编号为空 | `200`（入隔离清单） |
| `ERR_NONFINITE_TELEMETRY` | `NaN`/`Inf` 或非数字遥测字段 | `200`（入隔离清单） |
| `EXCLUDED_DEHUMID_WINDOW` | 订场时间窗与除湿保养半开区间重叠 | `200`（入剔除清单） |
