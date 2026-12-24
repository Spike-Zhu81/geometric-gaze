# Geometric Gaze · 单目视线估计

用普通 RGB 摄像头估计屏幕注视位置。项目以 MediaPipe 提取人脸和虹膜关键点，通过几何特征、个人五点标定和分区映射计算视线坐标，无需另行训练视线回归模型。

**先跑离线测试，无需摄像头或模型。** 要体验实时效果，再准备模型并完成一次个人标定。标定是否通过、视线点是否稳定、实际误差有多大，是三个不同的问题。

## 快速开始

使用 Python 3.12 和 uv。开发环境为 Intel macOS；其他环境的摄像头、图形界面和视频编码支持需要另行验证。

```bash
uv sync --locked
uv run pytest tests/integration/test_replay_determinism.py -q
uv run pytest -m "not model and not camera" -q
```

第一项测试使用仓库内的合成序列，验证正常注视、眨眼和恢复时实时式处理与离线回放的一致性。完整离线测试还覆盖标定拒绝、重试、录像与时间戳对齐、设备异常和报告生成。

## 从摄像头到屏幕坐标

| 阶段 | 做法 | 要处理的问题 |
| --- | --- | --- |
| 单眼特征 | 在眼角定义的局部坐标中计算虹膜中心位移，除以虹膜宽度 | 画面尺度变化、头部侧倾 |
| 双眼融合 | 参考标定时的左右眼虹膜宽度，按当前相对宽度加权 | 左右眼观测差异 |
| 水平方向补偿 | 比较鼻尖相对人脸中心的归一化横向偏移与标定基准 | 轻微转头造成的水平偏移 |
| 五点标定 | 检查有效帧、连续稳定区间、各方向跨度和角点方向，再做分区线性映射 | 抖动、反向映射或标定范围不足 |
| 时序处理 | 眨眼或越界时不更新指数移动平均（EMA），持续失效后重置 | 短时异常和残留历史值 |

代码入口：[推理管线](src/gaze_lab/pipeline.py) · [标定质量检查](src/gaze_lab/calibration/quality.py) · [重试决策](src/gaze_lab/capture/guided_quality.py) · [离线评估](src/gaze_lab/apps/evaluate.py)

## 真实摄像头演示

按 [模型准备说明](models/README.md) 下载 Face Landmarker 到 `models/face_landmarker.task`。以下命令需在项目根目录执行，使用虚构参与者名 `P01` 和默认 1280×720 画布。每轮录制请换新的会话名，标定与评估使用相同参与者和画布尺寸。

### 1. 引导式标定

```bash
uv run python -m gaze_lab.apps.record_guided --participant P01 --session-id cal-01 --camera 0
```

检测到人脸后按空格，依次注视中心和四角。每个目标先等待 1.5 秒，再采样 3 秒。可自然眨眼，按 Q 或 Esc 退出。画面中的位置提示只作参考，不会自动丢弃采样期内的无效帧。

若某点样本不足或没有稳定区间，按空格只重录该点。每个点最多尝试三次，新段完整替换旧段，再检查整套五点。方向映射不合格、无法归因到单个目标或重试用尽时停止，不放宽门槛。每次尝试和诊断都保留在本地。

看到“标定通过”后，使用会话根目录的 `profile.json`。不要使用 `audit/` 中的候选文件，也不要把引导式标定的组合目录交给单段标定命令。

### 2. 实时查看

```bash
uv run gaze-demo --profile data/raw/P01/cal-01/profile.json --model models/face_landmarker.task --camera 0
```

注视蓝色目标，观察红色预测点。数字 1–9 切换目标，D 查看诊断，P 切换预览，空格暂停，Q 或 Esc 退出。目视观察不能替代独立评估。

### 3. 独立九点评估

```bash
uv run gaze-record --participant P01 --kind evaluation --session-id eval-01 --output data/raw --camera 0 --seed 17 --settle-ms 1500 --target-ms 3000
uv run gaze-evaluate --session data/raw/P01/eval-01 --profile data/raw/P01/cal-01/profile.json --model models/face_landmarker.task --report reports/P01/eval-01
```

完整录完九个位置、每个位置三次，再执行第二条命令。报告目录请使用新名称，避免覆盖旧结果。查看 `summary.json` 中各目标的平均误差、中位数、P95 和无效帧比例；`target_error.png` 展示各位置的平均像素误差。提供屏幕实际宽高与视距后，还可计算物理距离和近似角度误差，详见 `uv run gaze-evaluate --help`。

## 适用范围与隐私

- 头部方向特征是二维近似量，不是完整的三维头姿。低头、身体高度或视距显著变化仍可能导致系统偏差；EMA 只能平滑时序噪声。自动化测试不代表真人精度或跨用户泛化能力。
- 录制会在本机保存可识别的人脸视频、时间戳和特征。请先取得参与者同意，并自行管理保留期限。不要将录像、个人标定文件、诊断日志、报告或第三方模型提交到仓库。
- 仓库仅含合成测试样例。模型和第三方依赖按各自的许可使用。
