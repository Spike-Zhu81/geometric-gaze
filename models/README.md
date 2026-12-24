# MediaPipe 人脸关键点模型

本项目使用 MediaPipe Face Landmarker 的官方 `float16` 模型包。模型二进制不提交到 Git。

官方说明：<https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker#models>

直接下载地址：
<https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task>

将文件保存为：

```text
models/face_landmarker.task
```

下载后校验并记录哈希：

```bash
shasum -a 256 models/face_landmarker.task
```

把下载日期、来源 URL 和哈希写入 `models/manifest.local.json`。该清单和模型文件均已被 `.gitignore` 排除，避免误提交大型或本地资源。

真实模型冒烟测试还需要一张本地正脸照片，照片不进入版本控制：

```bash
GAZE_FACE_MODEL=models/face_landmarker.task \
GAZE_TEST_IMAGE=/absolute/path/to/portrait.jpg \
uv run pytest tests/integration/test_mediapipe_model.py -m model -v
```
