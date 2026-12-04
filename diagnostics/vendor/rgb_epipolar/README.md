# RGB 标定板极线误差生产检测

独立目录包含入口脚本、标定板检测模块、相机模型 SDK、依赖及部署文档。无需原仓库、E6/CO-Calib 或历史点缓存。

## 生产规则

**median <1.0 px 且 p95 <1.5 px；max 只记录、不管控**，另需满足帧数、点数和模型有效比例要求。两个阈值均可配置，使用严格小于。

## 安装

推荐 Python 3.11（要求 ≥3.10），在本目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python evaluate_rgb_epipolar.py --help
```

依赖 NumPy、OpenCV、SciPy。SDK 和检测代码随包提供，不需要运行外部 E6 脚本。

## 标定成功后自动检测

```bash
python evaluate_rgb_epipolar.py \
  --dataset /data/captures/UNIT001/qvrdataset \
  --calibration /data/calibration/UNIT001/device_calibration.xml \
  --target-config /data/config/Target-config.xml \
  --output /data/checks/UNIT001/run_0001 \
  --pass-stat median-p95 \
  --median-threshold-px 1.0 \
  --p95-threshold-px 1.5 \
  --max-frames 20 --visualization-frames 3
```

`--target-config` 可省略，默认在采集旁查找。脚本自动定位真实 RGB 图像，从图像检测 XRCalib 暗圆点 A/B 标定板，识别三标记并统一同帧左右格点，**不使用 SIFT**。模板默认 48×24、锚点 `(23,13)`，以实际 Target-config.xml 为准。

检测参考 E6 `camera_analysis_board.py` 的圆点、局部网格拟合与扩展；未使用其待测外参近邻截断来筛小极线误差。身份或图像轴方向不确定时不生成对应，覆盖不足返回数据不足。适用于近似同向 RGB 及带 A/B 三标记的点阵板，不给无标记重复点墙或其他靶型猜测身份。

阈值可用产线变量传入：

```bash
--median-threshold-px "$EPIPOLAR_MEDIAN_THRESHOLD_PX" \
--p95-threshold-px "$EPIPOLAR_P95_THRESHOLD_PX"
```

联合模式不能混用旧 `--threshold-px`。旧单统计量模式仍保留，但不是本次生产规则。

## HTML 报告与图片

输出目录中的 `report.html` 内嵌：

- 状态、双阈值、覆盖和逐帧统计。
- 极线误差累计分布 SVG。
- 标定板检测图：A/B 身份、检测点、锚点、局部图像检查拒绝点。
- 左右同名点及点号连线、右图完整模型极线曲线。

图片按时间均匀抽取，未检出帧也展示；不会只挑最佳帧。HTML 图像自包含，无需原图即可浏览。另存 `summary.json`、`frames.csv`、`points.csv`、`board_detection.json`、`matches.csv` 和 `visualizations/`。`matches.csv` 可用 `--matches-csv` 固定点重放，此时不重新检测；不是默认生产路径。

每次使用新输出目录。只有退出 0 且本次 JSON 为 PASS、设备和双阈值与任务配置一致才放行；退出 1 为统计量不达标，退出 2 为数据不足或输入/运行异常。当前设备为全局快门。

## 部署与耗时

- [使用说明](docs/rgb-epipolar-evaluation.md)
- [生产部署指导及放行脚本](docs/rgb-epipolar-production-deployment.md)

文件：`evaluate_rgb_epipolar.py`、`rgb_board_detector.py`、`sdk/pycameramodel/`、`requirements.txt`、`VERSION.json`、`SHA256SUMS`。

自动板检测本机 20 对 1920×1200 RGB、每帧至多 400 点、展示 3 帧的两组耗时约 48.4 s / 29.2 s，主要为板提取。此前约 2.12 s 只适用于已有 CSV 的计算，不含自动检测；产线节拍须在实际工控机上实测。

本检测评价实际对应区域的极线一致性，不认证基线绝对尺度或完整相机/IMU 参数精度。

## 自动补帧（2026-11-14）

默认先均匀扫描20对；不足10个有效帧时自动继续扫描剩余配对图像。不会按误差选择帧，所有已测有效点参与统计。原最低3帧、每帧20点、总100点、几何有效率95%的要求保持。

- `--max-frames 20`：批次大小。
- `--max-scan-frames 0`：总扫描上限，0表示必要时扫描全部；设60可限制最多扫描60对。
- `--target-valid-frames 10`：补扫有效帧目标，不是新的PASS门槛。

HTML与frames.csv显示逐帧失败原因，board_detection.json提供各阶段检测审计。标记种子空间去重后最多搜索96个。补扫增加耗时，历史20帧耗时不代表默认新流程总耗时。

## PASS 后写入标定 XML

添加 `--annotate-calibration-xml` 可在本次检查为 **PASS** 且报告生成成功后，将摘要写入 `--calibration` 指定的 XML。默认不修改 XML。FAIL、INSUFFICIENT_DATA 或检测异常时均不写入，也不删除已有注释。旧 PASS 注释仅代表旧检查，当前任务必须同时核验本次退出码和新生成的 summary.json。

独立 `rgb_epipolar_check_begin` / `rgb_epipolar_check_end` 注释记录检测时间（UTC）、工具版本、PASS、左右 RGB 名称、median/p95/max（px）、尝试帧数、有效帧数及有效点数；**不包含阈值**。阈值仍可配置并保存在 HTML/JSON。重复成功检查只更新该块，标定参数和原 RMS 注释按字节保留。

首次写入前保留 `<标定文件名>.rgb_epipolar.bak`，已有备份不覆盖。同目录临时文件原子替换，写入前校验输入 SHA-256 防止检测期间标定变化。XML 写入失败时返回非零退出码，不能仅凭报告中的 PASS 放行。JSON 的 calibration_sha256 是检测输入文件（写入注释之前）的哈希。

```bash
# 在原检测命令后增加：
--annotate-calibration-xml
```
