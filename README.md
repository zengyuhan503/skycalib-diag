# skycalib-diag — 原始数据集诊断工具

针对标定原始数据集（factory qvrdataset）的问题发现与定位工具。每个诊断点独立运行、独立产出详细 HTML 报告，聚合层带因果链规则引擎。

## 诊断点（15 个）

| 组 | id | 名称 | 判定内容 |
|---|---|---|---|
| 时间基准与时序 | frame_drops | 丢帧三层分析 | 时间戳断层 + nFrame 硬件帧序号跳号 + 文件数交叉，区分传感器丢帧/采集丢帧/拷贝丢失 |
| | time_alignment | 全相机时间对齐矩阵 | 两两相位差矩阵、漂移曲线、可配对率、每相机 offset 建议 |
| | rgb_sync | RGB 同步根因判定 | 区分时钟基准偏移（可配 offset）与真实曝光异步（硬件不良） |
| | imu_timing | IMU 时序健康 | accel/gyro 断层定位、相机-IMU 时钟域重叠、开头静止段 |
| | imu_static_bias | IMU 静态偏置与噪声 | 开头静止段实测陀螺/加速度零偏与噪声（初筛，精确值看标定复核） |
| | imu_excitation | 运动激励充分性 | 各轴累计转角、角加速度峰值：旋转/角加速度激励可观性 |
| | exposure_health | AEC / 曝光健康 | 曝光收敛、异常帧集合（跳过 AEC 启动段）、iso 顶格告警 |
| 数据完整性 | integrity | 数据集体检 | MetaInfo 引用缺失、孤儿文件、PGM 校验、尺寸不符、负时间戳 |
| | e2_convert | E2 转换诊断 | 不跑真实转换，直接输出转换闸门拒绝原因（validate/preflight 规则移植） |
| | e2_video | E2 视频数据集诊断 | e2_raw（SD卡视频形态）：文件完整性、metainfo表头、视频截断、IMU断层、开头静止、时钟域重叠（P09/P14-P18/M100） |
| 图像质量 | image_quality | 图像质量 | 黑帧/过曝/欠曝直方图、运动模糊 Laplacian 曲线 |
| | board_coverage | 标定板覆盖 | 检测成功率曲线、apex 可见率、视野覆盖热力图 |
| 几何 | epipolar | 极线检查（复验器） | 逐点极线误差、错误点集合、可视化；支持带 offset 复跑 |
| | calib_audit | 标定结果复核 | device_calibration.xml + Calib.log 产线同源复核：内参RMS、联合RMS、IMU bias、检测率、双目基线/角度、焦距一致性（输入为标定结果目录） |
| 运行环境 | env_check | 运行环境自检 | Python / numpy / opencv / ffmpeg / ffprobe / 磁盘空间（P18 前置检查） |

## CLI 用法

每个诊断脚本都可独立运行：

```bash
python diagnostics/diag_<point>.py --dataset /path/to/qvrdataset --output /path/to/outdir
```

- 退出码：`0` = PASS / INFO，`1` = WARN，`2` = FAIL / ERROR
- 产物：`outdir/summary.json`（契约字段：point、status、errors[]、metrics、findings）+ `outdir/report.html`（详细报告）

聚合全部诊断点并生成因果链 index 报告：

```bash
python diagnostics/aggregate.py --dataset /path/to/qvrdataset --output /path/to/outdir
# 产出 outdir/report.html（总览）、outdir/summary.json、各诊断点子目录
```

环境要求：Python ≥ 3.10，`pip install numpy opencv-python`（epipolar / board_coverage / image_quality 需要 cv2）。

## Tauri 壳（GUI）

```bash
npm install
npm run dev        # vite 前端调试
npm run build      # 前端产物
cargo check        # src-tauri 编译验证（在 src-tauri 目录）
npm run tauri dev  # 完整应用（需要 Rust 环境）
```

UI：白底黑字极简风；选择诊断点 → 选择数据集 → 运行 → 打开 HTML 报告。无日志区域。

Linux deb 打包：在 Linux 环境执行 `npm run tauri build`，产物在 `src-tauri/target/release/bundle/deb/`。

## 目录结构

```
diagnostics/
  common/            dataset.py（数据集发现）/ contract.py（summary 契约）/ report.py（HTML 渲染）
  diag_*.py          10 个诊断脚本
  aggregate.py       聚合 + 因果链规则 R1-R10
  vendor/rgb_epipolar/  从 factory 仓库 vendored 的极线评估器（read_image 已改为 np.fromfile + cv2.imdecode，修复中文路径）
repair_points.yaml   诊断点注册表（UI 列表与调度的单一数据源）
design/              应用设计图与报告样板
test-out/            真实数据集（qvrdataset_M117_1）验证产物（未入库）
src/, src-tauri/     Tauri 2 + Vue 3 壳
```

## 验证记录（qvrdataset_M117_1）

因果链演示：time_alignment 发现 rgb-left/right 恒定偏移 33.04ms → epipolar 带 `left_offset_ms=33.036` 复跑，配对恢复 379/381、median 0.542px 通过，p95 22.5px 超标（静止帧救回、运动帧爆炸）→ rgb_sync 判定 δ=-24ms 真实曝光异步 → 按硬件不良处理。聚合报告命中 5 条因果链（R1 ESCALATED / R2 RESOLVED / R5 OPEN / R6 OPEN / R7 OPEN）。
