# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目定位

skycalib-diag：针对标定原始数据集（factory qvrdataset）的问题发现与定位工具。核心主体是 Python 诊断脚本层，外层是 Tauri 2 + Vue 3 的薄壳 GUI（白底黑字极简风，无日志区域）。

## 常用命令

```bash
# Python 诊断层（环境：Python ≥ 3.10，pip install numpy opencv-python）
python diagnostics/diag_<point>.py --dataset /path/to/qvrdataset --output /path/to/outdir
python diagnostics/aggregate.py --dataset /path/to/qvrdataset --output /path/to/outdir

# 前端
npm install
npm run dev        # vite 前端调试
npm run build      # 前端产物（dist/）

# Tauri
npm run tauri:dev    # vite + cargo tauri dev（需要 Rust 环境）
npm run tauri:build  # 打包；Linux deb 产物在 src-tauri/target/release/bundle/deb/
cargo check          # 在 src-tauri 目录做编译验证
```

无测试框架；验证方式是在真实数据集（test-out/qvrdataset_M117_1，未入库）上运行诊断脚本并检查 summary.json / report.html。

## 架构

### 契约层（一切围绕 summary.json）

每个 `diagnostics/diag_*.py` 独立运行，产出 `outdir/summary.json` + `outdir/report.html` + 自定义产物。
契约定义在 `diagnostics/common/contract.py`（`Summary` dataclass + `base_parser`），字段：`point_id / status / reason_code / message / suggestion / stats / problems / links`。

- status 取值 `PASS | WARN | FAIL | INSUFFICIENT_DATA | ERROR`，对应退出码 `0/0/1/2/2`（`STATUS_EXIT`）。
- 新增诊断点必须走 `Summary`，否则聚合层和 Tauri 调度无法消费。
- `diagnostics/common/dataset.py` 是数据集访问层：qvrdataset 结构发现（`*.log` 采集会话目录）、MetaInfo.xml 解析（含多 camera 水平打包、按宽度 ROI 切分）、Sensors/*.xml（IMU）解析。所有脚本共用，不要重复解析 XML。
- `diagnostics/common/report.py` 渲染自包含 HTML 报告。

### 聚合层（因果链规则引擎）

`diagnostics/aggregate.py` 读取 `reports_dir/*/summary.json`，按规则 R1–R5 生成因果链（每条 chain 有 `status: OPEN/RESOLVED/ESCALATED`）并产出总览 report.html。规则基于 `reason_code` 和 `stats` 字段做判断——修改诊断点的 reason_code 或 stats 键名时，必须同步检查 aggregate.py 的规则是否仍命中。

### 注册表（单一数据源）

`repair_points.yaml` 驱动 UI 列表、调度和数据集类型过滤。新增诊断点 = 写脚本 + 在 yaml 注册（id / script / group / dataset_types / related_codes 等）。`phase: 2` 表示二期功能。

### Tauri 壳

- `src-tauri/src/main.rs` 包含全部后端逻辑：读注册表、识别数据集类型、用 `Command` 调 Python 跑诊断脚本、跑 aggregate.py、解析结果。
- 前后端通信：`invoke` 命令（get_registry / inspect_dataset / run_diagnostics / open_path / python_check）+ 事件 `diag:point`（每点进度，phase: started/completed/failed）和 `diag:done`（汇总）。
- 前端调用封装在 `src/services/commands.ts`；`PointSummary` 的 TS/Rust 类型是 summary.json 契约的镜像（保持 snake_case，不要在 serde 上加 `rename_all = "camelCase"`，否则前端字段全为 undefined），三方需保持一致。
- Windows 下解释器为 `python`，其他平台 `python3`（main.rs `python_exe()`）。

### Vendored 代码

`diagnostics/vendor/rgb_epipolar/` 是从 factory 仓库 vendored 的极线评估器，`read_image` 已改为 `np.fromfile + cv2.imdecode` 以支持中文路径——不要回退成 `cv2.imread`。
`diagnostics/vendor/parse_calib/` 是从 factory 仓库（`factory-skycalib-tauri/src-tauri/resources/CheckResult/parse_calib.py`）vendored 的标定结果解析器，`calib_audit` 诊断点包装它；阈值（RMS/基线/bias 等）与产线同源，上游更新时需同步。其退出码 20-32 到错误码的映射在 `diag_calib_audit.py` 的 `EXIT_MAP`。

错误码全集（173 个，J/P/M/B/S/W/X/Z 八类）在 `../factory-skycalib-tauri/docs/error_codes.yaml`；每个诊断点的 `related_codes` 应对齐该文件。

数据集类型除 `qvr_dataset` 外还有 `calib_result`（含 device_calibration.xml 的标定结果目录，Rust `inspect_dataset` 识别），`calib_audit` 只对它可用。

## 参考

- `design/`：应用设计图与报告样板
- README 中有 qvrdataset_M117_1 的完整因果链验证记录（R1 ESCALATED / R2 RESOLVED / R5 OPEN），可作为规则引擎行为的参考样例
