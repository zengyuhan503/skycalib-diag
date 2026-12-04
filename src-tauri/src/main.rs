// SkyCalib Diag — Tauri 后端入口
//
// 命令：
//   get_registry()        读取 repair_points.yaml 诊断点注册表
//   inspect_dataset(path) 数据集类型识别（qvrdataset / e2_raw / wrist_raw / unknown）
//   run_diagnostics(...)  按注册表调度 Python 诊断脚本，事件推送进度
//   open_path(path)       系统默认程序打开（报告/目录）
//   python_check()        Python 解释器可用性
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tauri::Manager;

// ── 注册表模型 ─────────────────────────────────────────────

#[derive(Debug, Serialize, Deserialize)]
struct Group {
    id: String,
    name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Point {
    id: String,
    name: String,
    group: String,
    script: String,
    dataset_types: Vec<String>,
    description: String,
    related_codes: Option<Vec<String>>,
    requires_calibration: Option<bool>,
    phase: Option<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Registry {
    version: u32,
    groups: Vec<Group>,
    points: Vec<Point>,
}

#[derive(Debug, Serialize)]
struct DatasetInfo {
    path: String,
    dtype: String,
    captures: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct PointSummary {
    point_id: String,
    status: String,
    reason_code: Option<String>,
    message: String,
    suggestion: String,
    stats: serde_json::Value,
    problems: Vec<serde_json::Value>,
    links: Vec<serde_json::Value>,
}

#[derive(Debug, Serialize, Clone)]
struct PointEvent {
    point_id: String,
    phase: String, // started / completed / failed
    summary: Option<PointSummary>,
}

#[derive(Debug, Serialize, Clone)]
struct DoneEvent {
    report_dir: String,
    aggregate: Option<PointSummary>,
    summaries: Vec<PointSummary>,
}

// ── 路径解析 ───────────────────────────────────────────────

fn repo_root(app: &tauri::AppHandle) -> PathBuf {
    // 生产：资源目录；开发：仓库根（src-tauri 上一级）
    let res = app.path_resolver().resource_dir();
    if let Some(r) = &res {
        if r.join("repair_points.yaml").exists() {
            return r.clone();
        }
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_default();
    let mut cands: Vec<PathBuf> = Vec::new();
    // 编译期清单目录（src-tauri）上一级 = 仓库根，开发模式下最可靠
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        cands.push(Path::new(manifest).join(".."));
    }
    cands.extend([
        exe_dir.join(".."),        // target/
        exe_dir.join("../.."),     // src-tauri/
        exe_dir.join("../../.."),  // 仓库根
    ]);
    if let Ok(cwd) = std::env::current_dir() {
        cands.push(cwd.clone());
        cands.push(cwd.join("..")); // cargo tauri dev 的 cwd 是 src-tauri
    }
    for cand in cands {
        if cand.join("repair_points.yaml").exists() {
            return cand;
        }
    }
    std::env::current_dir().unwrap_or_default()
}

fn reports_root() -> PathBuf {
    let home = dirs_home();
    let root = home.join("work").join("skycalib-diag").join("reports");
    let _ = std::fs::create_dir_all(&root);
    root
}

fn dirs_home() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .or_else(|_| std::env::var("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|_| std::env::current_dir().unwrap_or_default())
}

fn python_exe() -> &'static str {
    if cfg!(windows) {
        "python"
    } else {
        "python3"
    }
}

// ── 命令 ───────────────────────────────────────────────────

#[tauri::command]
fn get_registry(app: tauri::AppHandle) -> Result<Registry, String> {
    let path = repo_root(&app).join("repair_points.yaml");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("读取注册表失败 {}: {}", path.display(), e))?;
    serde_yaml::from_str(&text).map_err(|e| format!("解析注册表失败: {}", e))
}

// E2 视频形态：目录直接含 CameraN/（内含 video.mp4）
fn is_e2_dir(d: &Path) -> bool {
    std::fs::read_dir(d).ok().map(|rd| {
        rd.filter_map(|e| e.ok()).any(|e| {
            let p = e.path();
            p.is_dir()
                && p.file_name().map(|n| n.to_string_lossy().starts_with("Camera")).unwrap_or(false)
                && p.join("video.mp4").is_file()
        })
    }).unwrap_or(false)
}

// 递归下钻（最多 3 层）寻找 E2 结构：
// raw_xxx/e2calibdataset/clip_001/Camera0/video.mp4 这种嵌套也认
fn find_e2_structure(d: &Path, depth: u32) -> bool {
    if is_e2_dir(d) {
        return true;
    }
    if depth >= 3 {
        return false;
    }
    std::fs::read_dir(d).ok().map(|rd| {
        rd.filter_map(|e| e.ok()).any(|e| {
            let p = e.path();
            p.is_dir() && find_e2_structure(&p, depth + 1)
        })
    }).unwrap_or(false)
}

#[tauri::command]
fn inspect_dataset(path: String) -> DatasetInfo {
    let root = Path::new(&path);
    let mut captures: Vec<String> = vec![];
    let mut dtype = "unknown".to_string();

    let is_capture = |d: &Path| d.is_dir() && d.join("Camera4").exists()
        || (d.is_dir() && std::fs::read_dir(d).map(|rd| {
            rd.filter_map(|e| e.ok()).any(|e| {
                e.path().is_dir() && e.path().join("MetaInfo.xml").exists()
            })
        }).unwrap_or(false));
    let _ = is_capture; // 保留辅助闭包

    let has_meta = |d: &Path| {
        d.is_dir() && std::fs::read_dir(d).ok().map(|rd| {
            rd.filter_map(|e| e.ok()).any(|e| {
                let p = e.path();
                p.is_dir() && p.join("MetaInfo.xml").exists()
            })
        }).unwrap_or(false)
    };

    if root.is_dir() {
        if let Ok(rd) = std::fs::read_dir(root) {
            for e in rd.filter_map(|e| e.ok()) {
                let p = e.path();
                if p.is_dir() && has_meta(&p) {
                    captures.push(e.file_name().to_string_lossy().to_string());
                }
            }
        }
        if !captures.is_empty() || has_meta(root) {
            dtype = "qvr_dataset".to_string();
            if captures.is_empty() {
                captures.push(root.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default());
            }
        } else if root.join("device_calibration.xml").is_file() {
            // 标定结果目录（无采集会话，仅 device_calibration.xml [+ Calib.log]）
            dtype = "calib_result".to_string();
        } else {
            let has_video = std::fs::read_dir(root).ok().map(|rd| {
                rd.filter_map(|e| e.ok()).any(|e| {
                    let ext = e.path().extension().map(|x| x.to_string_lossy().to_lowercase());
                    matches!(ext.as_deref(), Some("mp4") | Some("avi") | Some("mov"))
                })
            }).unwrap_or(false);
            // E2 视频形态：本目录或下钻 3 层内的 CameraN/video.mp4 结构
            if has_video || find_e2_structure(root, 0) {
                dtype = "e2_raw".to_string();
            }
        }
    }
    DatasetInfo { path, dtype, captures }
}

#[tauri::command]
fn python_check() -> bool {
    Command::new(python_exe())
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[tauri::command]
fn open_path(path: String) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    let (prog, arg) = ("explorer", path.clone());
    #[cfg(target_os = "macos")]
    let (prog, arg) = ("open", path.clone());
    #[cfg(all(unix, not(target_os = "macos")))]
    let (prog, arg) = ("xdg-open", path.clone());
    Command::new(prog)
        .arg(arg)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("打开失败 {}: {}", path, e))
}

#[tauri::command]
fn run_diagnostics(
    app: tauri::AppHandle,
    dataset: String,
    point_ids: Vec<String>,
    offsets: Option<serde_json::Value>,
) -> Result<(), String> {
    let root = repo_root(&app);
    let registry_path = root.join("repair_points.yaml");
    let text = std::fs::read_to_string(&registry_path)
        .map_err(|e| format!("读取注册表失败: {}", e))?;
    let registry: Registry = serde_yaml::from_str(&text).map_err(|e| format!("解析注册表失败: {}", e))?;
    let points: Vec<Point> = registry
        .points
        .into_iter()
        .filter(|p| point_ids.contains(&p.id))
        .collect();
    if points.is_empty() {
        return Err("未选择任何诊断点".to_string());
    }

    let ts = chrono_like_timestamp();
    let dataset_name = Path::new(&dataset)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "dataset".to_string());
    let report_dir = reports_root().join(format!("{}_{}", dataset_name, ts));
    let _ = std::fs::create_dir_all(&report_dir);

    std::thread::spawn(move || {
        let mut summaries: Vec<PointSummary> = vec![];
        for point in &points {
            let _ = app.emit_all("diag:point", PointEvent {
                point_id: point.id.clone(),
                phase: "started".into(),
                summary: None,
            });
            let out_dir = report_dir.join(&point.id);
            let mut cmd = Command::new(python_exe());
            cmd.arg(root.join("diagnostics").join(&point.script))
                .arg("--dataset").arg(&dataset)
                .arg("--output").arg(&out_dir)
                .stdout(Stdio::null())
                .stderr(Stdio::piped());
            // 极线复验参数：时间对齐给出的 offset 透传
            if point.id == "epipolar" {
                if let Some(o) = &offsets {
                    if let Some(l) = o.get("left_offset_ms").and_then(|v| v.as_f64()) {
                        cmd.arg("--left-offset-ms").arg(l.to_string());
                    }
                    if let Some(r) = o.get("right_offset_ms").and_then(|v| v.as_f64()) {
                        cmd.arg("--right-offset-ms").arg(r.to_string());
                    }
                    if let Some(c) = o.get("calibration").and_then(|v| v.as_str()) {
                        cmd.arg("--calibration").arg(c);
                    }
                }
            }
            let result = cmd.spawn().and_then(|mut child| child.wait());
            let summary_path = out_dir.join("summary.json");
            let summary = std::fs::read_to_string(&summary_path).ok()
                .and_then(|t| serde_json::from_str::<PointSummary>(&t).ok());
            match (&summary, result) {
                (Some(s), _) => {
                    let phase = if s.status == "ERROR" { "failed" } else { "completed" };
                    let _ = app.emit_all("diag:point", PointEvent {
                        point_id: point.id.clone(), phase: phase.into(), summary: Some(s.clone()),
                    });
                    summaries.push(s.clone());
                }
                (None, r) => {
                    let err = r.map(|_| "无 summary 输出".to_string())
                        .unwrap_or_else(|e| format!("启动失败: {}", e));
                    let _ = app.emit_all("diag:point", PointEvent {
                        point_id: point.id.clone(),
                        phase: "failed".into(),
                        summary: Some(PointSummary {
                            point_id: point.id.clone(),
                            status: "ERROR".into(),
                            reason_code: Some("RUN_ERROR".into()),
                            message: err,
                            suggestion: String::new(),
                            stats: serde_json::json!({}),
                            problems: vec![],
                            links: vec![],
                        }),
                    });
                }
            }
        }
        // 聚合报告
        let agg_script = root.join("diagnostics").join("aggregate.py");
        let _ = Command::new(python_exe())
            .arg(agg_script)
            .arg("--reports-dir").arg(&report_dir)
            .arg("--output").arg(&report_dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let aggregate = std::fs::read_to_string(report_dir.join("summary.json")).ok()
            .and_then(|t| serde_json::from_str::<PointSummary>(&t).ok());
        let _ = app.emit_all("diag:done", DoneEvent {
            report_dir: report_dir.to_string_lossy().to_string(),
            aggregate,
            summaries,
        });
    });
    Ok(())
}

fn chrono_like_timestamp() -> String {
    // 不引入 chrono 依赖，用系统时间格式化 YYYYMMDD_HHMMSS
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let secs = now;
    // 简化：用本地时间偏移（Asia/Shanghai 场景够用；打包环境为产线本地时区）
    let tz_offset = std::env::var("TZ_OFFSET_SECS").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(28800);
    let local = (secs as i64 + tz_offset) as u64;
    let days = local / 86400;
    let rem = local % 86400;
    let h = (rem / 3600) as u32;
    let mi = ((rem % 3600) / 60) as u32;
    let sec = (rem % 60) as u32;
    // 天数转日期（简化算法）
    let mut days_left = days as i64;
    let mut y = 1970;
    loop {
        let year_days = if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 { 366 } else { 365 };
        if days_left >= year_days { days_left -= year_days; y += 1; } else { break; }
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let months = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut m = 1;
    for md in months {
        if days_left >= md { days_left -= md; m += 1; } else { break; }
    }
    let d = days_left + 1;
    format!("{:04}{:02}{:02}_{:02}{:02}{:02}", y, m, d, h, mi, sec)
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            get_registry,
            inspect_dataset,
            python_check,
            open_path,
            run_diagnostics,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
