#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断脚本统一契约。

每个诊断脚本：
  输入:  --dataset <dir> --output <dir> (+ 自定义参数)
  输出:  <output>/summary.json   机器可读结果
         <output>/report.html    自包含报告
         <output>/<artifacts>    诊断点自定义产物（csv/svg/图）
  退出码: 0=PASS 1=FAIL 2=INSUFFICIENT_DATA 或运行异常

summary.json schema：
{
  "point_id": "frame_drops",           # 诊断点 id（与 repair_points.yaml 对齐）
  "status": "PASS|FAIL|WARN|INSUFFICIENT_DATA|ERROR",
  "reason_code": "机器可读原因码",       # FAIL/INSUFFICIENT_DATA/ERROR 时必填，PASS 可为 null
  "message": "中文原因描述",
  "suggestion": "处理建议",
  "stats": {...},                      # 关键统计量
  "problems": [...],                   # 问题集合（丢帧点/异常帧/相位差...）
  "links": [{"point_id": ..., "hint": ...}]   # 因果链：建议继续跑哪个诊断点
}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

STATUS_EXIT = {"PASS": 0, "WARN": 0, "FAIL": 1, "INSUFFICIENT_DATA": 2, "ERROR": 2}


@dataclass
class Summary:
    point_id: str
    status: str = "PASS"
    reason_code: Optional[str] = None
    message: str = ""
    suggestion: str = ""
    stats: Dict[str, Any] = field(default_factory=dict)
    problems: List[Dict[str, Any]] = field(default_factory=list)
    links: List[Dict[str, str]] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return STATUS_EXIT[self.status]

    def fail(self, reason_code: str, message: str, suggestion: str = "") -> "Summary":
        self.status = "FAIL"
        self.reason_code = reason_code
        self.message = message
        self.suggestion = suggestion
        return self

    def insufficient(self, reason_code: str, message: str, suggestion: str = "") -> "Summary":
        self.status = "INSUFFICIENT_DATA"
        self.reason_code = reason_code
        self.message = message
        self.suggestion = suggestion
        return self

    def error(self, reason_code: str, message: str) -> "Summary":
        self.status = "ERROR"
        self.reason_code = reason_code
        self.message = message
        return self

    def warn(self, reason_code: str, message: str, suggestion: str = "") -> "Summary":
        self.status = "WARN"
        self.reason_code = reason_code
        self.message = message
        self.suggestion = suggestion
        return self

    def write(self, output: Path) -> None:
        output.mkdir(parents=True, exist_ok=True)
        data = {
            "point_id": self.point_id,
            "status": self.status,
            "reason_code": self.reason_code,
            "message": self.message,
            "suggestion": self.suggestion,
            "stats": self.stats,
            "problems": self.problems,
            "links": self.links,
        }
        (output / "summary.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )


def base_parser(point_id: str, description: str):
    import argparse

    parser = argparse.ArgumentParser(prog=f"diag_{point_id}", description=description)
    parser.add_argument("--dataset", required=True, type=Path, help="数据集根目录")
    parser.add_argument("--output", required=True, type=Path, help="输出目录")
    return parser
