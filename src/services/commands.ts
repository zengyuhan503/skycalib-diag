import { invoke } from "@tauri-apps/api/tauri";
import { listen } from "@tauri-apps/api/event";
import { open as dialogOpen } from "@tauri-apps/api/dialog";

export interface Group {
  id: string;
  name: string;
}

export interface Point {
  id: string;
  name: string;
  group: string;
  script: string;
  dataset_types: string[];
  description: string;
  related_codes?: string[];
  requires_calibration?: boolean;
  phase?: number;
}

export interface Registry {
  version: number;
  groups: Group[];
  points: Point[];
}

export interface DatasetInfo {
  path: string;
  dtype: string;
  captures: string[];
}

export interface PointSummary {
  point_id: string;
  status: "PASS" | "WARN" | "FAIL" | "INSUFFICIENT_DATA" | "ERROR";
  reason_code: string | null;
  message: string;
  suggestion: string;
  stats: Record<string, unknown>;
  problems: unknown[];
  links: Array<{ point_id: string; hint: string }>;
}

export interface PointEvent {
  point_id: string;
  phase: "started" | "completed" | "failed";
  summary: PointSummary | null;
}

export interface DoneEvent {
  report_dir: string;
  aggregate: PointSummary | null;
  summaries: PointSummary[];
}

export const getRegistry = () => invoke<Registry>("get_registry");
export const inspectDataset = (path: string) => invoke<DatasetInfo>("inspect_dataset", { path });
export const pythonCheck = () => invoke<boolean>("python_check");
export const openPath = (path: string) => invoke<void>("open_path", { path });
export const runDiagnostics = (dataset: string, pointIds: string[], offsets?: Record<string, unknown>) =>
  invoke<void>("run_diagnostics", { dataset, pointIds, offsets });
export const pickDirectory = () => dialogOpen({ directory: true });
export const onPointEvent = (cb: (e: PointEvent) => void) =>
  listen<PointEvent>("diag:point", (ev) => cb(ev.payload));
export const onDone = (cb: (e: DoneEvent) => void) =>
  listen<DoneEvent>("diag:done", (ev) => cb(ev.payload));
