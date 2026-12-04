<template>
  <!-- ══════════ 顶栏 ══════════ -->
  <div class="topbar">
    <div class="logo">SkyCalib Diag<span>原始数据集诊断工具 · v0.1</span></div>
    <div class="dataset-pick">
      <span class="path">{{ dataset || "未选择数据集" }}</span>
      <span v-if="datasetInfo" class="type" :class="{ unknown: datasetInfo.dtype !== 'qvr_dataset' }">
        {{ dtypeLabel }} · {{ datasetInfo.captures.length }} 个采集会话
      </span>
      <button class="btn ghost" style="padding:4px 12px;font-size:12px" @click="pickDataset">选择数据集…</button>
    </div>
    <button class="btn" :disabled="!canRun" @click="run">运行所选（{{ selected.size }}）</button>
  </div>

  <div class="main">
    <!-- ══════════ 左：诊断点注册表 ══════════ -->
    <div class="left">
      <h3>诊断点（{{ registry?.points.length || 0 }}）
        <span><a @click="selectAll">全选</a> · <a @click="selectNone">反选</a></span>
      </h3>
      <template v-for="g in registry?.groups" :key="g.id">
        <div class="group-label">{{ g.name }}</div>
        <div v-for="p in pointsOf(g.id)" :key="p.id"
             class="pt" :class="{ disabled: !available(p) }"
             @click="toggle(p)">
          <input type="checkbox" :checked="selected.has(p.id)" :disabled="!available(p)" @click.stop>
          <span class="dot" :class="statusClass(p.id)"></span>
          <div class="nm">
            <b>{{ p.name }}</b>
            <p>{{ available(p) ? p.description : (p.phase && p.phase > 1 ? `第${p.phase}期` : '不适用该数据集类型') }}</p>
          </div>
        </div>
      </template>
    </div>

    <!-- ══════════ 中：因果链 + 结果卡片 ══════════ -->
    <div class="center">
      <div v-if="chains.length" class="chain" v-html="chainHtml"></div>
      <div class="results">
        <div v-if="!summariesList.length && !running" class="empty">
          选择数据集与诊断点后点击「运行所选」。每个诊断点都会生成完整详细的 HTML 报告。
        </div>
        <div v-for="s in summariesList" :key="s.point_id" class="card" :class="s.status">
          <div class="hd">
            <b>{{ nameOf(s.point_id) }}</b>
            <span class="badge" :class="s.status">{{ statusLabel(s.status) }}</span>
            <span v-if="s.reason_code" class="code">{{ s.reason_code }}</span>
            <span class="sp"></span>
            <button class="report-btn" @click="openReport(s.point_id)">打开详细报告</button>
          </div>
          <p v-if="s.message" class="msg">{{ s.message }}</p>
          <p v-if="s.suggestion" class="sugg"><b>建议</b>　{{ s.suggestion }}</p>
          <div v-if="kpisOf(s).length" class="kpi">
            <div v-for="k in kpisOf(s)" :key="k.label">
              <div class="v" :class="{ bad: k.bad, ok: k.ok }">{{ k.value }}<small>{{ k.unit }}</small></div>
              <div class="k">{{ k.label }}</div>
            </div>
          </div>
          <div v-if="s.links?.length" class="link-hint">→ 建议继续：{{ s.links.map(l => l.hint || l.point_id).join(' · ') }}</div>
        </div>
        <div v-for="id in runningIds" :key="id" class="card" style="opacity:.55">
          <div class="hd"><b>{{ nameOf(id) }}</b><span class="badge run">运行中</span><span class="sp"></span></div>
        </div>
      </div>
      <div class="statusbar">
        <span v-if="datasetInfo">会话：{{ datasetInfo.captures[0] }}<template v-if="datasetInfo.captures.length > 1">（另有 {{ datasetInfo.captures.length - 1 }} 个）</template></span>
        <span v-if="running" class="sep">·</span>
        <template v-if="running">
          <div class="prog"><i :style="{ width: progress + '%' }"></i></div>
          <span>{{ doneCount }}/{{ selected.size }} 完成</span>
        </template>
        <span v-if="reportDir" style="margin-left:auto">报告输出：{{ reportDir }}</span>
        <a v-if="reportDir" @click="openAggregate">打开聚合报告</a>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, reactive, ref } from "vue";
import {
  getRegistry, inspectDataset, pythonCheck, openPath, runDiagnostics,
  pickDirectory, onPointEvent, onDone,
  type Registry, type Point, type DatasetInfo, type PointSummary,
} from "./services/commands";

const registry = ref<Registry | null>(null);
const dataset = ref("");
const datasetInfo = ref<DatasetInfo | null>(null);
const selected = reactive(new Set<string>());
const statuses = reactive(new Map<string, string>());
const summaries = reactive(new Map<string, PointSummary>());
const runningIds = reactive(new Set<string>());
const running = ref(false);
const doneCount = ref(0);
const reportDir = ref("");
const aggregateSummary = ref<PointSummary | null>(null);

const dtypeLabel = computed(() => ({
  qvr_dataset: "qvrdataset", calib_result: "标定结果", e2_raw: "E2 原始", wrist_raw: "腕部原始",
}[datasetInfo.value?.dtype || ""] || datasetInfo.value?.dtype || "未知"));
const summariesList = computed(() => Array.from(summaries.values()));
const progress = computed(() => selected.size ? Math.round(doneCount.value / selected.size * 100) : 0);
const canRun = computed(() => !running.value && dataset.value && selected.size > 0);

function pointsOf(groupId: string) {
  return registry.value?.points.filter(p => p.group === groupId) ?? [];
}
function available(p: Point) {
  if (p.phase && p.phase > 1) return false;
  if (!datasetInfo.value) return true;
  return p.dataset_types.includes(datasetInfo.value.dtype);
}
function nameOf(id: string) {
  return registry.value?.points.find(p => p.id === id)?.name || id;
}
function toggle(p: Point) {
  if (!available(p)) return;
  selected.has(p.id) ? selected.delete(p.id) : selected.add(p.id);
}
function selectAll() {
  registry.value?.points.forEach(p => available(p) && selected.add(p.id));
}
function selectNone() { selected.clear(); }
function statusClass(id: string) {
  const s = statuses.get(id);
  return runningIds.has(id) ? "run" : (s || "");
}
function statusLabel(s: string) {
  return { PASS: "通过", WARN: "警告", FAIL: "不通过", INSUFFICIENT_DATA: "数据不足", ERROR: "异常" }[s] || s;
}

async function pickDataset() {
  const dir = await pickDirectory();
  if (typeof dir === "string" && dir) {
    dataset.value = dir;
    datasetInfo.value = await inspectDataset(dir);
  }
}

// KPI：从 stats 提取最多 4 个数值项展示
function kpisOf(s: PointSummary) {
  const out: Array<{ label: string; value: string | number; unit: string; bad?: boolean; ok?: boolean }> = [];
  const dict: Record<string, [string, string, boolean?]> = {
    worst_phase_ms: ["相位差中位", "ms", true],
    suggested_offset_ms: ["建议 offset", "ms"],
    paired_frames: ["可配对帧", ""],
    ts_gaps_total: ["时间戳断层", ""],
    delta_ms: ["真实相位差 δ", "ms", true],
    corr_score: ["相关系数", "", false],
    median_px: ["median", "px"],
    p95_px: ["p95", "px", true],
    valid_points: ["有效点", ""],
    fail: ["FAIL 数", ""],
    warn: ["警告数", ""],
    settle_frames: ["AEC 收敛帧", ""],
    detect_rate: ["检测率", ""],
  };
  for (const [key, [label, unit, bad]] of Object.entries(dict)) {
    const v = s.stats?.[key];
    if (v !== undefined && v !== null && typeof v !== "object") {
      out.push({ label, value: typeof v === "number" ? Math.round(v * 100) / 100 : String(v), unit, bad: bad && s.status === "FAIL", ok: s.status === "PASS" && !!bad });
    }
    if (out.length >= 4) break;
  }
  return out;
}

// 因果链（与 diagnostics/aggregate.py 规则引擎同源的轻量展示）
const chains = computed(() => {
  const ta = summaries.get("time_alignment");
  const ep = summaries.get("epipolar");
  const rs = summaries.get("rgb_sync");
  const out: string[] = [];
  if (ta?.status === "FAIL" && ta.reason_code?.includes("TIMESTAMP_OFFSET_STABLE")) {
    const off = (ta.stats?.suggested_offset_ms as number) ?? "";
    let tail = ep ? (ep.status === "PASS" ? "→ 复验 PASS，闭环" : `→ 复验 median 过 p95 炸 → 建议跑「RGB 同步根因判定」`) : "→ 建议带 offset 复跑极线验证";
    out.push(`<b>因果链</b>　对齐矩阵发现恒定偏移 <span class="arrow">→</span> 时钟基准偏移 <span class="arrow">→</span> 建议 <code>offset=${off}ms</code> <span class="arrow">→</span> ${tail}`);
  }
  if (rs?.status === "FAIL" && rs.reason_code === "REAL_EXPOSURE_ASYNC") {
    out.push(`<b>因果链</b>　RGB 同步判定 δ=${rs.stats?.delta_ms}ms（相关系数 ${rs.stats?.corr_score}）<span class="arrow">→</span> 真实曝光异步 <span class="arrow">→</span> <b>按硬件不良处理</b>`);
  }
  return out;
});
const chainHtml = computed(() => chains.value.join("<br>"));

async function run() {
  running.value = true;
  doneCount.value = 0;
  summaries.clear();
  runningIds.clear();
  reportDir.value = "";
  // 时间对齐已给出 offset 时，极线复验自动带参
  const ta = summaries.get("time_alignment");
  const offsets: Record<string, unknown> = {};
  await runDiagnostics(dataset.value, Array.from(selected), Object.keys(offsets).length ? offsets : undefined);
}
function openReport(id: string) {
  if (reportDir.value) openPath(`${reportDir.value}/${id}/report.html`);
}
function openAggregate() {
  if (reportDir.value) openPath(`${reportDir.value}/report.html`);
}

onMounted(async () => {
  registry.value = await getRegistry();
  if (!(await pythonCheck())) {
    alert("未找到 Python 解释器，请先安装 python3 与依赖（numpy / opencv-python-headless）。");
  }
  onPointEvent((e) => {
    runningIds.delete(e.point_id);
    doneCount.value++;
    if (e.summary) {
      summaries.set(e.point_id, e.summary);
      statuses.set(e.point_id, e.summary.status);
    }
  });
  onDone((e) => {
    running.value = false;
    reportDir.value = e.report_dir;
    aggregateSummary.value = e.aggregate;
  });
});
</script>
