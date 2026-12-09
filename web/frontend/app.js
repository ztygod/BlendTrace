import { request, upload } from "./api.js";

const $ = id => document.getElementById(id);
const video = $("source-video");
const score = value => Number.isFinite(value) ? value.toFixed(4) : "—";
const percent = value => Number.isFinite(value) ? `${(100 * value).toFixed(2)}%` : "—";
const timestamp = seconds => {
  if (!Number.isFinite(seconds)) return "时间戳未知";
  const total = Math.round(seconds * 1000);
  const minutes = String(Math.floor(total / 60000)).padStart(2, "0");
  const remainder = String(Math.floor(total / 1000) % 60).padStart(2, "0");
  return `${minutes}:${remainder}.${String(total % 1000).padStart(3, "0")}`;
};
const jobNames = { queued: "排队中", running: "检测中", completed: "已完成", failed: "处理失败" };
const stageNames = { queued: "等待本地模型", loading: "加载 SBI 模型", scoring: "抽帧并评分", explaining: "生成判假热图" };
const methodNames = { Deepfakes: "Deepfakes", Face2Face: "Face2Face", FaceSwap: "FaceSwap", NeuralTextures: "NeuralTextures" };
const state = { meta: null, selection: null, job: null, submission: null, frame: null, previewUrl: null };

function busy() {
  return state.submission !== null || ["queued", "running"].includes(state.job?.status);
}

function showMessage(id, message) {
  const element = $(id);
  element.hidden = !message;
  element.textContent = message || "";
}

function setPreview(url) {
  video.pause();
  if (state.previewUrl?.startsWith("blob:")) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = url;
  if (url) video.src = url;
  else video.removeAttribute("src");
  video.load();
  showMessage("preview-notice", "");
  setMode("video");
}

function setMode(mode) {
  const heat = mode === "heat" && state.frame?.heatmap && state.job?.status === "completed";
  $("video-mode").setAttribute("aria-pressed", String(!heat));
  $("heat-mode").setAttribute("aria-pressed", String(Boolean(heat)));
  $("heat-mode").disabled = !state.frame?.heatmap;
  video.hidden = Boolean(heat) || !state.previewUrl;
  $("video-empty").hidden = Boolean(state.previewUrl);
  $("heatmap").hidden = !heat;
  $("heatmap-label").hidden = !heat;
  if (heat) {
    video.pause();
    $("heatmap").src = `/api/jobs/${state.job.id}/heatmap/${state.frame.frame}`;
    $("heatmap-label").textContent = `${timestamp(state.frame.time_seconds)} · Grad-CAM++`;
  }
}

function renderControls() {
  $("start-job").disabled = !state.meta?.ready || !state.selection || busy();
  $("pick-file").disabled = busy();
  document.querySelectorAll("[data-sample]").forEach(button => {
    button.disabled = busy();
    button.setAttribute("aria-pressed", String(state.selection?.sample === button.dataset.sample));
  });
}

function renderJob() {
  const job = state.job;
  const result = job?.result;
  const status = job?.status;
  const submitting = state.submission !== null;
  const pill = $("result-state");
  pill.dataset.state = status || "";
  pill.textContent = submitting ? "正在提交" : jobNames[status] || "待检测";
  $("video-score").textContent = score(result?.score);
  const note = result?.status === "no_face" ? "采样帧中未检测到人脸"
    : Number.isFinite(result?.score) ? (result.score >= 0.5 ? "高于或等于 0.5 演示阈值" : "低于 0.5 演示阈值")
    : "检测完成后显示 0–1 的模型分数";
  $("score-note").textContent = note;
  $("sampled-frames").textContent = result?.sampled_frames ?? "—";
  $("valid-frames").textContent = result?.valid_frames ?? "—";
  $("job-progress").hidden = !busy();
  $("progress-label").textContent = submitting ? "正在提交视频" : (stageNames[job?.stage] || "");
  const bar = $("progress-bar");
  if (submitting) {
    bar.max = 100;
    bar.value = state.submission;
    $("progress-count").textContent = `${state.submission}%`;
  } else if (job?.stage === "scoring") {
    bar.max = job.target_frames;
    bar.value = job.processed_frames;
    $("progress-count").textContent = `${job.processed_frames} / ${job.target_frames} 帧`;
  } else {
    bar.removeAttribute("value");
    $("progress-count").textContent = "";
  }
  $("download-result").hidden = !result;
  if (result) $("download-result").href = `/api/jobs/${job.id}`;
  $("start-job").textContent = busy() ? "正在处理…" : status ? "重新检测" : "开始检测";
  renderControls();
}

function selectFrame(frame, showHeatmap = false) {
  state.frame = frame;
  video.pause();
  if (Number.isFinite(frame.time_seconds)) video.currentTime = frame.time_seconds;
  const notes = [timestamp(frame.time_seconds), `判假 ${score(frame.score)}`];
  if (frame.heatmap) notes.push("可查看模型关注区域");
  $("frame-details").textContent = notes.join(" · ");
  $("timeline").querySelectorAll("button").forEach(element => {
    element.setAttribute("aria-pressed", String(Number(element.dataset.frame) === frame.frame));
  });
  setMode(showHeatmap ? "heat" : "video");
}

function renderTimeline() {
  const result = state.job?.result;
  const frames = result?.frames || [];
  $("timeline").replaceChildren();
  $("timeline").hidden = !frames.length;
  $("timeline-labels").hidden = !frames.length;
  $("frame-legend").hidden = !frames.some(frame => frame.heatmap);
  $("timeline-empty").hidden = Boolean(frames.length);
  $("timeline-empty").textContent = result ? "没有可评分的人脸帧" : "等待检测结果";
  $("frame-details").textContent = "检测完成后，可点选帧查看时间戳和分数。";
  state.frame = null;
  setMode("video");
  if (!frames.length) return;
  for (const frame of frames) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.frame = frame.frame;
    button.classList.toggle("evidence", Boolean(frame.heatmap));
    button.style.setProperty("--bar", `${Math.max(0, Math.min(100, frame.score * 100))}%`);
    button.title = `${timestamp(frame.time_seconds)} / ${score(frame.score)}${frame.heatmap ? " / 有热图" : ""}`;
    button.setAttribute("aria-label", button.title);
    button.append(document.createElement("i"));
    button.addEventListener("click", () => selectFrame(frame, Boolean(frame.heatmap)));
    $("timeline").append(button);
  }
  $("time-start").textContent = timestamp(frames[0].time_seconds);
  $("time-end").textContent = timestamp(frames.at(-1).time_seconds);
  const best = frames.reduce((highest, frame) => frame.score > highest.score ? frame : highest);
  selectFrame(best, Boolean(best.heatmap));
}

function clearJob() {
  state.job = null;
  localStorage.removeItem("blendtrace:last-job");
  showMessage("job-error", "");
  renderJob();
  renderTimeline();
}

function pickFile(file) {
  if (!file || busy()) return;
  if (!file.name.toLowerCase().endsWith(".mp4") || !file.size) {
    showMessage("job-error", "请选择一个非空的 MP4 文件。");
    return;
  }
  if (file.size > (state.meta?.max_upload_bytes ?? 250 * 1024 * 1024)) {
    showMessage("job-error", "视频大小超过 250 MB。");
    return;
  }
  state.selection = { file };
  clearJob();
  $("selected-source").textContent = file.name;
  setPreview(URL.createObjectURL(file));
}

function pickSample(sample) {
  if (busy()) return;
  state.selection = { sample: sample.id };
  clearJob();
  $("selected-source").textContent = `${sample.name} · ${sample.filename}`;
  setPreview(`/api/samples/${sample.id}/video`);
}

async function poll(jobId) {
  let failures = 0;
  while (state.job?.id === jobId && busy()) {
    await new Promise(resolve => setTimeout(resolve, 850));
    try {
      state.job = await request(`/api/jobs/${jobId}`);
      failures = 0;
      if (state.job.error || !busy()) showMessage("job-error", state.job.error);
      renderJob();
      if (!busy()) renderTimeline();
    } catch (error) {
      if (++failures < 4) continue;
      showMessage("job-error", `${error.message} 刷新页面可重新读取检测状态。`);
      break;
    }
  }
}

$("start-job").addEventListener("click", async () => {
  if (busy() || !state.selection) return;
  const selection = state.selection;
  clearJob();
  state.submission = 0;
  renderJob();
  try {
    state.job = selection.file
      ? await upload(selection.file, progress => { state.submission = progress; renderJob(); })
      : await request(`/api/jobs/sample/${selection.sample}`, { method: "POST" });
    localStorage.setItem("blendtrace:last-job", state.job.id);
  } catch (failure) {
    showMessage("job-error", failure.message);
  } finally {
    state.submission = null;
    renderJob();
  }
  if (state.job) void poll(state.job.id);
});

$("pick-file").addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", event => {
  pickFile(event.target.files[0]);
  event.target.value = "";
});
for (const event of ["dragover", "dragleave", "drop"]) {
  $("drop-area").addEventListener(event, input => {
    input.preventDefault();
    $("drop-area").classList.toggle("dragging", event === "dragover");
    if (event === "drop") pickFile(input.dataTransfer.files[0]);
  });
}
$("video-mode").addEventListener("click", () => setMode("video"));
$("heat-mode").addEventListener("click", () => setMode("heat"));
video.addEventListener("error", () => {
  if (state.previewUrl) showMessage("preview-notice", "浏览器无法预览此编码，仍可提交到本地模型检测。");
});

async function loadBenchmark() {
  const refresh = $("refresh-benchmark");
  refresh.disabled = true;
  try {
    const data = await request("/api/benchmark");
    $("benchmark-auc").textContent = percent(data.auc);
    $("benchmark-ap").textContent = percent(data.ap);
    $("benchmark-count").textContent = `${data.scored} / ${data.expected}`;
    const messages = { complete: "已读取完整实测结果。", partial: "评测结果尚未齐备，完成后将显示 AUC 和 AP。",
      incomplete: "部分视频解码失败，完整指标待复核。", pending: "本机尚无可展示的评测结果。",
      unverified: "本机结果的权重或评测设置与此基线不符。" };
    $("benchmark-status").textContent = messages[data.status];
    $("benchmark-methods").replaceChildren();
    for (const [key, label] of Object.entries(methodNames)) {
      const row = document.createElement("tr");
      const method = data.by_method?.[key];
      for (const [index, value] of [label, method?.real ?? "—", method?.fake ?? "—", percent(method?.auc), percent(method?.ap)].entries()) {
        const cell = document.createElement(index === 0 ? "th" : "td");
        if (index === 0) cell.scope = "row";
        cell.textContent = value;
        row.append(cell);
      }
      $("benchmark-methods").append(row);
    }
  } catch (error) {
    $("benchmark-status").textContent = error.message;
  } finally {
    refresh.disabled = false;
  }
}

function navigate() {
  const show = location.hash === "#benchmark" ? "benchmark" : "detect";
  $("detect").hidden = show !== "detect";
  $("benchmark").hidden = show !== "benchmark";
  $("section-name").textContent = show === "detect" ? "视频检测" : "实验结果";
  document.querySelectorAll(".nav-link").forEach(link => {
    if (link.hash === `#${show}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (show === "benchmark") void loadBenchmark();
}

$("refresh-benchmark").addEventListener("click", loadBenchmark);
window.addEventListener("hashchange", navigate);
navigate();

async function initialize() {
  const modelStatus = $("model-status");
  try {
    state.meta = await request("/api/meta");
    modelStatus.dataset.ready = String(state.meta.ready);
    modelStatus.lastChild.textContent = state.meta.ready ? " 模型就绪" : " 模型未安装";
    $("checkpoint").textContent = state.meta.checkpoint;
    for (const sample of state.meta.samples.filter(item => item.available)) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.sample = sample.id;
      button.textContent = sample.name;
      button.addEventListener("click", () => pickSample(sample));
      $("sample-buttons").append(button);
    }
    const previous = localStorage.getItem("blendtrace:last-job");
    if (previous && !state.selection && !state.job) {
      state.job = await request(`/api/jobs/${previous}`).catch(() => null);
      if (state.job) {
        $("selected-source").textContent = state.job.filename;
        setPreview(`/api/jobs/${previous}/video`);
        showMessage("job-error", state.job.error);
        renderTimeline();
        if (busy()) void poll(previous);
      }
    }
    renderJob();
  } catch (error) {
    modelStatus.lastChild.textContent = " 服务未连接";
    showMessage("job-error", error.message);
  }
}

void initialize();
