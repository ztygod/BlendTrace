<script setup>
import { computed, onBeforeUnmount, onMounted, ref, shallowRef } from 'vue';
import { request, upload } from './api.js';
import { frameTime, score } from './format.js';
import FrameTimeline from './FrameTimeline.vue';

const props = defineProps({
  meta: Object,
  serviceError: String,
});

const jobLabels = { queued: '排队中', running: '检测中', completed: '已完成', failed: '检测失败' };
const stageLabels = { queued: '等待本地模型', loading: '加载 SBI 模型', scoring: '抽帧并评分', explaining: '生成热图' };
const lastJobKey = 'blendtrace:last-job';
const threshold = 0.5;

const fileInput = ref(null);
const video = ref(null);
const source = shallowRef(null);
const job = ref(null);
const submission = ref(null);
const selectedFrame = ref(null);
const mode = ref('video');
const dragging = ref(false);
const previewError = ref('');
const jobError = ref('');
const pollError = ref('');
let disposed = false;

const samples = computed(() => props.meta?.samples.filter(sample => sample.available) ?? []);
const maxBytes = computed(() => props.meta?.max_upload_bytes ?? 250 * 1024 * 1024);
const maxSize = computed(() => `${maxBytes.value / (1024 * 1024)} MB`);
const running = computed(() => ['queued', 'running'].includes(job.value?.status));
const busy = computed(() => submission.value !== null || running.value);
const canSubmit = computed(() => Boolean(source.value?.file)
  || samples.value.some(sample => sample.id === source.value?.sample));
const result = computed(() => job.value?.result);
const statusLabel = computed(() => submission.value !== null ? '提交中' : jobLabels[job.value?.status] ?? '待检测');
const scoreNote = computed(() => {
  if (result.value?.status === 'no_face') return '采样帧中没有检测到人脸。';
  if (!Number.isFinite(result.value?.score)) return '分数越高，模型越倾向判断为伪造。';
  return result.value.score >= threshold ? '达到演示阈值（0.5）' : '低于演示阈值（0.5）';
});
const progress = computed(() => {
  if (submission.value !== null) {
    return { label: '提交视频', count: `${submission.value}%`, value: submission.value, max: 100 };
  }
  const label = stageLabels[job.value?.stage];
  if (job.value?.stage === 'scoring') {
    const { processed_frames, target_frames } = job.value;
    return { label, count: `${processed_frames} / ${target_frames} 帧`, value: processed_frames, max: target_frames };
  }
  return { label };
});
const heatmapUrl = computed(() => selectedFrame.value?.heatmap && job.value?.status === 'completed'
  ? `/api/jobs/${job.value.id}/heatmap/${selectedFrame.value.frame}` : null);

function saveJob(id) {
  try {
    if (id) localStorage.setItem(lastJobKey, id);
    else localStorage.removeItem(lastJobKey);
  } catch {
    // Detection can continue when browser storage is unavailable.
  }
}

function releasePreview() {
  video.value?.pause();
  if (source.value?.file) URL.revokeObjectURL(source.value.url);
}

function setSource(next) {
  releasePreview();
  source.value = next;
  previewError.value = '';
}

function clearJob() {
  job.value = null;
  selectedFrame.value = null;
  mode.value = 'video';
  jobError.value = '';
  pollError.value = '';
  saveJob(null);
}

function pickFile(file) {
  if (!file || busy.value) return;
  if (!file.name.toLowerCase().endsWith('.mp4') || !file.size) {
    jobError.value = '请选择一个非空的 MP4 文件。';
    return;
  }
  if (file.size > maxBytes.value) {
    jobError.value = `视频大小超过 ${maxSize.value}。`;
    return;
  }
  clearJob();
  setSource({ file, name: file.name, url: URL.createObjectURL(file) });
}

function pickSample(sample) {
  if (busy.value) return;
  clearJob();
  setSource({ sample: sample.id, name: sample.filename, url: `/api/samples/${sample.id}/video` });
}

function changeFile(event) {
  pickFile(event.target.files[0]);
  event.target.value = '';
}

function leaveStage(event) {
  if (!event.currentTarget.contains(event.relatedTarget)) dragging.value = false;
}

function dropFile(event) {
  dragging.value = false;
  pickFile(event.dataTransfer.files[0]);
}

function setMode(next) {
  if (next === 'heatmap' && !heatmapUrl.value) return;
  if (next === 'heatmap') video.value?.pause();
  mode.value = next;
}

function seekToSelectedFrame() {
  const time = selectedFrame.value?.time_seconds;
  if (video.value?.readyState >= 1 && Number.isFinite(time)) video.value.currentTime = time;
}

function selectFrame(frame) {
  selectedFrame.value = frame;
  video.value?.pause();
  seekToSelectedFrame();
  setMode(frame.heatmap ? 'heatmap' : 'video');
}

function applyJob(update) {
  job.value = update;
  if (update.status === 'failed') jobError.value = update.error;
  const frames = update.result?.frames;
  if (frames?.length) {
    const highest = frames.reduce((best, frame) => frame.score > best.score ? frame : best);
    selectFrame(highest);
  }
}

async function poll(id) {
  let failures = 0;
  pollError.value = '';
  while (!disposed && running.value && job.value.id === id) {
    await new Promise(resolve => setTimeout(resolve, 850));
    if (disposed) return;
    try {
      const update = await request(`/api/jobs/${id}`);
      if (disposed) return;
      applyJob(update);
      failures = 0;
    } catch (error) {
      if (++failures < 4) continue;
      pollError.value = error.message;
      return;
    }
  }
}

async function startJob() {
  if (!props.meta?.ready || !canSubmit.value || busy.value) return;
  const current = source.value;
  clearJob();
  submission.value = 0;
  try {
    const update = current.file
      ? await upload(current.file, progress => { submission.value = progress; })
      : await request(`/api/jobs/sample/${current.sample}`, { method: 'POST' });
    applyJob(update);
    saveJob(update.id);
  } catch (error) {
    jobError.value = error.message;
  } finally {
    submission.value = null;
  }
  if (running.value) void poll(job.value.id);
}

async function restoreJob() {
  try {
    const id = localStorage.getItem(lastJobKey);
    if (!id) return;
    const previous = await request(`/api/jobs/${id}`);
    if (disposed || source.value) return;
    setSource({ name: previous.filename, sample: previous.sample, url: `/api/jobs/${id}/video` });
    applyJob(previous);
    if (running.value) void poll(id);
  } catch {
    // A stored job may have been removed from disk.
  }
}

onMounted(restoreJob);
onBeforeUnmount(() => {
  disposed = true;
  releasePreview();
});
</script>

<template>
  <section aria-labelledby="detect-title">
    <header class="page-heading">
      <h1 id="detect-title">视频检测</h1>
      <p>用 SBI 检测人脸伪造，查看分数和热图。</p>
    </header>

    <div class="workspace">
      <section class="panel preview-panel" aria-labelledby="preview-title">
        <header class="panel-header">
          <div class="preview-heading">
            <h2 id="preview-title">视频预览</h2>
            <p v-if="source" class="filename" :title="source.name">{{ source.name }}</p>
          </div>
          <div class="preview-modes" role="group" aria-label="预览模式">
            <button type="button" :aria-pressed="mode === 'video'" @click="setMode('video')">原视频</button>
            <button type="button" :aria-pressed="mode === 'heatmap'" :disabled="!heatmapUrl" @click="setMode('heatmap')">热图</button>
          </div>
        </header>

        <div
          class="video-stage"
          :class="{ dragging }"
          @dragover.prevent="dragging = !busy"
          @dragleave="leaveStage"
          @drop.prevent="dropFile"
        >
          <div v-if="!source" class="video-placeholder">
            <span class="video-mark" aria-hidden="true"></span>
            <p>将 MP4 拖到这里</p>
            <button class="button stage-button" type="button" @click="fileInput?.click()">选择视频</button>
          </div>
          <video
            v-if="source"
            v-show="mode === 'video'"
            :key="source.url"
            ref="video"
            :src="source.url"
            controls
            playsinline
            preload="metadata"
            aria-label="原视频"
            @loadedmetadata="seekToSelectedFrame"
            @error="previewError = '浏览器无法预览此编码，仍可提交检测。'"
          ></video>
          <template v-if="mode === 'heatmap' && heatmapUrl">
            <img :src="heatmapUrl" alt="所选视频帧的 Grad-CAM++ 热图">
            <span class="heatmap-label">{{ frameTime(selectedFrame) }} · Grad-CAM++</span>
          </template>
        </div>

        <div class="source-bar">
          <div v-if="samples.length" class="sample-list" role="group" aria-label="公开样例">
            <span>公开样例</span>
            <button
              v-for="sample in samples"
              :key="sample.id"
              class="sample-button"
              type="button"
              :disabled="busy"
              :aria-pressed="source?.sample === sample.id"
              @click="pickSample(sample)"
            >{{ sample.name.replace('公开', '') }}</button>
          </div>
          <div class="source-controls">
            <span class="file-limit">MP4 · 最大 {{ maxSize }}</span>
            <input ref="fileInput" type="file" accept=".mp4,video/mp4" :disabled="busy" hidden @change="changeFile">
            <button v-if="source" class="text-button" type="button" :disabled="busy" @click="fileInput?.click()">更换视频</button>
          </div>
        </div>
        <p v-if="previewError && mode === 'video'" class="preview-error" role="status">{{ previewError }}</p>
      </section>

      <section class="panel result-panel" aria-labelledby="result-title">
        <header class="panel-header">
          <h2 id="result-title">检测结果</h2>
          <span class="result-status" :data-status="job?.status" role="status">{{ statusLabel }}</span>
        </header>
        <div class="result-content">
          <div class="score-block">
            <p class="metric-label">视频级判假分数</p>
            <p class="video-score">{{ score(result?.score) }}</p>
            <div class="score-scale" aria-hidden="true">
              <div class="score-track">
                <span class="score-fill" :style="{ width: `${(result?.score ?? 0) * 100}%` }"></span>
              </div>
              <div class="scale-labels"><span>0</span><span>0.5</span><span>1</span></div>
            </div>
            <p class="score-note">{{ scoreNote }}</p>
          </div>

          <dl class="result-metrics">
            <div><dt>采样帧</dt><dd>{{ result?.sampled_frames ?? '—' }}</dd></div>
            <div><dt>有效人脸帧</dt><dd>{{ result?.valid_frames ?? '—' }}</dd></div>
            <div><dt>模型权重</dt><dd><code>{{ job?.checkpoint ?? meta?.checkpoint ?? 'FFc23.tar' }}</code></dd></div>
          </dl>

          <div class="result-actions">
            <div v-if="busy" class="job-progress">
              <div role="status"><span>{{ progress.label }}</span><span>{{ progress.count }}</span></div>
              <progress :value="progress.value" :max="progress.max" aria-label="检测进度"></progress>
            </div>
            <p v-if="jobError || serviceError" class="error" role="alert">{{ jobError || serviceError }}</p>
            <p v-else-if="meta && !meta.ready" class="error" role="status">请运行 <code>bash scripts/setup-macos.sh</code> 安装模型权重。</p>
            <div v-if="pollError" class="error" role="alert">
              {{ pollError }}
              <button class="text-button" type="button" @click="poll(job.id)">重试查询</button>
            </div>
            <button
              v-if="!job || canSubmit || busy"
              class="button primary-button"
              type="button"
              :disabled="!meta?.ready || !canSubmit || busy"
              @click="startJob"
            >{{ busy ? '正在处理…' : job ? '重新检测' : '开始检测' }}</button>
            <a v-if="result" class="text-button download-link" :href="`/api/jobs/${job.id}`" download="blendtrace-result.json">下载结果 JSON</a>
          </div>
        </div>
      </section>
    </div>

    <FrameTimeline :result="result" :selected="selectedFrame" @select="selectFrame" />
  </section>
</template>
