<script setup>
import { computed } from 'vue';
import { frameTime, score } from './format.js';

const props = defineProps({
  result: Object,
  selected: Object,
});
defineEmits(['select']);

const frames = computed(() => props.result?.frames ?? []);
const first = computed(() => frames.value[0]);
const last = computed(() => frames.value.at(-1));
const hasHeatmaps = computed(() => frames.value.some(frame => frame.heatmap));

function barStyle(frame) {
  const span = last.value.frame - first.value.frame;
  return {
    '--position': span ? (frame.frame - first.value.frame) / span : 0.5,
    '--score': `${Math.min(Math.max(frame.score, 0), 1) * 100}%`,
  };
}

function frameLabel(frame) {
  return `${frameTime(frame)}，判假分数 ${score(frame.score)}${frame.heatmap ? '，有热图' : ''}`;
}
</script>

<template>
  <section class="panel timeline-panel" aria-labelledby="timeline-title">
    <header class="panel-header">
      <h2 id="timeline-title">逐帧分数</h2>
      <span v-if="hasHeatmaps" class="chart-legend"><i></i>有热图</span>
    </header>
    <div v-if="frames.length" class="timeline-content">
      <p v-if="selected" class="frame-details" aria-live="polite">
        <span>{{ frameTime(selected) }}</span>
        <span>判假分数 <strong>{{ score(selected.score) }}</strong></span>
      </p>
      <div class="chart">
        <div class="axis-values" aria-hidden="true"><span>1</span><span>0.5</span><span>0</span></div>
        <div class="chart-bounds">
          <div class="chart-midline" aria-hidden="true"></div>
          <div class="chart-bars" :style="{ '--slots': Math.max(result.sampled_frames ?? 1, frames.length) }" role="group" aria-label="按时间排列的帧级分数">
            <button
              v-for="frame in frames"
              :key="frame.frame"
              class="chart-bar"
              :class="{ 'has-heatmap': frame.heatmap }"
              :style="barStyle(frame)"
              :aria-pressed="selected?.frame === frame.frame"
              :aria-label="frameLabel(frame)"
              :title="frameLabel(frame)"
              type="button"
              @click="$emit('select', frame)"
            ><i></i></button>
          </div>
        </div>
        <div class="time-labels">
          <span>{{ frameTime(first) }}</span>
          <span v-if="first !== last">{{ frameTime(last) }}</span>
        </div>
      </div>
    </div>
    <p v-else class="timeline-empty">{{ result ? '没有可评分的人脸帧。' : '检测完成后可按帧查看分数。' }}</p>
  </section>
</template>
