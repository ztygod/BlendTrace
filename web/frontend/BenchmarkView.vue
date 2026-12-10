<script setup>
import { ref, watch } from 'vue';
import { request } from './api.js';

const props = defineProps({ active: Boolean });
const methods = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures'];
const statusLabels = {
  complete: '已读取完整评测结果。',
  partial: '评测尚未完成，完整结果将显示 AUC 和 AP。',
  incomplete: '部分视频解码失败，完整指标待复核。',
  pending: '本机暂无评测结果。',
  unverified: '本机结果的权重或评测设置与此基线不符。',
};

const benchmark = ref(null);
const loading = ref(false);
const error = ref('');

function percent(value) {
  return Number.isFinite(value) ? `${(100 * value).toFixed(2)}%` : '—';
}

async function loadBenchmark() {
  if (loading.value) return;
  loading.value = true;
  error.value = '';
  try {
    benchmark.value = await request('/api/benchmark');
  } catch (failure) {
    error.value = failure.message;
  } finally {
    loading.value = false;
  }
}

watch(() => props.active, active => {
  if (active) void loadBenchmark();
}, { immediate: true });
</script>

<template>
  <section aria-labelledby="benchmark-title">
    <header class="page-heading benchmark-heading">
      <div>
        <h1 id="benchmark-title">FF++ 基线评测</h1>
        <p>官方测试集 · c23 压缩 · FFc23 权重 · 每段采样 32 帧</p>
      </div>
      <button class="button outline-button" type="button" :disabled="loading" @click="loadBenchmark">
        {{ loading ? '读取中…' : '刷新结果' }}
      </button>
    </header>

    <dl class="panel benchmark-summary" aria-label="评测概况">
      <div><dt>视频级 ROC-AUC</dt><dd>{{ percent(benchmark?.auc) }}</dd></div>
      <div><dt>平均精度 AP</dt><dd>{{ percent(benchmark?.ap) }}</dd></div>
      <div><dt>已评分视频</dt><dd>{{ benchmark?.scored ?? '—' }} <small v-if="benchmark">/ {{ benchmark.expected }}</small></dd></div>
    </dl>

    <section class="panel benchmark-panel" aria-labelledby="methods-title">
      <header class="panel-header">
        <h2 id="methods-title">各伪造方法</h2>
        <p class="benchmark-status" role="status">{{ error || (loading ? '正在读取本地评测结果。' : statusLabels[benchmark?.status]) }}</p>
      </header>
      <div class="table-wrap" role="region" aria-label="各伪造方法的评测结果" tabindex="0">
        <table>
          <thead><tr><th scope="col">伪造方法</th><th scope="col">真实视频</th><th scope="col">伪造视频</th><th scope="col">ROC-AUC</th><th scope="col">AP</th></tr></thead>
          <tbody>
            <tr v-for="method in methods" :key="method">
              <th scope="row">{{ method }}</th>
              <td>{{ benchmark?.by_method?.[method]?.real ?? '—' }}</td>
              <td>{{ benchmark?.by_method?.[method]?.fake ?? '—' }}</td>
              <td>{{ percent(benchmark?.by_method?.[method]?.auc) }}</td>
              <td>{{ percent(benchmark?.by_method?.[method]?.ap) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </section>
</template>
