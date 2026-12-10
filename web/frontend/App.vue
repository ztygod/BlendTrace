<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { request } from './api.js';
import BenchmarkView from './BenchmarkView.vue';
import DetectionView from './DetectionView.vue';

const labels = { detect: '视频检测', benchmark: '实验结果' };
const currentView = () => location.hash === '#benchmark' ? 'benchmark' : 'detect';
const view = ref(currentView());
const meta = ref(null);
const serviceError = ref('');

const serviceStatus = computed(() => {
  if (serviceError.value) return '服务未连接';
  if (!meta.value) return '正在连接';
  return meta.value.ready ? '模型就绪' : '权重未安装';
});

async function loadMeta() {
  serviceError.value = '';
  try {
    meta.value = await request('/api/meta');
  } catch (error) {
    serviceError.value = error.message;
  }
}

function navigate() {
  view.value = currentView();
}

watch(view, page => { document.title = `BlendTrace · ${labels[page]}`; }, { immediate: true });

onMounted(() => {
  window.addEventListener('hashchange', navigate);
  void loadMeta();
});
onBeforeUnmount(() => window.removeEventListener('hashchange', navigate));
</script>

<template>
  <header class="site-header">
    <div class="shell header-content">
      <a class="wordmark" href="#detect" aria-label="BlendTrace 首页">
        <span class="brand-mark" aria-hidden="true"></span>
        BlendTrace
      </a>
      <nav aria-label="主导航">
        <a
          v-for="(label, key) in labels"
          :key="key"
          :href="`#${key}`"
          :aria-current="view === key ? 'page' : undefined"
        >{{ label }}</a>
      </nav>
      <div class="service">
        <span class="service-status" :class="{ ready: meta?.ready }" role="status">{{ serviceStatus }}</span>
        <button v-if="serviceError" class="text-button" type="button" @click="loadMeta">重连</button>
      </div>
    </div>
  </header>

  <main class="shell page">
    <DetectionView v-show="view === 'detect'" :meta="meta" :service-error="serviceError" />
    <BenchmarkView v-show="view === 'benchmark'" :active="view === 'benchmark'" />
  </main>
</template>
