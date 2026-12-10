export function score(value) {
  return Number.isFinite(value) ? value.toFixed(4) : '—';
}

export function frameTime(frame) {
  if (!Number.isFinite(frame.time_seconds)) return `第 ${frame.frame + 1} 帧`;

  const total = Math.round(frame.time_seconds * 1000);
  const minutes = String(Math.floor(total / 60000)).padStart(2, '0');
  const seconds = String(Math.floor(total / 1000) % 60).padStart(2, '0');
  const milliseconds = String(total % 1000).padStart(3, '0');
  return `${minutes}:${seconds}.${milliseconds}`;
}
