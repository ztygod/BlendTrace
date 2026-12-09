export async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `本地服务请求失败（${response.status}）。`);
  return data;
}

export function upload(file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/jobs?${new URLSearchParams({ filename: file.name })}`);
    xhr.responseType = "json";
    xhr.upload.addEventListener("progress", event => {
      if (event.lengthComputable) onProgress(Math.round(100 * event.loaded / event.total));
    });
    xhr.addEventListener("load", () => {
      if (xhr.status === 202) resolve(xhr.response);
      else reject(new Error(xhr.response?.error || `视频上传失败（${xhr.status}）。`));
    });
    xhr.addEventListener("error", () => reject(new Error("连接本地服务失败，请重试。")));
    xhr.send(file);
  });
}
