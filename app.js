// ClearCut — on-device background removal.
// Segmentation runs fully in-browser (ISNet via ONNX/WASM through @imgly/background-removal).
// We request the raw MASK from the model, then do all compositing locally so the
// user gets editor-grade control: feather, erode/dilate, background replacement.

import { removeBackground } from 'https://cdn.jsdelivr.net/npm/@imgly/background-removal@1.7.0/+esm';

// Model + WASM assets come from img.ly's official asset CDN (the npm data
// package is too large for jsdelivr to serve).
const IMGLY_VERSION = '1.7.0';
const PUBLIC_PATH = `https://staticimgly.com/@imgly/background-removal-data/${IMGLY_VERSION}/dist/`;

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);
const dropView = $('dropView');
const workspace = $('workspace');
const dropzone = $('dropzone');
const fileInput = $('fileInput');
const bgFileInput = $('bgFileInput');
const originalCanvas = $('originalCanvas');
const resultCanvas = $('resultCanvas');
const resultClip = $('resultClip');
const compareHandle = $('compareHandle');
const progressOverlay = $('progressOverlay');
const progressLabel = $('progressLabel');
const progressBar = $('progressBar');
const thumbRail = $('thumbRail');
const addMoreBtn = $('addMoreBtn');
const imgMeta = $('imgMeta');
const toastEl = $('toast');

// ---------- State ----------
let jobs = [];            // { id, name, bitmap, w, h, mask:Uint8ClampedArray|null, status, settings, thumbEl, error }
let selectedId = null;
let queue = Promise.resolve();
let model = 'isnet_fp16';
let jobSeq = 0;

const defaultSettings = () => ({ bg: 'transparent', feather: 0, shift: 0, bgImage: null });

const GRADIENTS = {
  'grad:sunset': ['#f97316', '#db2777'],
  'grad:ocean': ['#0ea5e9', '#6366f1'],
  'grad:mint': ['#34d399', '#0d9488'],
};

// ---------- Helpers ----------
function toast(msg, isError = false, ms = 2600) {
  toastEl.textContent = msg;
  toastEl.classList.toggle('error', isError);
  toastEl.classList.remove('hidden');
  clearTimeout(toastEl._t);
  toastEl._t = setTimeout(() => toastEl.classList.add('hidden'), ms);
}

function selectedJob() {
  return jobs.find((j) => j.id === selectedId) ?? null;
}

function fmtBytes(n) {
  if (n > 1e6) return (n / 1e6).toFixed(1) + ' MB';
  if (n > 1e3) return (n / 1e3).toFixed(0) + ' KB';
  return n + ' B';
}

// ---------- Ingest ----------
async function addFiles(fileList) {
  const files = [...fileList].filter((f) => /^image\/(png|jpe?g|webp)$/.test(f.type));
  if (!files.length) {
    toast('No supported images found (PNG, JPEG, WebP)', true);
    return;
  }
  for (const f of files) await addBlob(f, f.name);
}

async function addBlob(blob, name = 'pasted-image.png') {
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    toast(`Couldn't decode ${name}`, true);
    return;
  }
  const job = {
    id: ++jobSeq,
    name: name.replace(/\.[^.]+$/, ''),
    blob,
    bitmap,
    w: bitmap.width,
    h: bitmap.height,
    mask: null,
    status: 'queued',
    settings: defaultSettings(),
    error: null,
  };
  jobs.push(job);
  addThumb(job);
  showWorkspace();
  selectJob(job.id);
  queue = queue.then(() => processJob(job)).catch(() => {});
}

function addThumb(job) {
  const btn = document.createElement('button');
  btn.className = 'thumb pending';
  btn.title = job.name;
  const url = URL.createObjectURL(job.blob);
  btn.style.backgroundImage = `url(${url})`;
  btn.addEventListener('click', () => selectJob(job.id));
  const x = document.createElement('span');
  x.className = 'thumb-x';
  x.textContent = '✕';
  x.addEventListener('click', (e) => {
    e.stopPropagation();
    removeJob(job.id);
  });
  btn.appendChild(x);
  thumbRail.insertBefore(btn, addMoreBtn);
  job.thumbEl = btn;
}

function removeJob(id) {
  const i = jobs.findIndex((j) => j.id === id);
  if (i === -1) return;
  jobs[i].thumbEl?.remove();
  jobs.splice(i, 1);
  if (selectedId === id) {
    if (jobs.length) selectJob(jobs[Math.max(0, i - 1)].id);
    else {
      selectedId = null;
      workspace.classList.add('hidden');
      dropView.classList.remove('hidden');
    }
  }
  updateBatchUI();
}

function showWorkspace() {
  dropView.classList.add('hidden');
  workspace.classList.remove('hidden');
  updateBatchUI();
}

function updateBatchUI() {
  $('dlAll').classList.toggle('hidden', jobs.length < 2);
}

// ---------- Processing ----------
async function processJob(job) {
  if (!jobs.includes(job)) return; // removed while queued
  job.status = 'processing';
  if (job.id === selectedId) showProgress(true, 'Preparing…', 0);

  try {
    const maskBlob = await removeBackground(job.blob, {
      publicPath: PUBLIC_PATH,
      model,
      output: { format: 'image/png', quality: 1, type: 'mask' },
      progress: (key, current, total) => {
        if (job.id !== selectedId) return;
        if (key.startsWith('fetch')) {
          const pct = total ? Math.round((current / total) * 100) : 0;
          showProgress(true, `Downloading AI model (one-time) — ${fmtBytes(current)} / ${fmtBytes(total)}`, pct);
        } else {
          showProgress(true, 'Removing background…', total ? Math.round((current / total) * 100) : 50);
        }
      },
    });
    job.mask = await extractMask(maskBlob, job.w, job.h);
    job.status = 'done';
    job.thumbEl?.classList.remove('pending');
    if (job.id === selectedId) {
      showProgress(false);
      renderJob(job);
    }
  } catch (err) {
    console.error('ClearCut processing failed:', err);
    job.status = 'error';
    job.error = String(err?.message ?? err);
    if (job.id === selectedId) {
      showProgress(true, `Processing failed: ${job.error}`, 0);
      setTimeout(() => showProgress(false), 4000);
    }
    toast(`Failed to process ${job.name}`, true);
  }
}

// Draw the model's mask PNG at the original resolution and pull out a single
// channel. The mask may encode coverage in alpha or in luminance depending on
// the backend, so detect which channel actually varies.
async function extractMask(maskBlob, w, h) {
  const bmp = await createImageBitmap(maskBlob);
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  const data = ctx.getImageData(0, 0, w, h).data;
  const n = w * h;
  const out = new Uint8ClampedArray(n);

  let aMin = 255, aMax = 0;
  const stride = Math.max(1, Math.floor(n / 5000)) * 4;
  for (let i = 3; i < data.length; i += stride) {
    const a = data[i];
    if (a < aMin) aMin = a;
    if (a > aMax) aMax = a;
  }
  const useAlpha = aMax - aMin > 8; // alpha channel carries the mask
  for (let i = 0; i < n; i++) {
    out[i] = useAlpha ? data[i * 4 + 3] : data[i * 4];
  }
  return out;
}

function showProgress(visible, label = '', pct = 0) {
  progressOverlay.classList.toggle('hidden', !visible);
  if (visible) {
    progressLabel.textContent = label;
    progressBar.style.width = pct + '%';
  }
}

// ---------- Mask post-processing ----------
function boxBlurChannel(src, w, h, radius) {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  const win = radius * 2 + 1;
  // horizontal
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let x = -radius; x <= radius; x++) sum += src[row + Math.min(w - 1, Math.max(0, x))];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = sum / win;
      const add = src[row + Math.min(w - 1, x + radius + 1)];
      const sub = src[row + Math.max(0, x - radius)];
      sum += add - sub;
    }
  }
  // vertical
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let y = -radius; y <= radius; y++) sum += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = sum / win;
      const add = tmp[Math.min(h - 1, y + radius + 1) * w + x];
      const sub = tmp[Math.max(0, y - radius) * w + x];
      sum += add - sub;
    }
  }
  return out;
}

function processMask(job) {
  const { w, h, settings } = job;
  const n = w * h;
  let m = job.mask;

  let f = null;
  if (settings.feather > 0) {
    f = boxBlurChannel(m, w, h, Math.ceil(settings.feather / 2));
    f = boxBlurChannel(f, w, h, Math.ceil(settings.feather / 2));
  }

  // Levels LUT: shift < 0 erodes (cuts into soft edge), > 0 dilates.
  const s = settings.shift / 50; // -1..1
  const lo = s < 0 ? -s * 0.6 : 0;
  const hi = s > 0 ? 1 - s * 0.6 : 1;
  const lut = new Uint8ClampedArray(256);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255 - lo) / (hi - lo);
    lut[i] = Math.max(0, Math.min(1, x)) * 255;
  }

  const out = new Uint8ClampedArray(n);
  if (f) {
    for (let i = 0; i < n; i++) out[i] = lut[Math.round(f[i])];
  } else {
    for (let i = 0; i < n; i++) out[i] = lut[m[i]];
  }
  return out;
}

// ---------- Compositing ----------
const work = document.createElement('canvas');
const maskC = document.createElement('canvas');

function drawBackground(ctx, job) {
  const { w, h, settings } = job;
  const bg = settings.bg;
  if (bg === 'transparent') return;

  if (bg === 'blur') {
    ctx.save();
    ctx.filter = `blur(${Math.max(12, Math.round(Math.max(w, h) / 60))}px)`;
    const s = 1.12; // overscan so blur doesn't vignette the edges
    ctx.drawImage(job.bitmap, (w - w * s) / 2, (h - h * s) / 2, w * s, h * s);
    ctx.restore();
    ctx.fillStyle = 'rgba(0,0,0,0.08)';
    ctx.fillRect(0, 0, w, h);
    return;
  }

  if (bg === 'image' && settings.bgImage) {
    const img = settings.bgImage;
    const scale = Math.max(w / img.width, h / img.height); // cover
    const dw = img.width * scale, dh = img.height * scale;
    ctx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
    return;
  }

  if (GRADIENTS[bg]) {
    const g = ctx.createLinearGradient(0, 0, w, h);
    g.addColorStop(0, GRADIENTS[bg][0]);
    g.addColorStop(1, GRADIENTS[bg][1]);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    return;
  }

  ctx.fillStyle = bg; // hex color
  ctx.fillRect(0, 0, w, h);
}

let compositeScheduled = false;
function scheduleComposite() {
  if (compositeScheduled) return;
  compositeScheduled = true;
  setTimeout(() => {
    compositeScheduled = false;
    const job = selectedJob();
    if (job?.mask) composite(job);
  }, 16);
}

function composite(job) {
  const { w, h } = job;
  const m = processMask(job);

  maskC.width = w; maskC.height = h;
  const mctx = maskC.getContext('2d');
  const imgData = mctx.createImageData(w, h);
  const d = imgData.data;
  for (let i = 0; i < m.length; i++) {
    const o = i * 4;
    d[o] = d[o + 1] = d[o + 2] = 255;
    d[o + 3] = m[i];
  }
  mctx.putImageData(imgData, 0, 0);

  work.width = w; work.height = h;
  const wctx = work.getContext('2d');
  wctx.drawImage(job.bitmap, 0, 0);
  wctx.globalCompositeOperation = 'destination-in';
  wctx.drawImage(maskC, 0, 0);
  wctx.globalCompositeOperation = 'source-over';

  resultCanvas.width = w; resultCanvas.height = h;
  const rctx = resultCanvas.getContext('2d');
  rctx.clearRect(0, 0, w, h);
  drawBackground(rctx, job);
  rctx.drawImage(work, 0, 0);
}

// ---------- Selection / rendering ----------
function selectJob(id) {
  selectedId = id;
  const job = selectedJob();
  if (!job) return;
  jobs.forEach((j) => j.thumbEl?.classList.toggle('selected', j.id === id));

  originalCanvas.width = job.w;
  originalCanvas.height = job.h;
  originalCanvas.getContext('2d').drawImage(job.bitmap, 0, 0);
  // Show the original while processing; once done it only shows in compare mode.
  originalCanvas.style.visibility = job.status === 'done' && !comparing ? 'hidden' : 'visible';
  imgMeta.textContent = `${job.name} · ${job.w}×${job.h}`;

  syncControls(job);

  if (job.status === 'done') {
    showProgress(false);
    renderJob(job);
  } else if (job.status === 'error') {
    showProgress(true, `Processing failed: ${job.error}`, 0);
  } else {
    resultCanvas.width = job.w;
    resultCanvas.height = job.h;
    resultCanvas.getContext('2d').clearRect(0, 0, job.w, job.h);
    showProgress(true, job.status === 'processing' ? 'Removing background…' : 'Waiting in queue…', 0);
  }
}

function renderJob(job) {
  composite(job);
  originalCanvas.style.visibility = comparing ? 'visible' : 'hidden';
}

function syncControls(job) {
  const s = job.settings;
  $('featherSlider').value = s.feather;
  $('featherVal').textContent = s.feather;
  $('shiftSlider').value = s.shift;
  $('shiftVal').textContent = s.shift;
  document.querySelectorAll('.bg-swatch').forEach((el) => {
    el.classList.toggle('selected', el.dataset.bg === s.bg || (el.classList.contains('picker-swatch') && s.bg === $('bgColorPicker').value));
  });
}

// ---------- Compare slider ----------
let comparing = false;
let comparePos = 50;

function setCompare(on) {
  comparing = on;
  $('compareBtn').classList.toggle('active', on);
  compareHandle.classList.toggle('hidden', !on);
  // The original only shows in compare mode — otherwise it would bleed
  // through the transparent parts of the result.
  originalCanvas.style.visibility = on ? 'visible' : 'hidden';
  applyComparePos();
}

function applyComparePos() {
  if (comparing) {
    resultClip.style.clipPath = `inset(0 0 0 ${comparePos}%)`;
    compareHandle.style.left = comparePos + '%';
  } else {
    resultClip.style.clipPath = 'none';
  }
}

$('compareBtn').addEventListener('click', () => setCompare(!comparing));

const stage = $('stage');
let draggingCompare = false;
compareHandle.addEventListener('pointerdown', (e) => {
  draggingCompare = true;
  compareHandle.setPointerCapture(e.pointerId);
});
compareHandle.addEventListener('pointermove', (e) => {
  if (!draggingCompare) return;
  const r = stage.getBoundingClientRect();
  comparePos = Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100));
  applyComparePos();
});
compareHandle.addEventListener('pointerup', () => (draggingCompare = false));

// ---------- Controls ----------
$('featherSlider').addEventListener('input', (e) => {
  const job = selectedJob();
  if (!job) return;
  job.settings.feather = +e.target.value;
  $('featherVal').textContent = e.target.value;
  scheduleComposite();
});

$('shiftSlider').addEventListener('input', (e) => {
  const job = selectedJob();
  if (!job) return;
  job.settings.shift = +e.target.value;
  $('shiftVal').textContent = e.target.value;
  scheduleComposite();
});

$('bgGrid').addEventListener('click', (e) => {
  const swatch = e.target.closest('.bg-swatch');
  if (!swatch || swatch.classList.contains('picker-swatch')) return;
  const job = selectedJob();
  if (!job) return;
  const bg = swatch.dataset.bg;
  if (bg === 'image') {
    bgFileInput.click();
    return;
  }
  job.settings.bg = bg;
  syncControls(job);
  scheduleComposite();
});

$('bgColorPicker').addEventListener('input', (e) => {
  const job = selectedJob();
  if (!job) return;
  job.settings.bg = e.target.value;
  syncControls(job);
  scheduleComposite();
});

bgFileInput.addEventListener('change', async () => {
  const f = bgFileInput.files?.[0];
  bgFileInput.value = '';
  const job = selectedJob();
  if (!f || !job) return;
  try {
    job.settings.bgImage = await createImageBitmap(f);
    job.settings.bg = 'image';
    syncControls(job);
    scheduleComposite();
  } catch {
    toast("Couldn't load background image", true);
  }
});

$('modelSelect').addEventListener('change', (e) => {
  model = e.target.value;
  const job = selectedJob();
  if (job && job.status === 'done') {
    job.status = 'queued';
    job.mask = null;
    job.thumbEl?.classList.add('pending');
    selectJob(job.id);
    queue = queue.then(() => processJob(job)).catch(() => {});
    toast('Model changed — reprocessing current image');
  }
});

// ---------- Export ----------
function exportName(job, ext) {
  return `${job.name}-clearcut.${ext}`;
}

async function exportBlob(job, type, quality) {
  // JPEG has no alpha — flatten transparent backgrounds onto white.
  let source = resultCanvas;
  if (type === 'image/jpeg' && job.settings.bg === 'transparent') {
    const c = document.createElement('canvas');
    c.width = job.w; c.height = job.h;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, job.w, job.h);
    ctx.drawImage(resultCanvas, 0, 0);
    source = c;
  }
  return new Promise((res) => source.toBlob(res, type, quality));
}

function downloadBlob(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

async function download(type, ext, quality) {
  const job = selectedJob();
  if (!job || job.status !== 'done') return toast('Image is still processing', true);
  const blob = await exportBlob(job, type, quality);
  downloadBlob(blob, exportName(job, ext));
}

$('dlPng').addEventListener('click', () => download('image/png', 'png'));
$('dlWebp').addEventListener('click', () => download('image/webp', 'webp', 0.95));
$('dlJpg').addEventListener('click', () => download('image/jpeg', 'jpg', 0.92));

$('copyBtn').addEventListener('click', async () => {
  const job = selectedJob();
  if (!job || job.status !== 'done') return toast('Image is still processing', true);
  try {
    const blob = await exportBlob(job, 'image/png');
    await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
    toast('Copied to clipboard ✓');
  } catch (err) {
    toast('Clipboard copy not available in this browser', true);
  }
});

$('dlAll').addEventListener('click', async () => {
  const current = selectedId;
  for (const job of jobs) {
    if (job.status !== 'done') continue;
    selectJob(job.id); // re-composite with the job's own settings
    composite(job);
    const blob = await exportBlob(job, 'image/png');
    downloadBlob(blob, exportName(job, 'png'));
    await new Promise((r) => setTimeout(r, 300)); // let the browser breathe between downloads
  }
  if (current) selectJob(current);
});

// ---------- Input wiring ----------
dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') fileInput.click();
});
$('browseBtn').addEventListener('click', (e) => {
  e.stopPropagation();
  fileInput.click();
});
addMoreBtn.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  addFiles(fileInput.files);
  fileInput.value = '';
});

for (const evt of ['dragover', 'dragenter']) {
  window.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
}
window.addEventListener('dragleave', (e) => {
  if (!e.relatedTarget) dropzone.classList.remove('dragover');
});
window.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer?.files?.length) addFiles(e.dataTransfer.files);
});

window.addEventListener('paste', (e) => {
  const items = [...(e.clipboardData?.items ?? [])].filter((i) => i.type.startsWith('image/'));
  if (!items.length) return;
  e.preventDefault();
  for (const item of items) {
    const f = item.getAsFile();
    if (f) addBlob(f, f.name || 'pasted-image.png');
  }
});

// ---------- Test hook (used by automated verification) ----------
window.__clearcut = {
  addBlob,
  get jobs() { return jobs; },
  get selected() { return selectedJob(); },
};
