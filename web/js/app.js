// Demo statis: ONNX Runtime Web (WebAssembly) menjalankan model + Grad-CAM di browser.
// Tidak ada server inferensi; gambar tidak pernah meninggalkan perangkat pengguna.
import {
  fundusCheck, limitSize, overlay, preprocessRgb, rgbaToRgb, rgbToRgba, toTensorData,
} from "./preprocess.js";

const $ = (id) => document.getElementById(id);
const ort = globalThis.ort;
let session = null;
let meta = null;
let busy = false;

function setStatus(text) { $("status").textContent = text; }

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;  // bisa ukuran terkompresi
  if (!res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    if (total) onProgress(Math.min(1, got / total));
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

// --- decode & canvas ---------------------------------------------------------------------------
function canvas2d(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return [c, c.getContext("2d", { willReadFrequently: true })];
}

async function toBitmap(blob) {
  try {
    // Tanpa konversi profil warna: sama seperti cv2.imdecode (yang mengabaikan ICC).
    return await createImageBitmap(blob, {
      colorSpaceConversion: "none", premultiplyAlpha: "none", imageOrientation: "from-image",
    });
  } catch {
    const url = URL.createObjectURL(blob);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      return img;
    } finally { URL.revokeObjectURL(url); }
  }
}

async function decodeRgb(blob) {
  const bmp = await toBitmap(blob);
  const w = bmp.width ?? bmp.naturalWidth, h = bmp.height ?? bmp.naturalHeight;
  const [, ctx] = canvas2d(w, h);
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, w, h);  // PNG transparan → latar hitam
  ctx.drawImage(bmp, 0, 0);
  if (bmp.close) bmp.close();
  return rgbaToRgb(ctx.getImageData(0, 0, w, h).data, w, h);
}

// Langkah harmonisasi JPEG: encoder JPEG browser (libjpeg-turbo di Chrome/Firefox) ≈ OpenCV.
async function jpegRoundtrip(img, quality) {
  const [c, ctx] = canvas2d(img.width, img.height);
  ctx.putImageData(new ImageData(rgbToRgba(img), img.width, img.height), 0, 0);
  const blob = await new Promise((ok, fail) =>
    c.toBlob((b) => (b ? ok(b) : fail(new Error("JPEG encode gagal"))), "image/jpeg", quality / 100));
  return decodeRgb(blob);
}

function draw(canvasId, img) {
  const c = $(canvasId);
  c.width = img.width; c.height = img.height;
  c.getContext("2d").putImageData(new ImageData(rgbToRgba(img), img.width, img.height), 0, 0);
}

// --- inferensi ---------------------------------------------------------------------------------
async function analyze(blob, name = "gambar") {
  if (!session || busy) return;
  busy = true;
  setStatus(`Memproses ${name}…`);
  await new Promise((r) => setTimeout(r, 20));      // beri kesempatan UI menggambar status
  try {
    const t0 = performance.now();
    const raw = limitSize(await decodeRgb(blob));
    const check = fundusCheck(raw);
    const pre = await preprocessRgb(raw, meta.preprocessing, jpegRoundtrip);
    const t1 = performance.now();
    const { size, mean, std } = meta.input;
    const input = new ort.Tensor("float32", toTensorData(pre, mean, std), [1, 3, size, size]);
    const out = await session.run({ [meta.input.name]: input });
    const t2 = performance.now();
    const prob = out.prob.data[0];
    draw("cv-input", pre);
    draw("cv-cam", overlay(pre, out.cam.data));
    render(prob, check, { pre: t1 - t0, model: t2 - t1, w: raw.width, h: raw.height });
    setStatus(`Selesai: ${name}`);
  } catch (err) {
    console.error(err);
    setStatus(`Gagal memproses gambar: ${err.message}`);
  } finally { busy = false; }
}

function render(prob, check, t) {
  const isCat = prob >= meta.threshold;
  const v = $("verdict");
  v.className = `verdict ${isCat ? "cataract" : "normal"}`;
  v.innerHTML = `Prediksi: <span>${isCat ? "KATARAK" : "NORMAL"}</span>
    <small>p(katarak) = ${prob.toFixed(3)}</small>`;
  $("bar-fill").style.width = `${(prob * 100).toFixed(1)}%`;
  $("uncertain").hidden = !(prob > 0.2 && prob < 0.8);
  const w = $("warnings");
  w.hidden = check.warnings.length === 0;
  w.innerHTML = check.warnings.length
    ? `⚠️ <b>Gambar mungkin bukan foto fundus yang sesuai, jadi hasil tidak dapat diandalkan:</b>
       <ul>${check.warnings.map((s) => `<li>${s}</li>`).join("")}</ul>`
    : "";
  $("timing").textContent = `Gambar ${t.w}×${t.h} px · preprocessing ${t.pre.toFixed(0)} ms · `
    + `model + Grad-CAM ${t.model.toFixed(0)} ms · semua di perangkat Anda`;
  $("empty").hidden = true;
  $("result").hidden = false;
}

function renderInfo(extra) {
  const rows = [
    ["Model", `${meta.arch} · <code>${meta.experiment}</code>`],
    ["Parameter", `${(meta.parameters / 1e6).toFixed(2)} juta`],
    ["File ONNX", `${(meta.onnx_bytes / 1e6).toFixed(1)} MB · SHA-256 <code>${meta.onnx_sha256.slice(0, 16)}…</code>`],
    ["Input", `${meta.input.size}×${meta.input.size} RGB, threshold ${meta.threshold}`],
    ["Paritas ekspor", `|Δprob| ≤ ${meta.parity.max_abs_prob_diff.toExponential(1)}, `
      + `|ΔCAM vs Grad-CAM| ≤ ${meta.parity.max_abs_cam_diff_vs_gradcam.toExponential(1)}`],
    ["Runtime", extra],
    ["Hasil test terkunci", "140/140 benar (sens. & spec. 100%; CI 95% exact akurasi ≥ 97,4%)"],
  ];
  $("model-info").innerHTML = rows.map(([k, val]) => `<tr><td>${k}</td><td>${val}</td></tr>`).join("");
}

async function init() {
  const drop = $("drop");
  drop.classList.add("disabled");
  document.querySelectorAll("[data-example]").forEach((b) => { b.disabled = true; });
  try {
    if (!ort) throw new Error("ONNX Runtime Web tidak termuat (vendor/ort/ort.wasm.min.js)");
    meta = await (await fetch("model/model.json")).json();
    ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
    // GitHub Pages tidak bisa mengirim header COOP/COEP → tanpa SharedArrayBuffer, 1 thread.
    const threads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    ort.env.wasm.numThreads = threads;
    $("load").hidden = false;
    setStatus("Mengunduh model (±16 MB, sekali saja; berikutnya dari cache browser)…");
    const bytes = await fetchWithProgress("model/model.onnx", (p) => {
      $("load-bar").style.width = `${(p * 100).toFixed(0)}%`;
    });
    setStatus("Menyiapkan runtime WebAssembly…");
    const t0 = performance.now();
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"], graphOptimizationLevel: "all",
    });
    const loadMs = performance.now() - t0;
    $("load").hidden = true;
    $("runtime-badge").textContent = "✅ Model siap (WebAssembly)";
    renderInfo(`ONNX Runtime Web ${ort.env.versions?.web ?? ""} · WebAssembly · ${threads} thread · `
      + `inisialisasi ${loadMs.toFixed(0)} ms`);
    setStatus("Model siap. Pilih atau tempel foto fundus.");
    drop.classList.remove("disabled");
    document.querySelectorAll("[data-example]").forEach((b) => { b.disabled = false; });
  } catch (err) {
    console.error(err);
    $("runtime-badge").textContent = "❌ Model gagal dimuat";
    setStatus(`Model gagal dimuat: ${err.message}`);
  }
}

// --- event ---------------------------------------------------------------------------------------
$("file").addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) analyze(f, f.name);
  e.target.value = "";
});
const drop = $("drop");
drop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); }
});
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => {
  e.preventDefault(); drop.classList.add("over");
}));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => {
  e.preventDefault(); drop.classList.remove("over");
}));
drop.addEventListener("drop", (e) => {
  const f = e.dataTransfer?.files?.[0];
  if (f) analyze(f, f.name);
});
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items ?? [])].find((i) => i.type.startsWith("image/"));
  if (item) analyze(item.getAsFile(), "gambar dari clipboard");
});
document.querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", async () => {
  const res = await fetch(b.dataset.example);
  analyze(await res.blob(), b.textContent.trim());
}));

init();
