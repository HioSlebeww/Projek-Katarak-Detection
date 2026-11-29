// Preprocessing CNN di browser — port 1:1 dari Python (katarak.deep.data.preprocess_rgb):
//   [crop ROI] → [masker lingkaran] → [harmonisasi: resize INTER_AREA/CUBIC → JPEG q75] → tensor
// Fungsi murni pada gambar RGB {width, height, data: Uint8Array (w*h*3)} agar bisa diuji di Node
// (tests/test_web.py membandingkan hasilnya dengan OpenCV). Satu-satunya langkah yang bergantung
// pada browser (re-encode JPEG lewat <canvas>) diinjeksikan sebagai fungsi `jpegRoundtrip`.

export const MAX_SIDE = 4096; // sama dengan batas API (serving/api.py)

export function rgbaToRgb(rgba, width, height) {
  const data = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < width * height; i++, j += 3) {
    data[j] = rgba[i * 4]; data[j + 1] = rgba[i * 4 + 1]; data[j + 2] = rgba[i * 4 + 2];
  }
  return { width, height, data };
}

export function rgbToRgba(img) {
  const out = new Uint8ClampedArray(img.width * img.height * 4);
  for (let i = 0, j = 0; i < img.width * img.height; i++, j += 3) {
    out[i * 4] = img.data[j]; out[i * 4 + 1] = img.data[j + 1]; out[i * 4 + 2] = img.data[j + 2];
    out[i * 4 + 3] = 255;
  }
  return out;
}

// cv2.COLOR_BGR2GRAY untuk uint8: fixed-point 14 bit (koefisien BT.601).
const gray = (r, g, b) => (r * 4899 + g * 9617 + b * 1868 + 8192) >> 14;

function bbox(img, keep) {
  const { width: w, height: h, data } = img;
  let x0 = w, x1 = -1, y0 = h, y1 = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const k = (y * w + x) * 3;
      if (keep(data[k], data[k + 1], data[k + 2])) {
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
  }
  return x1 < 0 ? null : { x0, y0, x1, y1 };
}

export function crop(img, { x0, y0, x1, y1 }) {
  const w = x1 - x0 + 1, h = y1 - y0 + 1;
  const data = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const src = ((y0 + y) * img.width + x0) * 3;
    data.set(img.data.subarray(src, src + w * 3), y * w * 3);
  }
  return { width: w, height: h, data };
}

// preprocessing.crop_fundus: bounding box piksel dengan gray > threshold.
export function cropFundus(img, threshold = 10) {
  const box = bbox(img, (r, g, b) => gray(r, g, b) > threshold);
  return box ? crop(img, box) : img;
}

// preprocessing.apply_circle_mask: hitamkan piksel di luar radius ratio × max(h,w)/2.
export function circleMask(img, ratio) {
  const { width: w, height: h } = img;
  const data = img.data.slice();
  const r2 = (ratio * Math.max(h, w) / 2) ** 2, cy = (h - 1) / 2, cx = (w - 1) / 2;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if ((y - cy) ** 2 + (x - cx) ** 2 > r2) data.fill(0, (y * w + x) * 3, (y * w + x) * 3 + 3);
    }
  }
  return { width: w, height: h, data };
}

// Tabel bobot cv2 INTER_AREA (computeResizeAreaTab) untuk satu sumbu.
function areaTab(ssize, dsize) {
  const scale = ssize / dsize, tab = [];
  for (let dx = 0; dx < dsize; dx++) {
    const fsx1 = dx * scale, fsx2 = fsx1 + scale;
    const cell = Math.min(scale, ssize - fsx1);
    let sx2 = Math.min(Math.floor(fsx2), ssize - 1);
    const sx1 = Math.min(Math.ceil(fsx1), sx2);
    const items = [];
    if (sx1 - fsx1 > 1e-3) items.push([sx1 - 1, (sx1 - fsx1) / cell]);
    for (let sx = sx1; sx < sx2; sx++) items.push([sx, 1 / cell]);
    if (fsx2 - sx2 > 1e-3) items.push([sx2, Math.min(Math.min(fsx2 - sx2, 1), cell) / cell]);
    tab.push(items);
  }
  return tab;
}

const sat = (v) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));

function separable(img, dw, dh, tabX, tabY) {
  const { width: w, height: h, data } = img;
  const tmp = new Float64Array(dw * h * 3);           // pass horizontal
  for (let y = 0; y < h; y++) {
    for (let dx = 0; dx < dw; dx++) {
      let r = 0, g = 0, b = 0;
      for (const [sx, wt] of tabX[dx]) {
        const k = (y * w + sx) * 3;
        r += wt * data[k]; g += wt * data[k + 1]; b += wt * data[k + 2];
      }
      const o = (y * dw + dx) * 3;
      tmp[o] = r; tmp[o + 1] = g; tmp[o + 2] = b;
    }
  }
  const out = new Uint8Array(dw * dh * 3);            // pass vertikal
  for (let dy = 0; dy < dh; dy++) {
    for (let dx = 0; dx < dw; dx++) {
      let r = 0, g = 0, b = 0;
      for (const [sy, wt] of tabY[dy]) {
        const k = (sy * dw + dx) * 3;
        r += wt * tmp[k]; g += wt * tmp[k + 1]; b += wt * tmp[k + 2];
      }
      const o = (dy * dw + dx) * 3;
      out[o] = sat(r); out[o + 1] = sat(g); out[o + 2] = sat(b);
    }
  }
  return { width: dw, height: dh, data: out };
}

// Interpolasi konvolusi (bilinear/bikubik) gaya OpenCV: pusat piksel, tepi direplikasi.
function kernelTab(ssize, dsize, taps, kernel) {
  const scale = ssize / dsize, tab = [];
  for (let d = 0; d < dsize; d++) {
    const f = (d + 0.5) * scale - 0.5, s = Math.floor(f), t = f - s;
    const items = [];
    for (let k = 0; k < taps; k++) {
      const off = k - (taps / 2 - 1);
      items.push([Math.min(Math.max(s + off, 0), ssize - 1), kernel(off - t)]);
    }
    tab.push(items);
  }
  return tab;
}

const cubic = (x, a = -0.75) => {
  x = Math.abs(x);
  if (x <= 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
  return 0;
};
const linear = (x) => Math.max(0, 1 - Math.abs(x));

export function resize(img, dw, dh, method) {
  if (img.width === dw && img.height === dh) return img;
  if (method === "area") return separable(img, dw, dh, areaTab(img.width, dw), areaTab(img.height, dh));
  const [taps, k] = method === "cubic" ? [4, cubic] : [2, linear];
  return separable(img, dw, dh, kernelTab(img.width, dw, taps, k), kernelTab(img.height, dh, taps, k));
}

// Gambar sangat besar diperkecil dulu (sama seperti API) agar memori & waktu terkendali.
export function limitSize(img, maxSide = MAX_SIDE) {
  const m = Math.max(img.width, img.height);
  if (m <= maxSide) return img;
  const s = maxSide / m;
  return resize(img, Math.max(1, Math.round(img.width * s)), Math.max(1, Math.round(img.height * s)), "area");
}

/**
 * Pipeline lengkap → RGB uint8 size×size. `pre` = metadata model.json["preprocessing"].
 * `jpegRoundtrip(img, quality)` → Promise<img>; null = lewati (hanya untuk pengujian).
 */
export async function preprocessRgb(img, pre, jpegRoundtrip = null) {
  if (pre.crop_fundus) img = cropFundus(img);
  if (pre.circle_mask) img = circleMask(img, pre.circle_mask);
  if (pre.harmonize_size) {
    const s = pre.harmonize_size;
    img = resize(img, s, s, Math.min(img.width, img.height) >= s ? "area" : "cubic");
  }
  if (pre.jpeg_quality && jpegRoundtrip) img = await jpegRoundtrip(img, pre.jpeg_quality);
  const size = pre.image_size;
  return resize(img, size, size, Math.min(img.width, img.height) >= size ? "area" : "linear");
}

// RGB uint8 → Float32 NCHW ternormalisasi ImageNet (make_transforms(augment=False)).
export function toTensorData(img, mean, std) {
  const n = img.width * img.height, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) out[c * n + i] = (img.data[i * 3 + c] / 255 - mean[c]) / std[c];
  }
  return out;
}

// katarak.quality.fundus_check — teks peringatan identik dengan API.
export function fundusCheck(img, threshold = 15) {
  const { width: w, height: h, data } = img;
  const warnings = [];
  if (Math.min(h, w) < 128) {
    warnings.push(`Resolusi sangat kecil (${w}×${h} px); detail retina mungkin tidak cukup.`);
  }
  let nBright = 0, sr = 0, sg = 0, sb = 0, ar = 0, ag = 0, ab = 0;
  for (let k = 0; k < w * h * 3; k += 3) {
    const r = data[k], g = data[k + 1], b = data[k + 2];
    ar += r; ag += g; ab += b;
    if (Math.max(r, g, b) > threshold) { nBright++; sr += r; sg += g; sb += b; }
  }
  const brightFrac = nBright / (w * h), darkFrac = 1 - brightFrac;
  const box = bbox(img, (r, g, b) => gray(r, g, b) > threshold);
  const c = box ? crop(img, box) : img;
  let fillN = 0;
  for (let k = 0; k < c.width * c.height * 3; k += 3) {
    if (Math.max(c.data[k], c.data[k + 1], c.data[k + 2]) > threshold) fillN++;
  }
  const fill = fillN / (c.width * c.height);
  const aspect = Math.min(c.width, c.height) / Math.max(c.width, c.height);
  const [r, g, b] = nBright ? [sr / nBright, sg / nBright, sb / nBright]
    : [ar / (w * h), ag / (w * h), ab / (w * h)];

  if (darkFrac < 0.03 || fill > 0.97) warnings.push("Tidak tampak latar hitam/lingkaran khas foto fundus.");
  if (aspect < 0.6) warnings.push("Area gambar sangat tidak persegi untuk foto fundus.");
  if (r < b || r < g) warnings.push("Warna dominan tidak khas fundus (retina umumnya merah-oranye).");
  if (brightFrac < 0.15) warnings.push("Gambar sangat gelap.");
  const r3 = (v) => Math.round(v * 1000) / 1000;
  return {
    looks_like_fundus: warnings.length === 0,
    warnings,
    stats: { dark_fraction: r3(darkFrac), fill_ratio: r3(fill), aspect: r3(aspect),
      mean_rgb: [Math.round(r), Math.round(g), Math.round(b)] },
  };
}

// Colormap "jet" (matplotlib) + overlay alpha 0.45, sama dengan katarak.deep.gradcam.overlay.
function jet(v) {
  const seg = (x, pts) => {
    for (let i = 1; i < pts.length; i++) {
      if (x <= pts[i][0]) {
        const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
        return y0 + (y1 - y0) * ((x - x0) / (x1 - x0));
      }
    }
    return pts[pts.length - 1][1];
  };
  return [
    seg(v, [[0, 0], [0.35, 0], [0.66, 1], [0.89, 1], [1, 0.5]]),
    seg(v, [[0, 0], [0.125, 0], [0.375, 1], [0.64, 1], [0.91, 0], [1, 0]]),
    seg(v, [[0, 0.5], [0.11, 1], [0.34, 1], [0.65, 0], [1, 0]]),
  ];
}

export function overlay(img, cam, alpha = 0.45) {
  const n = img.width * img.height, data = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const heat = jet(Math.min(1, Math.max(0, cam[i])));
    for (let c = 0; c < 3; c++) {
      const v = img.data[i * 3 + c] * (1 - alpha) + heat[c] * 255 * alpha;
      data[i * 3 + c] = Math.min(255, Math.max(0, Math.trunc(v)));
    }
  }
  return { width: img.width, height: img.height, data };
}
