// FakeScope browser demo: preprocess like the Python code, run the ONNX model, draw the results.
"use strict";

const EXAMPLES = ["real-1", "real-2", "real-3", "real-4", "fake-1", "fake-2", "fake-3", "fake-4"];
const $ = (id) => document.getElementById(id);
let session = null;
let info = null;

// ---------- PIL-compatible bilinear resize ----------
// torchvision's Resize on a PIL image calls PIL's resize(BILINEAR), which filters with a triangle
// kernel widened by the downscale factor (i.e. antialiased) and rounds to 8 bits after each pass.
// Doing the same here means the browser feeds the model the same pixels as the Python code.
const PRECISION_BITS = 22;
const ONE = 1 << PRECISION_BITS;

function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = filterscale; // bilinear support is 1, widened when shrinking
  const taps = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
    const w = [];
    let total = 0;
    for (let x = xmin; x < xmax; x++) {
      const t = Math.abs((x - center + 0.5) / filterscale);
      const v = t < 1 ? 1 - t : 0;
      w.push(v);
      total += v;
    }
    taps.push({ xmin, k: w.map((v) => Math.trunc(0.5 + (total ? v / total : 0) * ONE)) });
  }
  return taps;
}

const clip8 = (v) => Math.min(255, Math.max(0, Math.floor(v / ONE)));

// rgba: Uint8ClampedArray (w*h*4). Returns RGB Uint8Array of outW*outH*3.
function resizeLikePIL(rgba, w, h, outW, outH) {
  const hz = coefficients(w, outW);
  const tmp = new Uint8Array(outW * h * 3);
  for (let y = 0; y < h; y++) {
    for (let xx = 0; xx < outW; xx++) {
      const { xmin, k } = hz[xx];
      let r = ONE / 2, g = ONE / 2, b = ONE / 2;
      for (let i = 0; i < k.length; i++) {
        const p = (y * w + xmin + i) * 4;
        r += rgba[p] * k[i]; g += rgba[p + 1] * k[i]; b += rgba[p + 2] * k[i];
      }
      const o = (y * outW + xx) * 3;
      tmp[o] = clip8(r); tmp[o + 1] = clip8(g); tmp[o + 2] = clip8(b);
    }
  }
  const vt = coefficients(h, outH);
  const out = new Uint8Array(outW * outH * 3);
  for (let yy = 0; yy < outH; yy++) {
    const { xmin: ymin, k } = vt[yy];
    for (let x = 0; x < outW; x++) {
      let r = ONE / 2, g = ONE / 2, b = ONE / 2;
      for (let i = 0; i < k.length; i++) {
        const p = ((ymin + i) * outW + x) * 3;
        r += tmp[p] * k[i]; g += tmp[p + 1] * k[i]; b += tmp[p + 2] * k[i];
      }
      const o = (yy * outW + x) * 3;
      out[o] = clip8(r); out[o + 1] = clip8(g); out[o + 2] = clip8(b);
    }
  }
  return out;
}

function toTensor(rgb, size) {
  const data = new Float32Array(3 * size * size);
  const plane = size * size;
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      data[c * plane + i] = (rgb[i * 3 + c] / 255 - info.mean[c]) / info.std[c];
    }
  }
  return new ort.Tensor("float32", data, [1, 3, size, size]);
}

// ---------- drawing ----------
function jet(v) {
  const c = (x) => Math.round(255 * Math.min(1, Math.max(0, x)));
  return [c(1.5 - Math.abs(4 * v - 3)), c(1.5 - Math.abs(4 * v - 2)), c(1.5 - Math.abs(4 * v - 1))];
}

function fitRect(w, h, box) {
  const s = Math.min(box / w, box / h);
  const dw = w * s, dh = h * s;
  return [(box - dw) / 2, (box - dh) / 2, dw, dh];
}

function smallCanvas(size, fill) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    const [r, g, b] = fill(i);
    img.data.set([r, g, b, 255], i * 4);
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function draw(source, rgb, size, cam, label) {
  const box = 256;
  const rect = fitRect(source.width, source.height, box);
  const pixelated = rect[2] / source.width > 2; // tiny image: show its pixels, don't smear them


  const shown = $("shown").getContext("2d");
  shown.clearRect(0, 0, box, box);
  shown.imageSmoothingEnabled = !pixelated;
  shown.imageSmoothingQuality = "high";
  shown.drawImage(source, ...rect);

  const seen = $("seen").getContext("2d");
  seen.imageSmoothingEnabled = false;
  seen.clearRect(0, 0, box, box);
  seen.drawImage(smallCanvas(size, (i) => [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]]), 0, 0, box, box);

  const heat = $("heat").getContext("2d");
  heat.clearRect(0, 0, box, box);
  heat.imageSmoothingEnabled = !pixelated;
  heat.imageSmoothingQuality = "high";
  heat.drawImage(source, ...rect);
  heat.globalAlpha = 0.45;
  heat.imageSmoothingEnabled = true;
  heat.drawImage(smallCanvas(size, (i) => jet(cam[i])), ...rect);
  heat.globalAlpha = 1;
  $("heatCaption").textContent = `Grad-CAM: what made it say ${label === "FAKE" ? "AI-generated" : "real"}`;
}

// ---------- running the model ----------
async function analyse(source) {
  if (!session) return;
  $("status").className = "status";
  $("status").textContent = "Analysing…";
  const w = source.width, h = source.height;
  const ctx = Object.assign(document.createElement("canvas"), { width: w, height: h }).getContext("2d");
  ctx.drawImage(source, 0, 0);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const size = info.image_size;
  const rgb = resizeLikePIL(rgba, w, h, size, size);

  const out = await session.run({ image: toTensor(rgb, size) });
  const p = out.prob_fake.data[0];
  const label = p >= 0.5 ? "FAKE" : "REAL";
  const cam = (label === "FAKE" ? out.cam_fake : out.cam_real).data;
  const gate = out.gate.data[0];

  const badge = $("badge");
  badge.className = "badge " + label.toLowerCase();
  badge.textContent = label === "FAKE" ? "AI-generated" : "Real";
  const sure = Math.max(p, 1 - p);
  $("verdictText").textContent =
    sure > 0.9 ? "The model is confident." : sure > 0.7 ? "The model leans this way." : "The model is unsure.";
  $("meterFill").style.left = `${(p * 100).toFixed(1)}%`;
  $("probText").textContent = `${(p * 100).toFixed(1)}% likely AI-generated`;
  draw(source, rgb, size, cam, label);

  $("mix").hidden = gate < 0;
  if (gate >= 0) {
    $("mixPixels").style.width = `${gate * 100}%`;
    $("mixSpectrum").style.width = `${(1 - gate) * 100}%`;
    $("mixText").textContent = `${Math.round(gate * 100)}% pixels · ${Math.round((1 - gate) * 100)}% spectrum`;
  }
  $("result").hidden = false;
  $("status").textContent = "";
  // For automated checks.
  document.body.dataset.prob = p.toFixed(6);
  document.body.dataset.gate = gate.toFixed(6);
}

async function analyseFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    $("status").className = "status error";
    $("status").textContent = "That doesn't look like an image file.";
    return;
  }
  document.querySelectorAll(".examples button").forEach((b) => b.classList.remove("active"));
  try {
    const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    await analyse(bitmap);
  } catch {
    $("status").className = "status error";
    $("status").textContent = "Couldn't read that image. Try a JPEG or PNG.";
  }
}

function setupInput() {
  const drop = $("drop");
  $("file").addEventListener("change", (e) => analyseFile(e.target.files[0]));
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); }
  });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    analyseFile(e.dataTransfer.files[0]);
  });
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) analyseFile(item.getAsFile());
  });

  const box = $("examples");
  for (const name of EXAMPLES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.title = name.startsWith("real") ? "Real photo (CIFAR-10)" : "Stable Diffusion image";
    const img = new Image();
    img.src = `examples/${name}.png`;
    img.alt = btn.title;
    btn.append(img);
    btn.addEventListener("click", async () => {
      document.querySelectorAll(".examples button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      if (!img.complete) await img.decode();
      await analyse(await createImageBitmap(img));
    });
    box.append(btn);
  }
}

async function init() {
  setupInput();
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.numThreads = 1;
    info = await (await fetch("model.json")).json();
    session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] });
    const auc = info.val_roc_auc ? `, validation ROC-AUC ${info.val_roc_auc.toFixed(3)}` : "";
    const aug = info.augment === "degrade" ? ", trained with blur/resize/JPEG augmentation" : "";
    $("modelInfo").textContent = `Model: ${info.model}, ${info.image_size}×${info.image_size} input${aug}${auc}.`;
    $("status").textContent = "Ready. Pick an example or add your own image.";
  } catch (err) {
    console.error(err);
    $("status").className = "status error";
    $("status").textContent = "The model failed to load. Please reload the page.";
  }
}

init();
