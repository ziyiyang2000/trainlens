import "./style.css";
import { encodeBigrams, TOKENS } from "./data/toy";
import {
  createModel,
  paramCounts,
  trainableParams,
  trainStep,
  zeroGrads,
  meanAbs,
  type TinyModel,
} from "./nn/model";
import {
  GradAccumulator,
  LossScaler,
  adamWUpdate,
  clipGrads,
  lrSchedule,
  saveCheckpoint,
  loadCheckpoint,
  type AdamState,
  type Checkpoint,
} from "./core/optim";
import { applyLang, currentLang } from "./ui/i18n";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

function bind(id: string, out: string, fmt: (n: number) => string) {
  const el = $<HTMLInputElement>(id);
  const o = $<HTMLOutputElement>(out);
  const sync = () => (o.textContent = fmt(Number(el.value)));
  el.addEventListener("input", sync);
  sync();
  return el;
}
const stepsEl = bind("steps", "steps-val", String);
const lrEl = bind("lr", "lr-val", (n) => n.toFixed(2));
const warmEl = bind("warmup", "warmup-val", String);
const accumEl = bind("accum", "accum-val", String);
const clipEl = bind("clip", "clip-val", (n) => n.toFixed(1));
const rankEl = bind("rank", "rank-val", String);

const pairs = encodeBigrams();
let model: TinyModel;
let adam: AdamState[];
let scaler: LossScaler;
let step = 0;
let lossHist: number[] = [];
let lrHist: number[] = [];
let gradHist: number[] = [];
let ckpt: Checkpoint | null = null;
let busy = false;

function rebuild() {
  const rank = Number(rankEl.value);
  model = createModel(TOKENS.length, 32, rank, 7);
  const t = trainableParams(model);
  adam = t.params.map((p) => ({ m: new Float32Array(p.length), v: new Float32Array(p.length) }));
  scaler = new LossScaler(512);
  step = 0;
  lossHist = [];
  lrHist = [];
  gradHist = [];
  const counts = paramCounts(model);
  $("info").textContent =
    "total params " +
    counts.total +
    " · trainable " +
    counts.trainable +
    " (LoRA + head) · vocab " +
    TOKENS.length;
  paint();
}

function paint() {
  drawCurves($<HTMLCanvasElement>("curves"), lossHist, lrHist);
  drawMoments($<HTMLCanvasElement>("moments"));
  const t = trainableParams(model);
  const lines = t.names.map(
    (n, i) => n + " |m|=" + meanAbs(adam[i]!.m).toFixed(5) + " |v|=" + meanAbs(adam[i]!.v).toFixed(5),
  );
  lines.push("loss_scale=" + scaler.scale.toFixed(1));
  lines.push("last_grad_norm=" + (gradHist[gradHist.length - 1]?.toFixed(4) ?? "—"));
  lines.push("optimizer_step=" + step);
  $("tele").textContent = lines.join("\n");
}

function drawCurves(canvas: HTMLCanvasElement, loss: number[], lr: number[]) {
  const ctx = canvas.getContext("2d")!;
  const w = canvas.width,
    h = canvas.height;
  ctx.fillStyle = "#0b1224";
  ctx.fillRect(0, 0, w, h);
  if (loss.length < 2) return;
  const pad = 24;
  const maxL = Math.max(...loss, 1e-6);
  const maxLr = Math.max(...lr, 1e-6);
  const plot = (arr: number[], color: string, maxV: number) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    for (let i = 0; i < arr.length; i++) {
      const x = pad + (i / (arr.length - 1)) * (w - pad * 2);
      const y = h - pad - (arr[i]! / maxV) * (h - pad * 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  plot(loss, "#38bdf8", maxL);
  plot(lr, "#a78bfa", maxLr);
  ctx.fillStyle = "#8a95b5";
  ctx.font = "12px sans-serif";
  ctx.fillText("loss", pad, 14);
  ctx.fillStyle = "#a78bfa";
  ctx.fillText("lr", pad + 40, 14);
}

function drawMoments(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext("2d")!;
  const w = canvas.width,
    h = canvas.height;
  ctx.fillStyle = "#0b1224";
  ctx.fillRect(0, 0, w, h);
  const vals = adam.map((s) => meanAbs(s.m));
  const max = Math.max(...vals, 1e-9);
  const bw = w / vals.length;
  for (let i = 0; i < vals.length; i++) {
    const bh = ((h - 30) * vals[i]!) / max;
    ctx.fillStyle = "#34d399";
    ctx.fillRect(i * bw + 10, h - 20 - bh, bw - 20, bh);
  }
}

async function train() {
  if (busy) return;
  busy = true;
  $("status").textContent = "training...";
  const total = Number(stepsEl.value);
  const baseLr = Number(lrEl.value);
  const warmup = Number(warmEl.value);
  const accumEvery = Number(accumEl.value);
  const clip = Number(clipEl.value);
  const t = trainableParams(model);
  const acc = new GradAccumulator(t.grads.map((g) => g.length));
  // The schedule is indexed by optimizer steps, so its horizon is the number of
  // optimizer steps this run will take, counted from the current step.
  const horizon = step + Math.ceil(total / accumEvery);
  for (let i = 0; i < total; i++) {
    const pair = pairs[i % pairs.length]!;
    zeroGrads(model);
    const { loss } = trainStep(model, pair.x, pair.y, scaler.scale);
    // collect current grads
    const grads = t.grads.map((g) => new Float32Array(g));
    const finite = scaler.unscale(grads);
    if (!finite) {
      // skip optimizer step on overflow
      continue;
    }
    acc.add(grads);
    if (acc.ready(accumEvery)) {
      const mean = acc.meanAndReset();
      const gn = clipGrads(mean, clip);
      step += 1;
      const lr = lrSchedule(step, horizon, baseLr, Math.max(1, Math.floor(warmup / accumEvery)));
      adamWUpdate(t.params, mean, adam, lr, 0.01, 0.9, 0.999, 1e-8, step);
      lossHist.push(loss);
      lrHist.push(lr);
      gradHist.push(gn);
    }
    if (i % 20 === 0) {
      paint();
      await new Promise((r) => setTimeout(r, 0));
    }
  }
  paint();
  $("status").textContent = "ready";
  busy = false;
}

$("train").onclick = () => void train();
$("reset").onclick = rebuild;
$("ckpt-save").onclick = () => {
  const t = trainableParams(model);
  ckpt = saveCheckpoint(step, t.params, adam, scaler.scale, lossHist, lrHist);
  $("status").textContent = "checkpoint saved @ step " + step;
};
$("ckpt-load").onclick = () => {
  if (!ckpt) {
    $("status").textContent = "no checkpoint";
    return;
  }
  const t = trainableParams(model);
  const loaded = loadCheckpoint(ckpt, t.params, adam);
  step = loaded.step;
  scaler.scale = loaded.scale;
  lossHist = loaded.lossHist;
  lrHist = loaded.lrHist;
  paint();
  $("status").textContent = "checkpoint loaded @ step " + step;
};
rankEl.onchange = rebuild;
$("lang").onclick = () => applyLang(currentLang() === "en" ? "zh" : "en");
applyLang("en");
rebuild();
