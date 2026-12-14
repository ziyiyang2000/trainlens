export interface AdamState {
  m: Float32Array;
  v: Float32Array;
}

export function lrSchedule(step: number, total: number, baseLr: number, warmup: number): number {
  if (step <= warmup) return (baseLr * step) / Math.max(1, warmup);
  const t = (step - warmup) / Math.max(1, total - warmup);
  return baseLr * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, t))));
}

export function globalGradNorm(grads: Float32Array[]): number {
  let s = 0;
  for (const g of grads) for (let i = 0; i < g.length; i++) s += g[i]! * g[i]!;
  return Math.sqrt(s);
}

export function clipGrads(grads: Float32Array[], maxNorm: number): number {
  const n = globalGradNorm(grads);
  if (n > maxNorm && n > 0) {
    const scale = maxNorm / n;
    for (const g of grads) for (let i = 0; i < g.length; i++) g[i]! *= scale;
  }
  return n;
}

export function adamWUpdate(
  params: Float32Array[],
  grads: Float32Array[],
  states: AdamState[],
  lr: number,
  wd: number,
  beta1: number,
  beta2: number,
  eps: number,
  step: number,
): void {
  const bc1 = 1 - Math.pow(beta1, step);
  const bc2 = 1 - Math.pow(beta2, step);
  for (let p = 0; p < params.length; p++) {
    const param = params[p]!;
    const grad = grads[p]!;
    const st = states[p]!;
    for (let i = 0; i < param.length; i++) {
      const g = grad[i]!;
      st.m[i] = beta1 * st.m[i]! + (1 - beta1) * g;
      st.v[i] = beta2 * st.v[i]! + (1 - beta2) * g * g;
      const mhat = st.m[i]! / bc1;
      const vhat = st.v[i]! / bc2;
      param[i]! -= lr * (mhat / (Math.sqrt(vhat) + eps) + wd * param[i]!);
    }
  }
}

export class GradAccumulator {
  private bufs: Float32Array[];
  private count = 0;
  constructor(shapes: number[]) {
    this.bufs = shapes.map((n) => new Float32Array(n));
  }
  add(grads: Float32Array[]): void {
    for (let i = 0; i < grads.length; i++) {
      const g = grads[i]!;
      const b = this.bufs[i]!;
      for (let j = 0; j < g.length; j++) b[j]! += g[j]!;
    }
    this.count++;
  }
  ready(every: number): boolean {
    return this.count >= every;
  }
  meanAndReset(): Float32Array[] {
    const out = this.bufs.map((b) => {
      const a = new Float32Array(b.length);
      const inv = 1 / Math.max(1, this.count);
      for (let i = 0; i < b.length; i++) a[i] = b[i]! * inv;
      return a;
    });
    for (const b of this.bufs) b.fill(0);
    this.count = 0;
    return out;
  }
  get microSteps(): number {
    return this.count;
  }
}

/** Teaching-scale loss scaler that mimics FP16 overflow handling. */
export class LossScaler {
  scale: number;
  growth = 2;
  backoff = 0.5;
  consecutiveOk = 0;
  constructor(init = 1024) {
    this.scale = init;
  }
  unscale(grads: Float32Array[]): boolean {
    let ok = true;
    for (const g of grads) {
      for (let i = 0; i < g.length; i++) {
        const v = g[i]! / this.scale;
        if (!Number.isFinite(v)) ok = false;
        g[i] = v;
      }
    }
    if (!ok) {
      this.scale = Math.max(1, this.scale * this.backoff);
      this.consecutiveOk = 0;
      return false;
    }
    this.consecutiveOk++;
    if (this.consecutiveOk >= 20) {
      this.scale *= this.growth;
      this.consecutiveOk = 0;
    }
    return true;
  }
}

export interface Checkpoint {
  step: number;
  params: number[][];
  adam: { m: number[]; v: number[] }[];
  scale: number;
  lossHist: number[];
  lrHist: number[];
}

export function saveCheckpoint(
  step: number,
  params: Float32Array[],
  adam: AdamState[],
  scale: number,
  lossHist: number[],
  lrHist: number[],
): Checkpoint {
  return {
    step,
    params: params.map((p) => [...p]),
    adam: adam.map((s) => ({ m: [...s.m], v: [...s.v] })),
    scale,
    lossHist: lossHist.slice(),
    lrHist: lrHist.slice(),
  };
}

export function loadCheckpoint(
  ckpt: Checkpoint,
  params: Float32Array[],
  adam: AdamState[],
): { step: number; scale: number; lossHist: number[]; lrHist: number[] } {
  for (let i = 0; i < params.length; i++) params[i]!.set(ckpt.params[i]!);
  for (let i = 0; i < adam.length; i++) {
    adam[i]!.m.set(ckpt.adam[i]!.m);
    adam[i]!.v.set(ckpt.adam[i]!.v);
  }
  return { step: ckpt.step, scale: ckpt.scale, lossHist: ckpt.lossHist.slice(), lrHist: ckpt.lrHist.slice() };
}
