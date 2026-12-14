import { Random } from "./rng";

export interface LoraLinear {
  // frozen base
  w: Float32Array; // out x in
  b: Float32Array;
  // LoRA: W + (alpha/r) * B @ A, A: r x in, B: out x r
  A: Float32Array;
  B: Float32Array;
  dA: Float32Array;
  dB: Float32Array;
  in: number;
  out: number;
  rank: number;
  alpha: number;
  frozen: boolean;
}

export interface TinyModel {
  embed: Float32Array; // vocab * dim
  dEmbed: Float32Array;
  attn: LoraLinear;
  mlp: LoraLinear;
  head: Float32Array; // vocab * dim (tied-ish separate)
  dHead: Float32Array;
  dim: number;
  vocab: number;
}

export function createLora(
  inDim: number,
  outDim: number,
  rank: number,
  alpha: number,
  rng: Random,
  frozen = true,
): LoraLinear {
  const w = new Float32Array(outDim * inDim);
  const b = new Float32Array(outDim);
  for (let i = 0; i < w.length; i++) w[i] = rng.normal(0, 0.08);
  const A = new Float32Array(rank * inDim);
  const B = new Float32Array(outDim * rank);
  for (let i = 0; i < A.length; i++) A[i] = rng.normal(0, 0.02);
  // B starts at 0 so LoRA is initially no-op
  return {
    w,
    b,
    A,
    B,
    dA: new Float32Array(A.length),
    dB: new Float32Array(B.length),
    in: inDim,
    out: outDim,
    rank,
    alpha,
    frozen,
  };
}

export function createModel(vocab: number, dim: number, rank: number, seed = 1): TinyModel {
  const rng = new Random(seed);
  const embed = new Float32Array(vocab * dim);
  const head = new Float32Array(vocab * dim);
  for (let i = 0; i < embed.length; i++) embed[i] = rng.normal(0, 0.05);
  for (let i = 0; i < head.length; i++) head[i] = rng.normal(0, 0.05);
  return {
    embed,
    dEmbed: new Float32Array(embed.length),
    attn: createLora(dim, dim, rank, rank * 2, rng, true),
    mlp: createLora(dim, dim, rank, rank * 2, rng, true),
    head,
    dHead: new Float32Array(head.length),
    dim,
    vocab,
  };
}

function matvecAdd(W: Float32Array, x: Float32Array, out: number, inn: number, y: Float32Array): void {
  for (let r = 0; r < out; r++) {
    let s = 0;
    const off = r * inn;
    for (let c = 0; c < inn; c++) s += W[off + c]! * x[c]!;
    y[r]! += s;
  }
}

export function loraForward(L: LoraLinear, x: Float32Array): Float32Array {
  const y = new Float32Array(L.out);
  matvecAdd(L.w, x, L.out, L.in, y);
  for (let i = 0; i < L.out; i++) y[i]! += L.b[i]!;
  // y += (alpha/r) * B @ (A @ x)
  const hidden = new Float32Array(L.rank);
  matvecAdd(L.A, x, L.rank, L.in, hidden);
  const scale = L.alpha / Math.max(1, L.rank);
  const delta = new Float32Array(L.out);
  matvecAdd(L.B, hidden, L.out, L.rank, delta);
  for (let i = 0; i < L.out; i++) y[i]! += scale * delta[i]!;
  return y;
}

export function loraBackward(L: LoraLinear, x: Float32Array, dy: Float32Array): Float32Array {
  const dx = new Float32Array(L.in);
  // base path (frozen: no dw/db)
  for (let r = 0; r < L.out; r++) {
    const g = dy[r]!;
    const off = r * L.in;
    for (let c = 0; c < L.in; c++) dx[c]! += L.w[off + c]! * g;
  }
  // LoRA path
  const scale = L.alpha / Math.max(1, L.rank);
  const hidden = new Float32Array(L.rank);
  matvecAdd(L.A, x, L.rank, L.in, hidden);
  const dDelta = new Float32Array(L.out);
  for (let i = 0; i < L.out; i++) dDelta[i] = dy[i]! * scale;
  // dB += outer(dDelta, hidden); dHidden = B^T @ dDelta
  const dHidden = new Float32Array(L.rank);
  for (let r = 0; r < L.out; r++) {
    const g = dDelta[r]!;
    const off = r * L.rank;
    for (let k = 0; k < L.rank; k++) {
      L.dB[off + k]! += g * hidden[k]!;
      dHidden[k]! += L.B[off + k]! * g;
    }
  }
  // dA += outer(dHidden, x); dx += A^T @ dHidden
  for (let k = 0; k < L.rank; k++) {
    const g = dHidden[k]!;
    const off = k * L.in;
    for (let c = 0; c < L.in; c++) {
      L.dA[off + c]! += g * x[c]!;
      dx[c]! += L.A[off + c]! * g;
    }
  }
  return dx;
}

export function zeroGrads(m: TinyModel): void {
  m.dEmbed.fill(0);
  m.dHead.fill(0);
  m.attn.dA.fill(0);
  m.attn.dB.fill(0);
  m.mlp.dA.fill(0);
  m.mlp.dB.fill(0);
}

function softmax(logits: Float32Array): Float32Array {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const p = new Float32Array(logits.length);
  let s = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i]! - max);
    p[i] = e;
    s += e;
  }
  for (let i = 0; i < p.length; i++) p[i]! /= s;
  return p;
}

export function trainStep(
  m: TinyModel,
  xId: number,
  yId: number,
  lossScale = 1,
): { loss: number; probs: Float32Array } {
  const dim = m.dim;
  const x = m.embed.subarray(xId * dim, xId * dim + dim);
  const h1 = loraForward(m.attn, x);
  // tanh nonlinearity
  const h1a = new Float32Array(dim);
  for (let i = 0; i < dim; i++) h1a[i] = Math.tanh(h1[i]!);
  const h2 = loraForward(m.mlp, h1a);
  const logits = new Float32Array(m.vocab);
  for (let v = 0; v < m.vocab; v++) {
    let s = 0;
    const off = v * dim;
    for (let d = 0; d < dim; d++) s += m.head[off + d]! * h2[d]!;
    logits[v] = s;
  }
  const probs = softmax(logits);
  const loss = -Math.log(Math.max(probs[yId]!, 1e-12));
  // backward
  const dLogits = new Float32Array(m.vocab);
  for (let v = 0; v < m.vocab; v++) dLogits[v] = probs[v]! * lossScale;
  dLogits[yId]! -= lossScale;
  const dh2 = new Float32Array(dim);
  for (let v = 0; v < m.vocab; v++) {
    const g = dLogits[v]!;
    const off = v * dim;
    for (let d = 0; d < dim; d++) {
      m.dHead[off + d]! += g * h2[d]!;
      dh2[d]! += m.head[off + d]! * g;
    }
  }
  const dh1a = loraBackward(m.mlp, h1a, dh2);
  const dh1 = new Float32Array(dim);
  for (let i = 0; i < dim; i++) dh1[i] = dh1a[i]! * (1 - h1a[i]! * h1a[i]!);
  const dx = loraBackward(m.attn, x, dh1);
  for (let d = 0; d < dim; d++) m.dEmbed[xId * dim + d]! += dx[d]!;
  return { loss, probs };
}

export function trainableParams(m: TinyModel): {
  params: Float32Array[];
  grads: Float32Array[];
  names: string[];
} {
  // LoRA only + head (head trainable for demo). Embed frozen.
  return {
    params: [m.attn.A, m.attn.B, m.mlp.A, m.mlp.B, m.head],
    grads: [m.attn.dA, m.attn.dB, m.mlp.dA, m.mlp.dB, m.dHead],
    names: ["attn.A", "attn.B", "mlp.A", "mlp.B", "head"],
  };
}

export function paramCounts(m: TinyModel): { total: number; trainable: number } {
  const total =
    m.embed.length +
    m.attn.w.length +
    m.attn.b.length +
    m.mlp.w.length +
    m.mlp.b.length +
    m.head.length +
    m.attn.A.length +
    m.attn.B.length +
    m.mlp.A.length +
    m.mlp.B.length;
  const trainable = m.attn.A.length + m.attn.B.length + m.mlp.A.length + m.mlp.B.length + m.head.length;
  return { total, trainable };
}

export function meanAbs(a: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i]!);
  return s / Math.max(1, a.length);
}
