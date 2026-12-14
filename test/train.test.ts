import { describe, expect, it } from "vitest";
import {
  GradAccumulator,
  LossScaler,
  adamWUpdate,
  clipGrads,
  lrSchedule,
  saveCheckpoint,
  loadCheckpoint,
} from "../src/core/optim";
import { createModel, paramCounts, trainableParams, trainStep, zeroGrads } from "../src/nn/model";
import { encodeBigrams } from "../src/data/toy";

describe("trainlens", () => {
  it("warmup then cosine schedule", () => {
    expect(lrSchedule(0, 100, 0.1, 10)).toBeCloseTo(0, 5);
    expect(lrSchedule(10, 100, 0.1, 10)).toBeCloseTo(0.1, 5);
    expect(lrSchedule(100, 100, 0.1, 10)).toBeLessThan(0.1);
  });

  it("clips gradient norms", () => {
    const g = [new Float32Array([3, 4])];
    const n = clipGrads(g, 2.5);
    expect(n).toBeCloseTo(5, 5);
    expect(Math.hypot(g[0]![0]!, g[0]![1]!)).toBeCloseTo(2.5, 5);
  });

  it("accumulates then averages grads", () => {
    const acc = new GradAccumulator([2]);
    acc.add([new Float32Array([2, 4])]);
    acc.add([new Float32Array([4, 6])]);
    expect(acc.ready(2)).toBe(true);
    const m = acc.meanAndReset();
    expect(m[0]![0]).toBeCloseTo(3);
    expect(m[0]![1]).toBeCloseTo(5);
  });

  it("loss scaler backs off on non-finite grads", () => {
    const s = new LossScaler(100);
    const g = [new Float32Array([Infinity, 1])];
    expect(s.unscale(g)).toBe(false);
    expect(s.scale).toBeLessThan(100);
  });

  it("LoRA training reduces loss on toy bigrams", () => {
    const m = createModel(14, 32, 4, 3);
    const pairs = encodeBigrams();
    const t = trainableParams(m);
    const adam = t.params.map((p) => ({ m: new Float32Array(p.length), v: new Float32Array(p.length) }));
    let loss0 = 0;
    for (let i = 0; i < pairs.length; i++) {
      zeroGrads(m);
      loss0 += trainStep(m, pairs[i]!.x, pairs[i]!.y).loss;
    }
    loss0 /= pairs.length;
    for (let step = 1; step <= 200; step++) {
      const p = pairs[(step - 1) % pairs.length]!;
      zeroGrads(m);
      trainStep(m, p.x, p.y);
      const grads = t.grads.map((g) => new Float32Array(g));
      adamWUpdate(t.params, grads, adam, 0.05, 0.0, 0.9, 0.999, 1e-8, step);
    }
    let loss1 = 0;
    for (let i = 0; i < pairs.length; i++) {
      zeroGrads(m);
      loss1 += trainStep(m, pairs[i]!.x, pairs[i]!.y).loss;
    }
    loss1 /= pairs.length;
    expect(loss1).toBeLessThan(loss0);
    const c = paramCounts(m);
    expect(c.trainable).toBeLessThan(c.total);
  });

  it("checkpoint round-trips optimizer step", () => {
    const m = createModel(14, 16, 2, 1);
    const t = trainableParams(m);
    const adam = t.params.map((p) => ({ m: new Float32Array(p.length), v: new Float32Array(p.length) }));
    adam[0]!.m[0] = 0.5;
    const ck = saveCheckpoint(9, t.params, adam, 256, [1, 2], [0.1, 0.2]);
    adam[0]!.m[0] = 0;
    const loaded = loadCheckpoint(ck, t.params, adam);
    expect(loaded.step).toBe(9);
    expect(adam[0]!.m[0]).toBeCloseTo(0.5);
  });
});
