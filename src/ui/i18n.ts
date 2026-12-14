export type Lang = "en" | "zh";
const dict = {
  en: {
    tagline: "Training Systems Lab",
    controls: "Training controls",
    hint: "Teaching-scale toy LM with LoRA adapters. Focus is the training loop (AdamW, schedules, accumulation, clipping, loss scaling, checkpoints), not chat quality.",
    train: "Train",
    save: "Save ckpt",
    load: "Load ckpt",
    reset: "Reset",
    curves: "Loss & LR",
    moments: "AdamW |m| / |v| (trainable tensors)",
    telemetry: "Telemetry",
  },
  zh: {
    tagline: "训练系统实验室",
    controls: "训练控制",
    hint: "教学规模的玩具语言模型 + LoRA。重点是训练循环（AdamW、日程、梯度累积、裁剪、损失缩放、检查点），不是对话质量。",
    train: "训练",
    save: "保存检查点",
    load: "加载检查点",
    reset: "重置",
    curves: "损失与学习率",
    moments: "AdamW |m| / |v|（可训练张量）",
    telemetry: "遥测",
  },
} as const;
export type Key = keyof typeof dict.en;
let lang: Lang = "en";
export function applyLang(next: Lang): void {
  lang = next;
  document.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n as Key;
    if (key && dict[lang][key]) el.textContent = dict[lang][key];
  });
  const btn = document.getElementById("lang");
  if (btn) btn.textContent = lang === "en" ? "中文" : "EN";
}
export function currentLang(): Lang {
  return lang;
}
