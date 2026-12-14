export const TOKENS = [
  "the",
  "cat",
  "sat",
  "on",
  "mat",
  "dog",
  "ran",
  "to",
  "park",
  "and",
  "played",
  "with",
  "ball",
  ".",
];
export function encodeBigrams(): { x: number; y: number }[] {
  const pairs: { x: number; y: number }[] = [];
  const text = [
    "the",
    "cat",
    "sat",
    "on",
    "the",
    "mat",
    ".",
    "the",
    "dog",
    "ran",
    "to",
    "the",
    "park",
    ".",
    "the",
    "cat",
    "played",
    "with",
    "the",
    "ball",
    ".",
  ];
  const stoi = new Map(TOKENS.map((t, i) => [t, i] as const));
  for (let i = 0; i < text.length - 1; i++) {
    pairs.push({ x: stoi.get(text[i]!)!, y: stoi.get(text[i + 1]!)! });
  }
  return pairs;
}
