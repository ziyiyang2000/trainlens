import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { chromium } from "playwright-core";
import { spawnSync } from "node:child_process";

const root = process.cwd();
const dist = join(root, "dist");
const port = 8765 + Math.floor(Math.random() * 100);
const mime = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".css": "text/css",
  ".svg": "image/svg+xml",
  ".json": "application/json",
  ".png": "image/png",
};

const server = createServer(async (req, res) => {
  try {
    let p = req.url?.split("?")[0] || "/";
    if (p.endsWith("/")) p += "index.html";
    const file = join(dist, p.replace(/^\//, ""));
    const data = await readFile(file);
    res.writeHead(200, { "content-type": mime[extname(file)] || "application/octet-stream" });
    res.end(data);
  } catch {
    res.writeHead(404);
    res.end("no");
  }
});

await new Promise((r) => server.listen(port, r));
const chrome =
  spawnSync("which", ["chromium", "google-chrome", "chromium-browser"], { encoding: "utf8" })
    .stdout.split("\n")
    .find(Boolean) || process.env.CHROME_PATH;
if (!chrome) {
  console.error("No Chrome found; skip screenshots");
  server.close();
  process.exit(0);
}
const browser = await chromium.launch({ executablePath: chrome.trim(), headless: true });
const page = await browser.newPage({ viewport: { width: 1100, height: 720 }, deviceScaleFactor: 1.5 });
await page.goto(`http://127.0.0.1:${port}/index.html`, { waitUntil: "networkidle" });
await page.waitForTimeout(Number(process.env.SHOT_WAIT || 1200));
if (process.env.SHOT_CLICK) {
  await page.click(process.env.SHOT_CLICK).catch(() => {});
  await page.waitForTimeout(800);
}
await page.screenshot({ path: join(root, "docs", process.env.SHOT_NAME || "shot.png"), fullPage: false });
await browser.close();
server.close();
console.log("screenshot ok");
