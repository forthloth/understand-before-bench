// Exercise the same export both offline and on a host that ignores HTTP Range.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {join} from "node:path";
import {pathToFileURL} from "node:url";

const root = process.argv[2];
if (!root) throw Error("Usage: node tools/check-comparison.mjs <comparison-directory>");
const {fps, frames} = JSON.parse(readFileSync(join(root, "h3/config.json"), "utf8"));
const {chromium} = await import(process.env.PLAYWRIGHT_MODULE || "playwright");
const browser = await chromium.launch({executablePath: process.env.CHROME_BIN});
const origin = "https://benchmark.invalid";
try {
  for (const offline of [true, false]) {
    const page = await browser.newPage({offline});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    if (!offline) {
      await page.route("**/*", route => {
        const url = new URL(route.request().url());
        if (url.origin !== origin || !/^\/(index\.html|(\w+\/)?\w+\.mp4)$/.test(url.pathname))
          return route.abort();
        return route.fulfill({status: 200, path: join(root, url.pathname)});
      });
    }
    await page.goto(offline ? pathToFileURL(join(root, "index.html")).href : `${origin}/index.html`);
    const aligned = frame => page.waitForFunction(({frame, fps}) => {
      const videos = [...document.querySelectorAll("video")];
      return videos.length === 4 && !document.querySelector("#play").disabled &&
        videos.every(v => v.readyState >= 2 && v.paused && !v.seeking && Math.floor(v.currentTime * fps) === frame);
    }, {frame, fps});
    await aligned(0);
    const middle = Math.floor((frames - 1) / 2);
    await page.locator('input[type="range"]').fill(String(middle));
    await aligned(middle);
    for (const lane of ["seg_b", "seg_a", "rgb"]) {
      await page.locator(`[data-lane=${lane}]`).click();
      await aligned(middle);
      if (frames > 1) {
        await page.locator("#next").click();
        await aligned(middle + 1);
        await page.locator("#prev").click();
        await aligned(middle);
      }
    }
    assert.deepEqual(errors, []);
    assert.equal(await page.locator("#error").textContent(), "");
    console.log(`${offline ? "Offline" : "HTTP 200"}: all lanes aligned at frame ${middle}`);
    await page.close();
  }
} finally {
  await browser.close();
}
