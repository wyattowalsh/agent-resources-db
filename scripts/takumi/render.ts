/**
 * Render README & Open Graph social preview assets with Takumi (https://takumi.kane.tw/).
 *
 * Usage:
 *   bun add -d takumi-js
 *   bun run scripts/takumi/render.ts
 */
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { render } from "takumi-js";

const root = resolve(import.meta.dir, "../..");
const heroHtml = await readFile(resolve(import.meta.dir, "hero-banner.html"), "utf-8");

const heroPng = await render(heroHtml, { width: 1280, height: 400, format: "png" });
await writeFile(resolve(root, "assets/readme-hero.png"), heroPng);

const ogPng = await render(heroHtml, { width: 1200, height: 630, format: "png" });
await writeFile(resolve(root, "assets/og-social-card.png"), ogPng);

console.log("Rendered Takumi assets -> assets/readme-hero.png & assets/og-social-card.png");
