import { expect, test, type Page } from "@playwright/test";
import path from "node:path";

/**
 * Full workflow against the REAL backend + model (no mocks):
 * upload -> index -> observe progress -> text search -> review results -> play segment
 * -> image search -> filters -> analytics -> re-index -> delete.
 * Requires the server started by playwright.config.ts (isolated VV_DATA_DIR).
 */
const VIDEO = process.env.VV_E2E_VIDEO ?? path.resolve(process.cwd(), "../mall 2.mp4");
const IMAGE = process.env.VV_E2E_IMAGE ?? "";
const artifact = (name: string) => path.join(process.env.VV_E2E_ARTIFACTS ?? "test-results", name);

async function waitSearchable(page: Page) {
  await expect(page.getByTestId("video-card").first().getByText("Searchable")).toBeVisible({ timeout: 180_000 });
}

test.describe.configure({ mode: "serial" });

test("complete user workflow", async ({ page }) => {
  test.setTimeout(420_000);
  const consoleErrors: string[] = [];
  page.on("console", (m) => m.type() === "error" && consoleErrors.push(m.text()));

  // 1. Library, empty state + upload
  await page.goto("/library");
  await expect(page.getByRole("heading", { name: "Video Library" })).toBeVisible();
  await page.getByTestId("upload-input").setInputFiles(VIDEO);
  const settings = page.getByRole("dialog");
  await expect(settings).toBeVisible();
  await expect(settings.getByLabel("Preset")).toHaveValue("Balanced");
  await settings.getByLabel("Preset").selectOption("High Detail");
  await expect(settings.getByLabel("Frame interval")).toHaveValue("0.5");
  await expect(settings.getByRole("checkbox")).not.toBeChecked();
  await settings.getByLabel("Frame interval").selectOption("1");
  await page.screenshot({ path: artifact("00-index-settings.png") });
  await settings.getByRole("button", { name: "Upload and index" }).click();
  await expect(page.getByText(/Uploaded — indexing started|Already in library/)).toBeVisible({ timeout: 60_000 });

  // 2. Observe indexing progress then completion
  const card = page.getByTestId("video-card").first();
  await expect(card).toBeVisible();
  await waitSearchable(page);
  await expect(card.getByText(/indexed frames/)).toBeVisible();
  await expect(card.getByTestId("active-sampling")).toContainText("Fixed · 1 s · pHash off");
  await page.screenshot({ path: artifact("01-library.png"), fullPage: true });

  // 3. Text search
  await page.getByRole("link", { name: "Search" }).click();
  await page.getByLabel("Search query").fill("people riding an escalator");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  const results = page.getByTestId("results");
  await expect(results.locator("li").first()).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText(/segments? ·/)).toBeVisible();
  await expect(page.getByText(/Ranked candidates for/)).toBeVisible();
  await page.screenshot({ path: artifact("02-search.png"), fullPage: true });

  // 4. Negative query -> explicit no-match state (not an error)
  await page.getByLabel("Search mode").selectOption("strict");
  await page.getByLabel("Search query").fill("a polar bear swimming under arctic ice");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.getByText("No confident match")).toBeVisible({ timeout: 30_000 });

  // 5. Positive again, then play the first segment in Explorer
  await page.getByLabel("Search mode").selectOption("ranked");
  await page.getByLabel("Search query").fill("people riding an escalator");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(results.locator("li").first()).toBeVisible({ timeout: 30_000 });
  await results.getByRole("button", { name: "Play segment" }).first().click();
  await expect(page).toHaveURL(/\/explorer\/vid_[0-9a-f]{16}\?t=/);
  await expect(page.getByTestId("active-segment")).toBeVisible();
  const player = page.getByTestId("player");
  await expect
    .poll(async () => player.evaluate((v: HTMLVideoElement) => v.readyState), { timeout: 30_000 })
    .toBeGreaterThanOrEqual(1);
  const url = new URL(page.url());
  const t = Number(url.searchParams.get("t"));
  await expect
    .poll(async () => player.evaluate((v: HTMLVideoElement) => v.currentTime), { timeout: 15_000 })
    .toBeGreaterThanOrEqual(Math.max(0, t - 0.5));
  // timeline marker click seeks
  const markers = page.getByTestId("timeline").getByRole("button");
  expect(await markers.count()).toBeGreaterThan(0);
  await markers.first().click();
  await page.screenshot({ path: artifact("03-explorer.png"), fullPage: true });

  // 6. Image search with filters (video filter + time range)
  await page.getByRole("link", { name: "Search" }).click();
  await page.getByRole("tab", { name: "Image" }).click();
  if (IMAGE) {
    await page.getByTestId("image-input").setInputFiles(IMAGE);
  } else {
    // use a poster frame from the app itself as a reference image
    const vid = url.pathname.split("/").pop();
    const buf = await (await page.request.get(`/api/videos/${vid}/poster`)).body();
    await page.getByTestId("image-input").setInputFiles({ name: "reference.jpg", mimeType: "image/jpeg", buffer: buf });
  }
  await page.getByRole("button", { name: /Filters/ }).click();
  await page.locator("fieldset").first().getByRole("button").first().click();
  await page.getByLabel("From second").fill("0");
  await page.getByLabel("To second").fill("10");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.getByText("Image query")).toBeVisible({ timeout: 30_000 });
  const first = page.getByTestId("results").locator("li").first();
  await expect(first).toBeVisible();
  // the row renders the time range twice (mobile/desktop layouts); check the visible one
  await expect(first.getByText(/^0:0\d\.\d/).filter({ visible: true }).first()).toBeVisible(); // starts within 0-10 s
  await page.screenshot({ path: artifact("04-image-search.png"), fullPage: true });

  // 7. Analytics shows real numbers
  await page.getByRole("link", { name: "Analytics" }).click();
  await expect(page.getByText("Videos indexed")).toBeVisible();
  await expect(page.getByText(/Searches/)).toBeVisible();
  await page.screenshot({ path: artifact("05-analytics.png"), fullPage: true });

  // 8. Re-index, then delete
  await page.getByRole("link", { name: "Library" }).click();
  await card.getByRole("button", { name: "Re-index" }).click();
  await expect(settings.getByRole("checkbox")).not.toBeChecked();
  await settings.getByLabel("Preset").selectOption("Adaptive");
  await expect(settings.getByRole("checkbox")).toBeChecked();
  const reindex = page.waitForResponse((r) => r.request().method() === "POST" && r.url().endsWith("/index"));
  await settings.getByRole("button", { name: "Start indexing" }).click();
  const job = await (await reindex).json();
  expect(job.status).toBe("queued");
  await waitSearchable(page);
  await expect(card.getByTestId("active-sampling")).toContainText("Adaptive · 2 s · pHash on");
  const detail = await (await page.request.get(`/api/videos/${job.video_id}`)).json();
  expect(detail.generations.some((g: { status: string }) => g.status === "superseded")).toBe(true);
  await card.getByRole("button", { name: "Delete" }).click();
  await card.getByRole("button", { name: "Confirm delete" }).click();
  await expect(page.getByText("No videos yet")).toBeVisible({ timeout: 15_000 });

  expect(consoleErrors.filter((e) => !/Failed to load resource/.test(e))).toEqual([]);
});

test("responsive layout on a phone viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const p of ["/library", "/search", "/explorer", "/analytics"]) {
    await page.goto(p);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow, `horizontal overflow on ${p}`).toBeLessThanOrEqual(1);
  }
  await page.goto("/library");
  await page.getByTestId("upload-input").setInputFiles(VIDEO);
  const settings = page.getByRole("dialog");
  await expect(settings.getByRole("button", { name: "Upload and index" })).toBeInViewport();
  await settings.getByLabel("Preset").selectOption("Storage Efficient");
  await expect(settings.getByLabel("Frame interval")).toHaveValue("5");
  await page.screenshot({ path: artifact("07-mobile-settings.png") });
  await page.keyboard.press("Escape");
  await expect(settings).not.toBeVisible();
  await page.goto("/search");
  await page.screenshot({ path: artifact("06-mobile-search.png"), fullPage: true });
});
