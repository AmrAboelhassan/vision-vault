// Check the installed library in a real browser without uploading or modifying videos.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { createRequire } = require('node:module');
const { chromium, expect } = createRequire(path.resolve(__dirname, '../../frontend/package.json'))('@playwright/test');

async function main() {
  const [, , baseURL, artifacts, ...options] = process.argv;
  fs.mkdirSync(artifacts, { recursive: true });
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  const evidence = {};
  try {
    const page = await browser.newPage({ baseURL, viewport: { width: 1920, height: 910 } });
    await page.goto('/library');
    await expect(page.getByTestId('video-card')).toHaveCount(4);
    await expect(page.getByRole('link', { name: 'Library' })).toHaveAttribute('aria-current', 'page');
    await page.keyboard.press('Tab');
    await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(page.locator('main')).toBeFocused();
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: 'Upload video' }).click();
    assert.ok((await chooser).isMultiple());
    await page.screenshot({ path: path.join(artifacts, 'library.png') });
    const ready = await (await page.request.get('/api/ready')).json();
    assert.equal(ready.ready, true);
    evidence.ready = ready;
    const videos = (await (await page.request.get('/api/videos')).json()).videos;
    assert.ok(videos.every((v) => v.searchable));
    evidence.videos = videos.map((v) => ({ name: v.filename, generation: v.index.generation_id, vectors: v.index.n_vectors }));
    await page.getByRole('link', { name: 'Search' }).click();
    await page.getByRole('button', { name: /Filters/ }).click();
    await page.getByRole('button', { name: 'mall 3.mp4', exact: true }).click();
    await page.getByLabel('From second').fill('4');
    await page.getByLabel('To second').fill('12');

    async function textSearch(query) {
      await page.getByLabel('Search query').fill(query);
      const pending = page.waitForResponse((r) => r.url().endsWith('/api/search/text') && r.request().method() === 'POST');
      await page.getByRole('button', { name: 'Search', exact: true }).click();
      const response = await pending;
      assert.equal(response.status(), 200);
      return response.json();
    }

    const ranked = await textSearch('green shirt');
    assert.equal(ranked.policy, 'ranked');
    assert.ok(ranked.segments.length && ranked.segments.every((s) => s.filename === 'mall 3.mp4' && s.peak_t >= 4 && s.peak_t <= 12));
    evidence.filteredText = ranked;
    await expect(page.getByText(/Ranked candidates for/)).toBeVisible();
    const resultPreview = page.getByRole('button', { name: 'Play segment 1' }).locator('img');
    await expect.poll(() => resultPreview.evaluate((img) => img.naturalWidth)).toBeGreaterThan(0);
    await page.screenshot({ path: path.join(artifacts, 'filtered-green-shirt.png') });

    const first = ranked.segments[0];
    const frame = await page.request.get(`/api/thumbs/${first.thumb}`);
    assert.equal(frame.status(), 200);
    const stream = await page.request.get(`/api/videos/${first.video_id}/stream`, { headers: { Range: 'bytes=0-1023' } });
    assert.equal(stream.status(), 206);
    await page.getByRole('button', { name: 'Play segment', exact: true }).first().click();
    const player = page.getByTestId('player');
    await expect(page.getByTestId('active-segment')).toBeVisible();
    await expect.poll(() => player.evaluate((v) => v.readyState)).toBeGreaterThan(0);
    await expect.poll(() => player.evaluate((v) => v.currentTime)).toBeGreaterThanOrEqual(first.peak_t - 0.4);
    await player.evaluate((v) => v.play());
    const starting = await player.evaluate((v) => v.currentTime);
    await expect.poll(() => player.evaluate((v) => v.currentTime)).toBeGreaterThan(starting + 0.1);
    await player.evaluate((v) => v.pause());
    const timeline = page.getByRole('slider', { name: 'Timeline' });
    await timeline.focus();
    await timeline.press('Home');
    await expect.poll(() => player.evaluate((v) => v.currentTime)).toBeLessThan(0.5);
    await timeline.press('ArrowRight');
    await expect.poll(() => player.evaluate((v) => v.currentTime)).toBeGreaterThan(4.5);
    assert.equal(await player.evaluate((v) => v.paused), true);
    const marker = page.getByTestId('timeline').getByRole('button').first();
    await marker.click();
    evidence.playback = { seek: first.peak_t, afterMarker: await player.evaluate((v) => v.currentTime), rangeStatus: stream.status() };
    await page.screenshot({ path: path.join(artifacts, 'playback.png') });
    await page.getByRole('textbox', { name: 'Search within this video' }).fill('escalator');
    const localSearch = page.waitForResponse((r) => r.url().endsWith('/api/search/text') && r.request().method() === 'POST');
    await page.getByRole('button', { name: 'Find', exact: true }).click();
    const local = await (await localSearch).json();
    assert.ok(local.policy === 'ranked' && local.segments.length && local.segments.every((s) => s.video_id === first.video_id));

    await page.getByRole('link', { name: 'Search' }).click();
    await page.getByLabel('Search mode').selectOption('strict');
    const negative = await textSearch('an elephant in a forest');
    assert.equal(negative.policy, 'strict');
    assert.equal(negative.no_match, true);
    await expect(page.getByText('No confident match')).toBeVisible();
    evidence.negative = negative;

    await page.getByRole('tab', { name: 'Text' }).focus();
    await page.keyboard.press('ArrowRight');
    await expect(page.getByRole('tab', { name: 'Image' })).toBeFocused();
    await expect(page.getByRole('tab', { name: 'Image' })).toHaveAttribute('aria-selected', 'true');
    await page.keyboard.press('Tab');
    await expect(page.getByLabel('Reference image')).toBeFocused();
    await page.getByTestId('image-input').setInputFiles({ name: 'reference.jpg', mimeType: 'image/jpeg', buffer: await frame.body() });
    const pending = page.waitForResponse((r) => r.url().endsWith('/api/search/image') && r.request().method() === 'POST');
    await page.getByRole('button', { name: 'Search', exact: true }).click();
    const image = await (await pending).json();
    assert.equal(image.policy, 'strict');
    assert.equal(image.segments[0].video_id, first.video_id);
    await expect(page.getByText('Image query')).toBeVisible();
    evidence.image = image;
    await page.screenshot({ path: path.join(artifacts, 'image-search.png') });

    await page.getByRole('link', { name: 'Analytics' }).click();
    await expect(page.getByText('Videos indexed')).toBeVisible();
    const analytics = page.waitForResponse((r) => r.url().endsWith('/api/analytics'));
    await page.getByRole('button', { name: 'Refresh' }).click();
    assert.equal((await analytics).status(), 200);
    await page.screenshot({ path: path.join(artifacts, 'analytics.png') });

    evidence.desktop = [];
    for (const width of [1920, 1440, 1024]) {
      await page.setViewportSize({ width, height: 900 });
      for (const [name, heading] of [['Library', 'Video Library'], ['Search', 'Visual Search'],
        ['Explorer', 'Video Explorer'], ['Analytics', 'Analytics']]) {
        await page.getByRole('link', { name, exact: true }).click();
        await expect(page.getByRole('heading', { name: heading, exact: true })).toBeVisible();
        const sidebar = await page.getByRole('complementary', { name: 'Vision Vault navigation' }).evaluate((e) => {
          const rect = (el) => el.getBoundingClientRect().toJSON();
          return { rail: rect(e), brand: rect(e.querySelector('.app-brand')),
            links: [...e.querySelectorAll('nav a')].map(rect), footer: rect(e.querySelector('footer')) };
        });
        const { rail, brand, links, footer } = sidebar;
        for (const child of [brand, ...links, footer]) {
          assert.ok(child.x > rail.x && child.right < rail.right, `${name} sidebar overflow at ${width}px`);
        }
        assert.ok(brand.bottom < links[0].top && links[3].bottom < footer.top);
        assert.ok(footer.width > 170 && footer.height < 60);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth <= 1), `${name} page overflow at ${width}px`);
        evidence.desktop.push({ width, name, sidebar });
      }
    }
    if (!options.includes('--desktop-only')) {
      await page.setViewportSize({ width: 390, height: 844 });
      await page.getByRole('link', { name: 'Search' }).click();
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth <= 1));
      await page.screenshot({ path: path.join(artifacts, 'mobile.png') });
    }
    fs.writeFileSync(path.join(artifacts, 'live-verification.json'), JSON.stringify(evidence, null, 2));
    console.log('Verified live text and image search, filters, temporal groups, playback, strict no-match, library, analytics and layout.');
  } finally {
    await browser.close();
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
