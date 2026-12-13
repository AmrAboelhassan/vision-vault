import { defineConfig } from "@playwright/test";
import path from "node:path";

const root = process.env.VV_ROOT ?? "D:/VisionVault";
const port = Number(process.env.VV_E2E_PORT ?? 8799);
const artifacts = process.env.VV_E2E_ARTIFACTS ?? "test-results";

export default defineConfig({
  testDir: "./e2e",
  timeout: 420_000,
  outputDir: path.join(artifacts, "traces"),
  reporter: [["list"], ["json", { outputFile: path.join(artifacts, "results.json") }]],
  use: { baseURL: `http://127.0.0.1:${port}`, viewport: { width: 1440, height: 900 }, trace: "retain-on-failure",
    channel: process.env.VV_E2E_CHANNEL, },
  webServer: {
    // Isolated, throw-away data dir so the test never touches the user's library.
    command: `"${root}/envs/v2/Scripts/python.exe" -m vision_vault serve --port ${port}`,
    url: `http://127.0.0.1:${port}/api/ready`,
    timeout: 240_000,
    reuseExistingServer: false,
    env: {
      PYTHONPATH: path.resolve(process.cwd(), "../backend"),
      HF_HOME: `${root}/hf-cache`,
      HF_HUB_CACHE: `${root}/hf-cache/hub`,
      HF_HUB_OFFLINE: "1",
      TRANSFORMERS_OFFLINE: "1",
      VV_DATA_DIR: process.env.VV_E2E_DATA ?? `${root}/e2e-data-${Date.now()}`,
    },
  },
});
