import { defineConfig } from "@playwright/test";

const baseURL = "http://127.0.0.1:4173";

export default defineConfig({
  testDir: "./tests",
  use: { baseURL },
  webServer: {
    command: "npm run serve -- --host 127.0.0.1 --port 4173 --no-open",
    url: `${baseURL}/evalsense/guide`,
  },
});
