import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backend = "http://127.0.0.1:8000";

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // Keep the browser on one origin for the Strict session cookie.
    proxy: {
      "/api/": backend,
      "/health": backend,
      "/ready": backend,
    },
  },
});
