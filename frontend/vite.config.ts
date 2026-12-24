import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// "npm run dev" serves the UI with hot reload and passes API calls on to
// scripts/dev.py. In production, FastAPI serves the built files itself.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/v1": "http://localhost:8000", "/ready": "http://localhost:8000" } },
});
