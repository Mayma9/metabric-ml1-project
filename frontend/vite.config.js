import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true }, // the only port that the API accepts (configs/config.yaml)
  test: { environment: 'jsdom', globals: true },
})
