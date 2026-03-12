import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        background: "#FAF9F6",
        surface: "#FFFFFF",
        brand: "#00205B",
        ink: "#121212",
        muted: "#888888",
      },
      boxShadow: {
        manual: "0 4px 30px rgba(0, 32, 91, 0.06)",
        bubble: "0 4px 16px rgba(0, 32, 91, 0.04)",
      },
      fontFamily: {
        body: ["var(--font-body)", "system-ui", "sans-serif"],
        title: ["var(--font-body)", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};

export default config;
