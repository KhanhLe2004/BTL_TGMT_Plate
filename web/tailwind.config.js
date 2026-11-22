/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        primary: { 400: "#38bdf8", 500: "#0ea5e9", 600: "#0284c7" },
        dark: { 800: "#0f172a", 700: "#1e293b", 600: "#334155", 500: "#475569" },
      },
    },
  },
  plugins: [],
};
