import { useState } from "react";
import TestPage from "./pages/TestPage.jsx";
import ComparePage from "./pages/ComparePage.jsx";
import HistoryPage from "./pages/HistoryPage.jsx";

const TABS = [
  { id: "test", label: "🧪 Test", component: TestPage },
  { id: "compare", label: "⚔️ So sánh", component: ComparePage },
  { id: "history", label: "📜 Lịch sử", component: HistoryPage },
];

export default function App() {
  const [tab, setTab] = useState("test");
  const [historyKey, setHistoryKey] = useState(0);
  const Page = TABS.find((t) => t.id === tab)?.component;

  return (
    <div className="min-h-screen bg-dark-800 text-slate-100">
      <header className="border-b border-dark-600 bg-dark-700">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4">
          <div>
            <h1 className="text-xl font-bold text-primary-400">🚗 Nhận diện biển số xe Việt Nam</h1>
            <p className="text-xs text-slate-400">
              3 Detector (YOLOv8n · YOLOv11s · RetinaNet) × 3 OCR (PaddleOCR · CRNN · VietOCR) — ô tô, xe máy, xe máy điện
            </p>
          </div>
          <nav className="flex gap-1 rounded-xl bg-dark-800 p-1">
            {TABS.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`rounded-lg px-4 py-2 text-sm font-semibold transition ${
                  tab === t.id ? "bg-primary-500 text-white" : "text-slate-400 hover:text-white"
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6">
        <Page onPredicted={() => setHistoryKey((k) => k + 1)} />
      </main>

      <footer className="border-t border-dark-600 py-4 text-center text-xs text-slate-500">
        BTL — Nhận diện biển số xe Việt Nam · FastAPI + React + PyTorch
      </footer>
    </div>
  );
}
