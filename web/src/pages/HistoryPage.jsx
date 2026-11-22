import { useState } from "react";
import HistoryTable from "../components/HistoryTable.jsx";

export default function HistoryPage() {
  const [refreshKey, setRefreshKey] = useState(0);
  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-bold">📜 Lịch sử nhận diện</h2>
        <button
          onClick={() => setRefreshKey((k) => k + 1)}
          className="rounded-lg border border-dark-500 px-3 py-1.5 text-xs hover:bg-dark-600"
        >
          🔄 Làm mới
        </button>
      </div>
      <HistoryTable refreshKey={refreshKey} />
    </div>
  );
}
