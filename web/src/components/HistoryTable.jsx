import { useEffect, useState } from "react";
import { getHistory } from "../api.js";

export default function HistoryTable({ refreshKey }) {
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    getHistory(100)
      .then(setRows)
      .catch((e) => setError(e.response?.data?.detail || e.message))
      .finally(() => setLoading(false));
  }, [refreshKey]);

  const exportCsv = () => {
    const header = "Thời gian,Tên file,Detector,OCR,Biển số,Loại xe,Hợp lệ,Thời gian (ms)\n";
    const body = rows
      .map((r) => {
        const plates = JSON.parse(r.plates_json || "[]");
        return plates
          .map((p) =>
            [r.timestamp, r.filename, r.detector, r.ocr, p.plate_text, p.plate_type, p.is_valid, r.total_time_ms]
              .map((v) => `"${String(v).replaceAll('"', '""')}"`)
              .join(",")
          )
          .join("\n");
      })
      .filter(Boolean)
      .join("\n");
    const blob = new Blob(["\uFEFF" + header + body], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "lich_su_nhan_dien.csv";
    a.click();
  };

  return (
    <div className="rounded-xl border border-dark-500 bg-dark-700 p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="font-semibold">📜 Lịch sử dự đoán ({rows.length})</h3>
        <button
          onClick={exportCsv}
          className="rounded-lg bg-primary-500 px-3 py-1.5 text-xs font-semibold text-white hover:bg-primary-600"
        >
          ⬇ Export CSV
        </button>
      </div>
      {loading ? (
        <p className="text-sm text-slate-400">Đang tải...</p>
      ) : error ? (
        <p className="rounded-lg bg-red-500/10 p-3 text-sm text-red-400">
          Không tải được lịch sử: {error}
        </p>
      ) : rows.length === 0 ? (
        <p className="text-sm text-slate-400">Chưa có dự đoán nào — thử trang Test nhé!</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-dark-500 text-xs uppercase text-slate-400">
                <th className="p-2">Thời gian</th>
                <th className="p-2">Ảnh</th>
                <th className="p-2">Tổ hợp</th>
                <th className="p-2">Biển số đọc được</th>
                <th className="p-2">Kết quả</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const plates = JSON.parse(r.plates_json || "[]");
                return (
                  <tr key={r.id} className="border-b border-dark-600 align-top">
                    <td className="whitespace-nowrap p-2 text-xs text-slate-400">{r.timestamp}</td>
                    <td className="p-2">
                      <a href={r.annotated_image} target="_blank" rel="noreferrer">
                        <img src={r.annotated_image} alt={r.filename} className="h-12 w-20 rounded object-cover" />
                      </a>
                    </td>
                    <td className="p-2 text-xs">
                      {r.detector} + {r.ocr}
                      <br />
                      <span className="text-slate-500">{r.total_time_ms} ms</span>
                    </td>
                    <td className="p-2">
                      {plates.length === 0
                        ? "—"
                        : plates.map((p, i) => (
                            <div key={i} className="font-mono text-primary-400">
                              {p.plate_text}
                            </div>
                          ))}
                    </td>
                    <td className="p-2 text-xs">
                      {plates.length === 0 ? (
                        <span className="text-amber-400">Không tìm thấy</span>
                      ) : (
                        plates.map((p, i) => (
                          <span key={i} className={p.is_valid ? "text-green-400" : "text-amber-400"}>
                            {p.is_valid ? "✓" : "✗"} {(p.confidence * 100).toFixed(0)}%
                            <br />
                          </span>
                        ))
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
