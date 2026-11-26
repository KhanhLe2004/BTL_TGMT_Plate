import { useState } from "react";
import { compare } from "../api.js";
import ImageUpload from "../components/ImageUpload.jsx";
import { PlateTypeBadge } from "../components/ImageUpload.jsx";

export default function ComparePage() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const run = async () => {
    if (!file) return setError("Vui lòng chọn ảnh trước!");
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await compare(file));
    } catch (e) {
      setError(e.response?.data?.detail || e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="mx-auto max-w-2xl space-y-4">
        <ImageUpload onSelect={setFile} disabled={loading} />
        <button
          onClick={run}
          disabled={loading || !file}
          className="w-full rounded-xl bg-primary-500 py-3 font-bold text-white transition hover:bg-primary-600 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {loading ? "⏳ Đang chạy 9 tổ hợp..." : "⚔️ So sánh 3 Detector × 3 OCR"}
        </button>
        {error && <p className="rounded-lg bg-red-500/10 p-3 text-sm text-red-400">{error}</p>}
      </div>

      {result && (
        <>
          <div>
            <h3 className="mb-2 font-semibold">
              🖼️ Lưới so sánh — viền <span className="text-green-400">XANH</span> = đọc hợp lệ,{" "}
              <span className="text-red-400">ĐỎ</span> = không hợp lệ
            </h3>
            <img
              src={result.grid_image}
              alt="compare grid"
              className="w-full rounded-xl border border-dark-500 bg-dark-600"
            />
          </div>

          <div className="overflow-x-auto rounded-xl border border-dark-500 bg-dark-700 p-4">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-dark-500 text-xs uppercase text-slate-400">
                  <th className="p-2">Detector</th>
                  <th className="p-2">OCR</th>
                  <th className="p-2">Biển số đọc được</th>
                  <th className="p-2">Loại xe</th>
                  <th className="p-2">Thời gian</th>
                </tr>
              </thead>
              <tbody>
                {result.combinations.map((c, i) => (
                  <tr key={i} className="border-b border-dark-600 align-top">
                    <td className="p-2 font-mono">{c.detector}</td>
                    <td className="p-2 font-mono">{c.ocr}</td>
                    <td className="p-2">
                      {c.plates.length === 0 ? (
                        <span className="text-slate-500">—</span>
                      ) : (
                        c.plates.map((p, j) => (
                          <span key={j} className={`mr-2 font-mono font-bold ${p.is_valid ? "text-green-400" : "text-red-400"}`}>
                            {p.plate_text || (p.ocr_skipped ? "(bỏ OCR)" : "—")}
                          </span>
                        ))
                      )}
                    </td>
                    <td className="p-2">
                      {c.plates.map((p, j) => (
                        <span key={j} className="mr-1">
                          <PlateTypeBadge type={p.plate_type} />
                        </span>
                      ))}
                    </td>
                    <td className="whitespace-nowrap p-2 text-xs text-slate-400">{c.total_time_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
