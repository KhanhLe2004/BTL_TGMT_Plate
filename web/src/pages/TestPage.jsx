import { useEffect, useState } from "react";
import { getModels, getSamples, predict } from "../api.js";
import ImageUpload from "../components/ImageUpload.jsx";
import ModelSelector from "../components/ModelSelector.jsx";
import BBoxOverlay, { PlateResultList } from "../components/BBoxOverlay.jsx";

function SampleGallery({ title, images }) {
  if (!images?.length) return null;
  return (
    <details className="rounded-xl border border-dark-500 bg-dark-700 p-4" open={false}>
      <summary className="cursor-pointer text-sm font-semibold text-slate-200">{title} ({images.length})</summary>
      <div className="mt-3 grid grid-cols-2 gap-2">
        {images.slice(0, 8).map((src) => (
          <a key={src} href={src} target="_blank" rel="noreferrer">
            <img src={src} alt={title} className="h-24 w-full rounded object-cover transition hover:opacity-80" />
          </a>
        ))}
      </div>
    </details>
  );
}

export default function TestPage() {
  const [models, setModels] = useState(null);
  const [samples, setSamples] = useState(null);
  const [file, setFile] = useState(null);
  const [detector, setDetector] = useState("yolov8n");
  const [ocr, setOcr] = useState("crnn");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    getModels()
      .then((m) => {
        setModels(m);
        // Ưu tiên model tốt nhất đã train sẵn
        const d = m.detectors.find((x) => x.name === "yolov11s" && x.ready) || m.detectors.find((x) => x.ready);
        const o = m.ocr.find((x) => x.name === "vietocr" && x.ready) || m.ocr.find((x) => x.ready);
        if (d) setDetector(d.name);
        if (o) setOcr(o.name);
      })
      .catch((e) => setError(e.response?.data?.detail || "Không tải được danh sách model — kiểm tra API."));
    getSamples().then(setSamples).catch(() => {});
  }, []);

  const run = async () => {
    if (!file) return setError("Vui lòng chọn ảnh trước!");
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await predict(file, detector, ocr);
      setResult(data);
    } catch (e) {
      setError(e.response?.data?.detail || e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="space-y-4">
          <ImageUpload onSelect={setFile} disabled={loading} />
          <ModelSelector models={models} detector={detector} ocr={ocr} onDetector={setDetector} onOcr={setOcr} disabled={loading} />
          <button
            onClick={run}
            disabled={loading || !file}
            className="w-full rounded-xl bg-primary-500 py-3 font-bold text-white transition hover:bg-primary-600 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {loading ? "⏳ Đang xử lý..." : "🚀 Nhận diện biển số"}
          </button>
          {error && <p className="rounded-lg bg-red-500/10 p-3 text-sm text-red-400">{error}</p>}
          {result && (
            <div className="rounded-xl border border-dark-500 bg-dark-700 p-4 text-xs text-slate-400">
              <div className="grid grid-cols-3 gap-2 text-center">
                <div>
                  <div className="text-lg font-bold text-slate-200">{result.detect_time_ms}</div>
                  <div>Detection (ms)</div>
                </div>
                <div>
                  <div className="text-lg font-bold text-slate-200">{result.ocr_time_ms}</div>
                  <div>OCR (ms)</div>
                </div>
                <div>
                  <div className="text-lg font-bold text-primary-400">{result.total_time_ms}</div>
                  <div>Tổng (ms)</div>
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="space-y-4">
          {result ? (
            <>
              <div>
                <h3 className="mb-2 font-semibold">🖼️ Kết quả ({result.detector} + {result.ocr})</h3>
                <BBoxOverlay
                  imageUrl={result.original_image || result.annotated_image}
                  width={result.image_width}
                  height={result.image_height}
                  plates={result.plates}
                />
              </div>
              <PlateResultList plates={result.plates} />
            </>
          ) : (
            <div className="rounded-xl border border-dashed border-dark-500 p-6 text-center text-sm text-slate-500">
              Kết quả sẽ hiển thị ở đây sau khi chạy nhận diện
            </div>
          )}
        </div>
      </div>

      {/* Ảnh mẫu đánh giá (sau khi train + đánh giá) */}
      {samples && (
        <div className="space-y-2">
          <h3 className="font-semibold">📊 Ảnh mẫu đánh giá (từ results/)</h3>
          <SampleGallery title="Quy trình xử lý ảnh từng bước (pipeline)" images={samples.pipeline} />
          <SampleGallery title="Biểu đồ đánh giá Detection" images={samples.evaluation?.detection} />
          <SampleGallery title="Biểu đồ đánh giá OCR" images={samples.evaluation?.ocr} />
          <SampleGallery title="Benchmark tốc độ" images={samples.evaluation?.benchmark} />
          <SampleGallery title="Ảnh nhận diện ĐÚNG (success cases)" images={samples.success_cases} />
          <SampleGallery title="Ảnh nhận diện SAI (error cases)" images={samples.error_cases} />
        </div>
      )}
    </div>
  );
}
