const DETECTOR_NAMES = {
  yolov8n: "YOLOv8n (baseline)",
  yolov11s: "YOLOv11s (fine-tune)",
  retinanet: "RetinaNet (tự build)",
};

const OCR_NAMES = {
  paddleocr: "PaddleOCR PP-OCRv4 (baseline)",
  crnn: "CRNN (tự build)",
  vietocr: "VietOCR (fine-tune)",
};

export default function ModelSelector({ models, detector, ocr, onDetector, onOcr, showOcr = true }) {
  const detectors = models?.detectors || [];
  const ocrs = models?.ocr || [];

  return (
    <div className="grid gap-3 sm:grid-cols-2">
      <div>
        <label className="mb-1 block text-sm font-medium text-slate-300">🔍 Mô hình Detection</label>
        <select
          value={detector}
          onChange={(e) => onDetector(e.target.value)}
          className="w-full rounded-lg border border-dark-500 bg-dark-700 px-3 py-2 text-sm focus:border-primary-400 focus:outline-none"
        >
          {detectors.map((d) => (
            <option key={d.name} value={d.name} disabled={!d.ready}>
              {DETECTOR_NAMES[d.name] || d.name}
              {d.ready ? "" : " (chưa train)"}
            </option>
          ))}
        </select>
      </div>
      {showOcr && (
        <div>
          <label className="mb-1 block text-sm font-medium text-slate-300">🔤 Mô hình OCR</label>
          <select
            value={ocr}
            onChange={(e) => onOcr(e.target.value)}
            className="w-full rounded-lg border border-dark-500 bg-dark-700 px-3 py-2 text-sm focus:border-primary-400 focus:outline-none"
          >
            {ocrs.map((o) => (
              <option key={o.name} value={o.name} disabled={!o.ready}>
                {OCR_NAMES[o.name] || o.name}
                {o.ready ? "" : " (chưa train)"}
              </option>
            ))}
          </select>
        </div>
      )}
    </div>
  );
}
