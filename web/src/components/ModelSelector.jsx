const DETECTOR_NAMES = {
  yolov8n: "YOLOv8n (baseline)",
  yolov11s: "YOLOv11s (fine-tune)",
  retinanet: "RetinaNet (tự build)",
};

const OCR_NAMES = {
  paddleocr: "PaddleOCR (zero-shot)",
  crnn: "CRNN (tự build)",
  vietocr: "VietOCR (fine-tune)",
  parseq: "PARSeq (fine-tune)",
};

export default function ModelSelector({ models, detector, ocr, onDetector, onOcr, showOcr = true, disabled = false }) {
  const detectors = models?.detectors || [];
  const ocrs = models?.ocr || [];

  return (
    <div className="grid gap-3 sm:grid-cols-2">
      <div>
        <label className="mb-1 block text-sm font-medium text-slate-300">🔍 Mô hình Detection</label>
        <select
          value={detector}
          disabled={disabled}
          onChange={(e) => onDetector(e.target.value)}
          className="w-full rounded-lg border border-dark-500 bg-dark-700 px-3 py-2 text-sm focus:border-primary-400 focus:outline-none disabled:opacity-50"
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
            disabled={disabled}
            onChange={(e) => onOcr(e.target.value)}
            className="w-full rounded-lg border border-dark-500 bg-dark-700 px-3 py-2 text-sm focus:border-primary-400 focus:outline-none disabled:opacity-50"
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
