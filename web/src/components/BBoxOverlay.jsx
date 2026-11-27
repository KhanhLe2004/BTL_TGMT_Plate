import { PlateTypeBadge } from "./ImageUpload.jsx";

const BOX_COLORS = {
  o_to: "#fb923c",
  xe_may: "#16a34a",
  xe_may_dien: "#9333ea",
  quan_doi: "#dc2626",
  ngoai_giao: "#eab308",
  unknown: "#94a3b8",
};

/** Hiển thị ảnh + vẽ bounding box dạng overlay SVG theo % toạ độ. */
export default function BBoxOverlay({ imageUrl, width, height, plates }) {
  return (
    <div className="relative inline-block overflow-hidden rounded-xl border border-dark-500 bg-dark-600">
      <img src={imageUrl} alt="result" className="max-h-[480px] max-w-full object-contain" />
      {plates && width && height && (
        <svg
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="none"
          className="pointer-events-none absolute inset-0 h-full w-full"
        >
          {plates.map((p, i) => {
            const [x1, y1, x2, y2] = p.bbox;
            const color = BOX_COLORS[p.plate_type] || BOX_COLORS.unknown;
            return (
              <rect
                key={i}
                x={x1}
                y={y1}
                width={Math.max(x2 - x1, 2)}
                height={Math.max(y2 - y1, 2)}
                fill="none"
                stroke={color}
                strokeWidth={2}
                vectorEffect="non-scaling-stroke"
              />
            );
          })}
        </svg>
      )}
    </div>
  );
}

/* Badge màu nền biển: trắng/vàng/xanh/đỏ */
const PLATE_COLOR_META = {
  white: { dot: "bg-slate-100", text: "Cá nhân", full: "Biển trắng — xe cá nhân" },
  yellow: { dot: "bg-yellow-400", text: "Kinh doanh", full: "Biển vàng — xe kinh doanh" },
  blue: { dot: "bg-blue-500", text: "Cơ quan NN", full: "Biển xanh — cơ quan nhà nước" },
  red: { dot: "bg-red-500", text: "Quân đội", full: "Biển đỏ — quân đội" },
  unknown: { dot: "bg-slate-500", text: "?", full: "Không xác định màu biển" },
};

export function PlateColorBadge({ color, label }) {
  const meta = PLATE_COLOR_META[color] || PLATE_COLOR_META.unknown;
  return (
    <span
      title={label || meta.full}
      className="inline-flex items-center gap-1.5 rounded-full border border-dark-500 bg-dark-600 px-2 py-0.5 text-xs font-semibold text-slate-200"
    >
      <span className={`h-2.5 w-2.5 rounded-full ${meta.dot}`} />
      {meta.text}
    </span>
  );
}

/* Ghi chú kỹ thuật không hiển thị trên giao diện demo. */
const HIDDEN_PLATE_NOTES = new Set(["xe máy 4 số cũ (ngữ cảnh phương tiện)"]);

function visiblePlateNote(note) {
  if (!note) return "";
  return note
    .split(";")
    .map((part) => part.trim())
    .filter((part) => part && !HIDDEN_PLATE_NOTES.has(part))
    .join("; ");
}

/** Card kết quả từng biển số đã đọc. */
export function PlateResultList({ plates }) {
  if (!plates?.length) {
    return <p className="rounded-lg bg-amber-500/10 p-3 text-sm text-amber-400">⚠️ Không phát hiện biển số nào trong ảnh.</p>;
  }
  return (
    <div className="space-y-2">
      {plates.map((p, i) => {
        const note = visiblePlateNote(p.note);
        return (
        <div key={i} className="rounded-lg border border-dark-500 bg-dark-700 p-3">
          <div className="flex items-start gap-3">
            {/* Ảnh CROP biển số */}
            {p.crop_image && (
              <a href={p.crop_image} target="_blank" rel="noreferrer" className="shrink-0">
                <img
                  src={p.crop_image}
                  alt={`crop-${i}`}
                  className="h-20 w-28 rounded-md border-2 border-dark-500 bg-white object-contain"
                  title="Ảnh crop biển số (click để xem lớn)"
                />
              </a>
            )}
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className={`text-xl font-bold tracking-wider ${p.is_valid ? "text-primary-400" : "text-amber-400"}`}>
                  {p.plate_text || (p.ocr_skipped ? "—" : p.plate_text)}
                </span>
                <div className="flex items-center gap-1.5">
                  <PlateColorBadge color={p.plate_color} label={p.plate_color_label} />
                  <PlateTypeBadge type={p.plate_type} />
                  {p.ocr_skipped && (
                    <span className="rounded-full bg-slate-600 px-2 py-0.5 text-xs font-semibold text-slate-100">
                      Bỏ OCR
                    </span>
                  )}
                </div>
              </div>
              {note && (
                <p className="mt-0.5 text-[11px] italic text-primary-400/80">🔧 {note}</p>
              )}
              <div className="mt-2 grid grid-cols-2 gap-2 text-xs text-slate-400 sm:grid-cols-4">
                <div>OCR thô: <b className="text-slate-200">{p.raw_text || "—"}</b></div>
                <div>Conf OCR: <b className="text-slate-200">{(p.confidence * 100).toFixed(1)}%</b></div>
                <div>Conf detect: <b className="text-slate-200">{(p.detect_confidence * 100).toFixed(1)}%</b></div>
                <div>Định dạng VN: <b className={p.is_valid ? "text-green-400" : "text-amber-400"}>{p.is_valid ? "✓ Hợp lệ" : "✗ Không"}</b></div>
              </div>
              {p.char_confidences?.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1">
                  {p.raw_text.split("").map((c, j) => (
                    <span
                      key={j}
                      title={`${(p.char_confidences[j] * 100).toFixed(1)}%`}
                      className="rounded bg-dark-600 px-1.5 py-0.5 text-xs font-mono text-slate-200"
                      style={{ opacity: 0.5 + (p.char_confidences[j] || 0) * 0.5 }}
                    >
                      {c}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
        );
      })}
    </div>
  );
}
