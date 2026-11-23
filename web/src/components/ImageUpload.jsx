import { useRef, useState } from "react";

const PLATE_TYPE_LABELS = {
  o_to: "Ô tô",
  xe_may: "Xe máy",
  xe_may_dien: "Xe máy điện",
  quan_doi: "Quân đội",
  ngoai_giao: "Ngoại giao",
  unknown: "Không xác định",
};

const PLATE_TYPE_STYLES = {
  o_to: "bg-orange-500",
  xe_may: "bg-green-600",
  xe_may_dien: "bg-purple-600",
  quan_doi: "bg-red-600",
  ngoai_giao: "bg-yellow-500",
  unknown: "bg-slate-500",
};

export default function ImageUpload({ onSelect, disabled = false }) {
  const inputRef = useRef(null);
  const [preview, setPreview] = useState(null);
  const [dragging, setDragging] = useState(false);

  const handleFile = (file) => {
    if (disabled || !file || !file.type.startsWith("image/")) return;
    setPreview(URL.createObjectURL(file));
    onSelect?.(file);
  };

  return (
    <div>
      <div
        onClick={() => !disabled && inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFile(e.dataTransfer.files?.[0]);
        }}
        className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 transition
          ${disabled ? "cursor-not-allowed opacity-50" : "cursor-pointer"}
          ${dragging ? "border-primary-400 bg-dark-600" : "border-dark-500 bg-dark-700 hover:border-primary-500"}`}
      >
        <span className="text-4xl">🖼️</span>
        <p className="mt-2 text-sm text-slate-300">Kéo-thả ảnh vào đây hoặc <b>click để chọn</b></p>
        <p className="text-xs text-slate-500">Hỗ trợ JPG/PNG — ảnh ô tô, xe máy, xe máy điện</p>
      </div>
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        disabled={disabled}
        className="hidden"
        onChange={(e) => handleFile(e.target.files?.[0])}
      />
      {preview && (
        <img src={preview} alt="preview" className="mt-3 max-h-64 w-full rounded-lg object-contain bg-dark-600" />
      )}
    </div>
  );
}

export function PlateTypeBadge({ type }) {
  return (
    <span className={`rounded-full px-2 py-0.5 text-xs font-semibold text-white ${PLATE_TYPE_STYLES[type] || PLATE_TYPE_STYLES.unknown}`}>
      {PLATE_TYPE_LABELS[type] || type}
    </span>
  );
}
