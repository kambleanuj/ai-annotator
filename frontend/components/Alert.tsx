/** Inline error / success message with an optional dismiss button. */
export default function Alert({
  kind = "error",
  children,
  onClose,
}: {
  kind?: "error" | "success" | "info";
  children: React.ReactNode;
  onClose?: () => void;
}) {
  const style = {
    error: "bg-red-50 text-red-800 border-red-200",
    success: "bg-emerald-50 text-emerald-800 border-emerald-200",
    info: "bg-sky-50 text-sky-800 border-sky-200",
  }[kind];
  return (
    <div role={kind === "error" ? "alert" : "status"} className={`flex items-start gap-3 rounded border px-3 py-2 text-sm ${style}`}>
      <div className="flex-1">{children}</div>
      {onClose && (
        <button onClick={onClose} className="opacity-60 hover:opacity-100" aria-label="Dismiss">
          ✕
        </button>
      )}
    </div>
  );
}
