/**
 * Typed helpers for calling the backend API.
 * All paths are relative ("/api/..."), so they go through the Next.js proxy.
 */

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public body?: unknown,
  ) {
    super(message);
  }
}

/** Turn FastAPI's error body into one readable sentence. */
function errorMessage(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    // Pydantic validation errors: [{loc: [...], msg: "..."}]
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => {
        const field = d.loc?.filter((x) => x !== "body").join(".");
        return field ? `${field}: ${d.msg}` : d.msg;
      })
      .join("; ");
  }
  if (status === 0) return "Network error: the server could not be reached.";
  // The gateway answers 502/504 when the backend container is down or restarting.
  if (status === 502 || status === 504) return "The backend server is not responding (it may be starting up). Try again shortly.";
  if (status === 413) return "The upload is too large.";
  return `Request failed (${status}).`;
}

export type RequestOptions = {
  /** Give up after this many ms (AI calls), with a clear "timed out" message. */
  timeoutMs?: number;
};

async function request<T>(method: string, path: string, body?: unknown, opts: RequestOptions = {}): Promise<T> {
  let res: Response;
  const ctrl = opts.timeoutMs ? new AbortController() : null;
  const timer = ctrl ? setTimeout(() => ctrl.abort(), opts.timeoutMs) : undefined;
  try {
    res = await fetch(path, {
      method,
      cache: "no-store",
      signal: ctrl?.signal,
      headers: body !== undefined && !(body instanceof FormData) ? { "Content-Type": "application/json" } : undefined,
      body: body === undefined ? undefined : body instanceof FormData ? body : JSON.stringify(body),
    });
  } catch {
    if (ctrl?.signal.aborted)
      throw new ApiError(0, `No answer after ${Math.round(opts.timeoutMs! / 1000)} s; the server may be overloaded. Try again.`);
    throw new ApiError(0, errorMessage(0, null));
  } finally {
    clearTimeout(timer);
  }
  if (res.status === 204) return undefined as T;
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(res.status, errorMessage(res.status, data), data);
  return data as T;
}

export const api = {
  get: <T>(path: string) => request<T>("GET", path),
  post: <T>(path: string, body?: unknown, opts?: RequestOptions) => request<T>("POST", path, body, opts),
  patch: <T>(path: string, body: unknown) => request<T>("PATCH", path, body),
  put: <T>(path: string, body: unknown) => request<T>("PUT", path, body),
  delete: (path: string) => request<void>("DELETE", path),
};

/**
 * Upload with progress reporting. fetch() can't report upload progress, so
 * this uses XMLHttpRequest.
 */
export function uploadWithProgress<T>(
  path: string,
  form: FormData,
  onProgress: (loadedBytes: number) => void,
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", path);
    xhr.upload.onprogress = (e) => onProgress(e.loaded);
    xhr.onload = () => {
      let data: unknown = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        /* non-JSON error page */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data as T);
      else reject(new ApiError(xhr.status, errorMessage(xhr.status, data), data));
    };
    xhr.onerror = () => reject(new ApiError(0, errorMessage(0, null)));
    xhr.send(form);
  });
}
