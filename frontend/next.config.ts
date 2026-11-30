import type { NextConfig } from "next";

/**
 * In Docker, the nginx gateway (gateway/nginx.conf) sends /api/* to the
 * backend, so the frontend needs no proxy of its own.
 *
 * For local development without Docker (`npm run dev`), this rewrite forwards
 * /api/* to a backend on BACKEND_URL (default http://localhost:8000). It is
 * not used in production builds. (Next's rewrites cap bodies at 10 MB, which
 * is fine for development.)
 */
const nextConfig: NextConfig = {
  // Produces a minimal self-contained server in .next/standalone for Docker.
  output: "standalone",
  async rewrites() {
    if (process.env.NODE_ENV !== "development") return [];
    const backend = process.env.BACKEND_URL ?? "http://localhost:8000";
    return [{ source: "/api/:path*", destination: `${backend}/api/:path*` }];
  },
};

export default nextConfig;
