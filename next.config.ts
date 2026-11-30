import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async headers() {
    // app.py already sets these for /api/* responses from the FastAPI backend, but the
    // Next.js-served pages (the homepage itself) are a separate process and never got
    // them -- leaving the homepage iframeable by any third-party site. Scoped to just
    // frame-ancestors/X-Frame-Options/nosniff/referrer-policy rather than a full
    // script-src/style-src/media-src CSP, since this app plays audio from data: URIs and
    // loads Unsplash images -- a stricter policy risks silently breaking those without a
    // way to verify it live here.
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "X-Frame-Options", value: "SAMEORIGIN" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
          { key: "Content-Security-Policy", value: "frame-ancestors 'self'" },
        ],
      },
    ];
  },
  async rewrites() {
    if (process.env.NODE_ENV === "development") {
      const backendUrl = process.env.BACKEND_URL || "http://127.0.0.1:8000";
      return [
        {
          source: "/api/:path*",
          destination: `${backendUrl}/api/:path*`,
        },
      ];
    }
    return [];
  },
};

export default nextConfig;
