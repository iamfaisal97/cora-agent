import type { NextConfig } from "next";

const allowedDevOrigins = (process.env.CORA_ALLOWED_DEV_ORIGINS ?? "")
  .split(",")
  .map((origin) => origin.trim())
  .filter(Boolean);

const nextConfig: NextConfig = {
  ...(allowedDevOrigins.length > 0 ? { allowedDevOrigins } : {}),
  experimental: {
    useTypeScriptCli: false,
  },
};

export default nextConfig;
