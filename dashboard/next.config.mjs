/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  experimental: {
    // Snapshot file is the only persistent state we touch — re-read on
    // every request for fresh data without bloating bundle size.
  },
};

export default nextConfig;
