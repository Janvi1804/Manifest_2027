import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Manifest 2027 | The Mirror Voice Chamber",
  description:
    "A conscious, empathetic voice mirror chamber powered by 15-spectrum emotion awareness, prosody telemetry, and Edge-TTS.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="h-screen flex flex-col ambient-grid">{children}</body>
    </html>
  );
}
