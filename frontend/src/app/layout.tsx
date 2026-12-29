import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Venture Ledger | Startup Idea Analysis",
  description:
    "Turn your startup idea into a grounded business plan with market, product, finance, and risk analysis.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
