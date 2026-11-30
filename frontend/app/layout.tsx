import type { Metadata } from "next";
import Link from "next/link";
import HealthDot from "@/components/HealthDot";
import ThemeControls, { themeInitScript } from "@/components/ThemeControls";
import "./globals.css";

export const metadata: Metadata = {
  title: "Annotator",
  description: "AI-assisted image annotation platform",
};

/** Logo: a viewfinder; the human half solid, the AI half dashed in the accent colour. */
function Logo() {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" strokeWidth="2.4" strokeLinecap="round" aria-hidden>
      <path d="M3 9V3h6M3 15v6h6" stroke="currentColor" />
      <path d="M15 3h6v6M21 15v6h-6" stroke="var(--accent)" strokeDasharray="2.6 2.6" />
    </svg>
  );
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="light" suppressHydrationWarning>
      <head>
        {/* tiny inline script: applies the saved theme before paint (no flash) */}
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="" />
        {/* eslint-disable-next-line @next/next/no-page-custom-font -- one shared font link in the root layout */}
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,500;12..96,600;12..96,700&family=IBM+Plex+Mono:wght@400;500;600&display=swap"
        />
      </head>
      <body className="min-h-screen text-[14px]">
        <header className="border-b border-rule">
          <div className="mx-auto flex h-14 max-w-[1480px] items-center gap-3.5 px-4 sm:px-8">
            <Link href="/" className="flex items-center gap-2.5 text-ink no-underline hover:text-ink">
              <Logo />
              <span className="text-[17px] font-bold tracking-tight">Annotator</span>
            </Link>
            <span className="flex-1" />
            <ThemeControls />
            <HealthDot />
          </div>
        </header>
        <main className="mx-auto max-w-[1480px] px-4 py-8 sm:px-8">{children}</main>
      </body>
    </html>
  );
}
