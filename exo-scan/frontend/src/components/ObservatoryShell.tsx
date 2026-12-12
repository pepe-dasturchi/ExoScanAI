"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { Activity, BookOpen, Compass, Cpu, LayoutDashboard, Table2 } from "lucide-react";
import ErrorBoundary from "@/components/ErrorBoundary";

const NAV_ROUTES = [
  { href: "/", label: "Overview Dashboard", short: "Overview", idx: "01", icon: LayoutDashboard },
  { href: "/targets", label: "Target Explorer", short: "Targets", idx: "02", icon: Compass },
  { href: "/analysis", label: "Signal Analysis", short: "Analysis", idx: "03", icon: Activity },
  { href: "/ai-lab", label: "AI Lab", short: "AI Lab", idx: "04", icon: Cpu },
  { href: "/candidates", label: "Candidate Catalog", short: "Candidates", idx: "05", icon: Table2 },
  { href: "/research", label: "Research Center", short: "Research", idx: "06", icon: BookOpen },
];

export default function ObservatoryShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();

  return (
    <div className="starfield-canvas min-h-screen text-slate-100 flex flex-col">
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#07090E]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-8 px-6 py-3.5">
          <Link
            href="/"
            className="font-display text-lg font-bold tracking-wider text-slate-100 whitespace-nowrap shrink-0"
          >
            EXO-SCAN
          </Link>

          <nav
            aria-label="Primary observatory navigation"
            className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-400"
          >
            {NAV_ROUTES.slice(0, 5).map((item) => {
              const active = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  aria-current={active ? "page" : undefined}
                  className={`pb-0.5 transition-colors whitespace-nowrap shrink-0 ${
                    active ? "border-b border-cyan-400 text-slate-100" : "hover:text-slate-100"
                  }`}
                >
                  {item.short}
                </Link>
              );
            })}
          </nav>

          <div className="shrink-0">
            <Link
              href="/analysis"
              className="inline-block bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-400 whitespace-nowrap shrink-0"
            >
              Analyze Target
            </Link>
          </div>
        </div>

        <nav
          aria-label="Mobile section selector"
          className="flex items-center gap-4 overflow-x-auto border-t border-slate-800/80 px-4 py-2 lg:hidden"
        >
          {NAV_ROUTES.map((item) => {
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={`text-xs font-medium whitespace-nowrap shrink-0 pb-0.5 ${
                  active ? "border-b border-cyan-400 text-cyan-300" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {item.short}
              </Link>
            );
          })}
        </nav>
      </header>

      <div className="mx-auto flex w-full max-w-[1440px] flex-1">
        <aside className="hidden lg:flex w-64 shrink-0 flex-col justify-between border-r border-slate-800/80 bg-[#090D16]/75 px-4 py-6">
          <div>
            <div className="px-2 pb-3 text-xs font-medium text-slate-400">Observatory Modules</div>
            <ul className="space-y-1">
              {NAV_ROUTES.map((item) => {
                const Icon = item.icon;
                const active = pathname === item.href;
                return (
                  <li key={item.href}>
                    <Link
                      href={item.href}
                      aria-current={active ? "page" : undefined}
                      className={`flex items-start gap-3 px-3 py-2.5 transition-colors ${
                        active
                          ? "border border-slate-700 bg-slate-800/70 text-slate-100"
                          : "border border-transparent text-slate-400 hover:bg-slate-900/60 hover:text-slate-200"
                      }`}
                    >
                      <Icon
                        className={`mt-0.5 h-4 w-4 shrink-0 ${active ? "text-cyan-400" : "text-slate-500"}`}
                        aria-hidden="true"
                      />
                      <span className="text-sm font-medium whitespace-nowrap">
                        {item.idx}. {item.label}
                      </span>
                    </Link>
                  </li>
                );
              })}
            </ul>
          </div>
          <div className="border-t border-slate-800 pt-4 px-2 space-y-2 text-[11px] leading-relaxed text-slate-500">
            <div>NASA MAST CAOM &amp; NASA Exoplanet Archive TAP open data.</div>
            <div>Experimental research prototype; ranking scores do not constitute planet confirmation.</div>
          </div>
        </aside>

        <main className="min-w-0 flex-1 px-4 py-6 sm:px-8 sm:py-8 flex flex-col justify-between gap-8">
          <ErrorBoundary>{children}</ErrorBoundary>
          <footer className="border-t border-slate-800/80 pt-4 text-[11px] text-slate-500 flex flex-wrap items-center justify-between gap-2">
            <span>
              Attribution: Kepler &amp; TESS observations via NASA MAST (STScI); KOI catalog via NASA Exoplanet Archive (IPAC).
            </span>
            <Link href="/research" className="text-cyan-400 hover:underline">
              Scientific limitations &amp; reproducibility
            </Link>
          </footer>
        </main>
      </div>
    </div>
  );
}
