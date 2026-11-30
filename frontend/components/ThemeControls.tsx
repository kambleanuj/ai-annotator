"use client";

import { useEffect, useState } from "react";

type Theme = "light" | "dark";

function write(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* private mode: setting only lasts for this page */
  }
}

/** Runs before the page paints (inline in <head>), so a saved dark theme does not flash light. */
export const themeInitScript = `try{var t=localStorage.getItem("annotator-theme");if(!t)t=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";document.documentElement.dataset.theme=t;if(localStorage.getItem("annotator-motion")==="paused")document.documentElement.dataset.motion="paused"}catch(e){}`;

/** Header controls: "Pause animations" switch and light / darkroom theme toggle. */
export default function ThemeControls() {
  const [theme, setTheme] = useState<Theme>("light");
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    /* eslint-disable react-hooks/set-state-in-effect -- sync with the attribute set by themeInitScript */
    setTheme(document.documentElement.dataset.theme === "dark" ? "dark" : "light");
    setPaused(document.documentElement.dataset.motion === "paused");
    /* eslint-enable react-hooks/set-state-in-effect */
  }, []);

  function toggleTheme() {
    const t: Theme = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    write("annotator-theme", t);
    setTheme(t);
  }

  function togglePause() {
    const p = !paused;
    if (p) document.documentElement.dataset.motion = "paused";
    else delete document.documentElement.dataset.motion;
    write("annotator-motion", p ? "paused" : "on");
    setPaused(p);
  }

  const btn = "flex h-8 items-center gap-2 whitespace-nowrap rounded px-2.5 text-[13px] text-ink-2 hover:bg-sheet";
  return (
    <div className="flex items-center gap-1">
      <button onClick={togglePause} aria-pressed={paused} className={btn} title="Pause the ghost and sweep animations">
        <span
          className={`relative inline-block h-4 w-7 rounded-full border transition-colors ${
            paused ? "border-ink bg-ink" : "border-rule-2 bg-table"
          }`}
        >
          <span
            className={`absolute top-[2px] h-2.5 w-2.5 rounded-full transition-all ${
              paused ? "left-[13px] bg-paper" : "left-[2px] bg-ink-3"
            }`}
          />
        </span>
        Pause animations
      </button>
      <button onClick={toggleTheme} className={btn} title="Switch between light table and darkroom">
        {theme === "dark" ? "☀ Light table" : "☾ Darkroom"}
      </button>
    </div>
  );
}
