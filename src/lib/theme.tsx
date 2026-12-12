import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';

export type ThemeMode = 'dark' | 'light';

export interface PlotlyThemePalette {
  mode: ThemeMode;
  paperBg: string;
  plotBg: string;
  fontColor: string;
  secondaryFontColor: string;
  gridColor: string;
  zeroColor: string;
  cyan: string;
  cyanFill: string;
  amber: string;
  amberFill: string;
  slate: string;
  blue: string;
  emerald: string;
  rose: string;
  scatterNeutral: string;
  heatmapScale: [number, string][];
  heatmapText: string;
}

const DARK_PALETTE: PlotlyThemePalette = {
  mode: 'dark',
  paperBg: '#0A0A0A',
  plotBg: '#000000',
  fontColor: '#F4F4F5',
  secondaryFontColor: '#A1A1AA',
  gridColor: '#262626',
  zeroColor: '#404040',
  cyan: '#F4F4F5',
  cyanFill: 'rgba(255, 255, 255, 0.11)',
  amber: '#F59E0B',
  amberFill: 'rgba(245, 158, 11, 0.45)',
  slate: '#A1A1AA',
  blue: '#A1A1AA',
  emerald: '#34D399',
  rose: '#FB7185',
  scatterNeutral: 'rgba(161, 161, 170, 0.42)',
  heatmapScale: [
    [0, '#09090B'],
    [0.5, '#27272A'],
    [1, '#52525B'],
  ],
  heatmapText: '#FAFAFA',
};

const LIGHT_PALETTE: PlotlyThemePalette = {
  mode: 'light',
  paperBg: '#FFFFFF',
  plotBg: '#FAFAFA',
  fontColor: '#09090B',
  secondaryFontColor: '#3F3F46',
  gridColor: '#E4E4E7',
  zeroColor: '#A1A1AA',
  cyan: '#000000',
  cyanFill: 'rgba(0, 0, 0, 0.08)',
  amber: '#B45309',
  amberFill: 'rgba(180, 83, 9, 0.45)',
  slate: '#52525B',
  blue: '#52525B',
  emerald: '#047857',
  rose: '#BE123C',
  scatterNeutral: 'rgba(113, 113, 122, 0.35)',
  heatmapScale: [
    [0, '#F4F4F5'],
    [0.5, '#D4D4D8'],
    [1, '#A1A1AA'],
  ],
  heatmapText: '#09090B',
};

interface ThemeContextValue {
  theme: ThemeMode;
  setTheme: (next: ThemeMode) => void;
  toggleTheme: () => void;
  plotlyTheme: PlotlyThemePalette;
}

const STORAGE_KEY = 'exoscan_theme_v1';

const ThemeContext = createContext<ThemeContextValue | null>(null);

function readInitialTheme(): ThemeMode {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
  }
  return 'dark';
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<ThemeMode>(readInitialTheme);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      window.localStorage.setItem(STORAGE_KEY, theme);
    } catch {
    }
  }, [theme]);

  const setTheme = useCallback((next: ThemeMode) => {
    setThemeState(next);
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }, []);

  const value = useMemo<ThemeContextValue>(
    () => ({
      theme,
      setTheme,
      toggleTheme,
      plotlyTheme: theme === 'dark' ? DARK_PALETTE : LIGHT_PALETTE,
    }),
    [theme, setTheme, toggleTheme],
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    return {
      theme: 'dark',
      setTheme: () => {},
      toggleTheme: () => {},
      plotlyTheme: DARK_PALETTE,
    };
  }
  return ctx;
}
