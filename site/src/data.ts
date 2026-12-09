export interface LevelView {
  k: number;
  sigma: number | null;
  chars: number;
  ids: number[];
  size: number[];
  x: number[];
  y: number[];
  r: number[];
  parent: number[];
  type: number[];
  lines: string[];
  edges: [number, number, number][];
}

export interface Demo {
  version: number;
  world: { entities: number; facts: number; seed: number };
  types: string[];
  levels: LevelView[];
  questions: { text: string; query: number[] }[];
  names: string[];
  archive: string;
  versions?: { version: number; label: string; entities: number }[];
}

export interface MbbPoint {
  budget: number;
  quality: number;
  ci_low: number;
  ci_high: number;
  n: number;
}

export interface Mbb {
  protocol: string;
  quality_metric: string;
  budget_unit: string;
  generated_by: string;
  runs: { method: string; points: MbbPoint[] }[];
  world?: { entities: number; facts: number; questions: number };
  bytes_transferred?: { method: string; points: { budget: number; bytes: number; tiles: number }[] }[];
  reference_bytes?: { whole_archive: number; whole_graph_json_gzip: number };
  details?: { levels: Record<string, number[]> };
}

export async function loadJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

/** Tokens of a whole level rendered as YAML (one line per super-node). */
export function levelTokens(lv: LevelView): number {
  return Math.ceil(lv.chars / 4);
}

/** Index of the finest level whose whole serialisation fits `budget` tokens (top level when none fits). */
export function finestFitting(levels: LevelView[], budget: number): number {
  for (let i = 0; i < levels.length; i++) {
    const lv = levels[i];
    if (lv && levelTokens(lv) <= budget) return i;
  }
  return levels.length - 1;
}
