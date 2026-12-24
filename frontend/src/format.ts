import type { Basis, Route } from "./api";

export const BASES: Record<Basis, string> = {
  documents: "Your documents",
  web: "Web",
  general: "General knowledge",
  none: "Not found",
};

export const ROUTES: Record<Route, string> = {
  cache: "Cache",
  small: "Small model",
  large: "Large model",
  none: "No model",
};

export const ROUTE_ORDER = Object.keys(ROUTES) as Route[];

export function money(value: number): string {
  const size = Math.abs(value);
  const digits = size === 0 ? "0" : size < 0.01 ? size.toFixed(6) : size.toFixed(2);
  return `${value < 0 ? "-" : ""}$${digits}`;
}

export function duration(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

export function percent(part: number, whole: number): string {
  return whole > 0 ? `${Math.round((100 * part) / whole)}%` : "0%";
}

/** "https://www.python.org/downloads" is shown as "python.org". */
export function site(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

export function ago(time: string): string {
  const minutes = Math.round((Date.now() - Date.parse(time)) / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  return minutes < 1440 ? `${Math.round(minutes / 60)} h ago` : new Date(time).toLocaleDateString("en");
}

/** "openai/gpt-oss-20b" is shown as "gpt-oss-20b". */
export const shortModel = (name: string) => name.split("/").pop() ?? name;

const REASONS: Record<string, string> = {
  low_complexity: "simple question",
  comparison: "asks for a comparison",
  reasoning: "needs a calculation or a rule applied",
  explanation: "asks for an explanation",
  multi_clause: "several parts",
  long_query: "long question",
  very_long_query: "very long question",
  large_context: "a lot of source text",
  weak_retrieval: "no close document match",
  escalated: "escalated",
  fallback: "other model unavailable",
  budget_exhausted: "daily budget used up",
  semantic_cache: "similar question answered before",
  joined_identical_request: "same question asked at the same time",
  web_search: "searched the web",
  stored_web_results: "earlier web results",
  web_unavailable: "web search unavailable",
  models_exhausted: "all models at their limit",
  no_relevant_documents: "no relevant documents",
};

export function reason(codes: string | null): string {
  return (codes ?? "")
    .split(";")
    .filter(Boolean)
    .map((code) => REASONS[code] ?? code.replaceAll("_", " "))
    .join(", ");
}
