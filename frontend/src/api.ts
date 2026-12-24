export type Route = "cache" | "small" | "large" | "none";
/** Where an answer comes from: the documents, the web, the model's own knowledge, or nowhere. */
export type Basis = "documents" | "web" | "general" | "none";
export type Mode = "auto" | "documents" | "web";

export interface Source {
  document: string;
  chunk_id: string;
  score: number;
  text: string;
  /** Only for web results. */
  url?: string | null;
}

export interface Answer {
  request_id: string;
  answer: string;
  cache_hit: boolean;
  cache_similarity: number | null;
  route: Route;
  basis: Basis;
  question: string | null;
  model: string | null;
  router_reason: string | null;
  escalated: boolean;
  groundedness: number | null;
  latency_ms: number;
  estimated_cost: number;
  cost_saved: number;
  input_tokens: number;
  output_tokens: number;
  sources: Source[];
  /** When the web results behind the answer were found. */
  searched_at?: string | null;
}

export interface Message {
  role: "user" | "assistant";
  content: string;
}

export interface Model {
  name: string;
  provider: string;
}

export interface Info {
  name: string;
  auth_required: boolean;
  answer_mode: Mode;
  web_search: boolean;
  models: { small: Model; large: Model; embedding: Model };
}

export interface DocumentInfo {
  document: string;
  chunks: number;
}

export interface RecentRequest {
  request_id: string;
  query: string;
  route: Route;
  basis: Basis | null;
  router_reason: string | null;
  latency_ms: number;
  estimated_cost: number;
  feedback_correct: boolean | null;
}

export interface Stats {
  totals: {
    requests: number;
    cache_hits: number;
    cost: number;
    cost_saved: number;
    escalations: number;
    feedback_good: number;
    feedback_bad: number;
  };
  daily: { date: string; routes: Partial<Record<Route, number>> }[];
  latency: Partial<Record<Route, { requests: number; p50_ms: number; p95_ms: number }>>;
  basis: Partial<Record<Basis, number>>;
  recent: RecentRequest[];
  budget: { daily: number; spent_today: number };
}

export interface Connection {
  tenant: string;
  apiKey: string;
}

// Kept for the browser session only, because the key is a secret.
export function loadConnection(): Connection {
  return {
    tenant: sessionStorage.getItem("tenant") ?? "",
    apiKey: sessionStorage.getItem("apiKey") ?? "",
  };
}

export function saveConnection({ tenant, apiKey }: Connection) {
  sessionStorage.setItem("tenant", tenant);
  sessionStorage.setItem("apiKey", apiKey);
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

// Local models can take minutes to load for the first question.
const TIMEOUT_MS = 300_000;

interface Options {
  method?: string;
  body?: Record<string, unknown>;
  params?: Record<string, string>;
  signal?: AbortSignal;
  file?: File;
}

async function request<T>(path: string, { method = "GET", body, params, signal, file }: Options = {}): Promise<T> {
  const { tenant, apiKey } = loadConnection();
  const query = new URLSearchParams(params);
  if (tenant && body) body = { ...body, tenant_id: tenant };
  else if (tenant) query.set("tenant_id", tenant);
  const form = file && new FormData();
  form?.set("file", file!);
  if (tenant) form?.set("tenant_id", tenant);
  // For a form, the browser sets the content type itself.
  const headers: Record<string, string> = form ? {} : { "Content-Type": "application/json" };
  if (apiKey) headers["X-API-Key"] = apiKey;

  let response: Response;
  try {
    response = await fetch(`${path}?${query}`, {
      method,
      headers,
      body: form ?? (body && JSON.stringify(body)),
      signal: AbortSignal.any([AbortSignal.timeout(TIMEOUT_MS), ...(signal ? [signal] : [])]),
    });
  } catch (error) {
    if (signal?.aborted) throw new ApiError("Stopped.", 0);
    if ((error as Error).name === "TimeoutError") throw new ApiError("The server took too long to answer.", 0);
    throw new ApiError("The server cannot be reached. Is it running?", 0);
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d: { msg: string }) => d.msg).join("; ")
      : data.detail;
    throw new ApiError(detail || `The request failed (${response.status})`, response.status);
  }
  return data;
}

export const api = {
  info: () => request<Info>("/v1/info"),
  ask: (query: string, options: { mode: Mode; useCache: boolean; history: Message[]; signal: AbortSignal }) =>
    request<Answer>("/v1/query", {
      method: "POST",
      body: { query, mode: options.mode, use_cache: options.useCache, history: options.history },
      signal: options.signal,
    }),
  /** Null if everything works, otherwise what does not. */
  problem: async (): Promise<string | null> => {
    try {
      const response = await fetch("/ready", { signal: AbortSignal.timeout(20_000) });
      const { services } = (await response.json()) as { services: Record<string, string> };
      const broken = Object.entries(services).filter(([, state]) => state !== "ok");
      return broken.map(([name, state]) => `${name}: ${state}`).join("; ") || null;
    } catch {
      return "The server cannot be reached.";
    }
  },
  rate: (requestId: string, correct: boolean) =>
    request<{ evicted_from_cache: boolean }>("/v1/feedback", {
      method: "POST",
      body: { request_id: requestId, correct },
    }),
  documents: () => request<DocumentInfo[]>("/v1/documents"),
  addDocument: (file: File) =>
    request<{ status: string; chunks: number }>("/v1/documents/upload", { method: "POST", file }),
  deleteDocument: (name: string) =>
    request("/v1/documents/" + encodeURIComponent(name), { method: "DELETE" }),
  clearCache: () => request("/v1/cache", { method: "DELETE" }),
  stats: (days: number) => request<Stats>("/v1/stats", { params: { days: String(days) } }),
};
