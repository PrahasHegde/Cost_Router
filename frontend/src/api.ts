export type Route = "cache" | "small" | "large" | "none";

export interface Source {
  document: string;
  chunk_id: string;
  score: number;
  text: string;
}

export interface Answer {
  request_id: string;
  answer: string;
  cache_hit: boolean;
  cache_similarity: number | null;
  route: Route;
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
}

export interface Model {
  name: string;
  provider: string;
}

export interface Info {
  name: string;
  auth_required: boolean;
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
}

async function request<T>(path: string, { method = "GET", body, params }: Options = {}): Promise<T> {
  const { tenant, apiKey } = loadConnection();
  const query = new URLSearchParams(params);
  if (tenant && body) body = { ...body, tenant_id: tenant };
  else if (tenant) query.set("tenant_id", tenant);
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey) headers["X-API-Key"] = apiKey;

  let response: Response;
  try {
    response = await fetch(`${path}?${query}`, {
      method,
      headers,
      body: body && JSON.stringify(body),
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  } catch (error) {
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
  ask: (query: string, useCache: boolean) =>
    request<Answer>("/v1/query", { method: "POST", body: { query, use_cache: useCache } }),
  rate: (requestId: string, correct: boolean) =>
    request<{ evicted_from_cache: boolean }>("/v1/feedback", {
      method: "POST",
      body: { request_id: requestId, correct },
    }),
  documents: () => request<DocumentInfo[]>("/v1/documents"),
  addDocument: (name: string, text: string) =>
    request<{ status: string; chunks: number }>("/v1/documents", { method: "POST", body: { name, text } }),
  deleteDocument: (name: string) =>
    request("/v1/documents/" + encodeURIComponent(name), { method: "DELETE" }),
  clearCache: () => request("/v1/cache", { method: "DELETE" }),
  stats: (days: number) => request<Stats>("/v1/stats", { params: { days: String(days) } }),
};
