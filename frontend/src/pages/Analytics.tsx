import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Stats } from "../api";
import { PageHeader, RouteTag } from "../components";
import { duration, money, percent, reason, ROUTE_ORDER } from "../format";
import { RequestsChart } from "./RequestsChart";

export function Analytics() {
  const [days, setDays] = useState(14);
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState("");

  const latest = useRef(0);

  const load = useCallback(async () => {
    const id = ++latest.current; // a slow answer for the old period must not win
    try {
      const result = await api.stats(days);
      if (id !== latest.current) return;
      setStats(result);
      setError("");
    } catch (e) {
      if (id === latest.current) setError((e as Error).message);
    }
  }, [days]);
  useEffect(() => void load(), [load]);

  return (
    <div className="page">
      <PageHeader title="Analytics">
        <select aria-label="Period" value={days} onChange={(e) => setDays(Number(e.target.value))}>
          <option value={7}>Last 7 days</option>
          <option value={14}>Last 14 days</option>
          <option value={30}>Last 30 days</option>
        </select>
        <button onClick={load}>Refresh</button>
      </PageHeader>
      {error && <div className="error-box" role="alert">{error}</div>}
      {stats && <Report stats={stats} />}
    </div>
  );
}

function Report({ stats }: { stats: Stats }) {
  const { totals, budget } = stats;
  const baseline = totals.cost + totals.cost_saved;
  const tiles = [
    ["Requests", totals.requests.toLocaleString("en"), ""],
    ["Cache hit rate", percent(totals.cache_hits, totals.requests), `${totals.cache_hits} reused answer${totals.cache_hits === 1 ? "" : "s"}`],
    [
      "Model cost",
      money(totals.cost),
      budget.daily ? `${money(budget.spent_today)} of ${money(budget.daily)} today` : "No daily budget",
    ],
    ["Saved", percent(totals.cost_saved, baseline), `${money(totals.cost_saved)} against large only`],
    ["Escalations", String(totals.escalations), "Small answers retried"],
    ["Feedback", `${totals.feedback_good} / ${totals.feedback_bad}`, "Correct / wrong"],
  ];
  return (
    <>
      <dl className="tiles">
        {tiles.map(([label, value, note]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
            <small>{note}</small>
          </div>
        ))}
      </dl>
      {totals.requests === 0 ? (
        <p className="empty">
          No requests in this period. <a href="#/ask">Ask a question</a> to see how it is routed.
        </p>
      ) : (
        <>
          <section className="card">
            <h2>Requests per day (UTC)</h2>
            <RequestsChart daily={stats.daily} />
          </section>
          <section className="card">
            <h2>Latency by route</h2>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Route</th>
                    <th className="num">Requests</th>
                    <th className="num">Median</th>
                    <th className="num">95th percentile</th>
                  </tr>
                </thead>
                <tbody>
                  {ROUTE_ORDER.filter((r) => stats.latency[r]).map((r) => (
                    <tr key={r}>
                      <td><RouteTag route={r} /></td>
                      <td className="num">{stats.latency[r]!.requests}</td>
                      <td className="num">{duration(stats.latency[r]!.p50_ms)}</td>
                      <td className="num">{duration(stats.latency[r]!.p95_ms)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
          <section className="card">
            <h2>Recent requests</h2>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Question</th>
                    <th>Route</th>
                    <th>Why</th>
                    <th className="num">Latency</th>
                    <th className="num">Cost</th>
                    <th>Feedback</th>
                  </tr>
                </thead>
                <tbody>
                  {stats.recent.map((r) => (
                    <tr key={r.request_id}>
                      <td className="wide">{r.query}</td>
                      <td><RouteTag route={r.route} /></td>
                      <td>{reason(r.router_reason)}</td>
                      <td className="num">{duration(r.latency_ms)}</td>
                      <td className="num">{money(r.estimated_cost)}</td>
                      <td>{r.feedback_correct === null ? "" : r.feedback_correct ? "Correct" : "Wrong"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </>
  );
}
