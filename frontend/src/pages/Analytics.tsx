import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Basis, type Stats } from "../api";
import { IconButton, PageHeader, RouteTag } from "../components";
import { BASES, duration, money, percent, reason, ROUTE_ORDER } from "../format";
import { RequestsChart } from "./RequestsChart";

const PERIODS = [7, 14, 30];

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
      <PageHeader title="Analytics" note="What was asked, who answered it and what it cost">
        <div className="segmented" role="radiogroup" aria-label="Period">
          {PERIODS.map((period) => (
            <label key={period}>
              <input type="radio" name="period" checked={days === period} onChange={() => setDays(period)} />
              {period} days
            </label>
          ))}
        </div>
        <IconButton icon="again" label="Refresh" onClick={load} />
      </PageHeader>
      {error && (
        <div className="error-box" role="alert">
          {error}
        </div>
      )}
      {stats?.totals.requests === 0 && (
        <p className="empty">
          No questions in this period. <a href="#/">Ask one</a> to see how it is routed.
        </p>
      )}
      {!!stats?.totals.requests && <Report stats={stats} />}
    </div>
  );
}

function Report({ stats }: { stats: Stats }) {
  const { totals, budget } = stats;
  const rated = totals.feedback_good + totals.feedback_bad;
  const tiles = [
    ["Questions", totals.requests.toLocaleString("en"), `in ${stats.daily.length} days`],
    ["From the cache", percent(totals.cache_hits, totals.requests), `${totals.cache_hits} answer${totals.cache_hits === 1 ? "" : "s"} reused`],
    ["Escalated", String(totals.escalations), "Small answers retried on large"],
    ["Rated good", rated ? percent(totals.feedback_good, rated) : "None yet", `${totals.feedback_good} good, ${totals.feedback_bad} bad`],
  ];
  return (
    <>
      <div className="overview">
        <Savings totals={totals} budget={budget} />
        <dl className="tiles">
          {tiles.map(([label, value, note]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
              <small>{note}</small>
            </div>
          ))}
        </dl>
      </div>
      <section className="card">
        <h2>Questions per day (UTC)</h2>
        <RequestsChart daily={stats.daily} />
      </section>
      <div className="two">
        <section className="card">
          <h2>Response time</h2>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Answered by</th>
                  <th className="num">Questions</th>
                  <th className="num">Median</th>
                  <th className="num">95% within</th>
                </tr>
              </thead>
              <tbody>
                {ROUTE_ORDER.filter((r) => stats.latency[r]).map((r) => (
                  <tr key={r}>
                    <td>
                      <RouteTag route={r} />
                    </td>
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
          <h2>Where answers came from</h2>
          <Origins basis={stats.basis} />
        </section>
      </div>
      <section className="card">
        <h2>Recent questions</h2>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Question</th>
                <th>Answered by</th>
                <th>Source</th>
                <th>Reason</th>
                <th className="num">Time</th>
                <th className="num">Cost</th>
              </tr>
            </thead>
            <tbody>
              {stats.recent.map((r) => (
                <tr key={r.request_id}>
                  <td className="wide">{r.query}</td>
                  <td>
                    <RouteTag route={r.route} />
                  </td>
                  <td className="muted">{r.basis ? BASES[r.basis] : ""}</td>
                  <td className="muted">{reason(r.router_reason)}</td>
                  <td className="num">{duration(r.latency_ms)}</td>
                  <td className="num">{money(r.estimated_cost)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}

function Savings({ totals, budget }: Pick<Stats, "totals" | "budget">) {
  const baseline = totals.cost + totals.cost_saved;
  const longest = Math.max(baseline, totals.cost) || 1;
  const cheaper = totals.cost_saved >= 0;
  return (
    <section className="card savings">
      <h2>{cheaper ? "Saved" : "Extra cost"} compared with always using the large model</h2>
      <p className="big">{percent(Math.abs(totals.cost_saved), baseline)}</p>
      <dl className="cost-bars">
        <div>
          <dt>Actual cost</dt>
          <dd>{money(totals.cost)}</dd>
          <i style={{ width: `${(100 * totals.cost) / longest}%` }} />
        </div>
        <div className="reference">
          <dt>Large model only</dt>
          <dd>{money(baseline)}</dd>
          <i style={{ width: `${(100 * baseline) / longest}%` }} />
        </div>
      </dl>
      <small>
        {budget.daily ? `${money(budget.spent_today)} of today's ${money(budget.daily)} budget used` : "No daily budget is set"}
      </small>
    </section>
  );
}

function Origins({ basis }: { basis: Stats["basis"] }) {
  const names = (Object.keys(BASES) as Basis[]).filter((name) => basis[name]);
  const total = names.reduce((sum, name) => sum + basis[name]!, 0);
  if (!total) return <p className="muted">Recorded from the next question on.</p>;
  return (
    <dl className="cost-bars origins">
      {names.map((name) => (
        <div key={name}>
          <dt>{BASES[name]}</dt>
          <dd>
            {basis[name]} ({percent(basis[name]!, total)})
          </dd>
          <i style={{ width: `${(100 * basis[name]!) / total}%` }} />
        </div>
      ))}
    </dl>
  );
}
