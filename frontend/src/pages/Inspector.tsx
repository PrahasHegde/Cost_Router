import { useEffect } from "react";
import type { Answer, Info } from "../api";
import { IconButton } from "../components";
import { ago, BASES, duration, money, percent, reason, shortModel, site } from "../format";

/** The path of one answer through the system, what it cost, and its sources. */
export function Inspector({ answer, info, onClose }: { answer: Answer; info: Info | null; onClose: () => void }) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <aside className="inspector" aria-label="How this was answered">
      <header>
        <h2>How this was answered</h2>
        <IconButton icon="close" label="Close" onClick={onClose} />
      </header>
      <ol className="steps">
        {steps(answer, info).map((step) => (
          <li key={step.name} data-route={step.route} data-final={step.final}>
            <strong>{step.name}</strong>
            <span>{step.detail}</span>
          </li>
        ))}
      </ol>
      <Cost answer={answer} />
      {answer.sources.length > 0 && (
        <section>
          <h3>{answer.sources[0].url ? "Web results" : answer.basis === "none" ? "Closest passages" : "Passages"}</h3>
          {answer.sources.map((source, index) => (
            <details key={source.chunk_id} className="passage" open={index === 0}>
              <summary>
                <span className="ellipsis">{source.document}</span>
                <small>{Math.round(source.score * 100)}% match</small>
              </summary>
              <p>{source.text || "The passage is not available."}</p>
              {source.url && (
                <a href={source.url} target="_blank" rel="noopener noreferrer nofollow">
                  Open {site(source.url)}
                </a>
              )}
            </details>
          ))}
        </section>
      )}
      {answer.basis === "general" && (
        <p className="note">
          {answer.router_reason?.includes("web_unavailable") && "The web search failed. "}
          No document was used. The answer comes from what the model learned in training, so it may be outdated.
        </p>
      )}
    </aside>
  );
}

function Cost({ answer }: { answer: Answer }) {
  const baseline = answer.estimated_cost + answer.cost_saved;
  if (baseline <= 0)
    return (
      <section>
        <h3>Cost</h3>
        <p className="muted">{money(answer.estimated_cost)}. No answer had to be written.</p>
      </section>
    );
  const longest = Math.max(baseline, answer.estimated_cost);
  const bars: [string, number, string][] = [
    ["This answer", answer.estimated_cost, answer.route],
    ["Large model only", baseline, "large"],
  ];
  return (
    <section>
      <h3>Cost</h3>
      <dl className="cost-bars">
        {bars.map(([label, value, route]) => (
          <div key={label} data-route={route}>
            <dt>{label}</dt>
            <dd>{money(value)}</dd>
            <i style={{ width: `${Math.max(1, (100 * value) / longest)}%` }} />
          </div>
        ))}
      </dl>
      <p className="muted">
        {answer.cost_saved > 0 && `${percent(answer.cost_saved, baseline)} cheaper than always using the large model.`}
        {answer.cost_saved < 0 && "More expensive, because extra model calls were needed."}
        {answer.cost_saved === 0 && "The large model was needed, so nothing was saved."}
      </p>
    </section>
  );
}

interface Step {
  name: string;
  detail: string;
  route?: string;
  final?: boolean;
}

function steps(answer: Answer, info: Info | null): Step[] {
  const list: Step[] = [];
  if (answer.question) list.push({ name: "Follow-up", detail: `Rewritten as "${answer.question}"` });
  if (answer.cache_hit) {
    const match =
      answer.cache_similarity === null ? "" : `, ${(answer.cache_similarity * 100).toFixed(1)}% similar question`;
    list.push({ name: "Cache", detail: `Match found${match}`, route: "cache" });
    if (answer.searched_at) list.push({ name: "Web results", detail: `Found ${ago(answer.searched_at)}` });
    list.push({
      name: "Answer reused",
      detail: `${answer.model ? `Written earlier by ${shortModel(answer.model)}, ` : ""}${duration(answer.latency_ms)}`,
      route: "cache",
      final: true,
    });
    return list;
  }
  list.push({ name: "Cache", detail: "No reusable answer" });
  const codes = answer.router_reason?.split(";") ?? [];
  const found = answer.sources.length;
  const usedWeb = codes.includes("web_search") || codes.includes("stored_web_results") || !!answer.searched_at;
  if (usedWeb) {
    const results = `${found} result${found === 1 ? "" : "s"}`;
    list.push({
      name: "Web search",
      detail: !codes.includes("stored_web_results")
        ? `${results} found`
        : `${results} reused${answer.searched_at ? `, found ${ago(answer.searched_at)}` : ""}`,
    });
  } else {
    list.push({
      name: "Document search",
      detail: found
        ? `${found} relevant passage${found === 1 ? "" : "s"}`
        : answer.basis === "general"
          ? "Nothing that answers this"
          : "Nothing relevant",
    });
    if (codes.includes("web_unavailable")) list.push({ name: "Web search", detail: "Failed, so it was not used" });
  }
  if (answer.route === "none") {
    list.push(
      codes.includes("models_exhausted")
        ? { name: "Excerpts only", detail: "All models have reached their limit", route: "none", final: true }
        : { name: "Declined", detail: "No model was called", route: "none", final: true },
    );
    return list;
  }
  const why = reason(
    codes.filter((c) => !["escalated", "web_search", "stored_web_results", "web_unavailable"].includes(c)).join(";"),
  );
  list.push({ name: "Routing", detail: why.charAt(0).toUpperCase() + why.slice(1) });
  if (answer.escalated)
    list.push({
      name: "First attempt",
      detail: `${info ? shortModel(info.models.small.name) : "The small model"} was not good enough`,
      route: "small",
    });
  list.push({
    name: shortModel(answer.model ?? "Answer"),
    detail: `${answer.input_tokens.toLocaleString("en")} tokens in, ${answer.output_tokens.toLocaleString("en")} out, ${duration(answer.latency_ms)} in total`,
    route: answer.route,
    final: answer.groundedness === null,
  });
  if (answer.groundedness !== null)
    list.push({
      name: "Check",
      detail:
        answer.basis === "none"
          ? BASES.none
          : answer.groundedness === 0
            ? "A figure in the answer is not in the sources. Check it."
            : `${Math.round(answer.groundedness * 100)}% of the wording is backed by the sources`,
      route: answer.route,
      final: true,
    });
  return list;
}
