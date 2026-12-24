import { type Dispatch, type SetStateAction, useEffect, useRef, useState } from "react";
import { type Answer, api, type Info, type Source } from "../api";
import { Icon, PageHeader, RouteTag } from "../components";
import { duration, money, percent, reason, shortModel } from "../format";

export interface Exchange {
  id: string;
  question: string;
  answer?: Answer;
  error?: string;
  rated?: "up" | "down";
  note?: string;
}

// They fit the bundled sample documents and show one route each.
const EXAMPLES = [
  "How many vacation days do full-time employees receive?",
  "Can I fly business class on a 6 hour flight?",
  "What is the difference between sick leave and vacation?",
  "What is the capital of Australia?",
];

interface Props {
  exchanges: Exchange[];
  setExchanges: Dispatch<SetStateAction<Exchange[]>>;
  info: Info | null;
}

export function Ask({ exchanges, setExchanges, info }: Props) {
  const [text, setText] = useState("");
  const [useCache, setUseCache] = useState(true);
  const [documents, setDocuments] = useState<string[] | null>(null);
  const end = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const busy = exchanges.some((e) => !e.answer && !e.error);

  useEffect(() => {
    api
      .documents()
      .then((list) => setDocuments(list.map((d) => d.document)))
      .catch(() => setDocuments(null));
  }, []);

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [exchanges.length, busy]);

  const update = (id: string, change: Partial<Exchange>) =>
    setExchanges((list) => list.map((e) => (e.id === id ? { ...e, ...change } : e)));

  async function ask(question: string) {
    question = question.trim();
    if (!question || busy) return;
    const id = crypto.randomUUID?.() ?? String(Date.now());
    setText("");
    setExchanges((list) => [...list, { id, question }]);
    try {
      update(id, { answer: await api.ask(question, useCache) });
    } catch (error) {
      update(id, { error: (error as Error).message });
    }
    input.current?.focus();
  }

  async function rate(exchange: Exchange, correct: boolean) {
    try {
      const result = await api.rate(exchange.answer!.request_id, correct);
      update(exchange.id, {
        rated: correct ? "up" : "down",
        note: result.evicted_from_cache ? "Removed from the cache" : "Thanks for the feedback",
      });
    } catch (error) {
      update(exchange.id, { note: (error as Error).message });
    }
  }

  return (
    <div className="ask">
      {exchanges.length > 0 && (
        <PageHeader title="Ask">
          <button onClick={() => setExchanges([])} disabled={busy}>
            <Icon name="plus" /> New chat
          </button>
        </PageHeader>
      )}
      <div className="thread" aria-live="polite">
        {exchanges.length === 0 && (
          <div className="welcome">
            <h1>Ask your documents</h1>
            {documents?.length === 0 ? (
              <p>
                There are no documents yet. <a href="#/documents">Add some</a> to get started.
              </p>
            ) : (
              <p>
                Repeated questions come from the cache. Others go to the cheapest model that can handle them.
              </p>
            )}
            {documents?.includes("vacation_policy.txt") && (
              <div className="examples">
                {EXAMPLES.map((example) => (
                  <button key={example} onClick={() => ask(example)}>
                    {example}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
        {exchanges.map((exchange) => (
          <article key={exchange.id} className="exchange">
            <p className="question">{exchange.question}</p>
            {exchange.answer ? (
              <AnswerCard exchange={exchange} answer={exchange.answer} info={info} onRate={rate} />
            ) : exchange.error ? (
              <div className="error-box" role="alert">
                <span>{exchange.error}</span>
                <button
                  disabled={busy}
                  onClick={() => {
                    setExchanges((list) => list.filter((e) => e.id !== exchange.id));
                    ask(exchange.question);
                  }}
                >
                  Try again
                </button>
              </div>
            ) : (
              <div className="thinking" role="status">
                <i /> <i /> <i /> <span>Searching your documents</span>
              </div>
            )}
          </article>
        ))}
        <div ref={end} className="thread-end" />
      </div>
      <form
        className="composer"
        onSubmit={(event) => {
          event.preventDefault();
          ask(text);
        }}
      >
        <textarea
          ref={input}
          rows={1}
          autoFocus
          maxLength={8000}
          aria-label="Question"
          placeholder="Ask a question about your documents"
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              ask(text);
            }
          }}
        />
        <div className="composer-row">
          <label className="switch">
            <input type="checkbox" checked={useCache} onChange={(e) => setUseCache(e.target.checked)} />
            Use cache
          </label>
          <span className="hint">Each question is answered on its own</span>
          <button className="primary round" aria-label="Send" disabled={busy || !text.trim()}>
            <Icon name="send" />
          </button>
        </div>
      </form>
    </div>
  );
}

/** Models like to emphasise figures; show **bold** as such. */
function RichText({ text }: { text: string }) {
  return (
    <div className="answer-text">
      {text.split(/(\*\*[^*\n]+\*\*)/).map((part, i) =>
        part.startsWith("**") && part.length > 4 ? <strong key={i}>{part.slice(2, -2)}</strong> : part,
      )}
    </div>
  );
}

function AnswerCard(props: {
  exchange: Exchange;
  answer: Answer;
  info: Info | null;
  onRate: (exchange: Exchange, correct: boolean) => void;
}) {
  const { exchange, answer, info } = props;
  const [copied, setCopied] = useState(false);
  const baseline = answer.estimated_cost + answer.cost_saved;
  return (
    <div className="answer">
      <RichText text={answer.answer} />
      <div className="facts">
        <RouteTag route={answer.route} />
        <span>{duration(answer.latency_ms)}</span>
        <span>{money(answer.estimated_cost)}</span>
        {baseline > 0 && answer.cost_saved > 0 && (
          <span className="good">{percent(answer.cost_saved, baseline)} cheaper than large only</span>
        )}
        {baseline > 0 && answer.cost_saved < 0 && (
          <span className="warn">{money(-answer.cost_saved)} more than large only</span>
        )}
      </div>
      {answer.sources.length > 0 && <Sources key={answer.request_id} sources={answer.sources} />}
      <details className="trace">
        <summary>
          <Icon name="chevron" /> How this was answered
        </summary>
        <Trace answer={answer} info={info} />
      </details>
      <div className="answer-actions">
        <button
          className="quiet"
          aria-label="Copy answer"
          title="Copy"
          onClick={async () => {
            try {
              await navigator.clipboard.writeText(answer.answer);
            } catch {
              return; // not allowed by the browser; the text can still be selected
            }
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
          }}
        >
          <Icon name={copied ? "check" : "copy"} />
        </button>
        <button
          className="quiet"
          aria-label="Correct"
          title="Correct"
          aria-pressed={exchange.rated === "up"}
          onClick={() => props.onRate(exchange, true)}
        >
          <Icon name="up" />
        </button>
        <button
          className="quiet"
          aria-label="Wrong"
          title="Wrong"
          aria-pressed={exchange.rated === "down"}
          onClick={() => props.onRate(exchange, false)}
        >
          <Icon name="down" />
        </button>
        <span role="status">{exchange.note}</span>
      </div>
    </div>
  );
}

function Sources({ sources }: { sources: Source[] }) {
  const [open, setOpen] = useState<string | null>(null);
  const selected = sources.find((s) => s.chunk_id === open);
  return (
    <div className="sources">
      <div className="chips">
        {sources.map((source) => (
          <button
            key={source.chunk_id}
            aria-expanded={open === source.chunk_id}
            onClick={() => setOpen(open === source.chunk_id ? null : source.chunk_id)}
          >
            {source.document} <small>{Math.round(source.score * 100)}%</small>
          </button>
        ))}
      </div>
      {selected && <blockquote>{selected.text || "The passage is not available."}</blockquote>}
    </div>
  );
}

function Trace({ answer, info }: { answer: Answer; info: Info | null }) {
  const small = info ? shortModel(info.models.small.name) : "small model";
  const steps: [string, string][] = [];
  if (answer.cache_hit) {
    const match = answer.cache_similarity === null ? "" : `, ${(answer.cache_similarity * 100).toFixed(1)}% similar`;
    steps.push(["Cache", `Match found${match}`]);
    steps.push(["Answer reused", answer.model ? `Written earlier by ${shortModel(answer.model)}` : "No model was needed"]);
  } else {
    steps.push(["Cache", "No reusable answer"]);
    steps.push(["Search", answer.sources.length ? `${answer.sources.length} relevant passages` : "Nothing relevant found"]);
    if (answer.route === "none") {
      steps.push(["Declined", "No model was called"]);
    } else {
      steps.push(["Route", reason(answer.router_reason)]);
      if (answer.escalated) steps.push(["First attempt", `${small} was not good enough`]);
      steps.push([
        "Answer",
        `${shortModel(answer.model ?? "")}, ${answer.input_tokens} tokens in, ${answer.output_tokens} out`,
      ]);
      if (answer.groundedness !== null)
        steps.push(["Check", `${Math.round(answer.groundedness * 100)}% of the wording is backed by the sources`]);
    }
  }
  return (
    <ol>
      {steps.map(([name, detail]) => (
        <li key={name}>
          <strong>{name}</strong>
          <span>{detail}</span>
        </li>
      ))}
    </ol>
  );
}
