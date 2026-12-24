import { useEffect, useRef, useState } from "react";
import { type Answer, api, type Info, type Mode } from "../api";
import { type Chat, type Chats, type Exchange, isPending, newId } from "../chats";
import { BasisTag, Icon, IconButton, toast, useCopy } from "../components";
import { ago, duration, ROUTES, site } from "../format";
import { Inspector } from "./Inspector";
import { Markdown } from "./Markdown";

// They fit the bundled sample documents.
const FROM_DOCUMENTS = [
  "How many vacation days do full-time employees receive?",
  "Can I fly business class on a 6 hour flight?",
  "Compare sick leave and vacation rules",
];
const WEB = [
  "What are today's top technology news?",
  "What is the latest stable version of Python?",
  "What is the weather in Lisbon today?",
];
const GENERAL = [
  "Why is the sky blue?",
  "Draft a polite email to move a meeting to Friday",
  "Write a Python function that removes duplicates from a list",
];

const MODES: Record<Mode, { name: string; hint: string }> = {
  auto: { name: "Everything", hint: "Documents first, then the web or general knowledge" },
  documents: { name: "Documents", hint: "Declines what your documents do not answer" },
  web: { name: "Web", hint: "Always searches the web and cites it" },
};

export function Ask({ chat, chats, info }: { chat?: Chat; chats: Chats; info: Info | null }) {
  const [mode, setMode] = useState<Mode | null>(() => localStorage.getItem("mode") as Mode | null);
  const [inspected, setInspected] = useState<string | null>(null);
  const [documents, setDocuments] = useState<string[] | null>(null);
  const end = useRef<HTMLDivElement>(null);
  const exchanges = chat?.exchanges ?? [];
  const busy = exchanges.some(isPending);
  const webSearch = info?.web_search ?? true;
  const modes = (Object.keys(MODES) as Mode[]).filter((name) => webSearch || name !== "web");
  const chosen = mode ?? info?.answer_mode ?? "auto";
  const activeMode = modes.includes(chosen) ? chosen : "auto";
  const inspectedAnswer = exchanges.find((e) => e.id === inspected)?.answer;

  useEffect(() => {
    if (chat) return;
    api
      .documents()
      .then((list) => setDocuments(list.map((d) => d.document)))
      .catch(() => setDocuments(null));
  }, [chat]);

  useEffect(() => {
    if (exchanges.length) end.current?.scrollIntoView({ block: "end" });
  }, [exchanges.length, busy]);

  const ask = (question: string, useCache = true, replaces?: string) => {
    if (busy) return;
    const chatId = chat?.id ?? newId();
    chats.ask(chat, question, { mode: activeMode, useCache, replaces, chatId });
    if (!chat) location.hash = `#/chat/${chatId}`;
  };

  const composer = (
    <Composer
      busy={busy}
      mode={activeMode}
      modes={modes}
      onMode={(next) => {
        setMode(next);
        localStorage.setItem("mode", next);
      }}
      onAsk={ask}
      onStop={() => chat && chats.stop(chat.id)}
    />
  );

  if (!chat)
    return (
      <div className="welcome">
        <h1>What would you like to know?</h1>
        <p>
          Ask about your documents, current events or anything else. Simple questions go to a small, cheap model,
          difficult ones to a large one.
        </p>
        {composer}
        <div className="suggestions">
          <section>
            <h2>
              <Icon name="documents" /> From your documents
            </h2>
            {documents?.includes("vacation_policy.txt") ? (
              FROM_DOCUMENTS.map((q) => (
                <button key={q} onClick={() => ask(q)}>
                  {q}
                </button>
              ))
            ) : (
              <a className="button" href="#/documents">
                {documents?.length ? `${documents.length} documents ready` : "Add your first document"}
              </a>
            )}
          </section>
          {webSearch && (
            <section>
              <h2>
                <Icon name="web" /> From the web
              </h2>
              {WEB.map((q) => (
                <button key={q} onClick={() => ask(q)}>
                  {q}
                </button>
              ))}
            </section>
          )}
          <section>
            <h2>
              <Icon name="general" /> General knowledge
            </h2>
            {GENERAL.map((q) => (
              <button key={q} onClick={() => ask(q)}>
                {q}
              </button>
            ))}
          </section>
        </div>
      </div>
    );

  return (
    <div className="chat" data-inspecting={!!inspectedAnswer}>
      <div className="conversation">
        <div className="thread">
          <div className="column" aria-live="polite">
            {exchanges.map((exchange, index) => (
              <article key={exchange.id} className="exchange">
                <p className="question">{exchange.question}</p>
                {exchange.answer ? (
                  <AnswerView
                    exchange={exchange}
                    answer={exchange.answer}
                    inspected={inspected === exchange.id}
                    onInspect={() => setInspected(inspected === exchange.id ? null : exchange.id)}
                    onRate={(rated) => chats.changeExchange(chat.id, exchange.id, { rated })}
                    onAgain={
                      index === exchanges.length - 1 && !busy
                        ? () => ask(exchange.question, false, exchange.id)
                        : undefined
                    }
                  />
                ) : exchange.error ? (
                  <div className="error-box" role="alert">
                    <span>{exchange.error}</span>
                    {index === exchanges.length - 1 && (
                      <button onClick={() => ask(exchange.question, true, exchange.id)}>Try again</button>
                    )}
                  </div>
                ) : (
                  <Waiting />
                )}
              </article>
            ))}
            <div ref={end} />
          </div>
        </div>
        <div className="column dock">
          {composer}
          <p className="disclaimer">Answers can be wrong. Check important facts, especially general knowledge.</p>
        </div>
      </div>
      {inspectedAnswer && <Inspector answer={inspectedAnswer} info={info} onClose={() => setInspected(null)} />}
    </div>
  );
}

function Waiting() {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 6000);
    return () => clearTimeout(timer);
  }, []);
  return (
    <div className="waiting" role="status">
      <i />
      <i />
      <i />
      <span>{slow ? "Still working. The model may be busy." : "Finding the best answer"}</span>
    </div>
  );
}

function Composer(props: {
  busy: boolean;
  mode: Mode;
  modes: Mode[];
  onMode: (mode: Mode) => void;
  onAsk: (question: string) => void;
  onStop: () => void;
}) {
  const [text, setText] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!props.busy) input.current?.focus({ preventScroll: true });
  }, [props.busy]);

  const submit = () => {
    if (props.busy || !text.trim()) return;
    props.onAsk(text.trim());
    setText("");
  };

  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <textarea
        ref={input}
        rows={1}
        maxLength={8000}
        aria-label="Question"
        placeholder="Ask anything"
        value={text}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            submit();
          }
        }}
      />
      <div className="composer-row">
        <div className="segmented" role="radiogroup" aria-label="Answer from">
          {props.modes.map((name) => (
            <label key={name} title={MODES[name].hint}>
              <input type="radio" name="mode" checked={props.mode === name} onChange={() => props.onMode(name)} />
              {MODES[name].name}
            </label>
          ))}
        </div>
        <span className="hint">{MODES[props.mode].hint}</span>
        {props.busy ? (
          <button type="button" className="primary round" aria-label="Stop" title="Stop" onClick={props.onStop}>
            <Icon name="stop" />
          </button>
        ) : (
          <button className="primary round" aria-label="Send" title="Send" disabled={!text.trim()}>
            <Icon name="send" />
          </button>
        )}
      </div>
    </form>
  );
}

/** "[2]" becomes a link to the second result. */
function linkCitations({ answer, sources }: Answer): string {
  return answer.replace(/\[(\d{1,2})\](?!\()/g, (all, number) => {
    const url = sources[number - 1]?.url;
    return url ? `[\\[${number}\\]](<${encodeURI(decodeURISafe(url))}>)` : all;
  });
}

/** Undo escapes before encodeURI, which would escape them twice. */
function decodeURISafe(url: string): string {
  try {
    return decodeURI(url);
  } catch {
    return url;
  }
}

/** The results the answer cites, or the first ones if it cites none. */
function WebSources({ answer }: { answer: Answer }) {
  const cited = new Set([...answer.answer.matchAll(/\[(\d{1,2})\]/g)].map((match) => Number(match[1])));
  const numbered = answer.sources.map((source, index) => ({ ...source, number: index + 1 }));
  const shown = cited.size ? numbered.filter((s) => cited.has(s.number)) : numbered.slice(0, 3);
  return (
    <ul className="web-sources" aria-label="Sources">
      {shown.map((source) => (
        <li key={source.number}>
          <a href={source.url ?? undefined} target="_blank" rel="noopener noreferrer nofollow" title={source.document}>
            <small>
              {source.number} · {site(source.url ?? "")}
            </small>
            <span className="ellipsis">{source.document}</span>
          </a>
        </li>
      ))}
    </ul>
  );
}

function AnswerView(props: {
  exchange: Exchange;
  answer: Answer;
  inspected: boolean;
  onInspect: () => void;
  onRate: (rated: "up" | "down") => void;
  onAgain?: () => void;
}) {
  const { exchange, answer } = props;
  const [copied, copy] = useCopy();
  const fromWeb = answer.basis === "web";
  const documents = fromWeb ? [] : [...new Set(answer.sources.map((s) => s.document))];
  const text = fromWeb ? linkCitations(answer) : answer.answer;

  const rate = async (correct: boolean) => {
    try {
      const result = await api.rate(answer.request_id, correct);
      props.onRate(correct ? "up" : "down");
      toast(result.evicted_from_cache ? "Thanks. This answer will not be reused." : "Thanks for the feedback");
    } catch (error) {
      toast((error as Error).message, true);
    }
  };

  return (
    <div className="answer">
      <div className="answer-head">
        <BasisTag basis={answer.basis ?? "documents"} />
        {answer.basis !== "none" &&
          documents.length > 0 && (
            <button type="button" className="cited" title={documents.join(", ")} onClick={props.onInspect}>
              <span className="ellipsis">{documents[0]}</span>
              {documents.length > 1 && ` and ${documents.length - 1} more`}
            </button>
          )}
        {fromWeb && answer.searched_at && <span className="muted searched">Searched {ago(answer.searched_at)}</span>}
      </div>
      {answer.question && <p className="understood">Understood as: {answer.question}</p>}
      <Markdown text={text} />
      {fromWeb && <WebSources answer={answer} />}
      <div className="answer-foot">
        <IconButton icon={copied ? "check" : "copy"} label="Copy answer" onClick={() => copy(answer.answer)} />
        <IconButton icon="up" label="Good answer" pressed={exchange.rated === "up"} onClick={() => rate(true)} />
        <IconButton icon="down" label="Bad answer" pressed={exchange.rated === "down"} onClick={() => rate(false)} />
        {props.onAgain && <IconButton icon="again" label="Answer again without the cache" onClick={props.onAgain} />}
        <button
          type="button"
          className="path"
          data-route={answer.route}
          aria-expanded={props.inspected}
          onClick={props.onInspect}
        >
          <span className="route">{ROUTES[answer.route]}</span>
          <span>{duration(answer.latency_ms)}</span>
          <Icon name="chevron" />
        </button>
      </div>
    </div>
  );
}
