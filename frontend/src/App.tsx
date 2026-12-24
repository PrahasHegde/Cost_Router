import { type FormEvent, useCallback, useEffect, useState } from "react";
import { api, type Connection, type Info, loadConnection, saveConnection } from "./api";
import { Dialog, Icon, type IconName } from "./components";
import { shortModel } from "./format";
import { Analytics } from "./pages/Analytics";
import { Ask, type Exchange } from "./pages/Ask";
import { Documents } from "./pages/Documents";

const PAGES = { ask: "Ask", documents: "Documents", analytics: "Analytics" } as const;
type Page = keyof typeof PAGES;

const currentPage = (): Page => {
  const name = location.hash.replace(/^#\/?/, "");
  return name in PAGES ? (name as Page) : "ask";
};

function loadExchanges(): Exchange[] {
  try {
    const saved: Exchange[] = JSON.parse(sessionStorage.getItem("exchanges") ?? "[]");
    // A request that was running during a reload will never report back.
    return saved.map((e) => (e.answer || e.error ? e : { ...e, error: "Interrupted by a page reload." }));
  } catch {
    return [];
  }
}

function useTheme() {
  const [dark, setDark] = useState(() => {
    const saved = localStorage.getItem("theme");
    return saved ? saved === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  });
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  }, [dark]);
  const toggle = () => {
    localStorage.setItem("theme", dark ? "light" : "dark");
    setDark(!dark);
  };
  return { dark, toggle };
}

export function App() {
  const [page, setPage] = useState<Page>(currentPage);
  const [info, setInfo] = useState<Info | null>(null);
  const [connection, setConnection] = useState<Connection>(loadConnection);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [exchanges, setExchanges] = useState<Exchange[]>(loadExchanges);
  const theme = useTheme();

  useEffect(() => {
    const onHash = () => setPage(currentPage());
    addEventListener("hashchange", onHash);
    return () => removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    document.title = `${PAGES[page]} · RAG Cost Router`;
  }, [page]);

  useEffect(() => {
    sessionStorage.setItem("exchanges", JSON.stringify(exchanges.slice(-50)));
  }, [exchanges]);

  useEffect(() => {
    api
      .info()
      .then((result) => {
        setInfo(result);
        if (result.auth_required && !loadConnection().apiKey) setSettingsOpen(true);
      })
      .catch(() => setInfo(null)); // the pages report connection problems
  }, []);

  const connect = useCallback((next: Connection) => {
    const previous = loadConnection();
    saveConnection(next);
    setConnection(next);
    // Answers belong to one tenant's documents.
    if (previous.tenant !== next.tenant || previous.apiKey !== next.apiKey) setExchanges([]);
    setSettingsOpen(false);
  }, []);

  // Remounting a page reloads its data for the new tenant or key.
  const identity = `${connection.tenant}|${connection.apiKey}`;

  return (
    <div className="shell">
      <aside className="sidebar">
        <a className="brand" href="#/ask">
          <img src="/icon.svg" alt="" width="28" height="28" />
          <span>RAG Cost Router</span>
        </a>
        <nav aria-label="Main">
          {(Object.keys(PAGES) as Page[]).map((name) => (
            <a key={name} href={`#/${name}`} aria-current={page === name ? "page" : undefined}>
              <Icon name={name as IconName} />
              {PAGES[name]}
            </a>
          ))}
        </nav>
        <div className="sidebar-foot">
          {info && (
            <dl className="models">
              <dt data-route="small">Small</dt>
              <dd title={info.models.small.name}>{shortModel(info.models.small.name)}</dd>
              <dt data-route="large">Large</dt>
              <dd title={info.models.large.name}>{shortModel(info.models.large.name)}</dd>
            </dl>
          )}
          <button className="quiet" onClick={() => setSettingsOpen(true)}>
            <Icon name="settings" />
            <span className="ellipsis">{connection.tenant || "Default tenant"}</span>
          </button>
          <button className="quiet" onClick={theme.toggle}>
            <Icon name={theme.dark ? "sun" : "moon"} />
            <span>{theme.dark ? "Light theme" : "Dark theme"}</span>
          </button>
        </div>
      </aside>
      <main key={identity}>
        {page === "ask" && <Ask exchanges={exchanges} setExchanges={setExchanges} info={info} />}
        {page === "documents" && <Documents />}
        {page === "analytics" && <Analytics />}
      </main>
      {settingsOpen && (
        <Settings
          connection={connection}
          keyRequired={info?.auth_required ?? false}
          onSave={connect}
          onClose={() => setSettingsOpen(false)}
        />
      )}
    </div>
  );
}

function Settings(props: {
  connection: Connection;
  keyRequired: boolean;
  onSave: (connection: Connection) => void;
  onClose: () => void;
}) {
  const [draft, setDraft] = useState(props.connection);
  const submit = (event: FormEvent) => {
    event.preventDefault();
    props.onSave({ tenant: draft.tenant.trim(), apiKey: draft.apiKey.trim() });
  };
  return (
    <Dialog title="Connection" onClose={props.onClose}>
      <form onSubmit={submit}>
        <label className="field">
          <span>Tenant</span>
          <input
            value={draft.tenant}
            onChange={(e) => setDraft({ ...draft, tenant: e.target.value })}
            placeholder="default"
            pattern="[A-Za-z0-9_.\-]{1,64}"
            title="Letters, digits, dots, dashes and underscores"
            autoComplete="off"
          />
          <small>Each tenant has its own documents, cache and budget.</small>
        </label>
        <label className="field">
          <span>API key</span>
          <input
            type="password"
            value={draft.apiKey}
            onChange={(e) => setDraft({ ...draft, apiKey: e.target.value })}
            placeholder={props.keyRequired ? "Required by this server" : "Not required by this server"}
            autoComplete="off"
          />
          <small>This service's key, not your model provider's. Forgotten when you close the tab.</small>
        </label>
        <div className="actions">
          <button type="button" onClick={props.onClose}>
            Cancel
          </button>
          <button className="primary">Save</button>
        </div>
      </form>
    </Dialog>
  );
}
