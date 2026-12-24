import { type FormEvent, useCallback, useEffect, useState } from "react";
import { api, type Connection, type Info, loadConnection, saveConnection } from "./api";
import { type Chat, type Chats, useChats } from "./chats";
import { Confirm, Dialog, Icon, IconButton, toast, Toaster } from "./components";
import { shortModel } from "./format";
import { Analytics } from "./pages/Analytics";
import { Ask } from "./pages/Ask";
import { Documents } from "./pages/Documents";

/** "#/documents", "#/analytics", "#/chat/<id>", or anything else for a new chat. */
function currentPlace(): { page: "chat" | "documents" | "analytics"; chatId?: string } {
  const [page, id] = location.hash.replace(/^#\/?/, "").split("/");
  if (page === "documents" || page === "analytics") return { page };
  return { page: "chat", chatId: page === "chat" ? id : undefined };
}

const THEMES = { system: "System", light: "Light", dark: "Dark" } as const;
type Theme = keyof typeof THEMES;

function useTheme(): [Theme, (theme: Theme) => void] {
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = localStorage.getItem("theme");
    return saved === "light" || saved === "dark" ? saved : "system";
  });
  useEffect(() => {
    localStorage.setItem("theme", theme);
    const system = matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      const dark = theme === "dark" || (theme === "system" && system.matches);
      document.documentElement.dataset.theme = dark ? "dark" : "light";
    };
    apply();
    system.addEventListener("change", apply);
    return () => system.removeEventListener("change", apply);
  }, [theme]);
  return [theme, setTheme];
}

export function App() {
  const [connection, setConnection] = useState<Connection>(loadConnection);
  const [theme, setTheme] = useTheme();
  const connect = useCallback((next: Connection) => {
    saveConnection(next);
    setConnection(next);
    location.hash = "#/";
  }, []);
  // Remounting loads the chats and data of the new workspace.
  return (
    <>
      <Workspace
        key={`${connection.tenant}|${connection.apiKey}`}
        connection={connection}
        connect={connect}
        theme={theme}
        setTheme={setTheme}
      />
      <Toaster />
    </>
  );
}

interface WorkspaceProps {
  connection: Connection;
  connect: (connection: Connection) => void;
  theme: Theme;
  setTheme: (theme: Theme) => void;
}

function Workspace({ connection, connect, theme, setTheme }: WorkspaceProps) {
  const [place, setPlace] = useState(currentPlace);
  const [info, setInfo] = useState<Info | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const chats = useChats(connection);
  const chat = chats.chats.find((c) => c.id === place.chatId);
  const title = { chat: chat?.title ?? "New chat", documents: "Documents", analytics: "Analytics" }[place.page];

  useEffect(() => {
    const onHash = () => {
      setPlace(currentPlace());
      setMenuOpen(false);
    };
    addEventListener("hashchange", onHash);
    return () => removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    document.title = `${title} · RAG Cost Router`;
  }, [title]);

  useEffect(() => {
    api
      .info()
      .then((result) => {
        setInfo(result);
        if (result.auth_required && !connection.apiKey) setSettingsOpen(true);
      })
      .catch(() => setInfo(null)); // the status below reports connection problems
    api.problem().then(setProblem);
  }, [connection.apiKey]);

  return (
    <div className="shell" data-menu={menuOpen}>
      <Sidebar
        chats={chats}
        page={place.page}
        chatId={place.chatId}
        info={info}
        problem={problem}
        workspace={connection.tenant || "Default workspace"}
        onSettings={() => setSettingsOpen(true)}
      />
      <button className="scrim" aria-label="Close menu" tabIndex={-1} onClick={() => setMenuOpen(false)} />
      <main>
        <div className="mobile-bar">
          <IconButton icon="menu" label="Open menu" onClick={() => setMenuOpen(true)} />
          <span className="ellipsis">{title}</span>
          <IconButton icon="plus" label="New chat" onClick={() => (location.hash = "#/")} />
        </div>
        {place.page === "chat" && <Ask key={place.chatId ?? "new"} chat={chat} chats={chats} info={info} />}
        {place.page === "documents" && <Documents />}
        {place.page === "analytics" && <Analytics />}
      </main>
      {settingsOpen && (
        <Settings
          connection={connection}
          keyRequired={info?.auth_required ?? false}
          theme={theme}
          setTheme={setTheme}
          chatCount={chats.chats.length}
          onClearChats={() => {
            chats.clear();
            location.hash = "#/";
            toast("All chats deleted");
          }}
          onSave={connect}
          onClose={() => setSettingsOpen(false)}
        />
      )}
    </div>
  );
}

function groupByAge(chats: Chat[]): [string, Chat[]][] {
  const midnight = new Date().setHours(0, 0, 0, 0);
  const day = 86_400_000;
  const groups: [string, Chat[]][] = [
    ["Today", chats.filter((c) => c.updated >= midnight)],
    ["Yesterday", chats.filter((c) => c.updated < midnight && c.updated >= midnight - day)],
    ["Last 7 days", chats.filter((c) => c.updated < midnight - day && c.updated >= midnight - 7 * day)],
    ["Older", chats.filter((c) => c.updated < midnight - 7 * day)],
  ];
  return groups.filter(([, list]) => list.length > 0);
}

function Sidebar(props: {
  chats: Chats;
  page: string;
  chatId?: string;
  info: Info | null;
  problem: string | null;
  workspace: string;
  onSettings: () => void;
}) {
  const { chats, info } = props;
  const [search, setSearch] = useState("");
  const [renaming, setRenaming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<Chat | null>(null);
  const words = search.toLowerCase().trim();
  const found = chats.chats.filter(
    (c) =>
      !words ||
      c.title.toLowerCase().includes(words) ||
      c.exchanges.some((e) => `${e.question} ${e.answer?.answer ?? ""}`.toLowerCase().includes(words)),
  );

  const rename = (chat: Chat, title: string) => {
    setRenaming(null);
    if (title.trim()) chats.rename(chat.id, title.trim());
  };

  return (
    <aside className="sidebar">
      <a className="brand" href="#/">
        <img src="/icon.svg" alt="" width="28" height="28" />
        RAG Cost Router
      </a>
      <a className="new-chat" href="#/">
        <Icon name="plus" /> New chat
      </a>
      <nav aria-label="Main">
        <a href="#/documents" aria-current={props.page === "documents" ? "page" : undefined}>
          <Icon name="documents" /> Documents
        </a>
        <a href="#/analytics" aria-current={props.page === "analytics" ? "page" : undefined}>
          <Icon name="analytics" /> Analytics
        </a>
      </nav>
      <div className="history">
        {chats.chats.length > 0 && (
          <label className="search">
            <Icon name="search" />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search chats"
              aria-label="Search chats"
            />
          </label>
        )}
        {groupByAge(found).map(([name, list]) => (
          <section key={name}>
            <h2>{name}</h2>
            <ul>
              {list.map((chat) => (
                <li key={chat.id} data-current={props.page === "chat" && chat.id === props.chatId}>
                  {renaming === chat.id ? (
                    <input
                      autoFocus
                      aria-label="Chat name"
                      defaultValue={chat.title}
                      maxLength={80}
                      onFocus={(e) => e.target.select()}
                      onBlur={(e) => rename(chat, e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") e.currentTarget.blur();
                        if (e.key === "Escape") setRenaming(null);
                      }}
                    />
                  ) : (
                    <>
                      <a href={`#/chat/${chat.id}`} title={chat.title}>
                        {chat.title}
                      </a>
                      <span className="row-actions">
                        <IconButton icon="edit" label={`Rename ${chat.title}`} onClick={() => setRenaming(chat.id)} />
                        <IconButton icon="trash" label={`Delete ${chat.title}`} onClick={() => setDeleting(chat)} />
                      </span>
                    </>
                  )}
                </li>
              ))}
            </ul>
          </section>
        ))}
        {words && found.length === 0 && <p className="muted">No chat contains this.</p>}
      </div>
      <button className="workspace" onClick={props.onSettings}>
        <span className="status-dot" data-ok={!props.problem} />
        <span className="workspace-text">
          <strong className="ellipsis">{props.workspace}</strong>
          <small className="ellipsis" title={props.problem ?? undefined}>
            {props.problem ??
              (info ? `${shortModel(info.models.small.name)} and ${shortModel(info.models.large.name)}` : "Connecting")}
          </small>
        </span>
        <Icon name="settings" />
      </button>
      {deleting && (
        <Confirm
          title="Delete this chat?"
          action="Delete"
          onClose={() => setDeleting(null)}
          onConfirm={() => {
            chats.remove(deleting.id);
            if (deleting.id === props.chatId) location.hash = "#/";
            setDeleting(null);
          }}
        >
          <strong>{deleting.title}</strong> will be removed from this browser. This cannot be undone.
        </Confirm>
      )}
    </aside>
  );
}

function Settings(props: {
  connection: Connection;
  keyRequired: boolean;
  theme: Theme;
  setTheme: (theme: Theme) => void;
  chatCount: number;
  onClearChats: () => void;
  onSave: (connection: Connection) => void;
  onClose: () => void;
}) {
  const [draft, setDraft] = useState(props.connection);
  const [clearing, setClearing] = useState(false);
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const next = { tenant: draft.tenant.trim(), apiKey: draft.apiKey.trim() };
    if (next.tenant !== props.connection.tenant || next.apiKey !== props.connection.apiKey) props.onSave(next);
    props.onClose();
  };
  return (
    <Dialog title="Settings" onClose={props.onClose}>
      <form onSubmit={submit}>
        <fieldset className="field">
          <legend>Theme</legend>
          <div className="segmented">
            {(Object.keys(THEMES) as Theme[]).map((name) => (
              <label key={name}>
                <input
                  type="radio"
                  name="theme"
                  checked={props.theme === name}
                  onChange={() => props.setTheme(name)}
                />
                {THEMES[name]}
              </label>
            ))}
          </div>
        </fieldset>
        <label className="field">
          <span>Workspace</span>
          <input
            value={draft.tenant}
            onChange={(e) => setDraft({ ...draft, tenant: e.target.value })}
            placeholder="default"
            pattern="[A-Za-z0-9_.\-]{1,64}"
            title="Letters, digits, dots, dashes and underscores"
            autoComplete="off"
          />
          <small>Each workspace (tenant) has its own documents, chats, cache and budget.</small>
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
        <div className="field">
          <span>Chats</span>
          {clearing ? (
            <div className="inline-confirm">
              Delete all {props.chatCount} chats for good?
              <button type="button" onClick={() => setClearing(false)}>
                Keep
              </button>
              <button
                type="button"
                className="danger"
                onClick={() => {
                  props.onClearChats();
                  setClearing(false);
                }}
              >
                Delete all
              </button>
            </div>
          ) : (
            <div className="inline-confirm">
              Stored in this browser only
              <button type="button" disabled={props.chatCount === 0} onClick={() => setClearing(true)}>
                Delete all chats
              </button>
            </div>
          )}
        </div>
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
