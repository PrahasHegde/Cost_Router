import { useCallback, useEffect, useRef, useState } from "react";
import { api, type DocumentInfo } from "../api";
import { Dialog, Icon, PageHeader } from "../components";

interface Status {
  text: string;
  bad?: boolean;
}

export function Documents() {
  const [documents, setDocuments] = useState<DocumentInfo[] | null>(null);
  const [status, setStatus] = useState<Status[]>([]);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [deleting, setDeleting] = useState<string | null>(null);
  const picker = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    try {
      setDocuments(await api.documents());
    } catch (error) {
      setDocuments([]);
      setStatus([{ text: (error as Error).message, bad: true }]);
    }
  }, []);
  useEffect(() => void load(), [load]);

  async function upload(files: File[]) {
    setBusy(true);
    const results: Status[] = [];
    for (const file of files) {
      if (!/\.(txt|md)$/i.test(file.name)) {
        results.push({ text: `${file.name}: only .txt and .md files are supported`, bad: true });
        continue;
      }
      setStatus([...results, { text: `Indexing ${file.name}…` }]);
      try {
        const result = await api.addDocument(file.name, await file.text());
        results.push({ text: `${file.name}: ${result.status}` });
      } catch (error) {
        results.push({ text: `${file.name}: ${(error as Error).message}`, bad: true });
      }
    }
    setStatus(results);
    setBusy(false);
    load();
  }

  async function remove(name: string) {
    setDeleting(null);
    try {
      await api.deleteDocument(name);
      setStatus([{ text: `${name} deleted` }]);
    } catch (error) {
      setStatus([{ text: (error as Error).message, bad: true }]);
    }
    load();
  }

  async function clearCache() {
    try {
      await api.clearCache();
      setStatus([{ text: "Cache cleared" }]);
    } catch (error) {
      setStatus([{ text: (error as Error).message, bad: true }]);
    }
  }

  return (
    <div className="page">
      <PageHeader title="Documents">
        <button onClick={clearCache}>Clear cache</button>
        <button className="primary" onClick={() => picker.current?.click()} disabled={busy}>
          <Icon name="upload" /> Add files
        </button>
      </PageHeader>
      <input
        ref={picker}
        type="file"
        accept=".txt,.md"
        multiple
        hidden
        onChange={(event) => {
          upload([...(event.target.files ?? [])]);
          event.target.value = "";
        }}
      />
      <div
        className="drop"
        data-active={dragging}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          if (!busy) upload([...event.dataTransfer.files]);
        }}
      >
        Drop .txt or .md files here. A file with the same name replaces the old version, and changes clear the cache.
      </div>
      <ul className="status" role="status">
        {status.map((s) => (
          <li key={s.text} className={s.bad ? "bad" : ""}>
            {s.text}
          </li>
        ))}
      </ul>
      {documents?.length === 0 && <p className="empty">No documents yet.</p>}
      {!!documents?.length && (
        <ul className="documents">
          {documents.map((d) => (
            <li key={d.document}>
              <Icon name="documents" />
              <span className="name">{d.document}</span>
              <span className="muted">
                {d.chunks} passage{d.chunks === 1 ? "" : "s"}
              </span>
              <button className="quiet" aria-label={`Delete ${d.document}`} onClick={() => setDeleting(d.document)}>
                <Icon name="trash" />
              </button>
            </li>
          ))}
        </ul>
      )}
      {deleting && (
        <Dialog title="Delete document?" onClose={() => setDeleting(null)}>
          <p>
            <strong>{deleting}</strong> will no longer be used in answers. This cannot be undone.
          </p>
          <div className="actions">
            <button onClick={() => setDeleting(null)}>Cancel</button>
            <button className="danger" onClick={() => remove(deleting)}>
              Delete
            </button>
          </div>
        </Dialog>
      )}
    </div>
  );
}
