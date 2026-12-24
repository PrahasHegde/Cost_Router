import { useCallback, useEffect, useRef, useState } from "react";
import { api, type DocumentInfo } from "../api";
import { Confirm, Icon, IconButton, PageHeader, toast } from "../components";

const TYPES: Record<string, string> = { pdf: "PDF", docx: "Word", md: "Markdown", txt: "Text" };
const ACCEPT = Object.keys(TYPES).map((type) => `.${type}`).join(",");
const extension = (name: string) => name.split(".").pop()!.toLowerCase();

export function Documents() {
  const [documents, setDocuments] = useState<DocumentInfo[] | null>(null);
  const [error, setError] = useState("");
  const [progress, setProgress] = useState("");
  const [search, setSearch] = useState("");
  const [dragging, setDragging] = useState(false);
  const [deleting, setDeleting] = useState<string | null>(null);
  const picker = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    try {
      setDocuments(await api.documents());
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);
  useEffect(() => void load(), [load]);

  async function upload(files: File[]) {
    let done = 0;
    for (const [index, file] of files.entries()) {
      setProgress(`Reading ${file.name} (${index + 1} of ${files.length})`);
      try {
        await api.addDocument(file);
        done++;
      } catch (e) {
        toast(`${file.name}: ${(e as Error).message}`, true);
      }
    }
    setProgress("");
    if (done) toast(done === 1 ? "1 document is ready" : `${done} documents are ready`);
    load();
  }

  const run = async (action: () => Promise<unknown>, message: string) => {
    try {
      await action();
      toast(message);
    } catch (e) {
      toast((e as Error).message, true);
    }
    load();
  };

  const shown = documents?.filter((d) => d.document.toLowerCase().includes(search.toLowerCase().trim())) ?? [];
  const passages = documents?.reduce((sum, d) => sum + d.chunks, 0) ?? 0;

  return (
    <div className="page">
      <PageHeader
        title="Documents"
        note={documents ? `${documents.length} documents, split into ${passages} searchable passages` : undefined}
      >
        <button onClick={() => run(api.clearCache, "Cached answers cleared")}>Clear cached answers</button>
        <button className="primary" onClick={() => picker.current?.click()} disabled={!!progress}>
          <Icon name="upload" /> Add files
        </button>
      </PageHeader>
      <input
        ref={picker}
        type="file"
        accept={ACCEPT}
        multiple
        hidden
        onChange={(event) => {
          upload([...(event.target.files ?? [])]);
          event.target.value = "";
        }}
      />
      {error && (
        <div className="error-box" role="alert">
          <span>{error}</span>
          <button onClick={load}>Try again</button>
        </div>
      )}
      <div
        className="drop"
        data-active={dragging}
        role="status"
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          if (!progress) upload([...event.dataTransfer.files]);
        }}
      >
        <Icon name="upload" />
        <strong>{progress || "Drop files here"}</strong>
        <span>PDF, Word (.docx), text and Markdown. A file with the same name replaces the old version.</span>
      </div>
      {documents && documents.length > 0 && (
        <section className="card table-card">
          <label className="search">
            <Icon name="search" />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search documents"
              aria-label="Search documents"
            />
          </label>
          <table>
            <thead>
              <tr>
                <th>Name</th>
                <th>Type</th>
                <th className="num">Passages</th>
                <th aria-label="Actions" />
              </tr>
            </thead>
            <tbody>
              {shown.map((d) => (
                <tr key={d.document}>
                  <td className="wide">
                    <span className="file">
                      <Icon name="documents" /> {d.document}
                    </span>
                  </td>
                  <td className="muted">{TYPES[extension(d.document)] ?? "Text"}</td>
                  <td className="num">{d.chunks}</td>
                  <td className="num">
                    <IconButton icon="trash" label={`Delete ${d.document}`} onClick={() => setDeleting(d.document)} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {shown.length === 0 && <p className="empty">No document has this name.</p>}
        </section>
      )}
      {deleting && (
        <Confirm
          title="Delete this document?"
          action="Delete"
          onClose={() => setDeleting(null)}
          onConfirm={() => {
            run(() => api.deleteDocument(deleting), `${deleting} deleted`);
            setDeleting(null);
          }}
        >
          <strong>{deleting}</strong> will no longer be used in answers. This cannot be undone.
        </Confirm>
      )}
    </div>
  );
}
