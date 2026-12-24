import { type ReactNode, useEffect, useRef, useState } from "react";
import type { Basis, Route } from "./api";
import { BASES, ROUTES } from "./format";

const ICONS = {
  chat: "M20.500 11.500a7.500 7.500 0 0 1-7.500 7.500H4.500l1.800-2.700a7.500 7.500 0 1 1 14.200-4.800Z",
  documents: "M7 3h7l5 5v13H7zM14 3v5h5M10 13h6M10 17h6",
  analytics: "M4 20h16M7 16v-5M12 16V6M17 16v-8",
  settings: "M4 7h10M18 7h2M4 17h2M10 17h10M16 5v4M8 15v4",
  general: "M9.500 17h5M10 20.500h4M12 3.500a6 6 0 0 0-3.500 10.900c.700.600 1 1.300 1 2.600h5c0-1.300.300-2 1-2.600A6 6 0 0 0 12 3.500Z",
  web: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18ZM3 12h18M12 3c5 5 5 13 0 18M12 3c-5 5-5 13 0 18",
  send: "M12 19V5M6 11l6-6 6 6",
  stop: "M7.500 7.500h9v9h-9z",
  up: "M7 11v9H4v-9zM7 11l4-8c1.700 0 2.600 1.200 2.300 2.800L12.600 9H19a2 2 0 0 1 2 2.400l-1.300 7A2 2 0 0 1 17.700 20H7",
  down: "M7 13V4H4v9zM7 13l4 8c1.700 0 2.600-1.200 2.300-2.800L12.600 15H19a2 2 0 0 0 2-2.400l-1.300-7A2 2 0 0 0 17.700 4H7",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1",
  check: "M5 12.500l4.500 4.500L19 7.500",
  again: "M20 11a8 8 0 1 0-2.300 6.300M20 5v6h-6",
  edit: "M4 20h4L19 9l-4-4L4 16zM13 7l4 4",
  trash: "M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5",
  upload: "M12 16V4M7 9l5-5 5 5M4 16v4h16v-4",
  chevron: "M9 6l6 6-6 6",
  search: "M10.500 4a6.500 6.500 0 1 0 0 13 6.500 6.500 0 0 0 0-13ZM15.300 15.300 20 20",
  close: "M6 6l12 12M18 6 6 18",
  menu: "M4 7h16M4 12h16M4 17h16",
  plus: "M12 5v14M5 12h14",
  route: "M4 12h5M9 12c4 0 3-6 7-6h4M9 12c4 0 3 6 7 6h4",
};
export type IconName = keyof typeof ICONS;

export function Icon({ name }: { name: IconName }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
      <path d={ICONS[name]} />
    </svg>
  );
}

/** Same drawing as public/icon.svg, in the colours of the chosen theme. */
export function Logo() {
  return (
    <svg className="logo" viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="8" />
      <path d="M6.5 16h6c5 0 4-6.5 9.5-6.5h3.5M12.5 16c5 0 4 6.5 9.5 6.5h3.5" />
    </svg>
  );
}

export function IconButton(props: {
  icon: IconName;
  label: string;
  onClick: () => void;
  pressed?: boolean;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      className="icon-button"
      aria-label={props.label}
      title={props.label}
      aria-pressed={props.pressed}
      disabled={props.disabled}
      onClick={props.onClick}
    >
      <Icon name={props.icon} />
    </button>
  );
}

export function RouteTag({ route }: { route: Route }) {
  return (
    <span className="route" data-route={route}>
      {ROUTES[route] ?? route}
    </span>
  );
}

export function BasisTag({ basis }: { basis: Basis }) {
  const icon = { documents: "documents", web: "web", general: "general", none: "search" } as const;
  return (
    <span className="basis" data-basis={basis}>
      <Icon name={icon[basis]} />
      {BASES[basis]}
    </span>
  );
}

export function PageHeader({ title, note, children }: { title: string; note?: string; children?: ReactNode }) {
  return (
    <header className="page-header">
      <div>
        <h1>{title}</h1>
        {note && <p className="muted">{note}</p>}
      </div>
      <div className="page-actions">{children}</div>
    </header>
  );
}

export function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    if (!dialog.open) dialog.showModal(); // traps focus and closes on Escape
    return () => dialog.close();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-label={title}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onMouseDown={(event) => event.target === ref.current && onClose()}
    >
      <div className="dialog-body">
        <header>
          <h2>{title}</h2>
          <IconButton icon="close" label="Close" onClick={onClose} />
        </header>
        {children}
      </div>
    </dialog>
  );
}

export function Confirm(props: {
  title: string;
  action: string;
  children: ReactNode;
  onConfirm: () => void;
  onClose: () => void;
}) {
  return (
    <Dialog title={props.title} onClose={props.onClose}>
      <p>{props.children}</p>
      <div className="actions">
        <button onClick={props.onClose}>Cancel</button>
        <button className="danger" onClick={props.onConfirm}>
          {props.action}
        </button>
      </div>
    </Dialog>
  );
}

/** Copy text. Returns whether it was just copied, and the function to do it. */
export function useCopy(): [boolean, (text: string) => void] {
  const [copied, setCopied] = useState(false);
  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      toast("The browser does not allow copying here.", true);
      return;
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return [copied, copy];
}

interface Toast {
  id: number;
  text: string;
  bad: boolean;
}
let show: (text: string, bad: boolean) => void = () => {};
export const toast = (text: string, bad = false) => show(text, bad);

export function Toaster() {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const next = useRef(0);
  useEffect(() => {
    show = (text, bad) => {
      const id = next.current++;
      setToasts((list) => [...list.slice(-2), { id, text, bad }]);
      setTimeout(() => setToasts((list) => list.filter((t) => t.id !== id)), bad ? 7000 : 3000);
    };
    return () => {
      show = () => {};
    };
  }, []);
  return (
    <div className="toasts" role="status">
      {toasts.map((t) => (
        <div key={t.id} className={t.bad ? "toast bad" : "toast"}>
          {t.text}
        </div>
      ))}
    </div>
  );
}
