import { useCallback, useEffect, useRef, useState } from "react";
import { type Answer, api, type Connection, type Message, type Mode } from "./api";

export interface Exchange {
  id: string;
  question: string;
  answer?: Answer;
  error?: string;
  rated?: "up" | "down";
}

export interface Chat {
  id: string;
  title: string;
  updated: number;
  exchanges: Exchange[];
}

const MAX_CHATS = 100;
const HISTORY = 3; // earlier exchanges sent along, so that follow-ups work

export const isPending = (e: Exchange) => !e.answer && !e.error;
export const newId = () => crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;

/** Chats belong to one workspace. The key is only used as a short checksum. */
function storageKey({ tenant, apiKey }: Connection): string {
  let sum = 0;
  for (const char of apiKey) sum = (sum * 31 + char.charCodeAt(0)) >>> 0;
  return `chats:${tenant || "default"}:${sum.toString(36)}`;
}

function load(key: string): Chat[] {
  try {
    const chats: Chat[] = JSON.parse(localStorage.getItem(key) ?? "[]");
    // A request that was running during a reload will never report back.
    return chats.map((chat) => ({
      ...chat,
      exchanges: chat.exchanges.map((e) => (isPending(e) ? { ...e, error: "Interrupted by a page reload." } : e)),
    }));
  } catch {
    return [];
  }
}

function save(key: string, chats: Chat[]) {
  // If the browser's storage is full, forget the oldest chats.
  for (let count = Math.min(chats.length, MAX_CHATS); count >= 0; count = Math.floor(count / 2)) {
    try {
      localStorage.setItem(key, JSON.stringify(chats.slice(0, count)));
      return;
    } catch {
      if (count === 0) return;
    }
  }
}

/** All chats of a workspace, newest first, kept in this browser only. */
export function useChats(connection: Connection) {
  const key = storageKey(connection);
  const [chats, setChats] = useState<Chat[]>(() => load(key));
  const running = useRef(new Map<string, AbortController>());

  useEffect(() => save(key, chats), [key, chats]);

  const change = useCallback((id: string, update: (chat: Chat) => Chat) => {
    setChats((list) => list.map((chat) => (chat.id === id ? update(chat) : chat)));
  }, []);

  const changeExchange = useCallback(
    (chatId: string, id: string, values: Partial<Exchange>) =>
      change(chatId, (chat) => ({
        ...chat,
        exchanges: chat.exchanges.map((e) => (e.id === id ? { ...e, ...values } : e)),
      })),
    [change],
  );

  /** Ask in an existing chat or a new one. Pass `replaces` to answer the last question again. */
  async function ask(
    chat: Chat | undefined,
    question: string,
    options: { mode: Mode; useCache: boolean; replaces?: string; chatId?: string },
  ) {
    const chatId = chat?.id ?? options.chatId ?? newId();
    const id = newId();
    const earlier = (chat?.exchanges ?? []).filter((e) => e.id !== options.replaces);
    const updated: Chat = {
      id: chatId,
      title: chat?.title ?? question.slice(0, 80),
      updated: Date.now(),
      exchanges: [...earlier, { id, question }],
    };
    setChats((list) => [updated, ...list.filter((c) => c.id !== chatId)]);

    const history: Message[] = earlier
      .filter((e) => e.answer)
      .slice(-HISTORY)
      .flatMap((e) => [
        { role: "user", content: e.answer!.question ?? e.question },
        { role: "assistant", content: e.answer!.answer },
      ]);
    const controller = new AbortController();
    running.current.set(chatId, controller);
    try {
      const { mode, useCache } = options;
      const answer = await api.ask(question, { mode, useCache, history, signal: controller.signal });
      changeExchange(chatId, id, { answer });
    } catch (error) {
      changeExchange(chatId, id, { error: (error as Error).message });
    } finally {
      running.current.delete(chatId);
    }
  }

  const stop = (chatId: string) => running.current.get(chatId)?.abort();

  return {
    chats,
    ask,
    stop,
    changeExchange,
    rename: (id: string, title: string) => change(id, (chat) => ({ ...chat, title })),
    remove: (id: string) => {
      stop(id);
      setChats((list) => list.filter((chat) => chat.id !== id));
    },
    clear: () => {
      for (const controller of running.current.values()) controller.abort();
      setChats([]);
    },
  };
}

export type Chats = ReturnType<typeof useChats>;
