import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError, closeSession, createSession, getSession, listDocuments, querySession, uploadDocument,
} from "../services/api";
import type { SessionInfo, UploadedDocument } from "../types/session";

const storageKey = "regenrag.session";

function remember(id: string | null) {
  try {
    if (id) sessionStorage.setItem(storageKey, id);
    else sessionStorage.removeItem(storageKey);
  } catch {
    // Storage may be blocked. The active tab can still use the workspace in memory.
  }
}

function active(session: SessionInfo) {
  return session.status === "ACTIVE" && Date.parse(session.expires_at) > Date.now();
}

async function openWorkspace() {
  let id: string | null = null;
  try { id = sessionStorage.getItem(storageKey); } catch { /* Private browsing */ }
  if (id) {
    try {
      const session = await getSession(id);
      if (active(session)) return { session, documents: await listDocuments(id) };
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 404)) throw error;
    }
    remember(null);
  }
  const session = await createSession();
  remember(session.session_id);
  return { session, documents: [] };
}

function message(error: unknown) {
  return error instanceof Error && !(error instanceof TypeError)
    ? error.message : "Couldn’t reach the server. Check your connection and try again.";
}

export function useWorkspace() {
  const [session, setSession] = useState<SessionInfo | null>(null);
  const [documents, setDocuments] = useState<UploadedDocument[]>([]);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [uploading, setUploading] = useState("");
  const [asking, setAsking] = useState(false);
  const [closing, setClosing] = useState(false);
  const opening = useRef<ReturnType<typeof openWorkspace> | null>(null);
  const id = session?.session_id;
  const busy = !!uploading || closing || asking;
  const processing = documents.some(d => d.status === "UPLOADED" || d.status === "PROCESSING");
  const ready = documents.some(d => d.status === "PROCESSED");

  const connect = useCallback(async () => {
    setError("");
    setSession(null);
    setDocuments([]);
    try {
      // React StrictMode replays effects. Both mounts must share the same POST.
      opening.current ??= openWorkspace();
      const workspace = await opening.current;
      setSession(workspace.session);
      setDocuments(workspace.documents);
    } catch (err) {
      setError(message(err));
    } finally {
      opening.current = null;
    }
  }, []);

  useEffect(() => { void connect(); }, [connect]);

  const renew = useCallback(() => {
    remember(null);
    setNotice("Your previous workspace expired. Upload a PDF to continue.");
    void connect();
  }, [connect]);

  useEffect(() => {
    if (!session || busy) return;
    let cancelled = false;
    const check = async () => {
      try {
        const current = await getSession(session.session_id);
        if (cancelled) return;
        if (!active(current)) renew();
        else setSession(current);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 404) renew();
        else setError(message(err));
      }
    };
    const timer = window.setTimeout(check, Math.max(0, Date.parse(session.expires_at) - Date.now()) + 500);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [session, busy, renew]);

  useEffect(() => {
    if (!id || !processing || busy) return;
    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const docs = await listDocuments(id);
        if (!cancelled) setDocuments(docs);
      } catch (err) {
        if (!cancelled) setError(message(err));
      }
    }, 3000);
    return () => { cancelled = true; clearInterval(timer); };
  }, [id, processing, busy]);

  const refresh = async (sessionId: string) => {
    try {
      const current = await getSession(sessionId);
      if (active(current)) setSession(current);
      else renew();
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) renew();
      else setError(message(err));
    }
  };

  async function upload(file: File) {
    if (!id || busy) return;
    setNotice("");
    if (!/\.pdf$/i.test(file.name)) {
      setError("Choose a PDF file to upload.");
      return;
    }
    setUploading(file.name);
    setError("");
    try {
      const document = await uploadDocument(id, file);
      setDocuments(previous => [...previous, document]);
      await refresh(id);
    } catch (err) {
      if (err instanceof ApiError && [404, 409].includes(err.status)) renew();
      else {
        setError(message(err));
        // Processing errors can leave a failed file on the server.
        try { setDocuments(await listDocuments(id)); } catch { /* Keep the upload error. */ }
      }
    } finally {
      setUploading("");
    }
  }

  async function ask(question: string) {
    if (!id || busy || !ready) throw new Error("Upload a PDF first.");
    setAsking(true);
    setError("");
    try {
      const answer = await querySession(id, { question });
      await refresh(id);
      return answer;
    } catch (err) {
      if (err instanceof ApiError && [404, 409].includes(err.status)) await refresh(id);
      throw new Error(message(err));
    } finally {
      setAsking(false);
    }
  }

  async function clear() {
    if (!id || busy) return;
    setClosing(true);
    try {
      await closeSession(id);
      remember(null);
      setNotice("");
      await connect();
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) renew();
      else setError(message(err));
    } finally {
      setClosing(false);
    }
  }

  return {
    session, documents, uploading, asking, processing, ready, busy, closing, error, notice,
    ask, upload, clear, connect, dismiss: () => { setError(""); setNotice(""); },
  };
}

export type Workspace = ReturnType<typeof useWorkspace>;
