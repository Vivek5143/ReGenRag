/** Thin API client for the ReGenRAG backend. */

import type {
  HealthStatus,
  SessionInfo,
  UploadedDocument,
} from "../types/session";
import type {
  QueryRequest,
  QueryResponse,
  SystemStatus,
} from "../types/query";

const API_ORIGIN = (
  import.meta.env.VITE_API_BASE_URL ?? (import.meta.env.DEV ? "http://127.0.0.1:8000" : "")
).replace(/\/+$/, "");
const BASE = `${API_ORIGIN}/api/v1`;
const HEALTH_URL = `${API_ORIGIN}/health`;
const READY_URL = `${API_ORIGIN}/ready`;

export class ApiError extends Error {
  constructor(public readonly status: number, message: string) {
    super(message);
  }
}

async function handle<T>(response: Response): Promise<T> {
  if (response.status === 204) {
    return undefined as T;
  }
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      const message = body?.error?.detail ?? body?.error?.message;
      if (typeof message === "string" && message.trim()) {
        detail = message;
      } else if (body?.detail) {
        detail = String(body.detail);
      }
    } catch {
      // non-JSON error body; keep the status text
      detail = `${detail}: ${response.statusText}`;
    }
    throw new ApiError(response.status, detail);
  }
  return response.json() as Promise<T>;
}

export async function createSession(): Promise<SessionInfo> {
  return handle(
    await fetch(`${BASE}/sessions`, { method: "POST" }),
  );
}

export async function getSession(sessionId: string): Promise<SessionInfo> {
  return handle(await fetch(`${BASE}/sessions/${sessionId}`));
}

export async function closeSession(sessionId: string): Promise<void> {
  return handle(await fetch(`${BASE}/sessions/${sessionId}`, { method: "DELETE" }));
}

export async function listDocuments(sessionId: string): Promise<UploadedDocument[]> {
  return handle(await fetch(`${BASE}/sessions/${sessionId}/documents`));
}

export async function uploadDocument(
  sessionId: string,
  file: File,
): Promise<UploadedDocument> {
  const form = new FormData();
  form.append("file", file);
  return handle(
    await fetch(`${BASE}/sessions/${sessionId}/documents`, {
      method: "POST",
      body: form,
    }),
  );
}

export async function querySession(
  sessionId: string,
  payload: QueryRequest,
): Promise<QueryResponse> {
  return handle(
    await fetch(`${BASE}/sessions/${sessionId}/query`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    }),
  );
}

export async function fetchHealth(): Promise<HealthStatus> {
  return handle(await fetch(HEALTH_URL));
}

export async function fetchReady(): Promise<HealthStatus> {
  return handle(await fetch(READY_URL));
}

export async function fetchSystemStatus(): Promise<SystemStatus> {
  const [healthResponse, readyResponse] = await Promise.all([
    fetch(HEALTH_URL),
    fetch(READY_URL),
  ]);

  const [health, ready] = await Promise.all([
    healthResponse.json(),
    readyResponse.json(),
  ]);

  return {
    health: {
      status: health.status,
      service: health.service,
    },
    ready: {
      status: ready.status,
      service: ready.service,
      database: ready.database,
    },
  };
}
