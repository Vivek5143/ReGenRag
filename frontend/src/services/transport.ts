/** One cookie policy for session, document and evaluation requests. */
export const API_ORIGIN = (
  import.meta.env.VITE_API_BASE_URL ?? (import.meta.env.DEV ? "http://127.0.0.1:8000" : "")
).replace(/\/+$/, "");

export async function apiFetch(url: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  if (init.method && init.method !== "GET") headers.set("X-ReGenRAG", "1");
  const response = await fetch(url, { ...init, headers, credentials: "include" });
  if (response.status === 401 && !url.endsWith("/auth/login")) {
    window.dispatchEvent(new Event("regenrag:unauthorized"));
  }
  return response;
}

export interface Account {
  required: boolean;
  username: string | null;
}

const AUTH = API_ORIGIN + "/api/v1/auth";

export async function checkAccount(): Promise<Account> {
  const response = await apiFetch(AUTH + "/session");
  if (!response.ok) throw new Error("Unable to check your sign-in status.");
  return response.json();
}

export async function signIn(username: string, password: string): Promise<Account> {
  const response = await apiFetch(AUTH + "/login", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (response.status === 429) throw new Error("Too many attempts. Please wait a minute.");
  if (!response.ok) throw new Error("Sign-in failed. Check your username and password.");
  const account = await checkAccount();
  if (!account.username) throw new Error("Sign-in requires HTTPS and browser cookies.");
  return account;
}

export async function signOut(): Promise<void> {
  const response = await apiFetch(AUTH + "/logout", { method: "POST" });
  if (!response.ok) throw new Error("Sign-out failed. Please try again.");
}
