/** One cookie policy for session, document and evaluation requests. */
export const API_ORIGIN = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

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
  email_accounts?: boolean;
  operator_login?: boolean;
  local_mail?: boolean;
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
  if (!response.ok) throw new Error("Sign-in failed. Check your login details and try again.");
  const account = await checkAccount();
  if (!account.username) throw new Error("Sign-in requires HTTPS and browser cookies.");
  return account;
}

export async function signOut(): Promise<void> {
  const response = await apiFetch(AUTH + "/logout", { method: "POST" });
  if (!response.ok) throw new Error("Sign-out failed. Please try again.");
}

export type EmailAction = "signup" | "forgot";
export type AccountLink = { action: "verify" | "reset"; token: string };

async function postAccount(path: string, data: Record<string, string>): Promise<void> {
  const response = await apiFetch(AUTH + path, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (response.ok) return;
  if (response.status === 429) throw new Error("Please wait a minute before trying again.");
  if (response.status === 400) throw new Error("email" in data
    ? "Check that the email matches your link, or request a new link."
    : "This link is invalid or expired. Request a new link.");
  if (response.status === 422) {
    const body = await response.json().catch(() => null);
    const field = body?.error?.detail;
    if (field === "token") throw new Error("This link is invalid. Request a new link.");
    if (field === "password") throw new Error("Use a password of 15 to 256 characters.");
    if (field === "email" || !("password" in data)) throw new Error("Enter a valid email address.");
    throw new Error("Check the link and use a password of 15 to 256 characters.");
  }
  throw new Error("We couldn’t complete your request. Please try again.");
}

export function requestAccountLink(action: EmailAction, email: string): Promise<void> {
  return postAccount(action === "signup" ? "/signup" : "/forgot-password", { email });
}

export function finishAccountLink(link: AccountLink, password: string, email: string): Promise<void> {
  return postAccount(link.action === "verify" ? "/verify-email" : "/reset-password", {
    token: link.token, password, ...(link.action === "verify" ? { email } : {}),
  });
}
