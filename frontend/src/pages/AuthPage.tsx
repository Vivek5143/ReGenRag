import { useEffect, useState, type FormEvent } from "react";
import { ArrowLeft, Eye, EyeOff, MailCheck } from "lucide-react";
import {
  checkAccount, finishAccountLink, requestAccountLink, signIn,
  type Account, type AccountLink, type EmailAction,
} from "../services/transport";

interface Props {
  account: Account;
  link: AccountLink | null;
  initialError: string;
  onChange: (account: Account) => void;
  onCancelLink: () => void;
}

const titles = {
  login: "Sign in to your workspace",
  signup: "Create your account",
  forgot: "Forgot your password?",
  verify: "Choose your password",
  reset: "Set a new password",
};
const labels = {
  login: "Sign in", signup: "Send verification email", forgot: "Send reset link",
  verify: "Create account", reset: "Reset password",
};

export default function AuthPage({ account, link, initialError, onChange, onCancelLink }: Props) {
  const [page, setPage] = useState<"login" | EmailAction>("login");
  const [email, setEmail] = useState("");
  const [sent, setSent] = useState(false);
  const [pending, setPending] = useState(false);
  const [visible, setVisible] = useState(false);
  const [error, setError] = useState(initialError);
  const [notice, setNotice] = useState("");
  const [cooldown, setCooldown] = useState(0);
  const mode = link?.action ?? page;
  const login = mode === "login";
  const inbox = !link && sent;
  const emailOnly = account.email_accounts && !account.operator_login;

  useEffect(() => {
    if (cooldown === 0) return;
    const timer = window.setTimeout(() => setCooldown(value => value - 1), 1000);
    return () => window.clearTimeout(timer);
  }, [cooldown]);

  function navigate(target: typeof page) {
    onCancelLink();
    setPage(target);
    setSent(false);
    setError("");
    setNotice("");
    setVisible(false);
    if (!email.includes("@")) setEmail("");
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (pending) return;
    const data = new FormData(event.currentTarget);
    const password = String(data.get("password") ?? "");
    setPending(true);
    setError("");
    setNotice("");
    try {
      if (link) {
        if (password !== data.get("confirm")) {
          setError("The passwords don’t match. Please enter them again.");
          return;
        }
        await finishAccountLink(link, password, String(data.get("email") ?? "").trim());
        // The link is spent. Keep it mounted until the cookie and identity agree.
        // If the session check fails, return to sign-in instead of retrying the link.
        const next = await checkAccount().catch(() => ({ ...account, username: null }));
        if (!next.username) {
          setPage("login");
          setSent(false);
          setVisible(false);
          setNotice(link.action === "reset" ? "Password updated. Sign in with your new password."
            : "Your account is ready. Sign in to continue.");
        }
        onChange(next);
      } else if (page === "login") {
        onChange(await signIn(String(data.get("username")).trim(), password));
      } else {
        const address = String(data.get("email") ?? email).trim();
        await requestAccountLink(page, address);
        setEmail(address);
        setSent(true);
        setCooldown(60);
      }
    } catch (err) {
      setError(err instanceof Error && !(err instanceof TypeError)
        ? err.message : "Couldn’t reach the server. Check your connection and try again.");
    } finally {
      setPending(false);
    }
  }

  return <main className="login-page">
    <form className="login-form" onSubmit={submit} aria-busy={pending}>
      <div className="brand"><img src="/mark.svg" width="35" height="35" alt="" />ReGenRAG</div>
      <div className="auth-heading">
        {inbox && <MailCheck size={32} aria-hidden="true" />}
        <h1>{inbox ? "Check your email" : titles[mode]}</h1>
        {inbox ? <div role="status">
          <p>{page === "signup" ? "If this address is new, a verification link is on its way to "
            : "If an account exists, a reset link is on its way to "}<strong>{email}</strong>.</p>
          <p>Use the latest link within 30 minutes.</p>
          {account.local_mail && <p className="local-mail">Local test emails are saved in <code>backend/.local-mail/</code>.</p>}
        </div> : <>
          {mode === "signup" && <p>Verify your email, then choose a password for your private workspace.</p>}
          {mode === "forgot" && <p>Enter your account email to request a password reset link.</p>}
          {link && <p>Use 15 to 256 characters. A few unrelated words work well.</p>}
        </>}
      </div>
      {!inbox && <div className="auth-fields" key={mode}>
        {mode !== "reset" && <label>{login && !emailOnly ? (account.email_accounts ? "Email or username" : "Username") : "Email address"}
          <input name={login ? "username" : "email"} type={login && !emailOnly ? "text" : "email"}
            autoComplete={login ? "username" : "email"} autoCapitalize="none" spellCheck={false}
            required maxLength={254} value={email} onChange={event => setEmail(event.target.value)} />
        </label>}
        {(login || link) && <>
          <div className="password-field">
            <label htmlFor="account-password">{link ? "New password" : "Password"}</label>
            <input id="account-password" name="password" type={visible ? "text" : "password"}
              autoComplete={link ? "new-password" : "current-password"} required minLength={link ? 15 : 1} maxLength={256} />
            <button className="icon-button" type="button" aria-label={visible ? "Hide password" : "Show password"}
              onClick={() => setVisible(current => !current)}>{visible ? <EyeOff /> : <Eye />}</button>
          </div>
          {link && <label>Confirm password<input type={visible ? "text" : "password"}
            name="confirm" autoComplete="new-password" required minLength={15} maxLength={256} /></label>}
        </>}
        {login && account.email_accounts && <button className="auth-link forgot-link" type="button"
          disabled={pending} onClick={() => navigate("forgot")}>Forgot password?</button>}
      </div>}
      {notice && <p role="status">{notice}</p>}
      {error && <p role="alert">{error}</p>}
      <button className="primary" disabled={pending || (inbox && cooldown > 0)}>
        {pending ? "Please wait…" : inbox ? (cooldown ? `Resend in ${cooldown}s` : "Resend email") : labels[mode]}
      </button>
      {link && <button className="auth-link" type="button" disabled={pending}
        onClick={() => navigate(link.action === "verify" ? "signup" : "forgot")}>Request a new link</button>}
      {login ? account.email_accounts && <p className="auth-footer">New to ReGenRAG?{" "}
        <button className="auth-link" type="button" disabled={pending} onClick={() => navigate("signup")}>Sign up</button>
      </p> : <button className="auth-link" type="button" disabled={pending} onClick={() => navigate("login")}>
        <ArrowLeft size={16} />{account.username ? "Back to workspace" : "Back to sign in"}</button>}
    </form>
  </main>;
}
