import { useEffect, useRef, useState } from "react";
import { LogOut } from "lucide-react";
import { checkAccount, signIn, signOut, type Account } from "./services/transport";
import {
  BarChart3, BookOpen, CircleHelp, FileUp, Files, LoaderCircle, MessagesSquare, PanelLeftOpen,
  RefreshCw, ShieldCheck, Trash2, X,
} from "lucide-react";
import SystemStatus from "./components/SystemStatus";
import DocumentsPanel from "./components/DocumentsPanel";
import QueryPage from "./pages/QueryPage";
import EvaluationDashboard from "./pages/EvaluationDashboard";
import { useWorkspace } from "./hooks/useWorkspace";
import "./styles.css";

export default function App() {
  const [account, setAccount] = useState<Account | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);

  useEffect(() => {
    let active = true;
    function expired() {
      if (!active) return;
      setAccount({ required: true, username: null });
      setError("Your sign-in expired. Sign in again to continue.");
    }
    function refresh() {
      void checkAccount().then(value => {
        if (active) setAccount(value);
      }).catch(() => {
        if (active) setError("Could not reach the server. Check your connection and reload.");
      });
    }
    refresh();
    const channel = typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel("regenrag-auth");
    if (channel) channel.onmessage = refresh;
    window.addEventListener("regenrag:unauthorized", expired);
    return () => {
      active = false;
      channel?.close();
      window.removeEventListener("regenrag:unauthorized", expired);
    };
  }, []);

  function changed(value: Account) {
    try { sessionStorage.removeItem("regenrag.session"); } catch { /* Private browsing */ }
    setAccount(value);
    setError("");
    if (typeof BroadcastChannel !== "undefined") {
      const channel = new BroadcastChannel("regenrag-auth");
      channel.postMessage("refresh");
      channel.close();
    }
  }

  if (!account || (account.required && !account.username)) {
    return <main className="login-page">
      <form className="login-form" onSubmit={async event => {
        event.preventDefault();
        const data = new FormData(event.currentTarget);
        setPending(true);
        setError("");
        try {
          changed(await signIn(String(data.get("username")), String(data.get("password"))));
        } catch (err) {
          setError(err instanceof Error ? err.message : "Could not sign in.");
        } finally { setPending(false); }
      }}>
        <div className="brand"><img src="/mark.svg" width="35" height="35" alt="" />ReGenRAG</div>
        {!account ? (error ? <button type="button" onClick={() => location.reload()}>Reload</button>
          : <p role="status">Connecting…</p>) : <>
          <h1>Sign in to your workspace</h1>
          <label>Username<input name="username" autoComplete="username" required maxLength={64} /></label>
          <label>Password<input name="password" type="password" autoComplete="current-password" required maxLength={256} /></label>
          <button className="primary" disabled={pending}>{pending ? "Signing in…" : "Sign in"}</button>
        </>}
        {error && <p className="failed" role="alert">{error}</p>}
      </form>
    </main>;
  }
  return <WorkspaceApp key={account.username} username={account.username} onLogout={async () => {
    try {
      await signOut();
      changed({ required: true, username: null });
    } catch { window.alert("Could not sign out. Please try again."); }
  }} />;
}

function WorkspaceApp({ username, onLogout }: { username: string | null; onLogout: () => Promise<void> }) {
  const workspace = useWorkspace();
  const { busy, session, documents, error, notice, uploading, closing } = workspace;
  const [view, setView] = useState<"workspace" | "evaluation">("workspace");
  const [collapsed, setCollapsed] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [dropError, setDropError] = useState("");
  const picker = useRef<HTMLInputElement>(null);
  const drawer = useRef<HTMLDialogElement>(null);
  const help = useRef<HTMLDialogElement>(null);
  const clear = useRef<HTMLDialogElement>(null);

  function chooseFile() {
    if (session && !busy) picker.current?.click();
  }

  function addFiles(files: FileList | null) {
    if (!files?.length || !session || busy) return;
    drawer.current?.close();
    if (files.length > 1) {
      setDropError("Drop one PDF at a time.");
      return;
    }
    setDropError("");
    void workspace.upload(files[0]);
  }

  const panelProps = {
    workspace,
    onUpload: chooseFile,
    onClear: () => { drawer.current?.close(); clear.current?.showModal(); },
  };

  return (
    <div
      className="app"
      onDragOver={event => {
        if (!event.dataTransfer.types.includes("Files")) return;
        event.preventDefault();
        if (session && !busy) setDragging(true);
      }}
      onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false); }}
      onDrop={event => {
        event.preventDefault();
        setDragging(false);
        addFiles(event.dataTransfer.files);
      }}
    >
      <header className="topbar">
        <div className="brand"><img src="/mark.svg" width="35" height="35" alt="" />ReGenRAG</div>
        <div className="tools">
          <button
            className="help-button"
            onClick={() => setView(view === "workspace" ? "evaluation" : "workspace")}
            aria-label={view === "workspace" ? "Open Evaluation Dashboard" : "Back to Workspace"}
          >
            {view === "workspace" ? <BarChart3 size={18} /> : <MessagesSquare size={18} />}
            <span>{view === "workspace" ? "Evaluation" : "Workspace"}</span>
          </button>
          <span className="divider" />
          <SystemStatus />
          {username && <button className="help-button" aria-label="Sign out" title={"Sign out of " + username}
            onClick={() => void onLogout()}><LogOut size={18} /><span>Sign out</span></button>}
          <span className="divider" />
          <button className="help-button" onClick={() => help.current?.showModal()} aria-label="How it works">
            <CircleHelp size={18} /><span>How it works</span>
          </button>
        </div>
      </header>

      <input
        hidden type="file" accept=".pdf,application/pdf" ref={picker}
        aria-label="Upload PDF file"
        onChange={event => { addFiles(event.target.files); event.target.value = ""; }}
      />
      {view === "evaluation" ? (
        <main className="eval-main">
          <EvaluationDashboard activeSessionId={session?.session_id ?? null} />
        </main>
      ) : (
      <div className="workspace">
        {!collapsed && (
          <aside className="sidebar" aria-label="Documents">
            <DocumentsPanel {...panelProps} onCollapse={() => setCollapsed(true)} />
          </aside>
        )}
        <main className="chat">
          {collapsed && (
            <button className="show-panel icon-button" aria-label="Show documents" title="Show documents" onClick={() => setCollapsed(false)}>
              <PanelLeftOpen />
            </button>
          )}
          <button className="mobile-docs" onClick={() => drawer.current?.showModal()}>
            <Files size={17} /> Documents <span className="count">{documents.length}</span>
          </button>
          {(dropError || error || notice || uploading || closing) && (
            <div className={`banner ${dropError || error ? "alert" : ""}`} role={error || dropError ? "alert" : "status"}>
              {busy && <LoaderCircle className="spin" size={17} />}
              <span>{dropError || error || notice || (uploading ? `Processing ${uploading}…` : "Clearing workspace…")}</span>
              {error && !session ? (
                <button onClick={workspace.connect}><RefreshCw size={14} /> Retry</button>
              ) : !busy && (
                <button aria-label="Dismiss" onClick={() => { workspace.dismiss(); setDropError(""); }}><X size={16} /></button>
              )}
            </div>
          )}
          <QueryPage key={session?.session_id ?? "connecting"} workspace={workspace} onUpload={chooseFile} />
        </main>
      </div>
      )}

      {dragging && <div className="drag-overlay"><FileUp size={40} />Drop a PDF to upload</div>}

      <dialog className="drawer" ref={drawer} aria-label="Documents" onClick={event => {
        if (event.clientX > event.currentTarget.getBoundingClientRect().right) event.currentTarget.close();
      }}>
        <DocumentsPanel {...panelProps} mobile onCollapse={() => drawer.current?.close()} />
      </dialog>
      <dialog className="modal" ref={help} aria-labelledby="help-title">
        <button className="icon-button dismiss" aria-label="Close help" onClick={() => help.current?.close()}><X /></button>
        <h2 id="help-title">How it works</h2>
        <div className="tip"><FileUp /><div><strong>Upload your PDFs</strong><p>Drop a PDF into the workspace or choose a file. Add more documents one at a time.</p></div></div>
        <div className="tip"><MessagesSquare /><div><strong>Ask a question</strong><p>Each question searches all ready documents independently. Include the details you want to ask about.</p></div></div>
        <div className="tip"><BookOpen /><div><strong>Check the evidence</strong><p>Open Sources for page references and Retrieval analysis to see how the answer was checked.</p></div></div>
        <div className="tip"><ShieldCheck /><div><strong>Temporary workspace</strong><p>Files are removed when the session expires or you clear it. Refreshing this tab restores active files and clears the chat.</p></div></div>
      </dialog>
      <dialog className="modal" ref={clear} aria-labelledby="clear-title">
        <h2 id="clear-title">Clear this workspace?</h2>
        <p>This ends your current session and permanently removes its PDFs, indexed data and chat. A fresh workspace will open automatically.</p>
        <div className="actions">
          <button className="secondary" onClick={() => clear.current?.close()}>Cancel</button>
          <button className="primary danger" onClick={() => { clear.current?.close(); void workspace.clear(); }}>
            <Trash2 size={16} /> Clear workspace
          </button>
        </div>
      </dialog>
    </div>
  );
}
