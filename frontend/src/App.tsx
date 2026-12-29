import { useRef, useState } from "react";
import {
  BookOpen, CircleHelp, FileUp, Files, LoaderCircle, MessagesSquare, PanelLeftOpen,
  RefreshCw, ShieldCheck, Trash2, X,
} from "lucide-react";
import SystemStatus from "./components/SystemStatus";
import DocumentsPanel from "./components/DocumentsPanel";
import QueryPage from "./pages/QueryPage";
import { useWorkspace } from "./hooks/useWorkspace";
import "./styles.css";

export default function App() {
  const workspace = useWorkspace();
  const { busy, session, documents, error, notice, uploading, closing } = workspace;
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
          <SystemStatus />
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
