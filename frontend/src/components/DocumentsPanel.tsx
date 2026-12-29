import { CheckCircle2, Clock3, CloudUpload, FileText, LoaderCircle, PanelLeftClose, Trash2, X } from "lucide-react";
import type { Workspace } from "../hooks/useWorkspace";
import type { DocumentStatus } from "../types/session";

const labels: Record<DocumentStatus, string> = {
  PROCESSED: "Ready", PROCESSING: "Processing", UPLOADED: "Uploaded", FAILED: "Failed", DELETED: "Deleted",
};

interface Props {
  workspace: Workspace;
  onUpload: () => void;
  onCollapse: () => void;
  onClear: () => void;
  mobile?: boolean;
}

export default function DocumentsPanel({ workspace, onUpload, onCollapse, onClear, mobile }: Props) {
  const { session, documents, uploading, busy, error } = workspace;
  const expires = session && new Date(session.expires_at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return (
    <>
      <div className="panel-heading">
        <h2>Documents <span className="count">{documents.length}</span></h2>
        <button className="icon-button" onClick={onCollapse} title="Hide documents" aria-label="Hide documents">
          {mobile ? <X /> : <PanelLeftClose />}
        </button>
      </div>
      <button className="dropzone" disabled={!session || busy} onClick={onUpload}>
        <span className="cloud"><CloudUpload size={23} /></span>
        <strong>Drop a PDF here</strong>
        <span>or <b>browse files</b> to upload</span>
        <small>Up to 20 MB per file</small>
      </button>
      <div className="document-list" aria-live="polite">
        {uploading && <div className="file-row"><LoaderCircle className="spin" size={20} /><span>{uploading}</span></div>}
        {documents.map(doc => (
          <div className="file-row" key={doc.document_id}>
            <span className="pdf"><FileText size={19} /></span>
            <div>
              <strong title={doc.filename}>{doc.filename}</strong>
              <small>
                {doc.file_size >= 1048576 ? (doc.file_size / 1048576).toFixed(1) + " MB" : (doc.file_size / 1024).toFixed(1) + " KB"}
                <span className={doc.status.toLowerCase()}>{labels[doc.status]}</span>
              </small>
            </div>
            {doc.status === "PROCESSED" && <CheckCircle2 className="processed" size={16} />}
            {["UPLOADED", "PROCESSING"].includes(doc.status) && <LoaderCircle className="spin" size={16} />}
          </div>
        ))}
      </div>
      <div className="session-info">
        <Clock3 size={19} />
        <div>
          <strong>Temporary session</strong>
          <small>{expires ? `Expires at ${expires}` : error ? "Connection failed" : "Connecting…"}</small>
        </div>
        <button className="icon-button" disabled={!session || busy} onClick={onClear} title="Clear workspace" aria-label="Clear workspace">
          <Trash2 size={17} />
        </button>
      </div>
    </>
  );
}
