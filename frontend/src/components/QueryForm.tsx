import { useRef, useState } from "react";
import { ArrowUp, FileText, Lightbulb, ListChecks, LoaderCircle, Paperclip } from "lucide-react";
import type { Workspace } from "../hooks/useWorkspace";

const prompts = [
  { icon: FileText, label: "Summarize", text: "Summarize my documents in a few paragraphs." },
  { icon: Lightbulb, label: "Key insights", text: "What are the key insights from my documents?" },
  { icon: ListChecks, label: "Action items", text: "List any action items mentioned in my documents." },
];

interface Props {
  onSubmit: (question: string) => Promise<void>;
  onUpload: () => void;
  workspace: Workspace;
  suggestions: boolean;
}

export default function QueryForm({ onSubmit, onUpload, workspace, suggestions }: Props) {
  const { session, ready, busy, asking } = workspace;
  const [question, setQuestion] = useState("");
  const [error, setError] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);
  const canSend = ready && !!question.trim() && !busy;

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!canSend) return;
    setError("");
    try {
      await onSubmit(question.trim());
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Couldn’t get an answer. Try again.");
    } finally {
      input.current?.focus({ preventScroll: true });
    }
  }

  return (
    <form className="composer" onSubmit={submit}>
      {error && <p role="alert" className="query-error">{error}</p>}
      {suggestions && (
        <div className="prompts">
          {prompts.map(({ icon: Icon, text, label }) => (
            <button key={label} type="button" title={text} onClick={() => {
              setQuestion(text);
              setError("");
              input.current?.focus();
            }}>
              <Icon size={16} />{label}
            </button>
          ))}
        </div>
      )}
      <div className="input-box">
        <button className="attach icon-button" type="button" disabled={!session || busy} onClick={onUpload} title="Attach PDF" aria-label="Attach PDF">
          <Paperclip />
        </button>
        <textarea
          ref={input} rows={1} placeholder="Ask about your documents…"
          aria-label="Ask a question" readOnly={asking} value={question}
          onChange={event => { setQuestion(event.target.value); setError(""); }}
          onKeyDown={event => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              event.currentTarget.form?.requestSubmit();
            }
          }}
        />
        <button className="send" type="submit" aria-label="Send question" title="Send question" disabled={!canSend}>
          {asking ? <LoaderCircle className="spin" /> : <ArrowUp size={22} />}
        </button>
      </div>
      <small className="hint">
        {question.trim() && !ready
          ? "Upload a PDF to send your question."
          : "ReGenRAG can make mistakes. Check important details against your sources."}
      </small>
    </form>
  );
}
