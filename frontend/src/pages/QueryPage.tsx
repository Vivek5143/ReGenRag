import { useEffect, useRef, useState } from "react";
import { LoaderCircle, Upload } from "lucide-react";
import AnswerPanel from "../components/AnswerPanel";
import QueryForm from "../components/QueryForm";
import type { QueryResponse } from "../types/query";
import type { Workspace } from "../hooks/useWorkspace";

interface Exchange {
  question: string;
  result: QueryResponse;
}

interface Props {
  workspace: Workspace;
  onUpload: () => void;
}

export default function QueryPage({ workspace, onUpload }: Props) {
  const { session, ready, busy, processing, uploading, documents, ask, error } = workspace;
  const [history, setHistory] = useState<Exchange[]>([]);
  const [pending, setPending] = useState("");
  const latest = useRef<HTMLElement>(null);
  const loading = processing || uploading;
  const empty = !history.length && !pending;

  useEffect(() => {
    latest.current?.scrollIntoView({ block: "start" });
  }, [history, pending]);

  async function submit(question: string) {
    setPending(question);
    try {
      const result = await ask(question);
      setHistory(previous => [...previous, { question, result }]);
    } finally {
      setPending("");
    }
  }

  return (
    <>
      <div className={`chat-scroll ${empty ? "welcome" : ""}`}>
        {empty ? (
          <div className="hero">
            <img src="/documents.svg" className="artwork" alt="" draggable={false} />
            <h1>{ready ? "What would you like to know?" : "Chat with your documents"}</h1>
            <p>
              {ready ? "Ask a question or pick a suggestion to explore your PDFs."
                : loading ? "We’re preparing your PDF for questions."
                : "Upload a PDF to get answers with references to the original pages."}
            </p>
            {!ready && (
              <button className="primary upload-button" disabled={!session || busy || !!loading} onClick={onUpload}>
                {loading || (!session && !error) ? <LoaderCircle className="spin" size={18} /> : <Upload size={18} />}
                {loading ? "Processing PDF…" : !session && !error ? "Connecting…" : "Upload PDF"}
              </button>
            )}
          </div>
        ) : (
          <div className="thread" role="log" aria-label="Document questions and answers">
            {history.map(({ question, result }, index) => (
              <article key={index} ref={index === history.length - 1 && !pending ? latest : null}>
                <p className="question">{question}</p>
                <AnswerPanel result={result} documents={documents} />
              </article>
            ))}
            {pending && (
              <article ref={latest}>
                <p className="question">{pending}</p>
                <p className="thinking" role="status"><LoaderCircle className="spin" size={17} /> Checking your documents…</p>
              </article>
            )}
          </div>
        )}
      </div>
      <QueryForm onSubmit={submit} onUpload={onUpload} workspace={workspace} suggestions={empty} />
    </>
  );
}
