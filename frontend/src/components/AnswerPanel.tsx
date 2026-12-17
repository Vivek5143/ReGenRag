import { useRef, useState } from "react";
import { Check, Copy } from "lucide-react";
import type { QueryResponse } from "../types/query";
import type { UploadedDocument } from "../types/session";
import SourcesPanel from "./SourcesPanel";
import RetrievalAnalysis from "./RetrievalAnalysis";

interface Props {
  result: QueryResponse;
  documents: UploadedDocument[];
}

export default function AnswerPanel({ result, documents }: Props) {
  const [expanded, setExpanded] = useState(false);
  const [copy, setCopy] = useState("Copy answer");
  const wordCount = result.answer.trim().split(/\s+/).length;
  const clamped = !expanded && wordCount > 120;
  const sources = useRef<HTMLDetailsElement>(null);

  function showPage(page: number) {
    const panel = sources.current;
    if (!panel) return;
    panel.open = true;
    // Several documents may have a chunk on the same page.
    const matches = panel.querySelectorAll<HTMLDetailsElement>(`[data-page="${page}"]`);
    matches.forEach(match => { match.open = true; });
    const target = matches[0]?.querySelector("summary");
    target?.focus({ preventScroll: true });
    target?.scrollIntoView({ block: "nearest" });
  }

  async function copyAnswer() {
    try {
      await navigator.clipboard.writeText(result.answer);
      setCopy("Copied");
    } catch {
      setCopy("Select the text to copy");
    }
    window.setTimeout(() => setCopy("Copy answer"), 2500);
  }

  return (
    <div className="answer">
      <div className="answer-heading">
        <img src="/mark.svg" width="24" height="24" alt="" />
        ReGenRAG
        <small>{wordCount} words</small>
        <button onClick={copyAnswer} aria-label={copy} title={copy}>
          {copy === "Copied" ? <Check size={16} /> : <Copy size={16} />}
          {copy !== "Copy answer" && <span role="status">{copy}</span>}
        </button>
      </div>
      <p className={`answer-text ${clamped ? "clamped" : ""}`}>
        {clamped ? result.answer : result.answer.split(/(\[Source: Page \d+\])/gi).map((part, i) => {
          if (i % 2 === 0) return part;
          const page = Number(part.match(/\d+/)?.[0]);
          if (!result.sources.some(source => source.page_number === page)) return part;
          return (
            <button key={i} className="citation" onClick={() => showPage(page)}
              aria-label={`Show sources for page ${page}`}>Page {page}</button>
          );
        })}
      </p>
      {wordCount > 120 && (
        <button className="more" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {expanded ? "Show less" : "Show full answer"}
        </button>
      )}
      <SourcesPanel panelRef={sources} sources={result.sources} documents={documents} />
      <RetrievalAnalysis response={result} />
    </div>
  );
}
