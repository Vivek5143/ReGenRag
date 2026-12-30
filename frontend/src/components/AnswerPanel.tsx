import { Fragment, useRef, useState, type ReactNode } from "react";
import { Check, Copy } from "lucide-react";
import type { QueryResponse } from "../types/query";
import type { UploadedDocument } from "../types/session";
import SourcesPanel from "./SourcesPanel";
import RetrievalAnalysis from "./RetrievalAnalysis";

interface Props {
  result: QueryResponse;
  documents: UploadedDocument[];
}

const INLINE_TOKEN_RE = /(\[Source: Page \d+\]|\*\*[^*]+\*\*)/gi;

function renderInline(
  text: string,
  sources: QueryResponse["sources"],
  onShowPage: (page: number) => void,
  keyPrefix: string,
): ReactNode[] {
  return text.split(INLINE_TOKEN_RE).map((part, i) => {
    const key = `${keyPrefix}-${i}`;
    if (!part) return null;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={key}>{part.slice(2, -2)}</strong>;
    }
    if (/^\[Source: Page \d+\]$/i.test(part)) {
      const page = Number(part.match(/\d+/)?.[0]);
      if (!sources.some(source => source.page_number === page)) {
        return <Fragment key={key}>{part}</Fragment>;
      }
      return (
        <button
          key={key}
          className="citation"
          onClick={() => onShowPage(page)}
          aria-label={`Show sources for page ${page}`}
        >
          Page {page}
        </button>
      );
    }
    return <Fragment key={key}>{part}</Fragment>;
  });
}

function renderAnswerBlocks(
  text: string,
  sources: QueryResponse["sources"],
  onShowPage: (page: number) => void,
): ReactNode[] {
  const lines = text.split(/\r?\n/);
  const nodes: ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i].trim();
    if (!line) {
      i += 1;
      continue;
    }

    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      const headingText = headingMatch[2];
      nodes.push(
        <h3 key={`h-${i}`} className="answer-subhead">
          {renderInline(headingText, sources, onShowPage, `h-${i}`)}
        </h3>,
      );
      i += 1;
      continue;
    }

    if (/^[-*•]\s+/.test(line)) {
      const items: string[] = [];
      const start = i;
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ""));
        i += 1;
      }
      nodes.push(
        <ul key={`ul-${start}`} className="answer-list">
          {items.map((item, idx) => (
            <li key={`ul-${start}-${idx}`}>
              {renderInline(item, sources, onShowPage, `ul-${start}-${idx}`)}
            </li>
          ))}
        </ul>,
      );
      continue;
    }

    if (/^\d+[.)]\s+/.test(line)) {
      const items: string[] = [];
      const start = i;
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+[.)]\s+/, ""));
        i += 1;
      }
      nodes.push(
        <ol key={`ol-${start}`} className="answer-list">
          {items.map((item, idx) => (
            <li key={`ol-${start}-${idx}`}>
              {renderInline(item, sources, onShowPage, `ol-${start}-${idx}`)}
            </li>
          ))}
        </ol>,
      );
      continue;
    }

    const paraLines: string[] = [];
    const start = i;
    while (i < lines.length) {
      const candidate = lines[i].trim();
      if (
        !candidate ||
        /^#{1,3}\s+/.test(candidate) ||
        /^[-*•]\s+/.test(candidate) ||
        /^\d+[.)]\s+/.test(candidate)
      ) {
        break;
      }
      paraLines.push(candidate);
      i += 1;
    }
    nodes.push(
      <p key={`p-${start}`} className="answer-para">
        {renderInline(paraLines.join(" "), sources, onShowPage, `p-${start}`)}
      </p>,
    );
  }

  return nodes;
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
      <div className={`answer-text answer-body ${clamped ? "clamped" : ""}`}>
        {renderAnswerBlocks(result.answer, result.sources, showPage)}
      </div>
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
