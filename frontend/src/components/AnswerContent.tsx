import { Fragment, type ReactNode } from "react";
import type { QueryResponse } from "../types/query";

type Sources = QueryResponse["sources"];
type Align = "left" | "center" | "right";

interface ListItemNode {
  text: string;
  children: ListBlockNode[];
}

interface ListBlockNode {
  ordered: boolean;
  items: ListItemNode[];
}

const BR_RE = /^\\?<br\s*\/?>$/i;
const INLINE_TOKEN_RE =
  /(\[Source: Pages?\s+\d+(?:\s*,\s*(?:Page\s+)?\d+)*\]|\\?<br\s*\/?>|`[^`\n]+`|\*\*[^*\n]+\*\*|(?<!\*)\*[^*\n]+\*(?!\*))/gi;
const HEADING_RE = /^(#{1,4})\s+(.+)$/;
const RULE_RE = /^(?:[-*_]\s*){3,}$/;
const FENCE_RE = /^```/;
const LIST_LINE_RE = /^([ \t]*)([-*•]|\d+[.)])\s+(.*)$/;
const TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/;

function isTableSeparator(line: string): boolean {
  return line.includes("|") && TABLE_SEP_RE.test(line);
}

function splitTableRow(line: string): string[] {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|") && !trimmed.endsWith("\\|")) trimmed = trimmed.slice(0, -1);
  const cells: string[] = [];
  let current = "";
  for (let i = 0; i < trimmed.length; i += 1) {
    if (trimmed[i] === "\\" && trimmed[i + 1] === "|") {
      current += "|";
      i += 1;
    } else if (trimmed[i] === "|") {
      cells.push(current.trim());
      current = "";
    } else {
      current += trimmed[i];
    }
  }
  cells.push(current.trim());
  return cells;
}

function parseAlignments(separator: string): Align[] {
  return splitTableRow(separator).map(cell => {
    const left = cell.startsWith(":");
    const right = cell.endsWith(":");
    if (left && right) return "center";
    if (right) return "right";
    return "left";
  });
}

function indentWidth(raw: string): number {
  let width = 0;
  for (const ch of raw) width += ch === "\t" ? 2 : 1;
  return width;
}

function renderCitation(
  token: string,
  sources: Sources,
  onShowPage: (page: number) => void,
  key: string,
): ReactNode {
  const pages = Array.from(token.matchAll(/\d+/g), m => Number(m[0]));
  if (!pages.length) return <Fragment key={key}>{token}</Fragment>;
  if (pages.length === 1) {
    const page = pages[0];
    if (!sources.some(source => source.page_number === page)) {
      return <Fragment key={key}>{token}</Fragment>;
    }
    return (
      <button
        key={key}
        type="button"
        className="citation"
        onClick={() => onShowPage(page)}
        aria-label={`Show sources for page ${page}`}
      >
        Page {page}
      </button>
    );
  }
  return (
    <span key={key} className="citation-group">
      {pages.map((page, idx) => (
        <Fragment key={`${key}-p-${idx}`}>
          {idx > 0 && " "}
          {sources.some(source => source.page_number === page) ? (
            <button
              type="button"
              className="citation"
              onClick={() => onShowPage(page)}
              aria-label={`Show sources for page ${page}`}
            >
              Page {page}
            </button>
          ) : (
            <span>Page {page}</span>
          )}
        </Fragment>
      ))}
    </span>
  );
}

/**
 * Pure React inline formatter — never uses dangerouslySetInnerHTML.
 * Only literal/escaped <br> tags turn into <br />; all other HTML renders as text.
 */
function renderInline(
  text: string,
  sources: Sources,
  onShowPage: (page: number) => void,
  keyPrefix: string,
): ReactNode[] {
  return text.split(INLINE_TOKEN_RE).map((part, i) => {
    const key = `${keyPrefix}-${i}`;
    if (!part) return null;
    if (BR_RE.test(part)) {
      return <br key={key} />;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={key} className="answer-inline-code">{part.slice(1, -1)}</code>;
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={key}>
          {renderInline(part.slice(2, -2), sources, onShowPage, `${key}-b`)}
        </strong>
      );
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length > 2 && !part.startsWith("**")) {
      return (
        <em key={key}>
          {renderInline(part.slice(1, -1), sources, onShowPage, `${key}-em`)}
        </em>
      );
    }
    if (/^\[Source: Pages?\s+\d+(?:\s*,\s*(?:Page\s+)?\d+)*\]$/i.test(part)) {
      return renderCitation(part, sources, onShowPage, key);
    }
    return <Fragment key={key}>{part}</Fragment>;
  });
}

function parseList(
  lines: string[],
  startIndex: number,
  baseIndent: number,
): [ListBlockNode, number] {
  const firstMatch = lines[startIndex].match(LIST_LINE_RE);
  const ordered = firstMatch ? /^\d+[.)]$/.test(firstMatch[2]) : false;
  const items: ListItemNode[] = [];
  let i = startIndex;

  while (i < lines.length) {
    const raw = lines[i];
    if (!raw.trim()) {
      break;
    }
    const match = raw.match(LIST_LINE_RE);
    if (!match) {
      break;
    }
    const indent = indentWidth(match[1]);
    const itemOrdered = /^\d+[.)]$/.test(match[2]);
    if (indent < baseIndent) {
      break;
    }
    if (indent > baseIndent) {
      if (!items.length) {
        // Recover gracefully from malformed leading indentation.
        items.push({ text: match[3], children: [] });
        i += 1;
        continue;
      }
      const [nested, nextIndex] = parseList(lines, i, indent);
      items[items.length - 1].children.push(nested);
      i = nextIndex;
      continue;
    }
    if (itemOrdered !== ordered) {
      break;
    }
    items.push({ text: match[3], children: [] });
    i += 1;
  }

  return [{ ordered, items }, i];
}

function renderListBlock(
  block: ListBlockNode,
  sources: Sources,
  onShowPage: (page: number) => void,
  keyPrefix: string,
): ReactNode {
  const Tag = block.ordered ? "ol" : "ul";
  return (
    <Tag key={keyPrefix} className="answer-list">
      {block.items.map((item, idx) => (
        <li key={`${keyPrefix}-${idx}`}>
          {renderInline(item.text, sources, onShowPage, `${keyPrefix}-${idx}`)}
          {item.children.map((child, cIdx) =>
            renderListBlock(child, sources, onShowPage, `${keyPrefix}-${idx}-c${cIdx}`),
          )}
        </li>
      ))}
    </Tag>
  );
}

function isBlockStart(lines: string[], idx: number): boolean {
  const trimmed = lines[idx].trim();
  if (!trimmed) return true;
  if (FENCE_RE.test(trimmed) || HEADING_RE.test(trimmed) || RULE_RE.test(trimmed)) return true;
  if (LIST_LINE_RE.test(lines[idx])) return true;
  if (idx + 1 < lines.length && trimmed.includes("|") && isTableSeparator(lines[idx + 1])) return true;
  return false;
}

export function renderAnswerBlocks(
  text: string,
  sources: Sources,
  onShowPage: (page: number) => void,
): ReactNode[] {
  const lines = text.split(/\r?\n/);
  const nodes: ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const line = rawLine.trim();
    if (!line) {
      i += 1;
      continue;
    }

    if (FENCE_RE.test(line)) {
      const start = i;
      i += 1;
      const codeLines: string[] = [];
      while (i < lines.length && !FENCE_RE.test(lines[i].trim())) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1; // Skip closing fence if present.
      nodes.push(
        <pre key={`code-${start}`} className="answer-code">
          <code>{codeLines.join("\n")}</code>
        </pre>,
      );
      continue;
    }

    const headingMatch = line.match(HEADING_RE);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const HeadingTag = level >= 4 ? "h4" : "h3";
      const cls = level >= 4 ? "answer-minor-head" : "answer-subhead";
      nodes.push(
        <HeadingTag key={`h-${i}`} className={cls}>
          {renderInline(headingMatch[2], sources, onShowPage, `h-${i}`)}
        </HeadingTag>,
      );
      i += 1;
      continue;
    }

    if (RULE_RE.test(line)) {
      nodes.push(<hr key={`hr-${i}`} className="answer-rule" />);
      i += 1;
      continue;
    }

    if (i + 1 < lines.length && line.includes("|") && isTableSeparator(lines[i + 1])) {
      const start = i;
      const headers = splitTableRow(rawLine);
      const alignments = parseAlignments(lines[i + 1]);
      const colCount = Math.max(headers.length, alignments.length);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes("|") && !FENCE_RE.test(lines[i].trim())) {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      nodes.push(
        <div key={`tbl-${start}`} className="answer-table-wrap">
          <table className="answer-table">
            <thead>
              <tr>
                {Array.from({ length: colCount }, (_, colIdx) => (
                  <th
                    key={`th-${start}-${colIdx}`}
                    style={{ textAlign: alignments[colIdx] ?? "left" }}
                  >
                    {renderInline(headers[colIdx] ?? "", sources, onShowPage, `th-${start}-${colIdx}`)}
                  </th>
                ))}
              </tr>
            </thead>
            {rows.length > 0 && (
              <tbody>
                {rows.map((row, rowIdx) => (
                  <tr key={`tr-${start}-${rowIdx}`}>
                    {Array.from({ length: colCount }, (_, colIdx) => (
                      <td
                        key={`td-${start}-${rowIdx}-${colIdx}`}
                        style={{ textAlign: alignments[colIdx] ?? "left" }}
                      >
                        {renderInline(
                          row[colIdx] ?? "",
                          sources,
                          onShowPage,
                          `td-${start}-${rowIdx}-${colIdx}`,
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            )}
          </table>
        </div>,
      );
      continue;
    }

    const listMatch = rawLine.match(LIST_LINE_RE);
    if (listMatch) {
      const start = i;
      const [block, nextIndex] = parseList(lines, i, indentWidth(listMatch[1]));
      i = nextIndex;
      nodes.push(renderListBlock(block, sources, onShowPage, `list-${start}`));
      continue;
    }

    const start = i;
    const paraLines: string[] = [];
    while (i < lines.length && (i === start || !isBlockStart(lines, i))) {
      paraLines.push(lines[i].trim());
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
