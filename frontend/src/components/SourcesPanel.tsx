import { BookOpen, ChevronDown } from "lucide-react";
import type { QuerySource } from "../types/query";
import type { UploadedDocument } from "../types/session";

interface Props {
  panelRef: React.RefObject<HTMLDetailsElement>;
  sources: QuerySource[];
  documents: UploadedDocument[];
}

export default function SourcesPanel({ panelRef, sources, documents }: Props) {
  return (
    <details ref={panelRef} className="disclosure sources">
      <summary><BookOpen size={17} /> Sources <span className="count">{sources.length}</span><ChevronDown /></summary>
      {!sources.length && <p>No matching sources were found.</p>}
      {sources.map(source => {
        const file = documents.find(doc => doc.document_id === source.document_id);
        return (
          <details key={source.chunk_id} className="source" data-page={source.page_number}>
            <summary>
              <strong title={file?.filename}>{file?.filename ?? "Document"}</strong>
              <span>{source.page_number !== null && `Page ${source.page_number} · `}Chunk {source.chunk_index + 1}</span>
              <ChevronDown />
            </summary>
            <dl>
              <dt>Similarity score</dt><dd>{source.score?.toFixed(3) ?? "Unavailable"}</dd>
              {source.section && (
                <>
                  <dt>Section</dt>
                  <dd>
                    {source.section.replace(/_/g, " ")}
                    {source.section_heading && ` (${source.section_heading})`}
                  </dd>
                </>
              )}
              <dt>Document ID</dt><dd>{source.document_id}</dd>
              <dt>Chunk ID</dt><dd>{source.chunk_id}</dd>
              <dt>Chunk index</dt><dd>{source.chunk_index}</dd>
              <dt>Page number</dt><dd>{source.page_number ?? "Unavailable"}</dd>
            </dl>
          </details>
        );
      })}
    </details>
  );
}
