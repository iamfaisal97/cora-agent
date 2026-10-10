type CoraCitation = {
  citation_id: string;
  source_kind: "institutional_contract" | "user_upload";
  document_id: string;
  document_name: string | null;
  clause_type: string | null;
  page_number: number | null;
  chunk_ordinal: number | null;
};

const replaceAllLiteral = (value: string, search: string, replacement: string) =>
  search ? value.split(search).join(replacement) : value;

const citationVariants = (citationId: string): string[] => {
  const inner = citationId.slice(1, -1);
  const escapedInner = inner.replaceAll("_", "\\_");
  return [
    citationId,
    `[${escapedInner}]`,
    `【${inner}】`,
    `【${escapedInner}】`,
  ];
};

const removeGeneratedSourceTail = (message: string): string => {
  const sourceIndex = message.lastIndexOf("Sources:");
  if (sourceIndex < 0) return message;
  const tail = message.slice(sourceIndex);
  return /(?:\[|【)(?:doc|upload)_/.test(tail)
    ? message.slice(0, sourceIndex).trimEnd()
    : message;
};

const normalizeMarkdownLayout = (message: string): string => {
  let value = message.replaceAll("\r\n", "\n").trim();
  value = value.replace(/<\/?br\s*\/?>/gi, "\n");
  value = value.replace(/^Summary\s+(?=\S)/i, "## Summary\n\n");
  value = value.replace(/\s+(#{2,3}\s+(?:Summary|Findings|Key Terms|Sources))\s+/gi, "\n\n$1\n\n");
  value = value.replace(
    /(#{2,3}\s+(?:Summary|Findings|Key Terms))\s+-\s+/gi,
    "$1\n\n- ",
  );
  value = value.replace(/([.!?]|\*\*)\s+-\s+(?=[A-Z])/g, "$1\n- ");
  if (!/^#{1,3}\s+/m.test(value)) value = `## Summary\n\n${value}`;
  return value.replace(/\n{3,}/g, "\n\n").trim();
};

// "- Flight itinerary: leg one; leg two; leg three **[1]**" — a short label
// followed by a semicolon-separated series. Presentation only: the verified
// text is unchanged, just laid out as a bold label with one sub-bullet per item.
const LABELED_BULLET = /^- ([A-Z][^:*\n]{0,40}?):\s+(.+)$/;
const TRAILING_MARKERS = /((?:\s*\*\*\[\d+\]\*\*)+)\s*$/;
const MAX_LABEL_WORDS = 5;
const MIN_SERIES_ITEMS = 3;

const structureLabeledBullets = (message: string): string =>
  message
    .split("\n")
    .map((line) => {
      const match = LABELED_BULLET.exec(line);
      if (!match || match[1].trim().split(/\s+/).length > MAX_LABEL_WORDS) {
        return line;
      }
      const [, label, rest] = match;
      const markerMatch = TRAILING_MARKERS.exec(rest);
      const markers = markerMatch ? markerMatch[1].trim() : "";
      const body = (markerMatch ? rest.slice(0, markerMatch.index) : rest).trim();
      const items = body
        .replace(/[.;]$/, "")
        .split(/;\s+/)
        .map((item) => item.trim())
        .filter(Boolean);
      if (items.length < MIN_SERIES_ITEMS) return `- **${label}:** ${rest}`;
      const heading = markers ? `- **${label}:** ${markers}` : `- **${label}:**`;
      return [heading, ...items.map((item) => `  - ${item}`)].join("\n");
    })
    .join("\n");

const sourceDescription = (citation: CoraCitation): string => {
  const documentName = citation.document_name?.trim() || "Contract document";
  if (citation.source_kind === "user_upload") {
    return citation.page_number === null
      ? documentName
      : `${documentName}, page ${citation.page_number}`;
  }
  return citation.clause_type
    ? `${documentName} — ${citation.clause_type}`
    : documentName;
};

/** Distinct source descriptions, in the same order as the answer's [n] markers. */
export const sourceList = (citations: readonly CoraCitation[]): string[] => [
  ...new Set(citations.map(sourceDescription)),
];

/** Convert verified backend Markdown into a readable presentation copy. */
export const formatCoraMessage = (
  message: string,
  citations: readonly CoraCitation[],
): string => {
  let formatted = removeGeneratedSourceTail(message);
  const sourceNumbers = new Map<string, number>();

  citations.forEach((citation) => {
    const description = sourceDescription(citation);
    let sourceNumber = sourceNumbers.get(description);
    if (sourceNumber === undefined) {
      sourceNumber = sourceNumbers.size + 1;
      sourceNumbers.set(description, sourceNumber);
    }
    const marker = `**[${sourceNumber}]**`;
    for (const variant of citationVariants(citation.citation_id)) {
      formatted = replaceAllLiteral(formatted, variant, marker);
    }
  });
  formatted = formatted.replace(
    /(\*\*\[(\d+)\]\*\*)(?:\s*\*\*\[\2\]\*\*)+/g,
    "$1",
  );

  formatted = structureLabeledBullets(normalizeMarkdownLayout(formatted));
  if (citations.length === 0) return formatted;

  const sources = [...sourceNumbers].map(
    ([description, sourceNumber]) => `${sourceNumber}. ${description}`,
  );
  return `${formatted}\n\n### Sources\n\n${sources.join("\n")}`;
};
