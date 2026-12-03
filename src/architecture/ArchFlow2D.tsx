import { useMemo, useState } from 'react';
import { Flow3D, type Lane } from '../learn/Flow3D';
import type { FlowEdge, FlowNode } from '../learn/FlowSvg';
import { LAYERS, NODES, type Flow } from './arch';

const FLOW_COLOR: Record<Flow, string> = { ingest: '#5fd8e8', query: '#ffd95e', model: '#f277b6' };
const RUNTIME = Object.fromEntries(LAYERS.map((l) => [l.id, l.color])) as Record<string, string>;
const ROW = { a: 100, m: 280, b: 460 };

/** Layout positions (diagram pixels; mapped onto the 3D plates). Three tracks: ingestion (top), indexes (middle), query (bottom); the answer climbs the right-hand column. */
const POS: Record<string, [number, number]> = {
  upload: [100, ROW.a], parse: [300, ROW.a], chunk: [500, ROW.a], embedder: [830, ROW.a], hf: [1070, ROW.a], answer: [1290, ROW.a],
  bm25: [590, ROW.m], vindex: [830, ROW.m], rrf: [1070, ROW.m], llm: [1290, ROW.m],
  query: [590, ROW.b], 'embedder-q': [830, ROW.b], reranker: [1070, ROW.b], context: [1290, ROW.b],
};

/** The query path uses the same bi-encoder; it is drawn twice so the two flows never cross. */
export const ALIAS: Record<string, string> = { 'embedder-q': 'embedder' };

export const FLOW_NODES: FlowNode[] = Object.entries(POS).map(([id, [x, y]]) => {
  const src = NODES.find((n) => n.id === (ALIAS[id] ?? id))!;
  return { id, x, y, label: id === 'embedder-q' ? 'Bi-encoder' : src.label, sub: id === 'embedder-q' ? 'same model, query' : src.tech, color: src.color, strip: RUNTIME[src.layer], w: id === 'llm' ? 206 : undefined };
});

interface E2 extends FlowEdge { flow: Flow }
const ed = (from: string, to: string, flow: Flow, extra: Partial<FlowEdge> = {}): E2 => ({ from, to, flow, color: FLOW_COLOR[flow], ...extra });

export const FLOW_EDGES: E2[] = [
  ed('upload', 'parse', 'ingest'),
  ed('parse', 'chunk', 'ingest'),
  ed('chunk', 'bm25', 'ingest', { label: 'tokens' }),
  ed('chunk', 'embedder', 'ingest', { label: 'chunk text' }),
  ed('embedder', 'vindex', 'ingest', { label: '384-d vectors' }),
  ed('query', 'bm25', 'query', { label: 'terms' }),
  ed('query', 'embedder-q', 'query'),
  ed('embedder-q', 'vindex', 'query', { label: 'query vector' }),
  ed('bm25', 'rrf', 'query', { bend: 95, label: 'both top-K lists', labelT: 0.24 }),
  ed('vindex', 'rrf', 'query'),
  ed('rrf', 'reranker', 'query', { label: 'shortlist' }),
  ed('reranker', 'context', 'query', { label: 'top-N' }),
  ed('context', 'llm', 'query', { label: 'prompt' }),
  ed('llm', 'answer', 'query', { label: 'streamed' }),
  ed('hf', 'embedder', 'model', { dashed: true, label: 'weights' }),
  ed('hf', 'reranker', 'model', { dashed: true, ports: 'v', bend: 140 }),
];

const LANES: Lane[] = [
  { y0: 22, y1: 188, label: '① Ingestion', sub: 'once per document', color: '#5fd8e8' },
  { y0: 202, y1: 358, label: '② Indexes', sub: 'kept in memory, in the tab', color: '#a9b2ff' },
  { y0: 372, y1: 538, label: '③ Query', sub: 'every question', color: '#ffd95e' },
];

const key = (e: { from: string; to: string }) => `${e.from}>${e.to}`;

export interface WalkStep { title: string; text: string; edges: string[]; nodes: string[] }

export const WALKS: Record<'ingest' | 'query', WalkStep[]> = {
  ingest: [
    { title: 'Load the file', text: 'The visitor drops a PDF, TXT or Markdown file. The File API reads it locally; nothing is uploaded.', edges: [], nodes: ['upload'] },
    { title: 'Extract text', text: 'pdf.js pulls the text out page by page, so every chunk can later cite the pages it came from.', edges: ['upload>parse'], nodes: ['upload', 'parse'] },
    { title: 'Chunk', text: 'The text is cut on sentence boundaries into ~160-word chunks, each overlapping the previous one by ~30 words.', edges: ['parse>chunk'], nodes: ['parse', 'chunk'] },
    { title: 'Build the keyword index', text: 'Each chunk is tokenised; the BM25 inverted index records which chunks contain which terms, and how often.', edges: ['chunk>bm25'], nodes: ['chunk', 'bm25'] },
    { title: 'Embed every chunk', text: 'In a Web Worker, MiniLM turns each chunk into a 384-number vector. This is the slow step: minutes for a 500-page PDF.', edges: ['chunk>embedder', 'hf>embedder'], nodes: ['chunk', 'embedder', 'hf'] },
    { title: 'Store the vectors', text: 'All vectors go into one Float32Array: the in-memory "vector database". The document is now searchable.', edges: ['embedder>vindex'], nodes: ['embedder', 'vindex'] },
  ],
  query: [
    { title: 'Ask', text: 'The question takes two paths at the same time: one for meaning, one for exact words.', edges: [], nodes: ['query'] },
    { title: 'Keyword path', text: 'The question is tokenised the same way as the chunks, and BM25 scores every chunk that shares a term.', edges: ['query>bm25'], nodes: ['query', 'bm25'] },
    { title: 'Meaning path', text: 'The same bi-encoder embeds the question (~70 ms), and the vector index compares it with every chunk by dot product.', edges: ['query>embedder-q', 'embedder-q>vindex'], nodes: ['query', 'embedder-q', 'vindex'] },
    { title: 'Fuse', text: 'Reciprocal Rank Fusion merges the two top-K lists by rank, so neither retriever\'s score scale dominates.', edges: ['bm25>rrf', 'vindex>rrf'], nodes: ['bm25', 'vindex', 'rrf'] },
    { title: 'Re-rank', text: 'The cross-encoder reads the question with each shortlisted chunk and gives a sharper relevance score.', edges: ['rrf>reranker'], nodes: ['rrf', 'reranker'] },
    { title: 'Build the context', text: 'The best few chunks (default 4) are numbered and packed into the prompt so the answer can cite them.', edges: ['reranker>context'], nodes: ['reranker', 'context'] },
    { title: 'Generate', text: 'The prompt goes straight from the browser to the LLM provider the visitor chose, with their own key.', edges: ['context>llm'], nodes: ['context', 'llm'] },
    { title: 'Stream the answer', text: 'Tokens stream back and render as they arrive; each [n] citation links to its chunk.', edges: ['llm>answer'], nodes: ['llm', 'answer'] },
  ],
};

interface Props {
  flow: Flow | 'all';
  selected: string | null;
  onSelect: (id: string | null) => void;
  walk: WalkStep | null;
}

export function ArchFlow2D({ flow, selected, onSelect, walk }: Props) {
  const [hover, setHover] = useState<string | null>(null);

  const { litEdges, litNodes } = useMemo(() => {
    if (walk) {
      const keys = new Set(walk.edges);
      return { litEdges: new Set(FLOW_EDGES.flatMap((e, i) => (keys.has(key(e)) ? [i] : []))), litNodes: new Set(walk.nodes) };
    }
    const focus = hover ?? selected;
    const focusIds = focus ? new Set([focus, ...Object.entries(ALIAS).filter(([, v]) => v === focus).map(([k]) => k), ALIAS[focus] ?? focus]) : null;
    if (flow === 'all' && !focusIds) return { litEdges: undefined, litNodes: undefined };
    const le = new Set<number>(), ln = new Set<string>();
    FLOW_EDGES.forEach((e, i) => {
      const inFlow = flow === 'all' || e.flow === flow;
      const touches = !focusIds || focusIds.has(e.from) || focusIds.has(e.to);
      if (inFlow && touches) { le.add(i); ln.add(e.from); ln.add(e.to); }
    });
    focusIds?.forEach((id) => ln.add(id));
    return { litEdges: le, litNodes: ln };
  }, [flow, selected, hover, walk]);

  return (
    <Flow3D
      width={1400}
      height={540}
      nodeW={160}
      nodeH={60}
      nodes={FLOW_NODES}
      edges={FLOW_EDGES}
      lanes={LANES}
      litEdges={litEdges}
      litNodes={litNodes}
      selected={selected}
      onSelect={onSelect}
      onHover={setHover}
      stageHeight="clamp(360px, 42vw, 560px)"
      className="arch3d"
      label="3D architecture of RAG Lens: ingestion, indexes and query flows"
    />
  );
}
