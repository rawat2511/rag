import { EMBED_DIM, EMBED_MODEL, MAX_PAGES, RERANK_MODEL } from '../config';

/* ───────────────────────── 3D diagram: layers, nodes, links ───────────────────────── */

export type LayerId = 'cloud' | 'main' | 'worker';
export type Flow = 'ingest' | 'query' | 'model';

export interface Layer {
  id: LayerId;
  label: string;
  sub: string;
  y: number;
  color: string;
}

export const LAYERS: Layer[] = [
  { id: 'cloud', label: 'External services', sub: 'Fetched over HTTPS', y: 4.2, color: '#f277b6' },
  { id: 'main', label: 'Browser · main thread', sub: 'React UI + retrieval maths', y: 0, color: '#58a8ff' },
  { id: 'worker', label: 'Browser · Web Worker', sub: 'Neural models, off the UI thread', y: -4.2, color: '#4fd6a8' },
];

export interface ArchNode {
  id: string;
  label: string;
  tech: string;
  layer: LayerId;
  x: number;
  z: number;
  color: string;
  /** One-paragraph description for the detail card. */
  detail: string;
  facts: [string, string][];
  file?: string;
}

const C = { io: '#d6d5d0', parse: '#5fd8e8', dense: '#58a8ff', sparse: '#ffab3d', fuse: '#b98cff', rerank: '#4fd6a8', llm: '#f277b6', final: '#ffd95e' };

export const NODES: ArchNode[] = [
  {
    id: 'upload', label: 'Document', tech: 'PDF · TXT · MD', layer: 'main', x: -10, z: -2.2, color: C.io,
    detail: 'The visitor drops a file or loads the sample. It is read with the File API and never uploaded anywhere.',
    facts: [['Formats', 'PDF, TXT, Markdown'], ['Limit', `${MAX_PAGES} pages`], ['Leaves the tab?', 'No']],
  },
  {
    id: 'parse', label: 'Parser', tech: 'pdf.js', layer: 'main', x: -6.6, z: -2.2, color: C.parse,
    detail: 'pdf.js extracts text page by page in its own worker, so every chunk can cite the pages it came from.',
    facts: [['Package', 'pdfjs-dist'], ['Output', 'text per page'], ['Runs in', 'pdf.js worker']],
    file: 'src/lib/pdf.ts',
  },
  {
    id: 'chunk', label: 'Chunker', tech: 'Sentence-aware', layer: 'main', x: -3.2, z: -2.2, color: C.parse,
    detail: 'Text is split on sentence boundaries into windows of about 160 words, with the last ~30 words of each chunk repeated at the start of the next so ideas that span a boundary stay findable.',
    facts: [['Default size', '160 words'], ['Default overlap', '30 words'], ['Library', 'none (custom)']],
    file: 'src/lib/chunker.ts',
  },
  {
    id: 'bm25', label: 'BM25 index', tech: 'Inverted index', layer: 'main', x: 0.2, z: -3.9, color: C.sparse,
    detail: 'A keyword index written from scratch: tokenise, drop stop-words, fold plurals, store postings per term. At query time each term adds IDF × saturated term frequency, normalised by chunk length.',
    facts: [['k₁', '1.5'], ['b', '0.75'], ['Structure', 'Map<term, postings>']],
    file: 'src/lib/bm25.ts',
  },
  {
    id: 'vindex', label: 'Vector index', tech: 'Flat Float32Array', layer: 'main', x: 4, z: -0.4, color: C.dense,
    detail: 'This is the "vector database". All chunk vectors live in one Float32Array (n × 384) in memory. Search is exact brute force: a dot product with every chunk, which equals cosine similarity because the vectors are L2-normalised.',
    facts: [['Type', 'in-memory, exact kNN'], ['Metric', 'cosine (dot product)'], ['Cost', 'O(n × 384) per query']],
    file: 'src/lib/vector.ts',
  },
  {
    id: 'query', label: 'Question', tech: 'User query', layer: 'main', x: -10, z: 2.8, color: C.final,
    detail: 'The question takes two paths at once: it is embedded for dense search and tokenised for BM25.',
    facts: [['Dense path', 'MiniLM embedding'], ['Keyword path', 'BM25 terms + IDF']],
  },
  {
    id: 'rrf', label: 'Fusion', tech: 'Reciprocal Rank Fusion', layer: 'main', x: 7, z: 3, color: C.fuse,
    detail: 'Dense and BM25 results are merged by rank, not score: each chunk gets Σ 1 / (60 + rank) over the lists it appears in. Scores from the two retrievers are not comparable, but ranks are.',
    facts: [['Formula', 'Σ 1 / (k + rank)'], ['k', '60'], ['Candidates', 'top-K from each (default 10)']],
    file: 'src/lib/vector.ts',
  },
  {
    id: 'context', label: 'Context', tech: 'Top-N chunks', layer: 'main', x: 10.2, z: 1.6, color: C.final,
    detail: 'The best re-ranked chunks (default 4) are numbered and packed into the prompt so the model can cite them as [1], [2]…',
    facts: [['Default N', '4'], ['Citations', 'numbered chunks + pages']],
  },
  {
    id: 'answer', label: 'Answer', tech: 'Streamed, cited', layer: 'main', x: 12.6, z: -0.6, color: C.final,
    detail: 'Tokens stream back into the UI as they arrive. Hovering a citation highlights that chunk in every view.',
    facts: [['Transport', 'Server-sent events'], ['Optional', 'yes, retrieval works without it']],
  },
  {
    id: 'embedder', label: 'Bi-encoder', tech: 'all-MiniLM-L6-v2', layer: 'worker', x: 0.6, z: 0.6, color: C.dense,
    detail: 'Turns each chunk (and the question) into a 384-number vector. Mean pooling over token embeddings, then L2 normalisation. Runs through Transformers.js on ONNX Runtime Web, on WebGPU when a fast GPU is present, otherwise multi-threaded WebAssembly.',
    facts: [['Model', EMBED_MODEL], ['Dimensions', String(EMBED_DIM)], ['Precision', 'q8 (WASM) · fp32 (WebGPU)'], ['Batch', '8 (WASM) · 16 (WebGPU)']],
    file: 'src/workers/ml.worker.ts',
  },
  {
    id: 'reranker', label: 'Cross-encoder', tech: 'ms-marco-MiniLM-L-6-v2', layer: 'worker', x: 8, z: 0.4, color: C.rerank,
    detail: 'The re-ranker. It reads the question and one chunk together and outputs a single relevance logit, so it judges how well that chunk answers the question. Slower than the bi-encoder, so it only scores the fused shortlist.',
    facts: [['Model', RERANK_MODEL], ['Trained on', 'MS MARCO passage ranking'], ['Output', '1 logit per (query, chunk)'], ['Batch', '4 pairs']],
    file: 'src/workers/ml.worker.ts',
  },
  {
    id: 'hf', label: 'Model hub', tech: 'Hugging Face', layer: 'cloud', x: 3.6, z: -1.6, color: C.llm,
    detail: 'ONNX weights for both models are downloaded once from the Hugging Face Hub and cached by the browser.',
    facts: [['Files', 'ONNX weights + tokenizer'], ['Cached in', 'browser Cache Storage']],
  },
  {
    id: 'llm', label: 'LLM API', tech: 'Claude · GPT · Gemini · DeepSeek', layer: 'cloud', x: 11.2, z: 1.4, color: C.llm,
    detail: 'Optional generation step. The visitor picks a provider and pastes their own key; the request goes straight from the browser to that provider. Claude uses the Anthropic SDK, the others use their streaming REST APIs.',
    facts: [['Default', 'Claude (Anthropic SDK)'], ['Others', 'OpenAI, Gemini, DeepSeek'], ['Key storage', 'sessionStorage, this tab only']],
    file: 'src/lib/llm.ts',
  },
];

export interface ArchLink {
  from: string;
  to: string;
  flow: Flow;
  label?: string;
}

export const LINKS: ArchLink[] = [
  { from: 'upload', to: 'parse', flow: 'ingest' },
  { from: 'parse', to: 'chunk', flow: 'ingest' },
  { from: 'chunk', to: 'bm25', flow: 'ingest', label: 'tokens' },
  { from: 'chunk', to: 'embedder', flow: 'ingest', label: 'chunk text' },
  { from: 'embedder', to: 'vindex', flow: 'ingest', label: '384-d vectors' },
  { from: 'query', to: 'embedder', flow: 'query' },
  { from: 'query', to: 'bm25', flow: 'query' },
  { from: 'embedder', to: 'vindex', flow: 'query' },
  { from: 'vindex', to: 'rrf', flow: 'query', label: 'dense top-K' },
  { from: 'bm25', to: 'rrf', flow: 'query', label: 'BM25 top-K' },
  { from: 'rrf', to: 'reranker', flow: 'query' },
  { from: 'reranker', to: 'context', flow: 'query' },
  { from: 'context', to: 'llm', flow: 'query' },
  { from: 'llm', to: 'answer', flow: 'query' },
  { from: 'hf', to: 'embedder', flow: 'model' },
  { from: 'hf', to: 'reranker', flow: 'model' },
];

export const FLOWS: { id: Flow | 'all'; label: string; color: string }[] = [
  { id: 'all', label: 'Everything', color: '#ffffff' },
  { id: 'ingest', label: 'Ingestion', color: '#5fd8e8' },
  { id: 'query', label: 'Query', color: '#ffd95e' },
  { id: 'model', label: 'Model download', color: '#f277b6' },
];

/* ───────────────────────── Key components (cards) ───────────────────────── */

export interface Component {
  role: string;
  name: string;
  tone: string;
  what: string;
  facts: [string, string][];
}

export const COMPONENTS: Component[] = [
  {
    role: 'Vector database', name: 'In-memory flat index', tone: 'var(--dense)',
    what: 'No external vector DB. Vectors sit in a single Float32Array and every query is an exact brute-force scan. That is instant for a few thousand chunks and keeps everything in the browser.',
    facts: [['Library', 'none (custom, src/lib/vector.ts)'], ['Search', 'exact kNN, cosine'], ['Memory', '~1.5 KB per chunk (384 × 4 bytes)']],
  },
  {
    role: 'Embedding model (bi-encoder)', name: 'all-MiniLM-L6-v2', tone: 'var(--dense)',
    what: 'A 6-layer sentence-transformer that encodes the question and each chunk separately into 384-d vectors, so chunk vectors can be computed once and reused for every question.',
    facts: [['ID', EMBED_MODEL], ['Output', `${EMBED_DIM}-d, mean-pooled, L2-normalised`], ['Max input', '256 word-pieces (longer text is cut)']],
  },
  {
    role: 'Re-ranker (cross-encoder)', name: 'ms-marco-MiniLM-L-6-v2', tone: 'var(--rerank)',
    what: 'Reads the question and a chunk together and scores the pair, which is more accurate than comparing two separate vectors. Too slow to run on every chunk, so it only re-orders the fused shortlist.',
    facts: [['ID', RERANK_MODEL], ['Score', 'raw logit (shown through a sigmoid)'], ['Runs on', 'WASM, q8 quantised']],
  },
  {
    role: 'Keyword retriever', name: 'BM25 (Okapi)', tone: 'var(--sparse)',
    what: 'Catches exact words, names and numbers that embeddings blur. Implemented from scratch with an inverted index, IDF and length normalisation.',
    facts: [['Library', 'none (custom, src/lib/bm25.ts)'], ['Parameters', 'k₁ = 1.5, b = 0.75'], ['Text prep', 'lower-case, stop-words, plural folding']],
  },
  {
    role: 'Fusion', name: 'Reciprocal Rank Fusion', tone: 'var(--fuse)',
    what: 'Combines the dense and BM25 lists using only rank positions, so neither retriever\'s score scale dominates. Modes: hybrid, dense only, or BM25 only.',
    facts: [['Formula', 'Σ 1 / (60 + rank)'], ['Default top-K', '10 per retriever']],
  },
  {
    role: 'Inference runtime', name: 'Transformers.js + ONNX Runtime Web', tone: 'var(--rerank)',
    what: 'Runs both models in a Web Worker. Uses WebGPU on fast GPUs and multi-threaded WebAssembly otherwise; COOP/COEP headers unlock the threads.',
    facts: [['Package', '@huggingface/transformers'], ['Backends', 'WebGPU · WASM (SIMD + threads)']],
  },
  {
    role: 'Generator (LLM)', name: 'Claude, ChatGPT, Gemini, DeepSeek', tone: '#f277b6',
    what: 'Optional. Writes a grounded answer with citations from the top chunks. The visitor brings their own API key.',
    facts: [['Claude', '@anthropic-ai/sdk'], ['Others', 'streaming fetch (REST + SSE)']],
  },
  {
    role: '3D & visuals', name: 'three.js', tone: '#5fd8e8',
    what: 'One instanced mesh draws every chunk, bloom post-processing adds the glow, and PCA projects the 384-d vectors to 3D for the embedding-space view.',
    facts: [['Package', 'three (+ OrbitControls, bloom, CSS2D labels)'], ['Also', 'Canvas 2D heat strips']],
  },
];

/* ───────────────────────── Packages table ───────────────────────── */

export interface Pkg {
  name: string;
  version: string;
  kind: 'runtime' | 'dev' | 'bundled' | 'platform';
  role: string;
  where: string;
}

export const PACKAGES: Pkg[] = [
  { name: 'react / react-dom', version: '19.3.1', kind: 'runtime', role: 'UI components and state', where: 'src/App.tsx, all pages' },
  { name: '@huggingface/transformers', version: '4.3.2', kind: 'runtime', role: 'Loads and runs the embedding model and the cross-encoder', where: 'src/workers/ml.worker.ts' },
  { name: 'onnxruntime-web', version: '1.31 (via Transformers.js)', kind: 'bundled', role: 'Executes the ONNX models on WebGPU or WebAssembly', where: 'pulled in by Transformers.js' },
  { name: 'pdfjs-dist', version: '6.5.438', kind: 'runtime', role: 'PDF text extraction, page by page', where: 'src/lib/pdf.ts' },
  { name: 'three', version: '0.187.0', kind: 'runtime', role: '3D scenes, bloom, orbit controls, this diagram', where: 'src/components/Scene3D.tsx, src/architecture/' },
  { name: '@anthropic-ai/sdk', version: '1.8.0', kind: 'runtime', role: 'Streams answers from Claude', where: 'src/lib/llm.ts' },
  { name: 'vite', version: '8.3.8', kind: 'dev', role: 'Dev server, bundler, worker bundling, COOP/COEP headers', where: 'vite.config.ts' },
  { name: '@vitejs/plugin-react', version: '6.3.0', kind: 'dev', role: 'JSX transform and fast refresh', where: 'vite.config.ts' },
  { name: 'typescript', version: '7.0.2', kind: 'dev', role: 'Type checking', where: 'tsconfig.json' },
  { name: '@types/react, @types/three', version: '19.3 / 0.187', kind: 'dev', role: 'Type definitions', where: '—' },
  { name: 'Web Workers', version: 'browser', kind: 'platform', role: 'Keeps model inference off the UI thread', where: 'src/lib/ml.ts' },
  { name: 'WebGPU / WebAssembly', version: 'browser', kind: 'platform', role: 'Hardware acceleration for inference', where: 'src/lib/ml.ts' },
  { name: 'Fetch + Server-Sent Events', version: 'browser', kind: 'platform', role: 'Streaming answers from OpenAI, Gemini, DeepSeek', where: 'src/lib/llm.ts' },
  { name: 'Vercel', version: 'hosting', kind: 'platform', role: 'Static hosting with cross-origin isolation headers', where: 'vercel.json' },
];

/** What each in-browser piece would typically become in a server-backed production system. */
export const PRODUCTION: [string, string, string][] = [
  ['Vector index', 'Float32Array, exact scan in the tab', 'pgvector, Qdrant, Weaviate or Pinecone with an HNSW / IVF index'],
  ['Embeddings', 'MiniLM in each visitor\'s browser', 'Embedding service or API, run once per document at upload, results stored'],
  ['Keyword search', 'Custom BM25 in memory', 'OpenSearch / Elasticsearch, or Postgres full-text search'],
  ['Re-ranking', 'Cross-encoder on WASM', 'GPU re-ranker service or a hosted re-rank API, with batching'],
  ['LLM call', 'Browser → provider with the visitor\'s key', 'Backend proxy that holds the key, rate-limits and caches'],
  ['Storage', 'Nothing persists; rebuilt per visit', 'Object storage for files, database for chunks and vectors'],
];
