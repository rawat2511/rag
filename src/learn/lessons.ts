/** The learning path. Order here is the order of the nav and the "next lesson" links. */
export interface Lesson {
  id: string;
  /** Short label for the nav bar. */
  nav: string;
  title: string;
  blurb: string;
  /** What the visitor can play with on that page. */
  try: string;
  minutes: number;
  stage: 'Basics' | 'Ingestion' | 'Retrieval' | 'Generation' | 'Quality' | 'Beyond';
}

export const LESSONS: Lesson[] = [
  { id: 'learn', nav: 'Start', title: 'What is RAG?', blurb: 'Why language models need retrieval, the pipeline in eight steps, a quiz and a glossary.', try: 'Ask with and without retrieval', minutes: 6, stage: 'Basics' },
  { id: 'chunking', nav: 'Chunking', title: 'Chunking', blurb: 'How documents are split into retrievable pieces, and how size and overlap change what a search can find.', try: 'Five chunking strategies on live text', minutes: 8, stage: 'Ingestion' },
  { id: 'embeddings', nav: 'Embeddings', title: 'Embeddings', blurb: 'Turning text into vectors whose distance means similarity of meaning, not of spelling.', try: 'Drag vectors; run a real embedding model', minutes: 10, stage: 'Ingestion' },
  { id: 'indexing', nav: 'Indexes', title: 'Vector indexes', blurb: 'Seven ways a vector database avoids comparing the query with every vector: IVF, HNSW, PQ, LSH and more.', try: '3D animations of each index', minutes: 12, stage: 'Retrieval' },
  { id: 'bm25', nav: 'BM25', title: 'Keyword search (BM25)', blurb: 'The classic ranking formula that catches exact names, numbers and rare words that embeddings blur.', try: 'Tune k₁ and b on a live corpus', minutes: 10, stage: 'Retrieval' },
  { id: 'fusion', nav: 'Fusion', title: 'Fusion & re-ranking', blurb: 'Merging keyword and vector results with Reciprocal Rank Fusion, then re-ordering them with a cross-encoder.', try: 'Re-order two result lists and watch the merge', minutes: 8, stage: 'Retrieval' },
  { id: 'prompting', nav: 'Prompting', title: 'Context & prompting', blurb: 'Packing retrieved chunks into a prompt: token budgets, ordering, citations and refusing when the answer is missing.', try: 'Build a prompt under a token budget', minutes: 8, stage: 'Generation' },
  { id: 'evaluation', nav: 'Evaluation', title: 'Evaluating RAG', blurb: 'Measuring retrieval (precision, recall, MRR, nDCG) and answers (faithfulness, relevance).', try: 'Grade results and see every metric update', minutes: 10, stage: 'Quality' },
  { id: 'patterns', nav: 'Patterns', title: 'Advanced patterns', blurb: 'Query rewriting, HyDE, multi-query, parent-child chunks, contextual retrieval, filters, agents and GraphRAG.', try: 'Animated flow for each pattern', minutes: 10, stage: 'Beyond' },
  { id: 'architecture', nav: 'Architecture', title: 'How RAG Lens is built', blurb: 'Every component of this app, where it runs, and what it would become in a production system.', try: 'Step through the ingestion and query flows', minutes: 6, stage: 'Beyond' },
];

export const lessonHash = (id: string) => `#/${id}`;
