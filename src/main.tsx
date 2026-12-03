import { lazy, Suspense, useEffect, useState, type ComponentType, type LazyExoticComponent } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

const PAGES: Record<string, LazyExoticComponent<ComponentType>> = {
  app: lazy(() => import('./App')),
  learn: lazy(() => import('./learn/LearnPage')),
  chunking: lazy(() => import('./learn/ChunkingPage')),
  embeddings: lazy(() => import('./learn/EmbeddingsPage')),
  indexing: lazy(() => import('./indexing/IndexingPage')),
  bm25: lazy(() => import('./bm25/Bm25Page')),
  fusion: lazy(() => import('./learn/FusionPage')),
  prompting: lazy(() => import('./learn/PromptingPage')),
  evaluation: lazy(() => import('./learn/EvaluationPage')),
  patterns: lazy(() => import('./learn/PatternsPage')),
  architecture: lazy(() => import('./architecture/ArchitecturePage')),
};

/** "#/bm25/idf" → "bm25"; anything unknown → the live pipeline. */
const route = () => {
  const id = location.hash.replace(/^#\/?/, '').split('/')[0];
  return id in PAGES ? id : 'app';
};

function Root() {
  const [page, setPage] = useState(route);
  useEffect(() => {
    const onHash = () => setPage((prev) => {
      const next = route();
      if (next !== prev) window.scrollTo(0, 0);
      return next;
    });
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  const Page = PAGES[page];
  return <Suspense fallback={null}><Page /></Suspense>;
}

createRoot(document.getElementById('root')!).render(<Root />);
