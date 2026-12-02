import { lazy, Suspense, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

const App = lazy(() => import('./App'));
const IndexingPage = lazy(() => import('./indexing/IndexingPage'));
const Bm25Page = lazy(() => import('./bm25/Bm25Page'));
const ArchitecturePage = lazy(() => import('./architecture/ArchitecturePage'));

const route = () => {
  const h = location.hash;
  return h.startsWith('#/indexing') ? 'indexing' : h.startsWith('#/bm25') ? 'bm25' : h.startsWith('#/architecture') ? 'architecture' : 'app';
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
  return <Suspense fallback={null}>{page === 'indexing' ? <IndexingPage /> : page === 'bm25' ? <Bm25Page /> : page === 'architecture' ? <ArchitecturePage /> : <App />}</Suspense>;
}

createRoot(document.getElementById('root')!).render(<Root />);
