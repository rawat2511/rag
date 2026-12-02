import { useState } from 'react';
import { Spotlight } from '../indexing/Spotlight';
import { COMPONENTS, FLOWS, LINKS, NODES, PACKAGES, PRODUCTION, type Flow, type Pkg } from './arch';
import { ArchScene } from './ArchScene';
import '../indexing/indexing.css';
import './architecture.css';

const KIND_LABEL: Record<Pkg['kind'], string> = { runtime: 'Runtime', bundled: 'Bundled', dev: 'Dev', platform: 'Platform' };

export default function ArchitecturePage() {
  const [flow, setFlow] = useState<Flow | 'all'>('all');
  const [selected, setSelected] = useState<string | null>(null);
  const node = NODES.find((n) => n.id === selected) ?? null;
  const links = node ? LINKS.filter((l) => l.from === node.id || l.to === node.id) : [];
  const name = (id: string) => NODES.find((n) => n.id === id)!.label;

  return (
    <div className="app arch">
      <nav className="topbar">
        <a className="logo" href="#/"><span className="logo-mark" />RAG Lens</a>
        <div className="ix-nav">
          <a href="#/">Pipeline</a>
          <a href="#/indexing">Indexing</a>
          <a href="#/bm25">BM25</a>
          <a href="#/architecture" className="on" aria-current="page">Architecture</a>
        </div>
        <span />
      </nav>

      <header className="ix-hero">
        <p className="eyebrow">Tech stack · architecture</p>
        <h1>What RAG Lens is <em>built with</em></h1>
        <p className="lede">
          The whole pipeline runs in the browser. There is no server and no hosted vector database: a flat in-memory index, a MiniLM bi-encoder
          for embeddings, a hand-written BM25, Reciprocal Rank Fusion and an MS MARCO cross-encoder for re-ranking. Only the optional answer
          step calls an LLM API.
        </p>
      </header>

      <section className="arch-stage" aria-label="3D architecture diagram">
        <ArchScene flow={flow} selected={selected} onSelect={setSelected} />

        <div className="arch-flows" role="radiogroup" aria-label="Highlight a data flow">
          {FLOWS.map((f) => (
            <button
              key={f.id}
              type="button"
              role="radio"
              aria-checked={flow === f.id}
              className={flow === f.id ? 'on' : ''}
              style={{ ['--c' as string]: f.color }}
              onClick={() => setFlow(f.id)}
            >
              <i />{f.label}
            </button>
          ))}
        </div>

        {node ? (
          <aside className="arch-card" key={node.id} style={{ ['--c' as string]: node.color }}>
            <button type="button" className="arch-close" onClick={() => setSelected(null)} aria-label="Close details">×</button>
            <p className="arch-card-kicker">{node.tech}</p>
            <h2>{node.label}</h2>
            <p>{node.detail}</p>
            <dl>
              {node.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
            </dl>
            {links.length > 0 && (
              <p className="arch-links">
                {links.map((l, i) => (
                  <span key={i} className={`chip flow-${l.flow}`}>{l.from === node.id ? `→ ${name(l.to)}` : `← ${name(l.from)}`}</span>
                ))}
              </p>
            )}
            {node.file && <p className="arch-file"><code>{node.file}</code></p>}
          </aside>
        ) : (
          <p className="arch-hint">Click any block for details · drag to orbit</p>
        )}
      </section>

      <section className="arch-section">
        <h3>Key components</h3>
        <p className="ix-note">The pieces people usually ask about first: where the vectors live, which models embed and re-rank, and how the two retrievers are combined.</p>
        <div className="arch-grid">
          {COMPONENTS.map((c) => (
            <Spotlight key={c.role} className="arch-comp" style={{ ['--tone' as string]: c.tone }}>
              <span className="arch-role">{c.role}</span>
              <b>{c.name}</b>
              <span className="arch-what">{c.what}</span>
              <span className="arch-facts">
                {c.facts.map(([k, v]) => <span key={k}><em>{k}</em>{v}</span>)}
              </span>
            </Spotlight>
          ))}
        </div>
      </section>

      <section className="arch-section arch-encoders">
        <h3>Bi-encoder vs cross-encoder</h3>
        <div className="arch-vs">
          <div style={{ ['--tone' as string]: 'var(--dense)' }}>
            <h4 className="col-title">Bi-encoder · retrieval</h4>
            <pre>{'question ─▶ MiniLM ─▶ vector q\nchunk    ─▶ MiniLM ─▶ vector c\nscore = q · c   (cosine)'}</pre>
            <p>Encodes each text <b>on its own</b>. Chunk vectors are computed once at upload, so a search is just dot products. That is fast enough for every chunk, but the model never sees the question and chunk side by side.</p>
          </div>
          <div style={{ ['--tone' as string]: 'var(--rerank)' }}>
            <h4 className="col-title">Cross-encoder · re-ranking</h4>
            <pre>{'[question ‖ chunk] ─▶ MiniLM ─▶ score'}</pre>
            <p>Reads the question and chunk <b>together</b>, with attention across both, so it judges relevance far more precisely. It needs one model pass per pair, so it only re-orders the fused shortlist (top-K, default 10).</p>
          </div>
        </div>
      </section>

      <section className="arch-section">
        <h3>Packages and platform APIs</h3>
        <div className="ix-table-wrap">
          <table className="arch-table">
            <thead>
              <tr><th scope="col">Package</th><th scope="col">Version</th><th scope="col">Type</th><th scope="col">Used for</th><th scope="col">Where</th></tr>
            </thead>
            <tbody>
              {PACKAGES.map((p) => (
                <tr key={p.name}>
                  <th scope="row"><code>{p.name}</code></th>
                  <td>{p.version}</td>
                  <td><span className={`chip kind-${p.kind}`}>{KIND_LABEL[p.kind]}</span></td>
                  <td>{p.role}</td>
                  <td className="arch-where">{p.where}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="ix-note">
          Not used: no LangChain or LlamaIndex, no hosted vector database, no backend. BM25, the vector search, RRF, PCA and the chunker are each
          about 100 lines of TypeScript in <code>src/lib/</code>.
        </p>
      </section>

      <section className="arch-section">
        <h3>From browser demo to production</h3>
        <p className="ix-note">Running everything in the tab is ideal for a demo of a single document. For many users or many documents, each piece maps to a server-side equivalent.</p>
        <div className="ix-table-wrap">
          <table className="arch-table">
            <thead><tr><th scope="col">Piece</th><th scope="col">In RAG Lens</th><th scope="col">Typical production choice</th></tr></thead>
            <tbody>
              {PRODUCTION.map(([piece, now, prod]) => (
                <tr key={piece}><th scope="row">{piece}</th><td>{now}</td><td>{prod}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
