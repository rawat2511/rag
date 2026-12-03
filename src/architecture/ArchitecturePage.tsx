import { useEffect, useState } from 'react';
import { Spotlight } from '../indexing/Spotlight';
import { LessonFooter, Nav, useLessonTitle } from '../learn/Nav';
import { ArchFlow2D, ALIAS, FLOW_EDGES, WALKS } from './ArchFlow2D';
import { COMPONENTS, FLOWS, LAYERS, NODES, PACKAGES, PRODUCTION, type Flow, type Pkg } from './arch';
import { ArchScene } from './ArchScene';
import '../indexing/indexing.css';
import './architecture.css';

const KIND_LABEL: Record<Pkg['kind'], string> = { runtime: 'Runtime', bundled: 'Bundled', dev: 'Dev', platform: 'Platform' };

function NodeCard({ id, onClose }: { id: string; onClose: () => void }) {
  const node = NODES.find((n) => n.id === (ALIAS[id] ?? id))!;
  const name = (x: string) => NODES.find((n) => n.id === (ALIAS[x] ?? x))!.label;
  const links = FLOW_EDGES.filter((l) => (ALIAS[l.from] ?? l.from) === node.id || (ALIAS[l.to] ?? l.to) === node.id);
  const layer = LAYERS.find((l) => l.id === node.layer)!;
  return (
    <aside className="arch-card" key={node.id} style={{ ['--c' as string]: node.color }}>
      <button type="button" className="arch-close" onClick={onClose} aria-label="Close details">×</button>
      <p className="arch-card-kicker">{node.tech}</p>
      <h2>{node.label}</h2>
      <p className="arch-runs" style={{ ['--r' as string]: layer.color }}><i />Runs in: {layer.label}</p>
      <p>{node.detail}</p>
      <dl>
        {node.facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
      </dl>
      {links.length > 0 && (
        <p className="arch-links">
          {links.map((l, i) => (
            <span key={i} className={`chip flow-${l.flow}`}>{(ALIAS[l.from] ?? l.from) === node.id ? `→ ${name(l.to)}` : `← ${name(l.from)}`}</span>
          ))}
        </p>
      )}
      {node.file && <p className="arch-file"><code>{node.file}</code></p>}
    </aside>
  );
}

type Walk = { flow: 'ingest' | 'query'; step: number } | null;

export default function ArchitecturePage() {
  useLessonTitle('Architecture');
  const [view, setView] = useState<'2d' | '3d'>('2d');
  const [flow, setFlow] = useState<Flow | 'all'>('all');
  const [selected, setSelected] = useState<string | null>(null);
  const [walk, setWalk] = useState<Walk>(null);
  const [auto, setAuto] = useState(true);
  const steps = walk ? WALKS[walk.flow] : [];
  const step = walk ? steps[walk.step] : null;

  useEffect(() => {
    if (!walk || !auto) return;
    const t = setTimeout(() => setWalk((w) => (w && w.step < WALKS[w.flow].length - 1 ? { ...w, step: w.step + 1 } : (setAuto(false), w))), 3400);
    return () => clearTimeout(t);
  }, [walk, auto]);

  const startWalk = (f: 'ingest' | 'query') => { setSelected(null); setFlow('all'); setAuto(true); setWalk({ flow: f, step: 0 }); };
  const go = (d: number) => { setAuto(false); setWalk((w) => w && { ...w, step: Math.min(WALKS[w.flow].length - 1, Math.max(0, w.step + d)) }); };

  const flowPicker = (
    <div className="arch-flows" role="radiogroup" aria-label="Highlight a data flow">
      {FLOWS.map((f) => (
        <button
          key={f.id}
          type="button"
          role="radio"
          aria-checked={flow === f.id && !walk}
          className={flow === f.id && !walk ? 'on' : ''}
          style={{ ['--c' as string]: f.color }}
          onClick={() => { setWalk(null); setFlow(f.id); }}
        >
          <i />{f.label}
        </button>
      ))}
    </div>
  );

  return (
    <div className="app ix arch">
      <Nav current="architecture" />

      <header className="ix-hero">
        <p className="eyebrow">Lesson 9 · Tech stack & architecture</p>
        <h1>How RAG Lens is <em>built</em></h1>
        <p className="lede">
          The whole pipeline runs in the browser. There is no server and no hosted vector database: a flat in-memory index, a MiniLM bi-encoder
          for embeddings, a hand-written BM25, Reciprocal Rank Fusion and an MS MARCO cross-encoder for re-ranking. Only the optional answer
          step calls an LLM API.
        </p>
      </header>

      <div className="arch-toolbar">
        <div className="seg" role="radiogroup" aria-label="Diagram view">
          <button type="button" role="radio" aria-checked={view === '2d'} className={view === '2d' ? 'on' : ''} onClick={() => setView('2d')}>Data flow</button>
          <button type="button" role="radio" aria-checked={view === '3d'} className={view === '3d' ? 'on' : ''} onClick={() => { setView('3d'); setWalk(null); }}>Runtime layers</button>
        </div>
        {view === '2d' && flowPicker}
        {view === '2d' && (
          <div className="arch-walk-btns">
            <span>Walk through:</span>
            <button type="button" className={`btn ghost${walk?.flow === 'ingest' ? ' on' : ''}`} onClick={() => startWalk('ingest')}>▶ Ingestion</button>
            <button type="button" className={`btn ghost${walk?.flow === 'query' ? ' on' : ''}`} onClick={() => startWalk('query')}>▶ A question</button>
          </div>
        )}
      </div>

      {view === '2d' ? (
        <section className="arch-2d-stage" aria-label="3D architecture flow diagram">
          <ArchFlow2D flow={flow} selected={walk ? null : selected} onSelect={(id) => { setWalk(null); setSelected(id); }} walk={step} />
          <div className="arch-under">
            {walk && step ? (
              <div className={`arch-walk ${walk.flow}`} key={`${walk.flow}-${walk.step}`}>
                <span className="ix-step-no">{walk.flow === 'ingest' ? 'Ingestion' : 'Query'} · step {walk.step + 1} / {steps.length}</span>
                <b>{step.title}</b>
                <p>{step.text}</p>
                <div className="arch-walk-nav">
                  <button type="button" className="btn ghost" onClick={() => go(-1)} disabled={walk.step === 0}>← Back</button>
                  <span className="arch-dots">{steps.map((_, i) => <i key={i} className={i === walk.step ? 'on' : i < walk.step ? 'done' : ''} />)}</span>
                  {walk.step < steps.length - 1
                    ? <button type="button" className="btn primary" onClick={() => go(1)}>Next →</button>
                    : <button type="button" className="btn primary" onClick={() => setWalk(null)}>Done</button>}
                  <label className="ix-auto"><input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} /> Auto-play</label>
                </div>
              </div>
            ) : selected ? (
              <NodeCard id={selected} onClose={() => setSelected(null)} />
            ) : (
              <p className="arch-hint2">Drag to rotate, use + / − to zoom. Click any block for details, or press <b>▶ A question</b> to follow one through the system step by step.</p>
            )}
            <div className="arch-key">
              <span className="arch-key-title">Arrows · data flow</span>
              <span><i className="ln" style={{ background: '#5fd8e8' }} />Ingestion</span>
              <span><i className="ln" style={{ background: '#ffd95e' }} />Query</span>
              <span><i className="ln dash" style={{ borderColor: '#f277b6' }} />Model download</span>
              <span className="arch-key-title">Left strip · where it runs</span>
              {LAYERS.map((l) => <span key={l.id}><i className="strip" style={{ background: l.color }} />{l.label}</span>)}
            </div>
          </div>
        </section>
      ) : (
        <section className="arch-stage" aria-label="3D architecture diagram">
          <ArchScene flow={flow} selected={selected && (ALIAS[selected] ?? selected)} onSelect={setSelected} />
          {flowPicker}
          {selected ? <NodeCard id={selected} onClose={() => setSelected(null)} /> : <p className="arch-hint">Click any block for details · drag to orbit</p>}
        </section>
      )}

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

      <LessonFooter current="architecture" />
    </div>
  );
}
