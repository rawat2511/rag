import { Fragment, useCallback, useEffect, useMemo, useState } from 'react';
import { EMBED_DIM, EMBED_MODEL } from '../config';
import { ml } from '../lib/ml';
import { pca3d, project, type Projection } from '../lib/vector';
import { Cloud3D, Vectors3D, type V3 } from './Embed3D';
import { LessonFooter, Nav, useLessonTitle } from './Nav';

/* ───────────── Part 1: two draggable vectors in 3D ───────────── */

const unit = (v: V3): V3 => { const n = Math.hypot(...v) || 1; return [v[0] / n, v[1] / n, v[2] / n]; };
const PRESETS: Record<string, [V3, V3]> = {
  Similar: [unit([1, 0.35, 0.25]), unit([0.85, 0.6, 0.1])],
  Unrelated: [unit([1, 0.15, 0]), unit([0, 0.15, 1])],
  Opposite: [unit([0.9, 0.4, 0.2]), unit([-0.9, -0.45, -0.15])],
};
const LENGTHS: [number, number] = [1, 0.75];

function VectorPlay() {
  const [a, setA] = useState<V3>(PRESETS.Similar[0]);
  const [b, setB] = useState<V3>(unit([0.4, 0.75, 0.55]));
  const cos = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
  const angle = Math.round((Math.acos(cos) * 180) / Math.PI);
  const dot = LENGTHS[0] * LENGTHS[1] * cos;
  const verdict = cos > 0.8 ? 'Very similar meaning' : cos > 0.45 ? 'Related' : cos > -0.1 ? 'Unrelated' : 'Opposite direction';
  const onChange = useCallback((which: 0 | 1, dir: V3) => (which === 0 ? setA(dir) : setB(dir)), []);

  return (
    <div className="vp">
      <Vectors3D a={a} b={b} lengths={LENGTHS} onChange={onChange} />
      <div className="vp-read">
        <div className="vp-big"><span>cosine similarity · {angle}° apart</span><b>{cos.toFixed(3)}</b><em>{verdict}</em></div>
        <div className="vp-bar"><i style={{ left: `${((cos + 1) / 2) * 100}%` }} /><span>−1 opposite</span><span>0 unrelated</span><span>1 same</span></div>
        <dl className="vp-math">
          <div><dt>A · B (dot product)</dt><dd>{dot.toFixed(3)}</dd></div>
          <div><dt>|A| , |B| (lengths)</dt><dd>{LENGTHS[0].toFixed(2)} , {LENGTHS[1].toFixed(2)}</dd></div>
          <div><dt>cos θ = A·B / (|A||B|)</dt><dd>{cos.toFixed(3)}</dd></div>
          <div><dt>A = [x, y, z]</dt><dd>[{a.map((x) => x.toFixed(2)).join(', ')}]</dd></div>
          <div><dt>B direction</dt><dd>[{b.map((x) => x.toFixed(2)).join(', ')}]</dd></div>
        </dl>
        <p className="ix-note">Drag the coloured tips around the sphere. The dashed white line drops B onto A: its length along A is the dot product. Cosine ignores length and looks only at the angle. Embedding models usually <b>normalise</b> vectors to length 1, so cosine and dot product become the same number. Real embeddings work the same way, just in 384 dimensions instead of 3.</p>
        <div className="seg small">
          {Object.entries(PRESETS).map(([name, [pa, pb]]) => <button key={name} type="button" onClick={() => { setA(pa); setB(pb); }}>{name}</button>)}
        </div>
      </div>
    </div>
  );
}

/* ───────────── Part 2: the real model ───────────── */

const DEFAULT_SENTENCES = [
  'The cat is sleeping on the mat.',
  'A kitten naps on a rug.',
  'Stock prices fell sharply today.',
  'Investors sold shares as markets dropped.',
  'How old must a senator be?',
  'Senators must be at least thirty years old.',
  'We had a picnic on the river bank.',
  'The bank raised its interest rates.',
];

const PALETTE = ['#58a8ff', '#58a8ff', '#ffab3d', '#ffab3d', '#4fd6a8', '#4fd6a8', '#f277b6', '#b98cff', '#5fd8e8', '#ffd95e', '#ff8a80', '#a9b2ff'];

const cosine = (x: Float32Array, y: Float32Array) => { let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * y[i]; return s; };
const wordSet = (s: string) => new Set(s.toLowerCase().match(/[a-z]+/g)?.filter((w) => !/^(the|a|an|on|is|be|at|as|its|we|had|must|of|how)$/.test(w)) ?? []);
const overlap = (x: string, y: string) => {
  const a = wordSet(x), b = wordSet(y);
  let n = 0; for (const w of a) if (b.has(w)) n++;
  return a.size + b.size - n ? n / (a.size + b.size - n) : 0;
};

function heat(v: number) {
  // −0.1 … 1 → dark → blue → yellow
  const t = Math.max(0, Math.min(1, (v + 0.1) / 1.1));
  const h = 220 - t * 170;
  return `hsl(${h} ${40 + t * 50}% ${10 + t * 50}%)`;
}

function RealModel() {
  const [raw, setRaw] = useState(DEFAULT_SENTENCES.join('\n'));
  const sentences = useMemo(() => raw.split('\n').map((s) => s.trim()).filter(Boolean).slice(0, 12), [raw]);
  const [vecs, setVecs] = useState<Float32Array[] | null>(null);
  const [embeddedFor, setEmbeddedFor] = useState('');
  const [status, setStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [progress, setProgress] = useState(0);
  const [err, setErr] = useState('');
  const [pair, setPair] = useState<[number, number]>([0, 1]);
  const [hover, setHover] = useState<number | null>(null);
  const [query, setQuery] = useState('feline resting on a carpet');
  const [qvec, setQvec] = useState<Float32Array | null>(null);

  useEffect(() => {
    ml.onDownload = (model, loaded, total) => { if (model === 'embedder') setProgress(loaded / total); };
    return () => { ml.onDownload = null; };
  }, []);

  const run = async () => {
    setStatus('loading');
    setErr('');
    try {
      const out: Float32Array[] = [];
      await ml.embed(sentences, 'wasm', () => setProgress(1), (start, data) => {
        for (let i = 0; i * EMBED_DIM < data.length; i++) out[start + i] = data.slice(i * EMBED_DIM, (i + 1) * EMBED_DIM);
      });
      setVecs(out);
      setEmbeddedFor(sentences.join('\n'));
      setPair([0, Math.min(1, sentences.length - 1)]);
      setStatus('ready');
      if (query.trim()) setQvec(await ml.embedQuery(query, 'wasm'));
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setStatus('error');
    }
  };

  useEffect(() => {
    if (status !== 'ready' || !query.trim()) { setQvec(null); return; }
    let live = true;
    const t = setTimeout(() => { void ml.embedQuery(query, 'wasm').then((v) => { if (live) setQvec(v); }); }, 350);
    return () => { live = false; clearTimeout(t); };
  }, [query, status]);

  const stale = status === 'ready' && embeddedFor !== sentences.join('\n');
  const ready = status === 'ready' && vecs && vecs.length === sentences.length && !stale;

  const proj: Projection | null = useMemo(() => {
    if (!ready || !vecs) return null;
    const flat = new Float32Array(vecs.length * EMBED_DIM);
    vecs.forEach((v, i) => flat.set(v, i * EMBED_DIM));
    return pca3d(flat, vecs.length, EMBED_DIM);
  }, [ready, vecs]);

  const pts = useMemo(() => {
    if (!proj || !vecs) return null;
    const raw = vecs.map((_, i) => [proj.coords[i * 3], proj.coords[i * 3 + 1], proj.coords[i * 3 + 2]] as V3);
    const q = qvec ? project(proj, qvec) : null;
    // Centre and scale so the cloud fills a ±2.3 cube; the query uses the same transform.
    const all = q ? [...raw, q] : raw;
    const c = [0, 1, 2].map((k) => all.reduce((s2, p) => s2 + p[k], 0) / all.length);
    const m = Math.max(1e-6, ...all.flatMap((p) => p.map((x, k) => Math.abs(x - c[k]))));
    const f = (p: V3): V3 => [((p[0] - c[0]) / m) * 2.3, ((p[1] - c[1]) / m) * 2.3, ((p[2] - c[2]) / m) * 2.3];
    return { xyz: raw.map(f), q: q ? f(q) : null };
  }, [proj, vecs, qvec]);

  const ranked = ready && vecs && qvec ? vecs.map((v, i) => ({ i, s: cosine(v, qvec) })).sort((x, y) => y.s - x.s) : [];
  const sel = hover ?? pair[0];

  return (
    <div className="em">
      <div className="em-input">
        <label htmlFor="em-sents" className="col-title" style={{ ['--tone' as string]: 'var(--dense)' }}>Sentences <small>one per line, up to 12</small></label>
        <textarea id="em-sents" className="ln-textarea" rows={8} value={raw} onChange={(e) => setRaw(e.target.value)} />
        <div className="em-run">
          <button type="button" className="btn primary" onClick={() => void run()} disabled={status === 'loading' || sentences.length < 2}>
            {status === 'loading' ? 'Embedding…' : ready ? 'Re-embed' : stale ? 'Embed the new sentences' : 'Embed with MiniLM'}
          </button>
          <span className="em-model"><code>{EMBED_MODEL}</code> · {EMBED_DIM} dimensions · runs in your browser, about 23 MB downloaded once</span>
        </div>
        {status === 'loading' && progress < 1 && <div className="em-progress"><i style={{ width: `${progress * 100}%` }} /><span>Downloading model {Math.round(progress * 100)}%</span></div>}
        {err && <p className="em-err">Could not run the model: {err}</p>}
      </div>

      {!ready && status !== 'loading' && (
        <div className="em-placeholder">
          <p>Press <b>Embed with MiniLM</b> to turn each sentence into {EMBED_DIM} numbers and compare them. Look at the cat/kitten pair: no shared words, but nearly the same vector. Then the two "bank" sentences: a shared word, different meanings.</p>
        </div>
      )}

      {ready && vecs && pts && (
        <div className="em-results">
          <div className="ln-panel">
            <h3 className="col-title" style={{ ['--tone' as string]: 'var(--final)' }}>Similarity matrix <small>cosine, click a cell</small></h3>
            <div className="em-matrix" style={{ gridTemplateColumns: `28px repeat(${vecs.length}, 1fr)` }}>
              <span />
              {vecs.map((_, j) => <span key={j} className="em-axis" style={{ color: PALETTE[j] }}>{j + 1}</span>)}
              {vecs.map((vi, i) => (
                <Fragment key={i}>
                  <span className="em-axis" style={{ color: PALETTE[i] }}>{i + 1}</span>
                  {vecs.map((vj, j) => {
                    const c = cosine(vi, vj);
                    const on = (pair[0] === i && pair[1] === j) || (pair[0] === j && pair[1] === i);
                    return (
                      <button key={j} type="button" className={`em-cell${on ? ' on' : ''}`} style={{ background: heat(c) }} onClick={() => setPair([i, j])} title={`${i + 1} vs ${j + 1}: ${c.toFixed(2)}`}>
                        {c.toFixed(2).replace('0.', '.')}
                      </button>
                    );
                  })}
                </Fragment>
              ))}
            </div>
            <div className="em-pair">
              <p><b style={{ color: PALETTE[pair[0]] }}>{pair[0] + 1}</b> {sentences[pair[0]]}</p>
              <p><b style={{ color: PALETTE[pair[1]] }}>{pair[1] + 1}</b> {sentences[pair[1]]}</p>
              <div className="ln-stats two">
                <div><b>{cosine(vecs[pair[0]], vecs[pair[1]]).toFixed(2)}</b><span>meaning (cosine)</span></div>
                <div><b>{Math.round(overlap(sentences[pair[0]], sentences[pair[1]]) * 100)}%</b><span>shared words</span></div>
              </div>
            </div>
          </div>

          <div className="ln-panel">
            <h3 className="col-title" style={{ ['--tone' as string]: 'var(--fuse)' }}>Embedding space <small>384 dimensions squashed to 3 with PCA · drag to rotate</small></h3>
            <Cloud3D
              points={pts.xyz}
              names={sentences}
              colors={sentences.map((_, i) => PALETTE[i])}
              query={pts.q}
              nearest={ranked.slice(0, 2).map((r) => r.i)}
              hover={hover}
              onHover={setHover}
            />
            <p className="ix-note">PCA keeps only the three directions with the most spread, so distances here are rough. The matrix shows the true similarities. Type a query below and watch it land near the sentences that mean the same thing.</p>
          </div>

          <div className="ln-panel">
            <h3 className="col-title" style={{ ['--tone' as string]: '#fff' }}>Search these sentences</h3>
            <input type="text" className="ln-input" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Query" />
            <ol className="em-rank">
              {ranked.map(({ i, s }) => (
                <li key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                  <span className="em-rank-bar"><i style={{ width: `${Math.max(0, s) * 100}%`, background: PALETTE[i] }} /></span>
                  <b>{s.toFixed(2)}</b><span>{sentences[i]}</span>
                </li>
              ))}
            </ol>
          </div>

          <div className="ln-panel">
            <h3 className="col-title" style={{ ['--tone' as string]: PALETTE[sel] }}>What the model actually outputs <small>sentence {sel + 1}, all {EMBED_DIM} numbers</small></h3>
            <div className="em-strip">
              {Array.from(vecs[sel]).map((v, d) => <i key={d} style={{ background: v >= 0 ? `rgba(88,168,255,${Math.min(1, v * 8)})` : `rgba(255,171,61,${Math.min(1, -v * 8)})` }} title={`dim ${d}: ${v.toFixed(3)}`} />)}
            </div>
            <p className="ix-note">Blue cells are positive, orange negative. No single number means "cat" or "money"; meaning is spread across all of them. Hover a sentence to compare strips.</p>
          </div>
        </div>
      )}
    </div>
  );
}

export default function EmbeddingsPage() {
  useLessonTitle('Embeddings');
  return (
    <div className="app ix ln">
      <Nav current="embeddings" />
      <header className="ix-hero">
        <p className="eyebrow">Lesson 2 · Ingestion</p>
        <h1>Embeddings: meaning as <em>a direction in space</em></h1>
        <p className="lede">
          An embedding model reads a piece of text and outputs a fixed-length list of numbers. It is trained so that texts which mean
          the same thing point the same way, even when they share no words. Retrieval then becomes geometry: find the vectors nearest the question.
        </p>
      </header>

      <section className="ln-section first">
        <h2 className="ln-h">1 · Similarity is an angle</h2>
        <p className="ln-sub">Real embeddings have hundreds of dimensions, but the maths is the same as for these two arrows in 2D.</p>
        <VectorPlay />
      </section>

      <section className="ln-section">
        <h2 className="ln-h">2 · Try a real embedding model</h2>
        <p className="ln-sub">This is the same MiniLM model the live pipeline uses, running locally in a Web Worker. Edit the sentences and see what it thinks is similar.</p>
        <RealModel />
      </section>

      <section className="ln-section">
        <h2 className="ln-h">Things worth knowing</h2>
        <div className="ln-cards3">
          <div className="ln-card"><b>Same model for both sides</b><p>Queries and chunks must be embedded by the same model. Vectors from two different models live in unrelated spaces and cannot be compared.</p></div>
          <div className="ln-card"><b>Bigger is not always better</b><p>Larger models (768–3072 dimensions) capture more nuance but cost more memory per chunk and are slower. Check a leaderboard such as MTEB for your language and domain.</p></div>
          <div className="ln-card"><b>Weak spots</b><p>Embeddings blur exact tokens: part numbers, names, dates and negation ("not allowed" vs "allowed" can sit close). That is why hybrid search adds BM25.</p></div>
        </div>
      </section>

      <LessonFooter current="embeddings" />
    </div>
  );
}
