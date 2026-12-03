import { useEffect, useMemo, useRef, useState } from 'react';
import { ml } from '../lib/ml';
import { LessonFooter, Nav, useLessonTitle } from './Nav';

const QUERY = 'What is the minimum age to become a senator?';

interface Doc { id: string; title: string; text: string; relevant: boolean; ce: number }

const DOCS: Record<string, Doc> = {
  D1: { id: 'D1', title: 'Article I, §3', text: 'No Person shall be a Senator who shall not have attained to the Age of thirty Years, and been nine Years a Citizen.', relevant: true, ce: 0.97 },
  D2: { id: 'D2', title: 'Senate terms', text: 'Senators serve six-year terms, and about one third of the Senate is elected every two years.', relevant: false, ce: 0.38 },
  D3: { id: 'D3', title: 'Eligibility summary', text: 'Age requirements for federal office: Representatives 25, Senators 30, President 35.', relevant: true, ce: 0.91 },
  D4: { id: 'D4', title: 'News item', text: 'Senator Smith, age 72, introduced a bill to raise the minimum wage.', relevant: false, ce: 0.04 },
  D5: { id: 'D5', title: 'Congress overview', text: 'Members of Congress must satisfy the constitutional eligibility rules before taking their seats.', relevant: false, ce: 0.21 },
  D6: { id: 'D6', title: 'Vice President', text: 'The Vice President of the United States shall be President of the Senate.', relevant: false, ce: 0.03 },
  D7: { id: 'D7', title: 'House membership', text: 'Requirements for becoming a member of the House of Representatives include being 25 years old.', relevant: false, ce: 0.24 },
  D8: { id: 'D8', title: '26th Amendment', text: 'The minimum voting age was lowered to eighteen by the Twenty-sixth Amendment.', relevant: false, ce: 0.09 },
};

const DENSE0 = ['D2', 'D3', 'D5', 'D1', 'D7', 'D6'];
const SPARSE0 = ['D4', 'D3', 'D1', 'D8', 'D2', 'D6'];
const DENSE_SCORES = [0.71, 0.68, 0.64, 0.62, 0.55, 0.41];
const SPARSE_SCORES = [11.8, 9.6, 8.9, 5.2, 3.4, 1.1];
const ROW = 52;

function RankList({ title, tone, items, scores, fmt, onMove }: { title: string; tone: string; items: string[]; scores: number[]; fmt: (n: number) => string; onMove: (i: number, d: -1 | 1) => void }) {
  const max = Math.max(...scores);
  return (
    <div className="fu-list" style={{ ['--tone' as string]: tone }}>
      <h3 className="col-title">{title}</h3>
      <div className="fu-stack" style={{ height: items.length * ROW }}>
        {Object.values(DOCS).map((d) => {
          const i = items.indexOf(d.id);
          if (i < 0) return null;
          return (
            <div key={d.id} className="fu-row" style={{ transform: `translateY(${i * ROW}px)` }}>
              <span className="fu-rank">#{i + 1}</span>
              <span className="fu-doc"><b>{d.id}</b> {d.title}</span>
              <span className="fu-score"><i style={{ width: `${(scores[i] / max) * 100}%` }} />{fmt(scores[i])}</span>
              <span className="fu-move">
                <button type="button" onClick={() => onMove(i, -1)} disabled={i === 0} aria-label={`Move ${d.id} up`}>▲</button>
                <button type="button" onClick={() => onMove(i, 1)} disabled={i === items.length - 1} aria-label={`Move ${d.id} down`}>▼</button>
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

type Method = 'rrf' | 'weighted';

interface Fused { id: string; dense?: number; sparse?: number; a: number; b: number; total: number }

function fuse(dense: string[], sparse: string[], method: Method, k: number, alpha: number): Fused[] {
  const ids = [...new Set([...dense, ...sparse])];
  const norm = (arr: number[], i: number) => { const mx = Math.max(...arr), mn = Math.min(...arr); return (arr[i] - mn) / (mx - mn || 1); };
  return ids.map((id) => {
    const di = dense.indexOf(id), si = sparse.indexOf(id);
    let a = 0, b = 0;
    if (method === 'rrf') {
      if (di >= 0) a = 1 / (k + di + 1);
      if (si >= 0) b = 1 / (k + si + 1);
    } else {
      if (di >= 0) a = alpha * norm(DENSE_SCORES, di);
      if (si >= 0) b = (1 - alpha) * norm(SPARSE_SCORES, si);
    }
    return { id, dense: di >= 0 ? di + 1 : undefined, sparse: si >= 0 ? si + 1 : undefined, a, b, total: a + b };
  }).sort((x, y) => y.total - x.total);
}

function FusionLab({ onFused }: { onFused: (ids: string[]) => void }) {
  const [dense, setDense] = useState(DENSE0);
  const [sparse, setSparse] = useState(SPARSE0);
  const [method, setMethod] = useState<Method>('rrf');
  const [k, setK] = useState(60);
  const [alpha, setAlpha] = useState(0.5);

  const fused = useMemo(() => fuse(dense, sparse, method, k, alpha), [dense, sparse, method, k, alpha]);
  const max = Math.max(...fused.map((f) => f.total));
  useEffect(() => onFused(fused.map((f) => f.id)), [fused, onFused]);

  const move = (set: React.Dispatch<React.SetStateAction<string[]>>) => (i: number, d: -1 | 1) =>
    set((arr) => { const a = [...arr]; [a[i], a[i + d]] = [a[i + d], a[i]]; return a; });

  return (
    <div className="fu-lab">
      <div className="fu-query"><span>Query</span>“{QUERY}”</div>
      <div className="fu-cols">
        <RankList title="Vector search (cosine)" tone="var(--dense)" items={dense} scores={DENSE_SCORES} fmt={(n) => n.toFixed(2)} onMove={move(setDense)} />
        <RankList title="BM25 (keyword score)" tone="var(--sparse)" items={sparse} scores={SPARSE_SCORES} fmt={(n) => n.toFixed(1)} onMove={move(setSparse)} />
        <div className="fu-list fused" style={{ ['--tone' as string]: 'var(--fuse)' }}>
          <h3 className="col-title">Fused result</h3>
          <div className="fu-stack" style={{ height: fused.length * ROW }}>
            {/* Render in a stable DOM order and move rows with transforms, so the re-ordering animates. */}
            {[...fused].sort((x, y) => x.id.localeCompare(y.id)).map((f) => {
              const i = fused.indexOf(f);
              const d = DOCS[f.id];
              return (
                <div key={f.id} className={`fu-row${d.relevant ? ' rel' : ''}`} style={{ transform: `translateY(${i * ROW}px)` }}>
                  <span className="fu-rank">#{i + 1}</span>
                  <span className="fu-doc"><b>{d.id}</b> {d.title}
                    <small>{f.dense ? <em className="d">V#{f.dense}</em> : <em className="x">V –</em>}{f.sparse ? <em className="s">B#{f.sparse}</em> : <em className="x">B –</em>}</small>
                  </span>
                  <span className="fu-split">
                    <i className="d" style={{ width: `${(f.a / max) * 100}%` }} />
                    <i className="s" style={{ width: `${(f.b / max) * 100}%` }} />
                    <b>{method === 'rrf' ? f.total.toFixed(4) : f.total.toFixed(2)}</b>
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      <div className="fu-controls">
        <div className="seg" role="radiogroup" aria-label="Fusion method">
          <button type="button" role="radio" aria-checked={method === 'rrf'} className={method === 'rrf' ? 'on' : ''} onClick={() => setMethod('rrf')}>Reciprocal Rank Fusion</button>
          <button type="button" role="radio" aria-checked={method === 'weighted'} className={method === 'weighted' ? 'on' : ''} onClick={() => setMethod('weighted')}>Weighted scores</button>
        </div>
        {method === 'rrf' ? (
          <label className="ln-slider"><span>k <b>{k}</b></span><input type="range" min={1} max={120} value={k} onChange={(e) => setK(+e.target.value)} /></label>
        ) : (
          <label className="ln-slider"><span>Weight on vectors α <b>{alpha.toFixed(2)}</b></span><input type="range" min={0} max={1} step={0.05} value={alpha} onChange={(e) => setAlpha(+e.target.value)} /></label>
        )}
        <button type="button" className="btn ghost" onClick={() => { setDense(DENSE0); setSparse(SPARSE0); setK(60); setAlpha(0.5); }}>Reset</button>
      </div>
      <div className="fu-formula">
        {method === 'rrf'
          ? <>RRF(d) = <span className="d">1 / (k + rank<sub>vector</sub>)</span> + <span className="s">1 / (k + rank<sub>BM25</sub>)</span> &nbsp;·&nbsp; a list that misses d adds 0</>
          : <>score(d) = <span className="d">α · minmax(cosine)</span> + <span className="s">(1 − α) · minmax(BM25)</span></>}
      </div>
      <p className="ix-note">
        Use ▲▼ to re-order either list and watch the fused ranking react. <b>D3</b> is first in neither list but high in both, so RRF puts it on top.
        <b> D4</b> is BM25's favourite only because it repeats "senator", "age" and "minimum"; it has no vector support, so fusion demotes it.
        Small <b>k</b> makes the top ranks dominate; large k flattens differences. Weighted fusion needs scores on one scale, which is why min-max
        normalisation is applied, and it is sensitive to outliers. RRF avoids the problem by ignoring scores entirely.
      </p>
    </div>
  );
}

/* ───────────── Re-ranking ───────────── */

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

function Rerank({ input }: { input: string[] }) {
  const shortlist = input.slice(0, 6);
  const [scores, setScores] = useState<Record<string, number>>({});
  const [phase, setPhase] = useState<'idle' | 'scoring' | 'sorted'>('idle');
  const [source, setSource] = useState<'demo' | 'model'>('demo');
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState('');
  const timers = useRef<number[]>([]);
  const key = shortlist.join();

  useEffect(() => { setScores({}); setPhase('idle'); }, [key]);
  useEffect(() => () => timers.current.forEach(clearTimeout), []);

  const reveal = (vals: Record<string, number>) => {
    timers.current.forEach(clearTimeout);
    setScores({});
    setPhase('scoring');
    shortlist.forEach((id, i) => timers.current.push(window.setTimeout(() => setScores((s) => ({ ...s, [id]: vals[id] })), 250 + i * 260)));
    timers.current.push(window.setTimeout(() => setPhase('sorted'), 250 + shortlist.length * 260 + 450));
  };

  const runDemo = () => { setSource('demo'); reveal(Object.fromEntries(shortlist.map((id) => [id, DOCS[id].ce]))); };
  const runModel = async () => {
    setLoading(true);
    setErr('');
    try {
      const logits = await ml.rerank(QUERY, shortlist.map((id) => DOCS[id].text), () => {});
      setSource('model');
      reveal(Object.fromEntries(shortlist.map((id, i) => [id, sigmoid(logits[i])])));
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const order = phase === 'sorted' ? [...shortlist].sort((a, b) => (scores[b] ?? 0) - (scores[a] ?? 0)) : shortlist;

  return (
    <div className="rr">
      <div className="rr-controls">
        <button type="button" className="btn primary" onClick={runDemo} disabled={phase === 'scoring'}>Re-rank the shortlist</button>
        <button type="button" className="btn ghost" onClick={() => void runModel()} disabled={loading || phase === 'scoring'}>{loading ? 'Loading cross-encoder (~23 MB)…' : 'Use the real cross-encoder'}</button>
        {phase !== 'idle' && <span className="rr-src">{source === 'model' ? 'Scores from ms-marco-MiniLM-L-6-v2 in your browser' : 'Illustrative scores'}</span>}
      </div>
      {err && <p className="em-err">{err}</p>}
      <div className="fu-stack rr-stack" style={{ height: shortlist.length * 64 }}>
        {shortlist.map((id, before) => {
          const d = DOCS[id];
          const after = order.indexOf(id);
          const s = scores[id];
          const delta = phase === 'sorted' ? before - after : 0;
          return (
            <div key={id} className={`rr-row${d.relevant ? ' rel' : ''}${s !== undefined ? ' scored' : ''}`} style={{ transform: `translateY(${after * 64}px)` }}>
              <span className="fu-rank">#{after + 1}</span>
              <span className="rr-doc"><b>{d.id} · {d.title}</b><span>{d.text}</span></span>
              <span className="rr-score">
                <span className="rr-meter"><i style={{ width: `${(s ?? 0) * 100}%` }} /></span>
                <b>{s === undefined ? '—' : s.toFixed(2)}</b>
              </span>
              <span className={`chip ${delta > 0 ? 'up' : delta < 0 ? 'down' : 'off'}`}>{delta > 0 ? `↑${delta}` : delta < 0 ? `↓${-delta}` : '·'}</span>
            </div>
          );
        })}
      </div>
      <p className="ix-note">Green rows actually answer the question. The cross-encoder reads the query and each passage <b>together</b>, so it notices that D4 is about wages and D2 is about terms, not age, and moves the real answers to the top.</p>
    </div>
  );
}

/* ───────────── Cost ───────────── */

const fmtTime = (ms: number) => ms < 1 ? `${(ms * 1000).toFixed(0)} µs` : ms < 1000 ? `${ms.toFixed(0)} ms` : ms < 60_000 ? `${(ms / 1000).toFixed(1)} s` : ms < 3_600_000 ? `${(ms / 60_000).toFixed(0)} min` : `${(ms / 3_600_000).toFixed(1)} h`;

function Cost() {
  const [exp, setExp] = useState(4); // 10^exp chunks
  const [k, setK] = useState(20);
  const n = Math.round(10 ** exp);
  // Measured in RAG Lens on a 4-core laptop: ~70 ms per query embedding, ~6.6 µs per chunk dot product (flat scan), ~140 ms per cross-encoder pair.
  const bi = 70 + n * 0.0066;
  const ceAll = n * 140;
  const ceTop = bi + k * 140;
  const max = Math.log10(ceAll);
  const w = (ms: number) => `${Math.max(2, (Math.log10(Math.max(ms, 1)) / max) * 100)}%`;
  return (
    <div className="cost">
      <div className="fu-controls">
        <label className="ln-slider"><span>Chunks in the index <b>{n.toLocaleString()}</b></span><input type="range" min={2} max={7} step={0.5} value={exp} onChange={(e) => setExp(+e.target.value)} /></label>
        <label className="ln-slider"><span>Shortlist size K <b>{k}</b></span><input type="range" min={5} max={100} step={5} value={k} onChange={(e) => setK(+e.target.value)} /></label>
      </div>
      <div className="cost-bars">
        <div><span>Bi-encoder retrieval</span><i className="d" style={{ width: w(bi) }} /><b>{fmtTime(bi)}</b></div>
        <div><span>Cross-encoder on every chunk</span><i className="bad" style={{ width: w(ceAll) }} /><b>{fmtTime(ceAll)}</b></div>
        <div><span>Retrieve, then re-rank top {k}</span><i className="r" style={{ width: w(ceTop) }} /><b>{fmtTime(ceTop)}</b></div>
      </div>
      <p className="ix-note">Timings measured in this app's browser runtime on a 4-core laptop (log scale). A GPU server is 10–100× faster, but the ratio holds: cross-encoding everything grows with the corpus, re-ranking a shortlist does not.</p>
    </div>
  );
}

export default function FusionPage() {
  useLessonTitle('Fusion & re-ranking');
  const [fused, setFused] = useState<string[]>([]);
  return (
    <div className="app ix ln">
      <Nav current="fusion" />
      <header className="ix-hero">
        <p className="eyebrow">Lesson 5 · Retrieval</p>
        <h1>Fusion & re-ranking: <em>two searches, one answer list</em></h1>
        <p className="lede">
          Hybrid search runs vector search and BM25 side by side, because each catches what the other misses. That leaves two
          ranked lists with scores on different scales. Fusion merges them; a re-ranker then reads the best few closely and fixes the order.
        </p>
      </header>

      <section className="ln-section first">
        <h2 className="ln-h">1 · Merge the lists</h2>
        <FusionLab onFused={setFused} />
      </section>

      <section className="ln-section">
        <h2 className="ln-h">2 · Re-rank the top of the merged list</h2>
        <p className="ln-sub">The fused top 6 from above go to a cross-encoder, which gives each (query, passage) pair one relevance score.</p>
        <Rerank input={fused} />
      </section>

      <section className="ln-section">
        <h2 className="ln-h">3 · Why not cross-encode everything?</h2>
        <Cost />
      </section>

      <LessonFooter current="fusion" />
    </div>
  );
}
