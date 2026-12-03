import { Fragment, useEffect, useMemo, useState } from 'react';
import { BM25 } from '../lib/bm25';
import { chunkText, STRATEGIES, type Range, type Strategy } from './chunkers';
import { LessonFooter, Nav, useLessonTitle } from './Nav';

const DEFAULT_TEXT = `Article I, Section 3

The Senate of the United States shall be composed of two Senators from each State, chosen by the Legislature thereof, for six Years; and each Senator shall have one Vote.

No Person shall be a Senator who shall not have attained to the Age of thirty Years, and been nine Years a Citizen of the United States, and who shall not, when elected, be an Inhabitant of that State for which he shall be chosen.

The Vice President of the United States shall be President of the Senate, but shall have no Vote, unless they be equally divided.

Article II, Section 1

The executive Power shall be vested in a President of the United States of America. He shall hold his Office during the Term of four Years, and, together with the Vice President, chosen for the same Term, be elected as follows.

No Person except a natural born Citizen shall be eligible to the Office of President. Neither shall any Person be eligible to that Office who shall not have attained to the Age of thirty five Years, and been fourteen Years a Resident within the United States.

The President shall, at stated Times, receive for his Services, a Compensation, which shall neither be increased nor diminished during the Period for which he shall have been elected.

Article III, Section 1

The judicial Power of the United States shall be vested in one supreme Court, and in such inferior Courts as the Congress may from time to time ordain and establish. The Judges shall hold their Offices during good Behaviour.

Treason against the United States shall consist only in levying War against them, or in adhering to their Enemies, giving them Aid and Comfort. No Person shall be convicted of Treason unless on the Testimony of two Witnesses to the same overt Act, or on Confession in open Court.`;

const DEFAULT_QUERY = 'What age must the President be?';
const HUES = [205, 32, 265, 160, 335, 190, 50, 290];
const hue = (i: number) => HUES[i % HUES.length];

/** Paint every character range: colour = chunk, stripes = overlap covered by two chunks. */
function Painted({ text, ranges, focus, onFocus }: { text: string; ranges: Range[]; focus: number | null; onFocus: (i: number | null) => void }) {
  const cuts = new Set<number>([0, text.length]);
  ranges.forEach((r) => { cuts.add(r.start); cuts.add(r.end); });
  const pts = [...cuts].sort((a, b) => a - b);
  const segs: { s: number; e: number; owners: number[] }[] = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const s = pts[i], e = pts[i + 1];
    const owners = ranges.flatMap((r, j) => (r.start <= s && r.end >= e ? [j] : []));
    segs.push({ s, e, owners });
  }
  return (
    <div className="ck-text" onMouseLeave={() => onFocus(null)}>
      {segs.map(({ s, e, owners }, i) => {
        const piece = text.slice(s, e);
        if (!owners.length) return <Fragment key={i}>{piece}</Fragment>;
        const last = owners[owners.length - 1];
        const isOverlap = owners.length > 1;
        const dim = focus !== null && !owners.includes(focus);
        const starts = ranges[last].start === s ? last : -1;
        return (
          <span
            key={i}
            className={`ck-seg${isOverlap ? ' ov' : ''}${dim ? ' dim' : ''}${focus !== null && owners.includes(focus) ? ' hot' : ''}`}
            style={{ ['--h' as string]: hue(last), ['--h2' as string]: hue(owners[0]) }}
            onMouseEnter={() => onFocus(last)}
          >
            {starts >= 0 && <b className="ck-tag">{starts + 1}</b>}
            {piece}
          </span>
        );
      })}
    </div>
  );
}

function Histogram({ ranges, size }: { ranges: Range[]; size: number }) {
  const max = Math.max(size, ...ranges.map((r) => r.words));
  return (
    <div className="ck-hist" aria-label="Chunk sizes">
      {ranges.map((r, i) => (
        <i key={i} title={`Chunk ${i + 1}: ${r.words} words`} style={{ height: `${(r.words / max) * 100}%`, ['--h' as string]: hue(i) }} />
      ))}
      <span className="ck-target" style={{ bottom: `${(size / max) * 100}%` }}>target {size}</span>
    </div>
  );
}

export default function ChunkingPage() {
  useLessonTitle('Chunking');
  const [text, setText] = useState(DEFAULT_TEXT);
  const [strategy, setStrategy] = useState<Strategy>('sentences');
  const [size, setSize] = useState(60);
  const [overlap, setOverlap] = useState(12);
  const [focus, setFocus] = useState<number | null>(null);
  const [query, setQuery] = useState(DEFAULT_QUERY);
  const [editing, setEditing] = useState(false);

  useEffect(() => { if (overlap >= size) setOverlap(Math.floor(size / 2)); }, [size, overlap]);

  const ranges = useMemo(() => chunkText(text, strategy, size, overlap), [text, strategy, size, overlap]);
  const info = STRATEGIES.find((s) => s.id === strategy)!;
  const words = ranges.map((r) => r.words);
  const avg = words.length ? Math.round(words.reduce((a, b) => a + b, 0) / words.length) : 0;
  const totalWords = (text.match(/\S+/g) ?? []).length;
  const stored = words.reduce((a, b) => a + b, 0);
  const cutMid = ranges.filter((r, i) => i < ranges.length - 1 && /[A-Za-z0-9]/.test(text[r.end] ?? '') && /[A-Za-z0-9]/.test(text[r.end - 1] ?? '')).length;

  const hits = useMemo(() => {
    if (!ranges.length || !query.trim()) return [];
    const bm = new BM25(ranges.map((r) => text.slice(r.start, r.end)));
    return bm.search(query, 3);
  }, [ranges, text, query]);

  return (
    <div className="app ix ln">
      <Nav current="chunking" />
      <header className="ix-hero">
        <p className="eyebrow">Lesson 1 · Ingestion</p>
        <h1>Chunking: cutting documents into <em>findable pieces</em></h1>
        <p className="lede">
          A search returns chunks, not documents. Too big, and one vector has to describe five topics at once. Too small, and a chunk loses
          the context that makes it make sense. Change the strategy, size and overlap below and watch the boundaries move.
        </p>
      </header>

      <section className="ck-lab">
        <div className="ck-strategies" role="radiogroup" aria-label="Chunking strategy">
          {STRATEGIES.map((s) => (
            <button key={s.id} type="button" role="radio" aria-checked={s.id === strategy} className={`ix-spot${s.id === strategy ? ' on' : ''}`} onClick={() => setStrategy(s.id)}>
              <b>{s.name}</b><small>{s.short}</small>
            </button>
          ))}
        </div>

        <div className="ck-grid">
          <div className="ck-main">
            <div className="ck-toolbar">
              <label className="ln-slider">
                <span>Chunk size <b>{size} words</b></span>
                <input type="range" min={15} max={200} step={5} value={size} onChange={(e) => setSize(+e.target.value)} />
              </label>
              <label className={`ln-slider${strategy === 'semantic' ? ' off' : ''}`}>
                <span>Overlap <b>{strategy === 'semantic' ? 'n/a' : `${overlap} words`}</b></span>
                <input type="range" min={0} max={Math.max(0, Math.floor(size * 0.6))} step={1} value={overlap} disabled={strategy === 'semantic'} onChange={(e) => setOverlap(+e.target.value)} />
              </label>
              <button type="button" className="btn ghost" onClick={() => setEditing((v) => !v)}>{editing ? 'Show chunks' : 'Edit text'}</button>
            </div>
            {editing ? (
              <textarea className="ln-textarea" value={text} onChange={(e) => setText(e.target.value)} rows={18} aria-label="Text to chunk" />
            ) : (
              <Painted text={text} ranges={ranges} focus={focus} onFocus={setFocus} />
            )}
            <p className="ck-legend"><span className="sw" /> each colour is one chunk · <span className="sw ov" /> striped text is overlap, stored in two chunks · hover to isolate a chunk</p>
          </div>

          <aside className="ck-side">
            <div className="ln-panel">
              <h3 className="col-title" style={{ ['--tone' as string]: '#5fd8e8' }}>{info.name}</h3>
              <p className="ck-how">{info.how}</p>
              <p className="ck-pro"><b>+</b>{info.good}</p>
              <p className="ck-con"><b>−</b>{info.bad}</p>
            </div>
            <div className="ln-panel">
              <div className="ln-stats">
                <div><b>{ranges.length}</b><span>chunks</span></div>
                <div><b>{avg}</b><span>avg words</span></div>
                <div><b>{totalWords ? Math.round(((stored - totalWords) / totalWords) * 100) : 0}%</b><span>stored twice</span></div>
                <div className={cutMid ? 'warn' : ''}><b>{cutMid}</b><span>cut mid-word</span></div>
              </div>
              <Histogram ranges={ranges} size={size} />
            </div>
            <div className="ln-panel">
              <h3 className="col-title" style={{ ['--tone' as string]: 'var(--sparse)' }}>Which chunk would a search return?</h3>
              <input type="text" className="ln-input" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search query" />
              <ol className="ck-hits">
                {hits.map((h) => {
                  const r = ranges[h.id];
                  return (
                    <li key={h.id} onMouseEnter={() => setFocus(h.id)} onMouseLeave={() => setFocus(null)} style={{ ['--h' as string]: hue(h.id) }}>
                      <span className="ck-hit-head"><b>Chunk {h.id + 1}</b><small>BM25 {h.score.toFixed(2)} · {r.words} words</small></span>
                      <span className="ck-hit-text">{text.slice(r.start, r.end).slice(0, 180)}{r.end - r.start > 180 ? '…' : ''}</span>
                    </li>
                  );
                })}
                {!hits.length && <li className="ck-none">No chunk contains these words.</li>}
              </ol>
              {hits.length > 0 && query === DEFAULT_QUERY && (() => {
                const top = text.slice(ranges[hits[0].id].start, ranges[hits[0].id].end);
                const ok = /thirty five/i.test(top) && /President/.test(top);
                return <p className={`ck-verdict ${ok ? 'ok' : 'bad'}`}>{ok
                  ? `✓ The top chunk holds the answer (“thirty five Years”)${ranges[hits[0].id].words > 120 ? ', but it is long and drags in unrelated rules.' : '.'}`
                  : '✗ The top chunk does not contain the age. The answer was split across a boundary or outranked by a chunk that just repeats “President”.'}</p>;
              })()}
              <p className="ck-tip">Try size 20 and then 200, or switch strategy, and watch whether the answer survives in one piece.</p>
            </div>
          </aside>
        </div>
      </section>

      <section className="ln-section">
        <h2 className="ln-h">Choosing a size</h2>
        <div className="ln-cards3">
          <div className="ln-card"><b>Small · 50–150 tokens</b><p>Precise matches and cheap prompts. Risk: the chunk lacks context ("He shall hold his Office…" — who?). Pairs well with parent-child retrieval.</p></div>
          <div className="ln-card"><b>Medium · 200–500 tokens</b><p>The usual default. Long enough to answer on its own, short enough for one topic. Most embedding models are tuned for this range.</p></div>
          <div className="ln-card"><b>Large · 800+ tokens</b><p>Good for summaries and long reasoning. Risk: the vector averages several topics, so it matches nothing strongly. Embedding models also truncate past their limit (MiniLM: 256 word pieces).</p></div>
        </div>
        <p className="ix-note">
          <b>Overlap</b> of 10–20% stops an answer being split across a boundary, at the cost of storing and embedding that text twice.
          <b> Metadata</b> matters as much as the cut: keep the page, section title and source with each chunk so the answer can cite it,
          and consider prepending the section heading to the chunk text before embedding.
        </p>
      </section>

      <LessonFooter current="chunking" />
    </div>
  );
}
