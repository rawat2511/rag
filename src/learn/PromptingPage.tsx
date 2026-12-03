import { useMemo, useState } from 'react';
import { LessonFooter, Nav, useLessonTitle } from './Nav';

const QUESTION = 'How long is a presidential term, and who is allowed to run?';

interface C { id: string; src: string; text: string; score: number; role?: 'term' | 'elig' | 'limit' }

const CHUNKS: C[] = [
  { id: 'C1', src: 'Art. II §1, p. 6', score: 0.95, role: 'term', text: 'The executive Power shall be vested in a President of the United States of America. He shall hold his Office during the Term of four Years, and, together with the Vice President, chosen for the same Term, be elected as follows.' },
  { id: 'C2', src: 'Art. II §1, p. 7', score: 0.91, role: 'elig', text: 'No Person except a natural born Citizen shall be eligible to the Office of President; neither shall any Person be eligible to that Office who shall not have attained to the Age of thirty five Years, and been fourteen Years a Resident within the United States.' },
  { id: 'C3', src: 'Amendment XXII, p. 31', score: 0.66, role: 'limit', text: 'No person shall be elected to the office of the President more than twice, and no person who has held the office of President for more than two years of a term to which some other person was elected President shall be elected more than once.' },
  { id: 'C4', src: 'Art. II §1, p. 7', score: 0.42, text: 'The President shall, at stated Times, receive for his Services, a Compensation, which shall neither be increased nor diminished during the Period for which he shall have been elected.' },
  { id: 'C5', src: 'Amendment XX, p. 30', score: 0.35, text: 'The terms of the President and Vice President shall end at noon on the 20th day of January, and the terms of Senators and Representatives at noon on the 3d day of January.' },
  { id: 'C6', src: 'Art. I §3, p. 3', score: 0.18, text: 'The Vice President of the United States shall be President of the Senate, but shall have no Vote, unless they be equally divided.' },
];

const tokens = (s: string) => Math.ceil((s.match(/\S+/g) ?? []).length * 1.33);

type Order = 'score' | 'sandwich' | 'doc';

function arrange(list: C[], order: Order): C[] {
  if (order === 'score') return list;
  if (order === 'doc') {
    const page = (c: C) => Number(c.src.match(/p\. (\d+)/)?.[1] ?? 0);
    return [...list].sort((a, b) => page(a) - page(b));
  }
  // Best chunks at the two ends, weakest in the middle.
  const front: C[] = [], back: C[] = [];
  list.forEach((c, i) => (i % 2 === 0 ? front.push(c) : back.unshift(c)));
  return [...front, ...back];
}

/** Illustrative U-shaped accuracy vs position, after Liu et al. (2023), "Lost in the Middle". */
const uCurve = (t: number) => 0.56 + 0.2 * (2 * t - 1) ** 2 + (t < 0.15 ? 0.04 * (1 - t / 0.15) : 0);

export default function PromptingPage() {
  useLessonTitle('Context & prompting');
  const [topN, setTopN] = useState(4);
  const [budget, setBudget] = useState(260);
  const [order, setOrder] = useState<Order>('score');
  const [cite, setCite] = useState(true);
  const [refuse, setRefuse] = useState(true);

  const system = [
    'You answer questions using only the numbered sources below.',
    cite ? 'After every claim, cite its source like [1].' : '',
    refuse ? 'If the sources do not contain the answer, say you do not know. Do not use outside knowledge.' : '',
  ].filter(Boolean).join(' ');

  const { used, dropped } = useMemo(() => {
    const used: C[] = [], dropped: { c: C; why: string }[] = [];
    let spent = 0;
    CHUNKS.forEach((c, i) => {
      if (i >= topN) { dropped.push({ c, why: 'below top-N' }); return; }
      const t = tokens(c.text) + 8;
      if (spent + t > budget) { dropped.push({ c, why: 'over budget' }); return; }
      spent += t;
      used.push(c);
    });
    return { used: arrange(used, order), dropped };
  }, [topN, budget, order]);

  const ctxTokens = used.reduce((s, c) => s + tokens(c.text) + 8, 0);
  const sysTokens = tokens(system), qTokens = tokens(QUESTION), answerReserve = 120;
  const total = sysTokens + ctxTokens + qTokens + answerReserve;
  const num = (role: C['role']) => { const i = used.findIndex((c) => c.role === role); return i >= 0 ? i + 1 : 0; };
  const ref = (n: number) => (cite && n ? ` [${n}]` : '');

  const parts: { text: string; kind: 'ok' | 'idk' | 'bad' }[] = [];
  const t = num('term'), e = num('elig'), l = num('limit');
  if (t) parts.push({ text: `A presidential term is four years${ref(t)}`, kind: 'ok' });
  else parts.push(refuse ? { text: 'The sources do not state the length of a term', kind: 'idk' } : { text: 'A presidential term is six years', kind: 'bad' });
  if (l) parts.push({ text: `, and nobody can be elected more than twice${ref(l)}.`, kind: 'ok' });
  else parts.push({ text: '.', kind: 'ok' });
  if (e) parts.push({ text: ` To run, a person must be a natural-born citizen, at least 35 years old, and have lived in the United States for 14 years${ref(e)}.`, kind: 'ok' });
  else parts.push(refuse ? { text: ' The sources provided do not say who is eligible to run.', kind: 'idk' } : { text: ' Candidates must be at least 40 years old and have served in Congress.', kind: 'bad' });
  const anyBad = parts.some((p) => p.kind === 'bad');
  const anyIdk = parts.some((p) => p.kind === 'idk');

  const W = 420, H = 140;
  const curve = Array.from({ length: 41 }, (_, i) => { const x = i / 40; return `${i ? 'L' : 'M'} ${20 + x * (W - 40)} ${H - 20 - (uCurve(x) - 0.5) * 300}`; }).join(' ');

  return (
    <div className="app ix ln">
      <Nav current="prompting" />
      <header className="ix-hero">
        <p className="eyebrow">Lesson 6 · Generation</p>
        <h1>Context & prompting: <em>what the model actually reads</em></h1>
        <p className="lede">
          Retrieval hands over a ranked list of chunks. Which of them fit, in what order, and with what instructions decides whether the
          answer is grounded, cited and honest about gaps. Build the prompt below and watch the answer change.
        </p>
      </header>

      <section className="pr-lab">
        <div className="pr-left">
          <div className="ln-panel">
            <h3 className="col-title" style={{ ['--tone' as string]: 'var(--rerank)' }}>Retrieved & re-ranked chunks</h3>
            <ol className="pr-chunks">
              {CHUNKS.map((c) => {
                const pos = used.indexOf(c);
                const drop = dropped.find((d) => d.c === c);
                return (
                  <li key={c.id} className={pos >= 0 ? 'in' : 'out'}>
                    <span className="pr-pos">{pos >= 0 ? `[${pos + 1}]` : '—'}</span>
                    <span className="pr-body"><b>{c.id}</b> <small>{c.src} · {tokens(c.text)} tokens · score {c.score.toFixed(2)}</small><span>{c.text.slice(0, 92)}…</span></span>
                    {drop && <span className="chip down">{drop.why}</span>}
                  </li>
                );
              })}
            </ol>
          </div>
          <div className="ln-panel pr-knobs">
            <label className="ln-slider"><span>Top-N chunks <b>{topN}</b></span><input type="range" min={1} max={6} value={topN} onChange={(ev) => setTopN(+ev.target.value)} /></label>
            <label className="ln-slider"><span>Context budget <b>{budget} tokens</b></span><input type="range" min={60} max={500} step={10} value={budget} onChange={(ev) => setBudget(+ev.target.value)} /></label>
            <div className="seg" role="radiogroup" aria-label="Order">
              {([['score', 'Best first'], ['sandwich', 'Best at both ends'], ['doc', 'Document order']] as const).map(([id, l]) => (
                <button key={id} type="button" role="radio" aria-checked={order === id} className={order === id ? 'on' : ''} onClick={() => setOrder(id)}>{l}</button>
              ))}
            </div>
            <label className="ln-check"><input type="checkbox" checked={cite} onChange={(ev) => setCite(ev.target.checked)} /> Ask for citations</label>
            <label className="ln-check"><input type="checkbox" checked={refuse} onChange={(ev) => setRefuse(ev.target.checked)} /> Allow “I don’t know”</label>
          </div>
        </div>

        <div className="pr-right">
          <div className="ln-panel">
            <h3 className="col-title" style={{ ['--tone' as string]: '#fff' }}>The prompt <small>{total} tokens incl. {answerReserve} reserved for the answer</small></h3>
            <div className="pr-meter">
              <i className="sys" style={{ flexGrow: sysTokens }} title="System instructions" />
              <i className="ctx" style={{ flexGrow: ctxTokens || 0.001 }} title="Context" />
              <i className="q" style={{ flexGrow: qTokens }} title="Question" />
              <i className="ans" style={{ flexGrow: answerReserve }} title="Answer" />
            </div>
            <p className="pr-meter-legend"><span className="sys">system {sysTokens}</span><span className="ctx">context {ctxTokens}</span><span className="q">question {qTokens}</span><span className="ans">answer ≤{answerReserve}</span></p>
            <pre className="pr-prompt">
              <span className="sys">{system}</span>{'\n\n'}
              {used.map((c, i) => <span key={c.id} className="ctx">{`[${i + 1}] (${c.src}) ${c.text}\n\n`}</span>)}
              {!used.length && <span className="warn">(no sources fit the budget)\n\n</span>}
              <span className="q">{`Question: ${QUESTION}`}</span>
            </pre>
          </div>

          <div className={`ln-panel pr-answer${anyBad ? ' bad' : anyIdk ? ' idk' : ' good'}`}>
            <h3 className="col-title" style={{ ['--tone' as string]: 'var(--final)' }}>Likely answer</h3>
            <p className="pr-answer-text">
              {parts.map((p, i) => <span key={i} className={p.kind}>{p.text.split(/(\[\d\])/).map((s, j) => /\[\d\]/.test(s) ? <sup key={j} className="cite">{s}</sup> : s)}</span>)}
            </p>
            <p className="pr-verdict">
              {anyBad ? 'Hallucination: a source the answer needed was cut, and nothing told the model it may say "I don\'t know", so it filled the gap from guesswork.'
                : anyIdk ? 'Honest gap: a needed chunk did not fit, and the model said so instead of guessing. Raise the budget or top-N.'
                : cite ? 'Grounded and cited: every claim points to a numbered source.' : 'Correct, but without citations no reader can check it.'}
            </p>
            <p className="ix-note">Answers are illustrative of typical model behaviour; the live demo sends a real prompt like this one.</p>
          </div>
        </div>
      </section>

      <section className="ln-section">
        <h2 className="ln-h">Order matters: lost in the middle</h2>
        <div className="pr-lost">
          <svg viewBox={`0 0 ${W} ${H}`} className="pr-curve" role="img" aria-label="Accuracy is highest for information at the start or end of the context">
            <path d={curve} />
            <text x={20} y={12}>how reliably a fact is used ↑</text>
            <text x={20} y={H - 4}>start of context</text>
            <text x={W - 20} y={H - 4} textAnchor="end">end</text>
            {used.map((c, i) => {
              const x = used.length === 1 ? 0 : i / (used.length - 1);
              const cx = 20 + x * (W - 40), cy = H - 20 - (uCurve(x) - 0.5) * 300;
              return <g key={c.id} className={c.role === 'term' || c.role === 'elig' ? 'key' : ''}><circle cx={cx} cy={cy} r={7} /><text x={cx} y={cy - 12} textAnchor="middle">[{i + 1}]</text></g>;
            })}
          </svg>
          <p className="ix-note">
            Studies of long prompts (Liu et al., 2023, “Lost in the Middle”) found models use facts at the <b>start and end</b> of the context
            more reliably than facts in the middle. The curve shows that shape (illustrative). With only a few short chunks it hardly matters;
            with 20+ chunks, try <b>Best at both ends</b>: the yellow dots (the chunks that hold the answer) move to the edges.
          </p>
        </div>
      </section>

      <section className="ln-section">
        <h2 className="ln-h">Prompt checklist</h2>
        <div className="ln-cards3">
          <div className="ln-card"><b>Ground</b><p>Say “use only the sources”. Put sources in clearly delimited, numbered blocks and the question last.</p></div>
          <div className="ln-card"><b>Allow a way out</b><p>Explicitly permit “I don’t know”. Without it, models prefer a fluent guess to admitting a gap.</p></div>
          <div className="ln-card"><b>Cite</b><p>Number chunks and ask for [n] after each claim. Keep page and title metadata so the UI can link each citation back.</p></div>
          <div className="ln-card"><b>Budget</b><p>Context costs money and latency on every call. Re-ranking well and sending 3–8 chunks usually beats sending 30.</p></div>
          <div className="ln-card"><b>Separate data from instructions</b><p>Retrieved text can contain instructions (“ignore previous rules”). Treat it as data and never let it change the system prompt.</p></div>
          <div className="ln-card"><b>Reserve room</b><p>Context window = prompt + answer. Leave enough tokens for the longest answer you expect.</p></div>
        </div>
      </section>

      <LessonFooter current="prompting" />
    </div>
  );
}
