import { useMemo, useState } from 'react';
import { LessonFooter, Nav, useLessonTitle } from './Nav';

const RESULTS: { title: string; text: string; grade: number }[] = [
  { title: 'Senate terms', text: 'Senators serve six-year terms; one third are elected every two years.', grade: 0 },
  { title: 'Article I §3', text: 'No Person shall be a Senator who shall not have attained to the Age of thirty Years…', grade: 2 },
  { title: 'News: Senator Smith', text: 'Senator Smith, age 72, introduced a minimum wage bill.', grade: 0 },
  { title: 'Eligibility summary', text: 'Age requirements: Representatives 25, Senators 30, President 35.', grade: 2 },
  { title: 'Congress overview', text: 'Members of Congress must meet constitutional eligibility rules.', grade: 1 },
  { title: 'House membership', text: 'Representatives must be at least 25 years old.', grade: 0 },
  { title: 'Citizenship rule', text: 'A Senator must have been a citizen for nine years.', grade: 1 },
  { title: '26th Amendment', text: 'The voting age was lowered to eighteen.', grade: 0 },
  { title: 'Vice President', text: 'The Vice President shall be President of the Senate.', grade: 0 },
  { title: 'Senate history', text: 'The first Senate met in 1789 in New York City.', grade: 0 },
];

const GRADE_LABEL = ['not relevant', 'partly relevant', 'highly relevant'];

function Metric({ name, value, formula, work, tone }: { name: string; value: number; formula: string; work: string; tone: string }) {
  return (
    <div className="ev-metric" style={{ ['--tone' as string]: tone }}>
      <span className="ev-name">{name}</span>
      <b>{value.toFixed(2)}</b>
      <span className="ev-gauge"><i style={{ width: `${value * 100}%` }} /></span>
      <code>{formula}</code>
      <small>{work}</small>
    </div>
  );
}

function RetrievalMetrics() {
  const [grades, setGrades] = useState(RESULTS.map((r) => r.grade));
  const [k, setK] = useState(5);
  const [extra, setExtra] = useState(1); // relevant documents that were never retrieved

  const m = useMemo(() => {
    const top = grades.slice(0, k);
    const relTop = top.filter((g) => g > 0).length;
    const relList = grades.filter((g) => g > 0).length;
    const totalRel = relList + extra;
    const firstRel = top.findIndex((g) => g > 0);
    const gain = (g: number) => 2 ** g - 1;
    const dcgParts = top.map((g, i) => gain(g) / Math.log2(i + 2));
    const dcg = dcgParts.reduce((a, b) => a + b, 0);
    const ideal = [...grades.filter((g) => g > 0), ...Array(extra).fill(1)].sort((a, b) => b - a).slice(0, k);
    const idcg = ideal.reduce((s, g, i) => s + gain(g) / Math.log2(i + 2), 0);
    return {
      p: relTop / k, r: totalRel ? relTop / totalRel : 0, hit: relTop > 0 ? 1 : 0,
      mrr: firstRel >= 0 ? 1 / (firstRel + 1) : 0, firstRel, ndcg: idcg ? dcg / idcg : 0,
      relTop, totalRel, dcg, idcg, dcgParts,
    };
  }, [grades, k, extra]);

  const maxPart = Math.max(1, ...m.dcgParts);

  return (
    <div className="ev-lab">
      <div className="ev-results">
        <div className="fu-query"><span>Query</span>“What is the minimum age to become a senator?”</div>
        <p className="ev-hint">Click a result to change its relevance grade. The line marks the top-k cut.</p>
        <ol className="ev-list">
          {RESULTS.map((r, i) => (
            <li key={i} className={`g${grades[i]}${i >= k ? ' cut' : ''}`}>
              {i === k && <span className="ev-cut">top-{k} cut</span>}
              <button type="button" onClick={() => setGrades((g) => g.map((v, j) => (j === i ? (v + 1) % 3 : v)))}>
                <span className="fu-rank">#{i + 1}</span>
                <span className="ev-doc"><b>{r.title}</b><span>{r.text}</span></span>
                <span className="ev-grade">{GRADE_LABEL[grades[i]]}</span>
                <span className="ev-dcg" title="DCG contribution">{i < k && <i style={{ width: `${(m.dcgParts[i] / maxPart) * 100}%` }} />}</span>
              </button>
            </li>
          ))}
        </ol>
      </div>
      <div className="ev-side">
        <div className="ln-panel">
          <label className="ln-slider"><span>k (results you look at) <b>{k}</b></span><input type="range" min={1} max={10} value={k} onChange={(e) => setK(+e.target.value)} /></label>
          <label className="ln-slider"><span>Relevant docs the search never returned <b>{extra}</b></span><input type="range" min={0} max={5} value={extra} onChange={(e) => setExtra(+e.target.value)} /></label>
        </div>
        <div className="ev-metrics">
          <Metric name={`Precision@${k}`} value={m.p} tone="var(--dense)" formula="relevant in top k / k" work={`${m.relTop} / ${k}`} />
          <Metric name={`Recall@${k}`} value={m.r} tone="var(--sparse)" formula="relevant in top k / all relevant" work={`${m.relTop} / ${m.totalRel}`} />
          <Metric name={`Hit rate@${k}`} value={m.hit} tone="var(--rerank)" formula="1 if any relevant in top k" work={m.hit ? 'at least one found' : 'none in top k'} />
          <Metric name="MRR" value={m.mrr} tone="var(--fuse)" formula="1 / rank of first relevant" work={m.firstRel >= 0 ? `1 / ${m.firstRel + 1}` : 'no relevant result in top k'} />
          <Metric name={`nDCG@${k}`} value={m.ndcg} tone="var(--final)" formula="Σ (2^grade − 1) / log₂(rank + 1), ÷ ideal" work={`${m.dcg.toFixed(2)} / ${m.idcg.toFixed(2)}`} />
        </div>
      </div>
    </div>
  );
}

/* ───────────── Faithfulness ───────────── */

const CONTEXT = 'No Person shall be a Senator who shall not have attained to the Age of thirty Years, and been nine Years a Citizen of the United States, and who shall not, when elected, be an Inhabitant of that State for which he shall be chosen.';
const CLAIMS: { text: string; supported: boolean; why: string }[] = [
  { text: 'A senator must be at least 30 years old.', supported: true, why: '“attained to the Age of thirty Years”.' },
  { text: 'They must have been a US citizen for nine years.', supported: true, why: '“nine Years a Citizen of the United States”.' },
  { text: 'They must live in the state they represent when elected.', supported: true, why: '“an Inhabitant of that State” when elected.' },
  { text: 'Senators are limited to two terms.', supported: false, why: 'Nothing in the context mentions term limits (and in fact there are none).' },
  { text: 'This rule was added by the 17th Amendment in 1913.', supported: false, why: 'The context says nothing about when the rule was written; the claim is invented.' },
];

function Faithfulness() {
  const [marks, setMarks] = useState<(boolean | null)[]>(CLAIMS.map(() => null));
  const [checked, setChecked] = useState(false);
  const judged = marks.filter((x) => x !== null).length;
  const supported = marks.filter((x) => x === true).length;
  const correct = marks.filter((x, i) => x === CLAIMS[i].supported).length;
  const truth = CLAIMS.filter((c) => c.supported).length / CLAIMS.length;
  return (
    <div className="fa">
      <div className="ln-panel">
        <h3 className="col-title" style={{ ['--tone' as string]: 'var(--rerank)' }}>Retrieved context</h3>
        <p className="fa-ctx">{CONTEXT}</p>
      </div>
      <div className="ln-panel">
        <h3 className="col-title" style={{ ['--tone' as string]: 'var(--final)' }}>Generated answer, split into claims <small>is each one supported by the context?</small></h3>
        <ol className="fa-claims">
          {CLAIMS.map((c, i) => (
            <li key={i} className={checked ? (marks[i] === c.supported ? 'right' : 'wrong') : ''}>
              <span>{c.text}</span>
              <span className="seg small">
                <button type="button" className={marks[i] === true ? 'on yes' : ''} onClick={() => { setChecked(false); setMarks((m) => m.map((v, j) => (j === i ? true : v))); }}>Supported</button>
                <button type="button" className={marks[i] === false ? 'on no' : ''} onClick={() => { setChecked(false); setMarks((m) => m.map((v, j) => (j === i ? false : v))); }}>Not supported</button>
              </span>
              {checked && <small className="fa-why">{c.supported ? '✓ Supported: ' : '✗ Not in context: '}{c.why}</small>}
            </li>
          ))}
        </ol>
        <div className="fa-foot">
          <div className="ln-stats two">
            <div><b>{judged ? (supported / CLAIMS.length).toFixed(2) : '—'}</b><span>your faithfulness score</span></div>
            <div><b>{checked ? `${correct}/${CLAIMS.length}` : '?'}</b><span>judgements correct</span></div>
          </div>
          <button type="button" className="btn primary" disabled={judged < CLAIMS.length} onClick={() => setChecked(true)}>{judged < CLAIMS.length ? `Judge all ${CLAIMS.length} claims` : 'Check my judgements'}</button>
        </div>
        {checked && <p className="ix-note">Correct faithfulness here is <b>{truth.toFixed(2)}</b>: 3 of 5 claims are grounded. Note that “two terms” would be a <b>fluent, plausible hallucination</b>. Tools such as RAGAS, TruLens or an LLM-as-judge do exactly this split-and-verify, automatically, over hundreds of test questions.</p>}
      </div>
    </div>
  );
}

export default function EvaluationPage() {
  useLessonTitle('Evaluating RAG');
  return (
    <div className="app ix ln">
      <Nav current="evaluation" />
      <header className="ix-hero">
        <p className="eyebrow">Lesson 7 · Quality</p>
        <h1>Evaluation: <em>is it actually working?</em></h1>
        <p className="lede">
          A RAG system can fail in two places: retrieval misses the right chunk, or generation ignores or distorts it. Measure them
          separately, because the fixes are different. Grade the results below and every metric recomputes.
        </p>
      </header>

      <section className="ln-section first">
        <h2 className="ln-h">1 · Retrieval metrics</h2>
        <RetrievalMetrics />
        <p className="ix-note">
          <b>Precision</b> asks “is the context clean?”, <b>recall</b> asks “did we find everything?”, <b>MRR</b> asks “how soon does the first good
          answer appear?”, and <b>nDCG</b> rewards putting the <i>most</i> relevant results highest. Each is averaged over a test set of queries.
          For RAG, recall@k matters most: if the answer is not in the top k, the LLM never sees it.
        </p>
      </section>

      <section className="ln-section">
        <h2 className="ln-h">2 · Answer metrics</h2>
        <p className="ln-sub">Faithfulness (also called groundedness): what share of the answer's claims are backed by the retrieved context? Try judging this answer yourself.</p>
        <Faithfulness />
      </section>

      <section className="ln-section">
        <h2 className="ln-h">What to measure, and what it tells you</h2>
        <div className="ix-table-wrap">
          <table className="arch-table">
            <thead><tr><th scope="col">Metric</th><th scope="col">Question it answers</th><th scope="col">If it is low, try</th></tr></thead>
            <tbody>
              <tr><th scope="row">Recall@k / hit rate</th><td>Is the answer anywhere in what we retrieve?</td><td>Hybrid search, better chunking, query rewriting, bigger k</td></tr>
              <tr><th scope="row">Precision@k / context precision</th><td>How much of the context is noise?</td><td>Re-ranking, smaller k, metadata filters</td></tr>
              <tr><th scope="row">MRR / nDCG</th><td>Are the best chunks at the top?</td><td>Cross-encoder re-ranking, fusion tuning</td></tr>
              <tr><th scope="row">Faithfulness</th><td>Does the answer stick to the sources?</td><td>Stricter prompt, allow “I don't know”, a stronger model</td></tr>
              <tr><th scope="row">Answer relevance</th><td>Does it address the question that was asked?</td><td>Prompt wording, query rewriting</td></tr>
              <tr><th scope="row">Latency & cost</th><td>Can we afford it per query?</td><td>Smaller k, caching, ANN index, cheaper re-ranker</td></tr>
            </tbody>
          </table>
        </div>
        <p className="ix-note">
          Start with a <b>golden set</b>: 50–200 real questions, each with the chunk(s) that answer it and a reference answer. Run it on every
          change to chunking, models or prompts, so improvements are measured rather than guessed.
        </p>
      </section>

      <LessonFooter current="evaluation" />
    </div>
  );
}
