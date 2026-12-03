import { useEffect, useMemo, useState } from 'react';
import { Flow3D, type Lane } from './Flow3D';
import type { FlowEdge, FlowNode } from './FlowSvg';
import { LessonFooter, Nav, useLessonTitle } from './Nav';
import { LESSONS, lessonHash } from './lessons';

/* ───────────── "Why RAG" demo ───────────── */

interface Scenario {
  id: string;
  label: string;
  question: string;
  bare: string;
  bareNote: string;
  chunks: { src: string; text: string }[];
  grounded: string;
}

const SCENARIOS: Scenario[] = [
  {
    id: 'private', label: 'Private data', question: 'How many weeks of paid parental leave do we get?',
    bare: 'Most companies offer between 12 and 16 weeks of paid parental leave, and many follow the 12 weeks of the US Family and Medical Leave Act.',
    bareNote: 'Sounds confident, but the model has never seen your handbook. It answers with a plausible average, which is wrong for this company.',
    chunks: [
      { src: 'Employee handbook · p. 14', text: '4.2 Parental leave. Every employee who becomes a parent receives 26 weeks of fully paid leave, which can be split into up to three blocks within 18 months.' },
      { src: 'Benefits FAQ · p. 3', text: 'Parental leave is available from your first day; no minimum tenure applies.' },
    ],
    grounded: 'You get 26 weeks of fully paid parental leave [1], available from your first day [2]. It can be taken in up to three blocks within 18 months of the birth or adoption [1].',
  },
  {
    id: 'fresh', label: 'Fresh facts', question: 'What changed in our refund policy last week?',
    bare: 'I do not have information about recent changes to your refund policy. Typically, refund policies allow returns within 30 days of purchase.',
    bareNote: 'The model\'s knowledge stops at its training cutoff. At best it says so; at worst it invents an answer.',
    chunks: [
      { src: 'Policy changelog · 25 Nov', text: 'Refund window extended from 30 to 45 days for all orders placed after 1 December. Digital goods remain non-refundable once downloaded.' },
    ],
    grounded: 'From 1 December the refund window grows from 30 to 45 days for all orders [1]. Digital goods are still non-refundable once downloaded [1].',
  },
  {
    id: 'cite', label: 'Verifiable answers', question: 'How old must a US senator be?',
    bare: 'A US senator must be at least 30 years old.',
    bareNote: 'Correct this time, because it is famous. But there is no source, so a reader cannot check it, and nothing stops a wrong answer looking just as sure.',
    chunks: [
      { src: 'US Constitution · Art. I §3', text: 'No Person shall be a Senator who shall not have attained to the Age of thirty Years, and been nine Years a Citizen of the United States.' },
    ],
    grounded: 'At least 30 years old, and a US citizen for at least nine years [1].',
  },
];

function WhyRag() {
  const [sid, setSid] = useState(SCENARIOS[0].id);
  const [rag, setRag] = useState(false);
  const [phase, setPhase] = useState(0); // 0 asking · 1 retrieved · 2 answered
  const s = SCENARIOS.find((x) => x.id === sid)!;

  useEffect(() => {
    setPhase(0);
    const t1 = setTimeout(() => setPhase(1), rag ? 700 : 0);
    const t2 = setTimeout(() => setPhase(2), rag ? 1500 : 500);
    return () => { clearTimeout(t1); clearTimeout(t2); };
  }, [sid, rag]);

  const answer = rag ? s.grounded : s.bare;
  return (
    <div className="why">
      <div className="why-controls">
        <div className="seg" role="radiogroup" aria-label="Scenario">
          {SCENARIOS.map((x) => (
            <button key={x.id} type="button" role="radio" aria-checked={x.id === sid} className={x.id === sid ? 'on' : ''} onClick={() => setSid(x.id)}>{x.label}</button>
          ))}
        </div>
        <div className="seg" role="radiogroup" aria-label="Mode">
          <button type="button" role="radio" aria-checked={!rag} className={!rag ? 'on' : ''} onClick={() => setRag(false)}>LLM alone</button>
          <button type="button" role="radio" aria-checked={rag} className={rag ? 'on tone-rag' : ''} onClick={() => setRag(true)}>LLM + retrieval</button>
        </div>
      </div>

      <div className={`why-chat${rag ? ' is-rag' : ''}`}>
        <div className="why-msg user"><span>You</span>{s.question}</div>
        {rag && (
          <div className={`why-retrieval${phase >= 1 ? ' show' : ''}`}>
            <p className="why-step"><i />Searched your documents · {s.chunks.length} relevant chunk{s.chunks.length > 1 ? 's' : ''}</p>
            {s.chunks.map((c, i) => (
              <div className="why-chunk" key={i} style={{ animationDelay: `${i * 120}ms` }}>
                <b>[{i + 1}]</b><small>{c.src}</small><p>{c.text}</p>
              </div>
            ))}
          </div>
        )}
        <div className={`why-msg bot${phase >= 2 ? ' show' : ''}`} key={`${sid}-${rag}`}>
          <span>Model</span>
          {answer.split(/(\[\d\])/).map((part, i) => /\[\d\]/.test(part) ? <sup key={i} className="cite">{part}</sup> : part)}
        </div>
        <p className={`why-verdict${phase >= 2 ? ' show' : ''} ${rag ? 'good' : 'bad'}`}>
          {rag ? 'Grounded: every claim points at a chunk you can open and check.' : s.bareNote}
        </p>
      </div>
      <p className="ix-note">The answers are written for illustration. The live demo runs the real retrieval steps on any document you upload.</p>
    </div>
  );
}

/* ───────────── Pipeline overview ───────────── */

const STEPS: { phase: 'offline' | 'online'; title: string; text: string; lesson: string }[] = [
  { phase: 'offline', title: 'Load', text: 'Extract plain text from PDFs, web pages or databases, keeping page numbers and metadata.', lesson: 'architecture' },
  { phase: 'offline', title: 'Chunk', text: 'Split the text into passages small enough to be specific but large enough to make sense alone.', lesson: 'chunking' },
  { phase: 'offline', title: 'Embed', text: 'Run each chunk through an embedding model to get a vector that captures its meaning.', lesson: 'embeddings' },
  { phase: 'offline', title: 'Index', text: 'Store vectors in a vector index and words in a keyword index so both can be searched fast.', lesson: 'indexing' },
  { phase: 'online', title: 'Retrieve', text: 'Embed the question and search both indexes for the closest chunks.', lesson: 'bm25' },
  { phase: 'online', title: 'Fuse & re-rank', text: 'Merge the two result lists and let a slower, sharper model re-order the shortlist.', lesson: 'fusion' },
  { phase: 'online', title: 'Generate', text: 'Put the best chunks in the prompt and ask the LLM to answer only from them, with citations.', lesson: 'prompting' },
  { phase: 'online', title: 'Evaluate', text: 'Check that the right chunks were found and that the answer is faithful to them.', lesson: 'evaluation' },
];

const PHASE_COLOR = { offline: '#5fd8e8', online: '#ffd95e' };
const STEP_POS: [number, number][] = [[80, 70], [240, 70], [400, 70], [560, 70], [240, 200], [400, 200], [560, 200], [720, 200]];
const PIPE_NODES: FlowNode[] = [
  ...STEPS.map((s, i) => ({ id: `s${i}`, label: `${i + 1}. ${s.title}`, x: STEP_POS[i][0], y: STEP_POS[i][1], color: PHASE_COLOR[s.phase], w: i === 5 ? 150 : 132 })),
  { id: 'q', label: 'Question', sub: 'from a user', x: 80, y: 200, color: '#f4f3ef' },
];
const pe = (a: string, b: string, phase: 'offline' | 'online', extra: Partial<FlowEdge> = {}): FlowEdge => ({ from: a, to: b, color: PHASE_COLOR[phase], ...extra });
const PIPE_EDGES: FlowEdge[] = [
  pe('s0', 's1', 'offline'), pe('s1', 's2', 'offline'), pe('s2', 's3', 'offline'),
  pe('s3', 's4', 'online', { fromSide: 'b', toSide: 't', label: 'search the index' }),
  pe('q', 's4', 'online'), pe('s4', 's5', 'online'), pe('s5', 's6', 'online'), pe('s6', 's7', 'online'),
];
const PIPE_LANES: Lane[] = [
  { y0: 12, y1: 128, label: 'Indexing', sub: 'once per document', color: '#5fd8e8' },
  { y0: 142, y1: 258, label: 'Answering', sub: 'every question', color: '#ffd95e' },
];

function PipelineStrip() {
  const [on, setOn] = useState(0);
  const step = STEPS[on];
  const pickStep = (id: string | null) => { if (id && id.startsWith('s')) setOn(Number(id.slice(1))); };
  return (
    <div className="strip">
      <Flow3D
        width={800}
        height={270}
        nodes={PIPE_NODES}
        edges={PIPE_EDGES}
        lanes={PIPE_LANES}
        selected={`s${on}`}
        onSelect={pickStep}
        onHover={pickStep}
        stageHeight="clamp(300px, 34vw, 420px)"
        className="strip-3d"
        label="The RAG pipeline in eight steps, in 3D"
      />
      <div className={`strip-detail ${step.phase}`} key={on}>
        <b>{on + 1}. {step.title}</b>
        <p>{step.text}</p>
        <span className="strip-nav">
          <button type="button" className="btn ghost" onClick={() => setOn((o) => Math.max(0, o - 1))} disabled={on === 0}>← Previous step</button>
          <button type="button" className="btn ghost" onClick={() => setOn((o) => Math.min(STEPS.length - 1, o + 1))} disabled={on === STEPS.length - 1}>Next step →</button>
          <a href={lessonHash(step.lesson)}>Open the lesson →</a>
        </span>
      </div>
    </div>
  );
}

/* ───────────── Quiz ───────────── */

const QUIZ: { q: string; options: string[]; answer: number; why: string }[] = [
  { q: 'What problem does RAG mainly solve?', options: ['LLMs are too slow', 'LLMs cannot see private or recent information, and cannot cite sources', 'LLMs cannot write code', 'Vector databases are expensive'], answer: 1, why: 'Retrieval supplies the model with relevant, current, private text at question time, and lets it cite where each claim came from.' },
  { q: 'Why are documents split into chunks?', options: ['To save disk space', 'Embedding models have input limits, and small passages make retrieval precise', 'Because PDFs require it', 'To hide information from the model'], answer: 1, why: 'Embedding models truncate long inputs, and one vector for a whole book would blur every topic together.' },
  { q: 'Two sentences with no words in common can still have similar embeddings. Why?', options: ['A bug in the model', 'Embeddings encode meaning, learned from how words are used', 'They were hashed to the same bucket', 'Embeddings only count letters'], answer: 1, why: '"A kitten naps on the rug" and "The cat is sleeping on the mat" land close together because the model learned they mean the same thing.' },
  { q: 'When does BM25 beat vector search?', options: ['Paraphrased questions', 'Exact identifiers, names, codes and rare words', 'Questions in another language', 'Never'], answer: 1, why: 'Keyword search matches tokens exactly, so "error E1043" finds E1043 while embeddings may return similar-sounding errors.' },
  { q: 'Reciprocal Rank Fusion combines results using…', options: ['The raw scores added together', 'Only the rank positions: Σ 1 / (k + rank)', 'The document length', 'A neural network'], answer: 1, why: 'Cosine scores and BM25 scores are on different scales; ranks are comparable, so RRF uses only ranks.' },
  { q: 'Why is a cross-encoder used only on a shortlist?', options: ['It is less accurate', 'It needs one model pass per (query, chunk) pair, which is too slow for every chunk', 'It cannot read long text', 'It only works with BM25'], answer: 1, why: 'A bi-encoder embeds chunks once in advance; a cross-encoder must re-read every pair at query time.' },
  { q: 'What does an HNSW index trade away for speed?', options: ['Nothing', 'A little recall: it may miss some true nearest neighbours', 'The ability to add documents', 'Cosine similarity'], answer: 1, why: 'Approximate nearest-neighbour indexes skip most comparisons, so occasionally the exact best match is not returned.' },
  { q: 'An answer cites chunk [2], but chunk [2] does not support the claim. Which metric catches this?', options: ['Recall@k', 'Faithfulness (groundedness)', 'Latency', 'nDCG'], answer: 1, why: 'Faithfulness checks every claim in the answer against the retrieved context.' },
  { q: 'Retrieval found the right chunk at rank 7, but you only pass the top 4 to the LLM. What helps most?', options: ['A bigger LLM', 'Better ranking: re-ranking or hybrid search', 'Removing citations', 'Larger chunks only'], answer: 1, why: 'The information was found but ranked too low. Re-ranking moves it into the context window.' },
  { q: 'HyDE improves retrieval by…', options: ['Compressing vectors', 'Embedding a hypothetical answer instead of the short question', 'Removing stop-words', 'Caching LLM calls'], answer: 1, why: 'A fake answer looks more like the real passage than a short question does, so its embedding lands nearer to it.' },
];

function Quiz() {
  const [picks, setPicks] = useState<(number | null)[]>(() => QUIZ.map(() => null));
  const done = picks.filter((p) => p !== null).length;
  const score = picks.filter((p, i) => p === QUIZ[i].answer).length;
  return (
    <div className="quiz">
      <div className="quiz-score">
        <span>{done} / {QUIZ.length} answered</span>
        <b>{score} correct</b>
        <span className="quiz-bar"><i style={{ width: `${(score / QUIZ.length) * 100}%` }} /></span>
        {done > 0 && <button type="button" className="btn ghost" onClick={() => setPicks(QUIZ.map(() => null))}>Reset</button>}
      </div>
      <ol className="quiz-list">
        {QUIZ.map((item, qi) => {
          const pick = picks[qi];
          return (
            <li key={qi} className={pick === null ? '' : pick === item.answer ? 'right' : 'wrong'}>
              <p className="quiz-q">{item.q}</p>
              <div className="quiz-options">
                {item.options.map((o, oi) => (
                  <button
                    key={oi}
                    type="button"
                    disabled={pick !== null}
                    className={pick === null ? '' : oi === item.answer ? 'correct' : oi === pick ? 'picked' : 'other'}
                    onClick={() => setPicks((p) => p.map((v, i) => (i === qi ? oi : v)))}
                  >{o}</button>
                ))}
              </div>
              {pick !== null && <p className="quiz-why">{pick === item.answer ? 'Correct. ' : 'Not quite. '}{item.why}</p>}
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/* ───────────── Glossary ───────────── */

const GLOSSARY: [string, string, string?][] = [
  ['RAG', 'Retrieval-augmented generation: fetch relevant text first, then ask an LLM to answer from it.', 'learn'],
  ['Chunk', 'A passage of a document, the unit that gets embedded, indexed, retrieved and cited.', 'chunking'],
  ['Overlap', 'Text repeated at the start of a chunk from the end of the previous one, so ideas on a boundary stay findable.', 'chunking'],
  ['Token', 'The unit models read: roughly ¾ of an English word. Context limits and prices are counted in tokens.', 'prompting'],
  ['Embedding', 'A list of numbers (a vector) representing the meaning of a text. Similar meanings give nearby vectors.', 'embeddings'],
  ['Bi-encoder', 'A model that embeds the query and each document separately, so documents can be embedded ahead of time.', 'embeddings'],
  ['Cosine similarity', 'The cosine of the angle between two vectors: 1 means same direction, 0 unrelated. Equals the dot product for unit vectors.', 'embeddings'],
  ['Vector database', 'A store for embeddings with an index that finds the nearest vectors to a query quickly.', 'indexing'],
  ['kNN / ANN', 'k nearest neighbours (exact) versus approximate nearest neighbours, which trade a little recall for big speed-ups.', 'indexing'],
  ['HNSW', 'Hierarchical Navigable Small World: a layered graph index, the most common ANN index in vector databases.', 'indexing'],
  ['IVF', 'Inverted file index: cluster the vectors, then search only the clusters nearest the query.', 'indexing'],
  ['Product quantisation', 'Compressing vectors into short codes so millions fit in memory, at some cost in accuracy.', 'indexing'],
  ['BM25', 'A keyword ranking formula combining term frequency, rarity (IDF) and document length.', 'bm25'],
  ['IDF', 'Inverse document frequency: rare words count for more than common ones.', 'bm25'],
  ['Inverted index', 'A map from each word to the list of documents containing it.', 'bm25'],
  ['Hybrid search', 'Running keyword and vector search together and merging the results.', 'fusion'],
  ['RRF', 'Reciprocal Rank Fusion: merge ranked lists by summing 1 / (k + rank) for each document.', 'fusion'],
  ['Cross-encoder', 'A model that reads query and passage together and outputs one relevance score. Accurate but slow.', 'fusion'],
  ['Re-ranking', 'Re-ordering a shortlist of results with a more accurate (slower) model.', 'fusion'],
  ['Top-K', 'How many results a retriever returns, or how many chunks go into the prompt.', 'prompting'],
  ['Context window', 'The maximum number of tokens a model can read at once, prompt and answer together.', 'prompting'],
  ['Grounding', 'Making the model answer only from supplied context, and say so when the answer is not there.', 'prompting'],
  ['Hallucination', 'A fluent, confident statement that is not supported by the sources or by fact.', 'prompting'],
  ['Lost in the middle', 'LLMs tend to use information at the start and end of a long context better than in the middle.', 'prompting'],
  ['Precision@k', 'Of the top k results, the fraction that are relevant.', 'evaluation'],
  ['Recall@k', 'Of all relevant documents, the fraction that appear in the top k.', 'evaluation'],
  ['MRR', 'Mean reciprocal rank: 1 / (rank of the first relevant result), averaged over queries.', 'evaluation'],
  ['nDCG', 'Normalised discounted cumulative gain: rewards relevant results more the higher they rank, supports graded relevance.', 'evaluation'],
  ['Faithfulness', 'The share of claims in an answer that are supported by the retrieved context.', 'evaluation'],
  ['HyDE', 'Hypothetical Document Embeddings: embed an LLM-written guess at the answer and search with that.', 'patterns'],
  ['Query rewriting', 'Using an LLM to turn a vague or conversational question into a clear, standalone search query.', 'patterns'],
  ['Parent-child retrieval', 'Search small chunks for precision, then pass their larger parent section to the LLM for context.', 'patterns'],
  ['Metadata filter', 'Restricting search to chunks whose fields match (date, product, permission) before ranking.', 'patterns'],
  ['Agentic RAG', 'An LLM that decides when and what to search, possibly over several rounds, as tool calls.', 'patterns'],
  ['GraphRAG', 'Building a knowledge graph of entities and relations from documents and retrieving through it.', 'patterns'],
];

function Glossary() {
  const [q, setQ] = useState('');
  const shown = useMemo(() => {
    const s = q.trim().toLowerCase();
    return GLOSSARY.filter(([t, d]) => !s || t.toLowerCase().includes(s) || d.toLowerCase().includes(s));
  }, [q]);
  return (
    <div className="gloss">
      <input type="text" className="gloss-search" placeholder={`Search ${GLOSSARY.length} terms…`} value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search the glossary" />
      <dl className="gloss-list">
        {shown.map(([t, d, l]) => (
          <div key={t}>
            <dt>{t}</dt>
            <dd>{d} {l && l !== 'learn' && <a href={lessonHash(l)}>Lesson →</a>}</dd>
          </div>
        ))}
        {shown.length === 0 && <p className="ix-note">No term matches “{q}”.</p>}
      </dl>
    </div>
  );
}

/* ───────────── Page ───────────── */

export default function LearnPage() {
  useLessonTitle('Learn RAG');
  const total = LESSONS.reduce((s, l) => s + l.minutes, 0);
  return (
    <div className="app ix ln">
      <Nav current="learn" />

      <header className="ix-hero">
        <p className="eyebrow">Learn retrieval-augmented generation · {LESSONS.length} lessons · about {Math.round(total / 5) * 5} minutes</p>
        <h1>Learn RAG by <em>playing with it</em></h1>
        <p className="lede">
          Every stage of a RAG system, from splitting a PDF to grading the final answer, as something you can poke at.
          No sign-up and no API key. Work through the lessons in order, or jump to the part you need.
        </p>
      </header>

      <section className="ln-section">
        <h2 className="ln-h">Why retrieval?</h2>
        <p className="ln-sub">A language model only knows what was in its training data. Ask it about your documents, or anything newer than its cutoff, and it has to guess. RAG fixes that by searching first and answering second.</p>
        <WhyRag />
      </section>

      <section className="ln-section">
        <h2 className="ln-h">The pipeline in eight steps</h2>
        <p className="ln-sub">Four steps happen once, when a document is added. Four happen every time someone asks a question. Click or hover a block to read about it; drag to rotate.</p>
        <PipelineStrip />
      </section>

      <section className="ln-section">
        <h2 className="ln-h">The lessons</h2>
        <div className="course">
          {LESSONS.slice(1).map((l, i) => (
            <a key={l.id} href={lessonHash(l.id)} className="course-card">
              <span className="course-top"><span className="ix-num">{String(i + 1).padStart(2, '0')}</span><span className="chip">{l.stage}</span><span className="course-min">{l.minutes} min</span></span>
              <b>{l.title}</b>
              <span className="course-blurb">{l.blurb}</span>
              <span className="course-try">▶ {l.try}</span>
            </a>
          ))}
          <a href="#/" className="course-card live">
            <span className="course-top"><span className="ix-num">★</span><span className="chip">Hands-on</span></span>
            <b>Live pipeline</b>
            <span className="course-blurb">Upload your own document (up to 500 pages) and watch chunking, embedding, hybrid search, re-ranking and generation run on it in 3D.</span>
            <span className="course-try">▶ Runs entirely in your browser</span>
          </a>
        </div>
      </section>

      <section className="ln-section">
        <h2 className="ln-h">Check yourself</h2>
        <p className="ln-sub">Ten questions covering the whole path. Try them now to see what you already know, and again at the end.</p>
        <Quiz />
      </section>

      <section className="ln-section">
        <h2 className="ln-h">Glossary</h2>
        <Glossary />
      </section>

      <LessonFooter current="learn" />
    </div>
  );
}
