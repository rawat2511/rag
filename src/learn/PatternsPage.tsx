import { useState } from 'react';
import { Flow3D } from './Flow3D';
import type { FlowEdge, FlowNode } from './FlowSvg';
import { LessonFooter, Nav, useLessonTitle } from './Nav';

const K = { user: '#ffd95e', llm: '#f277b6', search: '#58a8ff', data: '#4fd6a8', out: '#f4f3ef' };
type Kind = keyof typeof K;

const n = (id: string, label: string, x: number, y: number, kind: Kind, sub?: string, w?: number): FlowNode => ({ id, label, x, y, color: K[kind], sub, w });
const e = (from: string, to: string, kind: Kind, extra: Partial<FlowEdge> = {}): FlowEdge => ({ from, to, color: K[kind], ...extra });

interface Pattern {
  id: string;
  name: string;
  family: string;
  problem: string;
  how: string;
  example: [string, string];
  exampleLabels: [string, string];
  when: string;
  cost: string;
  latency: number;
  effort: number;
  nodes: FlowNode[];
  edges: FlowEdge[];
}

const PATTERNS: Pattern[] = [
  {
    id: 'rewrite', name: 'Query rewriting', family: 'Before search',
    problem: 'Follow-up questions in a chat ("and for the House?") make no sense to a search engine on their own.',
    how: 'An LLM reads the chat history and rewrites the latest message as a complete, standalone search query.',
    exampleLabels: ['User types', 'Search runs on'],
    example: ['“And what about the House?” (after asking about senators’ age)', '“What is the minimum age to be a member of the House of Representatives?”'],
    when: 'Any conversational RAG. Nearly always worth it.', cost: 'One small, fast LLM call per turn.', latency: 2, effort: 1,
    nodes: [n('q', 'Follow-up', 75, 70, 'user', 'chat message'), n('h', 'Chat history', 75, 170, 'data'), n('llm', 'LLM rewrites', 235, 120, 'llm'), n('sq', 'Standalone query', 395, 120, 'user'), n('s', 'Hybrid search', 555, 120, 'search'), n('a', 'Answer', 700, 120, 'out', undefined, 100)],
    edges: [e('q', 'llm', 'user'), e('h', 'llm', 'data'), e('llm', 'sq', 'llm'), e('sq', 's', 'user'), e('s', 'a', 'search')],
  },
  {
    id: 'multi', name: 'Multi-query', family: 'Before search',
    problem: 'One phrasing of a question can miss chunks written in different words.',
    how: 'An LLM writes several rephrasings, each is searched separately, and the result lists are merged with Reciprocal Rank Fusion.',
    exampleLabels: ['Question', 'Searches'],
    example: ['“Can the president serve a third term?”', '“presidential term limit” · “22nd Amendment elected more than twice” · “how many terms may a president serve”'],
    when: 'Vague or broad questions; varied writing in the corpus.', cost: 'One LLM call plus N searches (parallel).', latency: 3, effort: 2,
    nodes: [n('q', 'Question', 75, 120, 'user'), n('llm', 'LLM: 3 rephrasings', 235, 120, 'llm', undefined, 150), n('s1', 'Search #1', 405, 45, 'search'), n('s2', 'Search #2', 405, 120, 'search'), n('s3', 'Search #3', 405, 195, 'search'), n('f', 'RRF merge', 560, 120, 'search'), n('a', 'Answer', 700, 120, 'out', undefined, 100)],
    edges: [e('q', 'llm', 'user'), e('llm', 's1', 'llm'), e('llm', 's2', 'llm'), e('llm', 's3', 'llm'), e('s1', 'f', 'search'), e('s2', 'f', 'search'), e('s3', 'f', 'search'), e('f', 'a', 'search')],
  },
  {
    id: 'hyde', name: 'HyDE', family: 'Before search',
    problem: 'A short question does not look like the long passage that answers it, so their embeddings are far apart.',
    how: 'Hypothetical Document Embeddings: the LLM writes a fake answer passage, and that passage (not the question) is embedded and searched. Real chunks come back; the fake one is thrown away.',
    exampleLabels: ['Question', 'Embedded instead'],
    example: ['“Who can become president?”', '“To be eligible for the Presidency a person must be a natural born citizen, at least thirty-five years of age, and resident for fourteen years.”'],
    when: 'Short or keyword-poor questions over formal or technical text.', cost: 'One LLM call; risky if the guess is wrong in a misleading way.', latency: 3, effort: 1,
    nodes: [n('q', 'Question', 75, 120, 'user'), n('llm', 'LLM drafts answer', 235, 120, 'llm', undefined, 140), n('h', 'Fake answer', 400, 120, 'llm', 'never shown to user', 150), n('s', 'Embed + search', 560, 120, 'search'), n('a', 'Real chunks', 700, 120, 'out', '→ answer', 100)],
    edges: [e('q', 'llm', 'user'), e('llm', 'h', 'llm'), e('h', 's', 'llm'), e('s', 'a', 'search')],
  },
  {
    id: 'parent', name: 'Parent–child chunks', family: 'Indexing',
    problem: 'Small chunks match precisely but lack context; big chunks have context but match vaguely.',
    how: 'Index small child chunks for search, but when one matches, send its larger parent section to the LLM ("small-to-big").',
    exampleLabels: ['Matched child', 'LLM receives'],
    example: ['“…attained to the Age of thirty five Years…”', 'The whole of Article II, Section 1 clause 5 on presidential eligibility'],
    when: 'Long structured documents: contracts, manuals, legislation.', cost: 'Extra storage for the mapping; larger prompts.', latency: 1, effort: 2,
    nodes: [n('d', 'Parent section', 75, 60, 'data'), n('c', 'Child chunks', 235, 60, 'data', 'small'), n('i', 'Vector index', 395, 60, 'search'), n('q', 'Question', 75, 185, 'user'), n('m', 'Match child', 395, 185, 'search'), n('p', 'Fetch parent', 555, 185, 'data'), n('a', 'Answer', 700, 185, 'out', undefined, 100)],
    edges: [e('d', 'c', 'data'), e('c', 'i', 'data'), e('q', 'm', 'user'), e('i', 'm', 'search'), e('m', 'p', 'search'), e('p', 'a', 'data')],
  },
  {
    id: 'contextual', name: 'Contextual retrieval', family: 'Indexing',
    problem: 'A chunk like “He shall hold his Office during the Term of four Years” does not say who “he” is, so it is hard to find.',
    how: 'At indexing time an LLM reads the whole document and writes one sentence of context for each chunk. The context is prepended before embedding and BM25 indexing.',
    exampleLabels: ['Original chunk', 'Indexed as'],
    example: ['“He shall hold his Office during the Term of four Years…”', '“From Article II of the US Constitution, on the President’s term of office. He shall hold his Office during the Term of four Years…”'],
    when: 'Chunks full of pronouns and references; reported to cut retrieval failures substantially.', cost: 'One LLM call per chunk at indexing (cacheable).', latency: 1, effort: 3,
    nodes: [n('d', 'Whole document', 75, 60, 'data'), n('c', 'Chunk', 75, 185, 'data'), n('llm', 'LLM writes context', 240, 120, 'llm', undefined, 145), n('cc', 'Context + chunk', 405, 120, 'data', undefined, 140), n('v', 'Embed', 565, 65, 'search'), n('b', 'BM25', 565, 175, 'search'), n('i', 'Index', 700, 120, 'search', undefined, 100)],
    edges: [e('d', 'llm', 'data'), e('c', 'llm', 'data'), e('llm', 'cc', 'llm'), e('cc', 'v', 'data'), e('cc', 'b', 'data'), e('v', 'i', 'search', { ports: 'h' }), e('b', 'i', 'search', { ports: 'h' })],
  },
  {
    id: 'filters', name: 'Metadata filters', family: 'Search',
    problem: 'Semantic search ignores hard constraints: dates, product, region, who is allowed to see a document.',
    how: 'Store fields with each chunk. An LLM (or the app) turns the question into filters plus a semantic query; the vector search only ranks chunks that pass the filter.',
    exampleLabels: ['Question', 'Becomes'],
    example: ['“What changed in the EU refund policy this year?”', 'filter { region: "EU", year: 2026, doc_type: "policy" } + query “refund policy changes”'],
    when: 'Multi-tenant apps, permissions, anything time-sensitive.', cost: 'Cheap at query time; needs clean metadata at indexing.', latency: 1, effort: 2,
    nodes: [n('q', 'Question', 75, 120, 'user'), n('llm', 'Extract filters', 235, 120, 'llm'), n('f', '{region, year}', 400, 55, 'data', 'hard constraints', 140), n('sq', 'Semantic query', 400, 185, 'user', undefined, 140), n('s', 'Filtered search', 560, 120, 'search'), n('a', 'Answer', 700, 120, 'out', undefined, 100)],
    edges: [e('q', 'llm', 'user'), e('llm', 'f', 'llm'), e('llm', 'sq', 'llm'), e('f', 's', 'data', { label: 'WHERE' }), e('sq', 's', 'user'), e('s', 'a', 'search')],
  },
  {
    id: 'agentic', name: 'Agentic RAG', family: 'Orchestration',
    problem: 'Some questions need several lookups, or a source other than the document store.',
    how: 'Retrieval becomes a tool. The LLM decides whether to search, what to search for, reads the results, and repeats until it can answer.',
    exampleLabels: ['Question', 'Agent steps'],
    example: ['“Is our refund window longer than the legal minimum in Germany?”', 'search docs → “45 days” · web search → “14 days statutory” · compare → answer'],
    when: 'Multi-hop questions, mixed sources (docs, web, SQL).', cost: 'Several LLM calls; slower and less predictable.', latency: 5, effort: 4,
    nodes: [n('q', 'Question', 80, 80, 'user'), n('ag', 'Agent (LLM)', 270, 80, 'llm', 'plans · decides', 140), n('t', 'Tools', 490, 80, 'search', 'docs · web · SQL', 150), n('r', 'Read results', 490, 190, 'llm', undefined, 150), n('a', 'Answer', 690, 190, 'out', undefined, 110)],
    edges: [e('q', 'ag', 'user'), e('ag', 't', 'llm', { label: 'call a tool' }), e('t', 'r', 'search'), e('r', 'ag', 'llm', { fromSide: 'l', toSide: 'b', label: 'need more' }), e('r', 'a', 'llm', { label: 'enough' })],
  },
  {
    id: 'graph', name: 'GraphRAG', family: 'Indexing',
    problem: 'Questions about the whole corpus (“what are the main themes?”) or about connections between entities defeat chunk search.',
    how: 'An LLM extracts entities and relationships into a knowledge graph and summarises clusters of it. Queries are answered by walking the graph and using those summaries.',
    exampleLabels: ['Question', 'Graph walk'],
    example: ['“Which offices does the Vice President hold, and who replaces the President?”', 'Vice President —presides→ Senate · Vice President —succeeds→ President · 25th Amendment —defines→ succession'],
    when: 'Global or relational questions over large corpora.', cost: 'Expensive indexing (many LLM calls); complex to maintain.', latency: 3, effort: 5,
    nodes: [n('d', 'Documents', 75, 60, 'data'), n('x', 'Extract entities', 235, 60, 'llm'), n('g', 'Knowledge graph', 400, 60, 'data', undefined, 140), n('c', 'Cluster summaries', 565, 60, 'llm', undefined, 140), n('q', 'Question', 75, 185, 'user'), n('f', 'Find entities', 235, 185, 'search'), n('t', 'Walk neighbours', 400, 185, 'search', undefined, 140), n('a', 'Answer', 700, 185, 'out', undefined, 100)],
    edges: [e('d', 'x', 'data'), e('x', 'g', 'llm'), e('g', 'c', 'data'), e('q', 'f', 'user'), e('f', 't', 'search'), e('g', 't', 'data'), e('t', 'a', 'search'), e('c', 'a', 'llm')],
  },
];

function Pips({ n: v, tone }: { n: number; tone: string }) {
  return <span className="ix-pips" style={{ ['--tone' as string]: tone }}>{[1, 2, 3, 4, 5].map((i) => <i key={i} className={i <= v ? 'on' : ''} />)}</span>;
}

export default function PatternsPage() {
  useLessonTitle('Advanced RAG patterns');
  const [idx, setIdx] = useState(() => Math.max(0, PATTERNS.findIndex((p) => p.id === location.hash.split('/')[2])));
  const p = PATTERNS[idx];
  const choose = (i: number) => { setIdx(i); history.replaceState(null, '', `#/patterns/${PATTERNS[i].id}`); };

  return (
    <div className="app ix ln">
      <Nav current="patterns" />
      <header className="ix-hero">
        <p className="eyebrow">Lesson 8 · Beyond the basics</p>
        <h1>Advanced patterns: <em>fixing what naive RAG misses</em></h1>
        <p className="lede">
          The basic pipeline (chunk, embed, retrieve, generate) breaks on follow-up questions, vague wording, pronoun-heavy chunks and
          multi-step questions. Each pattern below fixes one failure, at a price in latency or complexity.
        </p>
      </header>

      <div className="ix-picker pt-picker" role="tablist" aria-label="Pattern">
        {PATTERNS.map((x, i) => (
          <button key={x.id} type="button" role="tab" aria-selected={i === idx} className={`ix-spot${i === idx ? ' on' : ''}`} onClick={() => choose(i)}>
            <span className="ix-num">{String(i + 1).padStart(2, '0')}</span>
            <b>{x.name}</b>
            <small>{x.family}</small>
          </button>
        ))}
      </div>

      <section className="pt-stage" key={p.id}>
        <div className="pt-flow">
          <Flow3D width={760} height={240} nodes={p.nodes} edges={p.edges} stageHeight="clamp(300px, 30vw, 400px)" label={`${p.name}: 3D flow diagram`} />
          <div className="pt-legend">
            {(['user', 'llm', 'search', 'data'] as Kind[]).map((k) => <span key={k}><i style={{ background: K[k] }} />{{ user: 'query', llm: 'LLM call', search: 'search / ranking', data: 'stored data' }[k as 'user']}</span>)}
          </div>
        </div>
        <div className="pt-detail">
          <div className="pt-text">
            <h2>{p.name}</h2>
            <p className="pt-problem"><b>Problem</b>{p.problem}</p>
            <p><b>How it works</b>{p.how}</p>
          </div>
          <div className="pt-example">
            <div><small>{p.exampleLabels[0]}</small><p>{p.example[0]}</p></div>
            <span aria-hidden="true">→</span>
            <div className="after"><small>{p.exampleLabels[1]}</small><p>{p.example[1]}</p></div>
          </div>
          <dl className="ix-facts pt-facts">
            <div><dt>Use when</dt><dd>{p.when}</dd></div>
            <div><dt>Cost</dt><dd>{p.cost}</dd></div>
            <div><dt>Latency</dt><dd><Pips n={p.latency} tone="#ff8a80" /></dd></div>
            <div><dt>Effort</dt><dd><Pips n={p.effort} tone="#b98cff" /></dd></div>
          </dl>
        </div>
      </section>

      <section className="ln-section">
        <h2 className="ln-h">Which failure are you seeing?</h2>
        <div className="ix-table-wrap">
          <table className="arch-table">
            <thead><tr><th scope="col">Symptom</th><th scope="col">Likely cause</th><th scope="col">Try first</th></tr></thead>
            <tbody>
              <tr><th scope="row">Follow-up questions return junk</th><td>Search sees “what about it?” without the history</td><td>Query rewriting</td></tr>
              <tr><th scope="row">Right chunk exists but is never retrieved</th><td>Vocabulary mismatch, or the chunk lacks context</td><td>Hybrid search, multi-query, contextual retrieval</td></tr>
              <tr><th scope="row">Retrieved, but ranked below the cut</th><td>Weak first-stage ranking</td><td>Cross-encoder re-ranking</td></tr>
              <tr><th scope="row">Answer cites a chunk but misses context around it</th><td>Chunks too small</td><td>Parent–child retrieval</td></tr>
              <tr><th scope="row">Results from the wrong year, product or customer</th><td>No hard constraints</td><td>Metadata filters</td></tr>
              <tr><th scope="row">Question needs facts from several places</th><td>Single-shot retrieval</td><td>Agentic RAG</td></tr>
              <tr><th scope="row">“Summarise the themes across all documents”</th><td>No chunk holds a global view</td><td>GraphRAG or map-reduce summaries</td></tr>
            </tbody>
          </table>
        </div>
        <p className="ix-note">Add one pattern at a time and measure it with the metrics from the <a href="#/evaluation">evaluation lesson</a>. Most production systems use query rewriting, hybrid search, re-ranking and metadata filters; the rest are for specific problems.</p>
      </section>

      <LessonFooter current="patterns" />
    </div>
  );
}
