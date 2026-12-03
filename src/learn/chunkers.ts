/** Chunking strategies that return character ranges into the original text, so the UI can paint them in place. */

export type Strategy = 'chars' | 'words' | 'sentences' | 'recursive' | 'semantic';

export interface Range {
  start: number;
  end: number;
  words: number;
  /** Characters at the start that repeat the previous chunk. */
  overlapEnd: number;
}

interface Unit { start: number; end: number; words: number }

const wordsIn = (s: string) => (s.match(/\S+/g) ?? []).length;

function wordSpans(text: string, from = 0, to = text.length): Unit[] {
  const out: Unit[] = [];
  const re = /\S+/g;
  re.lastIndex = from;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) && m.index < to) out.push({ start: m.index, end: Math.min(m.index + m[0].length, to), words: 1 });
  return out;
}

function sentenceSpans(text: string, from = 0, to = text.length): Unit[] {
  const out: Unit[] = [];
  const re = /[^.!?\n]+(?:[.!?]+["')\]]*|\n|$)/g;
  re.lastIndex = from;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) && m.index < to) {
    if (!m[0]) { re.lastIndex++; continue; }
    const raw = m[0];
    const lead = raw.length - raw.trimStart().length;
    const trimmed = raw.trim();
    if (trimmed) out.push({ start: m.index + lead, end: m.index + lead + trimmed.length, words: wordsIn(trimmed) });
  }
  return out;
}

function paragraphSpans(text: string): Unit[] {
  const out: Unit[] = [];
  const re = /\S[\s\S]*?(?=\n\s*\n|$)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    if (!m[0]) { re.lastIndex++; continue; }
    out.push({ start: m.index, end: m.index + m[0].trimEnd().length, words: wordsIn(m[0]) });
  }
  return out;
}

/** Break units that are bigger than `size` words into sentences, then into words. */
function splitBig(text: string, units: Unit[], size: number): Unit[] {
  const out: Unit[] = [];
  for (const u of units) {
    if (u.words <= size) { out.push(u); continue; }
    for (const s of sentenceSpans(text, u.start, u.end)) {
      if (s.words <= size) { out.push(s); continue; }
      const ws = wordSpans(text, s.start, s.end);
      for (let i = 0; i < ws.length; i += size) {
        const part = ws.slice(i, i + size);
        out.push({ start: part[0].start, end: part[part.length - 1].end, words: part.length });
      }
    }
  }
  return out;
}

/** Greedy packing of whole units up to `size` words, carrying trailing units (≤ overlap words) into the next chunk. */
function pack(units: Unit[], size: number, overlap: number, breaks?: Set<number>): Range[] {
  const out: Range[] = [];
  let cur: Unit[] = [];
  let words = 0;
  let carried = 0;
  const emit = () => out.push({
    start: cur[0].start,
    end: cur[cur.length - 1].end,
    words,
    overlapEnd: carried ? cur[carried - 1].end : cur[0].start,
  });
  units.forEach((u, i) => {
    const fresh = cur.length > carried;
    if (fresh && (words + u.words > size || breaks?.has(i))) {
      emit();
      const tail: Unit[] = [];
      let tw = 0;
      for (let j = cur.length - 1; j >= 0 && !breaks?.has(i); j--) {
        if (tw + cur[j].words > overlap) break;
        tail.unshift(cur[j]);
        tw += cur[j].words;
      }
      cur = tail;
      words = tw;
      carried = tail.length;
    }
    cur.push(u);
    words += u.words;
  });
  if (cur.length > carried) emit();
  return out;
}

/** Topic shift detector for the "semantic" strategy: low word overlap between neighbouring sentences marks a break. */
function topicBreaks(text: string, units: Unit[], threshold: number): Set<number> {
  const STOP = /^(the|a|an|of|to|and|or|in|on|for|is|are|be|by|with|that|this|it|as|at|shall|which|from|have|has|not|any|such|all)$/;
  const bag = (u: Unit) => new Set(text.slice(u.start, u.end).toLowerCase().match(/[a-z]{3,}/g)?.filter((w) => !STOP.test(w)).map((w) => w.replace(/s$/, '')) ?? []);
  const bags = units.map(bag);
  const breaks = new Set<number>();
  for (let i = 1; i < units.length; i++) {
    // Compare a sentence with the two before it, so one short sentence does not cause a split.
    const prev = new Set([...bags[i - 1], ...(bags[i - 2] ?? [])]);
    const cur = bags[i];
    let inter = 0;
    for (const w of cur) if (prev.has(w)) inter++;
    const sim = cur.size && prev.size ? inter / Math.min(cur.size, prev.size) : 0;
    if (sim < threshold) breaks.add(i);
  }
  return breaks;
}

export function chunkText(text: string, strategy: Strategy, size: number, overlap: number): Range[] {
  if (!text.trim()) return [];
  if (strategy === 'chars') {
    const cs = size * 6, co = Math.min(overlap * 6, cs - 6);
    const out: Range[] = [];
    for (let s = 0; s < text.length; s += cs - co) {
      const e = Math.min(text.length, s + cs);
      out.push({ start: s, end: e, words: wordsIn(text.slice(s, e)), overlapEnd: s === 0 ? s : Math.min(e, s + co) });
      if (e === text.length) break;
    }
    return out;
  }
  if (strategy === 'words') {
    const ws = wordSpans(text);
    const step = Math.max(1, size - overlap);
    const out: Range[] = [];
    for (let i = 0; i < ws.length; i += step) {
      const part = ws.slice(i, i + size);
      const ov = i === 0 ? 0 : Math.min(overlap, part.length);
      out.push({ start: part[0].start, end: part[part.length - 1].end, words: part.length, overlapEnd: ov ? part[ov - 1].end : part[0].start });
      if (i + size >= ws.length) break;
    }
    return out;
  }
  if (strategy === 'sentences') return pack(splitBig(text, sentenceSpans(text), size), size, overlap);
  if (strategy === 'recursive') return pack(splitBig(text, paragraphSpans(text), size), size, overlap);
  // semantic: sentences, but also cut wherever the topic shifts
  const units = splitBig(text, sentenceSpans(text), size);
  return pack(units, size, 0, topicBreaks(text, units, 0.12));
}

export const STRATEGIES: { id: Strategy; name: string; short: string; how: string; good: string; bad: string }[] = [
  {
    id: 'chars', name: 'Fixed characters', short: 'Every N characters',
    how: 'Cut the text every N characters (here about 6 × the word size), stepping back by the overlap.',
    good: 'Trivial, predictable size, works on any text.',
    bad: 'Cuts words and sentences in half, so chunks start and end mid-thought.',
  },
  {
    id: 'words', name: 'Fixed words', short: 'Sliding window of tokens',
    how: 'A sliding window of N words (real systems count tokens), moving forward by size − overlap.',
    good: 'Exact control of size, which matters for embedding-model limits.',
    bad: 'Ignores sentence and section boundaries.',
  },
  {
    id: 'sentences', name: 'Sentence-aware', short: 'Pack whole sentences',
    how: 'Split into sentences and pack whole sentences until the size limit; overlap repeats the last sentences. RAG Lens uses this.',
    good: 'Chunks read naturally and never cut a sentence.',
    bad: 'Sizes vary; a topic change can still land mid-chunk.',
  },
  {
    id: 'recursive', name: 'Recursive', short: 'Paragraphs → sentences → words',
    how: 'Try the biggest natural unit first (paragraphs), and only split a unit further if it is over the limit. LangChain\'s default splitter.',
    good: 'Respects the document\'s own structure: headings and paragraphs stay together.',
    bad: 'Depends on clean formatting; PDFs often lose paragraph breaks.',
  },
  {
    id: 'semantic', name: 'Semantic', short: 'Cut where the topic shifts',
    how: 'Compare neighbouring sentences and start a new chunk where they stop being similar. Real systems compare embeddings; this demo compares shared words.',
    good: 'Each chunk tends to cover one topic.',
    bad: 'Needs an extra model pass; sizes can be very uneven.',
  },
];
