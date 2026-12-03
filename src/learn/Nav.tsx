import { useEffect, useRef } from 'react';
import { LESSONS, lessonHash } from './lessons';
import '../indexing/indexing.css';
import '../architecture/architecture.css';
import './learn.css';

/** Shared top bar for every learning page. */
export function Nav({ current }: { current: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // Keep the active tab visible when the nav scrolls horizontally on small screens.
    ref.current?.querySelector('.on')?.scrollIntoView({ block: 'nearest', inline: 'center' });
  }, [current]);
  return (
    <nav className="topbar learn-topbar">
      <a className="logo" href="#/learn"><span className="logo-mark" />RAG Lens</a>
      <div className="ix-nav learn-nav" ref={ref} aria-label="Lessons">
        {LESSONS.map((l, i) => (
          <a key={l.id} href={lessonHash(l.id)} className={l.id === current ? 'on' : ''} aria-current={l.id === current ? 'page' : undefined} title={i ? `Lesson ${i}: ${l.title}` : l.title}>
            {l.nav}
          </a>
        ))}
      </div>
      <a className="btn primary learn-live" href="#/">Live demo →</a>
    </nav>
  );
}

/** Previous / next lesson links at the bottom of a page. */
export function LessonFooter({ current }: { current: string }) {
  const i = LESSONS.findIndex((l) => l.id === current);
  const prev = LESSONS[i - 1];
  const next = LESSONS[i + 1];
  return (
    <footer className="learn-footer">
      {prev ? (
        <a href={lessonHash(prev.id)} className="learn-next prev">
          <small>← Previous · {i - 1}</small>
          <b>{prev.title}</b>
        </a>
      ) : <span />}
      {next ? (
        <a href={lessonHash(next.id)} className="learn-next">
          <small>Next lesson · {i + 1} →</small>
          <b>{next.title}</b>
          <span>{next.blurb}</span>
        </a>
      ) : (
        <a href="#/" className="learn-next">
          <small>You have finished the path →</small>
          <b>Try the live pipeline</b>
          <span>Upload your own document and watch every stage you have just learned run on it.</span>
        </a>
      )}
    </footer>
  );
}

/** Sets the tab title and scrolls to the top when a lesson opens. */
export function useLessonTitle(title: string) {
  useEffect(() => {
    const prev = document.title;
    document.title = `${title} · RAG Lens`;
    return () => { document.title = prev; };
  }, [title]);
}
