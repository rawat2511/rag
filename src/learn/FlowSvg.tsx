import { useMemo } from 'react';

export interface FlowNode {
  id: string;
  label: string;
  sub?: string;
  x: number;
  y: number;
  color: string;
  /** Optional coloured strip on the left edge (used to show where a component runs). */
  strip?: string;
  /** Optional width override. */
  w?: number;
}

export interface FlowEdge {
  from: string;
  to: string;
  color: string;
  label?: string;
  dashed?: boolean;
  /** Pushes the curve's control points up (negative) or down (positive), in px, to arc around nodes. */
  bend?: number;
  /** Force which sides the edge leaves from / arrives at. */
  ports?: 'h' | 'v';
  /** Where along the curve (0–1) the label sits. Default 0.5. */
  labelT?: number;
  /** Explicit sides to leave from / arrive at (left, right, top, bottom). */
  fromSide?: Side;
  toSide?: Side;
}

type Side = 'l' | 'r' | 't' | 'b';

interface Props {
  width: number;
  height: number;
  nodeW?: number;
  nodeH?: number;
  nodes: FlowNode[];
  edges: FlowEdge[];
  /** Edge indices that are lit; others are dimmed. Undefined = all lit. */
  litEdges?: Set<number>;
  litNodes?: Set<string>;
  selected?: string | null;
  /** Show particles travelling along lit edges. */
  animate?: boolean;
  onSelect?: (id: string | null) => void;
  onHover?: (id: string | null) => void;
  className?: string;
  label?: string;
  /** Extra SVG drawn behind the diagram (captions, lanes). */
  children?: React.ReactNode;
}

type P = [number, number];

/** Port points and Bézier controls for an edge, in diagram pixels. Shared by the SVG and 3D renderers. */
export function geometry(e: FlowEdge, a: FlowNode, b: FlowNode, nw: number, nh: number) {
  const aw = (a.w ?? nw) / 2, bw = (b.w ?? nw) / 2, h = nh / 2;
  const dx = b.x - a.x, dy = b.y - a.y;
  const vertical = e.ports ? e.ports === 'v' : Math.abs(dy) > nh && Math.abs(dx) < Math.max(aw, bw) * 2.2;
  let s: P, t: P, c1: P, c2: P;
  const bend = e.bend ?? 0;
  if (e.fromSide && e.toSide) {
    const port = (n: FlowNode, half: number, side: Side): P => side === 'l' ? [n.x - half, n.y] : side === 'r' ? [n.x + half, n.y] : side === 't' ? [n.x, n.y - h] : [n.x, n.y + h];
    const dir = (side: Side): P => side === 'l' ? [-1, 0] : side === 'r' ? [1, 0] : side === 't' ? [0, -1] : [0, 1];
    s = port(a, aw, e.fromSide);
    t = port(b, bw, e.toSide);
    const k = Math.max(36, Math.hypot(t[0] - s[0], t[1] - s[1]) * 0.45);
    const d1 = dir(e.fromSide), d2 = dir(e.toSide);
    c1 = [s[0] + d1[0] * k, s[1] + d1[1] * k + bend];
    c2 = [t[0] + d2[0] * k, t[1] + d2[1] * k + bend];
  } else if (vertical) {
    const down = dy > 0;
    s = [a.x, a.y + (down ? h : -h)];
    t = [b.x, b.y + (down ? -h : h)];
    const k = Math.max(28, Math.abs(t[1] - s[1]) * 0.5);
    c1 = [s[0] + bend, s[1] + (down ? k : -k)];
    c2 = [t[0] + bend, t[1] - (down ? k : -k)];
  } else {
    const right = dx >= 0;
    s = [a.x + (right ? aw : -aw), a.y];
    t = [b.x + (right ? -bw : bw), b.y];
    const k = Math.max(30, Math.abs(t[0] - s[0]) * 0.45);
    c1 = [s[0] + (right ? k : -k), s[1] + bend];
    c2 = [t[0] - (right ? k : -k), t[1] + bend];
  }
  const d = `M ${s[0]} ${s[1]} C ${c1[0]} ${c1[1]}, ${c2[0]} ${c2[1]}, ${t[0]} ${t[1]}`;
  // Point on the cubic where the label sits.
  const u = e.labelT ?? 0.5, v = 1 - u;
  const w0 = v * v * v, w1 = 3 * v * v * u, w2 = 3 * v * u * u, w3 = u * u * u;
  const m: P = [w0 * s[0] + w1 * c1[0] + w2 * c2[0] + w3 * t[0], w0 * s[1] + w1 * c1[1] + w2 * c2[1] + w3 * t[1]];
  return { d, m, s, c1, c2, t };
}

/** Clean, readable node-and-arrow diagram with optional travelling particles. */
export function FlowSvg({ width, height, nodeW = 132, nodeH = 46, nodes, edges, litEdges, litNodes, selected, animate = true, onSelect, onHover, className = '', label, children }: Props) {
  const byId = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes]);
  const geo = useMemo(() => edges.map((e) => geometry(e, byId.get(e.from)!, byId.get(e.to)!, nodeW, nodeH)), [edges, byId, nodeW, nodeH]);
  const colors = [...new Set(edges.map((e) => e.color))];
  const mid = (c: string) => `fa-${c.replace(/[^a-z0-9]/gi, '')}`;
  const reduced = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className={`flow ${className}`} role="img" aria-label={label} onClick={() => onSelect?.(null)}>
      <defs>
        {colors.map((c) => (
          <marker key={c} id={mid(c)} viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 9 5 L 0 9 z" fill={c} />
          </marker>
        ))}
      </defs>
      {children}

      <g className="flow-edges">
        {edges.map((e, i) => {
          const lit = !litEdges || litEdges.has(i);
          return (
            <g key={i} className={`flow-edge${lit ? ' lit' : ' dim'}`}>
              <path d={geo[i].d} className="flow-halo" />
              <path d={geo[i].d} stroke={e.color} className={`flow-line${e.dashed ? ' dashed' : ''}`} markerEnd={`url(#${mid(e.color)})`} />
              {animate && lit && !reduced && [0, 0.5].map((off) => (
                <circle key={off} r={3.2} fill={e.color} className="flow-dot">
                  <animateMotion dur="2.2s" begin={`${-off * 2.2 - (i % 5) * 0.37}s`} repeatCount="indefinite" path={geo[i].d} />
                </circle>
              ))}
            </g>
          );
        })}
      </g>

      <g className="flow-labels">
        {edges.map((e, i) => e.label && (
          <g key={i} className={`flow-elabel${!litEdges || litEdges.has(i) ? '' : ' dim'}`} transform={`translate(${geo[i].m[0]} ${geo[i].m[1]})`}>
            <rect x={-e.label.length * 3.15 - 6} y={-9} width={e.label.length * 6.3 + 12} height={18} rx={9} />
            <text y={4} textAnchor="middle" fill={e.color}>{e.label}</text>
          </g>
        ))}
      </g>

      <g className="flow-nodes">
        {nodes.map((n) => {
          const w = n.w ?? nodeW;
          const lit = !litNodes || litNodes.has(n.id);
          const on = selected === n.id;
          return (
            <g
              key={n.id}
              transform={`translate(${n.x - w / 2} ${n.y - nodeH / 2})`}
              className={`flow-node${lit ? '' : ' dim'}${on ? ' on' : ''}${onSelect ? ' clickable' : ''}`}
              style={{ ['--c' as string]: n.color }}
              onClick={(ev) => { ev.stopPropagation(); onSelect?.(on ? null : n.id); }}
              onMouseEnter={() => onHover?.(n.id)}
              onMouseLeave={() => onHover?.(null)}
              tabIndex={onSelect ? 0 : undefined}
              role={onSelect ? 'button' : undefined}
              aria-label={onSelect ? `${n.label}${n.sub ? `, ${n.sub}` : ''}` : undefined}
              onKeyDown={(ev) => { if (onSelect && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); onSelect(on ? null : n.id); } }}
            >
              <rect width={w} height={nodeH} rx={10} className="flow-box" />
              {n.strip && <rect width={5} height={nodeH - 12} x={6} y={6} rx={2.5} fill={n.strip} />}
              <text x={w / 2 + (n.strip ? 4 : 0)} y={n.sub ? nodeH / 2 - 3 : nodeH / 2 + 5} textAnchor="middle" className="flow-title">{n.label}</text>
              {n.sub && <text x={w / 2 + (n.strip ? 4 : 0)} y={nodeH / 2 + 14} textAnchor="middle" className="flow-sub">{n.sub}</text>}
            </g>
          );
        })}
      </g>
    </svg>
  );
}
