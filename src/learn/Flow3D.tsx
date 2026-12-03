import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { FlowSvg, geometry, type FlowEdge, type FlowNode } from './FlowSvg';
import { createStage, type Stage } from './stage3d';

/** A translucent glass plate under a band of the diagram (y0–y1 in diagram pixels), with a tag on the left. */
export interface Lane { y0: number; y1: number; label: string; sub?: string; color: string }

interface Props {
  width: number;
  height: number;
  nodeW?: number;
  nodeH?: number;
  nodes: FlowNode[];
  edges: FlowEdge[];
  litEdges?: Set<number>;
  litNodes?: Set<string>;
  selected?: string | null;
  onSelect?: (id: string | null) => void;
  onHover?: (id: string | null) => void;
  lanes?: Lane[];
  /** CSS height of the 3D stage. */
  stageHeight?: number | string;
  label?: string;
  className?: string;
}

const PX = 50; // diagram pixels per 3D unit
const ZS = 1.3; // rows are spread a little further apart in depth than in the 2D layout, to leave room for labels
const BH = 0.5; // block height

/**
 * The same node-and-arrow diagrams as FlowSvg, built in 3D: blocks on glass plates, glowing tubes with particles,
 * drag to orbit, +/− to zoom, hover to trace connections, click for details. Falls back to SVG without WebGL.
 */
export function Flow3D(props: Props) {
  const { width, height, nodeW = 132, nodeH = 46, nodes, edges, lanes, stageHeight = 420, label, className = '' } = props;
  const hostRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  const live = useRef(props);
  live.current = props;
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const host = hostRef.current!;
    const st = createStage(host, { polar: 0.64, azimuthRange: 1.15, bloom: 0.42, maxPolar: 1.25 });
    if (!st) { setFailed(true); return; }
    stageRef.current = st;
    const { root, track } = st;
    const cx = width / 2, cy = height / 2;
    const P = (x: number, y: number, h = 0) => new THREE.Vector3((x - cx) / PX, h, ((y - cy) / PX) * ZS);
    const W = width / PX, D = (height / PX) * ZS;

    /* ── Ground: lanes, or one faint plate ── */
    const plates = lanes?.length ? lanes : [{ y0: 8, y1: height - 8, label: '', color: '#8f9dff' }];
    for (const lane of plates) {
      const color = new THREE.Color(lane.color);
      const depth = ((lane.y1 - lane.y0) / PX) * ZS;
      const geo = track(new THREE.BoxGeometry(W + 0.4, 0.05, depth));
      const plate = new THREE.Mesh(geo, track(new THREE.MeshStandardMaterial({ color, transparent: true, opacity: lanes ? 0.07 : 0.035, depthWrite: false })));
      plate.position.copy(P(cx, (lane.y0 + lane.y1) / 2, -0.06));
      root.add(plate);
      const rim = new THREE.LineSegments(track(new THREE.EdgesGeometry(geo)), track(new THREE.LineBasicMaterial({ color, transparent: true, opacity: lanes ? 0.4 : 0.16 })));
      rim.position.copy(plate.position);
      root.add(rim);
      const grid: number[] = [];
      const x0 = -W / 2 - 0.2, x1 = W / 2 + 0.2, z0 = plate.position.z - depth / 2, z1 = plate.position.z + depth / 2;
      for (let x = x0 + 1; x < x1; x += 1) grid.push(x, 0, z0, x, 0, z1);
      for (let z = z0 + 1; z < z1; z += 1) grid.push(x0, 0, z, x1, 0, z);
      const gg = track(new THREE.BufferGeometry());
      gg.setAttribute('position', new THREE.Float32BufferAttribute(grid, 3));
      const gl = new THREE.LineSegments(gg, track(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.06 })));
      gl.position.y = -0.03;
      root.add(gl);
      if (lane.label) {
        const tag = document.createElement('div');
        tag.className = 'f3d-lane';
        tag.style.setProperty('--c', lane.color);
        tag.innerHTML = `<b>${lane.label}</b>${lane.sub ? `<small>${lane.sub}</small>` : ''}`;
        const obj = new CSS2DObject(tag);
        obj.position.set(x0 + 0.2, 0, z1 - 0.08);
        obj.center.set(0, 1);
        root.add(obj);
      }
    }

    /* ── Blocks ── */
    let hovered: string | null = null;
    const setHover = (id: string | null) => {
      if (id === hovered) return;
      hovered = id;
      live.current.onHover?.(id);
      st.canvas.style.cursor = id ? 'pointer' : 'grab';
    };
    const select = (id: string | null) => {
      const cur = live.current;
      cur.onSelect?.(id && id === cur.selected ? null : id);
    };
    interface NV { id: string; mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; rim: THREE.LineBasicMaterial; label: HTMLElement; base: THREE.Vector3 }
    const views: NV[] = [];
    const pickables: THREE.Object3D[] = [];
    for (const n of nodes) {
      const w = (n.w ?? nodeW) / PX, d = (nodeH / PX) * ZS;
      const color = new THREE.Color(n.color);
      const mat = track(new THREE.MeshStandardMaterial({ color: '#131722', emissive: color, emissiveIntensity: 0.3, roughness: 0.4, metalness: 0.25 }));
      const mesh = new THREE.Mesh(track(new RoundedBoxGeometry(w, BH, d, 3, 0.1)), mat);
      const base = P(n.x, n.y, BH / 2);
      mesh.position.copy(base);
      mesh.userData.id = n.id;
      root.add(mesh);
      pickables.push(mesh);
      const rim = track(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 }));
      mesh.add(new THREE.LineSegments(track(new THREE.EdgesGeometry(track(new THREE.BoxGeometry(w, BH, d)))), rim));
      if (n.strip) {
        const strip = new THREE.Mesh(track(new THREE.BoxGeometry(0.1, BH + 0.03, d * 0.7)), track(new THREE.MeshBasicMaterial({ color: n.strip })));
        strip.position.set(-w / 2 + 0.17, 0, 0);
        mesh.add(strip);
      }
      const el = document.createElement(live.current.onSelect ? 'button' : 'div');
      el.className = 'f3d-label';
      el.style.setProperty('--c', n.color);
      el.innerHTML = `<b>${n.label}</b>${n.sub ? `<small>${n.sub}</small>` : ''}`;
      if (live.current.onSelect) {
        (el as HTMLButtonElement).type = 'button';
        el.addEventListener('click', (ev) => { ev.stopPropagation(); select(n.id); });
      }
      el.addEventListener('pointerenter', () => setHover(n.id));
      el.addEventListener('pointerleave', () => setHover(null));
      const obj = new CSS2DObject(el);
      obj.position.set(0, BH / 2 + 0.02, 0);
      obj.center.set(0.5, 0.5);
      mesh.add(obj);
      views.push({ id: n.id, mesh, mat, rim, label: el, base });
    }

    /* ── Edges: lifted tubes, arrowheads, particles, labels ── */
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const dotGeo = track(new THREE.SphereGeometry(0.06, 12, 12));
    const coneGeo = track(new THREE.ConeGeometry(0.1, 0.26, 14));
    interface EV { curve: THREE.CubicBezierCurve3; mat: THREE.MeshBasicMaterial; dotMat: THREE.MeshBasicMaterial; dots: THREE.Mesh[]; len: number; label?: HTMLElement }
    const evs: EV[] = [];
    edges.forEach((e, i) => {
      const g = geometry(e, byId.get(e.from)!, byId.get(e.to)!, nodeW, nodeH);
      const y0 = BH * 0.55;
      const len = Math.hypot(g.t[0] - g.s[0], g.t[1] - g.s[1]) / PX;
      const lift = 0.15 + len * 0.07;
      const curve = new THREE.CubicBezierCurve3(P(g.s[0], g.s[1], y0), P(g.c1[0], g.c1[1], y0 + lift), P(g.c2[0], g.c2[1], y0 + lift), P(g.t[0], g.t[1], y0));
      const color = new THREE.Color(e.color);
      const mat = track(new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.7, depthWrite: false }));
      root.add(new THREE.Mesh(track(new THREE.TubeGeometry(curve, 64, e.dashed ? 0.018 : 0.032, 8, false)), mat));
      const tip = curve.getPointAt(1), tan = curve.getTangentAt(1);
      const cone = new THREE.Mesh(coneGeo, mat);
      cone.position.copy(tip).addScaledVector(tan, -0.13);
      cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tan);
      root.add(cone);
      const dotMat = track(new THREE.MeshBasicMaterial({ color: color.clone().multiplyScalar(1.7), transparent: true }));
      const dots: THREE.Mesh[] = [];
      const count = e.dashed ? Math.max(3, Math.round(len / 0.8)) : Math.max(2, Math.round(len / 1.7));
      for (let k = 0; k < count; k++) {
        const dot = new THREE.Mesh(dotGeo, dotMat);
        dot.userData.off = k / count + (i % 5) * 0.13;
        if (e.dashed) dot.scale.setScalar(0.7);
        root.add(dot);
        dots.push(dot);
      }
      let labelEl: HTMLElement | undefined;
      if (e.label) {
        labelEl = document.createElement('span');
        labelEl.className = 'f3d-elabel';
        labelEl.style.setProperty('--c', e.color);
        labelEl.textContent = e.label;
        const obj = new CSS2DObject(labelEl);
        obj.position.copy(curve.getPoint(e.labelT ?? 0.5)).add(new THREE.Vector3(0, 0.12, 0));
        root.add(obj);
      }
      evs.push({ curve, mat, dotMat, dots, len, label: labelEl });
    });

    /* ── Pointer picking on blocks ── */
    let downAt = { x: 0, y: 0 };
    const onMove = (ev: PointerEvent) => { if (!st.dragging()) setHover((st.pick(ev, pickables)?.object.userData.id as string) ?? null); };
    const onDown = (ev: PointerEvent) => { downAt = { x: ev.clientX, y: ev.clientY }; };
    const onUp = (ev: PointerEvent) => {
      if (Math.hypot(ev.clientX - downAt.x, ev.clientY - downAt.y) > 5) return;
      const id = (st.pick(ev, pickables)?.object.userData.id as string) ?? null;
      if (id) select(id); else live.current.onSelect?.(null);
    };
    const onLeave = () => setHover(null);
    st.canvas.addEventListener('pointermove', onMove);
    st.canvas.addEventListener('pointerdown', onDown);
    st.canvas.addEventListener('pointerup', onUp);
    st.canvas.addEventListener('pointerleave', onLeave);

    /* ── Animation ── */
    const tmp = new THREE.Vector3();
    st.onFrame((t) => {
      const { litEdges, litNodes, selected } = live.current;
      evs.forEach((ev, i) => {
        const lit = !litEdges || litEdges.has(i);
        ev.mat.opacity += ((lit ? 0.72 : 0.07) - ev.mat.opacity) * 0.14;
        ev.dotMat.opacity += ((lit ? 1 : 0) - ev.dotMat.opacity) * 0.16;
        ev.label?.classList.toggle('dim', !lit);
        for (const dot of ev.dots) {
          dot.visible = ev.dotMat.opacity > 0.03;
          if (!dot.visible) continue;
          const p = st.reducedMotion ? dot.userData.off % 1 : (t * (0.9 / Math.max(1.5, ev.len)) + dot.userData.off) % 1;
          ev.curve.getPointAt(p, tmp);
          dot.position.copy(tmp);
        }
      });
      for (const v of views) {
        const lit = !litNodes || litNodes.has(v.id);
        const on = v.id === selected, hot = v.id === hovered;
        v.mat.emissiveIntensity += ((on ? 0.95 : hot ? 0.62 : lit ? 0.3 : 0.04) - v.mat.emissiveIntensity) * 0.15;
        v.rim.opacity += ((lit || on ? 0.9 : 0.15) - v.rim.opacity) * 0.15;
        const lift = on ? 0.18 + (st.reducedMotion ? 0 : Math.sin(t * 3) * 0.03) : hot ? 0.1 : 0;
        v.mesh.position.y += (v.base.y + lift - v.mesh.position.y) * 0.18;
        v.label.classList.toggle('dim', !lit && !on);
        v.label.classList.toggle('on', on);
      }
      const base = (root.userData.base as number) ?? 0;
      if (!st.reducedMotion && st.idleFor() > 6000) root.rotation.y += (base + Math.sin(t * 0.16) * 0.07 - root.rotation.y) * 0.02;
    });

    // On narrow screens, turn wide diagrams 90° so the flow runs top-to-bottom down a taller stage.
    let portrait: boolean | null = null;
    const layout = (w: number) => {
      const p = w < 640 && W > D * 1.4;
      if (p === portrait) return;
      portrait = p;
      root.userData.base = p ? -Math.PI / 2 : 0;
      root.rotation.y = root.userData.base;
      host.parentElement?.classList.toggle('portrait', p);
      st.frame(p ? { w: D, d: W, h: 1.2 } : { w: W, d: D, h: 1.2 });
    };
    st.onResize(layout);
    layout(host.clientWidth || 1000);

    return () => {
      st.canvas.removeEventListener('pointermove', onMove);
      st.canvas.removeEventListener('pointerdown', onDown);
      st.canvas.removeEventListener('pointerup', onUp);
      st.canvas.removeEventListener('pointerleave', onLeave);
      st.dispose();
      stageRef.current = null;
    };
  }, [nodes, edges, lanes, width, height, nodeW, nodeH]);

  if (failed) return <FlowSvg {...props} />;

  return (
    <div className={`f3d ${className}`} style={{ height: stageHeight }} role="img" aria-label={label}>
      <div className="f3d-host" ref={hostRef} />
      <div className="f3d-ctrl">
        <button type="button" onClick={() => stageRef.current?.zoom(0.8)} aria-label="Zoom in">+</button>
        <button type="button" onClick={() => stageRef.current?.zoom(1.25)} aria-label="Zoom out">−</button>
        <button type="button" onClick={() => stageRef.current?.resetView()} aria-label="Reset view">⟲</button>
      </div>
      <p className="f3d-hint">Drag to rotate</p>
    </div>
  );
}
