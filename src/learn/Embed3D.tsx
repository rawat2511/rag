import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { createStage, type Stage } from './stage3d';

export type V3 = [number, number, number];

function StageControls({ stage }: { stage: React.RefObject<Stage | null> }) {
  return (
    <div className="f3d-ctrl">
      <button type="button" onClick={() => stage.current?.zoom(0.8)} aria-label="Zoom in">+</button>
      <button type="button" onClick={() => stage.current?.zoom(1.25)} aria-label="Zoom out">−</button>
      <button type="button" onClick={() => stage.current?.resetView()} aria-label="Reset view">⟲</button>
    </div>
  );
}

const label = (text: string, cls: string, color?: string) => {
  const el = document.createElement('span');
  el.className = cls;
  if (color) el.style.setProperty('--c', color);
  el.textContent = text;
  return el;
};

/* ───────────── Two draggable vectors on a sphere ───────────── */

interface VectorProps {
  a: V3;
  b: V3;
  lengths: [number, number];
  onChange: (which: 0 | 1, dir: V3) => void;
}

/** Two arrows from the origin; drag either tip around the sphere. Shows the angle between them and B's projection onto A. */
export function Vectors3D({ a, b, lengths, onChange }: VectorProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  const live = useRef({ a, b, lengths, onChange });
  live.current = { a, b, lengths, onChange };
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const host = hostRef.current!;
    const st = createStage(host, { polar: 1.1, azimuth: 0.7, bloom: 0.6, minPolar: 0.05, maxPolar: Math.PI - 0.05 });
    if (!st) { setFailed(true); return; }
    stageRef.current = st;
    const { root, track } = st;
    const R = 2;

    // Sphere guide: latitude / longitude rings
    const ring: number[] = [];
    const seg = 64;
    for (let lat = -60; lat <= 60; lat += 30) {
      const y = Math.sin((lat * Math.PI) / 180) * R, r = Math.cos((lat * Math.PI) / 180) * R;
      for (let i = 0; i < seg; i++) {
        const t0 = (i / seg) * Math.PI * 2, t1 = ((i + 1) / seg) * Math.PI * 2;
        ring.push(Math.cos(t0) * r, y, Math.sin(t0) * r, Math.cos(t1) * r, y, Math.sin(t1) * r);
      }
    }
    for (let lon = 0; lon < 180; lon += 30) {
      const c = Math.cos((lon * Math.PI) / 180), s = Math.sin((lon * Math.PI) / 180);
      for (let i = 0; i < seg; i++) {
        const t0 = (i / seg) * Math.PI * 2, t1 = ((i + 1) / seg) * Math.PI * 2;
        ring.push(Math.cos(t0) * R * c, Math.sin(t0) * R, Math.cos(t0) * R * s, Math.cos(t1) * R * c, Math.sin(t1) * R, Math.cos(t1) * R * s);
      }
    }
    const rg = track(new THREE.BufferGeometry());
    rg.setAttribute('position', new THREE.Float32BufferAttribute(ring, 3));
    root.add(new THREE.LineSegments(rg, track(new THREE.LineBasicMaterial({ color: '#8f9dff', transparent: true, opacity: 0.12 }))));
    // Axes
    const axes: [V3, string][] = [[[1, 0, 0], 'x'], [[0, 1, 0], 'y'], [[0, 0, 1], 'z']];
    for (const [d, n] of axes) {
      const g = track(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...d).multiplyScalar(-R * 1.15), new THREE.Vector3(...d).multiplyScalar(R * 1.15)]));
      root.add(new THREE.Line(g, track(new THREE.LineBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.16 }))));
      const o = new CSS2DObject(label(n, 'v3-axis'));
      o.position.set(...(d.map((x) => x * R * 1.22) as V3));
      root.add(o);
    }
    root.add(new THREE.Mesh(track(new THREE.SphereGeometry(0.05, 16, 16)), track(new THREE.MeshBasicMaterial({ color: '#ffffff' }))));

    // Arrows
    const shaftGeo = track(new THREE.CylinderGeometry(0.035, 0.035, 1, 16));
    const headGeo = track(new THREE.ConeGeometry(0.1, 0.26, 20));
    const handleGeo = track(new THREE.SphereGeometry(0.13, 24, 24));
    const up = new THREE.Vector3(0, 1, 0);
    const mkArrow = (color: string, name: string) => {
      const mat = track(new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.7 }));
      const group = new THREE.Group();
      const shaft = new THREE.Mesh(shaftGeo, mat);
      const head = new THREE.Mesh(headGeo, mat);
      group.add(shaft, head);
      const handle = new THREE.Mesh(handleGeo, track(new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.28 })));
      handle.userData.handle = true;
      const tag = new CSS2DObject(label(name, 'v3-name', color));
      root.add(group, handle, tag);
      return {
        handle,
        set(dir: THREE.Vector3, len: number) {
          const L = len * R;
          group.quaternion.setFromUnitVectors(up, dir);
          shaft.scale.set(1, L - 0.24, 1);
          shaft.position.set(0, (L - 0.24) / 2, 0);
          head.position.set(0, L - 0.13, 0);
          handle.position.copy(dir).multiplyScalar(L);
          tag.position.copy(dir).multiplyScalar(L + 0.32);
        },
      };
    };
    const A = mkArrow('#58a8ff', 'A'), B = mkArrow('#ffab3d', 'B');
    A.handle.userData.which = 0;
    B.handle.userData.which = 1;

    // Angle arc (filled sector), projection line and angle label
    const ARC = 0.6, N = 40;
    const arcGeo = track(new THREE.BufferGeometry());
    arcGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array((N + 1) * 3), 3));
    const arcLine = new THREE.Line(arcGeo, track(new THREE.LineBasicMaterial({ color: '#ffd95e' })));
    const fanGeo = track(new THREE.BufferGeometry());
    fanGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 9), 3));
    const fan = new THREE.Mesh(fanGeo, track(new THREE.MeshBasicMaterial({ color: '#ffd95e', transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false })));
    const projGeo = track(new THREE.BufferGeometry());
    projGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
    const proj = new THREE.Line(projGeo, track(new THREE.LineDashedMaterial({ color: '#ffffff', dashSize: 0.08, gapSize: 0.06, transparent: true, opacity: 0.6 })));
    const footGeo = track(new THREE.SphereGeometry(0.045, 12, 12));
    const foot = new THREE.Mesh(footGeo, track(new THREE.MeshBasicMaterial({ color: '#ffffff' })));
    const degEl = label('', 'v3-deg');
    const deg = new CSS2DObject(degEl);
    root.add(arcLine, fan, proj, foot, deg);

    let lastKey = '';
    const da = new THREE.Vector3(), db = new THREE.Vector3(), p = new THREE.Vector3();
    st.onFrame(() => {
      const { a: va, b: vb, lengths: L } = live.current;
      const key = `${va}|${vb}|${L}`;
      if (key === lastKey) return;
      lastKey = key;
      da.set(...va).normalize();
      db.set(...vb).normalize();
      A.set(da, L[0]);
      B.set(db, L[1]);
      const angle = da.angleTo(db);
      const pos = arcGeo.attributes.position as THREE.BufferAttribute;
      const fp = fanGeo.attributes.position as THREE.BufferAttribute;
      const q = new THREE.Quaternion();
      const axis = new THREE.Vector3().crossVectors(da, db);
      if (axis.lengthSq() < 1e-8) axis.set(0, 1, 0).cross(da).normalize(); else axis.normalize();
      for (let i = 0; i <= N; i++) {
        q.setFromAxisAngle(axis, (angle * i) / N);
        p.copy(da).applyQuaternion(q).multiplyScalar(ARC);
        pos.setXYZ(i, p.x, p.y, p.z);
        if (i < N) {
          const nx = new THREE.Vector3().copy(da).applyQuaternion(new THREE.Quaternion().setFromAxisAngle(axis, (angle * (i + 1)) / N)).multiplyScalar(ARC);
          fp.setXYZ(i * 3, 0, 0, 0);
          fp.setXYZ(i * 3 + 1, p.x, p.y, p.z);
          fp.setXYZ(i * 3 + 2, nx.x, nx.y, nx.z);
        }
      }
      pos.needsUpdate = true;
      fp.needsUpdate = true;
      q.setFromAxisAngle(axis, angle / 2);
      deg.position.copy(da).applyQuaternion(q).multiplyScalar(ARC + 0.3);
      degEl.textContent = `${Math.round((angle * 180) / Math.PI)}°`;
      // Projection of B's tip onto A's line: the dot product, drawn.
      const tipB = db.clone().multiplyScalar(L[1] * R);
      const footP = da.clone().multiplyScalar(tipB.dot(da));
      const pp = projGeo.attributes.position as THREE.BufferAttribute;
      pp.setXYZ(0, tipB.x, tipB.y, tipB.z);
      pp.setXYZ(1, footP.x, footP.y, footP.z);
      pp.needsUpdate = true;
      proj.computeLineDistances();
      foot.position.copy(footP);
    });

    // Dragging the tips
    const handles = [A.handle, B.handle];
    let drag: 0 | 1 | null = null;
    const ray = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const onDown = (e: PointerEvent) => {
      const hit = st.pick(e, handles);
      if (!hit) return;
      drag = hit.object.userData.which as 0 | 1;
      st.controls.enabled = false;
      st.canvas.setPointerCapture(e.pointerId);
    };
    const onMove = (e: PointerEvent) => {
      if (drag === null) {
        st.canvas.style.cursor = st.pick(e, handles) ? 'grab' : '';
        return;
      }
      const r = st.canvas.getBoundingClientRect();
      ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, st.camera);
      const len = live.current.lengths[drag] * R;
      // Inverse-rotate into the root group's frame (it sways gently when idle).
      const inv = root.matrixWorld.clone().invert();
      const local = ray.ray.clone().applyMatrix4(inv);
      const target = new THREE.Vector3();
      if (!local.intersectSphere(new THREE.Sphere(new THREE.Vector3(), len), target)) local.closestPointToPoint(new THREE.Vector3(), target);
      if (target.lengthSq() < 1e-6) return;
      target.normalize();
      live.current.onChange(drag, [target.x, target.y, target.z]);
    };
    const onUp = () => { drag = null; st.controls.enabled = true; };
    st.canvas.addEventListener('pointerdown', onDown);
    st.canvas.addEventListener('pointermove', onMove);
    st.canvas.addEventListener('pointerup', onUp);

    st.frame({ w: 4.2, d: 4.2, h: 3.6 });
    return () => {
      st.canvas.removeEventListener('pointerdown', onDown);
      st.canvas.removeEventListener('pointermove', onMove);
      st.canvas.removeEventListener('pointerup', onUp);
      st.dispose();
      stageRef.current = null;
    };
  }, []);

  if (failed) return <p className="scene-fallback">3D needs WebGL, which this browser has turned off.</p>;
  return (
    <div className="f3d v3" style={{ height: 'clamp(320px, 34vw, 440px)' }} role="img" aria-label="Two vectors in 3D; drag their tips to change the angle between them">
      <div className="f3d-host" ref={hostRef} />
      <StageControls stage={stageRef} />
      <p className="f3d-hint">Drag a coloured tip to move it · drag elsewhere to rotate</p>
    </div>
  );
}

/* ───────────── 3D map of sentence embeddings ───────────── */

interface CloudProps {
  points: V3[];
  names: string[];
  colors: string[];
  query: V3 | null;
  /** Indices of the points nearest the query (beams are drawn to them). */
  nearest: number[];
  hover: number | null;
  onHover: (i: number | null) => void;
}

/** Sentences as glowing points in 3D (PCA of the 384-d vectors); the query appears with beams to its nearest sentences. */
export function Cloud3D({ points, names, colors, query, nearest, hover, onHover }: CloudProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  const live = useRef({ query, nearest, hover, onHover });
  live.current = { query, nearest, hover, onHover };
  const [failed, setFailed] = useState(false);
  const key = points.map((p) => p.join()).join('|') + names.join('|');

  useEffect(() => {
    const host = hostRef.current!;
    const st = createStage(host, { polar: 1.05, azimuth: 0.5, bloom: 0.8, minPolar: 0.05, maxPolar: Math.PI - 0.05 });
    if (!st) { setFailed(true); return; }
    stageRef.current = st;
    const { root, track } = st;

    // Floor grid and a soft bounding cube for orientation
    const grid = new THREE.GridHelper(7, 14, '#3a4170', '#1d2140');
    grid.position.y = -2.4;
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.5;
    track(grid.geometry);
    track(grid.material as THREE.Material);
    root.add(grid);

    const dotGeo = track(new THREE.SphereGeometry(0.13, 24, 24));
    const haloGeo = track(new THREE.SphereGeometry(0.26, 20, 20));
    interface PV { mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; halo: THREE.MeshBasicMaterial; el: HTMLElement; stem: THREE.LineBasicMaterial }
    const pvs: PV[] = [];
    const pickables: THREE.Object3D[] = [];
    points.forEach((p, i) => {
      const color = new THREE.Color(colors[i]);
      const mat = track(new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.8 }));
      const mesh = new THREE.Mesh(dotGeo, mat);
      mesh.position.set(...p);
      mesh.userData.i = i;
      root.add(mesh);
      pickables.push(mesh);
      const halo = track(new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.12, depthWrite: false }));
      mesh.add(new THREE.Mesh(haloGeo, halo));
      // Drop line to the floor, to read height
      const stem = track(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.25 }));
      root.add(new THREE.Line(track(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...p), new THREE.Vector3(p[0], -2.4, p[2])])), stem));
      const el = document.createElement('span');
      el.className = 'c3-label';
      el.style.setProperty('--c', colors[i]);
      const num = document.createElement('b');
      num.textContent = String(i + 1);
      const full = document.createElement('span');
      full.textContent = names[i].length > 34 ? `${names[i].slice(0, 32)}…` : names[i];
      el.append(num, full);
      el.addEventListener('pointerenter', () => live.current.onHover(i));
      el.addEventListener('pointerleave', () => live.current.onHover(null));
      const obj = new CSS2DObject(el);
      obj.position.set(0, 0.22, 0);
      obj.center.set(0, 1);
      mesh.add(obj);
      pvs.push({ mesh, mat, halo, el, stem });
    });

    // Query marker and beams
    const qMat = track(new THREE.MeshBasicMaterial({ color: '#ffffff' }));
    const qMesh = new THREE.Mesh(track(new THREE.OctahedronGeometry(0.2)), qMat);
    const qEl = label('query', 'c3-query');
    qMesh.add(new CSS2DObject(qEl));
    root.add(qMesh);
    const beamMat = track(new THREE.LineDashedMaterial({ color: '#ffffff', dashSize: 0.12, gapSize: 0.08, transparent: true, opacity: 0.7 }));
    const beams = [0, 1].map(() => {
      const g = track(new THREE.BufferGeometry());
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
      const line = new THREE.Line(g, beamMat);
      root.add(line);
      return line;
    });

    const onMove = (e: PointerEvent) => {
      if (st.dragging()) return;
      const hit = st.pick(e, pickables);
      const i = hit ? (hit.object.userData.i as number) : null;
      if (i !== live.current.hover) live.current.onHover(i);
      st.canvas.style.cursor = i !== null ? 'pointer' : '';
    };
    st.canvas.addEventListener('pointermove', onMove);

    st.onFrame((t) => {
      const { query: q, nearest: near, hover: h } = live.current;
      qMesh.visible = !!q;
      qEl.style.display = q ? '' : 'none';
      if (q) {
        qMesh.position.set(...q);
        qMesh.rotation.y = t * 0.8;
        qMesh.rotation.x = t * 0.5;
      }
      beams.forEach((b, k) => {
        const target = near[k];
        b.visible = !!q && target !== undefined;
        if (!b.visible) return;
        const pos = b.geometry.attributes.position as THREE.BufferAttribute;
        pos.setXYZ(0, q![0], q![1], q![2]);
        pos.setXYZ(1, ...points[target]);
        pos.needsUpdate = true;
        b.computeLineDistances();
      });
      pvs.forEach((pv, i) => {
        const hot = h === i, isNear = !!q && near.includes(i);
        const dim = h !== null && !hot;
        pv.mat.emissiveIntensity += ((hot ? 1.6 : isNear ? 1.2 : dim ? 0.25 : 0.8) - pv.mat.emissiveIntensity) * 0.15;
        pv.halo.opacity += ((hot ? 0.35 : isNear ? 0.22 : 0.1) - pv.halo.opacity) * 0.15;
        const s = hot ? 1.35 : 1;
        pv.mesh.scale.setScalar(pv.mesh.scale.x + (s - pv.mesh.scale.x) * 0.2);
        pv.el.classList.toggle('on', hot || isNear);
        pv.el.classList.toggle('dim', dim);
      });
      if (!st.reducedMotion && st.idleFor() > 4000) root.rotation.y += 0.0015;
    });

    st.frame({ w: 5.2, d: 5.2, h: 4.2 });
    return () => {
      st.canvas.removeEventListener('pointermove', onMove);
      st.dispose();
      stageRef.current = null;
    };
    // Rebuild only when the set of points changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  if (failed) return <p className="scene-fallback">3D needs WebGL, which this browser has turned off.</p>;
  return (
    <div className="f3d c3" style={{ height: 380 }} role="img" aria-label="3D map of the sentence embeddings">
      <div className="f3d-host" ref={hostRef} />
      <StageControls stage={stageRef} />
      <p className="f3d-hint">Drag to rotate · hover a point</p>
    </div>
  );
}
