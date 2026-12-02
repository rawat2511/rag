import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { CSS2DObject, CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';
import { LAYERS, LINKS, NODES, type Flow } from './arch';

const BG = '#030305';
const PLATE = { w: 27, d: 10.4, cx: 1.3, cz: 0.1 };
const FLOW_COLOR: Record<Flow, string> = { ingest: '#5fd8e8', query: '#ffd95e', model: '#f277b6' };
const layerY = (id: string) => LAYERS.find((l) => l.id === id)!.y;

interface Props {
  flow: Flow | 'all';
  selected: string | null;
  onSelect: (id: string | null) => void;
}

/** Interactive 3D architecture diagram: three stacked runtime layers, components as blocks, data flowing along curves. */
export function ArchScene({ flow, selected, onSelect }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const state = useRef({ flow, selected, onSelect });
  state.current = { flow, selected, onSelect };
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const host = hostRef.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    } catch {
      setFailed(true);
      return;
    }
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    host.appendChild(renderer.domElement);

    const labels = new CSS2DRenderer();
    labels.domElement.className = 'arch-labels';
    host.appendChild(labels.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(BG);
    scene.fog = new THREE.Fog(BG, 26, 52);
    const camera = new THREE.PerspectiveCamera(36, 2, 0.1, 200);
    const target = new THREE.Vector3(1.6, -0.9, 0);
    const BASE_POSE = new THREE.Vector3(5, 8.2, 31);

    scene.add(new THREE.HemisphereLight('#dfe6ff', '#1a1626', 1.1));
    const sun = new THREE.DirectionalLight('#ffffff', 1.4);
    sun.position.set(6, 12, 10);
    scene.add(sun);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(target);
    controls.enableDamping = true;
    controls.enableZoom = false;
    controls.enablePan = false;
    controls.minPolarAngle = Math.PI * 0.18;
    controls.maxPolarAngle = Math.PI * 0.62;
    let lastInteract = -1e9;
    let dragging = false;
    controls.addEventListener('start', () => { lastInteract = performance.now(); dragging = true; });
    controls.addEventListener('end', () => { lastInteract = performance.now(); dragging = false; });

    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.55, 0.6, 0.78);
    composer.addPass(bloom);
    composer.addPass(new OutputPass());

    const root = new THREE.Group();
    scene.add(root);
    const disposables: { dispose(): void }[] = [];
    const track = <T extends { dispose(): void }>(x: T) => { disposables.push(x); return x; };

    /* ── Layers: glass plates with a faint grid ── */
    for (const layer of LAYERS) {
      const color = new THREE.Color(layer.color);
      const plate = new THREE.Mesh(
        track(new THREE.BoxGeometry(PLATE.w, 0.06, PLATE.d)),
        track(new THREE.MeshStandardMaterial({ color, transparent: true, opacity: 0.05, depthWrite: false, roughness: 0.4 })),
      );
      plate.position.set(PLATE.cx, layer.y - 0.42, PLATE.cz);
      root.add(plate);
      const rim = new THREE.LineSegments(
        track(new THREE.EdgesGeometry(plate.geometry)),
        track(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.45 })),
      );
      rim.position.copy(plate.position);
      root.add(rim);

      const grid: number[] = [];
      const x0 = PLATE.cx - PLATE.w / 2, x1 = PLATE.cx + PLATE.w / 2, z0 = PLATE.cz - PLATE.d / 2, z1 = PLATE.cz + PLATE.d / 2;
      for (let x = x0 + 1.5; x < x1; x += 1.5) grid.push(x, 0, z0, x, 0, z1);
      for (let z = z0 + 1.3; z < z1; z += 1.3) grid.push(x0, 0, z, x1, 0, z);
      const gridGeo = track(new THREE.BufferGeometry());
      gridGeo.setAttribute('position', new THREE.Float32BufferAttribute(grid, 3));
      const gridLines = new THREE.LineSegments(gridGeo, track(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.07 })));
      gridLines.position.y = layer.y - 0.39;
      root.add(gridLines);

      const tag = document.createElement('div');
      tag.className = 'arch-layer-tag';
      tag.style.setProperty('--c', layer.color);
      tag.innerHTML = `<b>${layer.label}</b><small>${layer.sub}</small>`;
      const tagObj = new CSS2DObject(tag);
      tagObj.position.set(x0 + 0.2, layer.y - 0.4, z1);
      tagObj.center.set(0, 0);
      root.add(tagObj);
    }

    let hovered: string | null = null;

    /* ── Component blocks ── */
    const blockGeo = track(new THREE.BoxGeometry(1.9, 0.62, 1.15));
    const blockEdges = track(new THREE.EdgesGeometry(blockGeo));
    const padGeo = track(new THREE.CircleGeometry(1.25, 40));
    interface NodeView { id: string; mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; rim: THREE.LineBasicMaterial; pad: THREE.MeshBasicMaterial; label: HTMLButtonElement; pos: THREE.Vector3 }
    const nodeViews = new Map<string, NodeView>();
    const pickables: THREE.Object3D[] = [];

    for (const n of NODES) {
      const color = new THREE.Color(n.color);
      const pos = new THREE.Vector3(n.x, layerY(n.layer), n.z);
      const mat = track(new THREE.MeshStandardMaterial({ color: '#141824', emissive: color, emissiveIntensity: 0.35, roughness: 0.35, metalness: 0.3 }));
      const mesh = new THREE.Mesh(blockGeo, mat);
      mesh.position.copy(pos);
      mesh.userData.id = n.id;
      root.add(mesh);
      pickables.push(mesh);
      const rim = track(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9 }));
      mesh.add(new THREE.LineSegments(blockEdges, rim));
      const pad = track(new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.12, depthWrite: false }));
      const padMesh = new THREE.Mesh(padGeo, pad);
      padMesh.rotation.x = -Math.PI / 2;
      padMesh.position.set(pos.x, pos.y - 0.38, pos.z);
      root.add(padMesh);

      const label = document.createElement('button');
      label.type = 'button';
      label.className = 'arch-label';
      label.style.setProperty('--c', n.color);
      label.innerHTML = `<b>${n.label}</b><small>${n.tech}</small>`;
      label.addEventListener('click', (e) => { e.stopPropagation(); state.current.onSelect(state.current.selected === n.id ? null : n.id); });
      label.addEventListener('pointerenter', () => { hovered = n.id; });
      label.addEventListener('pointerleave', () => { if (hovered === n.id) hovered = null; });
      const obj = new CSS2DObject(label);
      obj.position.set(0, 0.62, 0);
      obj.center.set(0.5, 1);
      mesh.add(obj);
      nodeViews.set(n.id, { id: n.id, mesh, mat, rim, pad, label, pos });
    }

    /* ── Links: curved tubes with particles flowing along them ── */
    const particleGeo = track(new THREE.SphereGeometry(0.075, 12, 12));
    interface LinkView { flow: Flow; from: string; to: string; curve: THREE.CubicBezierCurve3; mat: THREE.MeshBasicMaterial; dots: THREE.Mesh[]; dotMat: THREE.MeshBasicMaterial; speed: number; length: number }
    const linkViews: LinkView[] = [];
    for (const l of LINKS) {
      const a = nodeViews.get(l.from)!.pos, b = nodeViews.get(l.to)!.pos;
      const sameLayer = Math.abs(a.y - b.y) < 0.01;
      const shift = l.flow === 'query' ? 0.32 : l.flow === 'model' ? -0.2 : 0;
      let curve: THREE.CubicBezierCurve3;
      if (sameLayer) {
        const start = a.clone().add(new THREE.Vector3(0, 0.1, shift));
        const end = b.clone().add(new THREE.Vector3(0, 0.1, shift));
        const lift = 0.7 + a.distanceTo(b) * 0.06;
        curve = new THREE.CubicBezierCurve3(start, start.clone().lerp(end, 0.25).setY(a.y + lift), start.clone().lerp(end, 0.75).setY(a.y + lift), end);
      } else {
        const down = b.y < a.y;
        const start = a.clone().add(new THREE.Vector3(shift, down ? -0.31 : 0.31, 0));
        const end = b.clone().add(new THREE.Vector3(shift, down ? 0.31 : -0.31, 0));
        const mid = (end.y - start.y) * 0.55;
        curve = new THREE.CubicBezierCurve3(start, start.clone().add(new THREE.Vector3(0, mid, 0)), end.clone().add(new THREE.Vector3(0, -mid, 0)), end);
      }
      const color = new THREE.Color(FLOW_COLOR[l.flow]);
      const mat = track(new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.45, depthWrite: false }));
      const tube = new THREE.Mesh(track(new THREE.TubeGeometry(curve, 64, l.flow === 'model' ? 0.018 : 0.028, 8, false)), mat);
      root.add(tube);
      const dotMat = track(new THREE.MeshBasicMaterial({ color: color.clone().multiplyScalar(1.6), transparent: true }));
      const length = curve.getLength();
      const count = Math.max(2, Math.round(length / 2.2));
      const dots: THREE.Mesh[] = [];
      for (let i = 0; i < count; i++) {
        const dot = new THREE.Mesh(particleGeo, dotMat);
        dot.userData.offset = i / count;
        root.add(dot);
        dots.push(dot);
      }
      linkViews.push({ flow: l.flow, from: l.from, to: l.to, curve, mat, dots, dotMat, speed: l.flow === 'model' ? 0.06 : 0.11, length });
    }

    /* ── Picking on the 3D blocks too ── */
    const ray = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    let downAt = { x: 0, y: 0 };
    const pick = (e: PointerEvent) => {
      const r = renderer.domElement.getBoundingClientRect();
      ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ndc, camera);
      return (ray.intersectObjects(pickables, false)[0]?.object.userData.id as string | undefined) ?? null;
    };
    const onMove = (e: PointerEvent) => {
      if (dragging) return;
      hovered = pick(e);
      renderer.domElement.style.cursor = hovered ? 'pointer' : 'grab';
    };
    const onDown = (e: PointerEvent) => { downAt = { x: e.clientX, y: e.clientY }; };
    const onUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) > 5) return;
      const id = pick(e);
      state.current.onSelect(id && id !== state.current.selected ? id : null);
    };
    renderer.domElement.addEventListener('pointermove', onMove);
    renderer.domElement.addEventListener('pointerdown', onDown);
    renderer.domElement.addEventListener('pointerup', onUp);

    /* ── Sizing ── */
    let width = 0, height = 0;
    const resize = () => {
      width = host.clientWidth;
      height = host.clientHeight;
      if (!width || !height) return;
      renderer.setSize(width, height);
      labels.setSize(width, height);
      composer.setSize(width, height);
      bloom.resolution.set(width / 2, height / 2);
      camera.aspect = width / height;
      // Keep the whole 27-unit-wide stack in view on narrow screens.
      const fit = Math.max(1, 1.85 / camera.aspect);
      camera.position.copy(target).add(BASE_POSE.clone().sub(target).multiplyScalar(fit));
      camera.updateProjectionMatrix();
      host.classList.toggle('arch-compact', width < 760);
    };
    const ro = new ResizeObserver(resize);
    ro.observe(host);
    resize();

    let visible = true;
    const io = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; });
    io.observe(host);

    /* ── Frame loop ── */
    const tmp = new THREE.Vector3();
    const t0 = performance.now();
    let raf = 0;
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      if (!visible) return;
      const t = (now - t0) / 1000;
      const { flow: f, selected: sel } = state.current;
      const focus = hovered ?? sel;

      const activeNodes = new Set<string>();
      for (const lv of linkViews) {
        const inFlow = f === 'all' || lv.flow === f;
        const touches = !focus || lv.from === focus || lv.to === focus;
        const on = inFlow && touches;
        if (on) { activeNodes.add(lv.from); activeNodes.add(lv.to); }
        const goal = on ? (focus ? 0.9 : 0.5) : 0.05;
        lv.mat.opacity += (goal - lv.mat.opacity) * 0.12;
        lv.dotMat.opacity += ((on ? 1 : 0) - lv.dotMat.opacity) * 0.15;
        for (const dot of lv.dots) {
          dot.visible = lv.dotMat.opacity > 0.02;
          if (!dot.visible) continue;
          const p = reducedMotion ? dot.userData.offset : (t * lv.speed * (9 / lv.length) + dot.userData.offset) % 1;
          lv.curve.getPointAt(p, tmp);
          dot.position.copy(tmp);
        }
      }
      if (focus) activeNodes.add(focus);
      const anyFilter = f !== 'all' || focus;

      for (const nv of nodeViews.values()) {
        const lit = !anyFilter || activeNodes.has(nv.id);
        const isFocus = nv.id === focus;
        const goal = isFocus ? 1.1 : lit ? 0.38 : 0.04;
        nv.mat.emissiveIntensity += (goal - nv.mat.emissiveIntensity) * 0.12;
        nv.rim.opacity += ((lit ? 0.95 : 0.18) - nv.rim.opacity) * 0.12;
        nv.pad.opacity += ((isFocus ? 0.35 : lit ? 0.12 : 0.02) - nv.pad.opacity) * 0.12;
        const s = isFocus && !reducedMotion ? 1 + Math.sin(t * 4) * 0.03 + 0.05 : 1;
        nv.mesh.scale.setScalar(s);
        nv.label.classList.toggle('dim', !lit);
        nv.label.classList.toggle('on', nv.id === sel);
      }

      // Gentle sway until the visitor takes over the camera.
      if (!reducedMotion && now - lastInteract > 5000) root.rotation.y += (Math.sin(t * 0.18) * 0.16 - root.rotation.y) * 0.02;

      controls.update();
      composer.render();
      labels.render(scene, camera);
    };
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
      controls.dispose();
      composer.dispose();
      for (const d of disposables) d.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      labels.domElement.remove();
    };
  }, []);

  return (
    <div className="arch-scene" ref={hostRef}>
      {failed && <p className="scene-fallback">3D needs WebGL, which this browser has turned off. The tables below list the same architecture.</p>}
    </div>
  );
}

