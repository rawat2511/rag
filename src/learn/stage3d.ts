import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';

/**
 * Shared three.js plumbing for the lesson diagrams: renderer, HTML label layer, orbit camera,
 * soft bloom, resizing, pausing when off screen, and clean disposal.
 */
export interface Stage {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  renderer: THREE.WebGLRenderer;
  controls: OrbitControls;
  root: THREE.Group;
  canvas: HTMLCanvasElement;
  reducedMotion: boolean;
  /** Register a GPU resource so it is freed on dispose. */
  track<T extends { dispose(): void }>(x: T): T;
  /** Called every rendered frame with elapsed seconds. */
  onFrame(cb: (t: number) => void): void;
  /** Called when the stage changes size (before the camera is re-placed). */
  onResize(cb: (width: number, height: number) => void): void;
  /** Frame the camera on a box of the given width (x), depth (z) and height (y) around `center`. */
  frame(size: { w: number; d: number; h?: number }, center?: THREE.Vector3): void;
  zoom(factor: number): void;
  resetView(): void;
  /** Milliseconds since the visitor last dragged the camera. */
  idleFor(): number;
  /** Raycast a pointer event against objects; returns the first hit. */
  pick(e: { clientX: number; clientY: number }, objects: THREE.Object3D[]): THREE.Intersection | null;
  /** True while the camera is being dragged. */
  dragging(): boolean;
  dispose(): void;
}

interface Options {
  fov?: number;
  /** Camera angle down from vertical, in radians (0 = straight down). */
  polar?: number;
  /** Camera rotation around the vertical axis, in radians. */
  azimuth?: number;
  bloom?: number;
  background?: string;
  minPolar?: number;
  maxPolar?: number;
  azimuthRange?: number;
}

export function createStage(host: HTMLElement, opts: Options = {}): Stage | null {
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  } catch {
    return null;
  }
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.domElement.className = 's3d-canvas';
  host.appendChild(renderer.domElement);

  const labels = new CSS2DRenderer();
  labels.domElement.className = 's3d-labels';
  host.appendChild(labels.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(opts.background ?? '#05060a');
  const camera = new THREE.PerspectiveCamera(opts.fov ?? 34, 2, 0.1, 400);
  scene.add(new THREE.HemisphereLight('#e2e8ff', '#1a1626', 1.15));
  const sun = new THREE.DirectionalLight('#ffffff', 1.3);
  sun.position.set(6, 14, 10);
  scene.add(sun);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.enableZoom = false; // wheel scrolls the page; the +/− buttons zoom instead
  controls.enablePan = false;
  controls.minPolarAngle = opts.minPolar ?? 0.12;
  controls.maxPolarAngle = opts.maxPolar ?? 1.32;
  const az = opts.azimuth ?? 0;
  if (opts.azimuthRange !== undefined) {
    controls.minAzimuthAngle = az - opts.azimuthRange;
    controls.maxAzimuthAngle = az + opts.azimuthRange;
  }
  let lastInteract = -1e9;
  let isDragging = false;
  controls.addEventListener('start', () => { isDragging = true; lastInteract = performance.now(); });
  controls.addEventListener('end', () => { isDragging = false; lastInteract = performance.now(); });

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), opts.bloom ?? 0.5, 0.55, 0.8);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const root = new THREE.Group();
  scene.add(root);
  const disposables: { dispose(): void }[] = [];
  const track = <T extends { dispose(): void }>(x: T) => { disposables.push(x); return x; };
  const frameCbs: ((t: number) => void)[] = [];
  const resizeCbs: ((w: number, h: number) => void)[] = [];

  // Camera framing
  let framed = { w: 10, d: 6, h: 1, center: new THREE.Vector3() };
  let zoomFactor = 1;
  const polar = opts.polar ?? 0.95;
  const place = () => {
    const { w, d, h, center } = framed;
    const vfov = (camera.fov * Math.PI) / 180;
    const hfov = 2 * Math.atan(Math.tan(vfov / 2) * camera.aspect);
    const screenH = d * Math.cos(polar) + h * Math.sin(polar);
    const dist = Math.max((w / 2) / Math.tan(hfov / 2), (screenH / 2) / Math.tan(vfov / 2)) * 1.12 * zoomFactor;
    const dir = new THREE.Vector3(Math.sin(polar) * Math.sin(az), Math.cos(polar), Math.sin(polar) * Math.cos(az));
    controls.target.copy(center);
    camera.position.copy(center).addScaledVector(dir, dist + d * 0.25);
    camera.updateProjectionMatrix();
    controls.update();
  };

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
    for (const cb of resizeCbs) cb(width, height);
    place();
  };
  const ro = new ResizeObserver(resize);
  ro.observe(host);

  let visible = true;
  const io = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; });
  io.observe(host);

  const ray = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const pick = (e: { clientX: number; clientY: number }, objects: THREE.Object3D[]) => {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    return ray.intersectObjects(objects, false)[0] ?? null;
  };

  const t0 = performance.now();
  let raf = 0;
  const loop = (now: number) => {
    raf = requestAnimationFrame(loop);
    if (!visible || !width) return;
    const t = (now - t0) / 1000;
    for (const cb of frameCbs) cb(t);
    controls.update();
    composer.render();
    labels.render(scene, camera);
  };
  raf = requestAnimationFrame(loop);

  return {
    scene, camera, renderer, controls, root, canvas: renderer.domElement, reducedMotion, track,
    onFrame: (cb) => { frameCbs.push(cb); },
    onResize: (cb) => { resizeCbs.push(cb); },
    frame: (size, center) => { framed = { w: size.w, d: size.d, h: size.h ?? 1, center: center ?? new THREE.Vector3() }; if (width) place(); else resize(); },
    zoom: (f) => {
      zoomFactor = Math.min(2.2, Math.max(0.35, zoomFactor * f));
      const dir = camera.position.clone().sub(controls.target);
      dir.setLength(dir.length() * f);
      camera.position.copy(controls.target).add(dir);
    },
    resetView: () => { zoomFactor = 1; root.rotation.set(0, (root.userData.base as number) ?? 0, 0); place(); },
    idleFor: () => performance.now() - lastInteract,
    pick,
    dragging: () => isDragging,
    dispose: () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
      controls.dispose();
      composer.dispose();
      for (const d of disposables) d.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      labels.domElement.remove();
    },
  };
}
