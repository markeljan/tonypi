// What both pages share: talking to the lab, and the 3D picture of the simulated Tony with the real one beside him.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";  // three.js r170 (MIT), vendored for offline LANs

export const $ = (id) => document.getElementById(id);
export const api = async (path, body, method) => {
  const r = await fetch(path, body === undefined && !method ? {} : {
    method: method || "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body ?? {}) });
  const data = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
};
// Names and descriptions of moves come from models: never into the page as HTML.
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

// The lab's events, for as long as the page is open. onEvent gets {event, ...}; onDown when the line breaks.
export function listen(onEvent, onDown) {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  const beat = setInterval(() => ws.readyState === 1 && ws.send("ping"), 15000);
  ws.onmessage = (m) => onEvent(JSON.parse(m.data));
  ws.onclose = () => { clearInterval(beat); onDown(); setTimeout(() => listen(onEvent, onDown), 1500); };
}

// Pictures of one camera, each asked for when the last one has arrived: a slow network gets fewer, not older ones.
export function watch(img, eye, { every = 120, onState = () => {} } = {}) {
  let on = true, seq = 0, shown = null;
  (async () => {
    while (on) {
      let wait = every;
      try {
        const r = await fetch(`/eye/${eye}.jpg?after=${seq}`);
        if (!r.ok) throw new Error((await r.json()).error);
        seq = +r.headers.get("x-seq");
        const url = URL.createObjectURL(await r.blob());
        if (on) img.src = url;
        if (shown) URL.revokeObjectURL(shown);
        shown = url;
        onState(null);
      } catch (e) { onState(e.message); wait = 2000; }
      await new Promise((done) => setTimeout(done, wait));
    }
  })();
  return () => { on = false; };
}

function decode(b64, Type) { const bin = atob(b64); const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i); return new Type(buf.buffer); }

function apply(meshes, poses) {
  meshes.forEach((m, i) => {
    m.visible = !!poses;
    if (!poses) return;
    const o = i * 7;
    m.position.set(poses[o], poses[o + 1], poses[o + 2]);
    m.quaternion.set(poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 3]);
  });
}

// `simulated` and `real` make the material of a part from its own colour.
export function stage(canvas, { simulated, real, eye = [0.7, -0.9, 0.45], target = [0, 0, 0.18] }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
  camera.up.set(0, 0, 1);  // before the controls: they turn around it
  camera.position.set(...eye);
  const controls = new OrbitControls(camera, canvas);
  controls.target.set(...target);
  const parts = { simulated: [], real: [] };
  const resize = () => { const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); };
  new ResizeObserver(resize).observe(canvas);
  (function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
  return { THREE, renderer, scene, camera, controls, parts,
    async load() {
      const payload = await api("/api/meshes"), geos = {};
      for (const [id, m] of Object.entries(payload.meshes)) {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(decode(m.v, Float32Array), 3));
        g.setIndex(new THREE.BufferAttribute(new Uint32Array(decode(m.f, Int32Array)), 1));
        g.computeVertexNormals(); geos[id] = g;
      }
      for (const geom of payload.geoms) for (const [who, material] of [["simulated", simulated], ["real", real]]) {
        const mesh = new THREE.Mesh(geos[geom.mesh], material(new THREE.Color(...geom.rgba.slice(0, 3))));
        mesh.visible = false; scene.add(mesh); parts[who].push(mesh);
      }
    },
    show(frame, { ghost = true, follow = true } = {}) {
      apply(parts.simulated, frame.poses);
      apply(parts.real, ghost ? frame.ghost : null);
      if (follow && parts.simulated.length) {
        const p = parts.simulated[0].position;
        controls.target.lerp(new THREE.Vector3(p.x + target[0], p.y + target[1], target[2]), 0.05);
      }
    } };
}
