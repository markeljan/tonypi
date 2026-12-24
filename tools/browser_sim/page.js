// The page around tony.js: the room, what a finger can do to him, and the list of his moves.
import * as THREE from "./three.module.min.js";
import { OrbitControls } from "./OrbitControls.js";
import { Tony, anyWorld } from "./tony.js";

const $ = (id) => document.getElementById(id);
const css = (name) => { $("says").style.setProperty("outline-color", `var(${name})`); return getComputedStyle($("says")).outlineColor; };  // as rgb()
const CALLED = { push_ups: "push-ups", lie_down_front: "lie down on his front", get_up_back: "get up from his back", get_up_front: "get up from his front",
  get_up_kneeling: "get up from his knees", get_up_sitting: "get up from his seat" };
const words = (name) => CALLED[name] || (/^\d+$/.test(name) ? `dance ${name}` : name.replaceAll("_", " ").replace(/^on (\w+) leg/, "on his $1 leg")
  .replace(/(\d)(cm|s)$/, "$1 $2").replace(/(\d)deg$/, "$1°").replace(/(\d)x$/, "$1 times"));
const title = (text) => text[0].toUpperCase() + text.slice(1);
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const GROUPS = [["greet", "Say hello"], ["feeling", "Show a feeling"], ["fun", "Have fun"], ["pose", "Pose"], ["walk", "Walk"],
  ["dreamed", "Dreamed up by himself"], ["point", "Point"], ["talk", "While he talks"], ["rest", "Down to the floor"], ["recover", "Get up"],
  ["legs", "Legs"], ["arms", "Arms"], ["original", "Hiwonder's 116"]];
const ABOUT = {
  original: () => "The recordings he came with. A number says in how many of 24 worlds he ends on his feet, where it is not nearly all.",
  dreamed: (facts) => `He varied his moves ${facts.dreamed.toLocaleString("en")} times in his head. This is the farthest he got with each, and it works on other floors too.` };
const COUNT = { walk: 4 };  // steps at a tap
const HINT = "Push him with a tap, pull him by a hand, or tap the rug and he walks there.";
const FELL_DEG = 30;
const PUSH_N = 15;  // a tap rocks him by about 10 degrees; two in a row can tip him over

function say(text, more = "") { $("says").textContent = text; $("more").textContent = more; }

// ---- everything he is made of -------------------------------------------------------------------------------------

let loaded = 0;
async function get(name, json = true) {
  const answer = await fetch(name);
  if (!answer.ok) throw new Error(`${name}: ${answer.status}`);
  const parts = [], reader = answer.body.getReader();
  for (let got; !(got = await reader.read()).done;) { parts.push(got.value); $("loading").value = loaded += got.value.length; }
  const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  parts.reduce((at, p) => (all.set(p, at), at + p.length), 0);
  return json ? JSON.parse(new TextDecoder().decode(all)) : all;
}

async function wake() {
  const [engine, wasm, body, facts, rows, looks] = await Promise.all([import("./mujoco.js"), get("mujoco.wasm", false), get("body.json"),
    get("facts.json"), get("moves.json"), get("looks.json")]);
  say("Tony wakes up", "His joints find their place.");
  const mj = await engine.default({ instantiateWasm: (needs, done) => {
    WebAssembly.instantiate(wasm, needs).then(({ instance, module }) => done(instance, module), (e) => trouble(e));
    return {};
  } });
  const files = new mj.MjVFS();
  files.addBuffer("tony.mjb", decode(body.mjb, Uint8Array));
  return { mj, model: mj.MjModel.from_binary_path("tony.mjb", files), facts, rows, looks };
}

function trouble(e) {
  console.error(e);
  $("loading").hidden = true;
  say("He does not wake up here", `This browser could not start his simulator (${e.message || e}). A current Safari, Chrome or Firefox can.`);
}

// ---- the room -----------------------------------------------------------------------------------------------------

function room(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.NeutralToneMapping;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(36, 1, 0.02, 30), stage = new THREE.Group();
  camera.up.set(0, 0, 1);  // before the controls: they turn around it
  camera.position.set(0.42, -1.12, 0.44);
  const controls = new OrbitControls(camera, canvas);
  Object.assign(controls, { enablePan: false, enableDamping: true, dampingFactor: 0.08, minDistance: 0.35, maxDistance: 4, maxPolarAngle: Math.PI / 2 - 0.03 });
  controls.target.set(0, 0, 0.17);
  controls.keys = {};
  const sun = new THREE.DirectionalLight(0xffffff, 2.4), sky = new THREE.HemisphereLight(0xffffff, 0x7f9896, 1.1);
  sun.position.set(0.8, -0.9, 1.9); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.radius = 5; sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.004;
  const shade = (reach) => { Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 0.4, far: 5 }); sun.shadow.camera.updateProjectionMatrix(); };
  shade(0.6);
  scene.add(stage, sun, sun.target, sky);

  // Soft panels of light around him, only seen as reflections on his brackets.
  const studio = new THREE.Scene(), panel = (x, y, z, w, h, power) => {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(power, power, power), side: THREE.DoubleSide }));
    p.position.set(x, y, z); p.lookAt(0, 0, 0); studio.add(p);
  };
  studio.background = new THREE.Color(0.32, 0.36, 0.37);
  panel(0, 0, 4, 4, 4, 5); panel(4, -3, 1, 2, 4, 3); panel(-4, -2, 1.5, 2, 4, 2); panel(0, 4, 1, 5, 2, 1.5);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(studio, 0.03).texture;
  pmrem.dispose();

  const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.ShadowMaterial({ opacity: 0.2 }));
  floor.receiveShadow = true;
  const rug = rugOf();
  stage.add(floor, rug.mesh);
  let raised = 0;  // by so many pixels he stands higher in the picture, when something covers its lower part
  const resize = () => { const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false); camera.fov = w < h ? 46 : 36; camera.setViewOffset(w, h, 0, raised, w, h); };
  const raise = (pixels) => { raised = pixels; resize(); };
  new ResizeObserver(resize).observe(canvas);
  resize();
  const dark = () => { const t = document.documentElement.dataset.theme; return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; };
  const listeners = [];
  const paint = () => {
    const night = dark();
    scene.background = new THREE.Color(css("--wall")); scene.environmentIntensity = night ? 0.5 : 0.85;
    sky.intensity = night ? 0.45 : 1.1; sun.intensity = night ? 1.7 : 2.4; floor.material.opacity = night ? 0.38 : 0.2;
    rug.paint(); listeners.forEach((f) => f());
  };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);
  new MutationObserver(paint).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  return { renderer, scene, camera, stage, controls, sun, shade, raise, paint, onPaint: (f) => listeners.push(f) };
}

// A round rug with a ring every 10 cm. The last one is as far as his cables reach.
function rugOf() {
  const n = 1536, c = document.createElement("canvas"), g = c.getContext("2d"), R = 0.56, px = n / 2 / R;
  c.width = c.height = n;
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 16;
  const mesh = new THREE.Mesh(new THREE.CircleGeometry(R, 128), new THREE.MeshStandardMaterial({ map, transparent: true, roughness: 1, envMapIntensity: 0.3 }));
  mesh.position.z = 0.0005; mesh.receiveShadow = true;
  const paint = () => {
    g.clearRect(0, 0, n, n); g.fillStyle = css("--rug"); g.beginPath(); g.arc(n / 2, n / 2, n / 2 - 2, 0, 7); g.fill();
    g.strokeStyle = "rgb(255 255 255 / .3)"; g.fillStyle = "rgb(255 255 255 / .72)"; g.textAlign = "center"; g.textBaseline = "middle";
    g.font = "600 40px ui-rounded, 'SF Pro Rounded', Nunito, system-ui, sans-serif";
    for (let r = 1; r <= 5; r++) {
      const at = r / 10 * px;
      g.lineWidth = r === 5 ? 9 : 4; g.setLineDash(r === 5 ? [26, 18] : []);
      const gap = (r === 5 ? 56 : 34) / at;  // room for the number, in front of him
      g.beginPath(); g.arc(n / 2, n / 2, at, Math.PI / 2 + gap, Math.PI / 2 - gap + 2 * Math.PI); g.stroke();
      g.fillText(r === 5 ? "50 cm" : r * 10, n / 2, n / 2 + at);
    }
    map.needsUpdate = true;
  };
  return { mesh, paint };
}

// ---- his looks ----------------------------------------------------------------------------------------------------

function decode(text, Type) {
  const raw = atob(text), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Type(bytes.buffer);
}

function figure(looks, view, copies) {
  const paints = {
    shell: new THREE.MeshStandardMaterial({ roughness: 0.42 }), plate: new THREE.MeshStandardMaterial({ roughness: 0.34, metalness: 0.55 }),
    servo: new THREE.MeshStandardMaterial({ roughness: 0.55 }), horn: new THREE.MeshStandardMaterial({ roughness: 0.4 }),
    lens: new THREE.MeshStandardMaterial({ color: "#070b0e", roughness: 0.08 }) };
  const ghostly = new THREE.MeshStandardMaterial({ transparent: true, roughness: 0.75 });
  const bodies = new Map(), meshes = [], merged = new Map();
  for (const { body, material, corners, normals, faces } of looks) {
    const at = Float32Array.from(decode(corners, Int16Array), (x) => x * 1e-5), up = Float32Array.from(decode(normals, Int8Array), (x) => x / 127);
    const index = decode(faces, Uint16Array);
    if (!bodies.has(body)) { const group = new THREE.Group(); group.userData.body = body; view.stage.add(group); bodies.set(body, group); merged.set(body, []); }
    const mesh = new THREE.Mesh(geometry([[at, up, index]]), paints[material]);
    mesh.castShadow = mesh.receiveShadow = true;
    bodies.get(body).add(mesh); meshes.push(mesh); merged.get(body).push([at, up, index]);
  }
  const ghosts = [...merged].map(([body, pieces]) => {
    const many = new THREE.InstancedMesh(geometry(pieces), ghostly, copies);
    many.userData.body = body; many.frustumCulled = false; many.count = 0; many.castShadow = true; view.stage.add(many);
    many.setColorAt(0, new THREE.Color(1, 1, 1));
    return many;
  });
  const colours = { well: new THREE.Color(), fallen: new THREE.Color() };
  view.onPaint(() => {
    paints.shell.color.set(css("--dream")); paints.plate.color.set("#dfe6ea"); paints.servo.color.set("#2b363c"); paints.horn.color.set("#f3f6f7");
    colours.well.set(css("--dream")).lerp(new THREE.Color(css("--wall")), 0.5); colours.fallen.set("#e2522f");
  });
  const p = new THREE.Vector3(), q = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1), matrix = new THREE.Matrix4();
  const pose = (data, b) => { const x = data.xpos, r = data.xquat;
    p.set(x[3 * b], x[3 * b + 1], x[3 * b + 2]); q.set(r[4 * b + 1], r[4 * b + 2], r[4 * b + 3], r[4 * b]); };
  return { meshes, bodies,
    show(tony) { for (const [b, group] of bodies) { pose(tony.data, b); group.position.copy(p); group.quaternion.copy(q); } },
    haunt(all, share) {
      ghostly.opacity = share; ghostly.transparent = share < 1;
      for (const many of ghosts) {
        many.count = share > 0 ? all.length : 0;
        all.forEach((t, i) => { pose(t.data, many.userData.body); many.setMatrixAt(i, matrix.compose(p, q, one)); many.setColorAt(i, t.fell ? colours.fallen : colours.well); });
        many.instanceMatrix.needsUpdate = many.instanceColor.needsUpdate = true;
      }
    } };
}

function geometry(pieces) {
  const size = pieces.reduce((n, [at]) => n + at.length, 0), at = new Float32Array(size), up = new Float32Array(size), index = [];
  let n = 0;
  for (const [a, u, f] of pieces) { at.set(a, n); up.set(u, n); for (const i of f) index.push(i + n / 3); n += a.length; }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(at, 3)); g.setAttribute("normal", new THREE.BufferAttribute(up, 3)); g.setIndex(index);
  return g;
}

// ---- the list of moves --------------------------------------------------------------------------------------------

const groupOf = (row) => row.raw ? "original" : (GROUPS.find(([tag]) => row.tags.includes(tag)) || ["arms"])[0];

function list(rows, choose, facts) {
  const named = new Map(rows.map((r) => [r.name, r])), sections = new Map();
  for (const [tag, text] of GROUPS) {
    const mine = rows.filter((r) => groupOf(r) === tag && !r.parts && r.name !== "original/0");
    if (!mine.length) continue;
    const ul = document.createElement("ul"), done = new Set();
    for (const row of mine) {
      if (done.has(row.name)) continue;
      const li = document.createElement("li"), pair = pairOf(row.name, named);
      const button = (r, text) => {
        const b = document.createElement("button");
        b.textContent = text; b.dataset.move = r.name; b.title = r.says || ""; b.setAttribute("aria-pressed", "false");
        if (text !== title(words(short(r.name)))) b.setAttribute("aria-label", words(short(r.name)));
        if (r.raw && r.held[0] < 0.9 * r.held[1]) { const s = document.createElement("small"); s.textContent = `${r.held[0]} of ${r.held[1]}`; b.append(s); }
        b.onclick = () => choose(r.name);
        li.append(b); done.add(r.name);
      };
      if (pair) {
        const span = document.createElement("span");
        span.textContent = title(words(short(pair.name))); li.append(span);
        button(named.get(pair.left), "left"); button(named.get(pair.right), "right");
      } else button(row, title(words(short(row.name))));
      ul.append(li);
    }
    const section = document.createElement("section"), h = document.createElement("h2"), tab = document.createElement("button");
    h.textContent = text; section.append(h, ul); $("moves").append(section);
    if (ABOUT[tag]) {
      const p = document.createElement("p");
      p.className = "note"; p.textContent = ABOUT[tag](facts);
      h.after(p);
    }
    tab.textContent = text; tab.onclick = () => open(tag); $("groups").append(tab);
    sections.set(tag, { section, tab });
  }
  function open(tag) {
    for (const [t, { section, tab }] of sections) { section.classList.toggle("on", t === tag); tab.setAttribute("aria-pressed", String(t === tag)); }
    sections.get(tag).tab.scrollIntoView({ inline: "center", block: "nearest", behavior: calm ? "auto" : "smooth" });
  }
  return { open: (tag) => open(tag), press: (name) => document.querySelectorAll("#moves [data-move]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.move === name))) };
}

const short = (name) => name.replace(/^(original\/|pose_|talk_)/, "");
function pairOf(name, named) {
  const other = /left/.test(name) ? name.replace("left", "right") : name.replace("right", "left");
  if (other === name || !named.has(other)) return null;
  const [left, right] = /left/.test(name) ? [name, other] : [other, name];
  return { left, right, name: left.replace(/_?left_?/, (m) => (m.startsWith("_") && m.endsWith("_") ? "_" : "")).replace(/\/$/, "/") };
}

// ---- together -----------------------------------------------------------------------------------------------------

async function main() {
  const view = room($("scene"));
  view.paint(); view.renderer.render(view.scene, view.camera);
  const { mj, model, facts, rows, looks } = await wake(), COPIES = 8;
  const moves = new Map(rows.map((r) => [r.name, r])), body = figure(looks, view, COPIES);
  $("loading").hidden = true;
  $("version").textContent = `Made from version ${facts.made_from.split(" ")[0]} of his programs, ${facts.made_from.split(" ")[1] || ""}. Played side by side, his moves went the same way here as in the lab he uses himself.`;

  // ---- what happens to him ------------------------------------------------------------------------------------------
  let touched = false, news = 0, going = null;
  const note = (text, more) => { news = performance.now(); say(text, more); };
  const HEAR = {
    moves: ({ name }) => {
      menu.press(moves.has(name) ? name : null);
      if (name === "go") return note("He walks there", "");
      if (name === "drive") return note("You steer him", "Arrow keys: up and down walk, left and right turn.");
      const row = moves.get(name);
      note(title(words(short(name))), row.raw ? `One of Hiwonder's own moves. He ends on his feet in ${row.held[0]} of ${row.held[1]} worlds.` : sentence(row.says));
    },
    done: ({ name }) => { menu.press(null); hideMark(); going = null; if (name === "go") note("He is there", ""); },
    falls: () => { menu.press(null); if (!tony.pulled) note("He falls, and lets go", "A soft Tony breaks nothing. He waits until he lies still."); hideMark(); },
    rises: ({ name, tries }) => note(name === "stand" ? "He straightens up" : words(name).replace("get", "He gets"), tries ? `Try number ${tries + 1}.` : ""),
    up: (wish) => note("Back on his feet", wish && moves.has(wish.name) ? `And ${wish.again ? "once more" : "now"}: ${words(short(wish.name))}.` : ""),
    already: (how) => note({ kneeling: "He is on his knees already", sitting: "He sits already", lying: "He lies already" }[how], ""),
    rests: () => {
      const how = tony.posture;
      if (how === "kneeling") note("He rests on his knees", "His motors are off, and both his hands are free: he can wave from here.");
      else if (how === "sitting") note("He sits at ease", "His motors are off. For anything else he gets up first.");
      else if (performance.now() - news > 1200) note("He stands at ease", touched ? "His motors are off. His knees hold him." : HINT);
    },
    lost: () => note("That was too much for the simulator", "He starts over."),
  };
  const tony = new Tony(mj, model, facts, moves, { on: (what, detail) => HEAR[what]?.(detail) });
  const sentence = (text) => text ? `${title(text.split("(")[0].split(";")[0].trim())}.`.replace("..", ".") : "";

  // ---- eight worlds at once -----------------------------------------------------------------------------------------
  // Where the others stand: right of him and behind him as the camera sees it, in metres.
  const ROWS = { wide: [[-0.5, 0.3], [-0.2, 0.4], [0.2, 0.4], [0.5, 0.3], [-0.62, 0.68], [-0.36, 0.78], [0.36, 0.78], [0.62, 0.68]],
    tall: [[-0.25, 0.3], [0.25, 0.3], [-0.42, 0.66], [-0.15, 0.7], [0.15, 0.7], [0.42, 0.66], [-0.3, 1.06], [0.3, 1.06]] };
  const ghosts = { on: false, all: [], alive: false, share: 0, until: 0 };
  function haunt(name, count) {
    if (!ghosts.all.length) for (let i = 0; i < COPIES; i++) ghosts.all.push(new Tony(mj, model, facts, moves, { reflexes: "none" }));
    const { begins, to, tags } = moves.get(name), [x, y] = tony.place, heading = tony.senses.heading;
    const from = local(camera.position), far = Math.hypot(x - from.x, y - from.y) || 1, [bx, by] = [(x - from.x) / far, (y - from.y) / far];
    const rows = view.camera.aspect < 1 ? ROWS.tall : ROWS.wide;
    ghosts.all.forEach((t, i) => {
      const [right, behind] = rows[i];
      t.fell = false; t.world({ ...anyWorld(facts), gravity: tony.v.gravity });
      t.put(begins || "stand", [x + right * by + behind * bx, y - right * bx + behind * by, heading]);
      for (let k = 0; k < 0.4 / t.dt; k++) t.step();  // he comes to rest in that world first, as in the lab
      t.start({ name, count });
    });
    const well = { lying: tags.includes("rest") ? "lie down well" : "do it well", kneeling: "end on their knees", sitting: "sit down well" };
    Object.assign(ghosts, { alive: true, name, until: 0, to, well: well[to] || "end on their feet" });
  }
  function haunted(passed) {
    if (!ghosts.alive) { ghosts.share = Math.max(0, ghosts.share - passed / 0.6); return; }
    ghosts.share = Math.min(1, ghosts.share + passed / 0.3);
    const { to } = ghosts;
    for (const t of ghosts.all) if (!to && !t.fell && t.tilt > 55) { t.fell = true; t.motors(false); t.state = "lying"; }
    if (ghosts.all.some((t) => t.state === "moving")) return;
    ghosts.until += passed;
    if (ghosts.until < 0.8) return;
    for (const t of ghosts.all) t.fell ||= to && to !== "up" ? t.posture !== to : t.tilt > FELL_DEG;
    const well = ghosts.all.filter((t) => !t.fell).length;
    note(`${well === COPIES ? "All eight" : well ? `${well} of 8` : "None of the eight"} ${ghosts.well}`,
      well === COPIES ? "Other floors, weaker servos, crooked joints: it still works." : "Each had another floor, other servos and joints a little off.");
    ghosts.alive = false;
  }

  function choose(name) {
    touched = true;
    ear ||= new AudioContext(); ear.resume();  // a page may make a sound once somebody has pressed something
    const row = moves.get(name), count = COUNT[groupOf(row)] || 1;
    if (tony.doing?.name === name) { tony.stop(); menu.press(null); return note("He stops", ""); }
    if (row.begins && row.begins !== tony.posture) {  // a get-up begins on the floor
      const [x, y] = tony.place;
      tony.put(row.begins, [x, y, tony.senses.heading]);
      tony.start({ name, count: 1 });
    } else tony.play(name, count);
    if (ghosts.on) haunt(name, count);
  }
  const menu = list(rows, choose, facts);
  menu.open("greet");

  // ---- the tunes he dances to ---------------------------------------------------------------------------------------
  // The sound is always where the dance is, so in slow motion it is slow too. A computer that cannot keep up dances in silence.
  const tunes = new Map(), LATE_S = 0.12, AGAIN = 4;
  let ear = null, heard = {};  // what sounds right now: the name, from where in the tune, since when
  get("tunes.json").then(({ rate, sound }) => { for (const name in sound) tunes.set(name, { rate, bytes: decode(sound[name], Uint8Array) }); }).catch(() => {});
  function sounds(name) {
    const tune = tunes.get(name);
    if (!tune.buffer) {  // 8 bits a sample, the quiet ones finer
      const out = (tune.buffer = ear.createBuffer(1, tune.bytes.length, tune.rate)).getChannelData(0);
      tune.bytes.forEach((b, i) => { const v = (b - 128) / 127; out[i] = v * Math.abs(v); });
    }
    return tune.buffer;
  }
  function hush() {
    if (heard.gain) { heard.gain.gain.setTargetAtTime(0, ear.currentTime, 0.04); heard.source.stop(ear.currentTime + 0.3); }
    heard.gain = null;
  }
  function sing() {
    const wish = tony.state === "moving" && tony.begun !== null ? tony.doing : null;
    if (heard.wish !== wish) { hush(); heard = { wish, tries: 0 }; }
    if (!ear || !tunes.has(wish?.name) || heard.tries > AGAIN) return hush();
    const at = (tony.n - tony.begun) * tony.dt, late = heard.gain ? heard.from + (ear.currentTime - heard.since) * heard.pace - at : 9;
    if (Math.abs(late) < LATE_S && heard.pace === pace) return;
    hush();
    const source = ear.createBufferSource(), gain = ear.createGain();
    source.buffer = sounds(wish.name); source.playbackRate.value = pace; gain.gain.value = 0.6;
    source.connect(gain).connect(ear.destination); source.start(0, at);
    Object.assign(heard, { source, gain, pace, from: at, since: ear.currentTime, tries: heard.tries + (heard.pace === pace) });
  }
  document.addEventListener("visibilitychange", () => { document.hidden ? ear?.suspend() : ear?.resume(); });
  get("originals.json").then((more) => {
    const raw = more.map((r) => ({ ...r, raw: 1, tags: [], name: `original/${r.name}` }));
    raw.forEach((r) => moves.set(r.name, r));
    const open = [...$("groups").children].findIndex((b) => b.getAttribute("aria-pressed") === "true");
    $("moves").replaceChildren(); $("groups").replaceChildren();
    Object.assign(menu, list([...rows, ...raw], choose, facts));
    $("groups").children[Math.max(0, open)].click();
  }).catch(() => {});

  // ---- his world ----------------------------------------------------------------------------------------------------
  const SAY = {
    friction: (v) => v < 0.2 ? "ice" : v < 0.6 ? "wood" : v <= 1.1 ? "wool" : "rubber",
    soft: (v) => v < 0.1 ? "a board" : v < 0.6 ? "a thin carpet" : v <= 1.1 ? "a carpet" : v <= 1.8 ? "a deep carpet" : "a mattress",
    slope: (v) => v ? `${Math.abs(v)}° ${v > 0 ? "uphill" : "downhill"}` : "level",
    strength: (v) => `${Math.round(v * 100)} %`, gravity: (v) => Math.abs(v - 0.15) < 0.03 ? "the moon" : Math.abs(v - 0.4) < 0.03 ? "Mars" : v === 1 ? "the earth" : `${Math.round(v * 100)} %` };
  function world(changes, tell = true) {
    tony.world(changes);
    const now = { ...tony.v, slope: tony.v.slope[1] };
    for (const k in SAY) { $(k).value = now[k]; $(`${k}-is`).textContent = SAY[k](k === "slope" ? Math.round(now[k]) : +(+now[k]).toFixed(2)); }
    const g = new THREE.Vector3(...tony.model.opt.gravity).negate().normalize();
    view.stage.quaternion.setFromUnitVectors(g, new THREE.Vector3(0, 0, 1));
    if (tell && tony.limp && !tony.busy) { tony.motors(true); tony.idle = 0; tony.end = tony.n; tony.state = "standing"; }
  }
  for (const k in SAY) $(k).oninput = () => world({ [k]: k === "slope" ? [0, +$(k).value] : +$(k).value });
  $("any").onclick = () => { world(anyWorld(facts)); note("Another world", `He stands on ${SAY.soft(tony.v.soft)} that grips like ${SAY.friction(tony.v.friction)}, his servos have ${SAY.strength(tony.v.strength)} of their strength, and his joints and his sense of balance are a little off.`); };
  $("usual").onclick = () => world({ ...facts.worlds.typical, gravity: 1 });
  world({ ...facts.worlds.typical, gravity: 1 }, false);

  // ---- a finger on the glass ----------------------------------------------------------------------------------------
  const { stage, camera, controls } = view, canvas = $("scene"), ray = new THREE.Raycaster(), spot = new THREE.Vector2(), plane = new THREE.Plane();
  const accent = new THREE.MeshStandardMaterial({ roughness: 0.55 });
  const band = new THREE.Mesh(new THREE.CylinderGeometry(0.0022, 0.0022, 1, 10), accent), knob = new THREE.Mesh(new THREE.SphereGeometry(0.008, 20, 14), accent);
  const mark = new THREE.Mesh(new THREE.RingGeometry(0.018, 0.026, 40), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9 }));
  const balls = facts.body.balls.map(() => { const b = new THREE.Mesh(new THREE.SphereGeometry(facts.body.ball_radius, 40, 28), accent); b.castShadow = true; b.receiveShadow = true; b.visible = false; stage.add(b); return b; });
  band.visible = knob.visible = mark.visible = false; mark.position.z = 0.0012;
  stage.add(band, knob, mark);
  view.onPaint(() => { accent.color.set(css("--ball")); mark.material.color.set(css("--ball")); });
  function hideMark() { mark.visible = false; }
  const aim = (e, dx = 0, dy = 0) => { const r = canvas.getBoundingClientRect();
    spot.set((e.clientX + dx - r.left) / r.width * 2 - 1, 1 - (e.clientY + dy - r.top) / r.height * 2); ray.setFromCamera(spot, camera); };
  function hit(e) {  // a finger is wider than his arm: look around it too
    const near = e.pointerType === "mouse" ? [[0, 0]] : [[0, 0], [12, 0], [-12, 0], [0, 12], [0, -12], [17, 17], [-17, 17], [17, -17], [-17, -17]];
    for (const [dx, dy] of near) { aim(e, dx, dy); const got = ray.intersectObjects(body.meshes, false)[0]; if (got) return got; }
    return null;
  }
  const local = (v) => stage.worldToLocal(v.clone());
  let held = null, down = null;
  canvas.addEventListener("pointerdown", (e) => {
    if (!e.isPrimary) { if (held) drop(); down = null; return; }
    const got = hit(e);
    down = { x: e.clientX, y: e.clientY, t: performance.now(), got };
    if (!got) return;
    controls.enabled = false;
    const part = got.object.parent;
    plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()).negate(), got.point);
    held = { body: part.userData.body, point: part.worldToLocal(got.point.clone()).toArray(), moving: false };
    canvas.setPointerCapture(e.pointerId);
  }, true);
  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerType === "mouse" && !down) canvas.style.cursor = hit(e) ? "grab" : "";
    if (!held) return;
    if (!held.moving && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 6) return;
    if (!held.moving) { held.moving = touched = true; canvas.style.cursor = "grabbing"; note("You have him", "Let go and he finds his feet again."); }
    aim(e);
    const to = ray.ray.intersectPlane(plane, new THREE.Vector3());
    if (!to) return;
    const at = local(to);
    at.z = Math.max(0.005, at.z);
    tony.pull(held.body, held.point, at.toArray());
  });
  function drop() { if (held?.moving) tony.pull(null); held = null; controls.enabled = true; canvas.style.cursor = ""; }
  canvas.addEventListener("pointerup", (e) => {
    const quick = down && performance.now() - down.t < 350 && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 8;
    if (quick && down.got && !held?.moving) {
      touched = true;
      const way = local(ray.ray.direction).toArray(), at = local(down.got.point).toArray(), size = Math.hypot(way[0], way[1]) || 1;
      tony.push(held.body, at, [way[0] / size * PUSH_N, way[1] / size * PUSH_N, 0]);
      if (!tony.busy) note("You push him", "");
    } else if (quick) {
      aim(e);
      const at = new THREE.Vector3(), up = new THREE.Vector3(0, 0, 1).applyQuaternion(stage.quaternion);
      if (ray.ray.intersectPlane(new THREE.Plane(up, 0), at)) {
        const p = local(at);
        if (Math.hypot(p.x - tony.place[0], p.y - tony.place[1]) < 3) { touched = true; mark.position.set(p.x, p.y, 0.0012); mark.visible = true; going = p; tony.goTo(p.x, p.y); if (!tony.busy) hideMark(); }
      }
    }
    drop(); down = null;
  });
  canvas.addEventListener("pointercancel", () => { drop(); down = null; });

  $("ball").onclick = () => {
    touched = true;
    const from = local(camera.position), [x, y] = tony.place, chest = tony.data.xpos.subarray(3 * facts.body.torso, 3 * facts.body.torso + 3);
    const to = [chest[0] + (Math.random() - 0.5) * 0.05, chest[1] + (Math.random() - 0.5) * 0.05, Math.max(0.05, chest[2] - 0.01 + (Math.random() - 0.5) * 0.08)];
    const away = Math.hypot(from.x - x, from.y - y) || 1, start = [x + (from.x - x) / away * 0.75, y + (from.y - y) / away * 0.75, Math.max(0.12, Math.min(0.5, from.z))];
    const g = tony.model.opt.gravity, flight = 0.75 / (5 + Math.random());  // the fastest ones knock him over now and then
    tony.throwBall(start, to.map((v, i) => (v - start[i]) / flight - g[i] * flight / 2));
    thrownAt = performance.now();
  };
  let thrownAt = -1e9, pace = 1;
  const press = (id, on) => $(id).setAttribute("aria-pressed", String(on));
  $("slow").onclick = () => { pace = pace === 1 ? 0.2 : 1; press("slow", pace !== 1); };
  $("many").onclick = () => { ghosts.on = !ghosts.on; press("many", ghosts.on); touched = true; ghosts.alive = false; view.shade(ghosts.on ? 1.3 : 0.6);
    const far = camera.aspect < 1 ? 1.65 : 1.5; zoom = ghosts.on ? far : 1 / far;
    note(ghosts.on ? "Now pick a move" : "Only one of him again", ghosts.on ? "Eight more of him do it too, each in another world. The ones that fall turn red." : ""); };
  $("change").onclick = () => { const show = $("world").hidden; $("world").hidden = !show; $("change").setAttribute("aria-expanded", String(show));
    view.raise(show && $("world").offsetWidth > 0.7 * canvas.clientWidth ? $("world").offsetHeight / 2 : 0); };
  $("again").onclick = () => { tony.put("stand"); ghosts.alive = false; hideMark(); menu.press(null); balls.forEach((b, i) => { b.visible = false; park(i); }); tony.thrown = 0; controls.target.set(0, 0, 0.17); note("From the start", HINT); };
  $("about").onclick = () => $("facts").showModal();
  function park(i) { const b = facts.body.balls[i], m = tony.model;
    m.geom_contype[b.geom] = m.geom_conaffinity[b.geom] = m.body_contype[b.body] = m.body_conaffinity[b.body] = 0; m.body_gravcomp[b.body] = 1;
    tony.data.qpos.set([i, 0, -1, 1, 0, 0, 0], b.q); tony.data.qvel.fill(0, b.v, b.v + 6); }

  // Arrow keys steer him like a toy car.
  const keys = new Set(), { walk_forward, walk_backward } = facts.gaits, KEYS = { ArrowUp: "ahead", ArrowDown: "back", ArrowLeft: "left", ArrowRight: "right" };
  addEventListener("keydown", (e) => {
    if (!KEYS[e.key] || e.altKey || e.ctrlKey || e.metaKey || e.target.closest?.("input, aside, dialog")) return;
    e.preventDefault(); keys.add(KEYS[e.key]); touched = true;
    if (tony.doing?.name !== "drive") tony.drive(() => keys.size && { forward: walk_forward.forward * keys.has("ahead") + walk_backward.forward * keys.has("back"), turn: 15 * (keys.has("left") - keys.has("right")) }); });
  addEventListener("keyup", (e) => keys.delete(KEYS[e.key]));
  addEventListener("blur", () => keys.clear());

  // ---- time ---------------------------------------------------------------------------------------------------------
  let last = performance.now(), owed = 0, cost = 0, zoom = 1;  // zoom: how much further away the camera still wants to go
  const follow = new THREE.Vector3(), eye = new THREE.Vector3(), Y = new THREE.Vector3(0, 1, 0);
  function run(now) {
    requestAnimationFrame(run);
    const passed = Math.min(0.05, (now - last) / 1000) * pace;
    last = now; owed += passed;
    const live = ghosts.alive ? ghosts.all : [], begun = performance.now();
    let steps = Math.floor(owed / tony.dt);
    owed -= steps * tony.dt;
    while (steps-- > 0) {
      tony.step();
      for (const t of live) t.step();
      if (performance.now() - begun > 24) { owed = 0; break; }  // a slow phone: he moves slower, the page stays alive
    }
    cost = 0.95 * cost + 0.05 * (performance.now() - begun);
    haunted(passed); sing();
    show();
  }
  function show() {
    body.show(tony); body.haunt(ghosts.all, ghosts.share);
    const d = tony.data, flying = performance.now() - thrownAt < 700;
    facts.body.balls.forEach((b, i) => { balls[i].visible = d.xpos[3 * b.body + 2] > -0.5 && !!tony.thrown; balls[i].position.set(d.xpos[3 * b.body], d.xpos[3 * b.body + 1], d.xpos[3 * b.body + 2]); });
    eye.copy(camera.position); stage.worldToLocal(eye);
    const ball = tony.thrown && facts.body.balls[tony.thrown - 1].body;
    tony.lookAt(flying ? [0, 1, 2].map((i) => d.xpos[3 * ball + i]) : eye.toArray());
    band.visible = knob.visible = !!tony.pulled?.at;
    if (band.visible) {
      const a = new THREE.Vector3(...tony.pulled.at), b = new THREE.Vector3(...tony.pulled.to), way = b.clone().sub(a);
      band.position.copy(a).addScaledVector(way, 0.5); band.scale.y = Math.max(1e-4, way.length()); band.quaternion.setFromUnitVectors(Y, way.normalize()); knob.position.copy(b);
    }
    if (going && tony.doing?.name === "go") $("more").textContent = `${Math.max(0, Math.round(100 * Math.hypot(going.x - tony.place[0], going.y - tony.place[1])))} cm to go. He takes steps of about 5 cm.`;
    follow.set(tony.place[0], tony.place[1], 0.17); stage.localToWorld(follow);
    if (zoom !== 1) {  // make room for the others, and come back
      const part = Math.abs(zoom - 1) < 0.01 ? zoom : zoom ** 0.08;
      zoom = part === zoom ? 1 : zoom / part;
      camera.position.sub(controls.target).multiplyScalar(part).add(controls.target);
    }
    if (!held) { const before = controls.target.clone(); controls.target.lerp(follow, 0.05); camera.position.add(controls.target).sub(before); }
    view.sun.target.position.copy(controls.target).setZ(0.1); view.sun.position.copy(view.sun.target.position).add(new THREE.Vector3(0.8, -0.9, 1.8));
    controls.update();
    view.renderer.render(view.scene, camera);
  }
  view.paint(); show();
  if (camera.aspect < 1) camera.position.sub(controls.target).multiplyScalar(0.94).add(controls.target);
  note("He stands at ease", HINT);
  setTimeout(() => { if (!touched) tony.play("wave_right"); }, 700);
  requestAnimationFrame((t) => { last = t; run(t); });
  window.tony = { tony, ghosts, view, facts, get cost() { return cost; }, get heard() { return heard; }, get ear() { return ear; } };  // to look inside from the console
}

main().catch(trouble);
