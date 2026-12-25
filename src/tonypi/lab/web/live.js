// Looking in on Tony: what he imagines (the simulator) beside what he does (his measured joints), his cameras, and
// every move by name. A move is imagined first; "Do it for real" is a second, separate tap.
import * as THREE from "three";
import { $, api, listen, stage, watch } from "./viewer.js";

const GROUPS = [["own", "Made up by himself"], ["greet", "Say hello"], ["feeling", "Show a feeling"], ["fun", "Have fun"],
  ["point", "Point"], ["walk", "Walk"], ["rest", "Down to the floor"], ["recover", "Get up"], ["legs", "Legs"], ["arms", "Arms"]];
const START = { get_up_back: "on_back", get_up_front: "face_down" };  // everything else is imagined from the stand
const APART = 0.25;  // the real one stands this far to the left of the imagined one, in metres
const FAR = /^(.+)_(\d+)(cm|deg|s|x)$/;  // what he dreamed up: crouch_4cm, on_left_leg_9s, bob_3x
const words = (name) => name.replaceAll("_", " ");

// ---- the room ----------------------------------------------------------------------------------------------------
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const view = stage($("scene"), { eye: [0.52, -1.05, 0.5], target: [APART / 2, 0, 0.17],
  simulated: () => new THREE.MeshStandardMaterial({ color: css("--dream"), transparent: true, opacity: 0.55, roughness: 0.5 }),
  real: (color) => new THREE.MeshStandardMaterial({ color: color.lerp(new THREE.Color(1, 1, 1), 0.45), metalness: 0.1, roughness: 0.55 }) });
const { scene, renderer, camera, controls } = view, eye = camera.position;
const sun = new THREE.DirectionalLight(0xffffff, 2), sky = new THREE.HemisphereLight(0xffffff, 0x8fa3a0, 1.6);
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
sun.position.set(0.7, -1, 1.8); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024); sun.shadow.radius = 6;
Object.assign(sun.shadow.camera, { left: -0.7, right: 0.7, top: 0.7, bottom: -0.7, near: 0.5, far: 4 });
const floor = new THREE.Mesh(new THREE.PlaneGeometry(12, 12), new THREE.ShadowMaterial({ opacity: 0.22 }));
floor.receiveShadow = true;
scene.add(sun, sun.target, sky, floor);
controls.enablePan = false; controls.minDistance = 0.5; controls.maxDistance = 3; controls.maxPolarAngle = Math.PI / 2 - 0.05;

function mat(x, text) {
  const c = document.createElement("canvas"), g = c.getContext("2d"), n = c.width = c.height = 512;
  const paint = () => {
    g.clearRect(0, 0, n, n); g.fillStyle = css("--mat"); g.beginPath(); g.arc(n / 2, n / 2, n / 2 - 2, 0, 7); g.fill();
    g.strokeStyle = "rgb(255 255 255 / .35)"; g.lineWidth = 5; g.beginPath(); g.arc(n / 2, n / 2, n / 2 - 18, 0, 7); g.stroke();
    g.fillStyle = "#fff"; g.font = "600 46px ui-rounded, 'SF Pro Rounded', Nunito, system-ui, sans-serif"; g.textAlign = "center";
    g.fillText(text, n / 2, n - 62); map.needsUpdate = true;
  };
  const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 8;
  const m = new THREE.Mesh(new THREE.CircleGeometry(0.118, 64), new THREE.MeshStandardMaterial({ map, transparent: true, roughness: 1 }));
  m.position.set(x, -0.012, 0.0006); m.receiveShadow = true; scene.add(m);
  paint();
  return { paint, mesh: m };
}
const mats = [mat(0, "in his head"), mat(APART, "for real")];
const light = matchMedia("(prefers-color-scheme: dark)");
function paint() {
  scene.background = new THREE.Color(css("--wall")); sky.intensity = light.matches ? 0.7 : 1.6; sun.intensity = light.matches ? 1.3 : 2;
  mats.forEach((m) => m.paint());
}
light.addEventListener("change", paint); paint();
function frameThem() {  // both fit in, in a tall picture too
  const tall = Math.max(1, 1.15 / (camera.aspect || 1)), from = eye.clone().sub(controls.target).normalize();
  eye.copy(controls.target).addScaledVector(from, 1.12 * tall);
}
let wide = 1;
function follow(ghost) {  // whoever of them walks off: the eye goes along, and steps back when they are far apart
  if (!view.parts.real.length) return;
  const at = controls.target, one = view.parts.simulated[0].position, [x, y] = ghost ? view.parts.real[0].position : [one.x + APART, one.y];
  const step = new THREE.Vector3((one.x + x) / 2 - at.x, (one.y + y) / 2 - at.y, 0).multiplyScalar(0.05);
  for (const v of [at, eye, sun.position, sun.target.position]) v.add(step);
  const by = 1 + (Math.max(1, 0.4 + 1.5 * Math.hypot(x - one.x, y - one.y)) / wide - 1) * 0.05;
  wide *= by; eye.sub(at).multiplyScalar(by).add(at);
}
let lifted = 0;
function lift() {  // the card at the bottom would hide their feet
  const { clientWidth: w, clientHeight: h } = $("scene"), to = $("verdict").offsetHeight * 0.4;
  lifted = Math.abs(to - lifted) < 0.5 ? to : lifted + (to - lifted) * 0.2;
  camera.setViewOffset(w, h, 0, lifted, w, h);
  if (lifted !== to) requestAnimationFrame(lift);
}
const covers = new ResizeObserver(lift);

// ---- what he does -------------------------------------------------------------------------------------------------
let state = null, doing = null, news = null, body = false;
const DOWN = { lying: "He is lying down.", kneeling: "He is on his knees, with both hands free.", sitting: "He is sitting on the floor." };
const NEWS = {
  moving: (e) => { doing = words(e.move); return null; },
  moved: (e) => { doing = null; return e.result === "done" ? null : e.result === "failed" ? `${words(e.move)} did not work out. ${e.error || ""}` : null; },
  dreaming: (e) => e.state === "thinking" ? `He is daydreaming${e.about ? ` about ${words(e.about)}` : ""}.` : null,
  dreamed: (e) => `He made up a new move: ${e.says}.`,
  practising: (e) => e.state === "rests" ? `He rests. "${e.why}."` : e.state === "begins" ? "He practises what he has dreamed."
    : e.state === "waits" ? "He dreams up something new to practise." : null,
  practised: (e) => `${e.says}: ${e.worked ? "it works" : e.gone ? "it does not work, he gives it up" : "it did not work yet"}. That was ${e.n} of ${e.of}.`,
  falling: () => "He is falling.", fell: (e) => `He fell, and gets up. "${e.text}"`, recovered: () => "He is on his feet again.",
  warn: (e) => e.text, foreseen: (e) => `He expects to fall in ${e.in_s} s.` };

function describe() {
  const s = state;
  body = !!s;
  $("says").textContent = !s ? "Only his imagination is here. His body is not answering."
    : s.stop_latched ? "He was told to stop, and stays put."
    : doing ? `He does it: ${doing}.` : s.busy ? "He is moving."
    : news || DOWN[s.posture] || (s.torque_on ? "He is standing." : "He is standing at ease.");
  const hot = s?.hottest?.[2], volts = s?.battery_mv / 1000;
  $("vitals").textContent = !s ? "" : `Battery ${volts.toFixed(1)} V${volts < 11.1 ? ", time to charge" : ""}. Warmest joint ${hot ?? "?"} °C${hot >= 70 ? ", he rests until it is below 70" : ""}.`;
  $("stop").textContent = s?.stop_latched ? "Let him move" : "Stop";
  $("stop").classList.toggle("again", !!s?.stop_latched);
  mats[1].mesh.visible = body;
}
let forget = null;
function onEvent(e) {
  if (e.event === "frame") { view.show(e, { follow: false }); return follow(e.ghost); }
  if (e.event === "robot") state = e.state || null;
  else if (e.event === "recorded") return lately();
  else if (NEWS[e.event]) { news = NEWS[e.event](e); clearTimeout(forget); forget = setTimeout(() => { news = null; describe(); }, 8000); }
  else return;
  if (e.event === "practising" && (e.state === "over" || e.state === "waits")) {
    tell(`He tried ${e.tried} moves and ${e.worked} worked. "${e.why}."${e.state === "waits" ? " Every ten minutes he goes on with what is new, until you stop him." : ""}`);
    api("/api/can").then((can) => shelf(can.moves));
  }
  describe();
}
$("stop").onclick = () => api(state?.stop_latched ? "/api/unlatch" : "/api/stop", {})
  .then(() => { if (state) state.stop_latched = !state.stop_latched; describe(); }).catch((e) => tell(e.message));

// ---- moves --------------------------------------------------------------------------------------------------------
let picked = null, turn = 0;
function tell(text, offer = false) {
  $("verdict").hidden = !text; $("outcome").textContent = (text || "").replace(/^\w*Error: /, ""); $("real").hidden = !offer; $("real").disabled = false;
}
function went({ forward_m: ahead, left_m: left, yaw_deg: turn }) {  // of a walk
  if (ahead === undefined) return "";
  if (Math.abs(turn) > 10) return `, and turns him ${Math.round(Math.abs(turn))}° to the ${turn > 0 ? "left" : "right"}`;
  const [m, way] = Math.abs(ahead) > Math.abs(left) ? [ahead, ahead > 0 ? "forward" : "back"] : [left, `to the ${left > 0 ? "left" : "right"}`];
  return Math.abs(m) < 0.03 ? "" : `, and takes him ${Math.round(Math.abs(m) * 100)} cm ${way}`;
}
function pick(move, button) {
  document.querySelectorAll(".shelf [aria-pressed=true]").forEach((b) => b.setAttribute("aria-pressed", "false"));
  button?.setAttribute("aria-pressed", "true"); picked = move;
  return ++turn;
}
async function imagine(move, button) {
  const mine = pick(move, button);
  tell(`He imagines it: ${words(move.name)}`);
  try {
    const r = await api("/api/simulate", { name: move.name, start: START[move.name] || "stand", count: move.count }), lean = Math.round(r.metrics?.max_tilt_deg ?? 0);
    if (mine !== turn) return;
    if (!r.passed) return tell(`In his head it goes wrong: ${r.verdict}.`);
    move.lean = lean;
    tell(START[move.name] ? "In his head it works." : `In his head it works${went(r.metrics)}. He leans ${lean}° at most.`, body && !move.why);
    if (move.why && body) $("outcome").textContent += ` For real he may not: ${move.why}.`;
  } catch (e) { if (mine === turn) tell(e.message); }
}
$("real").onclick = async () => {
  const move = picked, mine = ++turn;
  $("real").disabled = true; $("outcome").textContent = `For real: ${words(move.name)}`;
  if (move === AROUND) return lookAround(mine);
  if (move === BACK) return goBack(mine);
  if (move === PRACTISE || move === ALWAYS) return api("/api/practise", { keep_on: move === ALWAYS }).then(() => tell("")).catch((e) => tell(e.message));
  try {
    const { job, why } = await api("/api/do", { move: move.name, count: move.count });
    if (mine !== turn) return;
    if (!job) return tell(`From where he is now it would not work: ${why}`);
    const leaned = move.lean === undefined ? "" : ` He leaned ${Math.round(job.max_tilt_deg)}°, in his head it was ${move.lean}°.`;
    tell(job.state === "done" ? `Done.${leaned}` : job.state === "cancelled" ? "He was stopped on the way." : `It did not work out. ${job.error || ""}`, job.state === "done");
  } catch (e) { if (mine === turn) tell(e.message); }
};

// What his body really did, once more, beside what he had imagined.
const when = (t) => new Date(t * 1000).toLocaleString([], { hour: "numeric", minute: "2-digit", ...(Date.now() / 1000 - t > 43200 && { weekday: "short" }) });
const called = (m) => m.move === "idle" ? "standing still" : words(m.move);
async function lately() {
  const { moves } = await api("/api/again");
  $("again").hidden = !moves.length;
  $("again").querySelector("ul").replaceChildren(...moves.map((m) => {
    const item = document.createElement("li"), b = document.createElement("button"), time = document.createElement("time");
    time.textContent = when(m.t) + (m.fell ? ", he fell" : ""); b.append(time, called(m)); b.onclick = () => again(m, b);
    item.className = m.fell ? "fell" : ""; item.append(b);
    return item;
  }));
}
async function again(m, button) {
  const mine = pick(null, button), what = `${when(m.t)}, ${called(m)}`;
  tell(what);
  try {
    const { text, imagined } = await api("/api/again", { name: m.name });
    if (mine === turn && (text || !imagined)) tell(text ? `"${text}"` : `${what}. He did it without imagining it first.`);
  } catch (e) { if (mine === turn) tell(e.message); }
}

// His head turns, or all of him while his neck may not; what he saw is one wide picture.
const AROUND = { name: "look around" };
$("around").onclick = () => {
  pick(AROUND);
  tell(body ? "He turns his head to the left, to the right and back, which takes about 10 seconds." : "His body is not answering.", body);
};
async function lookAround(mine) {
  try {
    const { photo, why } = await api("/api/around", {}), box = $("wide"), img = box.querySelector("img");
    if (mine === turn) tell("");
    img.onload = () => { const pan = img.parentElement; pan.scrollLeft = (pan.scrollWidth - pan.clientWidth) / 2; };
    img.src = `/desk/pictures/${photo}`;
    box.querySelector("p").textContent = `${why ? `He did not see everything: ${why}. ` : ""}You find it again under "Pictures and clips".`;
    box.showModal();
  } catch (e) { if (mine === turn) tell(e.message); }
}

// Where his cables were laid out, or somebody set him down.
const BACK = { name: "go back" };
function backToHisPlace() {
  const { away_cm: away, turned_deg: turned } = state?.tether || {}, off = away > 3 || Math.abs(turned) > 9;
  pick(BACK);
  tell(!body ? "His body is not answering." : !off ? "He is on his place."
    : `He stands about ${away} cm from his place${Math.abs(turned) > 9 ? `, turned ${Math.abs(turned)}° to the ${turned > 0 ? "left" : "right"}` : ""}. The way back takes up to two minutes.`, body && off);
}
async function goBack(mine) {
  try {
    const { there, why } = await api("/api/back", {});
    if (mine === turn) tell(there ? "He is back on his place." : `He did not get there: ${why}.`);
  } catch (e) { if (mine === turn) tell(e.message); }
}

// What he has only dreamed so far, done by his body: one round of it, or one after the other.
const PRACTISE = { name: "practise" }, ALWAYS = { name: "keep practising" };
async function practise(how) {
  const mine = pick(how), { moves, minutes } = await api("/api/practise");
  if (mine !== turn) return;
  tell(!body ? "His body is not answering."
    : how === ALWAYS ? "He does for real what he has only dreamed so far, and every ten minutes what he has dreamed since. He keeps on until you stop him, until ten in the evening, or until he has fallen six times."
    : !moves.length ? "His body has done all he dreamed up. He needs new dreams first."
    : `He does for real what he has only dreamed so far, the gentle things first: ${moves.length} moves, ${minutes} minutes at most. What tips him over twice he gives up.`,
  body && (moves.length > 0 || how === ALWAYS));
}

function shelf(rows) {
  const box = $("moves"), left = new Map(rows.map((m) => [m.name, m]));
  box.replaceChildren();
  const make = (tag, text, more = {}) => Object.assign(document.createElement(tag), { textContent: text, ...more });
  const button = (m, text) => make("button", text, { title: m.description, onclick: (ev) => imagine(m, ev.currentTarget) });
  const far = (m) => Number(FAR.exec(m.name)[2]);
  for (const [tag, title] of GROUPS) {
    const list = document.createElement("ul"), h = make("h2", title);
    for (const m of rows) {
      if (!left.has(m.name) || !(tag === "own" ? m.own : !m.own && m.tags.includes(tag)) && !(tag === "arms" && !m.tags.length)) continue;
      const item = document.createElement("li"), other = left.get(m.name.replace("left", "right")), [, kind, , unit] = m.own && FAR.exec(m.name) || [];
      left.delete(m.name);
      if (kind) {  // one line for each thing he dreams about: how far he gets, and what his body has done already
        const steps = make("div", ""), same = rows.filter((r) => r.own && FAR.exec(r.name)?.[1] === kind).sort((a, b) => far(a) - far(b));
        for (const r of same) { steps.append(Object.assign(button(r, far(r) + (r.done ? "\u2009✓" : "")), { className: r.done ? "done" : "" })); left.delete(r.name); }
        const last = make("div", "");
        last.append(steps.lastChild, make("span", { deg: "°", x: "×" }[unit] || unit)); steps.append(last);
        item.className = "far"; item.append(make("span", words(kind)), steps);
      } else if (m.name.includes("left") && other) {
        item.append(make("span", words(m.name.replace(/_?left_?/, "_")).trim()), button(m, "left"), button(other, "right")); left.delete(other.name);
      } else item.append(button(m, words(m.name)));
      list.append(item);
    }
    if (!list.children.length) continue;
    if (tag === "walk") h.append(make("button", "Back to his place", { className: "quiet", onclick: backToHisPlace }));
    if (tag === "own") for (const [how, text] of [[PRACTISE, "Practise"], [ALWAYS, "Keep practising"]])
      h.append(make("button", text, { className: "quiet", onclick: () => practise(how).catch((e) => tell(e.message)) }));
    box.append(h, list);
    if (tag === "own" && rows.some((m) => m.own && m.done)) h.after(make("p", "✓ His body has done it."));
  }
}

// ---- cameras and the phone ------------------------------------------------------------------------------------------
const line = (id, text) => { $(id).hidden = !text; $(id).textContent = text || ""; };
watch($("head"), "head", { onState: (e) => { line("headSays", e && "His eyes are closed"); if (e) $("head").removeAttribute("src"); } });
$("openDesk").onclick = async () => {
  const { seconds } = await api("/api/desk", {}), until = Date.now() + seconds * 1000;
  $("openDesk").hidden = true; line("deskSays", "Opening, up to half a minute");
  const close = watch($("desk"), "desk", { onState: (e) => {
    line("deskSays", e && (Date.now() < until ? "Waiting for a picture" : ""));
    if (e && Date.now() > until) { close(); $("desk").removeAttribute("src"); $("openDesk").hidden = false; } } });
};
$("phone").onclick = () => { $("scan").querySelector("img").src = "/api/phone.svg"; $("scan").showModal(); };

// ---- begin ----------------------------------------------------------------------------------------------------------
await view.load().catch((e) => tell(e.message));
view.parts.simulated.concat(view.parts.real).forEach((m) => { m.castShadow = true; });
frameThem();
covers.observe($("verdict")); covers.observe($("scene"));
listen(onEvent, () => { state = null; $("says").textContent = "The line to Tony is down. Trying again."; });
lately();
shelf((await api("/api/can")).moves);
