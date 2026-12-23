// Tony Motion Lab dashboard. Vanilla JS + three.js; the server (server.py) owns every decision about the body.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";  // three.js r170 (MIT), vendored for offline LANs

const $ = (id) => document.getElementById(id);
const api = async (path, body, method) => {
  const r = await fetch(path, body === undefined && !method ? {} : {
    method: method || "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body ?? {}) });
  const data = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok || data.error) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
};
const toast = (msg, kind = "") => logEvent({ event: kind || "info", text: msg });
// Names and descriptions of moves come from models: never into the page as HTML.
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
let JOINTS = [];

// ---------------------------------------------------------------------------------------------------- 3D viewer
const canvas = $("scene");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f1216);
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
camera.up.set(0, 0, 1);
camera.position.set(0.7, -0.9, 0.45);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0, 0.18);
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.4));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(1, -1, 2); scene.add(sun);
const grid = new THREE.GridHelper(2, 40, 0x334050, 0x1d242d); grid.rotation.x = Math.PI / 2; scene.add(grid);
const simMeshes = [], ghostMeshes = [];
let geomCount = 0;

function decode(b64, Type) { const bin = atob(b64); const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i); return new Type(buf.buffer); }

async function loadMeshes() {
  const payload = await api("/api/meshes");
  const geos = {};
  for (const [id, m] of Object.entries(payload.meshes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(decode(m.v, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(decode(m.f, Int32Array)), 1));
    g.computeVertexNormals(); geos[id] = g;
  }
  for (const geom of payload.geoms) {
    const c = new THREE.Color(geom.rgba[0], geom.rgba[1], geom.rgba[2]);
    const a = new THREE.Mesh(geos[geom.mesh], new THREE.MeshStandardMaterial({ color: c, metalness: 0.2, roughness: 0.6 }));
    const b = new THREE.Mesh(geos[geom.mesh], new THREE.MeshStandardMaterial({ color: 0x4aa3ff, transparent: true, opacity: 0.35, depthWrite: false }));
    b.visible = false; scene.add(a); scene.add(b); simMeshes.push(a); ghostMeshes.push(b);
  }
  geomCount = payload.geoms.length;
}

function applyPoses(meshes, poses, visible = true) {
  for (let i = 0; i < meshes.length; i++) {
    const o = i * 7, m = meshes[i];
    m.position.set(poses[o], poses[o + 1], poses[o + 2]);
    m.quaternion.set(poses[o + 4], poses[o + 5], poses[o + 6], poses[o + 3]);
    m.visible = visible;
  }
}

function resize() { const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
window.addEventListener("resize", resize);
(function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();

let lastFrame = null;
function onFrame(f) {
  lastFrame = f;
  applyPoses(simMeshes, f.poses);
  if (f.ghost && $("showGhost").checked) applyPoses(ghostMeshes, f.ghost); else ghostMeshes.forEach((m) => (m.visible = false));
  if ($("follow").checked && simMeshes.length) {
    const p = simMeshes[0].position; controls.target.lerp(new THREE.Vector3(p.x, p.y, 0.18), 0.05);
  }
  $("simstatus").textContent = `sim ${f.t.toFixed(1)} s · ${f.status} · tilt ${f.tilt_deg}°`;
}

// ---------------------------------------------------------------------------------------------------- live socket
let robotState = null;
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onmessage = (m) => { const e = JSON.parse(m.data);
    if (e.event === "frame") return onFrame(e);
    if (e.event === "robot") { robotState = e.state || null; return renderPills(e); }
    handleEvent(e); };
  ws.onclose = () => { $("simstatus").textContent = "disconnected, retrying…"; setTimeout(connect, 1500); };
  setInterval(() => ws.readyState === 1 && ws.send("ping"), 15000);
}

function renderPills(e) {
  const p = [], st = e.state;
  if (!st) p.push(`<span class="pill bad">robot: ${e.error ? "error" : "not connected"}</span>`);
  else {
    const v = st.battery_mv ? (st.battery_mv / 1000).toFixed(2) : "?";
    const hot = st.hottest ? `${st.hottest[2]}°C` : "?";
    p.push(`<span class="pill ok">robot</span>`);
    p.push(`<span class="pill ${st.battery_mv < 10900 ? "bad" : "ok"}">${v} V</span>`);
    p.push(`<span class="pill ${st.hottest && st.hottest[2] >= 70 ? "bad" : ""}">hottest ${hot}</span>`);
    p.push(`<span class="pill ${st.tilt_deg > 15 ? "warn" : ""}">tilt ${st.tilt_deg}°</span>`);
    if (st.lying) p.push(`<span class="pill warn">lying</span>`);
    if (st.busy) p.push(`<span class="pill warn">busy</span>`);
    if (st.stop_latched) p.push(`<span class="pill bad">STOP latched</span>`);
    if (st.tether?.on) p.push(`<span class="pill">tether ${st.tether.walked ?? ""}/${st.tether.max_steps}</span>`);
    p.push(`<span class="pill">torque ${st.torque_on ?? "?"}</span>`);
    const h = st.head || {};
    p.push(h.head_pose_known && h.head_deg
      ? `<span class="pill" title="PWM head servos have no sensor: this is the last commanded angle">head ${h.head_deg.pan}°/${h.head_deg.tilt}° (commanded)</span>`
      : `<span class="pill warn" title="PWM head servos have no sensor; tonyd has not moved the head since it started">head unknown</span>`);
  }
  $("pills").innerHTML = p.join("");
}

// ---------------------------------------------------------------------------------------------------- events
function logEvent(e) {
  const div = document.createElement("div");
  div.textContent = `${e.t || new Date().toLocaleTimeString()} ${e.event} ${JSON.stringify(Object.fromEntries(
    Object.entries(e).filter(([k]) => !["event", "t"].includes(k))))}`.slice(0, 600);
  $("eventLog").prepend(div);
}

function handleEvent(e) {
  logEvent(e);
  if (e.event === "chat") addMsg(e.role, e.text);
  if (e.event === "tool") addMsg("tool", `→ ${e.name} ${JSON.stringify(e.input).slice(0, 300)}`);
  if (e.event === "tool_result") addMsg(e.ok ? "tool" : "error", `← ${e.name} ${e.ok ? (e.preview || "").slice(0, 300) : e.error}`);
  if (e.event === "chat_done") { $("send").disabled = false; refreshMoves(); }
  if (e.event === "sim" || e.event === "library") { refreshReports(); refreshMoves(); }
  if (e.event === "dreaming") dreamState(e);
  if (e.event === "dreamed" || e.event === "compared") refreshDreams();
  if (e.event === "dreamed") refreshMoves();
  if (e.event === "learn") learnProgress(e);
  if (e.event === "learn_done") learnDone(e);
  if (e.event === "body" && e.phase === "refused") toast(`body refused: ${e.error}`, "error");
  if (e.event === "calibration") refreshCal();
}

// ---------------------------------------------------------------------------------------------------- tabs
document.querySelectorAll("#tabs button").forEach((b) => b.onclick = () => {
  document.querySelectorAll("#tabs button, .tab").forEach((x) => x.classList.remove("active"));
  b.classList.add("active"); $(`tab-${b.dataset.tab}`).classList.add("active");
});

// ---------------------------------------------------------------------------------------------------- header controls
$("stop").onclick = () => api("/api/stop", {}).then(() => toast("STOP sent (latched)")).catch((e) => toast(e.message, "error"));
$("unlatch").onclick = () => api("/api/unlatch", {}).then(() => toast("stop latch cleared")).catch((e) => toast(e.message, "error"));
$("arm").onchange = (ev) => api("/api/arm", { armed: ev.target.checked }).catch((e) => toast(e.message, "error"));
document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") $("stop").click(); });
document.querySelectorAll("[data-reset]").forEach((b) => b.onclick = () =>
  api("/api/sim/reset", { start: b.dataset.reset }).catch((e) => toast(e.message, "error")));
$("camToggle").onclick = () => { const w = $("camwrap"); w.classList.toggle("on");
  $("cam").src = w.classList.contains("on") ? "/camera.mjpg" : ""; };

// ---------------------------------------------------------------------------------------------------- chat
let pending = [];
function addMsg(role, text, images = []) {
  const div = document.createElement("div"); div.className = `msg ${role}`;
  div.textContent = (role === "user" ? "You: " : role === "assistant" ? "Tony: " : "") + (text || "");
  images.forEach((src) => { const im = document.createElement("img"); im.src = src; div.appendChild(im); });
  $("chatlog").appendChild(div); $("chatlog").scrollTop = 1e9;
  if (role === "assistant" && text) {
    if ($("speakReplies").checked) speechSynthesis.speak(new SpeechSynthesisUtterance(text));
    if ($("tonySpeaks").checked) api("/api/say", { text: text.slice(0, 400) }).catch(() => {});
  }
}
async function send(textOverride) {
  const text = (textOverride ?? $("chatInput").value).trim();
  if (!text && !pending.length) return;
  addMsg("user", text, pending.map((p) => `data:${p.media_type};base64,${p.data}`));
  $("chatInput").value = ""; $("send").disabled = true;
  const images = pending; pending = []; $("attachments").innerHTML = "";
  try { await api("/api/chat", { text, images }); } catch (e) { addMsg("error", e.message); $("send").disabled = false; }
}
$("send").onclick = () => send();
$("chatInput").addEventListener("keydown", (ev) => { if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); send(); } });
$("chatReset").onclick = () => api("/api/chat/reset", {}).then(() => ($("chatlog").innerHTML = ""));
for (const id of ["model", "effort"]) $(id).onchange = () => api("/api/settings", { model: $("model").value, effort: $("effort").value });
function attach(file) {
  const r = new FileReader();
  r.onload = () => { const [head, data] = r.result.split(","); const media_type = head.slice(5, head.indexOf(";"));
    pending.push({ media_type, data });
    const im = document.createElement("img"); im.src = r.result; im.style.height = "48px"; $("attachments").appendChild(im); };
  r.readAsDataURL(file);
}
$("imageInput").onchange = (ev) => [...ev.target.files].forEach(attach);
$("chatInput").addEventListener("paste", (ev) => [...ev.clipboardData.items].filter((i) => i.type.startsWith("image/"))
  .forEach((i) => attach(i.getAsFile())));
// Voice: the browser's speech recognition (Chrome/Safari). Click to start, click again (or pause) to send.
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let rec = null;
$("mic").onclick = () => {
  if (!SR) return toast("this browser has no speech recognition; use Chrome or Safari", "error");
  if (rec) { rec.stop(); return; }
  rec = new SR(); rec.lang = "en-US"; rec.interimResults = true; rec.continuous = false;
  let finalText = "";
  rec.onresult = (ev) => { finalText = [...ev.results].map((r) => r[0].transcript).join(" ");
    $("chatInput").value = finalText; };
  rec.onend = () => { $("mic").classList.remove("on"); rec = null; if (finalText.trim()) send(finalText); };
  rec.start(); $("mic").classList.add("on");
};

// ---------------------------------------------------------------------------------------------------- moves
const editor = $("editor");
editor.value = JSON.stringify({ name: "left_arm_up", description: "raise the left arm straight up, hold, lower",
  keyframes: [{ ms: 1400, pose: { left_shoulder_pitch: -150 }, ease: "smooth", hold_ms: 800 }],
  return_to_start: true, limits: { max_tilt_deg: 20 } }, null, 2);
const editorMove = () => JSON.parse(editor.value);

async function refreshMoves() {
  const { moves, poses } = await api("/api/moves");
  $("moveList").innerHTML = ""; $("learnMove").innerHTML = '<option value="">(editor)</option>';
  for (const m of moves) {
    const row = document.createElement("div"); row.className = "item";
    const sim = m.last_sim ? `<span class="badge ${m.last_sim.passed ? "ok" : "bad"}">sim ${m.last_sim.passed ? "pass" : "fail"}</span>` : "";
    row.innerHTML = `<span class="name"><b>${esc(m.name)}</b> <span class="meta">${esc(m.description)}</span></span>${sim}
      <span class="meta">body ${m.trials.ok}✓ ${m.trials.failed}✗</span>`;
    const btn = (label, fn, cls = "") => { const b = document.createElement("button"); b.textContent = label; b.className = cls;
      b.onclick = () => fn().catch((e) => toast(e.message, "error")); row.appendChild(b); };
    btn("edit", async () => { editor.value = JSON.stringify((await api(`/api/moves/${m.name}`)).move, null, 2); });
    btn("sim", async () => showReport(await api("/api/simulate", { name: m.name, start: $("startPose").value })));
    btn("run", async () => showTry(await api("/api/try", { name: m.name, execute: true })), "warn");
    if (m.author === "basic") { $("moveList").appendChild(row); continue; }  // Tony's own library: not to be changed here
    btn("mirror", async () => { const n = prompt("name of the mirrored move", m.name.replace("left", "TMP").replace("right", "left").replace("TMP", "right"));
      if (n) await api(`/api/moves/${m.name}/mirror`, { new_name: n }); refreshMoves(); });
    btn("×", async () => { if (confirm(`delete ${m.name}? (kept in lab/deleted)`)) { await api(`/api/moves/${m.name}`, undefined, "DELETE"); refreshMoves(); } });
    $("moveList").appendChild(row);
    $("learnMove").insertAdjacentHTML("beforeend", `<option>${m.name}</option>`);
  }
  const sel = $("startPose"), cur = sel.value;
  sel.innerHTML = `<option value="auto">start: body pose (or stand)</option>` +
    Object.keys(poses).map((p) => `<option value="${p}">start: ${p}</option>`).join("");
  if (cur) sel.value = cur;
}

function showReport(r) {
  const checks = (r.failed_checks || []).map((c) =>
    `<tr><td class="${c.severity === "block" ? "bad" : "warn"}">${c.severity}</td><td>${c.check}</td><td>${JSON.stringify(c.value)}</td><td>${JSON.stringify(c.limit)}</td><td>${c.why || ""}</td></tr>`).join("");
  const m = r.metrics || {};
  $("report").innerHTML = `<div class="verdict ${r.passed ? "ok" : "bad"}">${esc(r.move)}: ${esc(r.verdict)}</div>
    <div class="hint">report ${r.report_id} · ${r.start} · ${r.duration_s}s · tilt max ${m.max_tilt_deg}° end ${m.end_tilt_deg}° ·
    margin ${m.min_support_margin_mm} mm · torque-sat ${m.torque_saturation_s}s · moved ${m.displacement_m} m / ${m.yaw_deg}°</div>
    ${checks ? `<table class="checks">${checks}</table>` : ""}
    ${(r.compile_errors || []).map((e) => `<div class="msg error">${esc(e)}</div>`).join("")}
    <div class="row small"><button id="rpReplay">replay</button>${r.passed ? '<button id="rpRun" class="warn">run this on the body</button>' : ""}</div>`;
  $("rpReplay").onclick = () => api(`/api/reports/${r.report_id}/replay`, {});
  if (r.passed) $("rpRun").onclick = () => api("/api/run", { report_id: r.report_id }).then(showBody).catch((e) => toast(e.message, "error"));
}
function showBody(b) {
  $("report").insertAdjacentHTML("beforeend", `<div class="verdict ${b.ok ? "ok" : "bad"}">body: ${b.job?.state}</div>
    <pre class="out">${JSON.stringify(b.sim_to_real, null, 1)}</pre>`);
}
function showTry(t) { showReport(t.simulation); if (t.body) showBody(t.body); else if (t.reason) toast(t.reason, "error"); }

$("edSim").onclick = () => api("/api/simulate", { move: editorMove(), start: $("startPose").value, render: false }).then(showReport).catch((e) => toast(e.message, "error"));
$("edTry").onclick = () => api("/api/try", { move: editorMove(), execute: true }).then(showTry).catch((e) => toast(e.message, "error"));
$("edSave").onclick = () => api("/api/moves", { move: editorMove() }).then(() => { toast("saved"); refreshMoves(); }).catch((e) => toast(e.message, "error"));
$("edFormat").onclick = () => { try { editor.value = JSON.stringify(editorMove(), null, 2); } catch (e) { toast(e.message, "error"); } };

async function refreshReports() {
  const { reports } = await api("/api/reports");
  $("reportList").innerHTML = reports.slice(0, 15).map((r) =>
    `<div class="item"><span class="name">${esc(r.move)} <span class="meta">${r.t.slice(11)}</span></span>
     <span class="badge ${r.passed ? "ok" : "bad"}">${r.passed ? "pass" : "fail"}</span>${r.executed ? '<span class="badge">ran</span>' : ""}
     <button data-replay="${r.id}">replay</button></div>`).join("");
  document.querySelectorAll("[data-replay]").forEach((b) => b.onclick = () => api(`/api/reports/${b.dataset.replay}/replay`, {}));
}

// ---------------------------------------------------------------------------------------------------- dreams
function dreamState(d) {
  const on = d && d.state === "thinking";
  $("dreamNow").classList.toggle("on", !!on);
  $("dreamNow").textContent = !d ? "The dreamer is not running (tonypi-dream.service)."
    : `${on ? `Daydreaming${d.about ? ` about ${d.about.replaceAll("_", " ")}` : ""}` : `Not dreaming: ${d.state}`} · ${
      d.tried.toLocaleString()} tries so far · ${d.knows} things he can do in his head`;
}
async function refreshDreams() {
  const d = await api("/api/dreams");
  dreamState(d.now); $("dreamShow").checked = d.show;
  const sel = $("dreamAbout"), cur = sel.value;
  sel.innerHTML = Object.entries(d.about).map(([k, says]) => `<option value="${k}">${esc(says)}</option>`).join("");
  if (cur) sel.value = cur;
  $("dreamList").innerHTML = d.moves.length ? "" : '<div class="hint">nothing yet</div>';
  for (const m of d.moves) {
    const row = document.createElement("div"); row.className = "item";
    row.innerHTML = `<span class="name"><b>${esc(m.description)}</b> <span class="meta">${esc(m.name)}</span></span>
      <span class="meta">body ${m.trials.ok}✓ ${m.trials.failed}✗</span><button>show</button><button class="warn">run</button>`;
    const [show, run] = row.querySelectorAll("button");
    show.onclick = () => api("/api/simulate", { name: m.name, start: "stand" }).then(showReport).catch((e) => toast(e.message, "error"));
    run.onclick = () => api("/api/try", { name: m.name, execute: true }).then(showTry).catch((e) => toast(e.message, "error"));
    $("dreamList").appendChild(row);
  }
  $("twinTable").innerHTML = "<tr><th>move</th><th>fall likely</th><th>lean expected / real</th><th>turn expected / real</th><th>surprise</th></tr>" +
    d.expected.map((c) => `<tr><td>${esc(c.move)}</td><td>${Math.round(100 * c.expected.p_fall)}%${c.real.fell ? " · fell" : ""}</td>
      <td>${c.expected.tilt_deg}° / ${c.real.tilt_deg}°</td><td>${c.expected.turn_deg}° / ${c.real.turn_deg}°</td><td>${c.surprise}</td></tr>`).join("");
  const { moves_seen, ...world } = d.world;
  $("beliefTable").innerHTML = `<tr><th></th><th>believes</th><th>±</th><th>first guess</th></tr>` + Object.entries(world).map(([k, v]) =>
    `<tr><td>${k}</td><td>${v.believes}</td><td>${v.give_or_take}</td><td>${v.first_guess}</td></tr>`).join("") +
    `<tr><td colspan="4">learned from ${moves_seen} real moves</td></tr>`;
}
$("dreamAsk").onclick = () => api("/api/dreams", { about: $("dreamAbout").value, seconds: 60 }).catch((e) => toast(e.message, "error"));
$("dreamShow").onchange = (ev) => api("/api/dreams", { show: ev.target.checked }).catch((e) => toast(e.message, "error"));

// ---------------------------------------------------------------------------------------------------- pose sliders
const sliderVals = {};
let poseTimer = null;
function buildSliders() {
  $("sliders").innerHTML = "";
  for (const j of JOINTS) {
    const [lo, hi] = j.limits_deg;
    const label = document.createElement("label"); label.title = j.meaning;
    label.innerHTML = `<span>${j.name}</span><input type="range" min="${lo}" max="${hi}" step="1" value="0"><span>0</span>`;
    const input = label.querySelector("input"), out = label.querySelectorAll("span")[1];
    input.oninput = () => { sliderVals[j.name] = +input.value; out.textContent = input.value; queuePose(); };
    sliderVals[j.name] = 0; j._input = input; j._out = out;
    $("sliders").appendChild(label);
  }
}
function setSliders(pose) { for (const j of JOINTS) if (pose[j.name] !== undefined) {
  j._input.value = pose[j.name]; j._out.textContent = Math.round(pose[j.name]); sliderVals[j.name] = +pose[j.name]; } }
function queuePose() { clearTimeout(poseTimer); poseTimer = setTimeout(() => api("/api/sim/pose", { pose: sliderVals, seconds: 0.3 }).catch(() => {}), 60); }
$("poseZero").onclick = () => { setSliders(Object.fromEntries(JOINTS.map((j) => [j.name, 0]))); queuePose(); };
$("poseFromSim").onclick = () => lastFrame && setSliders(Object.fromEntries(JOINTS.map((j) => [j.name, lastFrame.joints[j.id]])));
$("poseFromBody").onclick = async () => { const s = await api("/api/status"); if (!s.joints_deg) return toast("no measured body pose", "error");
  setSliders(s.joints_deg); queuePose(); };
$("poseKey").onclick = () => { let m; try { m = editorMove(); } catch { m = { name: "new_move", keyframes: [], return_to_start: true }; }
  m.keyframes.push({ ms: 1000, pose: { ...sliderVals }, ease: "smooth", hold_ms: 300 }); editor.value = JSON.stringify(m, null, 2);
  toast("keyframe added to the editor (Moves tab)"); };
$("poseBody").onclick = () => api("/api/body/pose", { pose: sliderVals, ms: 1200 }).then(showTry).catch((e) => toast(e.message, "error"));
$("poseSave").onclick = () => api("/api/poses", { name: $("poseName").value, source: "sim" }).then(() => { toast("pose saved"); refreshMoves(); }).catch((e) => toast(e.message, "error"));
let headTimer = null;
for (const id of ["headPan", "headTilt"]) $(id).oninput = () => { clearTimeout(headTimer);
  headTimer = setTimeout(() => api("/api/head", { pan: +$("headPan").value, tilt: +$("headTilt").value }).catch((e) => toast(e.message, "error")), 120); };

// ---------------------------------------------------------------------------------------------------- learning
let learnScores = [];
$("learnStart").onclick = async () => {
  const type = $("objType").value, objective = { type };
  if (type === "reach") { objective.body = $("objBody").value; objective.target = $("objTarget").value.split(",").map(Number); }
  if (type === "height") objective.body = $("objBody").value;
  if (type === "travel") objective.direction = $("objDir").value;
  if (type === "turn") objective.deg = +$("objDeg").value;
  const body = { objective, iterations: +$("learnIters").value, tune_timing: $("learnTiming").checked };
  if ($("learnMove").value) body.name = $("learnMove").value; else body.move = editorMove();
  learnScores = []; $("learnOut").textContent = "running…";
  try { const r = await api("/api/learn", body); $("learnOut").textContent = `searching ${r.parameters} parameters…`; }
  catch (e) { $("learnOut").textContent = e.message; }
};
$("learnCancel").onclick = () => api("/api/learn/cancel", {});
function learnProgress(e) {
  learnScores.push(e.best_score);
  $("learnOut").textContent = `iteration ${e.iteration}: best ${e.best_score} (${e.best.passed ? "passes" : "fails"} gate, tilt ${e.best.max_tilt_deg}°)`;
  const c = $("learnChart"), g = c.getContext("2d"); c.width = c.clientWidth;
  g.clearRect(0, 0, c.width, c.height); g.strokeStyle = "#5aa9ff"; g.beginPath();
  const lo = Math.min(...learnScores), hi = Math.max(...learnScores) + 1e-9;
  learnScores.forEach((s, i) => { const x = (i / Math.max(1, learnScores.length - 1)) * (c.width - 10) + 5;
    const y = c.height - 10 - ((s - lo) / (hi - lo)) * (c.height - 20); i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
}
function learnDone(e) {
  if (e.error) { $("learnOut").textContent = `failed: ${e.error}`; return; }
  $("learnOut").textContent = `score ${e.result.score_before} → ${e.result.score_after} · ${e.simulation.verdict}\nloaded into the editor; save it from the Moves tab.`;
  editor.value = JSON.stringify(e.result.move, null, 2); showReport(e.simulation);
}

// ---------------------------------------------------------------------------------------------------- calibration
async function refreshCal() {
  const c = await api("/api/calibration");
  $("calSummary").textContent = `${c.source} · ${c.calibrated_joints}/16 joints with measured zero and direction · digest ${c.digest}` +
    (c.sim_fit ? ` · MuJoCo fit rms ${c.sim_fit.rms_tilt_error_after_deg}°` : "");
  $("calTable").innerHTML = `<tr><th>joint</th><th>zero</th><th>sign</th><th>limits °</th><th>speed</th><th>✓</th><th></th></tr>` +
    c.joints.map((j) => `<tr><td>${j.name}</td><td>${j.zero}</td><td>${j.sign > 0 ? "+" : "−"}</td>
      <td>${j.limits_deg[0]} … ${j.limits_deg[1]}</td><td>${j.speed_dps ?? ""}</td>
      <td>${j.zero_measured ? "Z" : "·"}${j.sign_verified ? "S" : "·"}${j.range_measured ? "R" : "·"}</td>
      <td><button data-sign="${j.name}">check</button><button data-same="${j.name}">same</button><button data-opp="${j.name}">opposite</button>
      <button data-speed="${j.name}">speed</button></td></tr>`).join("");
  const act = (sel, fn) => document.querySelectorAll(sel).forEach((b) => b.onclick = () => fn(b).catch((e) => toast(e.message, "error")));
  act("[data-sign]", async (b) => toast(JSON.stringify(await api("/api/calibration/sign_check", { joint: b.dataset.sign }))));
  act("[data-same]", async (b) => { await api("/api/calibration/confirm_sign", { joint: b.dataset.same, same_direction: true }); refreshCal(); });
  act("[data-opp]", async (b) => { await api("/api/calibration/confirm_sign", { joint: b.dataset.opp, same_direction: false }); refreshCal(); });
  act("[data-speed]", async (b) => { toast(JSON.stringify(await api("/api/calibration/speed", { joint: b.dataset.speed }))); refreshCal(); });
}
const calBtn = (id, fn) => $(id).onclick = () => fn().catch((e) => toast(e.message, "error"));
calBtn("calShowHome", () => api("/api/sim/reset", { start: "home" }));
calBtn("calTorqueOff", () => api("/api/calibration/torque_off", {}));
const zeros = async (action, how = {}) => { toast(JSON.stringify(await api(`/api/calibration/${action}`, how))); refreshCal(); buildSlidersFromServer(); };
calBtn("calZero", async () => { if (!confirm("Is Tony held in the home pose shown in the simulator?")) return;
  try { await zeros("capture_zero"); } catch (e) { if (confirm(`${e.message}\n\nSave it anyway?`)) await zeros("capture_zero", { force: true }); } });
calBtn("calNominal", () => zeros("nominal_zero"));
let rangeTimer = null;
calBtn("calRangeStart", async () => { await api("/api/calibration/range_start", { ids: $("calGroup").value.split(",").map(Number) });
  rangeTimer = setInterval(async () => $("calRange").textContent = JSON.stringify(await api("/api/calibration/range_status", {}), null, 1), 500); });
calBtn("calRangeFinish", async () => { clearInterval(rangeTimer); $("calRange").textContent = JSON.stringify(await api("/api/calibration/range_finish", { save: true }), null, 1);
  refreshCal(); buildSlidersFromServer(); });
calBtn("calSample", async () => $("calFitOut").textContent = JSON.stringify(await api("/api/calibration/fit_sample", {})));
calBtn("calFit", async () => $("calFitOut").textContent = JSON.stringify(await api("/api/calibration/fit", { save: false }), null, 1));
calBtn("calFitSave", async () => { $("calFitOut").textContent = JSON.stringify(await api("/api/calibration/fit", { save: true }), null, 1); refreshCal(); });
calBtn("calPush", async () => toast(JSON.stringify(await api("/api/calibration/push_limits", {}))));

// ---------------------------------------------------------------------------------------------------- console
$("opRun").onclick = async () => { try { const args = $("opArgs").value.trim() ? JSON.parse($("opArgs").value) : {};
  $("opOut").textContent = JSON.stringify(await api("/api/console", { op: $("op").value, args }), null, 1); }
  catch (e) { $("opOut").textContent = e.message; } };
$("skillRun").onclick = () => api("/api/skill", { skill: $("skill").value, count: +$("skillCount").value })
  .then((j) => toast(`skill ${j.state}`)).catch((e) => toast(e.message, "error"));
$("relax").onclick = () => api("/api/relax", {}).catch((e) => toast(e.message, "error"));
$("sayBtn").onclick = () => api("/api/say", { text: $("sayText").value }).catch((e) => toast(e.message, "error"));

// ---------------------------------------------------------------------------------------------------- boot
async function buildSlidersFromServer() { JOINTS = await api("/api/joints"); buildSliders(); }
(async function boot() {
  resize();
  await loadMeshes().catch((e) => toast(`meshes: ${e.message}`, "error"));
  await buildSlidersFromServer();
  connect();
  refreshMoves(); refreshReports(); refreshCal(); refreshDreams();
  const s = await api("/api/status").catch(() => null);
  if (s) { $("arm").checked = s.body_armed; $("model").value = s.model; $("effort").value = s.effort;
    renderPills({ state: s.state, error: s.robot_error }); (s.events || []).forEach(logEvent); }
  api("/api/skills").then((sk) => $("skill").innerHTML = Object.keys(sk).map((k) => `<option>${k}</option>`).join("")).catch(() => {});
})();
