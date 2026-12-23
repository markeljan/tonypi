// Plays every move of a built page in node, in the typical world and without a page: node check.mjs FOLDER > results.json
import fs from "node:fs";
import { pathToFileURL } from "node:url";

const folder = process.argv[2], only = process.argv.slice(3);
const read = (name) => JSON.parse(fs.readFileSync(`${folder}/${name}`, "utf8"));
const load = (await import(pathToFileURL(`${folder}/mujoco.js`))).default;
const { Tony } = await import(pathToFileURL(`${folder}/tony.js`));
const mj = await load(), files = new mj.MjVFS();
files.addBuffer("tony.mjb", new Uint8Array(Buffer.from(read("body.json").mjb, "base64")));
const model = mj.MjModel.from_binary_path("tony.mjb", files), facts = read("facts.json");
const rows = [...read("moves.json"), ...read("originals.json").map((r) => ({ ...r, raw: 1, name: `original/${r.name}` }))];
const moves = new Map(rows.map((r) => [r.name, r])), out = {};
const tony = new Tony(mj, model, facts, moves, { reflexes: false });
for (const { name, to } of rows) {
  if (only.length && !only.includes(name)) continue;
  const lying = { get_up_back: "on_back", get_up_front: "face_down", "original/stand_up_back": "on_back", "original/stand_up_front": "face_down" }[name];
  tony.put(lying || "stand");
  if (lying) tony.start({ name, count: 1 }); else tony.play(name, moves.get(name).gait ? 2 : 1);
  let tilt = 0;
  const [x, y] = tony.place, heading = tony.senses.heading, t = performance.now();
  while (tony.state === "moving" && tony.n < 30000) { tony.step(); tilt = Math.max(tilt, tony.tilt); }
  for (let i = 0; i < 250; i++) { tony.step(); tilt = Math.max(tilt, tony.tilt); }
  out[name] = { seconds: tony.n * tony.dt, tilt, end: tony.tilt, forward: -(tony.place[1] - y), left: tony.place[0] - x,
    turn: tony.senses.heading - heading, joints: tony.joints, us: (performance.now() - t) / tony.n * 1000 };
}
console.log(JSON.stringify(out));
