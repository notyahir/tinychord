// What the page classic.html does. tools/app/server.py serves it and answers /api/. Three parts: chord names (their
// notes and how they are written), the Live view, and the Recording view.
"use strict";
const $ = id => document.getElementById(id);
const clock = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
const esc = text => String(text).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const get = async path => (await fetch(path)).json();
const post = async (path, body) => (await fetch(path, {method: "POST", body: body instanceof ArrayBuffer || typeof body === "string" ? body : JSON.stringify(body || {})})).json();

// A row of buttons of which one is chosen. Returns a function that reads the choice.
function choice(id, changed) {
  const buttons = [...$(id).querySelectorAll("button")];
  buttons.forEach(button => button.onclick = () => {
    if (button.disabled) return;
    buttons.forEach(other => other.classList.toggle("on", other === button));
    if (changed) changed(button.dataset.value);
  });
  return () => (buttons.find(button => button.classList.contains("on")) || buttons[0]).dataset.value;
}

// -----------------------------------------------------------------------------------------------------------
// Chord names. A label is a root, a kind after a colon and a bass after a slash, as the model prints them
// ("F:min7", "Bb:maj/3") and as references write them ("Db:7(#11)").
const PITCH = {C: 0, "C#": 1, Db: 1, D: 2, "D#": 3, Eb: 3, E: 4, Fb: 4, "E#": 5, F: 5, "F#": 6, Gb: 6, G: 7, "G#": 8, Ab: 8, A: 9, "A#": 10, Bb: 10, B: 11, Cb: 11, "B#": 0};
const NOTE = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];  // a note named with no chord around it
const LETTERS = "CDEFGAB", NATURAL = [0, 2, 4, 5, 7, 9, 11];
// Which step of the scale a note so many semitones above the root is written as: a third stays a third.
const STEP = {0: 1, 1: 2, 2: 2, 3: 3, 4: 3, 5: 4, 6: 5, 7: 5, 8: 5, 9: 6, 10: 7, 11: 7};
const KIND = {maj: [[0, 4, 7], ""], min: [[0, 3, 7], "m"], aug: [[0, 4, 8], "aug"], dim: [[0, 3, 6], "dim"], maj7: [[0, 4, 7, 11], "maj7"], "7": [[0, 4, 7, 10], "7"],
              min7: [[0, 3, 7, 10], "m7"], hdim7: [[0, 3, 6, 10], "m7♭5"], dim7: [[0, 3, 6, 9], "dim7"], maj9: [[0, 4, 7, 11, 14], "maj9"], "9": [[0, 4, 7, 10, 14], "9"],
              min9: [[0, 3, 7, 10, 14], "m9"], "11": [[0, 4, 7, 10, 14, 17], "11"], "13": [[0, 4, 7, 10, 14, 21], "13"], sus4: [[0, 5, 7], "sus4"], sus2: [[0, 2, 7], "sus2"],
              maj6: [[0, 4, 7, 9], "6"], min6: [[0, 3, 7, 9], "m6"], minmaj7: [[0, 3, 7, 11], "m(maj7)"], "5": [[0, 7], "5"], "1": [[0], ""]};
const DEGREE = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11, 9: 14, 10: 16, 11: 17, 13: 21};
const signs = text => text.replace(/#/g, "♯").replace(/b/g, "♭");

// Semitones above the root for a degree such as "b7" or "#11", or null.
function above(degree) {
  const found = /^([b#]*)(\d+)$/.exec(degree || "");
  if (!found || !(found[2] in DEGREE)) return null;
  return DEGREE[found[2]] + (found[1].match(/#/g) || []).length - (found[1].match(/b/g) || []).length;
}

// A chord's note, spelled from its root: E flat minor seventh is E♭ G♭ B♭ D♭, not E♭ F♯ B♭ C♯. `step` is the
// step of the scale it is written as, if the label says (a bass given as "b3").
function spell(chord, up, step) {
  const degree = step || STEP[((up % 12) + 12) % 12], letter = (LETTERS.indexOf(chord.letter) + degree - 1) % 7;
  const off = (((chord.root + up) - NATURAL[letter]) % 12 + 12) % 12;
  const sign = {0: "", 1: "♯", 2: "𝄪", 11: "♭", 10: "𝄫"}[off];
  return sign === undefined ? NOTE[(chord.root + up) % 12] : LETTERS[letter] + sign;
}

// What a label means: its root's pitch class, the semitones of its notes above the root, its bass, and how to
// write it.
function chordOf(label) {
  const found = /^([A-G][#b]?)(?::([^/]*))?(?:\/(.+))?$/.exec(label || "");
  if (!found || !(found[1] in PITCH)) return null;
  const whole = found[2] === undefined || found[2] === "" ? "maj" : found[2];
  const split = /^([^()]*)\(([^()]*)\)$/.exec(whole);
  const base = split ? split[1] || "maj" : whole, added = split ? split[2].split(",").map(part => part.trim()).filter(part => part && !part.startsWith("*")) : [];
  const known = KIND[base];
  const tones = new Set(known ? known[0] : [0]), steps = {};
  added.forEach(part => { const up = above(part); if (up !== null) { tones.add(up); steps[up] = (+/\d+$/.exec(part)[0] - 1) % 7 + 1; } });
  let kind = known ? known[1] : signs(base);
  if (base === "sus4" && added.length === 1 && added[0] === "b7") kind = "7sus4";
  else if (added.length) kind += `(${added.map(signs).join(",")})`;
  const bass = above(found[3]), step = bass === null ? 0 : (+/\d+$/.exec(found[3])[0] - 1) % 7 + 1;
  const chord = {root: PITCH[found[1]], letter: found[1][0], sign: signs(found[1].slice(1)), kind, tones: [...tones].sort((a, b) => a - b), bass: bass === null || bass % 12 === 0 ? null : bass};
  chord.notes = chord.tones.map(up => spell(chord, up, steps[up]));
  chord.bassNote = chord.bass === null ? "" : spell(chord, chord.bass, step);
  return chord;
}

// The label in large type: the root, its sharp or flat raised, the kind smaller, and a bass note after a
// slash.
function chordWritten(label) {
  if (label === "N") return '<span class="idle">No chord</span>';
  const chord = chordOf(label);
  if (!chord) return label ? esc(label) : "&nbsp;";
  const bass = chord.bass === null ? "" : `<span class="slash">/${chord.bassNote}</span>`;
  return `${chord.letter}${chord.sign ? `<span class="acc">${chord.sign}</span>` : ""}<span class="kind">${esc(chord.kind)}</span>${bass}`;
}

// The same name as plain characters, for a look that draws it on a display of its own (themes.js).
function chordText(label) {
  if (label === "N") return "No chord";
  const chord = chordOf(label);
  return chord ? chord.letter + chord.sign + chord.kind + (chord.bass === null ? "" : "/" + chord.bassNote) : label || "";
}

// The line under it: the label as the model prints it, then its notes, the root first.
function chordSpelled(label) {
  const chord = chordOf(label);
  if (!chord) return label === "N" ? "The model names no chord here." : "&nbsp;";
  const bass = chord.bass === null ? "" : `, over ${chord.bassNote} in the bass`;
  return `<b>${esc(label)}</b> &nbsp; ${chord.notes.join(" &nbsp;")}${bass}`;
}

// Three octaves of a keyboard with the chord's notes filled: the root in rust, the others in blue, a bass
// note that is not the root in ink, an octave below. A look (themes.css) may name other colours; these are
// the ones used if it does not.
const KEYS = {root: "var(--key-root,#B5471B)", tone: "var(--key-tone,#1F5FA8)", bass: "var(--key-bass,#15181C)", white: "var(--key-white,#FFFFFF)", black: "var(--key-black,#15181C)",
              line: "var(--key-line,#15181C)", ring: "var(--key-ring,#FFFFFF)"};
function keyboard(label) {
  const chord = chordOf(label), filled = new Map();
  if (chord) {
    chord.tones.forEach(up => { let key = 12 + chord.root + up; while (key > 35) key -= 12; filled.set(key, up % 12 === 0 ? KEYS.root : KEYS.tone); });
    if (chord.bass !== null) filled.set((chord.root + chord.bass) % 12, KEYS.bass);
  }
  const white = [0, 2, 4, 5, 7, 9, 11], w = 18, h = 76, bw = 11, bh = 47;
  let whites = "", blacks = "";
  for (let octave = 0; octave < 3; octave++) {
    white.forEach((pitch, k) => {
      const key = 12 * octave + pitch, x = (7 * octave + k) * w;
      whites += `<rect x="${x + 0.5}" y="0.5" width="${w}" height="${h}" style="fill:${filled.get(key) || KEYS.white};stroke:${KEYS.line}"/>`;
      if ([0, 2, 5, 7, 9].includes(pitch)) blacks += `<rect x="${x + w - bw / 2 + 0.5}" y="0.5" width="${bw}" height="${bh}" style="fill:${filled.get(key + 1) || KEYS.black};stroke:${filled.has(key + 1) ? KEYS.ring : KEYS.line}" stroke-width="${filled.has(key + 1) ? 2 : 1}"/>`;
    });
  }
  return `<svg width="${21 * w + 1}" height="${h + 1}" viewBox="0 0 ${21 * w + 1} ${h + 1}" role="img" aria-label="The chord's notes on a keyboard">${whites}${blacks}</svg>`;
}

// The Daisy Pod's two lights for a chord, as firmware/common/chord_lights.h sets them. Light 1 is the root,
// round the colour wheel by fifths. Light 2 is the triad, and blinks for a seventh: bright for a major one,
// dark for a flat one, dark twice for a diminished one. No chord is both lights off. Only the looks that ask
// for them show them.
const WHEEL = [[8, 0, 0], [8, 3, 0], [8, 8, 0], [3, 8, 0], [0, 8, 0], [0, 8, 3], [0, 8, 8], [0, 3, 8], [0, 0, 8], [3, 0, 8], [8, 0, 8], [8, 0, 3]];  // levels of red, green, blue, each 0 to 8
const WHEEL_NAME = ["red", "orange", "yellow", "lime", "green", "spring green", "cyan", "azure", "blue", "violet", "magenta", "rose"];
const TRIAD = {major: [[8, 8, 0], "yellow"], minor: [[0, 0, 8], "blue"], sus4: [[0, 8, 0], "green"], sus2: [[0, 8, 8], "cyan"], diminished: [[8, 0, 0], "red"], augmented: [[8, 0, 8], "magenta"]};
const SEVENTH = ["", "major seventh, a bright blink", "flat seventh, a dark blink", "diminished seventh, two dark blinks"];
function lights(label) {
  const chord = chordOf(label), has = up => chord.tones.includes(up);
  const triad = !chord ? null : has(3) && has(6) ? "diminished" : has(3) ? "minor" : has(4) && has(8) ? "augmented" : has(4) ? "major" : has(5) ? "sus4" : has(2) ? "sus2" : null;
  if (!triad) return `<span class="lights-name">Daisy Pod lights</span><i class="light off"></i><i class="light off"></i>`;
  const seventh = has(11) ? 1 : has(10) ? 2 : has(9) && triad === "diminished" ? 3 : 0, turn = chord.root * 7 % 12;  // a fifth is one step round the wheel
  const shade = levels => `rgb(${levels.map(level => Math.round(255 * (level / 8) ** (1 / 2.2))).join(",")})`;  // a level is a share of the time the light is on
  return `<span class="lights-name">Daisy Pod lights</span><i class="light" style="--shade:${shade(WHEEL[turn])}" title="Light 1, the root: ${WHEEL_NAME[turn]}"></i>`
    + `<i class="light${seventh ? " seventh-" + seventh : ""}" style="--shade:${shade(TRIAD[triad][0])}" title="Light 2, the triad: ${triad}, ${TRIAD[triad][1]}${seventh ? "; " + SEVENTH[seventh] : ""}"></i>`;
}

// Shows a chord in one view: its name, its notes, the keyboard and the Pod's lights. A look with a display of
// its own (themes.js) draws the name; the others set it in type. What was shown is kept, to draw it again
// when the look changes.
const showing = {};
function showChord(prefix, label, idle) {
  showing[prefix] = [label, idle];
  $(prefix + "-keys").innerHTML = keyboard(label);  // first: the keyboard beside the name settles how wide the name's window is, and a display is drawn to fit it
  $(prefix + "-chord").innerHTML = themes.draw(label ? chordText(label) : idle || "", !label || label === "N", $(prefix + "-chord")) || (label ? chordWritten(label) : `<span class="idle">${idle || "&nbsp;"}</span>`);
  $(prefix + "-spelled").innerHTML = label ? chordSpelled(label) : "&nbsp;";
  $(prefix + "-lights").innerHTML = lights(label);
}

// Boxes for a list of [start, end, label] between two times, placed by `x`, a function from seconds to a CSS
// length.
function boxes(rows, from, to, x, width, extra) {
  let out = "";
  for (const [start, end, label] of rows) {
    if (end <= from || start >= to) continue;
    const a = Math.max(start, from), b = Math.min(end, to), wide = width(b - a);
    out += `<div class="box${label === "N" ? " none" : ""}${wide < 30 ? " thin" : ""}${extra || ""}" data-start="${start}" data-end="${end}" style="left:${x(a)};width:${x(b - a + from)}" title="${esc(label)}  ${clock(start)} to ${clock(end)}">${wide < 30 ? "" : esc(label)}</div>`;
  }
  return out;
}

// -----------------------------------------------------------------------------------------------------------
// What is plugged in
let known = null, view = "live";

// A model as the README names it, as the text screen does (titled and version in screens.js): TinyChord and the
// megabytes of its weights, then the seconds of sound it reads at once where they are given. The folder `full`
// holds ChordFormer as its authors released it, and the streaming model has "stream" for its seconds.
function titled(name, megabytes, seconds) {
  if (name === "full") return "ChordFormer as released";
  const sized = megabytes == null ? "TinyChord" : `TinyChord-${megabytes.toFixed(megabytes < 1 ? 2 : 1)}MB`;
  return name.startsWith("stream_") ? `${sized}-stream` : seconds ? `${sized}-${seconds}s` : sized;
}
// The app's words with its name for the Daisy Pod turned into the page's: the app calls it "the board" where it
// says why one cannot be used, as the terminal tools do. And its reason for no Daisy Pod, as a sentence.
const podded = words => words.replace(/\b(the|no) board\b/g, "$1 Daisy Pod");
const sentence = why => { const said = podded(why); return `${said[0].toUpperCase()}${said.slice(1)}.`; };

// The header's line, worded as the text screen's bottom line: which model runs on which device, then what is
// plugged in. A model "is running" while a session runs, and "will run" on a start. On the Daisy Pod it is the
// model the Daisy Pod holds, the streaming model while it runs the streaming program. On this laptop it is the
// streaming model for a session in steps, and the app's own otherwise. An app started before it told these
// apart names one model.
function nameDevice() {
  const board = known.board, stream = known.stream, runs = session && session.running ? "is running" : "will run";
  const [model, megabytes] = onDaisy() && board.model ? [board.model, board.model_mb] : !onDaisy() && stream && inSteps() ? [stream.model, stream.model_mb] : [known.model, known.model_mb];
  $("device-text").textContent = onDaisy() ? `${titled(model, megabytes)} ${runs} on the Daisy Pod.`
    : `${titled(model, megabytes)} ${runs} on this laptop. ${board.connected ? "A Daisy Pod is connected." : sentence(board.why)}`;
}

async function look() {
  known = await get("/api/status");
  const board = known.board, device = $("device");
  device.className = "device" + (board.connected ? (board.busy ? " busy" : " there") : "");
  const daisy = $("source").querySelector('[data-value="daisy"]');
  daisy.disabled = !board.connected;
  if (!board.connected && daisy.classList.contains("on")) $("source").querySelector('[data-value="laptop"]').click();
  // The streaming program takes no file's clips, so a file is not run on a Daisy that runs it
  $("use-board").disabled = !board.connected || board.streaming;
  if ($("use-board").disabled) $("use-board").checked = false;
  $("use-board").parentElement.title = board.streaming ? "The Daisy Pod runs the streaming program, which takes no file." : "";
  $("input").innerHTML = '<option value="default">The Mac’s default input</option>' + known.inputs.map(([number, name]) => `<option value="${number}">${esc(name)}</option>`).join("");
  hint();
}

function open(which) {
  view = which;
  document.querySelectorAll(".tabs button").forEach(button => button.classList.toggle("on", button.dataset.view === which));
  $("live").hidden = which !== "live";
  $("recording").hidden = which !== "recording";
  if (which === "recording") { listRecordings(); if (shown) layout(); }
}
document.querySelectorAll(".tabs button").forEach(button => button.onclick = () => open(button.dataset.view));
$("figure").onclick = () => { document.body.classList.toggle("plain"); $("figure").textContent = document.body.classList.contains("plain") ? "Show the controls" : "Figure view"; if (shown) layout(); };
$("device").onclick = look;

// -----------------------------------------------------------------------------------------------------------
// Live
const SPAN = 45;  // seconds of the session the strip shows
const STEP_SECONDS = 2048 / 22050;  // of sound in one step of the streaming model (STEP in tools/app/server.py)
let session = null, busy = false, drawn = "";
const source = choice("source", value => { $("input-field").hidden = value !== "laptop"; $("window").querySelector(`[data-value="${value === "daisy" ? 5 : 20}"]`).click(); hint(); });
const span = choice("window", () => hint());

// Whether the chords come in steps: the streaming model reads no window and names a chord, final when it
// comes, for every step of sound. A session that runs says so itself. Before one, the Daisy will if it runs the
// streaming program, and this laptop if the app was started to stream (./chords --stream). This page does not
// ask for either.
const inSteps = () => session && session.running ? !!session.streaming
  : !!known && (source() === "daisy" ? !!known.board.streaming : !!known.stream && known.stream.default && known.stream.laptop);
const onDaisy = () => (session && session.running ? session.source : source()) === "daisy";

// What the chosen source and window will do, under the controls. A source in steps has no window to choose.
// How long the Daisy Pod takes for a window depends on its model, so the time said is the last window's own.
function hint() {
  const seconds = +span(), steps = inSteps();
  const timed = session && session.windows && session.source === "daisy" && !session.streaming ? ` The last ${session.window} s window took ${session.took.toFixed(1)} s.` : "";
  $("window-field").hidden = steps;
  $("live-hint").textContent = steps ? (onDaisy() ? `The Daisy Pod runs the streaming program: a chord for every step of ${STEP_SECONDS.toFixed(2)} s of sound, final when it comes, about a tenth of a second later.`
      : `This laptop runs the streaming model: a chord for every step of ${STEP_SECONDS.toFixed(2)} s of sound, final when it comes.`)
    : source() === "daisy" ? `The Daisy Pod hears its own line input and works out each window of ${seconds} s itself. A new answer comes when one is done.${timed}`
    : `This laptop runs the Daisy Pod’s code on the last ${seconds} s about twice a second.`;
  $("live-caption").textContent = steps ? "The last 45 seconds. Every chord is final when it comes." : "The last 45 seconds. Solid boxes are settled; lighter ones are inside the newest window and may still change.";
  if (known) nameDevice();  // the header follows the same choices. A click can come before the app has said what is plugged in
}

$("go").onclick = async () => {
  if (busy) return;
  busy = true;
  if (session && session.running) { $("go").textContent = "Stopping"; await post("/api/live/stop"); }
  else {
    $("live-note").textContent = "";
    const answer = await post("/api/live/start", {source: source(), input: $("input").value, window: +span()});
    if (answer.error) $("live-note").textContent = podded(answer.error);
  }
  busy = false;
};

function level(value) {
  const decibels = value > 0 ? 20 * Math.log10(value) : -Infinity;
  const share = Math.max(0, Math.min(100, (decibels + 60) / 60 * 100));
  $("level").style.width = share + "%";
  $("level").parentElement.style.setProperty("--level", (share / 100).toFixed(4));  // for a look that draws the meter its own way: a needle, a row of lamps
  $("level").classList.toggle("hot", decibels > -1);
  $("level-text").textContent = value > 0 ? `peak ${decibels.toFixed(1)} dB of full scale (${value.toFixed(3)})` : "";
}
$("level-ticks").innerHTML = [-48, -36, -24, -12, 0].map(d => `<i style="--at:${(d + 60) / 60};left:${(d + 60) / 60 * 100}%"></i><span style="--at:${(d + 60) / 60};left:${(d + 60) / 60 * 100}%">${d}</span>`).join("");

function facts(id, rows) {
  $(id).innerHTML = rows.filter(row => row && row[1] !== null && row[1] !== "").map(([name, value]) => `<tr><td>${esc(name)}</td><td>${value}</td></tr>`).join("");
}

function drawLive(s) {
  const stamp = `${s.windows}|${s.running}|${s.heard}|${s.saved}|${s.error}|${s.check ? 1 : 0}`;
  level(s.running ? s.level : 0);
  if (stamp === drawn) return;
  drawn = stamp;
  const end = Math.max(s.heard, SPAN), from = end - SPAN, wide = $("live-strip").clientWidth;
  const x = t => (t - from) / SPAN * 100 + "%", width = t => t / SPAN * wide;
  const daisy = s.source === "daisy", steps = !!s.streaming;  // the session says itself whether it streams
  const settled = boxes(s.rows, from, end, x, width, ""), open = boxes(s.tail, from, end, x, width, steps ? "" : " open");  // a step's chord is final
  $("live-strip").innerHTML = settled + open;
  const last = $("live-strip").lastElementChild;
  if (last && s.running) last.classList.add("on");
  let ticks = "";
  for (let t = Math.ceil(from / 5) * 5; t <= s.heard - 4; t += 5) ticks += `<i style="left:${x(t)}"></i><span style="left:${x(t)}">${clock(t).replace(/\.\d$/, "")}</span>`;
  $("live-axis").innerHTML = ticks + (s.heard ? `<i style="left:${x(s.heard)}"></i><span class="end" style="left:${x(s.heard)}">${s.running ? "now, " : ""}${clock(s.heard)}</span>` : "");
  showChord("live", s.running || s.rows.length ? s.now : "", s.running ? "Listening" : "Not listening");
  $("go").textContent = s.running ? "Stop" : "Start";
  $("go").classList.toggle("stop", !!s.running);
  ["source", "window"].forEach(id => $(id).querySelectorAll("button").forEach(button => button.disabled = !!s.running || (button.dataset.value === "daisy" && known && !known.board.connected)));
  $("input").disabled = !!s.running;
  $("live-note").textContent = podded(s.error || s.note || "");
  const check = s.check ? (s.check.quiet ? `The last window was silence to the Daisy Pod; its sound and spectrogram are ${s.check.intact ? "bit for bit what this laptop computes" : "<b>different</b> from this laptop’s"}.`
    : `The Daisy Pod’s last window, run again on this laptop: the same chord on ${s.check.same} of ${s.check.frames} frames, sound and spectrogram ${s.check.intact ? "bit for bit" : "<b>different</b>"}.`) : "";
  facts("live-facts", s.windows ? [
    ["Listening to", esc(s.where)],
    ["Model runs on", daisy ? "The Daisy Pod (STM32H750, 480 MHz), by itself" : "This laptop, in the Daisy Pod’s code"],
    steps ? ["Step", `${s.window.toFixed(2)} s of sound, with a chord for each that is final when it comes`] : ["Window", `${s.window} s of sound, read again for every answer`],
    steps ? ["Time for one step", s.work ? `${(1000 * s.work).toFixed(s.work < 0.001 ? 2 : 1)} ms for the network and the decoder, ${daisy ? "the Daisy Pod’s own mean" : "this laptop’s mean"}. The front end’s time is not in it`
      : daisy ? "The Daisy Pod says it when listening stops" : ""]
      : ["Time for one window", `${s.took.toFixed(2)} s${daisy && s.work ? ` (${(s.work / Math.max(s.window, 0.01)).toFixed(2)} s per second of sound once the window is full)` : ""}`],
    ["Heard so far", `${clock(s.heard)} in ${s.windows} ${steps ? "steps" : "windows"}`],
    ["Checked against the laptop", check],
  ] : []);
  $("live-after").hidden = s.running || !s.rows.length;
  $("keep").hidden = daisy || !!s.saved;
  if (s.saved && !s.running) $("live-note").textContent = "Kept. It is in the Recording view.";
  if (!s.running && session && session.running) look();  // the Daisy Pod is free again
}

async function pollLive() {
  try {
    if (view === "live") {
      const s = await get("/api/live");
      if (s.rows) {
        const steps = inSteps(), ran = !!(session && session.running);
        drawLive(s);
        session = s;
        if (inSteps() !== steps || !!s.running !== ran) hint();  // a session that streams where the choice above says windows, or the reverse, or one that has started or ended
      }
    }
  } catch (error) { $("live-note").textContent = "The app has stopped. Run ./chords again."; }
  setTimeout(pollLive, 150);
}

$("keep").onclick = async () => {
  const answer = await post("/api/live/keep");
  if (answer.id) { drawn = ""; open("recording"); openRecording(answer.id); } else $("live-note").textContent = answer.error;
};
$("live-lab").onclick = () => {
  const rows = session.rows.concat(session.tail), text = rows.map(([a, b, label]) => `${a.toFixed(3)}\t${b.toFixed(3)}\t${label}\n`).join("");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], {type: "text/plain"}));
  link.download = "live_session.lab";
  link.click();
};

// -----------------------------------------------------------------------------------------------------------
// Recording
let shown = null, scale = 30, reference = null, watching = null;
// The scorer's rules in the README's words, for the two it reports, and in plain ones for the rest.
const RULES = {root: "Root", maj_or_min: "Root and major/minor", true_sevenths: "Seventh chords", mirex_majmin: "MIREX majmin", mirex_sevenths: "MIREX sevenths"};
const audio = $("audio");
const zoom = choice("zoom", () => layout());

async function listRecordings() {
  const found = await get("/api/recordings");
  $("list").innerHTML = found.length ? found.map(item => `<li data-id="${esc(item.id)}" class="${shown && shown.id === item.id ? "on" : ""}"><p class="item-name">${esc(item.name)}</p>
    <p class="item-sub">${clock(item.seconds).replace(/\.\d$/, "")} · ${new Date(item.created * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"})}${item.board ? " · on the Daisy Pod" : ""}${item.reference ? " · scored" : ""}${item.live ? " · live" : ""}</p></li>`).join("")
    : '<li class="item-sub" style="cursor:default">None yet.</li>';
  $("list").querySelectorAll("li[data-id]").forEach(item => item.onclick = () => openRecording(item.dataset.id));
}

async function openRecording(id) {
  const result = await get("/api/recording?id=" + encodeURIComponent(id));
  if (result.error) { $("result").hidden = true; $("empty").hidden = false; $("empty-title").textContent = `That recording could not be opened: ${result.error}`; return; }
  show(result, true);
  listRecordings();
}

// Which of an answer's rows holds the time t, by bisection, or -1 for none.
function rowAt(rows, t) {
  let low = 0, high = rows.length - 1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    if (t < rows[middle][0]) high = middle - 1; else if (t >= rows[middle][1]) low = middle + 1; else return middle;
  }
  return -1;
}

// The stretches where two answers name different roots (a chord against no chord counts; two spellings of one
// note do not).
function rootsDiffer(ours, theirs, seconds) {
  const cuts = [...new Set([0, seconds, ...ours.flatMap(r => [r[0], r[1]]), ...theirs.flatMap(r => [r[0], r[1]])])].filter(t => t >= 0 && t <= seconds).sort((a, b) => a - b);
  const root = (rows, t) => { const k = rowAt(rows, t); if (k < 0) return null; const chord = chordOf(rows[k][2]); return chord ? chord.root : -1; };
  const out = [];
  for (let k = 0; k + 1 < cuts.length; k++) {
    const middle = (cuts[k] + cuts[k + 1]) / 2, a = root(ours, middle), b = root(theirs, middle);
    if (a === null || b === null || a === b) continue;
    if (out.length && Math.abs(out[out.length - 1][1] - cuts[k]) < 1e-6) out[out.length - 1][1] = cuts[k + 1]; else out.push([cuts[k], cuts[k + 1]]);
  }
  return out;
}

function show(result, final) {
  const fresh = !shown || shown.id !== result.id;
  shown = result;
  $("empty").hidden = true;
  $("result").hidden = false;
  $("rec-name").textContent = result.name;
  const board = result.board;
  $("rec-sub").textContent = `${clock(result.seconds)} of sound. Model ${titled(result.model, result.model_mb, result.clip_seconds)}.` + (result.live ? " " + result.live : "");
  if (fresh) { audio.src = "/audio?id=" + encodeURIComponent(result.id); audio.load(); $("play").textContent = "Play"; }
  $("download").href = "/lab?id=" + encodeURIComponent(result.id);
  const clips = Math.ceil(result.seconds / result.clip_seconds);
  facts("rec-facts", [
    ["Length", `${clock(result.seconds)}, ${result.rows.filter(row => row[2] !== "N").length} chords named`],
    result.live ? ["How it was named", esc(result.live)] : ["Heard as", `${clips} clip${clips > 1 ? "s" : ""} of up to ${result.clip_seconds} s, each decoded by itself, as the Daisy Pod hears music` + (result.shifts > 1 ? `; ${result.shifts} shifts averaged` : "")],
    result.laptop_seconds ? ["This laptop, the Daisy Pod’s code", `${result.laptop_seconds.toFixed(2)} s: ${(result.seconds / result.laptop_seconds).toFixed(0)} times faster than the sound`] : null,
    board && board.used ? ["The Daisy Pod, by itself", `${board.seconds.toFixed(1)} s: ${board.rtf.toFixed(2)} s per second of sound, ${(1 / board.rtf).toFixed(1)} times faster than real time`] : null,
    board && board.used ? ["The two answers", `The Daisy Pod named the laptop’s chord on ${board.same.toLocaleString()} of ${board.frames.toLocaleString()} frames; its spectrogram is ${board.intact ? "the laptop’s, bit for bit" : "<b>different</b> from the laptop’s"}`] : null,
    board && !board.used ? ["The Daisy Pod", `Not used: ${esc(podded(board.why))}`] : null,
    !board && !final && !result.live ? ["The Daisy Pod", "Working"] : null,
    ["Kept in", `eval/own/${esc(result.id)}/`],
    result.reference_error ? ["Reference", esc(result.reference_error)] : null,
  ]);
  const scored = result.reference;
  $("scores-box").hidden = !scored;
  if (scored) $("scores").innerHTML = `<tr><th></th>${scored.rules.map(rule => `<th class="num">${esc(RULES[rule] || rule)}</th>`).join("")}</tr>` +
    Object.entries(scored.scores).map(([machine, found]) => `<tr><td class="who">${machine === "laptop" ? "This laptop" : "The Daisy Pod"}</td>${scored.rules.map(rule => `<td class="num">${found[rule] === null || Number.isNaN(found[rule]) ? "" : found[rule].toFixed(1)}</td>`).join("")}</tr>`).join("");
  $("chordlist").innerHTML = "<tr><th>Start</th><th>End</th><th>Chord</th><th>Notes</th></tr>" + result.rows.map(([start, end, label], k) => {
    const chord = chordOf(label);
    return `<tr data-row="${k}"><td>${clock(start)}</td><td>${clock(end)}</td><td>${esc(label)}</td><td>${chord ? chord.notes.join(" ") + (chord.bassNote ? `, over ${chord.bassNote}` : "") : ""}</td></tr>`;
  }).join("");
  $("chordlist").querySelectorAll("tr[data-row]").forEach(row => row.onclick = () => { audio.currentTime = shown.rows[+row.dataset.row][0]; tick(true); });
  $("rec-caption").textContent = "The sound’s waveform over the chords the model names, on one time axis." + (result.live || clips < 2 ? "" : " Dotted lines mark where one clip ends and the next begins.")
    + (board && board.used && !board.rows ? " The Daisy Pod’s answer is the same on every frame, so one lane stands for both." : "")
    + (scored ? " Rust marks show where the model’s root differs from the reference’s." : "") + " Click anywhere to move the playhead.";
  layout();
}

// Lays out the lanes at the chosen zoom: the waveform, the model's chords, the Daisy's if they differ, a
// reference's and where its roots differ, and the ruler.
function layout() {
  if (!shown) return;
  const seconds = shown.seconds, room = $("scroller").clientWidth;
  scale = zoom() === "whole" ? room / seconds : +zoom();
  const total = Math.max(seconds * scale, room), x = t => t * scale + "px", width = t => t * scale;
  const lanes = [["Sound", "wave", ""]];
  const board = shown.board && shown.board.used;
  lanes.push([board && shown.board.rows ? "Laptop" : "Model", "chords model", boxes(shown.rows, 0, seconds, x, width, "")]);
  if (board && shown.board.rows) lanes.push(["Daisy Pod", "chords", boxes(shown.board.rows, 0, seconds, x, width, "")]);
  if (shown.reference) {
    lanes.push(["Reference", "chords", boxes(shown.reference.rows, 0, seconds, x, width, "")]);
    lanes.push(["Root differs", "marks", rootsDiffer(shown.rows, shown.reference.rows, seconds).map(([a, b]) => `<i style="left:${x(a)};width:${Math.max(width(b - a), 1)}px"></i>`).join("")]);
  }
  const every = [1, 2, 5, 10, 20, 30, 60, 120].find(step => step * scale >= 70) || 300;
  let ruler = "";
  for (let t = 0; t <= seconds; t += every) ruler += `<i style="left:${x(t)}"></i><span style="left:${x(t)}">${clock(t).replace(/\.\d$/, "")}</span>`;
  let cuts = "";
  for (let t = shown.clip_seconds; t < seconds - 0.5 && !shown.live; t += shown.clip_seconds) cuts += `<div class="cut" style="left:${x(t)}"></div>`;
  $("track").style.width = total + "px";
  $("track").innerHTML = lanes.map(([, kind, inside]) => `<div class="lane ${kind}">${inside}</div>`).join("") + `<div class="lane ruler">${ruler}</div>${cuts}<div class="playhead" id="playhead"></div>`;
  $("names").innerHTML = lanes.map(([name, kind]) => `<p style="height:${kind === "wave" ? 76 : kind === "marks" ? 14 : 40}px">${name}</p>`).join("");
  wave($("track").querySelector(".wave"), seconds * scale);
  tick(true);
}

// The waveform, drawn in pieces because one canvas cannot be as wide as a long recording.
function wave(lane, wide) {
  const piece = 2000, ratio = window.devicePixelRatio || 1, high = 70, peaks = shown.peaks, per = shown.peak_seconds;
  for (let left = 0; left < wide; left += piece) {
    const canvas = document.createElement("canvas"), w = Math.min(piece, wide - left);
    canvas.width = Math.ceil(w * ratio); canvas.height = high * ratio;
    canvas.style.left = left + "px"; canvas.style.width = w + "px";
    const pen = canvas.getContext("2d");
    pen.scale(ratio, ratio);
    pen.fillStyle = themes.colour("--wave", "#5F6672");
    for (let px = 0; px < w; px++) {
      const first = Math.floor((left + px) / scale / per), last = Math.max(first + 1, Math.floor((left + px + 1) / scale / per));
      let loud = 0;
      for (let k = first; k < last && k < peaks.length; k++) loud = Math.max(loud, peaks[k]);
      const half = Math.max(0.5, loud / 1000 * (high / 2 - 1));
      pen.fillRect(px, high / 2 - half, 1, 2 * half);
    }
    lane.appendChild(canvas);
  }
}

// Moves the playhead, lights the chord under it, and keeps it in sight.
let lit = -2;
function tick(force) {
  if (!shown || view !== "recording") return;
  const t = audio.currentTime || 0, head = $("playhead");
  if (head) head.style.left = t * scale + "px";
  $("time").textContent = `${clock(t)} / ${clock(shown.seconds)}`;
  const k = rowAt(shown.rows, t);
  if (k !== lit || force) {
    lit = k;
    showChord("rec", k >= 0 ? shown.rows[k][2] : "", "");
    $("track").querySelectorAll(".model .box").forEach(box => box.classList.toggle("on", k >= 0 && +box.dataset.start === shown.rows[k][0]));
    $("chordlist").querySelectorAll("tr[data-row]").forEach(row => row.classList.toggle("on", +row.dataset.row === k));
    const row = $("chordlist").querySelector("tr.on");
    if (row && !audio.paused) row.scrollIntoView({block: "nearest"});
  }
  const scroller = $("scroller");
  if ($("follow").checked && !audio.paused) scroller.scrollLeft = Math.max(0, t * scale - 0.35 * scroller.clientWidth);
}
function frame() { tick(false); requestAnimationFrame(frame); }

$("play").onclick = () => { if (audio.paused) audio.play(); else audio.pause(); };
audio.onplay = () => $("play").textContent = "Pause";
audio.onpause = audio.onended = () => $("play").textContent = "Play";
$("track").onclick = event => { audio.currentTime = Math.max(0, Math.min(shown.seconds, (event.clientX - $("track").getBoundingClientRect().left) / scale)); tick(true); };
$("delete").onclick = async () => {
  if (!shown || !confirm(`Remove "${shown.name}" and its files in eval/own? This cannot be undone.`)) return;
  await post("/api/delete?id=" + encodeURIComponent(shown.id));
  audio.pause(); shown = null; $("result").hidden = true; $("empty").hidden = false; $("empty-title").textContent = "No recording open"; listRecordings();
};
window.addEventListener("resize", () => { if (shown && view === "recording") layout(); drawn = ""; });
// A change of look: what this script drew itself is drawn again, the chord's name and the waveform.
window.addEventListener("themechange", () => { drawn = ""; Object.entries(showing).forEach(([prefix, [label, idle]]) => showChord(prefix, label, idle)); if (shown && view === "recording") layout(); });
document.addEventListener("keydown", event => {
  if (["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(event.target.tagName)) return;
  if (event.key === " " && view === "recording" && shown) { event.preventDefault(); $("play").click(); }
  if (event.key === "f" || event.key === "F") $("figure").click();
});

// A new file: its sound goes to the app, then its chords are worked out and shown as they come
$("choose").onclick = () => $("file").click();
$("file").onchange = () => { if ($("file").files[0]) take($("file").files[0]); $("file").value = ""; };
$("use-reference").onchange = () => { if ($("use-reference").checked) $("reference").click(); else { reference = null; $("reference-name").textContent = ""; } };
$("reference").onchange = () => { reference = $("reference").files[0] || null; $("reference-name").textContent = reference ? `Reference: ${reference.name}` : ""; $("use-reference").checked = !!reference; };
const drop = $("drop");
["dragenter", "dragover"].forEach(kind => drop.addEventListener(kind, event => { event.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(kind => drop.addEventListener(kind, event => { event.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", event => { const file = event.dataTransfer.files[0]; if (file) take(file); });

async function take(file) {
  $("empty").hidden = true; $("result").hidden = false; $("progress").hidden = false;
  $("rec-name").textContent = file.name; $("rec-sub").textContent = ""; $("stage").textContent = "Reading the file"; $("progress-fill").style.width = "0";
  const sent = await post("/api/upload?name=" + encodeURIComponent(file.name), await file.arrayBuffer());
  if (reference) await post("/api/reference?id=" + encodeURIComponent(sent.id), await reference.text());
  const started = await post("/api/run", {id: sent.id, name: file.name, board: $("use-board").checked, shifts: $("use-shifts").checked ? 3 : 1, reference_name: reference ? reference.name : null});
  if (started.error) { $("stage").textContent = started.error; return; }
  watch(started.id);
}

async function watch(id) {
  watching = id;
  open("recording");
  $("empty").hidden = true; $("result").hidden = false; $("progress").hidden = false;
  let partial = false;
  while (watching === id) {
    const job = await get("/api/job?id=" + encodeURIComponent(id));
    if (job.error) { $("stage").textContent = job.error; break; }
    $("stage").textContent = job.stage + (job.done ? "" : " ...");
    $("progress-fill").style.width = (job.done ? 100 : Math.max(8, 100 * (job.progress || 0))) + "%";
    if (job.partial && !partial && !job.done) { partial = true; show(job.partial, false); }
    if (job.done && job.result) { show(job.result, true); $("progress").hidden = true; listRecordings(); look(); break; }
    await new Promise(wait => setTimeout(wait, 400));
  }
}

// -----------------------------------------------------------------------------------------------------------
// Start
(async () => {
  showChord("live", "", "Not listening");
  showChord("rec", "", "");
  await look();
  if (source() === "daisy") $("window").querySelector('[data-value="5"]').click();
  pollLive();
  frame();
  const start = known.start || {};
  if (start.job) watch(start.job);
  else if (start.view === "recording") open("recording");
  if (start.live && !(await get("/api/live")).running) {
    $("source").querySelector(`[data-value="${start.live}"]`).click();
    if (source() === start.live) $("go").click();
  }
})();
