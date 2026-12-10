// The rows of the Live screen that draw: the chord now, its notes on a keyboard, the last 45 seconds, the
// input's level.
import { h, cut } from "./tui.js";
import { describe } from "./chords.js";

var SHOWN = 45;  // seconds on the timeline, one cell each
var WHITE_KEYS = [0, 2, 4, 5, 7, 9, 11];
function liveChord({ settings, segments, starting }) {
  const last = segments.at(-1);
  return settings.listening && !starting && last && last.label !== "N" ? describe(last.label) : null;
}
// Why there is no chord to show: the large word, and the line under it. A start that was asked for while the
// last session is still ending waits for it.
function quietReason({ board, settings, segments, starting, ending, silent }) {
  if (starting) return ["Starting", ending ? "Once the last session has ended" : settings.source === "daisy" ? "Telling the Daisy Pod to listen" : "Opening the sound input"];
  if (!settings.listening) return settings.source === "daisy" && !board.connected ? ["No Daisy Pod", "Tools: Reconnect to the Daisy Pod"] : ["Stopped", "Space starts listening"];
  if (!segments.length) return ["Listening", "Waiting for the first answer"];
  if (silent) return ["Silence", "Nothing is coming in"];
  return ["No chord", "The model names no chord here"];
}
// The newest chord, as many times the text size as fits its box, six at most. The note in the title flips
// with every answer.
function chordBox() {
  const title = h("span", "box-title");
  const name = h("span");
  const big = h("div", "chord-name");
  const words = h("span", "chord-spoken");
  const pace = h("span", "chord-note");
  const el = h("div", "chordbox box");
  big.append(name);
  el.append(title, big, words, pace);
  return {
    el,
    update(state, cells) {
      const chord = liveChord(state);
      const [quiet, reason] = chord ? [] : quietReason(state);
      const shown = chord?.name ?? quiet;
      const room = cells - 4;  // the box less its frame and a cell of air at each end
      title.textContent = `Chord Now ${state.answers % 2 ? "♪" : "♫"}`;
      name.textContent = shown;
      name.style.fontSize = `${Math.max(1, Math.min(chord ? 6 : 4, Math.floor(room / shown.length)))}em`;
      words.textContent = cut(chord?.words ?? reason, room - 2);
      big.className = `chord-name ${chord ? "" : "quiet"}`;
      pace.textContent = state.settings.listening && !state.starting && state.secondsPerWindow != null ? `new answer every ${state.secondsPerWindow.toFixed(1)} s` : "";
    }
  };
}
// Two octaves of piano keys, in the middle of the pane. The notes of the chord light up with their names.
function keyboard() {
  const el = h("div", "keyboard");
  const keys = [];
  for (let octave = 0; octave < 2; octave++) {
    WHITE_KEYS.forEach((semitone, i) => {
      keys[12 * octave + semitone] = el.appendChild(h("span", "key white"));
      if (WHITE_KEYS.includes((semitone + 1) % 12)) return;
      const black = el.appendChild(h("span", "key black"));
      black.style.left = `calc(${3 * (7 * octave + i + 1) - 1} * var(--cw))`;
      keys[12 * octave + semitone + 1] = black;
    });
  }
  return {
    el,
    update(state, cells) {
      el.style.marginLeft = `calc(${Math.floor((cells - 42) / 2)} * var(--cw))`;
      for (const key of keys) {
        key.classList.remove("lit", "bass");
        key.textContent = "";
      }
      for (const note of liveChord(state)?.notes ?? []) {
        keys[note.key].classList.add("lit");
        keys[note.key].classList.toggle("bass", !!note.bass);
        keys[note.key].textContent = note.name;
      }
    }
  };
}
// The keyboard's heading. At its right it says where the decoder's two settings stand, while they act on the
// chords shown: the app's two for a laptop's windows, the Daisy Pod's two knobs when it names the chords.
function notesHeading() {
  const el = h("h2", "heading split");
  const turned = h("span");
  el.append(h("span", "", "Chord Notes"), turned);
  const signed = (number) => (number > 0 ? `+${number}` : `${number}`);
  return {
    el,
    update({ decoder }) {
      turned.textContent = decoder?.acts ? `Changes ${signed(decoder.change)}  Sevenths ${signed(decoder.seventh)}` : "";
    }
  };
}
// The timeline's heading, with the key to its two colours at the right. Chords that come in steps are final
// when they come, so there the key is left out.
function timelineHeading() {
  const el = h("h2", "heading split");
  const key = h("span");
  key.append(h("span", "settled", "■"), " settled ", h("span", "tentative", "■"), " may change");
  el.append(h("span", "", `Last ${SHOWN} Seconds`), key);
  return { el, update: ({ settings }) => { key.hidden = settings.inSteps; } };
}
// A block per chord, newest at the right, with its name above or below. A second is one cell, or one and a
// half where the pane has the room.
function timeline() {
  const rows = [h("div", "timeline-labels"), h("div", "timeline-labels")];
  const blocks = h("div");
  const strip = h("div", "timeline-strip", "·");
  const el = h("div", "timeline");
  strip.append(blocks);
  el.append(rows[0], strip, rows[1]);
  const width = (count) => `calc(${count.toFixed(2)} * var(--cw))`;
  return {
    el,
    update({ now, segments }, cells) {
      const per = cells >= 1.5 * SHOWN ? 1.5 : 1;  // cells to a second
      const across = SHOWN * per;
      el.style.width = width(across);
      el.style.marginLeft = width(Math.floor((cells - across) / 2));
      strip.firstChild.data = "·".repeat(Math.ceil(across));
      const from = now - SHOWN;
      const names = [[], []], marks = [];
      const free = [0, 0];  // the first cell the next name may start in, in each row of names
      let before = {};
      for (const seg of segments) {
        if (seg.end <= from || seg.label === "N") {
          before = seg;
          continue;
        }
        const left = (Math.max(seg.start, from) - from) * per;
        const kind = seg.settled ? "" : "tentative";
        const block = h("span", `segment ${kind}`);
        block.style.left = width(left);
        block.style.width = width((seg.end - from) * per - left);
        marks.push(block);
        // A chord that crosses into the newest window comes as two segments, and is named once
        const text = describe(seg.label).name;
        const sameChord = before.label === seg.label && before.end === seg.start;
        const at = Math.min(left, across - text.length);
        const row = free.findIndex((cell) => at >= cell);
        if (!sameChord && row >= 0) {
          const name = h("span", kind, text);
          name.style.left = width(at);
          names[row].push(name);
          free[row] = at + text.length + 1;
        }
        before = seg;
      }
      rows.forEach((el2, i) => el2.replaceChildren(...names[i]));
      blocks.replaceChildren(...marks);
    }
  };
}
// "Input Level  ||||||||        -18 dB", from -56 dB up: 2 dB to a cell, or 1 where the pane has the room.
function levelMeter(label) {
  const fill = h("div", "meter-fill");
  const track = h("div", "meter-track");
  const value = h("span", "meter-value");
  const el = h("div", "row meter");
  track.append(fill);
  el.append(h("span", "", label), track, value);
  return {
    el,
    update({ levelDb }, cells) {
      const length = cells >= 72 ? 56 : 28;  // cells of the meter
      el.style.setProperty("--meter", length);
      const lit = levelDb == null ? 0 : Math.max(0, Math.min(length, Math.round((levelDb + 56) * length / 56)));
      fill.style.width = `calc(${lit} * var(--cw))`;
      value.textContent = levelDb == null ? "" : Number.isFinite(levelDb) ? `${Math.round(levelDb)} dB` : "none";
    }
  };
}

export { chordBox, notesHeading, keyboard, timelineHeading, timeline, levelMeter };
