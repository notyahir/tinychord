// The rows of the Live screen that draw: the chord now, its notes on a keyboard, the last 45 seconds, the
// input's level.
import { h } from "./tui.js";
import { describe } from "./chords.js";

var SHOWN = 45;  // seconds on the timeline, one cell each
var WHITE_KEYS = [0, 2, 4, 5, 7, 9, 11];
function liveChord({ settings, segments, stopping }) {
  const last = segments.at(-1);
  return settings.listening && !stopping && last && last.label !== "N" ? describe(last.label) : null;
}
function quietReason({ board, settings, segments, stopping, note }) {
  if (stopping) return ["Stopping", settings.source === "daisy" ? "Checking the last window on the laptop" : ""];
  if (!settings.listening) return settings.source === "daisy" && !board.connected ? ["No board", "Tools: Reconnect to the Board"] : ["Stopped", "Space starts listening"];
  if (!segments.length) return ["Listening", "Waiting for the first answer"];
  if (note) return ["Silence", "Nothing is coming in"];
  return ["No chord", "The model names no chord here"];
}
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
    update(state) {
      const chord = liveChord(state);
      const [quiet, reason] = chord ? [] : quietReason(state);
      title.textContent = `Chord Now ${state.answers % 2 ? "♪" : "♫"}`;
      name.textContent = chord?.name ?? quiet;
      words.textContent = chord?.words ?? reason;
      big.className = `chord-name ${chord ? chord.name.length > 9 ? "long" : "" : "quiet"}`;
      pace.textContent = state.settings.listening && state.secondsPerWindow != null ? `new answer every ${state.secondsPerWindow.toFixed(1)} s` : "";
    }
  };
}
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
    update(state) {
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
function timelineHeading() {
  const el = h("h2", "heading split");
  const key = h("span");
  key.append(h("span", "settled", "■"), " settled ", h("span", "tentative", "■"), " may change");
  el.append(h("span", "", `Last ${SHOWN} Seconds`), key);
  return { el };
}
function timeline() {
  const rows = [h("div", "timeline-labels"), h("div", "timeline-labels")];
  const blocks = h("div");
  const strip = h("div", "timeline-strip", "·".repeat(SHOWN));
  const el = h("div", "timeline");
  strip.append(blocks);
  el.append(rows[0], strip, rows[1]);
  const cells = (seconds) => `calc(${seconds.toFixed(2)} * var(--cw))`;
  return {
    el,
    update({ now, segments }) {
      const from = now - SHOWN;
      const names = [[], []], marks = [];
      const free = [0, 0];
      let before = {};
      for (const seg of segments) {
        if (seg.end <= from || seg.label === "N") {
          before = seg;
          continue;
        }
        const left = Math.max(seg.start, from) - from;
        const kind = seg.settled ? "" : "tentative";
        const block = h("span", `segment ${kind}`);
        block.style.left = cells(left);
        block.style.width = cells(seg.end - from - left);
        marks.push(block);
        const text = describe(seg.label).name;
        const sameChord = before.label === seg.label && before.end === seg.start;
        const at = Math.min(left, SHOWN - text.length);
        const row = free.findIndex((cell) => at >= cell);
        if (!sameChord && row >= 0) {
          const name = h("span", kind, text);
          name.style.left = cells(at);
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
function levelMeter(label) {
  const fill = h("div", "meter-fill");
  const track = h("div", "meter-track");
  const value = h("span", "meter-value");
  const el = h("div", "row meter");
  track.append(fill);
  el.append(h("span", "", label), track, value);
  return {
    el,
    update({ levelDb }) {
      const lit = levelDb == null ? 0 : Math.max(0, Math.min(28, Math.round((levelDb + 56) / 2)));
      fill.style.width = `calc(${lit} * var(--cw))`;
      value.textContent = levelDb == null ? "" : Number.isFinite(levelDb) ? `${Math.round(levelDb)} dB` : "none";
    }
  };
}

export { chordBox, keyboard, timelineHeading, timeline, levelMeter };
