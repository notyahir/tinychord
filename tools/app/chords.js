// Chord names: what a label means, how it is written on the screen, how it is said, and its notes on the
// keyboard.
//
// A label is a root, a kind after a colon and a bass after a slash, as the model prints them: "F:min7",
// "Bb:maj/3", "G:sus4(b7)". "N" is no chord and is not given to this file. The reading is the earlier page's
// (chordOf in app.js), written with # and b because the screen's font has no sharp or flat sign.

const PITCH = { C: 0, "C#": 1, Db: 1, D: 2, "D#": 3, Eb: 3, E: 4, Fb: 4, "E#": 5, F: 5, "F#": 6, Gb: 6, G: 7, "G#": 8, Ab: 8, A: 9, "A#": 10, Bb: 10, B: 11, Cb: 11, "B#": 0 };
const LETTERS = "CDEFGAB";
const NATURAL = [0, 2, 4, 5, 7, 9, 11];
// Which step of the scale a note so many semitones above the root is written as: a third stays a third.
const STEP = { 0: 1, 1: 2, 2: 2, 3: 3, 4: 3, 5: 4, 6: 5, 7: 5, 8: 5, 9: 6, 10: 7, 11: 7 };
// Semitones above the root of a degree named in a label: the 9 of "(9)", the 3 of "/3".
const DEGREE = { 1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11, 9: 14, 10: 16, 11: 17, 13: 21 };
// A kind: its notes in semitones above the root, how it is written after the root, and how it is said.
const KINDS = {
  maj: [[0, 4, 7], "", "major"],
  min: [[0, 3, 7], "m", "minor"],
  dim: [[0, 3, 6], "dim", "diminished"],
  aug: [[0, 4, 8], "aug", "augmented"],
  sus4: [[0, 5, 7], "sus4", "suspended fourth"],
  sus2: [[0, 2, 7], "sus2", "suspended second"],
  maj6: [[0, 4, 7, 9], "6", "major sixth"],
  min6: [[0, 3, 7, 9], "m6", "minor sixth"],
  7: [[0, 4, 7, 10], "7", "dominant seventh"],
  maj7: [[0, 4, 7, 11], "maj7", "major seventh"],
  min7: [[0, 3, 7, 10], "m7", "minor seventh"],
  minmaj7: [[0, 3, 7, 11], "mMaj7", "minor major seventh"],
  hdim7: [[0, 3, 6, 10], "m7b5", "half-diminished seventh"],
  dim7: [[0, 3, 6, 9], "dim7", "diminished seventh"],
  9: [[0, 4, 7, 10, 14], "9", "dominant ninth"],
  maj9: [[0, 4, 7, 11, 14], "maj9", "major ninth"],
  min9: [[0, 3, 7, 10, 14], "m9", "minor ninth"],
  11: [[0, 4, 7, 10, 14, 17], "11", "dominant eleventh"],
  13: [[0, 4, 7, 10, 14, 21], "13", "dominant thirteenth"]
};
const KEYS = 24;  // the keyboard on the screen: two octaves from C

// Semitones above the root for a degree such as "b7" or "#11", or null.
function above(degree) {
  const found = /^([b#]*)(\d+)$/.exec(degree ?? "");
  if (!found || !(found[2] in DEGREE)) return null;
  return DEGREE[found[2]] + found[1].split("#").length - found[1].split("b").length;
}

// The step of the scale a degree is written as: a b7 is a seventh, a 9 is a second.
const stepOf = (degree) => (+/\d+$/.exec(degree)[0] - 1) % 7 + 1;

// A chord's note, spelled from its root: E flat minor seventh is Eb Gb Bb Db, not Eb F# Bb C#.
function spell(rootName, up, step) {
  const letter = (LETTERS.indexOf(rootName[0]) + (step || STEP[((up % 12) + 12) % 12]) - 1) % 7;
  const off = ((PITCH[rootName] + up - NATURAL[letter]) % 12 + 18) % 12 - 6;
  return LETTERS[letter] + (off > 0 ? "#" : "b").repeat(Math.abs(off));
}

const aloud = (note) => note[0] + ({ b: " flat", "#": " sharp" }[note[1]] ?? "");

// What to show for a label: `name` as it is written ("Dm7", "Bb/D"), `words` as it is said, and `notes`, each
// with its spelled name and its key, 0 being the keyboard's lowest C. A label that cannot be read is shown as
// it came.
export function describe(label) {
  const found = /^([A-G][#b]?)(?::([^/]*))?(?:\/(.+))?$/.exec(label ?? "");
  if (!found) return { name: label ?? "", words: "", notes: [] };
  const [, root, kind, under] = found;
  const split = /^([^()]*)\(([^()]*)\)$/.exec(kind || "maj");
  const base = split ? split[1] || "maj" : kind || "maj";
  const added = split ? split[2].split(",").map((part) => part.trim()).filter((part) => part && !part.startsWith("*")) : [];
  const known = KINDS[base];

  const steps = new Map((known ? known[0] : [0]).map((up) => [up, 0]));  // a note, and the step it is written as if the label says
  for (const part of added) if (above(part) !== null) steps.set(above(part), stepOf(part));
  let [written, said] = known ? known.slice(1) : [base, base];
  if (base === "sus4" && added.join() === "b7") [written, said] = ["7sus4", "dominant seventh, suspended fourth"];
  else if (added.length) [written, said] = [`${written}(${added.join(",")})`, `${said}, with ${added.join(" and ")}`];

  // A bass note that is not the root goes in the lower octave, and the chord above it
  const bass = above(under) === null || above(under) % 12 === 0 ? null : above(under);
  const lowest = bass === null ? 0 : 12;
  const notes = [...steps].sort((a, b) => a[0] - b[0]).map(([up, step]) => {
    let key = lowest + PITCH[root] + up;
    while (key >= KEYS) key -= 12;
    return { name: spell(root, up, step), key };
  });
  const bassName = bass === null ? "" : spell(root, bass, stepOf(under));
  if (bass !== null) notes.unshift({ name: bassName, key: (PITCH[root] + bass) % 12, bass: true });
  return {
    name: root + written + (bassName && "/" + bassName),
    words: `${aloud(root)} ${said}` + (bassName && `, ${aloud(bassName)} in the bass`),
    notes
  };
}
