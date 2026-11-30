// The four screens, each a list of rows (tui.js), and the line at the bottom. Everything shown comes from the
// feed's snapshot (feed.js); everything changed goes through feed.send.
import { h, heading, text, rule, blank, info, field, action, submenu, messagePopup } from "./tui.js";
import { describe } from "./chords.js";
import { chordBox, keyboard, timelineHeading, timeline, levelMeter } from "./widgets.js";

const WIDE = 49;  // cells across the left pane
const LINES = 12;  // lines of chords on one page of a recording, two chords to a line
const clock = (seconds) => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(1).padStart(4, "0")}`;
const date = (seconds) => new Date(seconds * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
const sourceText = (s) => s.choices.source.find(([value]) => value === s.settings.source)[1];
const locked = (s) => (s.settings.listening ? " Stop listening to change it." : "");
// A model's name in so many cells. A long one keeps its two ends, where such names differ.
const brief = (name, cells) => (name.length <= cells ? name : `${name.slice(0, cells - 22)}..${name.slice(-20)}`);

export function statusLine(s) {
  if (s.deploy.running) return "Sending a model to the Daisy. Do not unplug the board or close the app.";
  if (s.note) return s.note;
  const board = s.board.connected ? `${s.board.name} connected.` : `No Daisy: ${s.board.why}.`;
  // The line has 80 cells. The model's name gets what the rest leaves, and a long reason for no Daisy stands
  // alone.
  const [before, after] = [`${s.watching ? "WATCHING  " : ""}${board} Model `, `, ${s.model.sizeMB.toFixed(2)} MB.`];
  const room = 80 - before.length - after.length;
  return room >= 24 ? before + brief(s.model.name, room) + after : `${s.watching ? "WATCHING  " : ""}${board}`.slice(0, 80);
}

export const GENERAL_HELP = [
  "← →    Move between the screens",
  "↑ ↓    Move between the items of a screen",
  "Enter  Change the item, open it, or run it",
  "+ -    Step a setting up or down",
  "Space  Start or stop listening, from any screen",
  "PgDn   Turn the page of a recording's chords",
  "Esc    Close a box, or leave a sub-screen",
  "F1 ?   Show this help"
];

// One recording: its chords with their start times, a page at a time, and what was measured on it.
function chart(clip) {
  const body = h("div"), facts = h("div"), turner = h("button", "row");
  let detail = null, chords = [], page = 0;
  const pages = () => Math.max(1, Math.ceil(chords.length / (2 * LINES)));
  const turn = (by) => (app) => { page = (page + by + pages()) % pages(); app.refresh(); };

  function measured() {
    const board = detail.board, scored = detail.reference;
    const lines = [`${chords.length} chords in ${clock(detail.seconds)} of sound.`];
    if (board?.used) lines.push(`The Daisy: same chord on ${board.same} of ${board.frames} frames` + (board.intact ? "." : ", FEATURES DIFFER."));
    else if (board) lines.push(`The Daisy was not used: ${board.why}`);
    else lines.push(detail.live ? "Named live, by the board's code on this laptop." : "Worked out on this laptop, by the board's code.");
    if (scored) {
      const rules = ["maj_or_min", "true_sevenths"].filter((rule) => scored.rules.includes(rule));
      lines.push("Laptop score: " + (rules.length ? rules : scored.rules.slice(0, 2)).map((rule) => `${rule} ${scored.scores.laptop[rule].toFixed(1)}`).join(", "));
    } else if (detail.reference_error) lines.push("The reference could not be scored. The chords are kept.");
    return lines;
  }

  function update(state) {
    detail = state.recordings.find((item) => item.id === clip.id)?.detail ?? null;
    chords = (detail?.rows ?? []).filter(([, , label]) => label !== "N");
    page = Math.min(page, pages() - 1);
    const cells = chords.slice(2 * LINES * page, 2 * LINES * (page + 1)).map(([start, , label]) => `${clock(start).padStart(7)}  ${describe(label).name}`.padEnd(24));
    const lines = Array.from({ length: LINES }, (_, i) => (cells[i] ?? "") + (cells[LINES + i] ?? ""));
    if (!detail) lines[0] = "Reading the chords";
    if (detail?.error) lines[0] = detail.error;
    body.replaceChildren(...lines.map((line) => h("div", line ? "" : "blank", line)));
    facts.replaceChildren(...(detail?.rows ? measured() : []).map((line) => h("div", "", line.slice(0, WIDE))));
    turner.textContent = pages() > 1 ? `► Page ${page + 1} of ${pages()}` : "";
  }

  return {
    help: "The chords found in this recording, and when each one starts. Enter or PgDn turns the page. Esc goes back. The earlier page (Tools) plays it and draws its waveform.",
    keys: { PageDown: turn(1), PageUp: turn(-1) },
    rows: [heading(clip.name.slice(0, WIDE)), rule(), { el: body, update }, blank(), { el: facts }, { el: turner, enter: turn(1) }]
  };
}

export function tabs(feed) {
  const set = (key) => (value) => feed.send({ type: "set", key, value });
  let latest = null;
  feed.subscribe((state) => { latest = state; });

  const live = () => ({
    rows: [
      chordBox(),
      heading("Its Notes"),
      keyboard(),
      timelineHeading(),
      timeline(),
      blank(),
      levelMeter("Input Level"),
      field({
        label: "Listening",
        read: (s) => s.settings.listening,
        choices: () => [[true, "On"], [false, "Off"]],
        write: set("listening"),
        help: "Start or stop listening. While it is on, the chord of each window of sound is named and the keys light up with its notes. Space does the same from any screen."
      }),
      field({
        label: "Source",
        read: (s) => s.settings.source,
        choices: (s) => s.choices.source,
        write: set("source"),
        help: (s) => "Where the sound comes from. The Daisy's line input is worked out on the Daisy, by itself. A sound input of this laptop is worked out here, by the board's code." + locked(s)
      }),
      field({
        label: "Window",
        read: (s) => s.settings.windowSeconds,
        choices: (s) => s.choices.windowSeconds,
        write: set("windowSeconds"),
        help: (s) => "How much sound is read for each answer." + (s.session ? ` The last window took ${s.session.took.toFixed(2)} s to work out.` : "") + locked(s)
      })
    ]
  });

  const about = (clip) => `${date(clip.created)}. ` + (clip.live ? "A live session that was kept. " : "") + (clip.onDaisy ? "Run on the Daisy too. " : "") + (clip.scored ? "Scored against a reference. " : "")
    + "Enter shows its chords.";
  // The file the app is working on. One that failed is done too, by the app's count; why it failed is in a
  // box (feed.js).
  const working = { el: h("div"), update: (s) => { working.el.textContent = (!s.job ? "" : s.job.error ? "The last file was not read." : s.job.done ? "" : `Working: ${s.job.stage}`).slice(0, WIDE); } };
  const recording = (state) => ({
    help: "Files and kept sessions whose chords have been worked out. To add a sound file, drop it anywhere on this screen, or run ./chords song.wav.",
    rows: [
      heading("Recordings"),
      rule(),
      working,
      ...state.recordings.map((clip) => submenu({
        label: clip.name.slice(0, 36),
        note: clock(clip.seconds),
        help: about(clip),
        open: () => { feed.send({ type: "open", id: clip.id }); return chart(clip); }
      })),
      ...(state.recordings.length ? [] : [text("None yet.")])
    ]
  });

  const system = () => ({
    help: "What is running, and what it runs on. The processor and memory are the Daisy Seed's, from its data sheet. The times are measured in this session. Nothing here can be changed.",
    rows: [
      heading("System Overview"),
      rule(),
      heading("TinyChord"),
      info("Model", (s) => brief(s.model.name, 36)),
      info("Size", (s) => `${s.model.sizeMB.toFixed(2)} MB`),
      blank(),
      heading("Processor"),
      info("Type", (s) => s.board.chip),
      info("Speed", (s) => `${s.board.clockMHz}MHz`),
      info("Count", () => "1"),
      blank(),
      heading("System Memory"),
      info("Size", (s) => `${s.board.ramMB}MB`),
      blank(),
      info("Listening To", (s) => (s.session?.where ?? sourceText(s)).slice(0, 27), 21),
      info("Worked Out On", (s) => ((s.session ? s.session.onDaisy : s.settings.source === "daisy") ? `the ${s.board.name}, by itself` : "this laptop, board's code"), 21),
      info("Window", (s) => `${s.settings.windowSeconds} s of sound`, 21),
      info("Time for One Window", (s) => (s.session ? `${s.session.took.toFixed(2)} s` : "not measured yet"), 21),
      info("Heard So Far", (s) => (s.session ? `${clock(s.session.heard)} in ${s.session.windows} windows` : "nothing yet"), 21),
      info("Checked on Laptop", (s) => {
        const check = s.session?.check;
        if (!check) return s.session?.onDaisy ? "when listening stops" : "no Daisy session";
        return check.quiet ? `silence, ${check.intact ? "same bits" : "bits differ"}` : `${check.same} of ${check.frames}` + (check.intact ? " frames same" : ", bits differ");
      }, 21)
    ]
  });

  function saveChords(app) {
    const rows = latest.session?.rows ?? [];
    if (!rows.length) return app.open(messagePopup("Nothing to Save", ["No chord has been named in this session."]));
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([rows.map(([start, end, label]) => `${start.toFixed(3)}\t${end.toFixed(3)}\t${label}\n`).join("")], { type: "text/plain" }));
    link.download = "live_session.lab";
    link.click();
  }
  // The models to choose from, the one in use marked.
  const modelList = (state) => {
    const notice = h("div", "notice");
    const say = (s) => { notice.textContent = s.deploy.running ? `Sending ${brief(s.deploy.name, 30)}. ${s.deploy.stage}` : s.models.length ? "The model marked is the one the app uses. Enter chooses another." : ""; };
    return {
      rows: [
        heading("Models"),
        rule(),
        { el: notice, update: say },
        ...state.models.map((model) => {
          const row = action({
            label: brief(model.name, 36),
            help: `${model.name}, ${model.sizeMB.toFixed(2)} MB. Enter makes it the model the app uses, and sends it to the Daisy if the Daisy holds another. Sending takes minutes.`,
            confirm: "Use this model, and send it to the Daisy if the Daisy holds another? Do not unplug the board or close the app while it is sent.",
            run: () => feed.send({ type: "model", name: model.name })
          });
          row.update = (s) => { row.el.textContent = `${s.model.name === model.name ? "■" : " "} ${model.sizeMB.toFixed(2).padStart(5)} MB  ${brief(model.name, 36)}`; };
          return row;
        }),
        ...(state.models.length ? [] : [text("This app has no list of models."), text("Close it and run ./chords again.")])
      ]
    };
  };

  // The looks: this screen, and the earlier page in each look of its own. themes.js keeps their list and the
  // choice.
  const lookList = () => ({
    rows: [
      heading("Looks"),
      rule(),
      action({ label: "■ Text screen", help: "This screen: 80 by 25 characters, after the setup screen of a 1990s PC. It is the page the app opens.", run: () => {} }),
      ...(typeof themes === "undefined" ? [] : themes.list).map((look) => action({  // themes: themes.js, which index.html loads first
        label: `  ${look.name}`,
        help: `Opens the earlier page in its look "${look.name}". That page does the same job with a mouse, and plays recordings. "Text screen" in its Look menu comes back here.`,
        run: () => { themes.choose(look.id); location.href = "classic.html"; }
      }))
    ]
  });

  const tools = () => ({
    rows: [
      heading("Tools"),
      rule(),
      submenu({
        label: "Choose the Look",
        note: "",
        help: "How the app looks: this text screen, or the earlier page in one of its six looks, among them a red LED readout, a fluorescent display, an amber terminal and a hi-fi receiver.",
        open: lookList
      }),
      submenu({
        label: "Choose the Model",
        note: "",
        help: (s) => `The app uses ${s.model.name}. Choose another here: it becomes the app's model and is sent to the Daisy if the Daisy holds a different one.`,
        open: () => modelList(latest)
      }),
      action({
        label: "Reconnect to the Board",
        help: "Asks the app to look for the Daisy again. Use it after the cable was pulled or the board was reset. The bottom line says what it found.",
        run: () => feed.send({ type: "reconnect" })
      }),
      action({
        label: "Clear the Last 45 Seconds",
        help: "Empties the timeline on the Live screen. Listening carries on.",
        confirm: "Clear the chords on the Live screen?",
        run: () => feed.send({ type: "clear" })
      }),
      action({
        label: "Load Default Settings",
        help: "Goes back to the Daisy's line input and a 5 s window. It does nothing while listening is on.",
        confirm: "Go back to the Daisy's line input and a 5 s window?",
        run: () => set("source")("daisy")
      }),
      action({
        label: "Keep This Session as a Recording",
        help: "Keeps a finished session that was heard through this laptop: its sound and its chords. A session heard by the Daisy leaves no sound on this laptop to keep.",
        run: () => feed.send({ type: "keep" })
      }),
      { ...action({ label: "Save This Session's Chords (.lab)", help: "Downloads the chords named in this session, with their times, as a .lab file. It holds the last 400 chords at most." }), enter: saveChords },
      action({
        label: "Open the Earlier Page",
        help: "The page this screen replaced as the first one. It takes a dropped file, plays a recording under its waveform, scores it against a reference, and has the Look menu.",
        run: () => { location.href = "classic.html"; }
      })
    ]
  });

  return [
    { title: "Live", build: live },
    { title: "Recording", build: recording, made: (s) => s.recordings.map((item) => item.id).join() },
    { title: "System", build: system },
    { title: "Tools", build: tools }
  ];
}
