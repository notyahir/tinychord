// The four screens, each a list of rows (tui.js), and the line at the bottom. Everything shown comes from the
// feed's snapshot (feed.js); everything changed goes through feed.send.
import { h, cut, heading, text, rule, blank, info, field, slider, action, submenu, messagePopup, confirmPopup } from "./tui.js";
import { describe } from "./chords.js";
import { chordBox, notesHeading, keyboard, timelineHeading, timeline, levelMeter } from "./widgets.js";

const WIDE = 49;  // cells across the left pane
const LINES = 12;  // lines of chords on one page of a recording
const clock = (seconds) => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(1).padStart(4, "0")}`;
const date = (seconds) => new Date(seconds * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
const sourceText = (s) => s.choices.source.find(([value]) => value === s.settings.source)[1];
// What the System screen's facts about listening are about: the session that runs or the last one that ran,
// and before the first, the settings it would start with.
const listened = (s) => s.session ?? s.settings;
// Whether those facts are the Daisy Pod's.
const onDaisy = (s) => (s.session ? s.session.onDaisy : s.settings.source === "daisy");
// The model that names the chords: the streaming model where they come in steps, the app's own elsewhere. `of`
// is the session shown, or the settings for what a start would do now.
const naming = (s, of = listened(s)) => (of.inSteps ? s.stream.model : s.model);
// The Daisy Pod's streaming program reads no window, so the Live screen has none to choose then.
const noWindow = (s) => s.settings.inSteps && s.settings.source === "daisy";
// Why a setting cannot be changed now, if it cannot.
const locked = (s) => s.settings.listening && "Stop listening to change this. A session keeps the settings it was started with.";
// Why the decoder's two settings cannot be moved from here now, if they cannot. The app's own act on the windows
// of a laptop session. A Daisy Pod that names the chords has its two knobs for them, and the sliders show those.
const noDecoder = (s) => (!s.decoder ? "This app was started before it had this setting. Close it and run ./chords again."
  : s.decoder.pod ? (s.decoder.why === "no screen" ? "This Daisy Pod does not read its knobs: it found no screen, and takes itself for a board with no knobs."
    : s.decoder.why === "older app" ? "This app was started before it read the Daisy Pod's knobs. Close it and run ./chords again."
    : s.decoder.why === "older program" ? "The Daisy Pod's program is from before it read its knobs for the app. Flash the program again."
    : s.settings.inSteps ? "The streaming model has no such setting."
    : "On the Daisy Pod its own knobs set this: knob 1 Changes, knob 2 Sevenths. This shows where they stand while it listens.")
  : s.settings.inSteps && "The streaming model has no such setting. To try it, choose a window on the Live screen.");
// A folder's name in so many cells. A long one keeps its two ends, where such names differ.
const brief = (name, cells) => (name.length <= cells ? name : `${name.slice(0, cells - 22)}..${name.slice(-20)}`);
// A model's megabytes. The app cannot say them for the streaming model if its file is not on this laptop.
const megabytes = ({ sizeMB }) => (sizeMB == null ? "not known" : `${sizeMB.toFixed(2)} MB`);
// A model as the README names it: TinyChord and the megabytes of its weights. The folder `full` holds
// ChordFormer as its authors released it. The streaming model reads no clip, and has "stream" where a
// version has its clip length.
const sized = ({ sizeMB }) => (sizeMB == null ? "TinyChord" : `TinyChord-${sizeMB.toFixed(sizeMB < 1 ? 2 : 1)}MB`);
const titled = (model) => (model.name === "full" ? "ChordFormer as released" : model.name.startsWith("stream_") ? `${sized(model)}-stream` : sized(model));
// A version, as the README names one: the model and the seconds of sound it reads at once, TinyChord-6.4MB-5s
// for a 5 s window and TinyChord-6.4MB-80s for a file's 80 s clips.
const version = (model, seconds) => (model.name === "full" || model.name.startsWith("stream_") ? titled(model) : `${titled(model)}-${seconds}s`);
// A time for one step, which is milliseconds on the Daisy Pod and less on the laptop.
const millis = (seconds) => `${(1000 * seconds).toFixed(seconds < 0.001 ? 2 : 1)} ms`;
// The model that is on its way to the Daisy Pod, if what is sent is one of the app's models, and the notice of
// a list for whatever is on its way.
const sentModel = (s) => s.models.find((model) => model.name === s.deploy.name);
const sendingLine = (s) => `${sentModel(s) ? `Sending ${titled(sentModel(s))}` : `Flashing the Daisy Pod with ${s.deploy.name}`}. ${s.deploy.stage}`;
// The one folder the README names otherwise than by its megabytes: the 256 KB program runs this model as
// TinyChord-256KB-5s. The app runs it in the main program, so the list names it by its megabytes like the rest.
const IN_256K = "distilled_prune_93.75_conv75_heads75_rank24_mrank24_every4_3bit_cut9_packed";
// What the app says when a send has ended, with each model's folder turned into the name the README gives
// it: the app names folders, as the terminal tools do. The longest folder first, because one folder's name is
// the start of another's.
export const renamed = (sentence, s) => [...s.models, s.stream.model].sort((a, b) => b.name.length - a.name.length).reduce((said, model) => said.replaceAll(model.name, titled(model)), sentence);
// Cells that let a reason for no Daisy Pod still say what is wrong when it is cut: "The Daisy Pod does not answer.."
const SAYS = 31;
// The scorer's two rules, in the README's words.
const RULES = { maj_or_min: "root and major/minor", true_sevenths: "sevenths" };

// The top bar's lamp: whether it is listening, whatever screen is open, and how much it has heard. It names no
// device: the device that hears the sound need not be the one the model runs on, and the bottom line says that.
export function lampLine(s) {
  if (s.starting) return ["Starting", true];
  if (!s.settings.listening) return ["Stopped", false];
  return [`■ Listening ${Math.floor(s.now / 60)}:${String(Math.floor(s.now % 60)).padStart(2, "0")}`, true];
}

// The bottom line, on every screen: which model runs on which device, then what is plugged in. A model "is
// running" while the app listens, and "will run" on a start. The line has `cells` cells, fewer while the hint
// for Q stands at its right. The two sentences at the top are not cut: the hint gives way to them (textmode.css).
export function statusLine(s, cells) {
  if (s.deploy.running) return `${sentModel(s) ? "Sending a model to the Daisy Pod" : "Flashing the Daisy Pod"}. Do not unplug it or close the app.`;
  if (s.note) return s.note;
  const watching = s.watching ? "WATCHING  " : "";
  const fits = (line) => watching.length + line.length <= cells;
  // The session while one runs and has answered, and otherwise what a start would use
  const now = s.settings.listening && !s.starting && s.session;
  const daisy = now ? now.onDaisy : s.settings.source === "daisy";
  const runs = s.settings.listening && !s.starting ? "is running" : "will run";
  // The Daisy Pod is the source and none can be used, so nothing would run: the reason leads, and stands alone
  // where the model does not fit beside it
  if (daisy && !s.board.connected) {
    const whole = `${s.board.why} Model ${titled(naming(s, s.settings))}.`;
    return cut(watching + (fits(whole) ? whole : s.board.why), cells);
  }
  // On the Daisy Pod it is the model the Daisy Pod holds, the streaming model while it runs the streaming
  // program. A session that has answered says itself which of the two it is
  if (daisy) return cut(`${watching}${titled(now ? naming(s, now) : s.board.model)} ${runs} on the ${s.board.name}.`, cells);
  const first = `${titled(naming(s, now || s.settings))} ${runs} on this laptop.`;
  const whole = `${first} ${s.board.connected ? `A ${s.board.name} is connected.` : s.board.why}`;
  // What is plugged in may not fit after it: a long reason for no Daisy Pod, or the hint at the line's end.
  // It is cut where SAYS cells are left for it, and left out where they are not
  return cut(watching + (fits(whole) || cells - watching.length - first.length - 1 >= SAYS ? whole : first), cells);
}

export const GENERAL_HELP = [
  "← →    Move between the screens",
  "↑ ↓    Move between the items of a screen",
  "Enter  Change the item, open it, or run it",
  "+ -    Step a setting up or down",
  "Space  Start or stop listening, from any screen",
  "PgDn   Turn the page of a recording's chords",
  "Esc    Close a box, or leave a sub-screen",
  "Q      Hide or show the keys and help",
  "F1 ?   Show this help"
];

// One recording: its chords with their start times, a page at a time, what was measured on it, and its
// sound to play. While it plays, the chord that sounds is marked and the page follows it. A chord takes 24
// cells, so the pane holds two columns of them, and three when the side pane is closed.
function chart(clip, feed) {
  const body = h("div"), facts = h("div"), player = h("button", "row wide"), turner = h("button", "row");
  const sound = new Audio(`/audio?id=${encodeURIComponent(clip.id)}`);
  let detail = null, chords = [], page = 0, across = 2, wide = WIDE, silent = false;  // silent: the sound could not be read
  const onPage = () => across * LINES;
  const pages = () => Math.max(1, Math.ceil(chords.length / onPage()));
  const turn = (by) => () => { page = (page + by + pages()) % pages(); draw(); };
  const play = () => { if (!silent) sound.paused ? sound.play() : sound.pause(); };

  function measured() {
    const board = detail.board, scored = detail.reference;
    const lines = [`${chords.length} chords in ${clock(detail.seconds)}, by ${version({ name: detail.model, sizeMB: detail.model_mb }, detail.clip_seconds)}.`];
    // Each of these has one line of the pane, 49 cells, and is cut if it is longer. So a fault leads its line,
    // and the usual lines fit: an hour's frames, and the reason that no Daisy Pod is plugged in.
    if (board?.used) lines.push(`Daisy Pod: ${board.intact ? "same" : "SPECTROGRAM DIFFERS. Same"} chord on ${board.same} of ${board.frames} frames.`);
    else if (board) lines.push(`Daisy Pod: not used, ${board.why}`);
    else lines.push(!detail.live ? "Worked out on the laptop by the Daisy Pod's code." : detail.model.startsWith("stream_") ? "Named live on the laptop by the streaming model." : "Named live on the laptop by the Daisy Pod's code.");
    // A kept session whose windows had the decoder's two settings off the middle: its chords are not what the
    // file's would be
    const turned = (detail.knobs ?? []).filter(([change, seventh]) => change || seventh);
    const signed = (number) => (number > 0 ? `+${number}` : `${number}`);
    if (turned.length) lines.push(detail.knobs.length > 1 ? "Decoder: Changes and Sevenths were moved." : `Decoder: Changes ${signed(turned[0][0])}, Sevenths ${signed(turned[0][1])}.`);
    if (scored) {
      const rules = ["maj_or_min", "true_sevenths"].filter((rule) => scored.rules.includes(rule));
      lines.push("Score: " + (rules.length ? rules : scored.rules.slice(0, 2)).map((rule) => `${RULES[rule] ?? rule} ${scored.scores.laptop[rule].toFixed(1)}`).join(", "));
    } else if (detail.reference_error) lines.push("The reference could not be scored. The chords are kept.");
    return lines;
  }

  function draw() {
    const now = sound.paused ? -1 : chords.findLastIndex(([start]) => start <= sound.currentTime);
    if (now >= 0) page = Math.floor(now / onPage());
    page = Math.min(page, pages() - 1);
    const first = onPage() * page;
    const shown = chords.slice(first, first + onPage()).map(([start, , label], i) => h("span", first + i === now ? "sounding" : "", `${clock(start).padStart(7)}  ${describe(label).name}`.padEnd(24)));
    body.replaceChildren(...Array.from({ length: LINES }, (_, i) => {
      const line = h("div", shown[i] ? "" : "blank");
      line.append(...Array.from({ length: across }, (_, column) => shown[column * LINES + i]).filter(Boolean));
      return line;
    }));
    if (!detail) body.firstChild.replaceWith(h("div", "", "Reading the chords"));
    if (detail?.error) body.firstChild.replaceWith(h("div", "", detail.error));
    facts.replaceChildren(...(detail?.rows ? measured() : []).map((line) => h("div", "", cut(line, wide))));
    player.replaceChildren(h("span", "", silent ? "  No sound to play" : sound.paused ? "► Play" : "■ Pause"),
      h("span", "", silent ? "" : `${clock(sound.currentTime)} of ${clock(detail?.seconds ?? clip.seconds)}`));
    turner.textContent = `► Page ${page + 1} of ${pages()}`;
  }
  sound.ontimeupdate = sound.onplay = sound.onpause = draw;
  sound.onerror = () => { silent = true; draw(); };

  function update(state, cells) {
    across = Math.floor(cells / 24);
    wide = cells;
    detail = state.recordings.find((item) => item.id === clip.id)?.detail ?? null;
    chords = (detail?.rows ?? []).filter(([, , label]) => label !== "N");
    draw();
  }
  const remove = action({ label: "Remove This Recording", does: "Remove", help: "Takes this recording off the list and deletes its folder in eval/own/: its chords, and its sound if the app saved it there. A file named to ./chords stays where it is." });
  remove.enter = (app) => app.open(confirmPopup(remove.name, "Remove this recording and its chords? This cannot be undone.", () => { feed.send({ type: "remove", id: clip.id }); app.back(); }));

  return {
    help: "The chords found in this recording, and when each one starts.",
    keys: { PageDown: turn(1), PageUp: turn(-1) },
    legend: [["PgDn", "Next Page"], ["PgUp", "Page Before"]],
    leave: () => sound.pause(),
    rows: [
      heading(cut(clip.name, WIDE)), rule(), { el: body, update }, blank(), { el: facts },
      { el: player, name: "Play", does: "Play or Pause", enter: play, help: "Plays the recording. The chord that sounds is marked, and the page follows it. Esc stops it and goes back." },
      { el: turner, name: "Pages", does: "Next Page", enter: turn(1), help: "The chords found in this recording, and when each one starts. Enter or PgDn turns the page, PgUp turns it back." },
      remove
    ]
  };
}

export function tabs(feed) {
  const set = (key) => (value) => feed.send({ type: "set", key, value });
  let latest = null;
  feed.subscribe((state) => { latest = state; });

  const live = (state) => ({
    rows: [
      chordBox(),
      notesHeading(),
      keyboard(),
      timelineHeading(),
      timeline(),
      levelMeter("Input Level"),
      field({
        label: "Listening",
        read: (s) => s.settings.listening,
        choices: () => [[true, "On"], [false, "Off"]],
        write: set("listening"),
        help: (s) => "Start or stop listening. While it is on, " + (s.settings.inSteps
          ? `a chord is named for every step of ${s.settings.windowSeconds.toFixed(2)} s of sound. It is final${s.settings.source === "daisy" ? ", and comes about a tenth of a second after the sound" : " when it comes"}. The keys light up with its notes.`
          : "the chord of each window of sound is named and the keys light up with its notes.") + " Space does the same from any screen."
      }),
      // The device the model runs on, and under it the sound that device hears. The app has the two on one
      // device in a live session, so the Daisy Pod's source is its line input and cannot be changed
      field({
        label: "Runs On",
        read: (s) => s.settings.device,
        choices: (s) => s.choices.device,
        write: set("device"),
        locked,
        help: (s) => "The device the model runs on. On the Daisy Pod it runs by itself, on the sound of the Daisy Pod's line input. On the laptop it runs in the Daisy Pod's code, on a sound input of the laptop. The app cannot yet send live sound from one device to the model on the other." + (locked(s) ? "\nStop listening to change it." : "")
      }),
      field({
        label: "Source",
        read: (s) => s.settings.source,
        choices: (s) => s.choices.input,
        write: set("source"),
        locked: (s) => locked(s) || (s.settings.device === "daisy" && "The Daisy Pod hears its own line input. For a sound input of this laptop, set Runs On to Laptop."),
        help: (s) => "The sound that is heard. " + (s.settings.device === "daisy" ? "The Daisy Pod hears its own line input: a cable into the jack on the board. A sound output of this laptop reaches it only through such a cable, from the headphone output. Input Level shows what arrives." : "This laptop hears the input chosen here. The microphone has to be allowed in System Settings.") + (locked(s) ? "\nStop listening to change it." : "")
      }),
      // A laptop input is read in windows or, where this laptop can stream, in steps: one more choice of this
      // field
      ...(noWindow(state) ? [] : [field({
        label: "Window",
        read: (s) => (s.settings.inSteps ? "steps" : s.settings.windowSeconds),
        choices: (s) => s.choices.windowSeconds,
        write: (value) => (value === "steps" ? set("stream")(true) : set("windowSeconds")(value)),
        locked,
        help: (s) => "How much sound is read for each answer."
          + (s.choices.windowSeconds.some(([value]) => value === "steps") ? ` Streaming reads none: the streaming model names a chord for every step of ${s.stream.stepSeconds.toFixed(2)} s, final when it comes.` : "")
          // Where streaming is, for the device that has no such choice here: on the Daisy Pod it is a program
          + (s.settings.device === "daisy" && s.stream.board ? " To stream on the Daisy Pod, give it the streaming program: Tools, Choose the Daisy Pod's Program." : "")
          + (s.settings.device === "laptop" && !s.stream.laptop ? " This laptop cannot stream: the streaming model's files are not on it, or the app was started before it could." : "")
          + (s.session && !s.session.inSteps ? ` The last window took ${s.session.took.toFixed(2)} s to work out.` : "") + (locked(s) ? "\nStop listening to change it." : "")
      })])
    ]
  });

  const about = (clip) => `${date(clip.created)}. ` + (clip.live ? "A live session that was kept. " : "") + (clip.onDaisy ? "Run on the Daisy Pod too. " : "") + (clip.scored ? "Scored against a reference. " : "")
    + "Enter shows its chords and plays it.";
  // The file the app is working on. One that failed is done too, by the app's count; why it failed is in a
  // box (feed.js).
  const working = { el: h("div"), update: (s) => { working.el.textContent = (!s.job ? "" : s.job.error ? "The last file was not read." : s.job.done ? "" : `Working: ${s.job.stage}`).slice(0, WIDE); } };
  const recording = (state) => ({
    help: (s) => "Files and kept sessions whose chords have been worked out. To add a sound file, drop it anywhere on this screen, or run ./chords song.wav. Drop a .lab file of the right chords with it and the answer is scored."
      + (s.board.streaming ? " While the Daisy Pod runs the streaming program, a file is worked out on this laptop only." : ""),
    rows: [
      heading("Recordings"),
      rule(),
      working,
      ...state.recordings.map((clip) => submenu({
        label: cut(clip.name, 36),
        note: clock(clip.seconds),
        help: about(clip),
        open: () => { feed.send({ type: "open", id: clip.id }); return chart(clip, feed); }
      })),
      ...(state.recordings.length ? [] : [text("None yet.")])
    ]
  });

  // The streaming program has steps where everything else has windows. The screen is built again when that
  // changes (`made` below), so the word is settled here.
  const system = (state) => {
    const inSteps = listened(state).inSteps, piece = inSteps ? "Step" : "Window";
    return {
      help: "What is running, and what it runs on. The processor and memory are the Daisy Pod's, from its data sheet. The times are measured in this session. Nothing here can be changed.",
      rows: [
        heading("System Overview"),
        rule(),
        heading("TinyChord"),
        info("Model", (s) => version(naming(s), listened(s).windowSeconds)),
        info("Size", (s) => megabytes(naming(s))),
        info("Folder", (s) => brief(naming(s).name, 36)),
        blank(),
        heading("Processor"),
        info("Type", (s) => s.board.chip),
        info("Speed", (s) => `${s.board.clockMHz} MHz`),
        info("Count", () => "1"),
        blank(),
        heading("System Memory"),
        info("Size", (s) => `${s.board.sdramMB} MB of SDRAM, about ${s.board.onChipMB} MB on-chip`),
        blank(),
        // These six have labels of 20 cells: "Time for One Window" and a space. That leaves the 29 that
        // ":the laptop, Daisy Pod's code" needs
        info("Listening To", (s, cells) => cut(s.session?.where ?? sourceText(s), cells - 21), 20),
        info("Model Runs On", (s) => (onDaisy(s) ? `the ${s.board.name}, by itself` : "the laptop, Daisy Pod's code"), 20),
        info(piece, (s) => `${inSteps ? listened(s).windowSeconds.toFixed(2) : listened(s).windowSeconds} s of sound`, 20),
        // A window is timed as it is worked out. A step's time is the mean for the network and the decoder: the
        // Daisy Pod prints its own once the session has ended, the laptop with every second
        info(`Time for One ${piece}`, (s) => (!s.session ? "not measured yet" : !inSteps ? `${s.session.took.toFixed(2)} s`
          : s.session.work ? `${millis(s.session.work)} without front end` : s.session.onDaisy ? "when listening stops" : "not measured yet"), 20),
        info("Heard So Far", (s) => (s.session ? `${clock(s.session.heard)} in ${s.session.windows} ${inSteps ? "steps" : "windows"}` : "nothing yet"), 20),
        info("Checked on Laptop", (s) => {
          const check = s.session?.check;
          if (inSteps && onDaisy(s)) return "streaming is not checked";  // there is no last window to run again
          if (!check) return !s.session?.onDaisy ? "no Daisy Pod session" : s.ending ? "being checked now" : "when listening stops";
          return check.quiet ? `silence, ${check.intact ? "same bits" : "bits differ"}` : `${check.same} of ${check.frames}` + (check.intact ? " frames same" : ", bits differ");
        }, 20)
      ]
    };
  };

  function saveChords(app) {
    const rows = latest.session?.rows ?? [];
    if (!rows.length) return app.open(messagePopup("Nothing to Save", ["No chord has been named in this session."]));
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([rows.map(([start, end, label]) => `${start.toFixed(3)}\t${end.toFixed(3)}\t${label}\n`).join("")], { type: "text/plain" }));
    link.download = "live_session.lab";
    link.click();
  }
  // The models to choose from, largest first, the one in use marked. A Daisy Pod that runs the streaming program
  // gets the main program back with the model chosen, and is told so before it is asked.
  const modelList = (state) => {
    const notice = h("div", "notice");
    const say = (s) => { notice.textContent = s.deploy.running ? sendingLine(s) : s.models.length ? "The model marked is the one the app uses. Enter chooses another." : ""; };
    const largestFirst = [...state.models].sort((a, b) => (a.name === "full") - (b.name === "full") || b.sizeMB - a.sizeMB);
    return {
      rows: [
        heading("Models"),
        rule(),
        { el: notice, update: say },
        ...largestFirst.map((model) => {
          const row = action({
            label: titled(model),
            does: "Choose",
            // The time is that of docs/setup.md
            help: (s) => `${titled(model)} is the folder models/${model.name}, ${megabytes(model)} of weights${model.name === IN_256K ? ", the model of TinyChord-256KB-5s" : ""}. Enter makes it the app's model, and sends it to the Daisy Pod `
              + (s.board.streaming ? "with the main program, in place of the streaming program." : "if the Daisy Pod holds another.") + " Sending takes minutes: 10 to 15 for a 6.4 MB model."
          });
          row.enter = (app) => app.open(confirmPopup(row.name, (latest.board.streaming ? "Use this model, and flash the Daisy Pod with the main program and this model in place of the streaming program?"
            : "Use this model, and send it to the Daisy Pod if the Daisy Pod holds another?") + " Do not unplug it or close the app while it is sent.", () => feed.send({ type: "model", name: model.name })));
          row.update = (s) => { row.el.textContent = `${s.model.name === model.name ? "■" : " "} ${titled(model)}`; };
          return row;
        }),
        ...(state.models.length ? [] : [text("This app has no list of models."), text("Close it and run ./chords again.")])
      ]
    };
  };

  // This text screen, and the mouse page in each of its looks. themes.js keeps their list and the choice.
  const pageList = () => ({
    rows: [
      heading("Pages and Looks"),
      rule(),
      action({ label: "■ Text screen", name: "Text screen", does: "Choose", help: "This screen: 80 by 25 characters, after the setup screen of a 1990s PC. It is the page the app opens.", run: () => {} }),
      ...(typeof themes === "undefined" ? [] : themes.list).map((look) => action({  // themes: themes.js, which index.html loads first
        label: `  Mouse page, ${look.name}`,
        name: look.name,
        does: "Choose",
        help: `Opens the mouse page in its look "${look.name}". It does the same job with a mouse. It also draws a recording's waveform, can average three shifts, and can leave the Daisy Pod out for one file. It cannot choose a model, the Daisy Pod's program, or streaming. "Text screen" in its Look menu comes back here.`,
        run: () => { themes.choose(look.id); location.href = "classic.html"; }
      }))
    ]
  });

  // The Daisy Pod's two programs, the one it runs marked. Enter on the other flashes the Daisy Pod with it, which
  // the help says and the box asks before it is done. Enter on the marked one only has the app check it: the
  // app sends nothing where the program is already there. The mark is what the app saw last, so that box says
  // what happens if it has changed. The app tells of the flashing as it tells of a model being sent. The
  // times are those measured on the board: 0.9 minutes for the main program, 0.5 for the streaming one.
  const programList = () => {
    const notice = h("div", "notice");
    const say = (s) => { notice.textContent = s.deploy.running ? sendingLine(s) : s.board.connected ? "The program marked is the one the Daisy Pod runs. Enter on the other flashes the Daisy Pod with it." : `${s.board.why} No program is marked.`; };
    const program = ({ label, program, streams, about, flashing, flash, check }) => {
      const runs = (s) => s.board.connected && s.board.streaming === streams;
      const row = action({ label, help: (s) => `${about(s)} ` + (runs(s) ? "The Daisy Pod runs it now, so Enter only has the app check it." : `Enter flashes the Daisy Pod: ${flashing} It must stay plugged in.`) });
      row.enter = (app) => app.open(confirmPopup(label, `${runs(latest) ? check : flash} Do not unplug it or close the app meanwhile.`, () => feed.send({ type: "program", program })));
      row.update = (s) => {
        row.el.textContent = `${runs(s) ? "■" : " "} ${label}`;
        row.does = runs(s) ? "Check" : "Flash";
      };
      return row;
    };
    return {
      rows: [
        heading("Programs"),
        rule(),
        { el: notice, update: say },
        program({
          label: "Main Program",
          program: "main",
          streams: false,
          about: (s) => `Reads a window of sound for each answer, with the app's model, ${titled(s.model)}. It also takes a file's clips, and its last window is checked on this laptop.`,
          flashing: "the program is written into it, which takes about a minute, and longer if the model has to be sent too.",
          flash: "Flash the Daisy Pod with the main program and the app's model? It takes about a minute, and longer if the model has to be sent too.",
          check: "The Daisy Pod already runs the main program with the app's model. Ask the app to check? Nothing is sent unless that has changed."
        }),
        program({
          label: "Streaming Program",
          program: "streaming",
          streams: true,
          about: (s) => `Names a chord for every step of ${s.stream.stepSeconds.toFixed(2)} s of sound, final when it comes, with a model of its own, ${titled(s.stream.model)}. It takes no file.`,
          flashing: "the program is written into it and its model is sent, which takes about half a minute.",
          flash: "Flash the Daisy Pod with the streaming program and its model? It takes about half a minute.",
          check: "The Daisy Pod already runs the streaming program. Ask the app to check? Its model is sent again if it was lost. Nothing else is sent unless the program has changed."
        })
      ]
    };
  };

  // The Tools screen's items are made once: the screen is built again when its list changes, and the item that
  // was selected has to be the same row to stay selected (tui.js).
  const picker = submenu({
    label: "Choose the Model",
    note: (s) => titled(s.model),
    help: (s) => `The app uses ${titled(s.model)}. Choose another here: it becomes the app's model and is sent to the Daisy Pod if the Daisy Pod holds a different one.`
      + (s.board.streaming ? " The Daisy Pod runs the streaming program now, with a model of its own. A model chosen here puts the main program back on it." : ""),
    open: () => modelList(latest)
  });
  const programs = submenu({
    label: "Choose the Daisy Pod's Program",
    note: (s) => (!s.board.connected ? "" : s.board.streaming ? "Streaming" : "Main"),
    help: (s) => `The Daisy Pod has two programs. The main program reads windows of sound with the app's model, and takes files. The streaming program names a chord for every step of ${s.stream.stepSeconds.toFixed(2)} s of sound, with a model of its own. Changing the program flashes the Daisy Pod.`,
    open: programList
  });
  const defaults = action({
    label: "Load Default Settings",
    help: (s) => `Goes back to the Daisy Pod's line input${s.board.streaming ? "" : " and a 5 s window"}. It does nothing while listening is on.`
  });
  defaults.enter = (app) => app.open(confirmPopup(defaults.name, `Go back to the Daisy Pod's line input${latest.board.streaming ? "" : " and a 5 s window"}?`, () => set("device")("daisy")));
  const commands = [
    submenu({
      label: "Pages and Looks",
      note: "",
      help: "The app has two pages: this text screen, worked with the keys, and a mouse page with six looks, among them a red LED readout, a fluorescent display, an amber terminal and a hi-fi receiver.",
      open: pageList
    }),
    action({
      label: "Reconnect to the Daisy Pod",
      name: "Reconnect",
      help: "Asks the app to look for the Daisy Pod again, and says what it found. Use it after the cable was pulled or the Daisy Pod was reset.",
      run: () => feed.send({ type: "reconnect" })
    }),
    action({
      label: "Clear the Last 45 Seconds",
      help: "Empties the timeline on the Live screen. Listening carries on.",
      confirm: "Clear the chords on the Live screen?",
      run: () => feed.send({ type: "clear" })
    }),
    defaults,
    action({
      label: "Keep This Session as a Recording",
      help: "Keeps a finished session that was heard through this laptop: its sound and its chords. A session heard by the Daisy Pod leaves no sound on this laptop to keep.",
      run: () => feed.send({ type: "keep" })
    }),
    { ...action({ label: "Save This Session's Chords (.lab)", help: "Downloads the chords named in this session, with their times, as a .lab file. It holds the last 400 chords at most." }), enter: saveChords }
  ];
  // The decoder's two settings, which the Daisy Pod has its two knobs for. They can be moved while the laptop
  // listens: the next window has them.
  const turn = ({ label, key, what, up, down }) => slider({
    label,
    reach: 5,
    read: (s) => s.decoder?.[key] ?? 0,
    write: set(key),
    locked: noDecoder,
    help: (s) => `${what} Turned up, ${up} Turned down, ${down}` + (noDecoder(s) ? `\n${noDecoder(s)}` : " At 0 the chords are those of a recording. The laptop's next window has it, also while it listens.")
  });
  const decoder = [
    blank(),
    heading("Decoder"),
    turn({ label: "Changes", key: "change", what: "How readily the chord changes: the decoder's change penalty.", up: "a new chord needs less of a lead to take over, so the name follows the sound more closely and flickers more.", down: "a chord is held longer." }),
    turn({ label: "Sevenths", key: "seventh", what: "How readily a seventh is named: the decoder's seventh bonus.", up: "a seventh chord wins when it fits nearly as well as the triad.", down: "triads win." })
  ];
  // The program is offered where the app can put the streaming program on the Daisy Pod: where its files are
  const tools = (state) => ({
    rows: [
      heading("Tools"),
      rule(),
      picker,
      ...(state.stream.board ? [programs] : []),
      ...commands,
      ...decoder
    ]
  });

  return [
    { title: "Live", build: live, made: noWindow },
    { title: "Recording", build: recording, made: (s) => s.recordings.map((item) => item.id).join() },
    { title: "System", build: system, made: (s) => listened(s).inSteps },
    { title: "Tools", build: tools, made: (s) => s.stream.board }
  ];
}
