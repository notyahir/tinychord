// The page's one way to the app. tools/app/server.py answers under /api/; this file asks it and hands the screens a
// snapshot, now and whenever something changed. No other file of the page talks to the app.
//
//   subscribe(fn)   fn(snapshot) now and on every change
//   send(command)   {type: "set", key, value}   a setting: "listening", "device", "source", "windowSeconds" or "stream",
//                                               or one of the decoder's two, "change" or "seventh", -5 to 5
//                   {type: "reconnect"}         look for the board again
//                   {type: "clear"}             empty the timeline
//                   {type: "keep"}              keep a finished laptop session as a recording
//                   {type: "recordings"}        read the list of recordings again
//                   {type: "open", id}          read one recording's chords
//                   {type: "model", name}       make this the app's model, and send it to the Daisy if it
//                                               holds another
//                   {type: "program", program}  put a program on the Daisy, "streaming" or "main": it is
//                                               flashed
//                   {type: "file", file, reference}   work out the chords of a sound file (a File, as a
//                                               drop on the page gives it), and score them if a .lab file
//                                               of the right chords came with it
//                   {type: "remove", id}        remove a recording from the list and from eval/own/
//
// The snapshot is what snapshot() below returns. Every time and count in it was measured by the app in this
// session; the facts about the board itself (POD) are the one thing here that is not asked.

const SHOWN = 45;  // seconds of the session the timeline shows
const EVERY = 150;  // ms between two looks at the live session, as the mouse page asks
const LAPTOP_PACE = 0.4;  // s: the laptop answers no more often than this (LaptopLive.listen in tools/app/server.py)
const POD = { name: "Daisy Pod", chip: "STM32H750, Cortex-M7", clockMHz: 480, sdramMB: 64, onChipMB: 1 };  // the Daisy Seed's data sheet: its two memories as the README's Terms name them
const WINDOWS = [5, 10, 20];  // seconds of sound per answer, the mouse page's three choices
const FIRST_WINDOW = { daisy: 5, laptop: 20 };  // what the app itself starts with (start_live in tools/app/server.py)
const STEP = 2048 / 22050;  // s of sound in one step of the streaming model (STEP in tools/app/server.py)
// The app's two notes about silence, in words that fit the bottom line of the screen. Its third, that the
// Daisy Pod lost sound, fits as the app writes it.
const SILENCE = {
  daisy: "The Daisy Pod hears silence. Is its line input plugged in, and playing?",
  laptop: "The input is silent. If it is the microphone, allow it in System Settings."
};

const get = async (path) => (await fetch(path)).json();
const post = async (path, body) => (await fetch(path, { method: "POST", body: JSON.stringify(body ?? {}) })).json();
const wait = (ms) => new Promise((done) => setTimeout(done, ms));
const kindOf = (source) => (source === "daisy" ? "daisy" : "laptop");
// The app's words with its name for the Daisy Pod turned into the page's. The app calls it "the board" where it
// says why one cannot be used, as the terminal tools do.
const podded = (words) => words.replace(/\b(the|no) board\b/g, "$1 Daisy Pod");
// The app's reason for no Daisy Pod, as a sentence.
const sentence = (why) => {
  const said = podded(why);
  return said && `${said[0].toUpperCase()}${said.slice(1)}.`;
};

// `watch` makes a page that only shows: it starts and stops nothing. For a second screen beside the one in
// use.
export function createFeed({ watch = false } = {}) {
  const listeners = [];
  // source: the sound input, which says the device too. laptop: the laptop's input chosen last, for when the
  // model runs on the laptop again. stream: a laptop input is read in steps
  const chosen = { source: "daisy", laptop: "laptop:default", windowSeconds: FIRST_WINDOW.daisy, stream: false };
  const details = {};  // recordings read so far, by id
  let status = null, live = { rows: [], tail: [] }, recordings = [], job = null, message = null;
  let models = [], deploy = { running: false };
  const turning = {};  // a setting of the decoder on its way to the app, by its key: it shows at once, so that a second press steps on from it
  // ending: a stop was asked for, and the app is still finishing that session. again: a start was asked for meanwhile
  let ready = false, busy = false, starting = false, ending = false, again = false, gone = false, clearedAt = 0, said = 0, drawn = "";

  // `folders`: the text is the app's own about a send, and names models by their folders
  const say = (title, text, tone = "", folders = false) => { message = { id: ++said, title, text: podded(text), tone, folders }; };
  const emit = () => { if (ready) listeners.forEach((fn) => fn(snapshot())); };

  function snapshot() {
    // A session that was told to stop counts as stopped from that moment: the app may need seconds to finish it
    const running = !!live.running && !ending, onDaisy = live.source === "daisy";
    const queued = ending && again;
    const source = !running || kindOf(chosen.source) === kindOf(live.source) ? chosen.source : onDaisy ? "daisy" : "laptop:default";
    // The streaming model reads no window: it names a chord for every step of sound, and that chord is final.
    // The Daisy Pod works so while it runs the streaming program, and a laptop input if streaming was chosen for
    // it. A session that has answered says itself whether it streams
    const stream = status.stream;
    const inSteps = running && live.windows ? !!live.streaming : source === "daisy" ? status.board.streaming : chosen.stream;
    const windowSeconds = inSteps ? STEP : running ? live.window : chosen.windowSeconds;
    const windows = [...new Set([...WINDOWS, ...(inSteps ? [] : [windowSeconds])])].map((seconds) => [seconds, `${seconds} s`]);
    const lost = /lost sound/.test(live.note);  // the app's one note that is not about silence
    const from = Math.max(clearedAt, (live.heard ?? 0) - SHOWN);
    const part = (rows, settled) => rows.filter(([, end]) => end > from).map(([start, end, label]) => ({ start: Math.max(start, from), end, label, settled }));
    return {
      watching: watch,
      // The Daisy Pod's `model` is the one it runs: the streaming model's while it runs the streaming program
      board: { ...POD, connected: status.board.connected, why: sentence(status.board.why), streaming: status.board.streaming,
        model: status.board.connected ? { name: status.board.model, sizeMB: status.board.model_mb } : null },
      model: { name: status.model, sizeMB: status.model_mb },  // the app's own, for windows of sound and for files
      // `laptop`: this laptop can stream. `board`: the streaming program can be put on the Daisy Pod from here
      stream: { model: { name: stream.model, sizeMB: stream.model_mb }, stepSeconds: STEP, laptop: stream.laptop, board: stream.board },
      settings: { listening: running || starting || queued, device: kindOf(source), source, windowSeconds, inSteps },  // on from the moment it is asked for
      // The decoder's two settings, as positions of -5 to 5: how readily the chord changes, and how readily a
      // seventh is named. `acts`: they act on what is named now or would be on a start. For the windows of a
      // laptop session they are the app's own. A Daisy Pod that names the chords has its two knobs for them
      // (`pod`), and says where they stand with each window, or why it does not read them (`why`): until then
      // the app does not know them. An app started before it had them says nothing of them, and one started
      // before it read the Daisy Pod's says nothing of those ("older app")
      decoder: live.change == null ? null
        : kindOf(source) === "daisy" ? { change: live.pod?.change ?? 0, seventh: live.pod?.seventh ?? 0, acts: !inSteps && live.pod?.change != null, pod: true,
            why: live.pod?.why ?? (live.source === "daisy" && live.windows && live.pod === undefined ? "older app" : undefined) }
        : { change: turning.change ?? live.change, seventh: turning.seventh ?? live.seventh, acts: !inSteps },
      choices: {
        // The device the model runs on. A live session has its sound and its model on one device: the Daisy Pod
        // hears its own line input, and the laptop one of its own sound inputs
        device: [["daisy", "Daisy Pod"], ["laptop", "Laptop"]],
        input: source === "daisy" ? [["daisy", "its line input"]] : [["laptop:default", "default input"], ...status.inputs.map(([number, name]) => [`laptop:${number}`, name.slice(0, 34)])],
        // Every source there is, named with its device
        source: [["daisy", "Daisy Pod, line input"], ["laptop:default", "Laptop, default input"], ...status.inputs.map(([number, name]) => [`laptop:${number}`, `Laptop, ${name}`.slice(0, 34)])],
        // A laptop input is read in windows or, where this laptop can run the streaming model, in steps
        windowSeconds: source !== "daisy" && stream.laptop ? [...windows, ["steps", `Streaming, ${STEP.toFixed(2)} s steps`]] : windows
      },
      starting: starting || queued,
      ending,
      // Seconds from one answer to the next: a step, or as the last window was timed. null until there has been one
      secondsPerWindow: !live.windows ? null : live.streaming ? live.window : onDaisy ? live.took : Math.max(LAPTOP_PACE, live.took),
      now: live.heard ?? 0,
      answers: live.windows ?? 0,
      levelDb: running ? 20 * Math.log10(live.level) : null,  // of full scale; -Infinity for no sound at all
      segments: live.windows ? [...part(live.rows, true), ...part(live.tail, !!live.streaming)] : [],
      note: !(running && live.note) ? "" : lost ? live.note : SILENCE[kindOf(live.source)],
      silent: running && !!live.note && !lost,
      // The session that runs or the last one that ran, as the app measured it. `windows` counts steps where it
      // came in steps, and `work` is then the time for one: the Daisy Pod says its own as the session ends, the
      // laptop with every second
      session: live.windows ? { where: live.where, onDaisy, inSteps: !!live.streaming, windowSeconds: live.window, took: live.took, work: live.work, heard: live.heard, windows: live.windows,
        check: live.check, rows: [...live.rows, ...live.tail] } : null,
      recordings: recordings.map((item) => ({ id: item.id, name: item.name, seconds: item.seconds, created: item.created, onDaisy: item.board, scored: item.reference, live: item.live, detail: details[item.id] })),
      job: job && { stage: job.stage, done: job.done, error: job.error },
      models: models.map((model) => ({ name: model.name, sizeMB: model.mb })),
      deploy: { running: !!deploy.running, name: deploy.name, stage: deploy.stage },
      message,
      startTab: status.start?.view === "recording" ? 1 : 0
    };
  }

  // What is plugged in. Asking makes the app open the board's port, so it is asked at the start, after a
  // session, and on Reconnect, and not on a timer.
  async function look() {
    status = await get("/api/status");
    // An app started before it could stream says nothing of streaming, and names one model for itself and the
    // Daisy Pod
    if (!status.stream) {
      status.stream = { model: status.model, model_mb: status.model_mb, laptop: false, board: false, default: false };
      Object.assign(status.board, { model: status.model, model_mb: status.model_mb });
    }
  }

  async function poll() {
    try {
      const next = await get("/api/live");
      if (gone) { gone = false; await look(); }
      const ended = live.running && !next.running;
      if (next.error && next.error !== live.error) say("Listening Stopped", next.error, "error");
      if ((next.heard ?? 0) < clearedAt) clearedAt = 0;  // a new session counts its time from zero
      live = { rows: [], tail: [], ...next };
      const wound = ending && !next.running;  // the session that was told to stop has ended
      if (wound) ending = false;
      // The Daisy Pod's last window, run again on this laptop by the app as the session ended. The System screen
      // shows what came of it. A box comes up only when the two differ
      const check = ended && next.check;
      if (check && !(check.intact && (check.quiet || check.same === check.frames))) say("Checked on the Laptop",(check.quiet ? "The Daisy Pod's last window was silence." : `The Daisy Pod's last window, run again on this laptop: the same chord on ${check.same} of ${check.frames} frames.`)
        + ` Its sound and spectrogram are ${check.intact ? "bit for bit the laptop's" : "DIFFERENT from the laptop's"}.`, "error");
      const stamp = [next.running, next.windows, next.heard, next.level, next.error, next.saved, !!next.check, next.note, ended, ending, next.change, next.seventh, next.pod?.change, next.pod?.seventh, next.pod?.why].join();
      if (stamp !== drawn) emit();
      drawn = stamp;
      // The Daisy Pod is free again. Asking what is plugged in takes about a second, and the screen does not wait for it
      if (ended) look().then(emit, () => {});
      if (wound && again) start().then(emit, () => {});
    } catch {
      ending = again = false;  // whether the stop reached the app is not known: the screen shows what the app says once it answers
      if (!gone) { gone = true; say("App Not Answering", "The app has stopped. Run ./chords again.", "error"); emit(); }
    }
    setTimeout(poll, EVERY);
  }

  // A file the app was started with (./chords song.wav) or was handed here: its progress, until its chords
  // are in the list.
  async function follow(id) {
    do {
      job = await get("/api/job?id=" + encodeURIComponent(id));
      emit();
      if (!job.done && !job.error) await wait(400);
    } while (!job.done && !job.error);
    if (job.error) say("File Not Read", job.error, "error");
    await commands.recordings();
    emit();
  }

  // A model or a program on its way to the Daisy: its progress, then what came of it, in a box under one of
  // the two titles.
  async function sending(done, failed) {
    do {
      deploy = await get("/api/deploy");
      emit();
      if (deploy.running) await wait(500);
    } while (deploy.running);
    await look();
    if (deploy.failed) say(failed, deploy.failed, "error");
    else say(done, deploy.result, "", true);
  }

  // Asks the app for a session with the chosen source, and its window or streaming. The Daisy Pod streams or not
  // by the program it runs, whatever is asked.
  async function start() {
    busy = starting = true;
    again = false;
    emit();
    try {
      const [source, input] = chosen.source.split(":");
      const answer = await post("/api/live/start", { source, input: input ?? "default", window: chosen.windowSeconds, stream: chosen.stream });
      if (answer.error) say("Cannot Listen", answer.error, "error");
      else live = { rows: [], tail: [], ...await get("/api/live") };  // so that "Starting" gives way to the session and not to "Stopped"
      clearedAt = 0;
    } finally { busy = starting = false; }
  }

  const commands = {
    async model({ name }) {
      if (watch) return;
      const answer = await post("/api/model", { name });
      if (answer.error) return say("Model Not Sent", answer.error, "error");
      await sending("Model Ready", "Model Not Sent");
    },
    // Either program flashes the Daisy. The app refuses while it listens, sends, or works on a file.
    async program({ program }) {
      if (watch) return;
      const answer = await post("/api/program", { program });
      if (answer.error) return say("Program Not Sent", answer.error, "error");
      await sending("Daisy Pod Program", "Program Not Sent");
    },
    // The file goes to the app as the mouse page sends a dropped one: its bytes, then the word to work on
    // them. The app uses the Daisy too if one is plugged in and free. It is told not to while the Daisy runs
    // the streaming program, which takes no file's clips.
    async file({ file, reference }) {
      if (watch) return;
      if (job && !job.done && !job.error) return say("File Not Taken", "Another file is being worked on. Drop this one again when that is done.", "error");
      if (deploy.running) return say("File Not Taken", "A model is being sent to the Daisy Pod. Drop the file again when that is done.", "error");
      job = { stage: "Handing the file to the app" };
      emit();
      const sent = await (await fetch("/api/upload?name=" + encodeURIComponent(file.name), { method: "POST", body: file })).json();
      if (reference) await fetch("/api/reference?id=" + encodeURIComponent(sent.id), { method: "POST", body: reference });
      const started = await post("/api/run", { id: sent.id, name: file.name, reference_name: reference?.name, board: !status.board.streaming });
      if (started.error) { job = null; return say("File Not Taken", started.error, "error"); }
      await follow(started.id);
    },
    // A stop shows at once. The app still has to finish the session: the Daisy Pod works out the window it is on
    // and sends its sound back, and the laptop checks it, which takes seconds. A start asked for meanwhile waits
    // for that (`again`), and poll() makes it once the session has ended.
    async set({ key, value }) {
      // The decoder's two settings are the one thing a session does not keep: its next window has them
      if (key === "change" || key === "seventh") {
        if (watch || live.change == null) return;
        turning[key] = value;
        const { change, seventh } = await post("/api/live/knobs", { [key]: value });
        if (turning[key] === value) delete turning[key];  // no later one is on its way
        return void Object.assign(live, { change, seventh });
      }
      if (key !== "listening") {
        if (live.running && !ending) return;  // a session keeps the settings it was started with
        // The device brings its source with it, the Daisy Pod's line input or the laptop's input chosen last,
        // and the window the app starts that device with
        if (key === "device") return void Object.assign(chosen, { source: value === "daisy" ? "daisy" : chosen.laptop, windowSeconds: FIRST_WINDOW[value] });
        chosen[key] = value;
        if (key === "source" && value !== "daisy") chosen.laptop = value;
        if (key === "windowSeconds") chosen.stream = false;  // a window was chosen in place of streaming
        return;
      }
      if (watch) return;
      if (ending) { again = value; return; }
      if (busy || value === !!live.running) return;
      if (value) return start();
      ending = true;
      post("/api/live/stop").catch(() => {});  // not waited for: it answers only once the session has ended
    },
    // Looks for the Daisy again and says what was found: the bottom line alone does not change when nothing has
    async reconnect() {
      await look();
      const { connected, why, streaming } = status.board;
      say(connected ? "Daisy Pod Found" : "No Daisy Pod", sentence(why) || (streaming ? "The Daisy Pod answers, and runs the streaming program." : "The Daisy Pod answers, and holds the app's model."));
    },
    clear() { clearedAt = live.heard ?? 0; },
    async keep() {
      if (watch) return;
      const answer = await post("/api/live/keep");
      if (!answer.id) return say("Nothing Kept", answer.error, "error");
      say("Session Kept", `Its sound and chords are on the Recording screen, and in eval/own/${answer.id}/.`);
      await commands.recordings();
    },
    async recordings() { recordings = await get("/api/recordings"); },
    async remove({ id }) {
      if (watch) return;
      await post("/api/delete?id=" + encodeURIComponent(id));
      delete details[id];
      await commands.recordings();
    },
    async open({ id }) {
      if (details[id]) return;
      const detail = await get("/api/recording?id=" + encodeURIComponent(id));
      if (detail.board?.why) detail.board.why = podded(detail.board.why);  // why the Daisy Pod was left out
      details[id] = detail;
    }
  };

  (async () => {
    await look();
    await commands.recordings();
    const found = await get("/api/models");  // an app started before it could send models answers with no list
    models = found.models ?? [];
    // A send that was under way when the page opened: a model's if the app lists what it names
    if (found.deploy?.running) (models.some((model) => model.name === found.deploy.name) ? sending("Model Ready", "Model Not Sent") : sending("Daisy Pod Program", "Program Not Sent")).then(emit);
    live = { rows: [], tail: [], ...await get("/api/live") };
    if (!status.board.connected) Object.assign(chosen, { source: "laptop:default", windowSeconds: FIRST_WINDOW.laptop });
    chosen.stream = status.stream.laptop && status.stream.default;  // ./chords --stream
    ready = true;
    emit();
    poll();
    // ./chords --live and ./chords --mic open the page already at work, as the mouse page does
    const start = status.start ?? {};
    if (start.job) follow(start.job);
    if (start.live && !live.running && (start.live !== "daisy" || status.board.connected)) {
      Object.assign(chosen, { source: start.live === "daisy" ? "daisy" : "laptop:default", windowSeconds: FIRST_WINDOW[start.live] });
      api.send({ type: "set", key: "listening", value: true });
    }
  })();

  const api = {
    subscribe(fn) {
      listeners.push(fn);
      if (ready) fn(snapshot());
    },
    // A command that fails because the app has gone is not reported here: poll() notices within EVERY ms and
    // says so.
    send(command) {
      Promise.resolve(commands[command.type](command)).catch(() => {}).then(emit);
      emit();
    }
  };
  return api;
}
