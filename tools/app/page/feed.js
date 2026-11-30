// The page's one way to the app. tools/app/server.py answers under /api/; this file asks it and hands the screens a
// snapshot, now and whenever something changed. No other file of the page talks to the app.
//
//   subscribe(fn)   fn(snapshot) now and on every change
//   send(command)   {type: "set", key, value}   a setting: "listening", "source" or "windowSeconds"
//                   {type: "reconnect"}         look for the board again
//                   {type: "clear"}             empty the timeline
//                   {type: "keep"}              keep a finished laptop session as a recording
//                   {type: "recordings"}        read the list of recordings again
//                   {type: "open", id}          read one recording's chords
//                   {type: "model", name}       make this the app's model, and send it to the Daisy if it
//                                               holds another
//                   {type: "file", file}        work out the chords of a sound file (a File, as a drop on
//                                               the page gives it)
//
// The snapshot is what snapshot() below returns. Every time and count in it was measured by the app in this
// session; the four facts about the board itself (POD) are the one thing here that is not asked.

const SHOWN = 45;  // seconds of the session the timeline shows
const EVERY = 150;  // ms between two looks at the live session, as the earlier page asks
const LAPTOP_PACE = 0.4;  // s: the laptop answers no more often than this (LaptopLive.listen in tools/app/server.py)
const POD = { name: "Daisy Pod", chip: "STM32H750, Cortex-M7", clockMHz: 480, ramMB: 64 };  // the Daisy Seed's data sheet
const WINDOWS = [5, 10, 20];  // seconds of sound per answer, the earlier page's three choices
const FIRST_WINDOW = { daisy: 5, laptop: 20 };  // what the app itself starts with (start_live in tools/app/server.py)
// The app's two notes about silence, in words that fit the bottom line of the screen.
const SILENCE = {
  daisy: "The Daisy hears silence. Is something plugged into its line input, and playing?",
  laptop: "The input is silent. If it is the microphone, allow it in System Settings."
};

const get = async (path) => (await fetch(path)).json();
const post = async (path, body) => (await fetch(path, { method: "POST", body: JSON.stringify(body ?? {}) })).json();
const wait = (ms) => new Promise((done) => setTimeout(done, ms));
const kindOf = (source) => (source === "daisy" ? "daisy" : "laptop");

// `watch` makes a page that only shows: it starts and stops nothing. For a second screen beside the one in
// use.
export function createFeed({ watch = false } = {}) {
  const listeners = [];
  const chosen = { source: "daisy", windowSeconds: FIRST_WINDOW.daisy };
  const details = {};  // recordings read so far, by id
  let status = null, live = { rows: [], tail: [] }, recordings = [], job = null, message = null;
  let models = [], deploy = { running: false };
  let ready = false, busy = false, stopping = false, gone = false, clearedAt = 0, said = 0, drawn = "";

  const say = (title, text, tone = "") => { message = { id: ++said, title, text, tone }; };
  const emit = () => { if (ready) listeners.forEach((fn) => fn(snapshot())); };

  function snapshot() {
    const running = !!live.running, onDaisy = live.source === "daisy";
    const source = !running || kindOf(chosen.source) === kindOf(live.source) ? chosen.source : onDaisy ? "daisy" : "laptop:default";
    const windowSeconds = running ? live.window : chosen.windowSeconds;
    const from = Math.max(clearedAt, (live.heard ?? 0) - SHOWN);
    const part = (rows, settled) => rows.filter(([, end]) => end > from).map(([start, end, label]) => ({ start: Math.max(start, from), end, label, settled }));
    return {
      watching: watch,
      board: { ...POD, connected: status.board.connected, why: status.board.why },
      model: { name: status.model, sizeMB: status.model_mb },
      settings: { listening: running, source, windowSeconds },
      choices: {
        source: [["daisy", "Daisy, line input"], ["laptop:default", "Laptop, default input"], ...status.inputs.map(([number, name]) => [`laptop:${number}`, `Laptop, ${name}`.slice(0, 34)])],
        windowSeconds: [...new Set([...WINDOWS, windowSeconds])].map((seconds) => [seconds, `${seconds} s`])
      },
      stopping,
      // Seconds from one answer to the next, as the last window was timed; null until there has been one
      secondsPerWindow: live.windows ? (onDaisy ? live.took : Math.max(LAPTOP_PACE, live.took)) : null,
      now: live.heard ?? 0,
      answers: live.windows ?? 0,
      levelDb: running ? 20 * Math.log10(live.level) : null,  // of full scale; -Infinity for no sound at all
      segments: live.windows ? [...part(live.rows, true), ...part(live.tail, false)] : [],
      note: running && live.note ? SILENCE[kindOf(live.source)] : "",
      // The session that runs or the last one that ran, as the app measured it
      session: live.windows ? { where: live.where, onDaisy, took: live.took, heard: live.heard, windows: live.windows, check: live.check, rows: [...live.rows, ...live.tail] } : null,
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
  }

  async function poll() {
    try {
      const next = await get("/api/live");
      if (gone) { gone = false; await look(); }
      const ended = live.running && !next.running;
      if (next.error && next.error !== live.error) say("Listening Stopped", next.error, "error");
      if ((next.heard ?? 0) < clearedAt) clearedAt = 0;  // a new session counts its time from zero
      live = { rows: [], tail: [], ...next };
      if (ended) { stopping = false; await look(); }  // the Daisy is free again
      // The Daisy's last window, run again on this laptop by the app as the session ended
      const check = ended && next.check;
      if (check) say("Checked on the Laptop", (check.quiet ? "The Daisy's last window was silence." : `The Daisy's last window, run again on this laptop: the same chord on ${check.same} of ${check.frames} frames.`)
        + ` Its sound and features are ${check.intact ? "bit for bit the laptop's" : "DIFFERENT from the laptop's"}.`, check.intact && (check.quiet || check.same === check.frames) ? "" : "error");
      const stamp = [next.running, next.windows, next.heard, next.level, next.error, next.saved, !!next.check, next.note, ended].join();
      if (stamp !== drawn) emit();
      drawn = stamp;
    } catch {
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

  // A model on its way to the Daisy: its progress, then what came of it.
  async function sending() {
    do {
      deploy = await get("/api/deploy");
      emit();
      if (deploy.running) await wait(500);
    } while (deploy.running);
    await look();
    if (deploy.failed) say("Model Not Sent", deploy.failed, "error");
    else say("Model Ready", deploy.result);
  }

  const commands = {
    async model({ name }) {
      if (watch) return;
      const answer = await post("/api/model", { name });
      if (answer.error) return say("Model Not Sent", answer.error, "error");
      await sending();
    },
    // The file goes to the app as the earlier page sends a dropped one: its bytes, then the word to work on
    // them. The app uses the Daisy too if one is plugged in and free.
    async file({ file }) {
      if (watch) return;
      if (job && !job.done && !job.error) return say("File Not Taken", "Another file is being worked on. Drop this one again when that is done.", "error");
      if (deploy.running) return say("File Not Taken", "A model is being sent to the Daisy. Drop the file again when that is done.", "error");
      job = { stage: "Handing the file to the app" };
      emit();
      const sent = await (await fetch("/api/upload?name=" + encodeURIComponent(file.name), { method: "POST", body: file })).json();
      const started = await post("/api/run", { id: sent.id, name: file.name });
      if (started.error) { job = null; return say("File Not Taken", started.error, "error"); }
      await follow(started.id);
    },
    async set({ key, value }) {
      if (key !== "listening") {
        if (live.running) return;  // a session keeps the settings it was started with
        chosen[key] = value;
        if (key === "source") chosen.windowSeconds = FIRST_WINDOW[kindOf(value)];
        return;
      }
      if (watch || busy || value === !!live.running) return;
      busy = true;
      try {
        if (value) {
          const [source, input] = chosen.source.split(":");
          const answer = await post("/api/live/start", { source, input: input ?? "default", window: chosen.windowSeconds });
          if (answer.error) say("Cannot Listen", answer.error, "error");
          clearedAt = 0;
        } else {
          stopping = true;
          emit();
          await post("/api/live/stop");  // answers once the session has ended; for the Daisy that includes the check on the laptop
        }
      } finally { busy = stopping = false; }
    },
    reconnect: look,
    clear() { clearedAt = live.heard ?? 0; },
    async keep() {
      if (watch) return;
      const answer = await post("/api/live/keep");
      if (!answer.id) return say("Nothing Kept", answer.error, "error");
      say("Session Kept", `Its sound and chords are on the Recording screen, and in eval/own/${answer.id}/.`);
      await commands.recordings();
    },
    async recordings() { recordings = await get("/api/recordings"); },
    async open({ id }) { details[id] ??= await get("/api/recording?id=" + encodeURIComponent(id)); }
  };

  (async () => {
    await look();
    await commands.recordings();
    const found = await get("/api/models");  // an app started before it could send models answers with no list
    models = found.models ?? [];
    if (found.deploy?.running) sending().then(emit);
    live = { rows: [], tail: [], ...await get("/api/live") };
    if (!status.board.connected) Object.assign(chosen, { source: "laptop:default", windowSeconds: FIRST_WINDOW.laptop });
    ready = true;
    emit();
    poll();
    // ./chords --live and ./chords --mic open the page already at work, as the earlier page does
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
