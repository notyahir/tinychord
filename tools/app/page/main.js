// Wires the feed, the screens and the keys together. index.html loads this file.
import { createFeed } from "./feed.js";
import { createApp, messagePopup, wrap } from "./tui.js";
import { tabs, statusLine, lampLine, renamed, GENERAL_HELP } from "./screens.js";

const feed = createFeed({ watch: new URLSearchParams(location.search).has("watch") });
const toggleListening = (app, state) => feed.send({ type: "set", key: "listening", value: !state.settings.listening });
const showHelp = (app) => app.open(messagePopup("General Help", GENERAL_HELP));

const app = createApp({
  root: document.querySelector(".textmode"),
  feed,
  tabs: tabs(feed),
  status: statusLine,
  lamp: lampLine,
  first: (state) => state.startTab,
  keys: { " ": toggleListening, F1: showHelp, "?": showHelp },
  legend: [["Space", "Start or Stop"], ["F1", "General Help"]]
});

// A sound file dropped anywhere on the screen is worked out by the app and listed on the Recording screen. A
// .lab file dropped with it holds the right chords, and the answer is scored against them.
window.addEventListener("dragover", (event) => event.preventDefault());  // without this the browser opens the file instead
window.addEventListener("drop", (event) => {
  event.preventDefault();
  const files = [...event.dataTransfer.files];
  const reference = files.find((file) => file.name.endsWith(".lab"));
  const file = files.find((one) => one !== reference);
  if (!file) return reference && app.open(messagePopup("No Sound File", ["Drop the .lab file together with its sound file."]));
  app.goTo(1);
  feed.send({ type: "file", file, reference });
});

// What the feed has to say once, in a box: a session that stopped by itself, a session kept, the app gone.
let told = 0;
feed.subscribe((state) => {
  const message = state.message;
  if (message && message.id !== told) app.open(messagePopup(message.title, wrap(message.folders ? renamed(message.text, state) : message.text, 44), message.tone));
  told = message?.id ?? told;
});
