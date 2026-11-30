// Wires the feed, the screens and the keys together. index.html loads this file.
import { createFeed } from "./feed.js";
import { createApp, messagePopup, wrap } from "./tui.js";
import { tabs, statusLine, GENERAL_HELP } from "./screens.js";

const feed = createFeed({ watch: new URLSearchParams(location.search).has("watch") });
const toggleListening = (app, state) => feed.send({ type: "set", key: "listening", value: !state.settings.listening });
const showHelp = (app) => app.open(messagePopup("General Help", GENERAL_HELP));

const app = createApp({
  root: document.querySelector(".textmode"),
  feed,
  tabs: tabs(feed),
  status: statusLine,
  first: (state) => state.startTab,
  keys: { " ": toggleListening, F1: showHelp, "?": showHelp }
});

// A sound file dropped anywhere on the screen is worked out by the app and listed on the Recording screen.
window.addEventListener("dragover", (event) => event.preventDefault());  // without this the browser opens the file instead
window.addEventListener("drop", (event) => {
  event.preventDefault();
  const file = event.dataTransfer.files[0];
  if (!file) return;
  app.goTo(1);
  feed.send({ type: "file", file });
});

// What the feed has to say once, in a box: a session that stopped by itself, a session kept, the app gone.
let told = 0;
feed.subscribe(({ message }) => {
  if (message && message.id !== told) app.open(messagePopup(message.title, wrap(message.text, 44), message.tone));
  told = message?.id ?? told;
});
