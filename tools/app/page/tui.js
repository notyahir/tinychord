// A small kit for a text screen of 80 by 25 characters: tabs along the top, a pane of rows at the left, a
// side pane at the right with help for the selected row and the keys that work, and boxes on top. Q closes
// the side pane and gives the pane the whole width. It knows nothing of TinyChord.
//
// A screen is {rows, help, keys, legend} and may have leave(), called when it is left. A row is {el} and may
// have: update(state, cells), called on every snapshot of the feed with the cells across the pane;
// enter(app), which makes it an item that can be selected; step(by, app) for + and -; help, a sentence or a
// function of the state; name, the heading over that help; and does, what the side pane says Enter does. A
// legend is [[key, what it does]], with a third entry where a click on the line should do it. A tab is
// {title, build(state)} and may have made(state): when its value changes, the tab is built again. A row that
// build() hands back again, the same object, stays selected if it was.
var COLS = 80;
var ROWS = 25;
var ROOM = 21;  // rows of the pane: the panel's 23 less its frame
var PANE = 49;  // cells across the pane
var PANE_ALONE = 76;  // and with the side pane closed
var SIDE = 24;  // cells across the side pane
var HINT = 20;  // cells of the bottom line that "Q Keys and Help" takes while the side pane is closed
// A text cut to so many cells, with .. where it was cut.
var cut = (text, cells) => text.length <= cells ? text : `${text.slice(0, cells - 2)}..`;
function h(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}
function wrap(sentence, width) {
  const lines = [];
  const words = sentence.split(" ").flatMap((word) => word.match(new RegExp(`.{1,${width}}`, "g")) ?? [""]);  // a word longer than a line is cut
  for (const word of words) {
    const line = lines.at(-1);
    if (line != null && line.length + 1 + word.length <= width) lines[lines.length - 1] = `${line} ${word}`;
    else lines.push(word);
  }
  return lines;
}
var heading = (title) => ({ el: h("h2", "heading", title) });
var text = (line) => ({ el: h("div", "", line) });
var rule = () => ({ el: h("div", "rule") });
var blank = () => ({ el: h("div", "blank") });
// "Label      :value", a fact that cannot be selected. `read(state, cells)` gives the value, and is told the
// cells across the pane for a value that has to be cut to fit.
function info(label, read, labelCells = 11) {
  const value = h("span");
  const el = h("div", "row");
  el.style.setProperty("--label", labelCells);
  el.append(h("span", "", label), value);
  return { el, update: (state, cells) => value.textContent = `:${read(state, cells)}` };
}
// "Label        [choice]". Enter flips a two-way field and lists the choices of a longer one. `locked(state)`
// may give a sentence saying why it cannot be changed now: then a try to change it shows that sentence.
function field({ label, read, choices, write, help, locked }) {
  const value = h("span");
  const el = h("button", "row");
  el.append(h("span", "", label), value);
  let all, at, why;
  const step = (by) => write(all[(at + by + all.length) % all.length][0]);
  const refuse = (app) => app.open(messagePopup(label, wrap(why, 40)));
  return {
    el,
    name: label,
    does: "Change Field",
    help,
    step: (by, app) => why ? refuse(app) : step(by),
    update(state) {
      all = choices(state);
      at = all.findIndex(([choice]) => choice === read(state));
      value.textContent = `[${all[at][1]}]`;
      why = locked?.(state);
    },
    enter: (app) => why ? refuse(app) : all.length === 2 ? step(1) : app.open(choicePopup(label, all, at, write))
  };
}
// "Label        [·····|··■··] +3", a whole number from -reach to +reach with the middle marked. + and - move it
// a step and stop at the ends, and Enter lists the values, the highest at the top. `locked(state)` is as a
// field's.
function slider({ label, reach, read, write, help, locked }) {
  const value = h("span");
  const el = h("button", "row");
  el.append(h("span", "", label), value);
  const signed = (number) => (number > 0 ? `+${number}` : `${number}`);
  const all = Array.from({ length: 2 * reach + 1 }, (_, i) => [reach - i, signed(reach - i).padStart(2)]);
  let at, why;
  const refuse = (app) => app.open(messagePopup(label, wrap(why, 40)));
  return {
    el,
    name: label,
    does: "List Values",
    help,
    step(by, app) {
      const to = Math.max(-reach, Math.min(reach, at + by));
      if (why) refuse(app);
      else if (to !== at) write(to);
    },
    update(state) {
      at = read(state);
      const track = all.map(([number]) => number === at ? "■" : number === 0 ? "|" : "·").reverse().join("");
      value.textContent = `[${track}] ${signed(at).padStart(2)}`;
      why = locked?.(state);
    },
    enter: (app) => why ? refuse(app) : app.open(choicePopup(label, all, reach - at, write))
  };
}
// A command. With `confirm` it asks first.
function action({ label, name = label, does = "Run", help, confirm, run }) {
  const el = h("button", "row", label);
  return { el, name, does, help, enter: (app) => confirm ? app.open(confirmPopup(label, confirm, run)) : run() };
}
// "► Label      note". Enter goes into another screen, Esc comes back. `note` is a text, or a function of the
// state for one that changes.
function submenu({ label, note, help, open }) {
  const at = h("span");
  const el = h("button", "row wide");
  el.append(h("span", "", `► ${label}`), at);
  return { el, name: label, does: "Open", help, update: (state) => at.textContent = typeof note === "function" ? note(state) : note, enter: (app) => app.push(open()) };
}
function box(title, width, height, tone = "") {
  const el = h("div", `popup box ${tone}`);
  el.setAttribute("role", "dialog");
  el.setAttribute("aria-label", title);
  const row = Math.floor((ROWS - height) / 2) + 1;
  const col = Math.floor((COLS - width) / 2) + 1;
  el.style.gridArea = `${row} / ${col} / span ${height} / span ${width}`;
  el.append(h("span", "box-title", title));
  return el;
}
function picker(items, start) {
  const pick = { at: start };
  pick.move = (to) => {
    pick.at = (to + items.length) % items.length;
    items.forEach((item, i) => item.classList.toggle("selected", i === pick.at));
  };
  pick.move(start);
  return pick;
}
// A list to pick one choice from.
var choicePopup = (title, choices, at, write) => (close) => {
  const inner = Math.max(title.length, ...choices.map(([, name]) => name.length)) + 2;
  const el = box(title, inner + 4, choices.length + 2);
  const items = choices.map(([, name]) => h("button", "option", name));
  const pick = picker(items, at);
  const choose = () => {
    close();
    write(choices[pick.at][0]);
  };
  items.forEach((item, i) => item.onclick = () => {
    pick.move(i);
    choose();
  });
  el.append(...items);
  return {
    el,
    keys: { ArrowUp: () => pick.move(pick.at - 1), ArrowDown: () => pick.move(pick.at + 1), Enter: choose, Escape: close },
    legend: [["↑↓", "Move"], ["Enter", "Choose", choose], ["ESC", "Close", close]]
  };
};
// Lines of text over a row of buttons. `chosen` gets the index of the button.
function dialog(title, lines, buttons, chosen, close, tone) {
  const names = buttons.map((name) => `[${name}]`);
  const inner = Math.max(title.length + 2, names.join("   ").length, ...lines.map((line) => line.length));
  const el = box(title, inner + 4, lines.length + 4, tone);
  const items = names.map((name) => h("button", "", name));
  const pick = picker(items, 0);
  const choose = () => {
    close();
    chosen(pick.at);
  };
  items.forEach((item, i) => item.onclick = () => {
    pick.move(i);
    choose();
  });
  const row = h("div", "buttons");
  row.append(...items);
  el.append(...lines.map((line) => h("div", line ? "" : "blank", line)), h("div", "blank"), row);
  return {
    el,
    keys: { ArrowLeft: () => pick.move(pick.at - 1), ArrowRight: () => pick.move(pick.at + 1), Enter: choose, " ": choose, Escape: close },
    legend: buttons.length > 1 ? [["←→", "Move"], ["Enter", "Choose", choose], ["ESC", "Close", close]] : [["Enter", "Close", choose]]
  };
}
var messagePopup = (title, lines, tone) => (close) => dialog(title, lines, ["Ok"], () => {
}, close, tone);
var confirmPopup = (title, question, run) => (close) => dialog(title, wrap(question, 40), ["Ok", "Cancel"], (at) => at === 0 && run(), close);
// Runs the screens. `status(state, cells)` is the bottom line, in so many cells, and `first(state)` the tab to
// open. `lamp(state)` is the top bar's lamp, as [words, whether it is on]: a state that every screen shows.
// `keys` are the keys that work on every screen, as {key: (app, state) => ...}, and `legend` what the side
// pane says of them.
function createApp({ root, feed, tabs, status, lamp, first, keys = {}, legend = [] }) {
  const menubar = root.querySelector(".menubar");
  const lampBox = root.querySelector(".lamp");
  const pane = root.querySelector(".pane");
  const count = root.querySelector(".count");
  const about = root.querySelector(".about");
  const helpBox = root.querySelector(".help");
  const keysBox = root.querySelector(".keys");
  const statusLine = root.querySelector(".status");
  let state;
  let tab = 0;
  let stack = [];
  let popup = null;
  let made;
  let full = localStorage.getItem("side") === "closed";  // the side pane closed, kept from the last visit
  let listed = "";  // the keys the side pane lists now
  const screen = () => stack.at(-1);
  const selectable = () => screen().rows.filter((row) => row.enter);
  const selected = () => selectable()[screen().at];
  // The keys that work right now, with what each does: a box's own while one is open. A third entry is
  // what a click on the line does.
  function working() {
    if (popup) return popup.legend;
    const item = selected();
    return [
      ["←→", "Select Screen"],
      selectable().length > 1 && ["↑↓", "Select Item"],
      item && ["Enter", item.does],
      item?.step && ["+-", "Step Field"],
      ...(screen().legend ?? []),
      ...legend,
      stack.length > 1 && ["ESC", "Back", back],
      ["Q", "Hide This Pane", toggleSide]
    ].filter(Boolean);
  }
  // Lists the keys in the side pane. Only when they have changed: a line drawn again under the mouse loses
  // its click.
  function listKeys() {
    const lines = working();
    const now = lines.map(([key, does]) => key + does).join();
    if (now === listed) return;
    listed = now;
    keysBox.replaceChildren(...lines.map(([key, does, run]) => {
      const line = h("div", run ? "press" : "");
      line.append(h("dt", "", key), h("dd", "", does));
      line.onclick = run;
      return line;
    }));
  }
  // Fills in everything that depends on the feed, the selection or the pane's width.
  function update() {
    for (const row of screen().rows) row.update?.(state, full ? PANE_ALONE : PANE);
    const help = selected()?.help ?? screen().help;
    about.textContent = cut(selected()?.name ?? tabs[tab].title, SIDE);
    helpBox.textContent = (typeof help === "function" ? help(state) : help) ?? "";
    listKeys();
    const [words, on] = lamp?.(state) ?? ["", false];
    lampBox.textContent = words;
    lampBox.classList.toggle("on", on);
    statusLine.textContent = status(state, COLS - 1 - (full ? HINT : 0));
  }
  // Closes or opens the side pane. The choice is kept in this browser.
  function toggleSide() {
    full = !full;
    localStorage.setItem("side", full ? "closed" : "open");
    root.classList.toggle("full", full);
    update();
  }
  function select(at) {
    const rows = selectable();
    screen().at = rows.length ? (at + rows.length) % rows.length : 0;
    rows.forEach((row) => row.el.classList.toggle("selected", row === selected()));
    place();
    update();
  }
  // Puts the screen's rows in the pane. A screen with more rows than the pane is taken to be a list: the rows
  // above its first item stay, and the items scroll under them just far enough to keep the selected one in
  // sight.
  function place() {
    const rows = screen().rows;
    count.textContent = "";
    if (rows.length <= ROOM) return pane.replaceChildren(...rows.map((row) => row.el));
    const above = rows.findIndex((row) => row.enter), room = ROOM - above, at = screen().at, items = selectable();
    const top = screen().top = Math.max(Math.min(screen().top ?? 0, at), at - room + 1);
    pane.replaceChildren(...rows.slice(0, above).map((row) => row.el), ...items.slice(top, top + room).map((row) => row.el));
    // Where the selection is in the list, with an arrow for what is out of sight above and below
    count.textContent = [top > 0 && "▲", top + room < items.length && "▼", `${at + 1} of ${items.length}`].filter(Boolean).join(" ");
  }
  function show() {
    select(screen().at);
  }
  // Leaves the screens above the first `keep` of the stack, and tells each one.
  function drop(keep) {
    while (stack.length > keep) stack.pop().leave?.();
  }
  // Goes back from a sub-screen to the screen it was opened from.
  function back() {
    if (stack.length < 2) return;
    drop(stack.length - 1);
    show();
  }
  function openTab(to, at = 0) {
    tab = (to + tabs.length) % tabs.length;
    [...menubar.children].forEach((el, i) => el.setAttribute("aria-selected", i === tab));
    drop(0);
    stack = [{ ...tabs[tab].build(state), at }];
    made = tabs[tab].made?.(state);
    show();
  }
  // Builds the open tab again, for a change in what it lists. The selected item stays selected if it is still
  // listed. Failing that, the selection stays where it was in the list.
  function rebuild() {
    const item = selected(), at = screen().at;
    openTab(tab, at);
    const now = selectable().indexOf(item);
    if (now >= 0 && now !== at) select(now);
  }
  const app = {
    // A box's lines in the side pane are drawn afresh for every box: a click on one must reach that box
    open(build) {
      popup?.el.remove();
      popup = build(app.close);
      root.append(popup.el);
      listed = "";
      update();
    },
    close() {
      popup?.el.remove();
      popup = null;
      listed = "";
      update();
    },
    back,
    push(next) {
      stack.push({ ...next, at: 0 });
      show();
    },
    refresh: () => update(),
    goTo: (to) => { app.close(); openTab(to); }
  };
  const screenKeys = {
    ArrowLeft: () => openTab(tab - 1),
    ArrowRight: () => openTab(tab + 1),
    ArrowUp: () => select(screen().at - 1),
    ArrowDown: () => select(screen().at + 1),
    Enter: () => selected()?.enter(app),
    "+": () => selected()?.step?.(1, app),
    "=": () => selected()?.step?.(1, app),
    "-": () => selected()?.step?.(-1, app),
    q: toggleSide,
    Q: toggleSide,
    Escape: back
  };
  window.addEventListener("keydown", (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const run = popup ? popup.keys[event.key] : screen().keys?.[event.key] ?? screenKeys[event.key] ?? keys[event.key];
    if (!run) return;
    event.preventDefault();
    run(app, state);
  });
  root.classList.toggle("full", full);
  root.querySelector(".hint").onclick = () => popup || toggleSide();
  menubar.replaceChildren(...tabs.map(({ title }) => h("button", "tab", title)));
  menubar.addEventListener("click", (event) => {
    const to = [...menubar.children].indexOf(event.target);
    if (to >= 0 && !popup) openTab(to);
  });
  pane.addEventListener("click", (event) => {
    const at = selectable().findIndex((row) => row.el.contains(event.target));
    if (at >= 0 && !popup) {
      select(at);
      selected().enter(app);
    }
  });
  feed.subscribe((next) => {
    state = next;
    if (!stack.length) openTab(first?.(state) ?? 0);
    else if (stack.length === 1 && tabs[tab].made && tabs[tab].made(state) !== made) rebuild();
    else update();
  });
  return app;
}

export { h, wrap, cut, heading, text, rule, blank, info, field, slider, action, submenu, messagePopup, confirmPopup, createApp };
