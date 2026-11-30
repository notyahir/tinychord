// A small kit for a text screen of 80 by 25 characters: tabs along the top, a pane of rows at the left, help
// for the selected row at the right, and boxes on top. It knows nothing of TinyChord.
//
// A screen is {rows, help, keys}. A row is {el} and may have: update(state), called on every snapshot of the
// feed; enter(app), which makes it an item that can be selected; step(by) for + and -; and help, a sentence
// or a function of the state. A tab is {title, build(state)} and may have made(state): when its value
// changes, the tab is built again.
var COLS = 80;
var ROWS = 25;
var ROOM = 20;  // rows of the pane: the panel's 22 less its frame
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
function info(label, read, labelCells = 11) {
  const value = h("span");
  const el = h("div", "row");
  el.style.setProperty("--label", labelCells);
  el.append(h("span", "", label), value);
  return { el, update: (state) => value.textContent = `:${read(state)}` };
}
function field({ label, read, choices, write, help }) {
  const value = h("span");
  const el = h("button", "row");
  el.append(h("span", "", label), value);
  let all, at;
  const step = (by) => write(all[(at + by + all.length) % all.length][0]);
  return {
    el,
    help,
    step,
    update(state) {
      all = choices(state);
      at = all.findIndex(([choice]) => choice === read(state));
      value.textContent = `[${all[at][1]}]`;
    },
    enter: (app) => all.length === 2 ? step(1) : app.open(choicePopup(label, all, at, write))
  };
}
function action({ label, help, confirm, run }) {
  const el = h("button", "row", label);
  return { el, help, enter: (app) => confirm ? app.open(confirmPopup(label, confirm, run)) : run() };
}
function submenu({ label, note, help, open }) {
  const el = h("button", "row wide");
  el.append(h("span", "", `► ${label}`), h("span", "", note));
  return { el, help, enter: (app) => app.push(open()) };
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
    keys: { ArrowUp: () => pick.move(pick.at - 1), ArrowDown: () => pick.move(pick.at + 1), Enter: choose, Escape: close }
  };
};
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
    keys: { ArrowLeft: () => pick.move(pick.at - 1), ArrowRight: () => pick.move(pick.at + 1), Enter: choose, " ": choose, Escape: close }
  };
}
var messagePopup = (title, lines, tone) => (close) => dialog(title, lines, ["Ok"], () => {
}, close, tone);
var confirmPopup = (title, question, run) => (close) => dialog(title, wrap(question, 40), ["Ok", "Cancel"], (at) => at === 0 && run(), close);
function createApp({ root, feed, tabs, status, first, keys = {} }) {
  const menubar = root.querySelector(".menubar");
  const pane = root.querySelector(".pane");
  const helpBox = root.querySelector(".help");
  const statusbar = root.querySelector(".statusbar");
  let state;
  let tab = 0;
  let stack = [];
  let popup = null;
  let made;
  const screen = () => stack.at(-1);
  const selectable = () => screen().rows.filter((row) => row.enter);
  const selected = () => selectable()[screen().at];
  function update() {
    for (const row of screen().rows) row.update?.(state);
    const help = selected()?.help ?? screen().help;
    helpBox.textContent = (typeof help === "function" ? help(state) : help) ?? "";
    statusbar.textContent = status(state);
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
    if (rows.length <= ROOM) return pane.replaceChildren(...rows.map((row) => row.el));
    const above = rows.findIndex((row) => row.enter), room = ROOM - above, at = screen().at;
    const top = screen().top = Math.max(Math.min(screen().top ?? 0, at), at - room + 1);
    pane.replaceChildren(...rows.slice(0, above).map((row) => row.el), ...selectable().slice(top, top + room).map((row) => row.el));
  }
  function show() {
    select(screen().at);
  }
  function openTab(to, at = 0) {
    tab = (to + tabs.length) % tabs.length;
    [...menubar.children].forEach((el, i) => el.setAttribute("aria-selected", i === tab));
    stack = [{ ...tabs[tab].build(state), at }];
    made = tabs[tab].made?.(state);
    show();
  }
  const app = {
    open(build) {
      app.close();
      popup = build(app.close);
      root.append(popup.el);
    },
    close() {
      popup?.el.remove();
      popup = null;
    },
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
    "+": () => selected()?.step?.(1),
    "=": () => selected()?.step?.(1),
    "-": () => selected()?.step?.(-1),
    Escape: () => {
      if (stack.length > 1) {
        stack.pop();
        show();
      }
    }
  };
  window.addEventListener("keydown", (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const run = popup ? popup.keys[event.key] : screen().keys?.[event.key] ?? screenKeys[event.key] ?? keys[event.key];
    if (!run) return;
    event.preventDefault();
    run(app, state);
  });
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
    else if (stack.length === 1 && tabs[tab].made && tabs[tab].made(state) !== made) openTab(tab, screen().at);
    else update();
  });
  return app;
}

export { h, wrap, heading, text, rule, blank, info, field, action, submenu, messagePopup, confirmPopup, createApp };
