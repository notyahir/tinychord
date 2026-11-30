// TinyChord's looks. The page as app.css draws it is the first, "Paper". Each of the others is one block of
// themes.css, switched on by the data-theme attribute of <html>, and one line of THEMES below. The choice is
// kept in this browser (localStorage), so someone who never opens the picker keeps Paper.
//
// To add a look: add a block [data-theme="name"] { ... } to themes.css and a line {id: "name", name: "..."}
// here. A look may also have the chord's name drawn on a display in place of type: display "dots" for a
// matrix of 5 by 7 dots (round: true for round ones), or "segments" for a fourteen-segment readout. Its block
// colours the display with --lit, --unlit and --glow.
//
// This file is loaded in the page's head, before anything is drawn, so the page never shows one look and then
// another.
"use strict";
const themes = (() => {
  const THEMES = [
    {id: "paper", name: "Paper"},
    {id: "led", name: "Red LED readout", display: "segments"},
    {id: "vfd", name: "Fluorescent display", display: "dots", round: true},
    {id: "lcd", name: "Synthesizer LCD", display: "dots"},
    {id: "crt", name: "Amber terminal"},
    {id: "rack", name: "Hi-fi receiver"},
  ];
  const KEPT = "tinychord-theme", page = document.documentElement;
  let now = THEMES[0];

  // Puts a look on the page. Paper is the page with no data-theme at all, so app.css alone draws it.
  function wear(id) {
    now = THEMES.find(theme => theme.id === id) || THEMES[0];
    if (now === THEMES[0]) page.removeAttribute("data-theme"); else page.setAttribute("data-theme", now.id);
  }

  // The user's choice: worn, remembered, and told to the page's script, which draws the chord and the
  // waveform again.
  function choose(id) {
    wear(id);
    try { if (now === THEMES[0]) localStorage.removeItem(KEPT); else localStorage.setItem(KEPT, now.id); } catch (refused) { /* a browser that keeps nothing: the look lasts until the page is closed */ }
    window.dispatchEvent(new Event("themechange"));
  }

  // A colour the look names in themes.css, or `otherwise` where it names none.
  const colour = (name, otherwise) => getComputedStyle(page).getPropertyValue(name).trim() || otherwise;

  // ---------------------------------------------------------------------------------------------------------
  // A display of dots: every character is 5 dots wide and 7 high, as on the character modules of the 1980s.
  // Rows from the top, a 1 for a lit dot.
  const DOTS = {
    " ": "00000 00000 00000 00000 00000 00000 00000", "A": "01110 10001 10001 11111 10001 10001 10001", "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110", "D": "11100 10010 10001 10001 10001 10010 11100", "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000", "G": "01110 10001 10000 10111 10001 10001 01111", "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110", "J": "00111 00010 00010 00010 00010 10010 01100", "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111", "M": "10001 11011 10101 10101 10001 10001 10001", "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110", "P": "11110 10001 10001 11110 10000 10000 10000", "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001", "S": "01111 10000 10000 01110 00001 00001 11110", "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110", "V": "10001 10001 10001 10001 10001 01010 00100", "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001", "Y": "10001 10001 10001 01010 00100 00100 00100", "Z": "11111 00001 00010 00100 01000 10000 11111",
    "a": "00000 00000 01110 00001 01111 10001 01111", "b": "10000 10000 10110 11001 10001 10001 11110", "c": "00000 00000 01110 10000 10000 10001 01110",
    "d": "00001 00001 01101 10011 10001 10001 01111", "e": "00000 00000 01110 10001 11111 10000 01110", "f": "00110 01001 01000 11100 01000 01000 01000",
    "g": "00000 01111 10001 10001 01111 00001 01110", "h": "10000 10000 10110 11001 10001 10001 10001", "i": "00100 00000 01100 00100 00100 00100 01110",
    "j": "00010 00000 00110 00010 00010 10010 01100", "k": "10000 10000 10010 10100 11000 10100 10010", "l": "01100 00100 00100 00100 00100 00100 01110",
    "m": "00000 00000 11010 10101 10101 10001 10001", "n": "00000 00000 10110 11001 10001 10001 10001", "o": "00000 00000 01110 10001 10001 10001 01110",
    "p": "00000 00000 11110 10001 11110 10000 10000", "q": "00000 00000 01101 10011 01111 00001 00001", "r": "00000 00000 10110 11001 10000 10000 10000",
    "s": "00000 00000 01110 10000 01110 00001 11110", "t": "01000 01000 11100 01000 01000 01001 00110", "u": "00000 00000 10001 10001 10001 10011 01101",
    "v": "00000 00000 10001 10001 10001 01010 00100", "w": "00000 00000 10001 10001 10101 10101 01010", "x": "00000 00000 10001 01010 00100 01010 10001",
    "y": "00000 00000 10001 10001 01111 00001 01110", "z": "00000 00000 11111 00010 00100 01000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110", "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110", "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000", "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    "♯": "01010 01011 01110 11010 01011 01110 11010", "♭": "10000 10000 10000 10110 11001 10010 11100", "#": "01010 01010 11111 01010 11111 01010 01010",
    "/": "00000 00001 00010 00100 01000 10000 00000", "(": "00010 00100 01000 01000 01000 00100 00010", ")": "01000 00100 00010 00010 00010 00100 01000",
    ",": "00000 00000 00000 00000 01100 00100 01000", ".": "00000 00000 00000 00000 00000 01100 01100", ":": "00000 01100 01100 00000 01100 01100 00000",
    "-": "00000 00000 00000 11111 00000 00000 00000", "+": "00000 00100 00100 11111 00100 00100 00000", "*": "00000 00100 10101 01110 10101 00100 00000",
    "?": "01110 10001 00001 00010 00100 00000 00100", "'": "00100 00100 01000 00000 00000 00000 00000", "=": "00000 00000 11111 00000 11111 00000 00000",
  };

  // The characters as a picture: one path of every dot, dim, and over it one path of the lit ones. At least
  // `least` characters wide, so a short name leaves dark cells after it as a real module does.
  function dots(characters, round, least) {
    const pitch = 10, size = round ? 8 : 8.8, count = Math.max(least, characters.length), wide = count * 6 * pitch - pitch, high = 7 * pitch;
    const dot = (x, y) => round ? `M${x + (pitch - size) / 2} ${y + pitch / 2}a${size / 2} ${size / 2} 0 1 0 ${size} 0a${size / 2} ${size / 2} 0 1 0 ${-size} 0z`
      : `M${x + (pitch - size) / 2} ${y + (pitch - size) / 2}h${size}v${size}h${-size}z`;
    let unlit = "", lit = "";
    for (let cell = 0; cell < count; cell++) {
      const rows = (DOTS[characters[cell] || " "] || DOTS["?"]).split(" ");
      for (let row = 0; row < 7; row++) for (let column = 0; column < 5; column++) {
        const drawn = dot((cell * 6 + column) * pitch, row * pitch);
        unlit += drawn;
        if (rows[row][column] === "1") lit += drawn;
      }
    }
    return [wide, high, `<path class="unlit" d="${unlit}"/><path class="lit" d="${lit}"/>`];
  }

  // ---------------------------------------------------------------------------------------------------------
  // A fourteen-segment readout. The segments of one character, by letter:
  //   a top            b upper right     c lower right     d bottom          e lower left      f upper left
  //   g middle, left   h middle, right   i upper left slant   j upper middle   k upper right slant
  //   l lower left slant   m lower middle   n lower right slant
  // Small letters have shapes of their own where a chord's name needs them told from capitals: m is minor, M
  // is not.
  const SEGMENTS = {
    "A": "abcefgh", "B": "abcdhjm", "C": "adef", "D": "abcdjm", "E": "adefgh", "F": "aefgh", "G": "acdefh", "H": "bcefgh", "I": "adjm", "J": "bcde", "K": "efgkn", "L": "def", "M": "bcefik",
    "N": "bcefin", "O": "abcdef", "P": "abefgh", "Q": "abcdefn", "R": "abefghn", "S": "acdfgh", "T": "ajm", "U": "bcdef", "V": "efkl", "W": "bcefln", "X": "ikln", "Y": "ikm", "Z": "adkl",
    "a": "abcdegh", "b": "cdefgh", "c": "degh", "d": "bcdegh", "e": "abdefgh", "f": "aefg", "g": "abcdfgh", "h": "cefgh", "i": "m", "j": "bcd", "k": "jmkn", "l": "jm", "m": "ceghm",
    "n": "cegh", "o": "cdegh", "p": "abefgh", "q": "abcfgh", "r": "eg", "s": "acdfgh", "t": "defg", "u": "cde", "v": "el", "w": "celn", "x": "ikln", "y": "bcdfgh", "z": "adkl",
    "0": "abcdefkl", "1": "bck", "2": "abdegh", "3": "abcdh", "4": "bcfgh", "5": "adfgn", "6": "acdefgh", "7": "abc", "8": "abcdefgh", "9": "abcdfgh",
    " ": "", "/": "kl", "(": "kn", ")": "il", ",": "l", "-": "gh", "+": "ghjm", "*": "ghijklmn", "=": "dgh", "?": "abhm", "'": "j", ".": "d", ":": "jm", "#": "bcdghjm",
  };
  // Where each segment lies in a cell 60 wide and 100 high: a bar is given by its two ends, a slant by its
  // two corners.
  const bar = (x1, y1, x2, y2) => { const t = 4.2, g = 1.6; return x1 === x2
    ? `M${x1} ${y1 + g}l${t} ${t}V${y2 - g - t}l${-t} ${t}l${-t} ${-t}V${y1 + g + t}z` : `M${x1 + g} ${y1}l${t} ${-t}H${x2 - g - t}l${t} ${t}l${-t} ${t}H${x1 + g + t}z`; };
  const slant = (x1, y1, x2, y2) => { const w = 6 * Math.sign(x2 - x1), h = 11 * Math.sign(y2 - y1); return `M${x1} ${y1}h${w}L${x2} ${y2 - h}V${y2}h${-w}L${x1} ${y1 + h}z`; };
  const SHAPE = {
    a: bar(8, 7, 52, 7), b: bar(52, 7, 52, 50), c: bar(52, 50, 52, 93), d: bar(8, 93, 52, 93), e: bar(8, 50, 8, 93), f: bar(8, 7, 8, 50), g: bar(8, 50, 30, 50), h: bar(30, 50, 52, 50),
    j: bar(30, 11, 30, 50), m: bar(30, 50, 30, 89), i: slant(14, 13.5, 25, 44), k: slant(46, 13.5, 35, 44), l: slant(25, 56, 14, 86.5), n: slant(35, 56, 46, 86.5),
  };
  // A sharp and a flat have a cell of their own, half as wide, as the note lamps of a tuner do: the sharp
  // above, the flat below, and the one that is meant lit.
  const SIGN = {"♯": "M9 9V45M19 6V42M3 22L25 15M3 35L25 28", "♭": "M8 54V93C22 86 26 72 16 70C12 70 9 72 8 76"};

  function segments(characters, least) {
    let unlit = "", lit = "", unlitSign = "", litSign = "", x = 0, cells = 0;
    const cell = character => {
      if (character in SIGN) {
        Object.entries(SIGN).forEach(([sign, shape]) => { const drawn = `<path transform="translate(${x})" d="${shape}"/>`; if (sign === character) litSign += drawn; else unlitSign += drawn; });
        x += 34;
        return;
      }
      const on = SEGMENTS[character] === undefined ? SEGMENTS["?"] : SEGMENTS[character];
      Object.entries(SHAPE).forEach(([name, shape]) => { const drawn = `<path transform="translate(${x})" d="${shape}"/>`; if (on.includes(name)) lit += drawn; else unlit += drawn; });
      x += 70;
      cells++;
    };
    characters.forEach(cell);
    while (cells < least) cell(" ");
    return [x, 100, `<g transform="translate(12.5) skewX(-7)"><g class="unlit">${unlit}</g><g class="unlit sign">${unlitSign}</g><g class="lit">${lit}</g><g class="lit sign">${litSign}</g></g>`];
  }

  // How many characters fill the window `box` when the display stands as high as the window: a real readout
  // has a fixed number of places, and the ones a short name leaves over stay dark. `step` and `high` are one
  // character's width and the display's height in the picture's own units, `taken` the width already spoken
  // for. Eight where the window is not on the page to be measured.
  function places(box, step, high, taken) {
    if (!box || !box.clientHeight) return 8;
    const style = getComputedStyle(box), number = name => parseFloat(style[name]) || 0;
    const wide = box.clientWidth - number("paddingLeft") - number("paddingRight"), tall = box.clientHeight - number("paddingTop") - number("paddingBottom");
    return Math.max(8, Math.floor((wide * high / tall - taken) / step));
  }

  // The chord's name drawn on the look's display, as a picture, or "" where the look sets the name in type.
  // `faint` is for words that are not a chord ("Not listening", "No chord"): the look may show them dimmer.
  // `box` is the window the picture goes into.
  function draw(text, faint, box) {
    if (!now.display) return "";
    const characters = Array.from(text.replace(/𝄪/g, "x").replace(/𝄫/g, "♭♭"));
    const [wide, high, inside] = now.display === "segments" ? segments(characters, places(box, 70, 100, 34 * characters.filter(character => character in SIGN).length))
      : dots(characters, now.round, places(box, 60, 70, -10));
    const said = text.replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
    return `<svg class="display ${now.display}${faint ? " faint" : ""}" viewBox="0 0 ${wide} ${high}" preserveAspectRatio="xMinYMid meet" role="img" aria-label="${said}"><title>${said}</title>${inside}</svg>`;
  }

  // The picker in the bar across the top.
  document.addEventListener("DOMContentLoaded", () => {
    const picker = document.getElementById("theme");
    if (!picker) return;
    // The last choice is not a look of this page: it is the app's first page, the text screen, which lists
    // these looks too
    picker.innerHTML = THEMES.map(theme => `<option value="${theme.id}">${theme.name}</option>`).join("") + '<option value="/">Text screen</option>';
    picker.value = now.id;
    picker.onchange = () => { if (picker.value === "/") location.href = "/"; else choose(picker.value); };
  });

  let kept = null;
  try { kept = localStorage.getItem(KEPT); } catch (refused) { /* nothing kept: Paper */ }
  wear(kept);
  return {draw, colour, choose, list: THEMES, current: () => now};
})();
