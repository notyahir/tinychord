# The app

`server.py` is a small web server that runs on the laptop only. `./chords` starts it and opens its page, a text screen with four parts: *Live* shows the chord sounding now, *Recording* lists files with their chords and plays them, *System* shows the model and the board, and *Tools* changes the model and the board's program. The arrow keys, Enter, Space and Esc work it, and the mouse does the same. The screen fills the browser's window on a laptop. Q closes the pane of help and keys at its right and gives the rest the whole width.

## How it fits together

```
browser page (page/)  <->  server.py  ->  the board's code, built for the laptop (tools/laptop/)
                                      ->  the board, over USB
                                      ->  tools/flash.sh   send a model to the board

in the terminal: chords_of.py   the chords of a file
                 chords_live.py live chords
```

The analysis of a file and the live session on the Daisy are `server.py`'s own code. It takes from the two terminal tools the parts they share: finding a sound input and running one window of sound (`chords_live.py`), and opening the board if it holds the right model (`chords_of.py`). It runs each in a thread, and the page asks it for progress. Only one thread talks to the board at a time.

## Recordings

A sound file dropped anywhere on the text screen is worked out and listed on Recording. Drop a `.lab` file of the right chords together with it and the answer is scored against them. Enter on a recording shows its chords, a page at a time, and what was measured on it. Play plays its sound, marks the chord that sounds and turns the pages with it. Remove This Recording deletes its folder in `eval/own/`. A sound file that was named to `./chords` stays where it is.

## Choosing a model

Tools, "Choose the Model", lists the folders of `models/` under the names the README gives them: TinyChord and the megabytes of its weights, largest first, and "ChordFormer as released" for `full`. The help beside each one names its folder. Where a screen says how a model was used, the name ends in the seconds of sound it read at once, as in the README's table: TinyChord-6.4MB-5s on System for a 5 s window, TinyChord-6.4MB-80s on a recording for a file's 80 s clips. The app first asks the Daisy which model it holds (the number of bytes and a checksum of its weights: a number worked out from the bytes). If the Daisy holds the chosen one, if no Daisy is plugged in, or if another program is using it, the app uses the chosen model and sends nothing. Otherwise (it holds another model, does not answer, or waits in its *bootloader*, the small program that starts first) the app sends the chosen one with `tools/flash.sh`, shows the transfer, and reports the Daisy's own check against PyTorch. When a model is sent, the model in use changes only once the Daisy shows that it holds it.

A restart of `./chords` goes back to `distilled_every4` (TinyChord-6.4MB), or to the model named with `--model NAME`, a folder's name. If the Daisy holds another model by then, the bottom line of the screen says so. Choose that model on Tools and nothing is sent.

## Streaming

The streaming program (`firmware/stream_live`, kept in `tinychord_work` for now) runs TinyChord-0.38MB-stream (`models/stream_0.17_8bit`): a chord for every step of 92.9 ms of sound, each final when it comes. The app tells which program the Daisy runs from one question (`board_with` in `chords_of.py`): the main program answers with its model's size and checksum, the streaming program refuses the question. A Daisy that streams is used for Live only. It takes no file's clips, so a file is then worked out on the laptop alone, and choosing a model on Tools puts the main program back with that model.

`./chords --stream` or `./chords --mic --stream` makes the laptop's live sessions stream too. The same chain, built for the laptop from `tinychord_work/stream/cpp/stream_laptop.cpp` on first use, prints what the board prints, and on the same sound gives the board's chords and the same fingerprint of every step's scores. A streamed laptop session can be kept as a recording, as a windowed one can.

`/api/program` puts either program on the Daisy: `{"program": "streaming"}` flashes `firmware/stream_live` with `tinychord_work/tools/flash.sh` and sends it its model, `{"program": "main"}` flashes `firmware/chordformer` with the app's model. `/api/status` keeps apart the app's own model, for windows of sound and for files (`model`), the program and model the Daisy runs (`board.streaming`, `board.model`), and the streaming there is, with its model (`stream`). A session says for itself whether it streams (`streaming` in `/api/live`), and so which of the two models names its chords.

On the text screen, Tools has "Choose the Daisy Pod's Program": the main program and the streaming program, the one the Daisy runs marked. Choosing the other asks first, then flashes it. On Live, a laptop input's Window field has one more choice after the window lengths, "Streaming, 0.09 s steps". The bottom line says on every screen which model runs on which device: "TinyChord-6.4MB is running on this laptop." while the app listens, and "will run" before a start. For the Daisy's line input that is the model the Daisy holds, running on the Daisy. For a laptop input it is the streaming model or the app's own, running on the laptop in the board's code. The mouse page has neither control. It words a streamed session as one.

## The two pages

- **The text screen** (`index.html`) is the app: 80 by 25 characters, worked with the keys. Everything the app does can be done on it.
- **The mouse page** (`classic.html`) does the same job with a mouse. It also draws a recording's waveform, averages three shifts, and has a box that turns the Daisy on or off for a file. It cannot choose a model.

Tools, "Pages and Looks", lists the text screen and the six looks of the mouse page: the plain one ("Paper"), and five after old equipment (a red LED readout, a fluorescent display, a synthesizer's LCD, an amber terminal, a hi-fi receiver). Picking a look opens the mouse page in it. "Text screen" in that page's Look menu comes back.

The text screen's address with `?watch` added shows the same screen but starts and stops nothing. It is for a second display beside the one in use.

## Files

The page's own files are in `page/`.

| File | Job |
|---|---|
| `index.html`, `main.js` | The text screen; `main.js` wires the feed, the screens and the keys together |
| `feed.js` | The only file of the text screen that talks to `server.py` (under `/api/`). It hands the screens a snapshot whenever something changes |
| `screens.js` | The four screens and the bottom line, built from the snapshot |
| `tui.js` | A kit for an 80 by 25 text screen: tabs, rows, help, boxes. It knows nothing of TinyChord |
| `widgets.js` | The rows of the Live screen that draw: the chord, the keyboard, the last 45 s, the level |
| `chords.js` | Chord names: what a label means, how it is written, its notes |
| `textmode.css`, `tinychord.css`, `font.css` | The character grid, the Live screen's widgets, and the font (Perfect DOS VGA 437 by Zeh Fernando) |
| `classic.html`, `app.js`, `app.css` | The mouse page. `app.css` draws its plain look, Paper |
| `themes.css`, `themes.js` | Its other five looks: one block of `themes.css` each |

## Changing how it looks

[`UI.md`](UI.md) says how the app should look and work, and lists what is known to be wrong. Read it before changing a page. `look.py` opens the text screen with made-up answers in place of `server.py` and saves a picture of each of its states, so a change can be looked at with no board and no sound: `$PY -I tools/app/look.py`. With `--mouse` it does the same for the mouse page in each of its six looks. It needs the `playwright` package and Google Chrome. The picture of the app in the top README is one of them: `$PY -I tools/app/look.py live --scale 2`.
