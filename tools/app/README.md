# The app

`server.py` is a small web server that runs on the laptop only. `./chords` starts it and opens its page, a text screen with four parts: *Live* shows the chord sounding now, *Recording* lists files and their chords, *System* shows the model and the board, and *Tools* changes the model and the look. The arrow keys, Enter, Space and Esc work it, and a sound file can be dropped anywhere on it.

## How it fits together

```
browser page (page/)  <->  server.py  ->  the board's code, built for the laptop (tools/laptop/)
                                      ->  the board, over USB
                                      ->  tools/flash.sh   send a model to the board

in the terminal: chords_of.py   the chords of a file
                 chords_live.py live chords
```

The analysis of a file and the live session on the Daisy are `server.py`'s own code. It takes from the two terminal tools the parts they share: finding a sound input and running one window of sound (`chords_live.py`), and opening the board if it holds the right model (`chords_of.py`). It runs each in a thread, and the page asks it for progress. Only one thread talks to the board at a time.

## Choosing a model

Tools, "Choose the Model", lists the folders of `models/`. The app first asks the Daisy which model it holds (the number of bytes and a checksum of its network: a number worked out from the bytes). If the Daisy holds the chosen one, if no Daisy is plugged in, or if another program is using it, the app uses the chosen model and sends nothing. Otherwise (it holds another model, does not answer, or waits in its *bootloader*, the small program that starts first) the app sends the chosen one with `tools/flash.sh`, shows the transfer, and reports the Daisy's own check against PyTorch. When a model is sent, the model in use changes only once the Daisy shows that it holds it.

A restart of `./chords` goes back to `distilled_every4`, or to the model named with `--model NAME`. If the Daisy holds another model by then, the bottom line of the screen says so. Choose that model on Tools and nothing is sent.

## The two pages

- **The text screen** (`index.html`) is the first page: 80 by 25 characters, worked with the keys.
- **The mouse-driven page** (`classic.html`) does the same job with a mouse. It also plays a recording under its waveform, scores it against a reference `.lab` file, averages three transpositions, has a box that turns the Daisy on or off for a file, and can remove a recording. It cannot choose a model. Tools opens it.

Tools, "Choose the Look", lists the text screen and the six looks of the mouse-driven page: the plain one ("Paper"), and five after old equipment (a red LED readout, a fluorescent display, a synthesizer's LCD, an amber terminal, a hi-fi receiver). Picking a look opens the mouse-driven page in it. "Text screen" in that page's Look menu comes back.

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
| `classic.html`, `app.js`, `app.css` | The mouse-driven page. `app.css` draws its plain look, Paper |
| `themes.css`, `themes.js` | Its other five looks: one block of `themes.css` each |
