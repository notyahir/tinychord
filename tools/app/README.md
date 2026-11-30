# The app

`server.py` is a small web server that runs on the laptop only. `./chords` starts it and opens its page, a text screen with four parts: *Live* shows the chord sounding now, *Recording* lists files and their chords, *System* shows the model and the board, and *Tools* changes the model and the look. The arrow keys, Enter, Space and Esc work it, and a sound file can be dropped anywhere on it.

## Choosing a model

Tools, "Choose the Model", lists the folders of `models/`. The one chosen becomes the model the laptop computes with. The app then asks the Daisy which model it holds (the number of bytes and a checksum of its network). If that is a different model, the app sends the chosen one with `tools/flash.sh`, shows the transfer, and reports the Daisy's own check against PyTorch.

A restart of `./chords` goes back to `distilled_every4`, or to the model named with `--model NAME`. If the Daisy holds another model by then, the bottom line of the screen says so. Choose that model on Tools and nothing is sent.

## The two pages

- **The text screen** (`index.html`) is the first page: 80 by 25 characters, worked with the keys.
- **The mouse-driven page** (`classic.html`) does the same job with a mouse, and two things more: it plays a recording under its waveform, and it scores a recording against a reference `.lab` file. Tools opens it.

Tools, "Choose the Look", lists the text screen and the six looks of the mouse-driven page: the plain one, and five after old equipment (a red LED readout, a fluorescent display, a synthesizer's LCD, an amber terminal, a hi-fi receiver). Picking a look opens the mouse-driven page in it. "Text screen" in that page's Look menu comes back.

The text screen's address with `?watch` added shows the same screen but starts and stops nothing. It is for a second display beside the one in use.

## Files

| File | Job |
|---|---|
| `index.html`, `main.js` | The text screen; `main.js` wires the feed, the screens and the keys together |
| `feed.js` | The only file of the text screen that talks to `server.py` (under `/api/`). It hands the screens a snapshot whenever something changes |
| `screens.js` | The four screens and the bottom line, built from the snapshot |
| `tui.js` | A kit for an 80 by 25 text screen: tabs, rows, help, boxes. It knows nothing of TinyChord |
| `widgets.js` | The rows of the Live screen that draw: the chord, the keyboard, the last 45 s, the level |
| `chords.js` | Chord names: what a label means, how it is written, its notes |
| `textmode.css`, `tinychord.css`, `font.css` | The character grid, the Live screen's widgets, and the font (Perfect DOS VGA 437 by Zeh Fernando) |
| `classic.html`, `app.js`, `app.css` | The mouse-driven page |
| `themes.css`, `themes.js` | Its looks, one block of `themes.css` each |
