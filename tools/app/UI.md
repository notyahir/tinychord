# How the app should look and work

This file is for whoever changes the pages in `page/`, person or agent. Read all of it before changing anything. Yahir keeps the first section.

## Yahir's notes

Newest first. A line here wins over everything below, and over the taste of whoever is doing the work. Add a line when something bothers you: the date, the screen, what you saw, what you wanted instead.

- 2026-11-30: The screen has to fit a laptop's screen and look right on it. It fills the window. It is no longer held to 4:3.
- 2026-11-30: One app. The text screen plays, scores and removes recordings itself, and nobody should have to leave it for the mouse page.
- 2026-11-30: Models go by the README's names (TinyChord-0.68MB). The folder's name is in the help.
- 2026-11-30: A start shows "Starting". A list longer than the pane says where the selection is ("26 of 40").
- 2026-11-30: No demo feed and no hosted page.
- 2026-11-30: The bottom line is left aligned. "Q Keys and Help" stands at its right end, not in the top bar.
- 2026-11-30: The right pane should be better looking and better laid out, and its text may be smaller so that more fits. Q takes it away and the content gets the whole width, to see more of what is going on. The title goes at the top right of the tab row, not on a row of its own.
- 2026-11-30: Wants the UI to actually look better and work nicely.
- 2026-11-25: The text screen follows the setup screen of a 1990s PC: 4:3, a crisp VGA bitmap font, a navy title bar, a blue tab bar with the chosen tab as a light-gray block with blue text, a light-gray panel in two columns (about 65% and 35%) with a thin dark-blue line between them and a blue border, dark-blue headings, black labels, white for the active value, help at the top right and the keys at the bottom right, a navy bottom bar. (The navy title bar and the 4:3 shape of that day are gone: see the notes above.)

## Who looks at it

1. Yahir at his desk, with his hands on the keys.
2. People at a poster or in a class, one to two metres from a laptop, while someone plays into the Daisy. They watch. They do not touch it.
3. A reader who knows machine learning and not music, or music and not machine learning.

## What better means, in this order

1. The chord can be read from two metres the moment it changes. Nothing else on the Live screen competes with it.
2. Someone who has never seen the screen can tell within five seconds whether it is listening, and which key starts it.
3. Nothing is cut off, overlaps, or sits off the grid, in any state and in any window a laptop has. The states are the list in `look.py`.
4. Every screen answers one question. A row that does not help answer it goes to another screen, or goes away.
5. It still reads as a 1990s setup screen. A flourish such a screen would not have needs a reason.
6. The words are ones a non-specialist can follow: the README's words, not the code's.

## The text screen's rules

Ask Yahir before breaking one.

- **The grid.** 80 by 25 cells: one bar at the top with the tabs, the lamp and the title, the panel, one line at the bottom. The lamp says on every screen whether it is listening, and for how long it has heard (Yahir, 2026-12-01). It names no device: see "Where the model runs". Widths are counted in cells (`--cw`), heights in rows (`em`). No pixel sizes. The pane has 21 rows of 49 cells, and of 76 once Q has closed the side pane. A row is told how many (`update(state, cells)`) and a row that draws uses them. The side pane is 24 cells.
- **The shape.** The grid fills the window. The type is as large as the window allows (`--size`), and a row is drawn 1 to 1.35 times as tall as the typeface makes it (`--tall`), whatever the window's shape asks for. So a window from 4:3 to 16:9 is filled to its edges. A wider one has black at its sides, a taller one above and below. Nothing scrolls.
- **Too much for a pane.** A long list of items scrolls (`tui.js` does it), and the pane's bottom edge says where the selection is and which way there is more. Anything else gets pages or a sub-screen. Never smaller type.
- **Text fits.** Every text is tried at its longest: chord name, model name, file name, input name, reason for no board. Text that cannot fit is cut on purpose with `..`, as `cut()` in `tui.js` does. A box must never cut it, and it must never run into its neighbour.
- **One typeface, two sizes of text.** The screen's own, and three quarters of it for the help and the key legend in the side pane: 32 characters to a line. Only the chord's name is larger: as many whole times the text size as fits its box, six at most. No bold, no italic.
- **Colours.** Only these, each for what the table says. A new colour needs a new job.

| Colour | Means |
|---|---|
| White | The selected item. Text on a dark box |
| Blue | An item that can be selected. The tab bar and the frame. A bass note that is not the root |
| Navy | Headings, the top and bottom bars, the chord box, settled chords |
| Light blue | Chords that may still change |
| Black | Facts and help |
| Cyan | What is sounding: the chord's notes on the keyboard, and the chord of a recording as it plays |
| Red box | Something went wrong |
| Green, yellow, red on the meter | Input level: up to -12 dB, up to -4 dB, above |

- **The keys.** The same key does the same thing on every screen. Every item can be reached with the keys, and the mouse does the same: a line of the legend that names a key can be clicked. The legend in the side pane names only the keys that work right now: `tui.js` works it out from the selected row (`does`), the screen (`legend`) and the box that is open.
- **Help.** Every item that can be selected has help: what it does, and what it costs if it costs something (minutes, a board that must stay plugged in, a file that is deleted).
- **Names.** A model is called what the README calls it: `titled()` in `screens.js` makes the name from the megabytes of its weights (TinyChord-6.4MB). Where a screen says how a model was used, `version()` adds the seconds of sound it reads at once, as the README's table does: TinyChord-6.4MB-5s on System for a 5 s window, TinyChord-6.4MB-80s on a recording for a file's 80 s clips. The streaming model is TinyChord-0.38MB-stream. The folder the README calls the model of TinyChord-256KB-5s is listed as TinyChord-0.23MB, by its megabytes like the rest, because the app runs it in the main program. Its help says whose model it is. What the app says when a send has ended names folders, and the box that shows it turns them into these names (`renamed()`). The board is "the Daisy Pod", two words, as the README writes it (Yahir, 2026-12-06, through the session that keeps `server.py`; it was "the DaisyPod" from 2026-12-01 until then), on the mouse page too. The app says "the board" where it gives its reason for not using one, as the terminal tools do: `feed.js` turns that into "the Daisy Pod" on the bottom line, in every box and on a recording (`podded()`). The name is a cell longer than it was, and several lines are fitted to the pane's 49 cells, so a line that names it is counted again when its words change. The two pages are "the text screen" and "the mouse page".
- **The README's words.** The top README has a Terms table. A word on a page means what it means there: window, clip, frame, front end, network, decoder, SDRAM, on-chip memory, main program. A number that the README measured is not typed into a page: the page shows what the app measured in this session, or says nothing.
- **Steps.** The streaming model reads no window: it names a chord for every step of 0.09 s of sound, final when it comes. The Daisy Pod works so while it runs its second program, the streaming one (`board.streaming`), and a laptop input if streaming is chosen for it. A session in steps says Step on System, and its timeline has one colour and no key. `feed.js` says where this holds (`inSteps`, for the chosen source and for the session shown), and a session that has answered says it itself (`streaming` in `/api/live`). Asked for by the session that keeps `server.py`, with Yahir's yes, on 2026-12-03.
- **Where streaming is chosen.** For a laptop input it is one more choice of the Window field, "Streaming, 0.09 s steps", offered where this laptop can stream (`stream.laptop`). The Live screen has no row to spare for a field of its own. For the Daisy Pod it is the program, so Live has no Window while the Daisy Pod runs the streaming program, and Tools has "Choose the Daisy Pod's Program", offered where the app can put the streaming program on it (`stream.board`). The Window field's help points there while the Daisy Pod is the device, and says so where the laptop cannot stream (Yahir, 2026-12-06: "how do i see if I have the streaming model or not?"). Either program is flashed onto the Daisy Pod: the help says so, a box asks first, and the progress is shown as a model's is.
- **Where the model runs.** The bottom line says on every screen which model runs on which device: "TinyChord-6.4MB is running on this laptop." while the app listens, and "will run" before a start. Yahir, 2026-12-06: with no Daisy Pod plugged in nothing on Live said that the laptop was doing the work, and "the model needs to be clear from what device it is running on". It is not said through who is listening ("Laptop Listening" was tried that day and taken out): the device that hears the sound need not be the one the model runs on. With the Daisy Pod's line input the model runs on the Daisy Pod, and with a sound input of the laptop on the laptop, in the Daisy Pod's code. What is plugged in follows the model's sentence where the laptop runs it: "No Daisy Pod is plugged in.", "A Daisy Pod is connected.", or the app's reason, cut if it is longer than the line. Where the Daisy Pod is the source and none can be used, nothing would run, and the reason leads. System keeps the two apart in two rows: "Listening To" is where the sound comes from, "Model Runs On" is the device. Live has the two as two fields (Yahir, 2026-12-06: "Shouldn't we have another control that allows you to pick between running it on the Laptop or the DaisyPod?"): "Runs On" chooses the device, the Daisy Pod or the laptop, and "Source" under it the sound that device hears. The app has the sound and the model on one device in a live session, so the Daisy Pod's source is "its line input" and a try to change it says why. The field took Live's one spare row, the blank between the timeline and the input level: Live is full at 21 rows. The mouse page has the same pair, "Runs on" and "Sound input".
- **Two models.** The app's model reads windows and files. The streaming model names steps. The bottom line names the one that runs or would run: on the Daisy Pod the model the Daisy Pod holds, on the laptop the streaming model for a session in steps and the app's model otherwise. System names the model of the session shown. Tools shows the app's model beside "Choose the Model". A model chosen while the Daisy Pod runs the streaming program puts the main program back on it, and the box says so.
- **The parts.** `feed.js` is the only file that talks to `server.py`. `tui.js` knows nothing of TinyChord. `screens.js` is lists of rows, and what draws is in `widgets.js`. No library, no build step, nothing fetched from the network.

## Working nicely

- A key press shows something at once. Work that takes longer shows a word for it, as "Starting" does.
- A stop shows at once (Yahir, 2026-12-01). The screen says Stopped while the app finishes the session, which takes seconds on the Daisy Pod. A start asked for meanwhile waits for it and shows "Starting".
- Live data never moves the selection, closes a box, or changes the screen. A screen whose list changes is built again (`made` on its tab), and keeps its selected item if its rows are made once and handed back, as the Tools screen's are (`rebuild()` in `tui.js`). The Recording screen makes its rows afresh, so there the selection keeps its place in the list.
- A setting that cannot be changed now says why in its help, and says it in a box when it is tried (`locked` in `field()`).
- Anything that takes minutes or cannot be undone asks first.
- A command always answers. Reconnect says what it found even when nothing changed.
- A failure is a red box that says what happened and what to do next. What stays true for a while (no board, a model on its way) is on the bottom line. While the side pane is closed that line shares its row with the hint for Q: the usual line keeps the model and its device and drops what is plugged in if it must, and a sentence too long to share pushes the hint out.
- A sub-screen that holds something running stops it when it is left (`leave()`): a recording stops playing on Esc and on a change of tab.

## The mouse page

`classic.html` has six looks: Paper, drawn by `app.css`, and five blocks of `themes.css`. The text screen is the app, and what people need every day belongs on it. The mouse page stays for what it alone has: a recording's waveform, the average of three shifts, and a box that leaves the Daisy out for one file. A change to it is looked at in all six looks. It speaks of steps for any session that streams, and its header names the model the Daisy Pod runs (2026-12-03). Since 2026-12-06 it names models, the Daisy Pod and the scores as the text screen does, and its header is worded as the text screen's bottom line: which model runs on which device, then what is plugged in. It cannot choose a model, the Daisy Pod's program, or streaming: a laptop session streams there only if the app was started with `--stream`. This file has no other rules for it yet. `look.py --mouse` takes its pictures: six states in each look, with the typefaces it falls back on, since the ones it asks Google for are not fetched.

## How to look at it

Judge the page from pictures, never from the code.

```
$PY -I tools/app/look.py                         78 pictures in /tmp/tinychord_look/
$PY -I tools/app/look.py live_long chart         two of them
$PY -I tools/app/look.py --size 1280x720 --size 1200x900 --size 640x480
$PY -I tools/app/look.py live --scale 2          the picture in the top README (docs/figures/app.png)
$PY -I tools/app/look.py --mouse                 the mouse page: 6 states in each of its 6 looks
$PY -I tools/app/look.py --mouse --look led recording
$PY -I tools/app/look.py --list
```

`$PY` is the Python of `docs/setup.md`. The script needs the `playwright` package and Google Chrome. If it is missing, say so and ask before installing anything.

- Look at 1440x900 (a laptop, and what the script takes when no size is given), 1280x720 (the widest shape that is still filled), 1200x900 (4:3, the tallest) and 640x480 (the smallest).
- The script answers the page in place of the app, with made-up answers. A picture shows how a state is drawn. It does not show that the app gets there. After a change to `feed.js` or `server.py`, the real app (`./chords`) has to be looked at too. If you could not look at it, say so.
- A new state on the page gets a line in `STATES` in the same change. The script prints any error the page stops on.

## How to work

1. Read `tools/app/README.md` and the comment at the top of each file you will touch.
2. Take the pictures before you change anything. Write down what is wrong, the thing a person at the poster would notice first at the top.
3. A fix inside one row or one widget: do it. Moving rows between screens, or changing the tabs, the colours, the keys, the typeface or how the screen fills the window: say what and why, and wait for Yahir.
4. One change at a time. Take the pictures again after each, and compare them with the ones from before.
5. Never say fixed without a picture of it.
6. When a file is added, removed or changes its job, correct the tables in `tools/app/README.md` and `tools/README.md`.
7. Do not commit. Yahir does.
8. Report in plain words, the answer first: what changed and in which files, where the pictures from before and after are, what you did not look at, and what is Yahir's to decide. No em dashes, no diagrams drawn with characters.

## Code and words

- One short comment above each function saying what it is for. Other comments say why, not what. Nothing that reads as written by a machine.
- Plain code a person can read at a glance. No guards against things that cannot happen.
- `tui.js` and `widgets.js` have `var`, one `export` line at the end, and most of their function comments missing. When you change a function there, give it its comment back.
- On the screen: Title Case for labels and commands, sentences for help. `#` and `b` for sharp and flat, because the typeface has no signs for them.

## Do not

- Change what the app computes: `server.py` beyond what a page has to be told, `firmware/`, `models/`, `eval/`, `data/`, `labels/`.
- Start a session on the Daisy, send it a model, or run `tools/flash.sh`.
- Leave pictures or other working files in the repository. They go to `/tmp`. The one picture that is kept is `docs/figures/app.png`.
- Build a demo feed or host the page (Yahir, 2026-11-30).

## Known problems

Seen on 2026-11-30 in `look.py`'s pictures, which use made-up answers. None was looked at with the board, and none of the day's changes was tried in the real app. Take a row out when its picture shows it gone.

| # | Problem | Where to see it |
|---|---|---|
| 1 | Playing a recording, removing one and scoring a dropped `.lab` file were tried only against `look.py`'s stand-in, in Chrome, with silence for sound. Each has to be done once in the real app. Safari and Firefox were never opened | `playing`, `remove` |
| 2 | Nobody has found the longest chord name the model can print. The chord box sizes any name to fit, down to twice the text size for 19 characters, but the real longest name should be a state. The chord table is inside each model file (`firmware/common/data_file.h`), and `describe()` in `chords.js` gives the name | `live_long` |
| 3 | The model list's help says what a model is and what sending it costs, and not what it gives: its time on the Daisy Pod and its scores are in the README's table only. The page is told a model's folder and megabytes and nothing else, and the README's numbers are not typed into a page. The app would have to read them from a results file and hand them over | `models` |
| 4 | Since 2026-12-01 a stop shows "Stopped" at once without waiting for the app, and a check that finds nothing wrong puts up no box: the System screen has its line. This was tried only against a stand-in with delays put in by hand. With the Daisy Pod it has to be done once: a stop, a start straight after it, and a check that differs, which should still bring a red box | `stopping`, `restarting` |
| 5 | The selected item is white on light gray: a contrast of 2.3 to 1, where 4.5 to 1 is the usual floor for text. The white is Yahir's choice of 2026-11-25, so a change is his to make | `stopped` |
| 6 | Runs On, Source and Window sit on the Live screen though they can only be changed while it is stopped. Moving them to another screen would leave Live to answer one question, and give back the blank row that Runs On took on 2026-12-06: since then the timeline's lower row of names stands directly on "Input Level". That moves rows between screens, so it waits for Yahir | `live` |
| 16 | Runs On chooses the device for a live session only. Two things it suggests are not there, and both are the app's to do, not the page's. A model chosen on Tools is still sent to a Daisy Pod that is plugged in, also while the laptop runs the model, so choosing one is not at once then. And the sound cannot come from one device while the model runs on the other | `runs_on`, `models` |
| 7 | The bottom line's reason for no Daisy Pod is the app's sentence with "board" turned into "Daisy Pod" (`sentence()` in `feed.js`). Two of the four reasons still read as the terminal tools': "the board does not answer (is it running firmware/chordformer?)" and "another TinyChord program is using it (process N; close that one first)". They come from `chords_of.py`. The mouse page's header words them the same way since 2026-12-06. Since that day the reason follows "TinyChord-6.4MB will run on this laptop.", and after that sentence the "it" of the second reason reads as the laptop | `no_board`, `no_answer` |
| 8 | On a recording's chords the legend names PgDn and PgUp when there is only one page | `chart` |
| 9 | The Tab key moves a focus that cannot be seen. The arrow keys are the way to move | Any screen |
| 10 | With the side pane closed, System and Tools have nothing for the width they gain, but for one row: System's "Listening To" shows a long name whole | `full_system`, `full_streaming_system` |
| 11 | The mouse page's new words of 2026-12-06 (models by the README's names, "Daisy Pod", the scores' names, a hint with no time typed in) were looked at in `look.py`'s pictures in all six looks, and in the real app in Paper only, with a file replayed and the app's own recordings. Both times in the typefaces it falls back on: nobody has looked at them in its own typefaces, or with a Daisy Pod | `look.py --mouse` |
| 12 | Nobody has looked at the pages with a Daisy Pod that runs the streaming program: its words were tried only against `look.py`'s stand-in. The program list of 2026-12-03 was drawn by the real app with the Daisy Pod plugged in (the session that keeps `server.py` looked), but nobody has pressed Enter on a program there: it flashes the Daisy Pod. It has to be done once by Yahir, both ways, with a look at the progress and the box at the end. A laptop session that streams was looked at in the real app on 2026-12-03, with a file replayed and `/api/status` answered by a script in the app's place, since asking it opens the Daisy Pod's port | `streaming`, `programs`, `program_sending`, `program_done` |
| 13 | "Time for One Step" is the mean for the network and the decoder (`work`), with the front end left out. The Daisy Pod prints it only as a session ends, so the row says "when listening stops" until then. The laptop says it with every second. The app's `took` is the step's length, not a time that was measured, so it is not shown | `streaming_measured`, `laptop_streaming_system` |
| 14 | An input under 0.003 of full scale for more than 4 s gets the app's note for silence, though chords may be named from it. Seen in the real app on 2026-12-03 with `eval/own/live_2026-11-24_181445.wav`, which peaks at about -53 dB: the bottom line said "The input is silent" under Fm7. The line for silence is the app's | Not in `look.py` |
| 15 | The mouse page's Source buttons show what is chosen on that page, not the source of a session that was started elsewhere. Its hint and its facts do follow the session | `classic.html`, not in `look.py` |
