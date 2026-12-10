"""Take a picture of every state of the app's text screen, with no board and no sound.

  $PY -I tools/app/look.py                 every state, into /tmp/tinychord_look/
  $PY -I tools/app/look.py live chart      only those states
  $PY -I tools/app/look.py --mouse         the mouse page's states, in each of its six looks
  $PY -I tools/app/look.py --list          the names of the states

The text screen (tools/app/page/index.html) is opened in Chrome with no app behind it. This file answers what
the page asks under /api/ in place of tools/app/server.py, with the made-up answers below. A state is a set of
those answers and the keys to press once the page is up. An answer given as a tuple is a row of answers, one
for each time the page asks, and the last from then on. So a picture shows how the page draws a state. It does
not show that the app can get there: after a change to feed.js or server.py, look at the real app too.

The mouse page (classic.html) asks the same /api/. Its states are fewer, and name what to click in place of
keys. The typefaces it asks Google for are not fetched, so its pictures show the ones it falls back on.

When server.py's answers change, change the answers here too, or the pictures show a page that no
longer exists.

It needs the playwright package (pip install playwright) and Google Chrome. It writes PNG files and nothing
else.

Options: --out FOLDER (default /tmp/tinychord_look), --size WxH (default 1440x900, a laptop's window; may be
given more than once), --scale N (N pixels of picture to one of the page, for a picture to print), --mouse,
--look NAME (one of the mouse page's looks; may be given more than once), --list.
"""
import argparse
import io
import json
import urllib.parse
import wave
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGE = Path(__file__).resolve().parent / "page"
KINDS = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
HOME = "http://tinychord.test/"  # no such place: every request for it is answered by this file

CHORDS = ["D:min7", "G:7", "C:maj7", "C:maj7/3", "E:hdim7", "A:7(b9)", "D:min7", "G:sus4(b7)", "G:min7", "C:7", "F:maj7", "Bb:maj/3", "F:min7", "Bb:7", "Eb:maj7", "N"]


# Chords of 2.4 s each, as the app's rows: start, end, label.
def rows(labels): return [[round(2.4 * i, 1), round(2.4 * (i + 1), 1), label] for i, label in enumerate(labels)]


# What /api/live answers 40.8 s into a session on the Daisy: 15 settled chords, and `now`, which the newest
# window may still change.
def session(now="D:min7", **changed):
    return {"running": True, "source": "daisy", "where": "the Daisy Pod's line input", "window": 5, "rows": rows(CHORDS[:15]), "tail": [[36.0, 40.8, now]], "now": now,
            "settled": 36.0, "heard": 40.8, "level": 0.11, "took": 1.61, "work": 1.6, "age": 0.4, "windows": 25, "note": "", "check": None, "error": "", "saved": None, "streaming": False,
            "change": 0, "seventh": 0, "pod": {"change": 0, "seventh": 0}} | changed


# What it answers while the Daisy runs the streaming program: no windows, a step for every 92.9 ms of sound, and
# a chord that is final when it comes, so `tail` is the chord on show and `windows` counts steps. `work`, the
# Daisy's own time for a step, comes only as the session ends.
def stream(now="D:min7", **changed):
    return session(now) | {"where": "the Daisy Pod's line input, streaming", "window": 2048 / 22050, "took": 2048 / 22050, "work": 0.0, "windows": 439, "streaming": True, "pod": None} | changed


# And while this laptop streams a sound input of its own: the same steps, and the time for a step said with
# every second.
def laptop_stream(now="D:min7", **changed):
    return stream(now) | {"source": "laptop", "where": "MacBook Pro Microphone, streaming", "work": 0.00021} | changed


# And while this laptop names the windows of a sound input of its own, twice a second. `turned` is where the
# decoder's two settings stand.
def laptop(now="D:min7", turned=(0, 0), **changed):
    return session(now) | {"source": "laptop", "where": "MacBook Pro Microphone", "window": 20, "took": 0.21, "work": 0.21, "windows": 96, "change": turned[0], "seventh": turned[1], "pod": None} | changed


# The streaming there is: its model, whether this laptop can stream, whether the streaming program can be put on
# the Daisy from here, and whether a laptop session streams unless asked (./chords --stream).
STREAM = {"model": "stream_0.17_8bit", "model_mb": 0.380448, "laptop": True, "board": True, "default": False}
STREAM_MODEL = {"model": STREAM["model"], "model_mb": STREAM["model_mb"]}
# The Daisy with the main program and the app's model
BOARD = {"connected": True, "busy": False, "why": "", "streaming": False, "model": "distilled_every4", "model_mb": 6.375}
STATUS ={"model": "distilled_every4", "model_mb": 6.375, "step": 4, "board": BOARD, "stream": STREAM, "inputs": [[0, "MacBook Pro Microphone"], [2, "Scarlett 2i2 USB"]], "start": {}}
# The seven folders of models/, by their real names
MODELS = [{"name": name, "mb": mb} for name, mb in [
    ("distilled_every4", 6.375),
    ("distilled_prune_75_conv25_heads50_rank32_mrank32_every4_4bit_packed_half", 0.39),
    ("distilled_prune_93.75_conv75_heads75_rank24_mrank24_every4_3bit_cut9_packed", 0.23),
    ("distilled_prune_93.75_conv75_heads75_rank24_mrank24_every4_3bit_cut9_packed_half", 0.17),
    ("distilled_prune_93.75_conv75_heads75_rank32_mrank32_every4_4bit_packed_half", 0.25),
    ("distilled_rank32_mrank32_every4_4bit_packed_half", 0.68),
    ("full", 6.375)]]
RECORDINGS = [
    {"id": "a", "name": "autumn_leaves_trio_take3.wav", "created": 1796000000, "seconds": 192.0, "model": "distilled_every4", "board": True, "reference": True, "live": False},
    {"id": "b", "name": "Live session, 29 Nov 2026, 21:14", "created": 1795990000, "seconds": 63.0, "model": "distilled_every4", "board": False, "reference": False, "live": True},
    {"id": "c", "name": "guitarset_05_Jazz2-110-Bb_comp_mic_and_a_name_too_long_for_its_row.wav", "created": 1795900000, "seconds": 31.9, "model": "distilled_every4", "board": False, "reference": False, "live": False},
]
MANY = [{"id": f"m{i}", "name": f"take_{i:02d}_blues_in_F.wav", "created": 1796000000 - 900 * i, "seconds": 30.0 + i, "model": "distilled_every4", "board": False, "reference": False, "live": False}
        for i in range(40)]
# One recording's result.json. The text screen reads its chords, its model and what was measured on it. The
# mouse page also draws its waveform (`peaks`, each of 0 to 1000) and the lanes of the Daisy and the reference.
SCORES = {"root": 68.0, "maj_or_min": 61.2, "true_sevenths": 44.8, "mirex_majmin": 60.3, "mirex_sevenths": 41.9}
RECORDING = {"id": "a", "name": RECORDINGS[0]["name"], "seconds": 192.0, "model": "distilled_every4", "model_mb": 6.375, "clip_seconds": 80.0, "shifts": 1, "rows": rows(CHORDS * 5),
             "laptop_seconds": 4.1, "board": {"used": True, "same": 8262, "frames": 8268, "intact": True, "seconds": 66.4, "rtf": 0.346, "rows": rows(CHORDS[:14] + ["F:maj7", "N"] + CHORDS * 4)},
             "reference": {"rules": list(SCORES), "scores": {"laptop": SCORES, "board": SCORES}, "rows": rows((CHORDS[1:] + CHORDS[:1]) * 5)},
             "peaks": [100 + 37 * i % 700 for i in range(3840)], "peak_seconds": 0.05}
# A live session that this laptop streamed, and that was kept
STREAMED = STREAM_MODEL | {"id": "b", "name": RECORDINGS[1]["name"], "seconds": 63.0, "clip_seconds": 2048 / 22050, "rows": rows(CHORDS), "board": None, "reference": None,
                           "live": "Named live from MacBook Pro Microphone, streaming, a step every 92.9 ms, by the streaming program's code on the laptop."}
# A live session that this laptop named in windows, with the decoder's two settings off the middle, and that was kept
TURNED = {"id": "b", "name": RECORDINGS[1]["name"], "seconds": 63.0, "model": "distilled_every4", "model_mb": 6.375, "clip_seconds": 20.0, "rows": rows(CHORDS), "board": None,
          "reference": None, "knobs": [[2, -3]], "live": "Named live from MacBook Pro Microphone, in windows of 20 s, by the Daisy Pod's code on the laptop. "
          "The decoder's two settings were at +2 for chord changes and -3 for sevenths, of -5 to +5."}

# A recording's sound, for the page to play: silence, as long as the recording.
def silence(seconds):
    sound = io.BytesIO()
    with wave.open(sound, "wb") as file:
        file.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
        file.writeframes(bytes([128]) * int(8000 * seconds))
    return sound.getvalue()


# What the app answers under /api/ when nothing is going on. None: the app has not answered yet.
ANSWERS = {
    "status": STATUS,
    "live": {"running": False, "rows": [], "tail": [], "now": "", "change": 0, "seventh": 0},
    "recordings": RECORDINGS,
    "recording": RECORDING,
    "models": {"models": MODELS, "deploy": {"running": False}},
    "deploy": {"running": False},
    "live/keep": {"error": "There is no finished laptop session to keep."},
    "delete": {"ok": True},
}

NO_BOARD = {"status": STATUS | {"board": BOARD | {"connected": False, "why": "no board is plugged in", "model": None, "model_mb": None}}}
NO_ANSWER = {"status": STATUS | {"board": NO_BOARD["status"]["board"] | {"why": "the board does not answer (is it running firmware/chordformer?)"}}}
# The Daisy runs the streaming program, with that program's model. The app's own model is still the one it
# names as its own, whatever session runs
STREAMING = {"status": STATUS | {"board": BOARD | {"streaming": True} | STREAM_MODEL}}
# ./chords --stream with no Daisy: a laptop session streams unless the page asks otherwise
STREAM_FIRST = {"status": NO_BOARD["status"] | {"stream": STREAM | {"default": True}}}
# The streaming model's file and the streaming program's folder are not on this laptop
NO_STREAM = {"status": STATUS | {"stream": STREAM | {"model_mb": None, "laptop": False, "board": False}}}
# The Daisy runs the streaming program all the same: the app cannot say how large its model is
NO_FILE = {"status": STREAMING["status"] | {"board": STREAMING["status"]["board"] | {"model_mb": None}, "stream": NO_STREAM["status"]["stream"]}}
# An app that was started with older server code: it says nothing of streaming or of the decoder's two settings, and names one model
OLD_APP = {"status": {key: value for key, value in STATUS.items() if key != "stream"} | {"board": {"connected": True, "busy": False, "why": "", "streaming": False}},
           "live": {"running": False, "rows": [], "tail": [], "now": ""}}
SENDING = {"running": True, "name": MODELS[1]["name"], "stage": "Asking the Daisy Pod what it holds"}
SENT = {"model": MODELS[1]["name"], "model_mb": MODELS[1]["mb"]}  # and once it is there
PUTTING = {"running": True, "name": "the streaming program", "stage": "Sending the streaming model"}
# A program that was asked for, and how the app says it ended
def put(**ended): return {"program": {"started": True}, "deploy": {"running": False} | ended}

# name: (the answers that differ, the keys to press). Tools is one press to the left of Live.
STATES = {
    "stopped": ({}, ""),
    "starting": ({"live/start": None}, "Space"),
    "stopping": ({"live": session(), "live/stop": None}, "Space"),  # Stopped at once, while the app still finishes the session
    "restarting": ({"live": session(), "live/stop": None}, "Space Space"),  # a start asked for before that session has ended
    "listening_elsewhere": ({"live": session()}, "ArrowRight"),  # the lamp in the top bar, on another screen
    "no_board": (NO_BOARD, ""),
    "no_board_daisy": (NO_BOARD, "ArrowDown Enter"),  # the Daisy Pod chosen to run the model, and none plugged in
    "no_answer": (NO_ANSWER, ""),  # one is plugged in and cannot be used: the reason is longer than the bottom line has room for
    "waiting": ({"live": session("", rows=[], tail=[], heard=0.0, windows=0)}, ""),
    "live": ({"live": session()}, ""),
    "live_slash": ({"live": session("Bb:maj/3")}, ""),
    "live_long": ({"live": session("Ab:min7(b9,#11,b13)/b7")}, ""),
    "no_chord": ({"live": session("N")}, ""),
    "silence": ({"live": session("N", level=0.0, note="quiet")}, ""),
    "window_daisy": ({}, "ArrowDown ArrowDown ArrowDown"),  # the Daisy Pod's Window has no streaming choice: its help says where streaming is
    "runs_on": ({}, "ArrowDown"),  # the device the model runs on, and under it the sound that device hears
    "source_daisy": ({}, "ArrowDown ArrowDown"),  # its help says how the laptop's sound gets to the Daisy Pod: by a cable
    "source_fixed": ({}, "ArrowDown ArrowDown Enter"),  # the Daisy Pod hears its own line input: there is nothing to choose
    "choices": (NO_BOARD, "ArrowDown ArrowDown Enter"),  # the laptop's sound inputs
    "locked": ({"live": session()}, "ArrowDown Enter"),  # a setting asked to change while listening
    "help": ({}, "F1"),
    "recordings": ({}, "ArrowRight"),
    "recordings_none": ({"recordings": []}, "ArrowRight"),
    "recordings_many": ({"recordings": MANY}, "ArrowRight" + " ArrowDown" * 25),
    "chart": ({}, "ArrowRight Enter"),
    "chart_page_2": ({}, "ArrowRight Enter PageDown"),
    "playing": ({}, "ArrowRight Enter Enter"),
    "remove": ({}, "ArrowRight Enter ArrowDown ArrowDown Enter"),
    "system": ({}, "ArrowRight ArrowRight"),
    "system_session": ({"live": session()}, "ArrowRight ArrowRight"),
    "tools": ({}, "ArrowLeft"),
    "models": ({}, "ArrowLeft Enter ArrowDown ArrowDown"),
    "sending": ({"models": {"models": MODELS, "deploy": SENDING}, "deploy": SENDING}, "ArrowLeft Enter"),
    # A model has been sent: the app and the Daisy Pod have it now. The app's words name it by its folder, and the
    # box names it as the list does
    "model_done": ({"status": (STATUS, STATUS | SENT | {"board": BOARD | SENT}), "model": {"started": True},
                    "deploy": {"running": False, "name": SENT["model"], "result": f"The Daisy Pod holds {SENT['model']}. Sending and checking took 2.3 minutes. "
                               "The Daisy Pod's own check, chords against PyTorch with the same rounded weights: same on 85 of 85 frames. Against the original model: 85 of 85."}},
                   "ArrowLeft Enter ArrowDown ArrowDown Enter Enter"),
    "pages": ({}, "ArrowLeft ArrowDown ArrowDown Enter"),
    "found": ({}, "ArrowLeft ArrowDown ArrowDown ArrowDown Enter"),  # what Reconnect says
    "confirm": ({}, "ArrowLeft ArrowDown ArrowDown ArrowDown ArrowDown Enter"),
    "error": ({}, "ArrowLeft" + " ArrowDown" * 6 + " Enter"),
    # The Daisy runs the streaming program: steps in place of windows
    "streaming_stopped": (STREAMING, ""),
    "streaming": (STREAMING | {"live": stream()}, ""),
    "streaming_lost": (STREAMING | {"live": stream(note="The Daisy Pod lost sound: it fell behind.")}, ""),
    "streaming_laptop": (STREAMING, "ArrowDown Enter"),  # the laptop chosen to run the model: it has a window
    "streaming_recordings": (STREAMING | {"recordings": []}, "ArrowRight"),  # the help says where a dropped file is worked out
    "streaming_system": (STREAMING | {"live": stream()}, "ArrowRight ArrowRight"),
    "streaming_measured": (STREAMING | {"live": stream(running=False, tail=[], work=0.009385)}, "ArrowRight ArrowRight"),  # stopped: the Daisy has said what a step took
    "streaming_tools": (STREAMING, "ArrowLeft"),
    "streaming_found": (STREAMING, "ArrowLeft ArrowDown ArrowDown ArrowDown Enter"),  # what Reconnect says
    "streaming_models": (STREAMING, "ArrowLeft Enter" + " ArrowDown" * 4),  # a model chosen now puts the main program back. The item with the longest help
    "streaming_model_confirm": (STREAMING, "ArrowLeft Enter ArrowDown ArrowDown Enter"),
    "streaming_no_file": (NO_FILE, "ArrowRight ArrowRight"),
    # This laptop streams: the same steps, by the streaming model, with no Daisy Pod in it. Streaming is one more
    # choice of the Window field
    "window_choices": (NO_BOARD, "ArrowDown ArrowDown ArrowDown Enter ArrowDown"),
    "laptop_streaming_stopped": (STREAM_FIRST, "ArrowDown ArrowDown ArrowDown"),
    "laptop_streaming": (NO_BOARD | {"live": laptop_stream()}, ""),
    "laptop_streaming_system": (NO_BOARD | {"live": laptop_stream()}, "ArrowRight ArrowRight"),
    "laptop_streamed": (NO_BOARD | {"live": laptop_stream(running=False, tail=[])}, ""),  # it has ended, and a window is chosen: the bottom line names the app's model again
    "two_models": ({"live": laptop_stream()}, "ArrowRight ArrowRight"),  # the laptop streams while a Daisy Pod with the main program is connected
    "chart_streamed": ({"recording": STREAMED}, "ArrowRight ArrowDown Enter"),
    "chart_differs": ({"recording": RECORDING | {"board": RECORDING["board"] | {"intact": False}}}, "ArrowRight Enter"),  # the Daisy Pod's spectrogram was not the laptop's
    "chart_laptop_only": ({"recording": RECORDING | {"board": {"used": False, "why": "no board is plugged in"}, "reference": None}}, "ArrowRight ArrowDown ArrowDown Enter"),  # a file worked out with no Daisy Pod
    # The Daisy Pod's two programs, on the Tools screen
    "programs": ({}, "ArrowLeft ArrowDown Enter"),
    "streaming_programs": (STREAMING, "ArrowLeft ArrowDown Enter"),
    "no_board_programs": (NO_BOARD, "ArrowLeft ArrowDown Enter ArrowDown"),
    "program_confirm": ({}, "ArrowLeft ArrowDown Enter ArrowDown Enter"),
    "program_sending": ({"models": {"models": MODELS, "deploy": PUTTING}, "deploy": PUTTING}, "ArrowLeft ArrowDown Enter ArrowDown"),
    "program_done": ({"status": (STATUS, STREAMING["status"])} | put(result="The Daisy Pod runs the streaming program, with stream_0.17_8bit. Flashing and sending took 1.2 minutes."),
                     "ArrowLeft ArrowDown Enter ArrowDown Enter Enter"),
    "program_failed": (NO_BOARD | put(failed="The streaming program was not put on the Daisy Pod: no board is plugged in."), "ArrowLeft ArrowDown Enter ArrowDown Enter Enter"),
    "program_refused": ({"live": session(), "program": {"error": "Stop listening first."}}, "ArrowLeft ArrowDown Enter ArrowDown Enter Enter"),
    "tools_no_stream": (NO_STREAM, "ArrowLeft"),
    "old_app": (OLD_APP, "ArrowLeft"),
    # The decoder's two settings, the last two items of Tools: one press up from its first
    "decoder": (NO_BOARD, "ArrowLeft ArrowUp ArrowUp"),
    "decoder_turned": (NO_BOARD | {"live": laptop(turned=(2, -3))}, "ArrowLeft ArrowUp"),  # moved while the laptop listens
    "decoder_values": (NO_BOARD | {"live": laptop(turned=(2, -3))}, "ArrowLeft ArrowUp ArrowUp Enter"),
    "decoder_daisy": ({}, "ArrowLeft ArrowUp ArrowUp"),  # the Daisy Pod names the chords: the help says where its own knobs are. The longest help
    "decoder_refused": ({}, "ArrowLeft ArrowUp Enter"),  # and a try to move one says it in a box
    "decoder_pod": ({"live": session(pod={"change": 2, "seventh": -3})}, "ArrowLeft ArrowUp ArrowUp"),  # while it listens the sliders show where its knobs stand
    "decoder_no_screen": ({"live": session(pod={"why": "no screen"})}, "ArrowLeft ArrowUp Enter"),  # a Daisy Pod that does not read its knobs says why
    "decoder_older_program": ({"live": session(pod={"why": "older program"})}, "ArrowLeft ArrowUp Enter"),
    "decoder_older_app": ({"live": {key: value for key, value in session().items() if key != "pod"}}, "ArrowLeft ArrowUp Enter"),  # an app started before it read them
    "decoder_streaming": (STREAM_FIRST, "ArrowLeft ArrowUp"),
    "decoder_old_app": (OLD_APP, "ArrowLeft ArrowUp Enter"),
    "chart_turned": ({"recording": TURNED}, "ArrowRight ArrowDown Enter"),  # a kept session says where they stood
    "chart_moved": ({"recording": TURNED | {"knobs": [[0, 0], [2, -3]]}}, "ArrowRight ArrowDown Enter"),
    "live_turned": (NO_BOARD | {"live": laptop(turned=(2, -3))}, ""),  # Live says where they stand
    "live_laptop": (NO_BOARD | {"live": laptop()}, ""),  # also while both are in the middle
    "live_pod": ({"live": session(pod={"change": 2, "seventh": -3})}, ""),  # the Daisy Pod names the chords: its own two knobs
    "live_pod_unread": ({"live": session(pod={"why": "no screen"})}, ""),  # it does not read them: Live says nothing of them
    # Q closes the side pane
    "full": ({"live": session()}, "q"),
    "full_long": ({"live": session("Ab:min7(b9,#11,b13)/b7")}, "q"),
    "full_stopped": ({}, "q"),
    "full_chart": ({}, "q ArrowRight Enter"),
    "full_system": ({"live": session()}, "q ArrowRight ArrowRight"),
    "full_no_board": (NO_BOARD, "q"),
    "full_silence": ({"live": session("N", level=0.0, note="quiet")}, "q"),
    "full_streaming": (STREAMING | {"live": stream()}, "q"),
    "full_streaming_system": (STREAMING | {"live": stream()}, "q ArrowRight ArrowRight"),
    "full_live_turned": (NO_BOARD | {"live": laptop(turned=(5, 5))}, "q"),
    "full_decoder": (NO_BOARD, "q ArrowLeft ArrowUp"),
}

# The mouse page's states: (the answers that differ, what to click once the page is up), and its looks, which
# themes.js lists.
MOUSE = {
    "stopped": ({}, []),
    "live": ({"live": session()}, []),
    "no_board": (NO_BOARD, []),
    "streaming": (STREAMING | {"live": stream()}, []),
    "laptop_streaming": (NO_BOARD | {"live": laptop_stream()}, []),
    "recording": ({}, ['.tabs [data-view="recording"]', "#list li"]),
}
LOOKS = ["paper", "led", "vfd", "lcd", "crt", "rack"]


# Answers one request of the page: a file of page/, or what the app would say under /api/. A request the app
# has not answered yet is held.
def answer(route, answers, held, asked):
    path = urllib.parse.urlparse(route.request.url).path
    if path.startswith("/api/"):
        said = answers.get(path[5:], {})
        if isinstance(said, tuple):
            asked[path] = asked.get(path, 0) + 1
            said = said[min(asked[path], len(said)) - 1]
        return held.append(route) if said is None else route.fulfill(content_type="application/json", body=json.dumps(said))
    if path == "/audio": return route.fulfill(content_type="audio/wav", body=silence(RECORDING["seconds"]))
    file = PAGE / ("index.html" if path == "/" else Path(path).name)
    if not file.is_file(): return route.fulfill(status=404)  # Chrome asks for an icon the page does not have
    route.fulfill(content_type=KINDS[file.suffix], body=file.read_bytes())


# Opens the page in one state, presses its keys and saves the picture.
def picture(browser, name, size, scale, out):
    changed, keys = STATES[name]
    width, height = (int(number) for number in size.split("x"))
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale)
    page.on("pageerror", lambda error: print(f"{name}: the page stopped on an error: {error}"))
    held, asked = [], {}  # the requests the app has not answered, and how often each row of answers was asked for
    page.route("**/*", lambda route: answer(route, ANSWERS | changed, held, asked))
    page.goto(HOME)
    page.wait_for_selector(".pane > *")  # the first screen is drawn once the feed has its first answers
    for key in keys.split():
        page.keyboard.press(key)
        page.wait_for_timeout(200)
    page.wait_for_timeout(500)  # a box that follows an answer from the app
    page.screenshot(path=out / f"{name}_{size}.png")
    for route in held: route.abort()
    page.close()


# Opens the mouse page in one look and one state, clicks what the state names and saves the picture, as long
# as the page is.
def mouse_picture(browser, look, name, size, scale, out):
    changed, clicks = MOUSE[name]
    width, height = (int(number) for number in size.split("x"))
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale)
    page.on("pageerror", lambda error: print(f"{look} {name}: the page stopped on an error: {error}"))
    page.add_init_script(f"localStorage.setItem('tinychord-theme', '{look}')")  # where themes.js keeps the look
    page.route("**/*", lambda route: answer(route, ANSWERS | changed, [], {}))
    page.goto(HOME + "classic.html")
    page.wait_for_selector("#live-keys svg")
    for click in clicks:
        page.click(click)
        page.wait_for_timeout(200)
    page.wait_for_timeout(700)  # the first look at the live session, and a recording's lanes
    page.screenshot(path=out / f"mouse_{look}_{name}_{size}.png", full_page=True)
    page.close()


def main():
    parser = argparse.ArgumentParser(description="Pictures of the text screen's states, with a stand-in for the app.")
    parser.add_argument("states", nargs="*", help="default: all of them")
    parser.add_argument("--out", type=Path, default=Path("/tmp/tinychord_look"))
    parser.add_argument("--size", action="append", help="WxH, default 1440x900")
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--mouse", action="store_true", help="the mouse page, in place of the text screen")
    parser.add_argument("--look", action="append", choices=LOOKS, help="with --mouse: default all six")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    states = MOUSE if args.mouse else STATES
    if args.list: return print("\n".join(states))
    args.out.mkdir(parents=True, exist_ok=True)
    names, sizes, looks = args.states or list(states), args.size or ["1440x900"], args.look or LOOKS
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for size in sizes:
            for name in names:
                if not args.mouse: picture(browser, name, size, args.scale, args.out)
                else:
                    for look in looks: mouse_picture(browser, look, name, size, args.scale, args.out)
        browser.close()
    print(f"{len(names) * len(sizes) * (len(looks) if args.mouse else 1)} pictures in {args.out}")


if __name__ == "__main__": main()
