# firmware/stream_live

The streaming program, a third program for the same board, in one file: `stream_live.cpp`. The main program names the chords of a window of 5 seconds, again and again. This one has no window. Every 92.9 ms, one frame read goes through the network once, and the chord shown is updated. A chord is final when it is shown: nothing is taken back.

It runs the streaming model, TinyChord-0.38MB-stream (`models/stream_0.17_8bit`): the network of TinyChord-0.17MB with 8-bit weights, trained to hear only the past.

## What is different from the main program

| Stage | Main program | Streaming program |
|---|---|---|
| Front end (`common/live_frontend.h`) | A whole clip, then decibels below the clip's loudest value | One sample at a time. A step takes each octave's latest complete frame: the top octaves' are 46 ms old, the lowest octave's 1.8 s, because low notes need long windows. Decibels are below the loudest value of the last 5 s |
| Network (`common/stream_net.h`) | Attention compares every frame read of the clip with every other | Attention compares the new frame with itself and the 53 before it (5 s), kept in a ring. The filters read the frame and the 8 before it |
| Decoder (`LiveDecoder` in `common/live_frontend.h`) | The best sequence of chords over the clip, read backwards from its end | The same search going forward only. The chord shown is the one whose path is best so far |

The arithmetic is the same code as every other model's (`common/chordformer.h`). Only the model's file is not kept in flash: it comes over USB into SDRAM, so a board that was reset or unplugged has none until the laptop sends it again. The app does that by itself.

## What it does

```
start:
    set the clock to 480 MHz, print "stream live: send a streaming model ..."

repeat forever:
    wait for a message from the laptop
    "data"   -> a streaming model's data.bin. Check its bytes, load it, run its test clip one frame
                at a time and print the fingerprint of the scores
    "audio"  -> sound sent by the laptop, up to 5 minutes: run it through the chain as if it were heard.
                A line for each change of chord, then the fingerprint of every step's scores and the
                time a step took, all told and by part
    "live"   -> listen to the audio input until "stop". A line for each change of chord, the chord on
                the Pod's two lights, and once a second: the time heard, the steps, the loudest sample,
                and how many samples wait or were lost
    "stop"   -> end "live", and print the time of each part
    anything else -> "clip refused: ..."
    print "clip done"

at any moment:
    "flash"  -> restart in flashing mode (remote_flash.h)
```

It does not take clips, has no screen, does not read the knobs, and does not start by itself: it needs the laptop for its model.

## Put it on the board, and take it off again

In the app: Tools, "Choose the Daisy Pod's Program". Choosing the streaming program flashes it and sends its model. Live then shows the board's chords as they change. By hand:

```
tools/flash.sh stream_live 8
```

and the app, or `tools/board/stream_check.py`, sends the model. To go back to the main program, choose a model on Tools, or:

```
DATA=$PWD/models/distilled_every4/data.bin tools/flash.sh chordformer 30
```

The laptop can stream with no board at all: `./chords --stream` runs the same chain on the laptop (`tools/laptop/stream_laptop.cpp`).

## How it was checked and measured

`tools/board/stream_check.py song.wav` sends a file's sound to the board and runs the same samples through the same code on the laptop. Both print a line for each change of chord and one fingerprint of every step's scores, and the tool says whether they are the same. On four minutes of a held-out jazz chart the board and the laptop gave the same fingerprint over 2,580 steps and the same 71 chord lines, character for character.

Measured on the Daisy Pod, for sound the laptop sent: 0.146 s for a second of sound, of which the front end takes 0.048, the network 0.098 and the decoder 0.001. A step is 13.6 ms of work every 92.9 ms. Live from its own input, the program keeps the chip busy 21% of the time.

The network costs more for each second of sound here than in clips (0.098 s against 0.035 s for TinyChord-0.17MB in 80-second clips). In a clip, each weight is read once for four frames. A stream has one new frame a step, so every matrix runs for that frame alone.

Accuracy, on a laptop with this program's code, each answer scored for its own 93 ms with no second look: root and major/minor 65.7 on the held-out charts and 61.3 on the held-out guitar, where the same network in 80-second clips scores 79.0 and 73.9. On JSIR it scores 27.1, and 18.5 on seventh chords, against 40.7 and 28.0. Most of the gap is lateness: with its answers placed 0.4 s earlier it scores 78.0 and 68.7 on the held-out sets. [`docs/results.pdf`](../../docs/results.pdf) has the table.

## Limits

A live session lasts up to 30 minutes (19,380 frames read: the front end keeps every frame it has read). Sent sound can be 5 minutes long. A model file can be 4 MB. Attention keeps 54 past frames, and the memory set aside for them fits the streaming model's network.

## The Makefile

As in [`chordformer/`](../chordformer/), with these differences. There is no `DATA` and no `program-data`: nothing but the program is written to the flash.

| Setting | What it does |
|---|---|
| `STREAM_KEYS = 54` | How many frames attention keeps: the new one and the 53 before it, 5 s. The model was trained with this number |
| `SWITCH_COST = 15.0f` | What the decoder charges for a change of chord. At 15 the chord shown changes about as often as with the main program's 5-second windows |
