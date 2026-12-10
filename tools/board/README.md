# tools/board

Programs that talk to the board. All but `dfu_send.py` use its USB serial port, with the board plugged in and running `firmware/chordformer` (the 256 KB program takes fewer messages; `stream_check.py` is for the streaming program). `dfu_send.py` writes to the flash through the board's *bootloader* (the small program that starts first and can receive new programs), over USB DFU, a standard way to send firmware to a device.

Only one program can use the serial port at a time. The app and the terminal tools behind `./chords` check whether another program has it open, and leave the board to it. The tools in this folder do not check, so close the app first: two programs reading the port take lines from each other.

| File | What it does |
|---|---|
| `board_check.py` | Runs the same clips on the board and on the laptop and compares them. `tools/score/frontier.py` takes the board times from its results |
| `cable_check.py` | Plays clips from the laptop's headphone jack into the Pod, and compares what the board heard |
| `listen.py` | Asks the board to record, and prints its chords |
| `stream_check.py` | For a board that runs `firmware/stream_live`: sends a sound file's first minutes, runs the same samples on the laptop (`tools/laptop/stream_laptop.cpp`), and says whether every chord line and the fingerprint of the scores are the same |
| `layer_bench.py`, `layer_bench.cpp` | Times one layer of each of seven kinds on the board, with its weights in four memories, and checks the result against the laptop |
| `dfu_send.py` | Writes a file to the board's flash chip. `tools/flash.sh` and the Makefiles use it |

## How a tool talks to the board

It writes a message to the serial port: a name that starts with `tinychord:`, a few 4-byte numbers, and then data. The board prints lines, and `clip done` at the end (`tinychord:flash` makes it restart and prints nothing).

| Message | Followed by |
|---|---|
| `tinychord:audio` | frame count, pool and flags, then 16-bit sound |
| `tinychord:clip` | frame count, pool and flags, then 288 floats a frame |
| `tinychord:record`, `tinychord:live` | frame count, pool and flags |
| `tinychord:memory`, `tinychord:heard`, `tinychord:bench`, `tinychord:stop` | nothing |
| `tinychord:data` | byte count and Adler-32 checksum, then a model file. The streaming program only |
| `tinychord:flash` | nothing. Restarts the board in flashing mode |

The *pool* is how many frames read share one attention *key* (what each frame read is compared with). The board uses 4. The flags are added to the same 4-byte number as the pool, and ask for:

- 16-bit attention
- a number of shifts: runs of the network on the spectrogram slid by semitones, averaged
- following the clip's tuning
- computing only the frames the model reads
- computing every frame and keeping only those

## `board_check.py`, step by step

```
for each of a few recordings of the dataset (or every clip of every recording with --whole):
    make the recording's spectrogram with librosa, and cut the clip from its middle
    with --features board...: cut the clip's 16-bit sound, and make its spectrogram with audio_features.cpp
    laptop: run the network and decoder on it (run_clips.cpp)
    board:  send the spectrogram as floats, or with --features board... the sound
            wait for "clip done", read the chords, times and fingerprints
    compare the eight fingerprints and the chord on every frame (nine for sound)
    score both with the thesis repository's scorer
    write the row to eval/results/DATASET/board_check_SETTING.csv
print: same chord on X of Y frames
```

A *fingerprint* is a 32-bit number worked out from a block of bytes. If the board's and the laptop's agree, they almost surely hold the same bytes.

`--whole` can be stopped and started again. A clip that the board refuses, because it does not fit, stops the whole run and prints the reason.

## `dfu_send.py`

The board's flash chip is slow to erase, so `dfu-util` gives up. This sends a sector at a time (64 KB), waits up to a minute for each answer, and tries a failed sector three times in all. **Do not interrupt it:** a cut model leaves the board without one. Sending the model again fixes it.
