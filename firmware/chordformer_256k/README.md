# firmware/chordformer_256k

The 256 KB program, a second program for the same board. It computes in 254 KB of on-chip memory, and runs clips of up to 5 seconds. Its model, the model of TinyChord-256KB-5s (0.23 MB), is smaller than the main program's, and less accurate. The model is read from flash where it sits. Nothing is kept in SDRAM: the sound goes into the spectrogram as it arrives. All of it, stack included, is 260,504 of 262,144 bytes (measured on the board).

## How it fits

| Where the memory went in the main program | What this one does |
|---|---|
| The spectrogram, stored for the whole clip | The front end writes straight into the network's stream |
| Scratch memory for a model with nothing removed: four arrays of 256 numbers for each frame, and buffers on the stack | One *arena* of 33 KB (a block that every stage takes a part of and gives back, `Take` in `tiny_ram.h`) |
| Attention over the whole clip at once | 16 frames read at a time |
| Scores for the whole clip | Each frame's scores go straight into the decoder |
| Two bytes for each entry of the decoder's table | 9 bits each |
| The clip's sound, kept whole (215 KB for 5 s) | Each sample goes into the front end as it arrives, through the codec's 8 KB ring or in pieces the laptop sends when asked |

The network and the decoder compute the same numbers as the main program's. `tools/laptop/tiny_check.cpp` compares the two on a laptop. It does not cover the front end that writes into the stream: `tools/board/board_check.py` compares that one's numbers with the laptop's, from this program running on the board, with `--features board_read` or `board_kept`.

## What it does

```
start:
    clock to 480 MHz, find data.bin in flash, use the model in place
    stop if the model stores its floats in 16 bits, or reads more often than every 4th frame

repeat forever:
    "audio"  -> a clip as sound, up to 5 seconds, which it asks for a piece at a time: it prints
                "need N samples" and the laptop sends N (tools/board/board_check.py does this)
    "record" -> record from the audio input, each sample into the front end as it arrives
    then: the front end has filled the stream -> network with the arena -> decoder, one frame at a time -> print the chords
    "heard"  -> answers "heard 0 samples": it keeps no sound
    "memory" -> as in the main program, without the model's checksum
    "stop", "bench" -> a line that says this program does not have them
    "flash"  -> restart in flashing mode, as in the main program
```

The size of the arena is not checked at the start. A model that needs more scratch than the arena has starts, and then every clip prints "clip refused". A clip also has to ask for 16-bit attention, one run of the network (no further shifts) and no tuning. The longest clip needs a *pool* (how many frames read share one attention key) of at least 4.

It does not take clips as a spectrogram, has no live mode, no layer timing, and no built-in check against PyTorch. A clip sent as a spectrogram and a request for live chords are dropped without a line.

## The Makefile

As in [`chordformer/`](../chordformer/), with these differences. `LIVE_QUIET` is absent, and so is `-DTABLES_ALL_IN_RAM`: four of the front end's tables stay in flash, because this program has no on-chip memory left for them. The record of the last model sent is the main program's, `firmware/chordformer/build/data.flashed`, since both programs read the model from the same place in flash.

| Setting | What it does |
|---|---|
| `DATA` | The default is the model of TinyChord-256KB-5s, which is TinyChord-0.17MB with its floats stored in 32 bits: `models/distilled_prune_93.75_conv75_heads75_rank24_mrank24_every4_3bit_cut9_packed/data.bin` |
| `SMALL_RAM_SECONDS = 5` | The longest clip |
| `-DFRONTEND_STREAM` | The front end writes into the network's stream |
| `TINY_ARENA_FLOATS = 8448` | The size of the arena: 33 KB, enough for the default model. `tiny_check` prints what a model needs |
