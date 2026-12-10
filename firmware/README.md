# firmware

The code that runs on the Daisy Pod. It is C++. Most of it is also compiled for a laptop (see [`tools/laptop/`](../tools/laptop/)), which is how we measure accuracy without the board.

| Folder | What it is |
|---|---|
| [`common/`](common/) | The chord recognizer: front end, network, decoder. All of that compiles for the board and for a laptop. In `int8_linear.h`, `#ifdef __arm__` picks the chip's own multiply instructions on the board and plain C++ on a laptop. Four files, `clip_inbox.h`, `data_inbox.h`, `remote_flash.h` and `screen_i2c.h`, need libDaisy (the Daisy boards' own library) and compile only for the board. `chord_screen.h` uses libDaisy's fonts |
| [`chordformer/`](chordformer/) | The main program. It uses SDRAM |
| [`chordformer_256k/`](chordformer_256k/) | The 256 KB program. It computes in 254 KB of on-chip memory and uses no SDRAM |
| [`stream_live/`](stream_live/) | The streaming program. It has no clip: a chord for every 93 ms of sound, from a model trained to hear only the past |

## What happens to a clip of sound

```
sound from the audio input (48,000 samples a second, resampled to 22,050),
or from the laptop over USB (16-bit, 22,050 samples a second)
  frontend.h     sound       -> spectrogram, 288 pitch bins for each frame, 43 frames a second
  chordformer.h  spectrogram -> 100 scores for each frame read
  decoder.h      scores      -> one of 301 chords for each frame read
the chords are printed over USB as: chord <start> <end> <name>
live, the chord sounding now also goes onto the Pod's two lights and its screen, if it has one
```

The streaming program goes through the same three stages one sample at a time, with `live_frontend.h` and `stream_net.h` on top of the three files above ([`stream_live/`](stream_live/)).

## What you need to build and flash

A Daisy Pod, the Arm compiler (`arm-none-eabi-gcc`), `dfu-util`, and libDaisy, built. [`docs/setup.md`](../docs/setup.md#to-flash-the-board) says where to get each, which versions we used, and the steps. The flashing tools have only been run on a Mac: `tools/flash.sh` looks for the board's serial port under `/dev/cu.usbmodem*`. No board is needed for the app, which runs this code built for the laptop.

A *frame* is one column of the spectrogram, every 23 ms. Every TinyChord model reads every 4th frame; ChordFormer as released reads every frame.

## Reading C++ if you do not write it

- A `.h` file holds code that other files include with `#include "file.h"`. That pastes it in. A `.cpp` file is a program or a part of one; `main` is where a program starts.
- `#ifdef NAME` keeps the lines that follow, up to `#else` or `#endif`, only if `NAME` is defined. The compiler defines `__arm__` when it builds for the board's chip.
- `inline` before a function says it may be defined in several files. Almost everything in `common/` is inline, so several programs can include it.
- A `struct` is a group of named values. `frontend` is a `Frontend` struct: the buffers and counters of the front end.
- `const size_t kMaxFrames = 3456;` is a constant. Names that start with `k` are constants. `size_t` is a whole number that counts things.
- `float *x` is an *address* (also called a pointer): the place in memory where a list of 32-bit decimals starts. Handing over an address is quick, because the list is not copied. `int8_t` is an 8-bit whole number.
- `volatile` marks a value that an interrupt changes. An interrupt is a function the hardware calls by itself, for example when 48 new audio samples arrive. It stops the main program, runs, and lets it continue.
- `DSY_SDRAM_BSS` puts an array in SDRAM, because on-chip memory is small.
- `static_assert(x)` stops the build if `x` is false.

## What a Makefile is

A Makefile is a list of commands for building a program. Typing `make` in a folder with one runs them. Each program here has its own Makefile, in three parts:

1. Our settings: the source file, where the program runs from, which model to send, and the compiler settings (`C_DEFS`): five lines of them in `chordformer`, six in `chordformer_256k`, three in `stream_live`.
2. libDaisy's own Makefile, included in the middle. It does most of the work.
3. `program-data`, our rule that sends a model to the board. The streaming program has none: its model goes over USB once it runs.

The README of each program explains its settings. The Daisy *bootloader*, a small program that starts first on the board, receives new programs and models over USB.

`tools/flash.sh` does the whole job: build, send the model if it is another file than the last one sent, send the program, and show what the board prints.
