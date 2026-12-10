# firmware/chordformer

The main program for the Daisy Pod, in one file: `chordformer.cpp`. It uses SDRAM, where the model and most buffers of a clip live. Attention's scratch memory (`fast`) and the front end's own buffers stay in on-chip memory, which is faster.

## What it does

```
start:
    set the clock to 480 MHz, look for a screen
    with a computer on the USB socket: wait up to 5 s for a program on the laptop to open the USB port
    find data.bin in flash, copy the model to SDRAM, load the chord table
    check itself: run the stored test clip and compare the scores and chords with PyTorch's
    print "ready for clips ..."
    with no program on the laptop, or no computer: start "live" by itself (see below)

repeat forever:
    wait for a message from the laptop (see clip_inbox.h)
    "clip"   -> a clip as a spectrogram: run the network, decode, print
    "audio"  -> a clip as sound:         run the front end, then the same
    "record" -> record from the audio input, then the same
    "live"   -> listen without stopping, and print the chords of the last few seconds, again and again.
                The chord sounding now goes onto the two lights and the screen
    "stop"   -> end "live"
    "heard"  -> send back the sound of the last clip
    "memory" -> print the model's checksum, and how far each buffer and the stack were used
    "bench"  -> time one layer of each of seven kinds with its weights in four memories (low-rank ones are skipped)
    print "clip done" (during "live", after every window)

at any moment, also while a clip runs:
    "flash"  -> restart in flashing mode (remote_flash.h). No "clip done"
```

Running a clip prints the time each stage took, the *fingerprints* and the chords. A fingerprint is a 32-bit number worked out from a block of bytes; the laptop compares its own with the board's to check that both got the same numbers. There are eight for a clip sent as a spectrogram, and nine for a clip of sound (the sound itself is the ninth).

## The screen

A Pod can have a 0.96 inch OLED screen wired to it: 128 by 64 pixels, an SSD1306 controller, I2C.

| Screen | Daisy Pod |
|---|---|
| SCL | D11 |
| SDA | D12 |
| VCC | 3V3 digital |
| GND | GND |

The program looks for the screen once, at the start, and prints `screen found ...` or `no screen found`. A Pod with no screen runs the same without it.

| When | The screen says |
|---|---|
| At power on | Starting |
| With a computer on the USB socket, until a program on the laptop opens the USB port | Waiting, for the laptop |
| While the model is copied and checked | Checking, the model |
| Between clips | Ready |
| While a clip is worked on | Working, and the clip's length. Recording while the board records it |
| Live | Listening, then the chord at the end of each window in large letters, with the window's length under it (or the knobs' positions, see below). No chord when the model names none or the input is quiet |
| The program cannot go on | Stopped, see the laptop |

The top line names the model as the main README does, `TinyChord-6.4MB`, from the size of its weights. Two exceptions: ChordFormer as released is written `ChordFormer`, and the model of TinyChord-256KB-5s would be written `TinyChord-0.23MB`. A chord is written as the app writes it: the model's `C:maj` is C, `F:min7` is Fm7, `B:hdim7` is Bm7b5 and `C:maj/3` is C/E. All 301 chords come out as the app's page writes them, with # and b for the sharp and the flat.

`common/chord_screen.h` holds the words and draws the picture, and `common/screen_i2c.h` sends it. Only the pages of the picture that changed are sent: a new chord changes 4 of the 8. The screen is drawn before or after the stages that print how long they ran, never inside one. For every clip the program prints `screen <chord> <name>` next to the `lights` line, and `tools/laptop/chord_screen.cpp` prints the same lines and draws the same pictures on a laptop.

This was tried on a Daisy Pod with the screen wired as above, with an instrument played into the line input.

### Without a laptop

A computer sets the USB port up within a second of the program's start, and the program then waits 5 seconds for a program on the laptop to open the port. If one does, the board serves it as above, and every line it prints waits until the laptop has taken it. If none does, or no computer has set the port up after 3 seconds (the Pod is on a charger or a battery), the program goes on by itself: it prints nothing, and after its check it starts live chords with the app's settings for a Daisy Pod: windows of 5 s, one attention key for every 4 frames read, attention on 16-bit whole numbers, and a front end that computes only the frames the model reads. The chord goes onto the two lights and the screen as in any live session.

A program on the laptop that opens the port ends that: the board finishes the window it is working out and serves the laptop. On the Daisy Pod with TinyChord-0.39MB that took 0.07 to 0.26 s. It knows the port is open because the computer raises the port's DTR line then. When the program closes the port and none has opened it for 5 seconds, the board names chords by itself again. The laptop tools send "stop" when they open the port and wait for its answer, so they find the board ready (`open_board` in `tools/board/board_check.py`).

### The two knobs

While the board names live chords, by itself or when the laptop asks, on a Pod with the screen, its two knobs change how the decoder turns the network's scores into chords. The network is not changed, and neither knob costs time.

| Knob | Turned up | Turned down |
|---|---|---|
| 1, change | A new chord takes over sooner: the change penalty falls from 30 to 0 | A chord is held longer: the penalty rises to 240 |
| 2, seventh | A seventh is named more readily: the seventh bonus rises to 5 | Triads win: the bonus falls to -5, where almost no seventh is named |

Each knob has 11 positions, -5 to +5 (`common/chord_knobs.h` lists the values). With both in the middle the decoder runs as it does for every clip, and the screen's bottom line shows the window's length. With either off the middle, the bottom line shows both positions: `change +2  7th -1`. For every window the board prints `knobs change +2 seventh -1`, which is how the app shows their positions. The knobs are read only in live chords, and stopped again after: clips the laptop sends are decoded with the fixed values. A Pod with no screen does not read them, because a board with no Pod has nothing on those two pins and would read noise. It prints `knobs not read: no screen found` instead.

What the knobs do to the chord on the screen, measured on a laptop with the board's code and TinyChord-0.39MB on the held-out sets (20 rendered jazz charts, 60 GuitarSet takes). Each 5 s window is decoded by itself, one window every 0.46 s, and the chord at its end is scored for as long as it would be shown. The differences are means over the recordings, with their standard errors.

| Knob | Position | Jazz charts | GuitarSet |
|---|---|---|---|
| 1, change | +5 | root and major or minor 57.9 to 59.2 (+1.3 ± 1.0), 41 to 51 changes a minute | 48.4 to 50.7 (+2.4 ± 0.4), 32 to 38 changes a minute |
| 1, change | -5 | 57.9 to 47.2 (-10.8 ± 1.2) | 48.4 to 38.8 (-9.5 ± 0.6) |
| 2, seventh | +3 | seventh chords 46.8 to 53.9 (+7.1 ± 1.7), the exact chord 46.8 to 49.3 | the exact chord 31.5 to 25.3 (-6.3 ± 1.2) |
| 2, seventh | -5 | the exact chord 46.8 to 10.1 (-36.7 ± 5.6) | the exact chord 31.5 to 42.5 (+11.0 ± 2.2) |

So knob 2 turned up suits music whose chords are mostly sevenths, and turned down suits music of triads. Knob 1 turned up makes the name follow the sound sooner. These numbers are from a laptop only: the knobs themselves have not been measured on a board, and the results files behind the table are not in this repository. To try the two settings without the Pod, the app has them as two sliders for a laptop session ([`tools/app/README.md`](../../tools/app/README.md#the-decoders-two-settings)).

## Limits

3,456 frames read at once (80 seconds if every frame is read, 320 seconds if every 4th is), 1,024 attention keys, models up to 7 MB, and a live window of up to 1,023 frames (23.8 seconds). They are at the top of `chordformer.cpp`, next to the arrays. A *key* is what each frame read is compared with in attention, and the *pool* is how many frames read share one key (the board uses 4). With every frame read, 80 seconds needs a pool of at least 4 to fit in 1,024 keys.

## The Makefile

| Setting | What it does |
|---|---|
| `TARGET`, `CPP_SOURCES` | The name of the program and its source file |
| `APP_TYPE = BOOT_QSPI` | The program runs from the flash chip, under the Daisy *bootloader*: a small program that starts first and receives new programs over USB |
| `DATA` | Which `data.bin` to send. The default is TinyChord-6.4MB, `models/distilled_every4/data.bin`. For another, set it when you flash, with the full path: `DATA=$PWD/models/distilled_rank32_mrank32_every4_4bit_packed_half/data.bin tools/flash.sh chordformer` |
| `DATA_ADDRESS = 0x90100000` | Where the model sits in flash. It is kept apart from the program, so changing code does not resend the model |
| `-ffp-contract=off` | Stops the compiler merging a multiply and an add into one step. Without it the board and the laptop give different numbers |
| `-DTABLES_IN_RAM`, `-DTABLES_ALL_IN_RAM` | Copy the front end's nine tables to on-chip memory, which is faster than flash. With the first alone, the compiler leaves four of them in flash (6,400 bytes: `kCos`, `kSin`, `kLowFilters`, `kHighFilters`); the second puts those in RAM too |
| `LIVE_QUIET` | Default `0.02f`. A live window whose largest value in the front end's spectrogram is below this is called silence, and the network does not run on it |
| `LIBDAISY_DIR` | Where libDaisy is. Set it if it is not in `~/Desktop/DaisyExamples/libDaisy` |
| `program-data` | Sends `DATA` to the board, unless these bytes were the last ones sent. `tools/flash.sh` runs it. The record of the last send is `build/data.flashed`, kept in this folder and not on the board: delete it before the first send to another board |

`make` alone only builds. `tools/flash.sh` and `make program-data` send to the board.
