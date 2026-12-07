# firmware/chordformer

The main program for the Daisy Pod, in one file: `chordformer.cpp`. It uses SDRAM, where the model and most buffers of a clip live. Attention's scratch memory (`fast`) and the front end's own buffers stay in on-chip memory, which is faster.

## What it does

```
start:
    set the clock to 480 MHz, look for a screen
    with a computer on the USB socket: wait for a program on the laptop to open the USB port
    find data.bin in flash, copy the model to SDRAM, load the chord table
    check itself: run the stored test clip and compare the scores and chords with PyTorch's
    print "ready for clips ..."
    with no computer on the USB socket: start "live" by itself (see below)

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

The program looks for the screen once, at the start, and prints `screen found ...` or `no screen found`. A Pod with no screen runs as before.

| When | The screen says |
|---|---|
| At power on | Starting |
| With a computer on the USB socket, until a program on the laptop opens the USB port | Waiting, for the laptop |
| While the model is copied and checked | Checking, the model |
| Between clips | Ready |
| While a clip is worked on | Working, and the clip's length. Recording while the board records it |
| Live | Listening, then the chord at the end of each window in large letters, with the window's length under it. No chord when the model names none or the input is quiet |
| The program cannot go on | Stopped, see the laptop |

The top line names the model as the main README does, `TinyChord-6.4MB`. A chord is written as the app writes it: the model's `C:maj` is C, `F:min7` is Fm7, `B:hdim7` is Bm7b5 and `C:maj/3` is C/E. All 301 chords come out as the app's page writes them, with # and b for the sharp and the flat.

`common/chord_screen.h` holds the words and draws the picture, and `common/screen_i2c.h` sends it. Only the pages of the picture that changed are sent: a new chord changes 4 of the 8. The screen is drawn before or after the stages that print how long they ran, never inside one. For every clip the program prints `screen <chord> <name>` next to the `lights` line, and `tools/laptop/chord_screen.cpp` prints the same lines and draws the same pictures on a laptop.

The program runs on a Daisy Pod with the screen. With no computer on its USB socket it started by itself, showed Listening, and named the chords of an instrument played into the line input. The same pictures are drawn on a laptop by `tools/laptop/chord_screen.cpp`.

### Without a laptop

A computer sets the USB port up within a second of the program's start, and the program then waits for the laptop as above. If none has done so after 3 seconds (the Pod is on a charger or a battery), the program goes on by itself: what it prints is lost, and after its check it starts live chords with the app's settings for a Daisy Pod: windows of 5 s, one attention key for every 4 frames read, attention on 16-bit whole numbers, and a front end that computes only the frames the model reads. The chord goes onto the two lights and the screen as in any live session. A laptop that turns up later can end it with "stop" and is then served as usual.

## Limits

3,456 frames read at once (80 seconds if every frame is read, 320 seconds if every 4th is), 1,024 attention keys, and models up to 7 MB. They are at the top of `chordformer.cpp`, next to the arrays. A *key* is what each frame read is compared with in attention, and the *pool* is how many frames read share one key (the board uses 4). With every frame read, 80 seconds needs a pool of at least 4 to fit in 1,024 keys.

## The Makefile

| Setting | What it does |
|---|---|
| `TARGET`, `CPP_SOURCES` | The name of the program and its source file |
| `APP_TYPE = BOOT_QSPI` | The program runs from the flash chip, under the Daisy *bootloader*: a small program that starts first and receives new programs over USB |
| `DATA` | Which `data.bin` to send. The default is `models/full/data.bin`. Set it when you flash: `DATA=$PWD/models/distilled_every4/data.bin tools/flash.sh chordformer` |
| `DATA_ADDRESS = 0x90100000` | Where the model sits in flash. It is kept apart from the program, so changing code does not resend the model |
| `-ffp-contract=off` | Stops the compiler merging a multiply and an add into one step. Without it the board and the laptop give different numbers |
| `-DTABLES_IN_RAM`, `-DTABLES_ALL_IN_RAM` | Copy the front end's nine tables to on-chip memory, which is faster than flash. With the first alone, the compiler leaves four of them in flash (6,400 bytes: `kCos`, `kSin`, `kLowFilters`, `kHighFilters`); the second puts those in RAM too |
| `LIVE_QUIET` | Default `0.02f`. A live window whose largest value in the front end's spectrogram is below this is called silence, and the network does not run on it |
| `LIBDAISY_DIR` | Where libDaisy is. Set it if it is not in `~/Desktop/DaisyExamples/libDaisy` |
| `program-data` | Sends `DATA` to the board, unless these bytes were the last ones sent. `tools/flash.sh` runs it |

`make` alone only builds. `tools/flash.sh` and `make program-data` send to the board.
