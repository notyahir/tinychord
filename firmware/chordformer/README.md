# firmware/chordformer

The main program for the Daisy Pod, in one file: `chordformer.cpp`. It uses SDRAM, where the model and most buffers of a clip live. Attention's scratch memory (`fast`) and the front end's own buffers stay in on-chip memory, which is faster.

## What it does

```
start:
    set the clock to 480 MHz, wait for the USB port to be opened
    find data.bin in flash, copy the model to SDRAM, load the chord table
    check itself: run the stored test clip and compare the scores and chords with PyTorch's
    print "ready for clips ..."

repeat forever:
    wait for a message from the laptop (see clip_inbox.h)
    "clip"   -> a clip as a spectrogram: run the network, decode, print
    "audio"  -> a clip as sound:         run the front end, then the same
    "record" -> record from the audio input, then the same
    "live"   -> listen without stopping, and print the chords of the last few seconds, again and again
    "stop"   -> end "live"
    "heard"  -> send back the sound of the last clip
    "memory" -> print the model's checksum, and how far each buffer and the stack were used
    "bench"  -> time one layer of each of seven kinds with its weights in four memories (low-rank ones are skipped)
    print "clip done" (during "live", after every window)

at any moment, also while a clip runs:
    "flash"  -> restart in flashing mode (remote_flash.h). No "clip done"
```

Running a clip prints the time each stage took, the *fingerprints* and the chords. A fingerprint is a 32-bit number worked out from a block of bytes; the laptop compares its own with the board's to check that both got the same numbers. There are eight for a clip sent as a spectrogram, and nine for a clip of sound (the sound itself is the ninth).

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
