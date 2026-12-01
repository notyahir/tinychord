# TinyChord

**Bobby Albani, Yahir Hernandez, and Ying Feng**

TinyChord is a small audio chord recognition model that listens to music and names the chords, and can run on a Daisy Pod microcontroller. The Daisy Pod is a small audio board with a 480 MHz microcontroller, about 1 MB of memory on the chip and 64 MB beside it. The board records the sound, converts it into a spectrogram, runs a neural network on the spectrogram, and decodes the chord symbols. We reduced it to a version, TinyChord-256KB-5s, that does all its computing in 254 KB of the chip's own memory. It computes one second of sound in 0.06 seconds, 16 times faster than the sound lasts, at lower accuracy.

Our goal was to explore whether chord recognition models that are mainly built for laptops are capable of running on a small chip and keeping up in accuracy and speed. Our findings show that they can. This is a final project repository for MIT 6.5940, TinyML and Efficient AI Computing, Fall 2026.

**Results.** With our main model, TinyChord-6.4MB-80s, the board takes 0.37 seconds to turn one second of sound into chord names, so it can process audio 2.7 times faster than the duration of the audio. On 20 hours of jazz, it gets the root and the major or minor third right 48.4% of the time, up from 45.3% for the model we started from. One copy of that model on a laptop, which can hear each recording from start to finish, gets 49.5%, and five copies averaged get 52.2%.

![Seventeen seconds of guitar as the board hears it, with the lead sheet's chords, the chords that were played, and the chords the model named](docs/figures/hearing.png)

*Seventeen seconds of guitar from the GuitarSet dataset. The spectrogram and the bottom row come from the board's code. The rows above are the lead sheet the player read and the chords the dataset says were played.*

## Hardware

| | The Daisy Pod has | TinyChord-6.4MB-80s uses | TinyChord-256KB-5s uses |
|---|---|---|---|
| Processor | One Arm Cortex-M7 core at 480 MHz (STM32H750). No GPU, no neural network accelerator | The same | The same |
| Memory on the chip | ~1 MB in pieces, largest 512 KB | 358 KB set aside, of which an 80-second clip uses 177 KB (37 KB of both is the stack) | **254 KB, everything it computes with** |
| Memory beside the chip (SDRAM) | 64 MB, slower | 17.6 MB for 80-second clip: the model, sound, & spectrogram | 215 KB: one 5-second sound |
| Flash beside the chip | 8 MB | Holds the program and the 6.4 MB model, which is copied to SDRAM at startup | Holds the program and the 0.23 MB model, which is read in place |
| Flash inside the chip | 128 KB | The bootloader | The bootloader |

We name each version TinyChord-[size]-[clip length]. The size is that of the model file, except for 256KB, which is the limit on its working memory. TinyChord-6.4MB-80s needs the memory beside the chip. TinyChord-256KB-5s is a different, smaller model on 5-second clips. It computes only in on-chip memory, and reads its weights from flash.

## From ChordFormer to TinyChord

The model is [ChordFormer](https://arxiv.org/abs/2502.11840), a chord recognition transformer published in 2025. Its authors released five trained copies. We use the first fold. On this page, **as released** means that exact copy with no adjustment. The only change is that its weights are stored as 8-bit integers, which cuts them from 24.5 MB to 6.4 MB, because the board's flash only holds 8 MB.

As released, the network took 2.10 seconds of board time for each second of sound. It was given the music in 20-second clips with the spectrogram already computed, another constraint of the board. A laptop running the model can process the whole recording and spectrogram at once.

We call our system real time if it processes one second of audio in less than a second which is pretty flexible. Beyond that, we want the delay to be as close as possible to one spectrogram frame, 23 ms, since that is how often the system receives a new snippet of audio. As tested live, with the 6.4 MB model, the board computes a whole 5-second window at a time, which takes 1.6 seconds, and chords appear 1.6 to 3.2 seconds after the sound. We built a live mode for TinyChord-256KB-5s. It computes a 5-second window in 0.33 seconds while it records (measured on the board), so chords should appear 0.3 to 0.7 seconds after the sound. That delay is worked out from the window time and has not been measured with sound.

**Evaluation.** We test on JSIR, a [public dataset](https://arxiv.org/abs/2610.15356) of jazz standards where the chords of each recording were written out by a jazz musician. It has 267 recordings, 25.6 hours, which its authors report as 3.7 times the audio of JAAH, the closest existing dataset. We use 210 of them, 20 hours. We chose jazz because its chords are more complex and more focused on harmonic relationships than in most genres, so it shows how performance changes with the complexity of the chord. Nothing was trained on JSIR.

We report two scores, both the percentage of time that the answer is right.

1. **Root and major or minor.** The root and the third have to be right. This is the foundation of each frame we evaluate.
2. **Seventh chords.** The root, third, fifth and seventh all have to be right, judged where the annotation has a seventh chord or no chord. This tells us how well the model hears more complex chords. It is the harder test, because the seventh can be masked by the overtones of the other notes.

| Model | Weights | Size | Memory one clip needs | Board time for 1 s of sound | Root and major/minor | Seventh chords |
|---|---|---|---|---|---|---|
| ChordFormer as released, 20-second clips | 6.05 million, 8-bit | 6.4 MB (24.5 MB as floats) | not measured | 2.10 s, network only | 45.3 | 32.4 |
| **TinyChord-6.4MB-80s** | 6.05 million, 8-bit | **6.4 MB** | **17.6 MB beside the chip, 177 KB on it** | **0.37 s, sound to chord names** | **48.4** | **36.9** |
| TinyChord-0.68MB-80s | 1.03 million, 4-bit | 0.68 MB | 12.2 MB beside the chip | 0.19 s | 47.0 | 36.1 |
| TinyChord-0.17MB-80s | 0.27 million, 3-bit | 0.17 MB | 11.5 MB beside the chip | 0.11 s | 40.7 | 28.0 |
| TinyChord-6.4MB-5s | 6.05 million, 8-bit | 6.4 MB | not measured | 0.32 s (live, 1.6 s for a window) | 44.2 | 28.9 |
| TinyChord-0.68MB-5s | 1.03 million, 4-bit | 0.68 MB | not measured | not timed | 43.4 | 30.7 |
| TinyChord-256KB-5s | 0.27 million, 3-bit | 0.23 MB | 254 KB on the chip, 215 KB of sound beside it | 0.06 s | 38.4 | 24.9 |
| *Laptop: one copy of ChordFormer, whole recordings* | *6.05 million, floats* | *24.5 MB* | | | *49.5* | *38.4* |
| *Laptop: five copies averaged, whole recordings* | *5 × 6.05 million, floats* | *123 MB* | | | *52.2* | *41.0* |

**Size.** Weights counts the numbers in the big matrices, nearly all of the network. Size is the network as the model file stores it: those weights, and the scales, norms and filters beside them. The file on the board is 0.17 MB larger, because it also holds the 301 chords and a test clip. ChordFormer's weights are 24.5 MB as 32-bit floats, so TinyChord-0.68MB is 36 times smaller and TinyChord-0.17MB 140 times smaller. The memory is measured on the board: one 80-second clip for the 80-second versions. Of that, the network's working memory and the clip's sound and spectrogram take 11.2 MB beside the chip whatever the model, so a smaller model saves less memory than it saves file. TinyChord-256KB-5s is a separate program. It works on 5 seconds at a time, and all its working memory is in the 254 KB on the chip. Only the sound it listens to is kept beside it.

TinyChord-256KB-5s is the 0.17 MB model with its floats stored in 32 bits (0.23 MB). At 5-second clips it scores below ChordFormer as released on 20-second clips. Five seconds instead of eighty costs the 6.4 MB model 4.2 points of the first score and 8.1 of the second.

**Every model we tested.** We made 106 models on the way. The figure shows the 65 that were scored at the setting the board uses: 80-second clips, on two held-out sets and not on JSIR. All but one were timed on the board, and all gave the laptop's chords on every frame. The numbers are in [`eval/results/models_scored.csv`](eval/results/models_scored.csv).

![Accuracy against size, and accuracy against time on the board, for every model tested](docs/figures/models.svg)

*Accuracy of every model against (a) the size of its weights and (b) its time on the board. The Pareto front is the best accuracy of any model that small, or that fast. Accuracy is the mean of two held-out sets (20 iReal tunes, and 60 takes by GuitarSet players 4 and 5), measured on a laptop with the board's code. Pruned models include those that also have low rank. Three models (74.6%, 73.4% and 67.2%) are below the plot, and one model in (a) was not timed.*

TinyChord-0.17MB and TinyChord-0.68MB are on the Pareto front in (a), and within 0.04 points of it in (b). TinyChord-6.4MB is 0.9 points below it, with a standard error of 0.6, so these sets do not show that it is worse than the best model, a 1.4 MB low-rank one. On JSIR, TinyChord-6.4MB scores higher than TinyChord-0.68MB (48.4 and 47.0).

## How the system works

1. **Spectrogram** ([`frontend.h`](firmware/common/frontend.h)). The board samples the sound at 48 kHz and resamples it to 22,050 Hz. It then computes a constant-Q spectrogram, 43 frames a second (a hop of 512 samples, 23 ms). Each frame has 288 bins, 36 to the octave, so three to each semitone, starting at F♯0. Low notes need a longer window to be told apart, up to 3 seconds. Values are decibels below the loudest value of the clip, down to 80 dB below. The network reads 252 of the bins, seven octaves from C1.
2. **Network** ([`chordformer.h`](firmware/common/chordformer.h)). ChordFormer has four Conformer blocks, 6.1 million weights. The network processes the spectrogram frames and answers questions about the chord by scoring its individual components: root and triad (73 answers), bass note (13), seventh (4), ninth (4), eleventh (3) and thirteenth (3).
3. **Decoder** ([`decoder.h`](firmware/common/decoder.h)). The network's answers flicker from frame to frame. The decoder finds the sequence of chords, out of 301 possible chords, that fits them best, and charges a penalty for every change so that it does not change too often.

## Our optimizations

**Why it was slow.**

- **Budget.** A spectrogram frame arrives every 23.2 ms, which is 11.1 million cycles at 480 MHz.
- **Weights.** Every frame needs one multiply-add for each of 6.1 million weights. That is 262 million a second, or 1.8 cycles each. Our code takes 1.9 cycles, so 24.5 ms for a frame, or 1.06 s for a second of sound.
- **Attention.** Every frame is compared with every other frame. In a 20-second clip that is 861 × 861 = 741,000 comparisons in each of 64 heads. It adds 1.04 s for a second of sound, and doubles whenever the clip doubles.
- **Total.** 2.10 s for a second of sound, with the spectrogram not included.

**What we did.** Times and memory are measured on the board. Accuracies are the board's code run on a laptop, root and major/minor then sevenths, on JSIR unless said. ± is one standard error over recordings.

| Change | Details | Effect |
|---|---|---|
| **Spectrogram** | | |
| One octave at a time | The sound is halved in rate seven times by a 95-tap filter. Each octave takes a 512-point FFT of its own copy, the top one and a half octaves a 1,024-point one | 9,472 butterflies a frame against 245,760 for one 65,536-point FFT. On the board one such FFT takes 194 ms, and our whole front end 1.7 ms a frame |
| Real-input FFT | *n* real samples as *n*/2 complex ones | Half the FFT work |
| Streaming | One sample at a time. Frames are computed as they fill, and only the spectrogram is kept | 0.072 s for a second of sound, the whole front end |
| Mask indexing | Ring buffers indexed with masks and shifts | Front end 7% faster |
| Only the frames read | One frame in four. In TinyChord-256KB-5s | 0.074 to 0.033 s, and a few chords change |
| **Multiplies** | | |
| 8-bit weights | One scale for each row, no zero point | 24.5 to 6.4 MB. 45.34 / 32.38 to 45.32 / 32.40 |
| 14-bit inputs | Scaled to the largest value of each frame. No calibration | Included above |
| SMLAD | Two 16-bit products in one instruction | 3.7 cycles per multiply against 5.7 with float inputs (one layer) |
| Four frames per pass | Each weight is read once for four frames | 24.6 to 15.9 s on a 7.9 s clip (early version) |
| Weights in SDRAM | Copied from flash at startup | 133 against 62 million multiplies a second (early version) |
| One frame in four | Filters of 31 taps folded onto 9 of them. After training the other 22 hold 0.1% of the energy or less | A quarter of the work, -0.5 ± 0.1 |
| **Attention** | | |
| Shared keys | Keys and values averaged over 8 neighbouring frames | With 80-second clips for 20-second: 2.10 to 1.59 s, 45.3 / 32.4 to 47.8 / 35.3 |
| On-chip scratch | One head's keys and values kept in on-chip memory | Attention 14.0 to 9.0 s on a 7.9 s clip (early version) |
| 16-bit integers | 14-bit queries and keys, 15-bit values. Exponential from a 1,024-entry table. Keys below 2⁻¹⁵ of the largest dropped | 9.84 to 5.01 ms a frame (40-second clips), accuracy unchanged on held-out data |
| **Decoder** | | |
| Equal penalty | The same cost for every change of chord | 301 steps a frame against 90,601, 0.001 s for a second of sound |
| **Accuracy** | | |
| Distillation | One model trained to answer as the five released copies do together | +1.1 ± 0.2 and +2.6 ± 0.4, no cost in time |
| **Model size** | | |
| Low rank | Every big matrix as two thin ones | TinyChord-0.68MB: rank 32, 4-bit weights, 16-bit floats, 47.0 / 36.1 |
| Pruning | Units, channels and heads removed, the rest refit by least squares | 0.39 MB 45.3 / 33.1, 0.25 MB 43.1 / 29.9 |
| Fewer bits | 4 and 3 bits, packed | 0.17 MB (3-bit, rank 24, 9-tap filters) 40.7 / 28.0 |
| **Working memory** | | |
| One arena | Scratch memory shared by every stage, sized for the model | TinyChord-256KB-5s: 462 to 254 KB, with the two rows below |
| Attention in patches | 16 frames at a time | Included above |
| Straight into the decoder | Scores are not stored, and back pointers take 9 bits | 18 KB of back pointers against 33 |
| **Same bits everywhere** | | |
| Own math | `exp`, `log` and a radix-2 FFT written by us, and no merged multiply-adds | The board and the laptop compute the same bits. libDaisy's FFT (CMSIS-DSP) is about twice as fast as ours: 512 real points take 19,200 cycles against 39,000, and 1,024 take 39,200 with its tables in RAM against 82,700. We keep ours for the matching bits |

**Tried and not kept:** 2-bit weights (-12.1 ± 3.9 points on held-out charts against 4 bits), linear attention (farther from the five copies' answers, and attention was already under 1% of the time on the small chip), no attention in the first two blocks (8% faster, about a point lower), computing the halving filters four at a time (no faster).

![How one second of sound is spent on the board, as released and now](docs/figures/time_by_stage.svg)

## Folders

The chord recognizer is in `firmware/common/`. It is compiled twice, for the board and for a laptop, and gives the same numbers on both. The rest makes models for it, checks it, scores it and runs it.

| Folder | What it holds | Start with |
|---|---|---|
| [`firmware/common/`](firmware/common/) | The chord recognizer: spectrogram, network and decoder, in C++ | `frontend.h`, `chordformer.h`, `decoder.h` |
| [`firmware/chordformer/`](firmware/chordformer/) | The program on the Daisy Pod | `chordformer.cpp` |
| [`firmware/chordformer_256k/`](firmware/chordformer_256k/) | The 256 KB version of the program | `chordformer_256k.cpp` |
| [`tools/make_models/`](tools/make_models/) | Makes a model file: prune, train, shrink, write | `distill.py`, `export_model.py` |
| [`tools/board/`](tools/board/) | Talks to the board over USB and compares it with the laptop | `board_check.py` |
| [`tools/laptop/`](tools/laptop/) | Runs the board's code on a laptop | `run_clips.cpp` |
| [`tools/score/`](tools/score/) | Measures accuracy on a dataset | `evaluate.py` |
| [`tools/app/`](tools/app/) | The app that `./chords` opens | `server.py` |
| [`eval/results/`](eval/results/) | The results files behind the scores and the timings | `frontier.csv`, `models_scored.csv` |
| [`models/`](models/) | Model files, which are not in git | `README.md` |
| [`docs/`](docs/) | Documents, and [how to set up](docs/setup.md) | [Read more](#read-more) |

`tools/flash.sh` puts a program and a model on the board, and `tools/README.md` lists every file in `tools/`. `chords` is the command that opens the app. Each folder in `firmware/` and `tools/` has a README that says what its files do. Model files are not in the repository, because ChordFormer's weights came without permission to pass them on. [`models/README.md`](models/README.md) lists them and how to read their names.

![The same code is compiled for the board and the laptop, and both read one model file](docs/figures/repo_map.svg)

## Run it

You need Python 3.11, a C++ compiler, and the model files. It has only been run on a Mac. [docs/setup.md](docs/setup.md) explains installing, flashing the board, and scoring a dataset.

```
./chords                  open the app in a browser
./chords song.wav         open it with the chords of a sound file
./chords --live           open it listening to the board
```

## How we checked it

The board and the laptop run the same code. Tools compare them frame by frame. The board ran all 20 hours of JSIR once, and named the same chord as the laptop on every frame, 3,161,998 of them. So we compute accuracy on a laptop, which is 40 to 60 times faster on one core, and measure time on the board.

We chose our settings on jazz charts rendered to audio and on guitar recordings, and not on JSIR. But until 23 November 2026 we also scored JSIR while we were still trying designs, including for the model on the board. Since then each model has been fixed first and then scored on JSIR once, with the expected score written down beforehand. Three of the 20 charts used for training share 13 to 26 chord changes in a row with a tune in JSIR.

The accuracy table mixes two ways of decoding. The 45.3 / 32.4 and the laptop rows are decoded a whole recording at a time, and the TinyChord rows a clip at a time, as the board has to. Decoded the first way, TinyChord-6.4MB-80s scores 48.5 / 36.9.

## Read more

[`docs/`](docs/) has three documents.

- [For TinyML readers](docs/tinychord_tinyml.pdf): just enough music theory, then quantization, attention, distillation, pruning, and a version that fits in 256 KB.
- [For music technology readers](docs/tinychord_music_tech.pdf): what the board hears, what the network does with it, and where it goes wrong.
- [The full version](docs/tinychord_full.pdf): every technique and every file, with the equations.

## AI usage

Our team used Artificial Intelligence (AI) throughout the project. It helped co-write code, figures, and documents in this repository. We reviewed the output of any agents, set the goals, constraints, rules for evaluation, and directed what was built, tested, and kept for any input passed to them. We take full ownership and responsibility for its output here.

## Credits

| What | By | Terms |
|---|---|---|
| ChordFormer | Akram, Dettori, Colla and Buttazzo, [arXiv:2502.11840](https://arxiv.org/abs/2502.11840) | Its weights came without permission to pass them on, so they are not here |
| The decoder in `decoder.h` | Rewritten in C++ from [Music X Lab's chord recognizer](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition), which ChordFormer is built on | MIT, in [NOTICE.txt](NOTICE.txt) |
| Spectrogram tables in `frontend_tables.h` | Computed with librosa 0.9.2 | ISC |
| JSIR | Lee and Jeong, [arXiv:2610.15356](https://arxiv.org/abs/2610.15356) | CC BY-SA 4.0. Here: scores for each recording, named by YouTube id |
| GuitarSet | Xi, Bittner, Pauwels, Ye and Bello, ISMIR 2018 | CC BY 4.0. Here: scores, and the figure at the top |
| The app's typeface, inside `font.css` | Perfect DOS VGA 437 by Zeh Fernando | Its readme states no terms |

We have not chosen a licence for our own code yet.
