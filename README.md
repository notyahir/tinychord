# TinyChord

**Bobby Albani, Yahir Hernandez, and Ying Feng**

TinyChord is a small audio chord recognition model that listens to music and names the chords, and can run on a Daisy Pod microcontroller. The Daisy Pod is a small audio board with a 480 MHz microcontroller, about 1 MB of on-chip memory and 64 MB of SDRAM beside the chip. The board records the sound, converts it into a spectrogram, runs a neural network on the spectrogram, and decodes the chord symbols. We reduced it to a version, TinyChord-256KB-5s, that does all its computing in 254 KB of on-chip memory and uses no SDRAM. It computes one second of sound in 0.06 seconds, 16 times faster than the sound lasts, at lower accuracy.

Our goal was to find out whether a chord recognition model built for laptops can run on a small chip and keep its accuracy and speed. It can. This repository is our final project for MIT 6.5940, TinyML and Efficient AI Computing, Fall 2026.

**Results.** With our main model, TinyChord-6.4MB-80s, the board takes 0.35 seconds to turn one second of sound into chord names, so it can process audio 2.9 times faster than the duration of the audio. On 20 hours of jazz, it gets the root and the major or minor third right 48.4% of the time, up from 45.3% for the model we started from. One released copy of ChordFormer on a laptop, which can hear each recording from start to finish, gets 49.5%, and the five released copies averaged get 52.2%. On 139 pop songs our main model gets 83.2%, and the model we started from 83.5%.

![Seventeen seconds of guitar as the board hears it, with the lead sheet's chords, the chords that were played, and the chords the model named](docs/figures/hearing.png)

*Seventeen seconds of guitar from the GuitarSet dataset. The spectrogram and the bottom row come from the board's code. The rows above are the lead sheet the player read and the chords the dataset says were played.*

## How the system works

Sound goes in and chord names come out. Three stages do the work, one after the other, and each is one file of C++ in [`firmware/common/`](firmware/common/).

![One second of sound through TinyChord-6.4MB-80s on the board: sound in, front end, network, decoder, chord names out, with the file that holds each stage and its board time](docs/figures/pipeline.svg)

*One second of sound through TinyChord-6.4MB-80s on the board. The three times add up to the 0.35 seconds above.*

1. **Front end: sound to spectrogram** ([`frontend.h`](firmware/common/frontend.h)). The board samples the sound at 48 kHz and resamples it to 22,050 Hz. It then computes a constant-Q spectrogram, which says how loud each pitch is at each moment. The figure at the top of this page shows one. There are 43 frames a second (a hop of 512 samples, 23 ms). Each frame has 288 bins, 36 to the octave, so three to each semitone, starting at F♯0. Low notes need a longer window to be told apart, up to 3 seconds. Values are decibels below the loudest value of the clip, down to 80 dB below. The network reads 252 of the bins, seven octaves from C1.
2. **Network: spectrogram to scores** ([`chordformer.h`](firmware/common/chordformer.h)). ChordFormer has four Conformer blocks, 6.1 million weights. Each block compares every frame with every other frame (attention) and with its neighbours (convolution). TinyChord runs it on every 4th frame, about 11 a second. For each of those frames the network answers six questions about the chord, 100 scores in all: root and triad (73 answers), bass note (13), seventh (4), ninth (4), eleventh (3) and thirteenth (3).
3. **Decoder: scores to chord names** ([`decoder.h`](firmware/common/decoder.h)). A chord is one answer to each question: C major seventh is the root C with a major triad, and a major seventh. The decoder knows 301 chords and scores each one, for each frame, by how well the network's answers match it. The answers flicker from frame to frame, so it does not take the best chord of each frame alone. It finds the sequence of chords that fits best, and charges a penalty for every change so that it does not change too often.

**Clips.** Attention compares frames with each other, so the network runs on a stretch of sound at once, a *clip*. The board takes one clip at a time, 80 seconds from its audio input or sent by the laptop, and sends the chord names back over USB.

**Live.** The board listens without stopping and runs the latest 5 seconds again and again (the *window*). The window's chords go over USB, and the chord at its end goes onto the Pod's two lights: one shows the root and the other the triad, with a short blink for a seventh. A Pod with a small screen wired to it also shows that chord's name ([`firmware/chordformer/`](firmware/chordformer/) says how to wire one). When no program on a laptop has its port open, the main program starts live chords by itself: on a charger or a battery, and on a laptop's USB socket once 5 seconds have passed. In live chords the Pod's two knobs set how readily the chord changes and how readily a seventh is named, and the app shows where they stand. We call the system real time if it processes one second of sound in less than a second. That is a loose standard. Beyond it, we want the delay to be as close as possible to one spectrogram frame, 23 ms, which is how often a new piece of sound arrives. As tested live with TinyChord-6.4MB, a window takes 1.6 seconds, and chords appear 1.6 to 3.2 seconds after the sound. TinyChord-256KB-5s computes a window in 0.33 seconds while it records (measured on the board), so chords should appear 0.3 to 0.7 seconds after the sound. That delay is worked out from the window time and has not been measured with sound.

**Streaming.** A third program, the streaming program, has no window. It runs TinyChord-0.38MB-stream, the network of TinyChord-0.17MB trained to hear only the past, on each frame read as it arrives: a chord for every 93 ms of sound, final when it is shown. On the board a second of sound takes 0.146 s. It is less accurate than the same network on 80-second clips: 27.1 against 40.7 on JSIR's first score. Most of that gap is lateness, since with its answers placed 0.6 s earlier it scores 34.3. The laptop can stream too, with `./chords --stream`. [`firmware/stream_live/`](firmware/stream_live/) says how it works and how it was checked.

**Where it runs.** The program and the model file are kept in flash. The main program copies the model to SDRAM at startup, and keeps a clip's sound and spectrogram there. The 256 KB program reads its weights from flash in place and computes in on-chip memory alone. The table under [Hardware](#hardware) has the sizes.

**The laptop.** The same three files are compiled for a laptop, where they give the same numbers as on the board ([How we checked it](#how-we-checked-it)). That is how we measure accuracy, and it lets the app name the chords of a sound file with no board plugged in. With `--live`, the app shows the chords the board names as it listens.

## Hardware

| | The Daisy Pod has | TinyChord-6.4MB-80s uses | TinyChord-256KB-5s uses |
|---|---|---|---|
| Processor | One Arm Cortex-M7 core at 480 MHz (STM32H750). No GPU, no neural network accelerator | The same | The same |
| On-chip memory | ~1 MB in pieces, largest 512 KB | 358 KB set aside, of which an 80-second clip uses 177 KB (37 KB of both is the stack) | **254 KB, everything it computes with** |
| SDRAM, beside the chip | 64 MB, slower | 17.6 MB for an 80-second clip: the model, the sound and the spectrogram | Nothing: the sound goes into the spectrogram as it arrives |
| Flash, beside the chip | 8 MB | Holds the program and the 6.4 MB model, which is copied to SDRAM at startup | Holds the program and the 0.23 MB model, which is read in place |
| Internal flash | 128 KB | The bootloader | The bootloader |

We name each version TinyChord-[size]-[clip length], or TinyChord-[size]-stream for the streaming model, which has no clip. The size is that of the network as the model file stores it, except for 256KB, which is the limit on its working memory. TinyChord-6.4MB-80s needs SDRAM. TinyChord-256KB-5s is a different, smaller model on 5-second clips. It computes only in on-chip memory, and reads its weights from flash.

## From ChordFormer to TinyChord

The model is [ChordFormer](https://arxiv.org/abs/2502.11840), a chord recognition transformer published in 2025. Its authors released five trained copies, one for each fold of their training data. We start from the first. On this page, **as released** means that exact copy with no adjustment. The only change is that its weights are stored as 8-bit integers, which cuts them from 24.5 MB to 6.4 MB, because the board's flash only holds 8 MB.

As released, the network took 2.10 seconds of board time for each second of sound. It was given the music in 20-second clips with the spectrogram already computed, another constraint of the board. A laptop running the model can process the whole recording and spectrogram at once.

**Evaluation.** We test on JSIR, a [public dataset](https://arxiv.org/abs/2610.15356) of jazz standards where the chords of each recording were written out by a jazz musician. It has 267 recordings, 25.6 hours, which its authors report as 3.7 times the audio of JAAH, the closest existing dataset. We use 210 of them, 20 hours. We chose jazz because its chords are more complex and more focused on harmonic relationships than in most genres, so it shows how performance changes with the complexity of the chord. Nothing was trained on JSIR.

We report two scores, both the percentage of time that the answer is right.

1. **Root and major or minor.** The root and the third have to be right. This is the foundation of each frame we evaluate.
2. **Seventh chords.** The root, third, fifth and seventh all have to be right, judged where the annotation has a seventh chord or no chord. This tells us how well the model hears more complex chords. It is the harder test, because the seventh can be masked by the overtones of the other notes.

| Model | Weights | Size | Memory one clip needs | Board time for 1 s of sound | Root and major/minor | Seventh chords |
|---|---|---|---|---|---|---|
| ChordFormer as released, 20-second clips | 6.05 million, 8-bit | 6.4 MB (24.5 MB as floats) | not measured | 2.10 s, network only | 45.3 | 32.4 |
| **TinyChord-6.4MB-80s** | 6.05 million, 8-bit | **6.4 MB** | **17.6 MB of SDRAM, 177 KB on-chip** | **0.35 s, sound to chord names** | **48.4** | **36.9** |
| TinyChord-0.68MB-80s | 1.03 million, 4-bit | 0.68 MB | 12.2 MB of SDRAM | 0.18 s | 47.0 | 36.1 |
| TinyChord-0.17MB-80s | 0.27 million, 3-bit | 0.17 MB | 11.5 MB of SDRAM | 0.09 s | 40.7 | 28.0 |
| TinyChord-6.4MB-5s | 6.05 million, 8-bit | 6.4 MB | not measured | 0.32 s (live, 1.6 s for a window) | 44.2 | 28.9 |
| TinyChord-0.68MB-5s | 1.03 million, 4-bit | 0.68 MB | not measured | 0.12 s (0.61 s for a window) | 43.4 | 30.6 |
| TinyChord-256KB-5s | 0.27 million, 3-bit | 0.23 MB | 254 KB on-chip, no SDRAM | 0.06 s | 38.4 | 24.9 |
| *Laptop: one released copy of ChordFormer, whole recordings* | *6.05 million, 8-bit* | *6.4 MB* | | | *49.5* | *38.4* |
| *Laptop: the five released copies averaged, whole recordings* | *5 × 6.05 million, floats* | *123 MB* | | | *52.2* | *41.0* |

**Size.** Weights counts the numbers in the big matrices, nearly all of the network. Size is the network as the model file stores it: those weights, and the scales, norms and filters beside them. The file on the board is 0.17 MB larger, because it also holds the 301 chords and a test clip. ChordFormer's weights are 24.5 MB as 32-bit floats, so TinyChord-0.68MB is 36 times smaller and TinyChord-0.17MB 140 times smaller. The memory is measured on the board: one 80-second clip for the 80-second versions. Of that, the network's working memory and the clip's sound and spectrogram take 11.2 MB of SDRAM whatever the model, so a smaller model saves less memory than it saves file. TinyChord-256KB-5s is a separate program. It runs 5-second clips, all its working memory is in 254 KB of on-chip memory, and it keeps no sound: each sample goes into the spectrogram as it arrives. On the board it gave the laptop's chord on 4,300 of 4,300 frames that way.

TinyChord-256KB-5s is the 0.17 MB model with its floats stored in 32 bits (0.23 MB). At 5-second clips it scores below ChordFormer as released on 20-second clips. Five seconds instead of eighty costs the 6.4 MB model 4.2 points of the first score and 8.1 of the second.

**Pop.** Jazz is hard for every model, so we also scored 139 pop, anime and game songs from the osu2017 set, on a laptop with the board's code. None of the models in the table was trained or chosen on them.

| Model | Root and major/minor, 139 pop songs |
|---|---|
| ChordFormer as released, 20-second clips | 83.5 |
| **TinyChord-6.4MB-80s** | **83.2** |
| TinyChord-0.68MB-80s | 81.9 |
| TinyChord-0.17MB-80s | 77.8 |
| TinyChord-6.4MB-5s | 79.5 |
| TinyChord-0.68MB-5s | 78.2 |
| TinyChord-256KB-5s | 74.4 |
| *Laptop: the five released copies averaged, whole recordings* | *85.4* |

The TinyChord models rank as they do on JSIR. ChordFormer as released does not: on JSIR it is under TinyChord-6.4MB-80s and TinyChord-0.68MB-80s, and here it is level with the first, 0.3 ± 0.4 apart, and above the second. So the 3.1 points that TinyChord-6.4MB-80s gains over it on JSIR do not appear here. We give only the first score, because the set marks its seventh chords as checked on 31 of the 139 songs. One fault shows on pop. Where a song has a plain triad, TinyChord-0.17MB names a seventh chord 28% of the time, against 12% for TinyChord-6.4MB, with the root and the triad still right. ChordFormer's released training code has a loader for this set, switched off, and we could not prove that its copies never heard these songs.

The fault goes away with pop in the training audio. We distilled TinyChord-0.17MB again with the audio of the first 70 of these songs added. Their chord labels are not used: the teacher supplies the targets. On the other 69 songs the new version names a seventh on 12% of plain-triad time, against 29% there for TinyChord-0.17MB, and three training runs agree to within a point. Its first score there is 79.3, against 78.2 (+1.1 ± 0.8). On the two held-out sets it is level with TinyChord-0.17MB within the noise (+3.7 ± 2.4 on the charts, most of it from one tune, and 0.0 ± 0.9 on guitar). On JSIR it scores 41.7 and 26.7, against 40.7 and 28.0: one point more on the first score and 1.3 less on the second. It was fixed on the pop songs and the held-out sets, and then scored on JSIR once. We did not separate the pop audio from the longer training it brings (38% more clips), and the new version has not run on the board, so the tables here still show TinyChord-0.17MB as first trained. Its model file and its results files are not in this repository.

**Without a network.** Before neural networks, chord recognition folded the spectrogram to its 12 pitch classes, compared every frame with one fixed pattern for each chord, and smoothed the answer with a Viterbi pass. We built that on the board's front end to see what the network adds. It has no trained weights. Its settings, eleven at most, were chosen on recordings our models were trained on, and it was then scored once on the two held-out sets and on the 69 pop songs above, on a laptop, each recording in one pass. With everything fixed, its form with seventh chords was then scored once on JSIR, run in 80-second clips as the board runs a model: 32.2 on the first score and 18.0 on the second, against 40.7 and 28.0 for TinyChord-0.17MB-80s (8.4 ± 0.7 and 10.0 ± 0.9 under) and 45.3 and 32.4 for ChordFormer as released.

| Recognizer | Weights | Root and major/minor: held-out charts | guitar | pop, 69 songs | Seventh chords: held-out charts | guitar |
|---|---|---|---|---|---|---|
| Chord patterns, major and minor triads | none | 72.1 | 60.5 | 72.1 | 0 | 0 |
| Chord patterns, with seventh chords | none | 76.4 | 66.4 | 68.7 | 44.6 | 34.8 |
| TinyChord-0.17MB-80s | 0.17 MB | 79.0 | 73.9 | 78.2 | 71.0 | 43.2 |
| TinyChord-6.4MB-80s | 6.4 MB | 83.3 | 76.5 | 82.6 | 78.8 | 58.6 |

Root and major/minor comes most of the way without a network. The better of the two forms is 2.6 ± 2.8 points under TinyChord-0.17MB on the charts, 7.6 ± 2.0 under on guitar and 6.1 ± 1.4 under on pop. Seventh chords do not: 26.4 ± 4.2 and 8.4 ± 3.9 under. So most of what the network's 0.17 MB buys is the seventh chords. The two forms are two settings, and neither is the better one on all three sets. Built for the board as a test program, it takes 0.058 s for a second of sound, 0.057 of it the front end, against 0.09 s for all of TinyChord-0.17MB-80s, and it gave the laptop's chords on every frame of the seven clips timed. It is our own implementation of the method, not a published system such as Chordino. Its code and its results files are not in this repository. [`docs/results.pdf`](docs/results.pdf) runs the form with seventh chords in 80-second clips instead, which moves its five scores in the table by less than 0.1.

**Every model we tested.** We made 106 models on the way. The figure shows the 65 that were scored at the setting the board uses: 80-second clips, on two held-out sets and not on JSIR. All but one were timed on the board, and all gave the laptop's chords on every frame. The numbers are in [`eval/results/models_scored.csv`](eval/results/models_scored.csv).

![Accuracy against size, and accuracy against time on the board, for every model tested](docs/figures/models.svg)

*Accuracy of every model against (a) the size of its weights and (b) its time on the board. The Pareto front is the best accuracy of any model that small, or that fast. Accuracy is the mean of two held-out sets (20 iReal tunes, and 60 takes by GuitarSet players 4 and 5), measured on a laptop with the board's code. Pruned models include those that also have low rank. Three models (74.6%, 73.4% and 67.2%) are below the plot, and one model in (a) was not timed. The times were measured before the front end's tables all moved to on-chip memory, which takes 0.014 s off every model's time.*

TinyChord-0.17MB and TinyChord-0.68MB are on the Pareto front in (a), and within 0.04 points of it in (b). TinyChord-6.4MB is 0.9 points below it, with a standard error of 0.6, so these sets do not show that it is worse than the best model, a 1.4 MB low-rank one. On JSIR, TinyChord-6.4MB scores higher than TinyChord-0.68MB (48.4 and 47.0).

## Terms

Each of these words means one thing everywhere in this repository: the documents, the comments in the code, and the tools' options.

| Term | Meaning |
|---|---|
| Frame | One column of the spectrogram: 512 samples at 22,050 Hz, 23 ms. There are 43 a second |
| Frames read | The frames the network runs on. Every TinyChord model reads every 4th frame, one each 93 ms (`every4` in a model's name, the *step* in its file). ChordFormer as released reads every frame |
| Clip | The stretch of sound the network runs on at once: 80 or 5 seconds, the last part of a version's name |
| Window | In live mode, the clip of the latest seconds of sound, run again and again: 5 seconds on the board, and 20 on a laptop unless another length is chosen |
| Step | In the streaming program, one frame read going through the network: 92.9 ms of sound |
| Front end | The code that turns sound into the spectrogram (`frontend.h`). Tool options and file names call its output `features` |
| Network | ChordFormer's layers. It turns each frame read into 100 scores |
| Decoder | Turns the scores into one of 301 chords for each frame read |
| Model, model file | A network's weights, and the `data.bin` that holds them with the chord table and a test clip. TinyChord-6.4MB is a model; TinyChord-6.4MB-80s is that model on 80-second clips |
| Pool | In attention each frame read keeps its own query, and neighbouring frames read share one key and one value, their average. The pool is how many share them. The board uses 4, so one key covers 0.37 s of sound |
| 16-bit attention | Attention's products computed on 16-bit integers. The comments in the code and the folders' READMEs say *whole numbers* for integers |
| Shifts | Runs of the network on the spectrogram slid by whole semitones, averaged. One run unless said |
| Released copies | ChordFormer's five trained copies, one for each fold of its authors' data. TinyChord starts from the first |
| Distilled | Trained to give the average answer of the five released copies, the *teacher*. The model trained is the *student* |
| Board time | Seconds of board time for one second of sound (the real-time factor), from sound to chord names unless the row says otherwise |
| Root and major/minor, seventh chords | The two scores, `maj_or_min` and `true_sevenths` in the results files: the share of time the answer is right |
| Held-out sets | `ireal_held` and the GuitarSet accompaniment takes of players 4 and 5. Settings are chosen on them |
| Test set | JSIR. Nothing is trained or chosen on it |
| On-chip memory, SDRAM, flash | The chip's own memory (about 1 MB); the 64 MB memory chip beside it; the 8 MB flash chip beside it, which holds the program and the model |
| Main program, 256 KB program, streaming program | `firmware/chordformer`, `firmware/chordformer_256k` and `firmware/stream_live` |
| Fingerprint | A 32-bit number worked out from a block of bytes. The board and the laptop compare theirs to check that they computed the same numbers |

## Our optimizations

**The course's techniques, and whether we used them.** These are the techniques of MIT 6.5940. *Used* means the technique is in a model or a program of this repository. *Tried, not kept* means we measured it and left it out. Accuracy is root and major/minor on the held-out sets unless JSIR is named. The second table below gives every change in the order of the pipeline.

| Technique | Used? | What we did | Result |
|---|---|---|---|
| Pruning of whole units | **Used**, in the models of 0.39 MB and below | Feed-forward units, convolution channels and attention heads are removed. Each module's last matrix is refit by least squares, and the model is then distilled | TinyChord-0.17MB keeps 6.25% of the units and 25% of the channels and heads. With 75% of the units gone, held-out charts are unchanged with the refit (+0.2 ± 0.4) and a point lower without it |
| Pruning of single weights | Tried, not kept | Half the weights of every row held at zero during distillation, in the 0.25 MB model | -1.4 ± 0.6 on guitar. Our multiply cannot skip a zero, so no time is saved, and 3-bit weights take the same bytes for a smaller loss |
| Quantization after training | **Used**, in TinyChord-6.4MB | 8-bit weights with one scale for each row and no zero point. Inputs in 14 bits, scaled to the largest value of each frame. No calibration data | 24.5 to 6.4 MB. JSIR 45.34 / 32.38 to 45.32 / 32.40 |
| Quantization-aware training | **Used**, in every model below 8 bits | Distillation runs with the weights rounded to 4 or 3 bits, and the gradient passes straight through the rounding | The whole network at 4 bits loses 0.1 ± 0.1 on JSIR. TinyChord-0.17MB has 3 bits |
| 2-bit weights | Tried, not kept | The 0.25 MB model distilled at 2 bits | -12.1 ± 3.9 on held-out charts against 4 bits |
| Mixed precision | Tried, not kept | 2 bits only for the groups of matrices that minded it least, found by rounding one group at a time and not by a search | Root and major/minor -1.3 ± 0.7 on guitar. Seventh chords 6.6 ± 4.2 lower on held-out charts and 9.5 ± 4.7 lower on guitar |
| Activation-aware quantization (AWQ) | Tried, not kept | Applied after training to the 0.39 MB model at 3 bits | It gives the teacher's root and triad 81.2% of the time, against 79.8% without it and 88.8% at 4 bits. Training through the rounding does better |
| Weight sharing by clustering, Huffman coding | Tried on a laptop, not built | Weight sharing: k-means over the weights of each matrix, then the shared values trained, on three students of the search below. Huffman coding: one code over the 3-bit weights of TinyChord-0.17MB, written and read back | With 16 or more shared values for each matrix the score stays within 1.5 points of the student before sharing. With 8 values it stays within 1.9, at about the bytes of 3-bit weights, so sharing gains nothing over 3 bits. The Huffman code takes the network from 0.174 MB to 0.135 MB (22% less) with every weight the same, so every chord is the same. The board would need a table lookup for each shared weight, and would have to decode a Huffman code into RAM at startup; neither is written |
| Neural architecture search | Run, nothing adopted | Nine rounds of training runs over width, blocks, feed-forward size, channels, heads, rank and bits, judged on the held-out sets on a laptop. The first 54 runs covered the whole range. The later rounds went below 150 KB, with four training runs for each shape compared | In the first 54 runs no shape beat ours, trained the same way, by more than the noise between runs. They found a training recipe, a cosine learning rate, worth 1.7 to 2.0 points on the shape of TinyChord-256KB-5s. Below 150 KB, a network of 0.108 MB, with a stream a quarter as wide and the same 4 blocks, scores 77.1 ± 0.4 on root and major/minor and 59.3 ± 0.4 on seventh chords (the mean of the two held-out sets). The shape of TinyChord-0.17MB with its filters at full length, 0.185 MB, trained the same way, scores 77.9 ± 0.6 and 60.4 ± 2.2, so the two are level within the noise. Smaller networks lose one score or the other. None of the search's networks has run on the board or been scored on JSIR, and no model here uses them. Our shapes were chosen by hand among the 106 models above |
| Knowledge distillation | **Used**, in every TinyChord model | One student trained on unlabelled audio to give the average answer of the five released copies | +1.1 ± 0.2 and +2.6 ± 0.4 on JSIR, at no cost in time |
| Distillation of inner features | Tried, not kept | The 0.25 MB student also matched a full model's stream after each block | -0.9 ± 0.5 on held-out charts, +0.5 ± 0.4 on guitar |
| Low rank | **Used**, in every model below 6.4 MB | Every big matrix as two thin ones, of rank 32 or 24 | TinyChord-0.68MB is a tenth of the bytes of TinyChord-6.4MB and scores 47.0 / 36.1 on JSIR against 48.4 / 36.9 |
| Memory planning (MCUNet, TinyEngine) | **Used**, in the 256 KB program | One scratch arena shared by every stage. Attention on 16 frames at a time, as patch-based inference does. Weights read in place from flash. No buffer for the spectrogram or the scores | 462 to 254 KB of working memory |
| Integer kernels (TinyEngine) | **Used**, in both programs | Two 16-bit products in one instruction (SMLAD), and each weight read once for four frames. The main program copies the weights to SDRAM | 3.7 cycles for a multiply against 5.7 with float inputs |
| Cheaper attention | **Used**: shared keys, 16-bit integers. Tried, not kept: linear attention, no attention in the first two blocks | Every 4 frames read share one key and one value. The products are on 16-bit integers, with the exponential from a table | Shared keys with 80-second clips: 2.10 to 1.59 s. Linear attention moved the answers farther from the teacher's |
| Fewer inputs | **Used**, in every TinyChord model | The network reads every 4th frame, with its filters folded to that rate | A quarter of the work, -0.5 ± 0.1 on JSIR |
| Training on the device | Not used | | The board only runs the models |

**Why it was slow.**

- **Budget.** A spectrogram frame arrives every 23.2 ms, which is 11.1 million cycles at 480 MHz.
- **Weights.** Every frame needs one multiply-add for each of 6.1 million weights. That is 262 million a second, or 1.8 cycles each. Our code takes 1.9 cycles, so 24.5 ms for a frame, or 1.06 s for a second of sound.
- **Attention.** Every frame is compared with every other frame. In a 20-second clip that is 861 × 861 = 741,000 comparisons. Timed on clips of 5, 10, 15 and 20 seconds, a comparison takes 28 microseconds over all 64 heads, so a 20-second clip needs 741,000 × 28 microseconds = 20.8 s. That adds 1.04 s for a second of sound, and it doubles whenever the clip doubles.
- **Total.** 2.10 s for a second of sound, with the spectrogram not included.

**What we did.** Times and memory are measured on the board. Accuracies are the board's code run on a laptop, root and major/minor then sevenths, on JSIR unless said. ± is one standard error over recordings.

| Change | Details | Effect |
|---|---|---|
| **Front end** | | |
| One octave at a time | The sound is halved in rate seven times by a 95-tap filter. Each octave takes a 512-point FFT of its own copy, the top one and a half octaves a 1,024-point one | 9,472 butterflies a frame against 245,760 for one 65,536-point FFT. On the board one such FFT takes 194 ms, and our whole front end 1.3 ms a frame |
| Real-input FFT | *n* real samples as *n*/2 complex ones | Half the FFT work |
| Streaming | One sample at a time. Frames are computed as they fill, and only the spectrogram is kept | 0.058 s for a second of sound, the whole front end, with all its tables in on-chip memory (0.072 with four of them left in flash) |
| Mask indexing | Ring buffers indexed with masks and shifts | Front end 7% faster |
| Only the frames read | The front end computes only the frames the model reads. In TinyChord-256KB-5s | 0.074 to 0.033 s, and a few chords change |
| **Multiplies** | | |
| 8-bit weights | One scale for each row, no zero point | 24.5 to 6.4 MB. 45.34 / 32.38 to 45.32 / 32.40 |
| 14-bit inputs | Scaled to the largest value of each frame. No calibration | Included above |
| SMLAD | Two 16-bit products in one instruction | 3.7 cycles per multiply against 5.7 with float inputs (one layer) |
| Four frames per pass | Each weight is read once for four frames | 24.6 to 15.9 s on a 7.9 s clip (early version) |
| Weights in SDRAM | Copied from flash at startup | 133 against 62 million multiplies a second (early version) |
| Every 4th frame read | Filters of 31 taps folded onto 9 of them. After training the other 22 hold 0.1% of the energy or less | A quarter of the work, -0.5 ± 0.1 |
| **Attention** | | |
| Shared keys | Every 4 frames read share one key and one value, their average (a pool of 4), so one key covers 0.37 s of sound | Tried first at 0.19 s, with 80-second clips for 20-second: 2.10 to 1.59 s, 45.3 / 32.4 to 47.8 / 35.3. Then 0.37 s: 0.59 to 0.53 s, -0.2 ± 0.1 |
| On-chip scratch | One head's keys and values kept in on-chip memory | Attention 14.0 to 9.0 s on a 7.9 s clip (early version) |
| 16-bit integers | 14-bit queries and keys, 15-bit values. Exponential from a 1,024-entry table. Keys below 2⁻¹⁵ of the largest dropped | 9.84 to 5.01 ms a frame (40-second clips), accuracy unchanged on held-out data |
| **Decoder** | | |
| Equal penalty | The same cost for every change of chord | 301 steps a frame against 90,601, 0.001 s for a second of sound |
| **Accuracy** | | |
| Distillation | One model trained to give the average answer of the five released copies | +1.1 ± 0.2 and +2.6 ± 0.4, no cost in time |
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

**Tried and not kept:** 2-bit weights (-12.1 ± 3.9 points on held-out charts against 4 bits), linear attention (farther from the five released copies' answers, and attention was already under 1% of the time in the 256 KB program), no attention in the first two blocks (8% faster, about a point lower), computing the halving filters four at a time (no faster).

![How one second of sound is spent on the board, as released and now](docs/figures/time_by_stage.svg)

## Folders

The chord recognizer is in `firmware/common/`. It is compiled twice, for the board and for a laptop, and gives the same numbers on both. The rest makes models for it, checks it, scores it and runs it.

| Folder | What it holds | Start with |
|---|---|---|
| [`firmware/common/`](firmware/common/) | The chord recognizer: front end, network and decoder, in C++ | `frontend.h`, `chordformer.h`, `decoder.h` |
| [`firmware/chordformer/`](firmware/chordformer/) | The main program on the Daisy Pod | `chordformer.cpp` |
| [`firmware/chordformer_256k/`](firmware/chordformer_256k/) | The 256 KB program | `chordformer_256k.cpp` |
| [`firmware/stream_live/`](firmware/stream_live/) | The streaming program | `stream_live.cpp` |
| [`tools/make_models/`](tools/make_models/) | Makes a model file: prune, train, shrink, write | `distill.py`, `export_model.py` |
| [`tools/board/`](tools/board/) | Talks to the board over USB and compares it with the laptop | `board_check.py` |
| [`tools/laptop/`](tools/laptop/) | Runs the board's code on a laptop | `run_clips.cpp` |
| [`tools/score/`](tools/score/) | Measures accuracy on a dataset | `evaluate.py` |
| [`tools/app/`](tools/app/) | The app that `./chords` opens | `server.py` |
| [`eval/results/`](eval/results/) | The results files behind the scores and the timings | `frontier.csv`, `models_scored.csv` |
| [`models/`](models/) | Model files. Five are in git | `README.md` |
| [`docs/`](docs/) | Documents, and [how to set up](docs/setup.md) | [Read more](#read-more) |

`tools/flash.sh` puts a program and a model on the board, and `tools/README.md` lists every file in `tools/`. `chords` is the command that opens the app, and `reproduce` the one that [reproduces the results](#reproduce-the-results). Each folder in `firmware/` and `tools/` has a README that says what its files do. Five model files are in the repository: TinyChord-6.4MB, TinyChord-0.68MB, TinyChord-0.17MB, the model of TinyChord-256KB-5s and TinyChord-0.38MB-stream. ChordFormer's own weights are not, because they came without permission to pass them on. [`models/README.md`](models/README.md) lists every model and how to read its name.

![The same code is compiled for the board and the laptop, and both read one model file](docs/figures/repo_map.svg)

## Run it

`./chords --setup` gets a clone ready, once. The app needs Python 3.11 with the packages of `requirements.txt`, ffmpeg and a C++ compiler. On a Mac with Homebrew, setup installs what is missing; elsewhere it says what is missing and stops. It ends with a check: it makes a test chord and has the model name it. No board is needed: the model runs on your computer, in the board's code compiled for it. Five models come with the repository. It has only been run on a Mac. [docs/setup.md](docs/setup.md) explains the same steps by hand, flashing the board, and scoring a dataset.

```
./chords --setup          once after cloning: install what the app needs and check it
./chords                  open the app in a browser
./chords song.wav         open it with the chords of a sound file
./chords --live           open it listening to the board
./chords --stream         open it with the laptop's live sessions streaming
```

![The app's Live screen: the chord sounding now, its notes on a keyboard, the last 45 seconds of chords and the input level](docs/figures/app.png)

The app is a text screen worked with the keys. The picture was drawn by [`tools/app/look.py`](tools/app/look.py), which shows the page with no board behind it, so the chords in it are made up.

## Reproduce the results

```
./reproduce
```

One command, with no board. It gets the clone ready if `./chords --setup` has not been run, and then takes under a minute. It does two things:

1. It makes a test sound of 24 chords and has every model in git name them on your computer, in the board's code compiled for it, at the clip lengths of the accuracy table. This checks that the models run on your computer. It is not a score: the sound is plain tones, not music.
2. It works out the two tables of scores under [From ChordFormer to TinyChord](#from-chordformer-to-tinychord) again, from the results files in [`eval/results/`](eval/results/), which hold one row for each recording. It says where a number is not the README's.

It prints both and writes them to `eval/own/reproduce/results.md`. [`tools/reproduce.py`](tools/reproduce.py) is the code.

A clone cannot do the rest. To score a dataset from its audio takes the datasets' audio and two folders that are not public, and to time the board takes a Daisy Pod. [docs/setup.md](docs/setup.md) has the command for each.

## How we checked it

The board and the laptop run the same code. Tools compare them frame by frame. The board ran all 20 hours of JSIR once, and named the same chord as the laptop on every frame, 3,161,998 of them. So we compute accuracy on a laptop, which is 40 to 60 times faster on one core, and measure time on the board. The streaming program was compared the same way on four minutes of sound: the same fingerprint of the scores over 2,580 steps, and the same chord lines.

We chose our settings on jazz charts rendered to audio and on guitar recordings, and not on JSIR. But until 23 November 2026 we also scored JSIR while we were still trying designs, including for the model on the board. Since then each model has been fixed first and then scored on JSIR once, with the expected score written down beforehand. Three of the 20 charts used for training share 13 to 26 chord changes in a row with a tune in JSIR.

The accuracy table mixes two ways of decoding. The 45.3 / 32.4 and the laptop rows are decoded a whole recording at a time, and the TinyChord rows a clip at a time, as the board has to. Decoded the first way, TinyChord-6.4MB-80s scores 48.5 / 36.9.

## Read more

[`docs/`](docs/) has two documents and the setup page.

- [The guide](docs/team.pdf): the whole system in order, from the sound to the chord name, with each technique we used and what it bought.
- [The results](docs/results.pdf): every model at every clip length, on every dataset, in tables and graphs.
- [Setting up](docs/setup.md): the app, the board, the tools, and what each needs.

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
