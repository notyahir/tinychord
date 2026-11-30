<div class="titleblock">
<p class="title">How TinyChord Works</p>
<p class="subtitle">A guide to the repository and its code</p>
<p class="byline">TinyChord project, MIT 6.5940 (TinyML and Efficient AI Computing), Fall 2026</p>
<p class="date">30 November 2026</p>
</div>

<div class="abstract">
<p class="head">Abstract</p>

TinyChord runs ChordFormer, a transformer that names the chords in a recording, on a Daisy Pod, a microcontroller board with a 480 MHz processor. This guide explains how the repository does it. The whole job, from sound to chord names, is written once in C++ and compiled twice: for the board, where it is the product, and for a laptop, where it is the measuring instrument. Both read the same model file and must produce the same bits at every stage, which is what lets an accuracy computed on the laptop stand for the board. The guide follows one clip of sound through the code, then explains how the arithmetic was made exact, how the model was made fast enough, small enough and more accurate, and where every file in the repository fits. As released, the model needed 2.10 s of board time for one second of sound, for its network alone. The model on the board now needs 0.37 s for the whole job, and it scores higher on the jazz test set.
</div>

<div class="note">
Written by Claude (Claude Code) from the code as it stood on that day. The code it describes was also written and run by Claude, directed by Yahir Hernandez, who typed two of the first programs and has not yet reviewed the rest.
</div>

<!-- contents -->

# The idea {#sec:idea}

A chord recognizer listens to music and writes down its harmony over time: F minor seventh for the first two seconds, B-flat seventh after that, and so on. ChordFormer [4] is a published model that does this with a Conformer [3], a network that mixes convolution with attention, and it is the model that the thesis behind this project studies on jazz. A laptop runs it easily. TinyChord asks whether a microcontroller can: a Daisy Pod, which is an STM32H750 processor at 480 MHz with 64 MB of external memory, an audio codec and a USB port.

It can. ChordFormer was released as five trained models, which the project calls folds 0 to 4. As released, fold 0 needed 2.10 s of board time for every second of sound, for its network alone, with a laptop preparing its input. The model on the board now does the whole job, from sound to chord names, in 0.37 s, and it scores higher on the jazz test set than the model it started from (@tab:result). This guide explains how the repository gets there, and where everything in it is.

**One job, two machines.** The repository rests on one decision. The job is written once, in C++, in `firmware/common/`, and compiled twice (@fig:map). Compiled for the board, it is the product. Compiled for the laptop, it is a measuring instrument, about 50 times faster, which is what makes it possible to score a test set of 20 hours. Both builds read the same model file, and both must produce the same bits at every stage. Each stage prints a 32-bit fingerprint of its numbers, and the tools compare them. That agreement is the reason an accuracy computed on the laptop stands for the board.

Everything else in the repository is one of four things: a tool that prepares a model, a tool that checks the board against the laptop, a tool that scores a dataset, or a record of what was measured.

::: {.figure #fig:map}
![](../figures/repo_map.svg)

Caption: The whole repository in one picture. The job is written once (top) and compiled for two machines (middle). Both read one model file, which Python tools make from the released models (bottom). The tools in the centre compare what the two machines give and score it.
:::

**Conventions.** Every number in this guide names its machine. A *time* is measured on the board, in seconds of board time for one second of sound, so anything below 1 is faster than real time. An *accuracy* over a dataset is computed on the laptop, with the board's code, and is given as two percentages from the thesis's own scorer, `maj_or_min` / `true_sevenths`: the first asks for the right root and the right kind of third, the second also for the fifth and the seventh (@sec:score). JSIR [7] is the jazz test set. A ± is one standard error of a paired difference over recordings.

::: {.table #tab:result}
Caption: The result. Times are measured on the board. Accuracy is JSIR `maj_or_min` / `true_sevenths`, computed on the laptop with the board's code and decoded clip by clip, as the board decodes. Sizes are the network's weights: 24.5 MB is the released file, and 6.38 MB is the same model rounded to 8 bits, which is what the 2.10 s was measured with. A model file also holds a chord table and a test clip (@sec:file).

|                              | As released                   | Now                              |
|:-----------------------------|:------------------------------|:---------------------------------|
| Board time for 1 s of sound  | 2.10 s, the network alone     | 0.37 s, sound to chord names     |
| JSIR accuracy                | 45.3 / 32.4                   | 48.4 / 36.9                      |
| Network weights              | 24.5 MB of floats, 6.38 MB in 8 bits | 6.38 MB on the board, 0.17 MB at the smallest |
| Memory for one 80 s clip     | not measured                  | 17.6 MB of external RAM          |
:::

**Datasets.** Three datasets are used, and each has one part (@tab:datasets). Every setting is chosen on the two selection sets. JSIR is never trained on and nothing is chosen on it. It is read once for a candidate that is already fixed, with a prediction written down first, and every such read is logged.

::: {.table .firstcol #tab:datasets}
Caption: The datasets and the part each plays. The two sets marked for choosing are the selection sets.

| Dataset                               | What it is                                    | Its part                                                    |
|:-------------------------------------------|:-----------------------------------------------|:------------------------------------------------------|
| JSIR [7]                              | 210 jazz recordings, 20 hours                 | The test set                                                |
| iReal, half `ireal_fit`               | 20 rendered jazz tunes                        | Pruning measures on it, and teaching learns from its audio  |
| iReal, half `ireal_held`              | 20 rendered jazz tunes                        | Choosing                                                    |
| GuitarSet [8], players 0 to 3         | One acoustic guitar: 240 takes                | Teaching audio                                              |
| GuitarSet, players 4 and 5            | 60 accompaniment takes                        | Choosing                                                    |
:::

# One clip, from sound to chord names {#sec:clip}

The board works on one stretch of sound at a time, called a *clip*. A clip is at most 80 s for a model that reads every frame of its input, and up to 320 s for a model that reads every fourth frame, as the model on the board does. A clip passes through three steps: the front end, the network and the decoder.

## Hearing {#sec:hearing}

The codec delivers 48,000 samples a second, and the front end expects 22,050, the rate ChordFormer's input is defined at. The ratio is 147/320, so the resampler (`Resample` in `frontend.h`) keeps the latest 24 input samples and applies one of 147 short filters to them, chosen by where the next output sample falls between two input samples. Its output is stored as 16-bit whole numbers. That is deliberate: a clip's result then depends only on samples that can be sent back to the laptop and compared (@sec:check).

## The front end {#sec:frontend}

The front end turns sound into a picture of which pitches sound when: a constant-Q spectrogram. Its bins are spaced evenly in pitch, not in frequency. Bin $b$ is centred on

$$
f_b = f_0 \cdot 2^{\,b/36}, \qquad b = 0, \dots, 287,
$$ {#eq:bins}

with $f_0 = 23.1$ Hz, the note F♯0, so that there are three bins to a semitone and 36 to an octave. One column of 288 bins, a *frame*, is computed for every 512 samples, which makes 43 frames a second.

The difficulty is at the bottom of the range. To tell apart two bins a third of a semitone from each other, a transform has to see a fixed number of periods of the note, and at 23 Hz that takes about three seconds of sound. One transform that long, 43 times a second, is far too much work for the board. The front end does what librosa's `hybrid_cqt` does instead (@fig:frontend). It follows eight copies of the sound: the audio itself, and the audio with its sample rate halved once, twice, and so on, seven times. The top 50 bins come from one 1,024-point FFT of the audio. Each octave below comes from one 512-point FFT of the next copy down. Halving the rate doubles the time that 512 samples span, so every FFT stays small, while the lowest copy, at 172 samples a second, still sees three seconds.

::: {.figure .narrow #fig:frontend}
![](../figures/front_end_signals.svg)

Caption: The front end's eight copies of the sound and the bins each one gives. Halving the sample rate once per octave keeps every FFT small.
:::

Each halving is one fixed filter of 95 taps, and each bin is a weighted sum of a few FFT bins. Both sets of numbers are librosa's own: `tools/export_frontend.py` reads them out of librosa and writes `frontend_tables.h`, a file that is never edited by hand. The code takes the sound one sample at a time (`Push`). Whenever a copy has the samples one frame needs, that frame's bins are computed, and after every second sample the copy below receives its next one. The work is therefore spread evenly over the clip, and only the finished picture is kept.

When the clip ends (`FinishClip`), the magnitudes $M_{t,b}$ become decibels below the loudest value $P$ of the clip, with a floor at $-80$:

$$
F_{t,b} = \max\Bigl( 20\,\log_{10}\,\max\bigl(M_{t,b},\,10^{-5}\bigr) \;-\; 20\,\log_{10}\,\max\bigl(P,\,0.1\bigr),\;\; {-80} \Bigr).
$$ {#eq:db}

The $0.1$ is a quiet mark. Without it a silent clip would be measured against its own noise, the noise would fill the picture, and the network would name chords in it.

Two things differ from the features the thesis uses. The loudest value is the clip's own and not the whole recording's, and librosa's estimate of the recording's tuning is left out, because both need the whole recording before the first bin can be computed. Neither costs accuracy on the selection sets (the whole model on 40 s clips; laptop), and the features are within 0.007 dB of librosa's. The resampler described above is not part of the reported accuracies: for scoring, librosa makes the 22,050 Hz audio, and the board's front end starts from that. Its effect was measured apart, with the whole model on 40 s clips fed 48,000 Hz audio through the board's resampler: $+0.21 \pm 0.26$ points of `maj_or_min` on held-out iReal and $+0.03 \pm 0.05$ on GuitarSet, so no difference beyond the error (laptop).

The network reads 252 of the 288 bins, starting at bin 18, the note C1. The 18 spare bins on each side are put to use in @sec:shifts.

## The network {#sec:network}

ChordFormer's network is four identical blocks followed by an output layer. Its working state is a *stream* of 256 numbers for each frame (the residual stream), $x_t \in \mathbb{R}^{256}$: the frame's 252 bins and 4 zeros to begin with. A block reads the stream four times and adds a result back each time (@fig:block):

$$
\begin{aligned}
x &\leftarrow x + \tfrac{1}{2}\,\mathrm{FF}_1(x), \\
x &\leftarrow x + \mathrm{Conv}(x), \\
x &\leftarrow x + \mathrm{Att}(x), \\
x &\leftarrow \mathrm{LN}\bigl(x + \tfrac{1}{2}\,\mathrm{FF}_2(x)\bigr).
\end{aligned}
$$ {#eq:block}

Every module first normalises the frame it reads. $\mathrm{LN}$ subtracts the frame's mean, divides by its spread, and applies one weight and one bias to each of the 256 numbers.

::: {.figure #fig:block}
![](../figures/one_block.svg)

Caption: One block of the network. Each module reads the stream, computes its result and adds it back. The colours are those of @fig:time.
:::

**Feed-forward** works on one frame at a time. It widens the 256 numbers to 1,024 hidden units, passes them through $\mathrm{SiLU}(u) = u / (1 + e^{-u})$, and brings them back:

$$
\mathrm{FF}(x_t) = W_2\,\mathrm{SiLU}\bigl(W_1\,\mathrm{LN}(x_t) + b_1\bigr) + b_2 .
$$ {#eq:ff}

There are two in every block, and together the eight hold 69% of the model's 6.05 million weights.

**Convolution** is the only module that looks at neighbouring frames in a fixed way. One matrix makes two numbers for each of 256 channels, $u_t = W_{\mathrm{in}}\,\mathrm{LN}(x_t)$, and the second gates the first. Each channel $c$ is then filtered along time by its own 31 taps, which span 0.72 s:

$$
g_{t,c} = u_{t,c}\;\sigma(u_{t,c+256}), \qquad d_{t,c} = \beta_c + \sum_{i=-15}^{15} w_{c,i}\; g_{t+i,\,c} ,
$$ {#eq:conv}

where $\sigma$ is the logistic function. The result is normalised with one mean and one variance taken over every channel and every frame of the clip, passed through SiLU, and mixed back to 256 numbers by a second matrix.

**Attention** lets every frame look at every other frame of the clip. One matrix gives each frame a query $q_t$, a key $k_t$ and a value $v_t$, each of 256 numbers, cut into 16 heads of 16 numbers. Within a head, frame $t$ weighs every frame $s$ by how well its query matches that frame's key, and takes the weighted mix of the values:

$$
a_{t,s} = \frac{q_t \cdot k_s}{\sqrt{16}}, \qquad
w_{t,s} = \frac{e^{a_{t,s}}}{\sum_{r} e^{a_{t,r}}}, \qquad
o_t = \sum_{s} w_{t,s}\, v_s .
$$ {#eq:attention}

A last matrix mixes the 16 heads' results back to 256 numbers. This attention has no notion of position: it matches by content alone. Its cost grows with the square of the clip's length, which @sec:fast comes back to.

After the fourth block, the output layer turns each frame's 256 numbers into 100 scores in six groups: root and triad (73 classes: "no chord", and 12 roots for each of 6 kinds of triad), bass note (13), and the seventh, ninth, eleventh and thirteenth (4, 4, 3 and 3).

Three things make a frame's answer depend on the rest of its clip: attention, the convolution's clip-wide normalisation, and the front end's loudest value. That is why the length of a clip matters for accuracy and not only for speed.

## The decoder {#sec:decoder}

The network answers frame by frame, and its answers flicker. The decoder (`decoder.h`, a port of ChordFormer's own) turns them into one steady chord per frame. A softmax over each group gives log-probabilities $\ell_{t,h}$. A table lists the 301 chords the decoder may choose, and for each chord $c$ the class $c_h$ it wants from each group $h$ that has a say, a set written $H(c)$. A chord's fit to a frame is the sum over those groups,

$$
\mathrm{fit}_t(c) = \sum_{h \in H(c)} \ell_{t,h}(c_h) .
$$ {#eq:fit}

The decoder then finds the path of chords with the best total fit, where staying on a chord is free and every switch costs a fixed penalty $\lambda$. If $D_t(c)$ is the best total of any path that ends on chord $c$ at frame $t$,

$$
D_t(c) = \mathrm{fit}_t(c) + \max\Bigl( D_{t-1}(c),\;\; \max_{c'}\, D_{t-1}(c') - \lambda \Bigr).
$$ {#eq:viterbi}

The first frame is always "no chord", as in the original. The penalty is $\lambda = 30$ for a model that reads every frame and $30/N$ for one that reads every $N$-th frame, since each of its frames stands for $N$. A new chord has to fit clearly better, for long enough, before the decoder moves to it.

Because the penalty is the same for every pair of chords, the inner maximum is one number per frame: the best path so far, on whichever chord it ends. Each frame therefore costs 301 steps and not $301^2$, and the decoder takes about a thousandth of the clip's length on the board. The chords are printed as segments: start, end, name.

# Arithmetic the two machines agree on {#sec:arith}

Almost all of the network's work is multiplying frames by big matrices: 6.05 million weights in all. This section explains how those multiplies are done on whole numbers (integers: the weights are quantized), and how the rest of the arithmetic was made to give the same bits on the board and on the laptop.

## One matrix on whole numbers {#sec:linear}

A matrix $W$ is stored as 8-bit whole numbers with one scale for each row [6]. Row $r$ keeps $q_{rj} \in \{-127, \dots, 127\}$ and a float $s_r$, chosen so that the row's largest weight uses the last level:

$$
W_{rj} \approx s_r\, q_{rj}, \qquad s_r = \frac{\max_j |W_{rj}|}{127} .
$$ {#eq:weights}

One scale per row, and not one per matrix, keeps a row of small weights from being crushed by one large row elsewhere. The input is handled the same way, but on the spot. For each frame, `ApplyMatrix` finds the largest value $m = \max_j |x_j|$ and rounds the frame to 14 bits, $\hat{x}_j = \operatorname{round}(8191\, x_j / m)$. The products are summed in whole numbers and turned back into a float at the end (@fig:layer):

$$
y_r = \frac{s_r\, m}{8191} \, \sum_{j} q_{rj}\, \hat{x}_j \; + \; b_r .
$$ {#eq:linear}

The sum fits in 32 bits with room to spare: a matrix has at most 1,024 columns, and $127 \cdot 8191 \cdot 1024 < 2^{31}$.

::: {.figure .narrow #fig:layer}
![](../figures/one_layer.svg)

Caption: How one matrix is applied (`ApplyMatrix`). Only the multiply itself runs on whole numbers. What flows between layers stays a float.
:::

Three things follow from this arrangement. It needs no calibration data, because each frame brings its own scale, measured when it arrives; only the weights are rounded ahead of time. It is fast: the processor has an instruction, SMLAD, that multiplies two pairs of 16-bit numbers and adds both products to a running sum, and a real layer measured 3.7 processor cycles per multiply this way against 5.7 with float inputs (board). And four frames go through a matrix in one pass, so the weights are read from slow memory once for all four, which took the test clip from 24.6 s to 15.9 s (board). Rounding the weights to 8 bits costs nothing measurable: 45.32 against 45.34 `maj_or_min` on JSIR (laptop).

## Fewer bits, the same sums {#sec:bits}

The smaller models store 4-bit weights, $q \in \{-7, \dots, 7\}$, two to a byte. The multiply does not unpack them into another format. Masking a word of four bytes to their high halves leaves four weights laid out exactly like 8-bit ones, each 16 times its value, and shifting the word left by four bits first gives the other four. Every sum comes out exactly 16 times the unpacked sum, and the file stores each row's scale divided by 16 to cancel it. Multiplying or dividing a float by 16 changes only its exponent, so the result is the same, to the last bit, as if the weights had been stored one to a byte. The smallest models use 3-bit weights in the same way, 32 columns to three words, with a factor of 32.

## The same bits on both machines {#sec:exact}

Whole-number arithmetic cannot round differently on two machines. Floating point can, and the parts of the network between the big multiplies are floating point. Three sources of difference are closed off.

1. **Merged multiply-adds.** A compiler may merge $a \cdot b + c$ into one step that rounds once instead of twice, and each compiler picks its own places. Both builds forbid it (`-ffp-contract=off`), and where the merged step is wanted for speed the code asks for it by name.
2. **The math library.** The board's and the laptop's `exp` and `log` differ in the last bit. Both are written out in `chordformer.h` (`ExpOfNegative`, `LogOf`), from a power of two and a short series.
3. **Rounding to whole numbers** is written out as well (`RoundToInt`).

To check the result without sending megabytes back over USB, both machines print a 32-bit fingerprint of their numbers at eight points: the features, the stream after each of the four blocks, the scores, the log-probabilities and the chords. The fingerprint starts from $h = 2166136261$ and takes in one byte $d$ at a time,

$$
h \leftarrow (h \oplus d) \cdot 16777619 \bmod 2^{32} ,
$$ {#eq:fnv}

so one differing bit anywhere changes it. When two fingerprints differ, the first stage at which they differ says where to look.

## What the agreement buys {#sec:buys}

The laptop runs the board's code about 50 times faster than the board does (40 to 57 in three runs of the same four clips). JSIR is 20 hours of audio: about 7 minutes on the laptop and 7.2 hours of computing on the board (8.2 hours with sending the clips; the one run of it took 8 hours and 49 minutes). So the roles are fixed throughout the repository:

- a **time** is measured on the board;
- an **accuracy** over a dataset is computed on the laptop, with the board's code;
- and the two are tied together by running the same clips on both and comparing every frame.

The comparison has been made at full scale once. Every 80 s clip of all 210 JSIR recordings was run on the board itself, overnight, and the board named the laptop's chord on 3,161,998 of 3,161,998 frames.

# Making it fast enough {#sec:fast}

## Where the time went {#sec:cost}

Timing the model as released on clips of 5, 10, 15 and 20 s gives a simple law for the board's network time on a clip of $n$ frames:

$$
T(n) \approx a\,n + b\,n\,K, \qquad K = \lceil n / P \rceil ,
$$ {#eq:cost}

with $a = 24.5$ ms, $b = 28$ µs and $P = 1$ (board; it fits the twelve clips timed to within 0.3%). The first term is everything that is done once per frame. The second is attention: each of the $n$ frames is matched against $K$ keys, and as released every frame is its own key.

Real time means $T(n) \le 23.2\ \mathrm{ms} \cdot n$, since a frame lasts 23.2 ms. The law says two things. Attention's share grows with the length of the clip, so that at 20 s the model needs 2.10 s for a second of sound. And the first term alone is already slower than real time, so no clip is short enough: the work per frame has to come down as well. @fig:time shows where the time went, and @tab:steps the path.

::: {.figure .narrow #fig:time}
![](../figures/time_by_stage.svg)

Caption: Where one second of sound goes on the board, stage by stage, for the model as released and for the model on the board now. Measured on the board on four clips each. Drawn by `figures/guide.py` from two results files of `tools/board_check.py`.
:::

::: {.table #tab:steps}
Caption: The path from the model as released to the model on the board. Times are board seconds for one second of sound, measured on the day of each step. Accuracy is JSIR `maj_or_min` / `true_sevenths`, computed on the laptop and decoded once per recording. In rows 0 to 2 a laptop still computed the network's input. Row 7 is the model on the board. @tab:result gives it 0.37 and 48.4 because it was timed again on the present program and is decoded there clip by clip.

|   | Step                                                              | Network alone | Sound to chords | JSIR        |
|--:|:-----------------------------------------------------------|-------------:|----------------:|:---------------|
| 0 | As released: the whole model, 20 s clips                          | 2.10          |                      | 45.3 / 32.4 |
| 1 | 80 s clips, with keys shared by groups of 8 frames                | 1.59          |                      | 47.8 / 35.3 |
| 2 | 75% of the feed-forward units removed                             | 1.07          |                      | 47.5 / 34.4 |
| 3 | Attention on 16-bit whole numbers; the front end on the board     | 0.75          | 0.82                 | 47.9 / 35.3 |
| 4 | Half the heads and a quarter of the channels removed              | 0.52          | 0.59                 | 47.2 / 35.4 |
| 5 | Keys shared by groups of 16 frames                                | 0.45          | 0.53                 | 47.0 / 34.7 |
| 6 | A new start: the whole model, reading every 4th frame             | 0.28          | 0.36                 | 47.4 / 34.4 |
| 7 | That model, taught by the five released models                    | 0.28          | 0.36                 | 48.5 / 36.9 |
| 8 | Optional: three runs per clip a semitone apart, averaged          | 0.85          | 0.92                 | 49.3 / 37.7 |
:::

Rows 1 to 6 and row 8 needed no training. Row 6 is a fresh start and not a continuation: a model that reads every fourth frame does a quarter of the work, so nothing has to be removed from it. Row 7, the model on the board, is that model after the teaching step (knowledge distillation, @sec:teach). The rest of this section explains rows 1, 3 and 6, and @sec:small explains rows 2 and 4, which are structured pruning.

## Longer clips, with grouped keys {#sec:keys}

Longer clips score higher, because the network hears more of the tune, and with plain attention they cost more per second, as @eq:cost says. Grouped keys (average pooling of the keys and values) break that link (@fig:keys). Every $P$ neighbouring frames share one key and one value, the average of their own, while every frame keeps its own query:

$$
\bar{k}_g = \frac{1}{P} \sum_{s \in g} k_s, \qquad \bar{v}_g = \frac{1}{P} \sum_{s \in g} v_s .
$$ {#eq:pool}

Each frame still gets its own answer, but it now looks at $n/P$ keys and not $n$. For an 80 s clip of 3,445 frames, groups of 16 cut the matches per head from 11.9 million to 0.74 million. It is safe because this attention matches by content, and neighbouring frames of one chord have nearly the same key. Measured on JSIR, groups of 8 cost nothing in `maj_or_min` and groups of 16 cost $0.2 \pm 0.1$ points; groups of 32 start to cost, 1.6 points of `root`, the score for the root alone, on held-out iReal (laptop).

::: {.figure .narrow #fig:keys}
![](../figures/grouped_keys.svg)

Caption: Attention with grouped keys. Queries stay one per frame, so every frame still gets its own answer.
:::

In the code this is the argument `pool` of `RunModel`, and `--pool` in the tools. The model on the board reads every fourth frame and shares a key between four of the frames it reads, so one key stands for 16 frames of sound.

## Attention on whole numbers {#sec:attention16}

`AddAttention16` computes the same attention arranged for the board. Keys and queries are scaled to 14 bits and values to 15, as in @eq:linear, so the match between a query and a key is 16 products done by eight SMLAD instructions. The exponential comes from a table. If $a^{*}$ is the frame's best match, a key whose match lies $\Delta = a^{*} - a$ below it gets the weight

$$
w \approx 32767 \cdot 2^{-s/1024}, \qquad s = \bigl\lfloor 1024\, \Delta \,/\, \ln\,2 \bigr\rfloor ,
$$ {#eq:power}

which is $32767\,e^{-\Delta}$ taken in 1,024 steps for each halving: one table entry and a shift. A key more than 15 halvings down gets no weight at all, where the float version would give it less than one part in 32,768. The head's result is the weighted sum of the values over the sum of the weights, as before.

This changes accuracy by 0.00 on held-out iReal and GuitarSet (laptop), and it halves attention's time on the board, from 9.84 to 5.01 ms per frame on 40 s clips.

## Reading every fourth frame {#sec:every4}

The largest single step is to give the network fewer frames. Chords change slowly next to 43 frames a second, so the model reads only every fourth frame of the front end's picture and does a quarter of the work everywhere. Almost nothing in the network knows about time, so almost nothing has to change. The exception is the convolution's filter. Its 31 taps span 0.72 s, and shown every fourth frame the same 31 taps would span 2.9 s. Left alone, that costs 29 points of the MIREX major/minor score on held-out iReal (laptop).

The fix is to fold the filter (@fig:fold). The new taps sit four old frames apart, and each is the sum of the old taps within four frames of it, weighted by how near they are:

$$
\tilde{w}_{j} = \sum_{i=-15}^{15} w_i \, \max\Bigl( 0,\; 1 - \frac{|\,i - N j\,|}{N} \Bigr), \qquad N = 4 .
$$ {#eq:fold}

This is exactly what the old filter would do to frames drawn in by straight lines between the ones the model now reads. The 31 taps become 9, and every old tap's weight ends up somewhere, so the filter's overall gain is unchanged. Three numbers travel with the change: the model file records that the model reads every fourth frame, the decoder's penalty becomes $30/4$, and the firmware hands the network every fourth frame.

::: {.figure .narrow #fig:fold}
![](../figures/folded_filter.svg)

Caption: Folding a 31-tap filter for a model that reads every fourth frame (`with_folded_kernels` in `tools/prune.py`).
:::

Folding assumes that the stream changes slowly between the frames that are kept. At every fourth frame, 93 ms apart, the folded model is within a point of the same model reading every frame: $-0.1 \pm 0.6$ on held-out iReal, $-0.7 \pm 0.2$ on GuitarSet and $-0.5 \pm 0.1$ on JSIR, in `maj_or_min` (laptop). At every eighth frame a model loses about two points, which is where this stops.

# Making it smaller {#sec:small}

The model on the board keeps every part of the network. The repository also holds a family of smaller ones, down to 0.17 MB, made by three means that combine: structured pruning, low-rank factorization, and fewer bits for each weight.

## Removing parts, then refitting {#sec:prune}

Every module has the same shape at its end: some hidden numbers $h$, and a last matrix that turns them into what the module adds to the stream, $y = W h + b$. The hidden numbers are a feed-forward unit's output, a convolution channel's, or the 16 numbers of an attention head. Removing a part removes its hidden numbers, the columns of $W$ that read them, and everything that existed only to compute them.

What makes this work without training is the refit (`refit` in `tools/prune.py`). If $K$ is the set of hidden numbers that are kept, the best last matrix for them, in the least-squares sense over real audio, is

$$
\hat{W} = W\, C_{\cdot K}\, C_{KK}^{-1}, \qquad \hat{b} = b + W\mu - \hat{W}\mu_K ,
$$ {#eq:refit}

where $\mu$ and $C$ are the mean and the covariance of $h$, with a little added to the diagonal of $C$ to keep the fit steady. The kept numbers are asked to cover for the ones removed, and they can, because the hidden numbers repeat each other: 90% of a module's output lies in 3 to 32 of its 256 directions. The fit needs only $\mu$ and $C$, which are measured once, on 20 iReal tunes (183,385 frames), with no labels and no gradients.

Which parts go is decided in the same spirit: remove the part that would be missed least once the others are refitted, update, and look again (`removal_order`). The refit matters more than the order. With 75% of the feed-forward units removed, the model is level with the whole one on held-out iReal with the refit ($+0.2 \pm 0.4$ `maj_or_min`) and a point below it without ($-1.0 \pm 0.7$; laptop).

## Low-rank pairs {#sec:lowrank}

A big matrix can also be replaced by two thin ones: down to $r$ numbers, then up again. The $r$ directions kept are the ones in which the matrix's output actually varies on real audio. With $C$ now the covariance of the matrix's input, they are the top $r$ eigenvectors $U_r$ of $W C W^{\top}$, and

$$
W \approx U_r \bigl( U_r^{\top} W \bigr) .
$$ {#eq:lowrank}

A $256 \times 1024$ matrix at rank 32 shrinks from 262,144 weights to 40,960. After teaching, the full-width model holds its accuracy at rank 32, while rank 16 costs 2 to 7 points (laptop).

## Fewer bits {#sec:fewer}

Weights can be stored in 4 or 3 bits (@sec:bits), and the floats that go with them (scales, biases, norms) in 16 bits. A model that will be stored in fewer bits is taught with its weights already rounded that way (@sec:teach), so that the rounding costs little.

## What it buys {#sec:frontier}

@tab:models lists the models worth knowing, and @fig:frontier places every model timed on the board by its size and its accuracy. Removing parts buys more speed than factoring matrices. Fitting the board's time against what each model contains shows why: after the multiplies themselves, the costs that remain are per hidden unit (148 cycles), per convolution channel (589) and per attention head and key (about 100), and a low-rank model at full width still pays all of them at every frame (board).

::: {.table .tight #tab:models}
Caption: The models worth knowing. Board time is sound to chord names on 80 s clips (first row: the network alone, 20 s clips). Size is the network's weights. JSIR is `maj_or_min` / `true_sevenths`, on the laptop. @sec:file gives the folder names.

| Model                                                          | Size, MB | Board time | JSIR        |
|:---------------------------------------------------------------|---------:|-----------:|:------------|
| As released: fold 0, 8-bit weights                             | 6.38     | 2.10       | 45.3 / 32.4 |
| The model on the board: taught, every 4th frame                | 6.38     | 0.37       | 48.4 / 36.9 |
| (a) Every big matrix at rank 32, packed 4-bit weights          | 0.68     | 0.19       | 47.0 / 36.1 |
| (b) Also removed: 75% of units, 25% of channels, half the heads | 0.39     | 0.14       | 45.3 / 33.1 |
| (c) Also removed: 93.75% of units, 75% of channels and heads   | 0.25     | 0.11       | 43.1 / 29.9 |
| The smallest: (c) at rank 24, 3-bit weights, 9-tap filters     | 0.17     | not timed  | 40.7 / 28.0 |
:::

::: {.figure #fig:frontier}
![](../figures/frontier_size.svg)

Caption: Model size against accuracy on the selection sets, for every model timed on the board (laptop, the board's code; `figures/frontier.py`). The orange line joins the models that nothing smaller beats. Neighbouring points often differ by less than their standard errors, so this ranks point estimates.
:::

# Making it more accurate {#sec:accurate}

## Teaching {#sec:teach}

The thesis's best setup averages five ChordFormer models, which is five times the work. The board can afford one. The teaching step (`tools/distill.py`) is knowledge distillation [5]: it trains that one model to answer the way the five answer together. The five released models, the teacher, run on 5.5 hours of audio in 80 s clips, and their probabilities are averaged. The student, the folded model that reads every fourth frame, is trained to give the same probabilities from its own input. With $\bar{p}_{t,h}$ the teacher's distribution over the classes of group $h$ at frame $t$, and $p_{t,h}$ the student's, the quantity minimised is

$$
L = \sum_{h=1}^{6} \; \frac{1}{T} \sum_{t=1}^{T} \Bigl( - \sum_{i} \bar{p}_{t,h,i} \, \log \, p_{t,h,i} \Bigr) .
$$ {#eq:distill}

Both learn and answer on librosa's features, computed for each clip by itself with no tuning estimate (`cqt_in_db` in `evaluate.py`). The board's own front end is not used in teaching: the student meets it only when it is scored. The student learns the teacher's whole spread of belief, and not one chord name. No chord labels are used at all, and the test set is never read: the audio is 20 iReal tunes in four renders each, and the GuitarSet takes of four of its six players.

Each training step also shows the clips transposed by $-5$ to $+6$ semitones, with the teacher's answer turned to match. Training runs for 12 passes, and the pass that leaves the student closest to the teacher on held-out clips is kept. The teacher takes about 25 minutes to label the audio and the training about 10, on the laptop. A model that will be stored in 4 or 3 bits learns with its weights rounded that way, and the gradient passes the rounding by as if it were not there (a straight-through estimator) [6].

Teaching raised the model's JSIR score by $1.1 \pm 0.2$ points of `maj_or_min` and $2.6 \pm 0.4$ of `true_sevenths`, at no cost in board time (laptop). Before it, the single model was 3.2 points of `maj_or_min` below the five on the same clips, and teaching closes a third of that. Two cautions belong with these numbers. Held-out iReal and GuitarSet players 4 and 5 chose which pass to keep, so the taught model's scores there are a little flattering. And it learned from players 0 to 3, so its GuitarSet score counts only on players 4 and 5.

## Averaging transpositions {#sec:shifts}

The front end computes 18 more bins on each side than the model reads, at three bins to the semitone. Starting the model's window three bins higher makes the music sound one semitone lower to the network, with no audio work at all. So the network can be run $R$ times on one clip, on the input slid by $s_r = 0, -1, +1, -2, \dots$ semitones. Each run's probabilities are turned back (the root or bass note a run names stands for the one $s_r$ semitones above it; the turn is written $\tau$), the runs are averaged, and the decoder runs once:

$$
\bar{p}_t = \frac{1}{R} \sum_{r=1}^{R} \tau_{s_r}\bigl( p^{(r)}_t \bigr) .
$$ {#eq:shifts}

The model does not treat all keys alike, so on jazz the average is better than any one run. Three runs take the model on the board from 48.5 / 36.9 to 49.3 / 37.7 on JSIR (laptop, decoded once per recording) for three times the network's time: 0.92 s for a second of sound, still faster than real time (board).

The same spare bins let the input follow a clip's tuning. Music in tune has its spectral peaks on bins 0, 3, 6 and so on, and music a third of a semitone sharp has them one bin higher. `TuningOf` counts the peaks of every frame by kind of bin, and the model's window starts one bin higher or lower when the count says so. It counts whole numbers, so both machines agree without any care about rounding.

# The model file {#sec:file}

Everything the program needs that is not code is in one file, `models/NAME/data.bin`, written by `tools/export_model.py` and found on the board by `data_file.h`. It has a short header and three parts: the model's weights; the 301 chords the decoder may choose, with the class each wants from each group; and a test clip, which is a short excerpt's features together with PyTorch's answers for it. The board checks itself against that clip every time it starts.

The file describes itself. The header says how many frames apart the model reads. Inside the model part, every module says how many hidden units, channels, heads and filter taps it has, and whether each big matrix is one matrix or a low-rank pair, and `LoadModel` follows what it reads. That is why a pruned, folded or factored model runs with no change to the code. The first four characters of the model part say how it is stored: `TCM` for one matrix each, `TCL` and `TCR` with low-rank pairs, `TCH` with its floats in 16 bits, and a last character for the weights (`3` for one a byte, `4` for two 4-bit weights a byte, `5` for 3-bit weights).

On the board the file is kept apart from the program (@fig:memory), so that changing the code resends about 150 KB in a few seconds and not megabytes of weights.

`models/` holds seven folders, kept from the 106 models made on the way, and a folder's name is its recipe (@tab:names). For example, the folder

::: {.display}
`distilled_prune_75_conv25_heads50_rank32_mrank32_every4_4bit_packed_half`
:::

holds a taught model with 75% of its feed-forward units, 25% of its convolution channels and half its attention heads removed, every big matrix at rank 32, reading every fourth frame, with packed 4-bit weights and 16-bit floats. That is model (b) of @tab:models. Model (a) has the same name without the part that starts with `prune`, and model (c) has `prune_93.75_conv75_heads75` in its place. Two more names matter: `full` is the model as released, and `distilled_every4` is the model on the board, which is never overwritten.

::: {.table #tab:names}
Caption: How to read a model's folder name.

| Part of the name                         | Meaning                                                                                 |
|:-----------------------------------------|:----------------------------------------------------------------------------------------|
| `full`                          | Fold 0 of ChordFormer as released, 8-bit weights, nothing removed                       |
| `prune_75_conv25_heads50`       | 75% of feed-forward units, 25% of convolution channels, 50% of attention heads removed  |
| `rank32`, `mrank32`             | Low-rank pairs: the feed-forward last matrices, and every other big matrix, at rank 32  |
| `every4`                        | Reads every 4th frame, with folded filters                                              |
| `distilled_`                    | Taught by the five released models                                                      |
| `4bit`, `3bit`, `packed`        | Bits per weight, and stored packed                                                      |
| `half`                          | Floats stored in 16 bits                                                                |
| `cut9`, `k9`                    | Filters stored as their middle 9 taps, cut after teaching or before it (a folded filter otherwise keeps 31) |
:::

# The board program {#sec:board}

`firmware/chordformer/chordformer.cpp` is the single source file of the main build, and @fig:memory shows where it keeps things. The program itself runs from the QSPI flash. Reading weights from that flash is slow, so the model is copied into the SDRAM when the board starts. The keys and values of the attention head being worked on, which are read again for every frame, sit in the chip's own fast RAM.

::: {.figure #fig:memory}
![](../figures/memory_map.svg)

Caption: What sits in which of the board's memories, for the main build with the model on the board. Not to scale. The sizes in the SDRAM are how far each buffer was written during one 80 s clip, as the board itself reported (`tinychord:memory`).
:::

At startup the program sets the processor's clock to 480 MHz, finds the data file, copies the model, prints the model's shape, and then checks itself: it runs the stored test clip and compares its scores and its chords with the ones PyTorch gave for it on the laptop. This check runs the float attention with one key for each frame. The 16-bit attention and the grouped keys that the board uses for every clip after that are not covered by it: they are checked against the laptop (@sec:check), and their accuracy is what the scores measure. Then it waits. From that point the laptop drives it with short messages over USB (@tab:messages), and every answer ends with the line `clip done`.


A clip goes through `RunFrontend`, `RunNetwork` and `DecodeAndPrint`, and the board prints the time each stage took, the fingerprints, and the chords as segments. For live chords (`RunLive`) the board never stops listening. An interrupt sets the codec's samples aside while the main loop, again and again, takes the last few seconds of sound, runs them as one clip, and prints that clip's chords. A window of 5 s takes 1.6 s to work out, so the chords follow the sound by about that much (board). A window whose loudest value is below a quiet mark is not run at all: the board's own work reaches its input as a faint hum, and the network would otherwise name that hum as a chord.

`firmware/chordformer_256k` is built from the same code for a small memory, after MCUNet [1, 2]. It keeps every buffer for a 5 s clip in the chip's own RAM and reads the model in place from the flash. With `tiny_ram.h` it uses one arena for all scratch memory, runs attention a piece of the clip at a time, and hands each frame's scores straight to the decoder. It computes the same numbers in 254 KB of RAM, with one thing left outside, the test clip's sound (board).

::: {.table #tab:messages}
Caption: The messages the board takes over USB (`firmware/common/clip_inbox.h`). One number travels with each clip: the group size for the keys, and flags for 16-bit attention, the number of runs to average, following the tuning, and which frames the front end keeps.

| Message                             | What the board does                                                           |
|:------------------------------------|:------------------------------------------------------------------------------|
| `tinychord:clip`                    | Runs a clip sent as features that the laptop computed                         |
| `tinychord:audio`                   | Runs a clip sent as 16-bit audio through its own front end                    |
| `tinychord:record`                  | Records a clip from its line input, then runs it                              |
| `tinychord:live`, `tinychord:stop`  | Listens without a stop and names the chords of the last window, until told to stop. The Pod's two lights show the chord |
| `tinychord:heard`                   | Sends back the audio of the last clip it heard                                |
| `tinychord:memory`                  | Reports the model's checksum, and how far each buffer and the stack were written |
| `tinychord:bench`                   | Times one layer's multiply with its weights in each kind of memory            |
| `tinychord:flash`                   | Restarts into the loader, so that flashing needs no button                    |
:::

While it names chords live, the Pod shows the chord sounding now on its two lights (`firmware/common/chord_lights.h`). Light 1 is the root: the twelve roots go round the colour wheel by fifths, so a ii-V-I steps through three neighbouring colours. Light 2 is the triad, with a short blink for the seventh. `README.md` lists the colours. The audio interrupt sets the six pins a thousand times a second, each colour lit for a share of every eight turns. After any clip the board prints a line with the last chord's colours, and `tools/chord_lights.cpp` prints the same line from the same file on the laptop: the two agreed on the clips tried.

# The laptop's three jobs {#sec:laptop}

The laptop is not part of the device. It prepares models, checks the board, and scores datasets.

## Prepare {#sec:prepare}

A model starts as PyTorch weights and ends as a `data.bin`. `tools/export_model.py` does the last step for any model: it rounds the big matrices and writes the file, with the test clip and PyTorch's answers. `tools/prune.py` removes parts with a refit, folds filters (`--every 4`) and makes low-rank pairs, and then calls the export. `tools/distill.py` teaches a model and calls the export. `tools/reexport.py` writes a taught model again with other storage. `tools/flash.sh` builds the firmware, asks the running program to restart into its loader, sends the data file only if it changed, flashes the program, and shows what the board prints.

## Check {#sec:check}

`tools/board_check.py` sends a clip to the board and runs the same clip through the laptop build of the same code: `tools/run_clips.cpp` for the network and the decoder, and `tools/audio_features.cpp` for the front end. It compares the eight fingerprints and the chord on every frame, and it records each machine's time for each stage and the memory the board reports. `tools/cable_check.py` plays the clip through a cable into the Pod's input instead, and has the board send back the samples it recorded, so that the laptop computes from exactly what the board heard. With `--whole`, `board_check.py` runs an entire dataset on the board.

## Score {#sec:score}

`tools/evaluate.py` cuts every recording of a dataset into clips, predicts the chords with the laptop build of the board's code, and scores them with the thesis repository's own scorer, which is imported and never changed. An accuracy is the mean over recordings of the share of time judged right under a rule. Two rules from the thesis lead every table. `maj_or_min` asks for the right root and the right kind of third on every chord. `true_sevenths` asks for the root, third, fifth and seventh, and is judged where the answer key has a seventh chord and on "no chord". The published MIREX rules stand beside them in every results file.

Results land in predictable places. Predicted chords go to `eval/predictions/`, one file per recording. Scores go to `eval/results/DATASET/SETTING.csv`, one row per recording and model. A setting's name spells out how the recordings were run. The setting the board runs is

::: {.display}
`clips_80s_pool_4_features_board_attention_16_decode_clip`
:::

which means 80 s clips, one key for every 4 frames read, the board's own front end, 16-bit attention, and decoding clip by clip as the board does.

# Using it {#sec:use}

One command opens everything: `./chords` at the root of the repository. It starts a small web server on the laptop and opens its page, a text screen worked with the arrow keys, Enter and Space. *Live* shows the chord sounding now and the last 45 seconds, from the Daisy's own line input (worked out on the Daisy) or from a sound input of the laptop. *Recording* lists the files already worked out, with their chords; a sound file dropped on the screen is added. *System* shows the model, the board, and what the session measured. *Tools* chooses the model: the one chosen becomes the app's, and if the Daisy holds another it is sent there first and the Daisy's check of itself is reported. The mouse-driven page the app had before is one key away on *Tools*; it also plays a file under its waveform and, when the board is plugged in and holds the same model, runs the file on the board too and says on how many frames the two agree. `./chords --live`, `./chords --mic` and `./chords song.wav` open the app already at work, and `./chords --terminal` gives the same in the terminal. `README.md` and `tools/app/README.md` have the details.

# Limits {#sec:limits}

- **The code has not been reviewed by a person.** It was written and run by Claude, directed by Yahir Hernandez, who has not yet reviewed it.
- **A laptop starts each run and reads the answer.** The board computes everything, but at startup it waits until something opens its USB port (read from libDaisy's code, not tried), so on power alone it would do nothing.
- **Accuracy is computed on the laptop.** It stands for the board because the two give the same bits (@sec:buys). That was checked on all of JSIR once, and on fewer clips for the models made after that run.
- **Live chords lag.** A window of 5 s takes 1.6 s to work out (board). Only line-level sound from a laptop has gone into the Pod's input, not an instrument.
- **The taught model's scores on the selection sets are a little flattering** (@sec:teach). JSIR is the score that no choice was made on.
- **The smallest model costs accuracy.** At 0.17 MB it scores 40.7 / 28.0 on JSIR, below the model as released, and it has not been timed in the main build.
- **The 256 KB build holds the clip's sound outside its 254 KB**, so it is not yet a device that listens and computes within 256 KB.
- **Sending a model to the board is slow:** 10 to 15 minutes for 6.4 MB, 3 to 4 times what it took on 22 November 2026. The flash chip on this Daisy Seed itself became slow: timed from the board's own program on 28 November 2026, it takes 0.2 to 0.3 s to erase 4 KB. The laptop, the tools, the bootloader, wear, temperature and the supply voltage were each measured and ruled out. What changed in the chip is not known. What it stores reads back correctly.
- **The model files are not in the repository.** They hold ChordFormer's weights, which were released without a licence to pass them on.

# References {-}

<div class="refs">

1. J. Lin, W.-M. Chen, Y. Lin, J. Cohn, C. Gan, S. Han. MCUNet: Tiny Deep Learning on IoT Devices. NeurIPS 2020.
2. J. Lin, W.-M. Chen, H. Cai, C. Gan, S. Han. MCUNetV2: Memory-Efficient Patch-based Inference for Tiny Deep Learning. NeurIPS 2021.
3. A. Gulati et al. Conformer: Convolution-augmented Transformer for Speech Recognition. Interspeech 2020.
4. M. W. Akram, S. Dettori, V. Colla, G. C. Buttazzo. ChordFormer: A Conformer-Based Architecture for Large-Vocabulary Audio Chord Recognition. arXiv:2502.11840, 2025.
5. G. Hinton, O. Vinyals, J. Dean. Distilling the Knowledge in a Neural Network. arXiv:1503.02531, 2015.
6. B. Jacob et al. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR 2018.
7. S. Lee, D. Jeong. JSIR: An Audio-Aligned, Multi-Task Dataset of Jazz Standard Recordings. arXiv:2610.15356, 2026.
8. Q. Xi, R. M. Bittner, J. Pauwels, X. Ye, J. P. Bello. GuitarSet: A Dataset for Guitar Transcription. ISMIR 2018.

</div>

<!-- appendix -->

# Every folder {#sec:folders}

The repository is TinyChord itself: what is needed to build it, run it, check it and score it, and this guide. Everything else measured and tried on the way (99 more models, every experiment's results and scripts, the dated log, the talk) is kept by the authors in a separate work folder, which is not part of the repository.

"Out of git" means that `.gitignore` names it: it is large, or the tools can make it again.

::: {.table .long .paths #tab:folders}
Caption: Every folder of `tinychord`.

| Path                    | What it holds                                                                                              | Out of git |
|:---------------------------------|:-----------------------------------------------------------------------------------------------|:--------------|
| `chords`                | The one command to use it (@sec:use)                                                                       | no         |
| `NOTICE.txt`            | The licence of the code `decoder.h` is a port of                                                           | no         |
| `firmware/common/`      | The code both machines run: `frontend.h`, `frontend_tables.h`, `chordformer.h`, `decoder.h`, `int8_linear.h`, `data_file.h`, `clip_inbox.h`, `remote_flash.h`, `compare.h`, `tiny_ram.h`, `layer_bench.h`, `chord_lights.h` | no |
| `firmware/chordformer/` | The board program (@sec:board)                                                                             | its `build/` |
| `firmware/chordformer_256k/` | The 256 KB program                                                                                    | its `build/` |
| `tools/`                | 19 Python files, 5 C++ programs that run the board's code on the laptop, `flash.sh`, and the app's page    | no         |
| `models/`               | Seven model folders, 19 MB: the six of @tab:models, and the smallest again with its floats in 32 bits, which is the file the 256 KB program reads | yes |
| `data/guitarset/`       | GuitarSet, downloaded once: 360 takes, 2.1 GB                                                              | yes        |
| `labels/`               | GuitarSet's chords as `.lab` files                                                                         | yes        |
| `eval/results/`         | The 14 results files behind the numbers in this guide and in `README.md`                                   | no         |
| `eval/cache/students/`  | The float weights that four of the models were stored from                                                 | yes        |
| `eval/own/`             | Results of `./chords`                                                                                      | yes        |
| `figures/`              | The diagrams and charts of this guide, with the scripts that draw them                                     | no         |
| `guide/`                | This guide: `guide.md` is its text, and `build.py` makes the PDF from it, with Tectonic                    | what `build.py` makes on the way |
:::

# Every tool {#sec:tools}

All of these are in `tools/`. A Python tool is run from the root of the repository as `$PY -I tools/NAME.py`, where `$PY` is a Python 3.11 with the packages of `requirements.txt`.

::: {.table .long .paths #tab:tools}
Caption: Every file in `tools/`, by the job it does.

| Tool                                      | What it does                                                                        |
|:------------------------------------------|:------------------------------------------------------------------------------------|
| **Prepare a model and put it on the board** |                                                                                   |
| `export_model.py`                         | Writes `data.bin` for any model                                                     |
| `prune.py`                                | Removes parts with a refit, folds filters, makes low-rank pairs                     |
| `distill.py`                              | Teaches a student from the five released models                                     |
| `reexport.py`                             | Writes a taught model again with other storage                                      |
| `export_frontend.py`                      | Writes `frontend_tables.h` from librosa                                             |
| `guitarset_labels.py`                     | Writes GuitarSet's chords as `.lab` files                                           |
| `flash.sh`                                | Builds, flashes and listens                                                         |
| `dfu_send.py`                             | Writes the program or a model to the board's flash, waiting out its slow erases     |
| **Check the board against the laptop**    |                                                                                     |
| `board_check.py`                          | The same clips on both machines: fingerprints, chords, time, memory                 |
| `cable_check.py`                          | Clips played through a cable into the Pod's input                                   |
| `listen.py`                               | Asks the board to record a clip and print its chords                                |
| `layer_bench.py`, `layer_bench.cpp`       | One layer's multiply timed with its weights in four memories                        |
| `run_clips.cpp`                           | The board's network and decoder, built for the laptop                               |
| `audio_features.cpp`                      | The board's front end, built for the laptop                                         |
| `tiny_check.cpp`                          | The 256 KB build's code against the usual code                                      |
| `chord_lights.cpp`                        | What the Pod's two lights show for each chord                                       |
| **Score**                                 |                                                                                     |
| `evaluate.py`                             | Scores a dataset with the board's code                                              |
| `compare.py`                              | Paired differences between models, with their standard errors                       |
| `frontier.py`                             | Size, board time and accuracy of every model timed on the board                     |
| `model_bytes.py`                          | Where a model file's bytes go                                                       |
| **Use it**                                |                                                                                     |
| `app.py`, `app/`                          | The app that `./chords` opens. `app/README.md` lists the page's files               |
| `chords_of.py`                            | The chords of any audio file, in the terminal                                       |
| `chords_live.py`                          | Live chords in the terminal                                                         |
| **Shared**                                |                                                                                     |
| `paths.py`                                | Where this machine keeps the thesis repository and the released ChordFormer         |
:::

# Traps {#sec:needs}

What a machine needs to run this is in `README.md`, under "Setting up another machine". Building this guide also needs pandoc, Tectonic and Chrome.

- `tools/evaluate.py --limit N`, and any run of `board_check.py` or `cable_check.py`, overwrite that setting's results file.
- `tools/flash.sh chordformer` with no `DATA=` in front sends `models/full`, not the model that is on the board. Name the model every time.
- Sending a 6.4 MB model to the board takes 10 to 15 minutes (measured on 25 and 27 November 2026; about 2.5 minutes on 22 November). Do not interrupt it: a cut transfer leaves the board without a model.
- Flash with `tools/flash.sh`, which writes through `tools/dfu_send.py`. `dfu-util` by itself, and libDaisy's `make program-dfu`, stop with an `ERASE_PAGE` error when the board takes more than 5 s over an erase, which it now often does.
- `frontend_tables.h` and this guide's PDF are generated. Change their source and build again.
- One variable per experiment. New models get new names, and `models/distilled_every4` is never overwritten.
