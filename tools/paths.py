"""Where this machine keeps what TinyChord reads but does not hold.

Three folders and one file, each looked for beside this repository unless a variable names another place:
  TINYCHORD_THESIS     audio_chord_recognition: the scorer, and the audio and labels of JSIR and iReal
  TINYCHORD_RELEASED   ChordFormer as released: its five released copies and its source
  TINYCHORD_TEST_CLIP  a few seconds of audio that tools/make_models/export_model.py puts in every model file as its test clip
  TINYCHORD_WORK       tinychord_work: what is not yet part of this repository, such as the streaming program
                       (firmware/stream_live) and its live chain built for the laptop (stream/cpp/stream_laptop.cpp)
The first three are never written to. In the fourth, tools/flash.sh builds the streaming program when the app puts
it on the board.
"""
import os
from pathlib import Path

# The folder whose models/ and eval/ a tool uses is the one it was started from. absolute() does not follow a
# link, so a second folder that reaches these tools through links keeps its own models and results.
REPO = Path(__file__).absolute().parent.parent
BESIDE = Path(__file__).resolve().parent.parent.parent
THESIS = Path(os.environ.get("TINYCHORD_THESIS", BESIDE / "audio_chord_recognition"))
RELEASED = Path(os.environ.get("TINYCHORD_RELEASED", BESIDE / "harmony_analysis/ai_experiments/ireal_validation/models"))
SOURCE = RELEASED / "runtime_src/chordformer"
TEST_CLIP = Path(os.environ.get("TINYCHORD_TEST_CLIP", RELEASED.parent / "runs/medium_jazz_1_full_first4_v1/input_excerpt.wav"))
WORK = Path(os.environ.get("TINYCHORD_WORK", BESIDE / "tinychord_work"))
