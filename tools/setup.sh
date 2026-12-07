#!/bin/sh
# Sets a clone up so that ./chords runs. Run it as ./chords --setup, once after cloning. Running it again is safe.
#
#   1. Python 3.11, and an environment for it in .venv with the packages the app needs: requirements.txt
#      without torch, which only making models and scoring a dataset need
#   2. a C++ compiler: the app compiles the board's code for this computer each time it starts
#   3. ffmpeg, which reads this computer's sound input
#   4. a check: it makes a test chord and has the model name it on this computer
#
# On a Mac with Homebrew it installs Python 3.11 and ffmpeg if they are missing, and asks macOS for the
# compiler. Anywhere else it says what is missing and stops. It has only been run on a Mac.
here="$(cd "$(dirname "$0")/.." && pwd -P)"
venv="$here/.venv"
say() { printf '%s\n' "$*"; }
stop() { say "$*"; say "Then run ./chords --setup again."; exit 1; }
have() { command -v "$1" > /dev/null 2>&1; }
is311() { [ "$("$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2> /dev/null)" = "3.11" ]; }

# Step 1: Python 3.11 and the packages
if ! is311 "$venv/bin/python"; then
    base=""
    for candidate in python3.11 python3 "$(brew --prefix python@3.11 2> /dev/null)/bin/python3.11"; do
        if is311 "$candidate"; then base="$candidate"; break; fi
    done
    if [ -z "$base" ]; then
        have brew || stop "Python 3.11 is missing. Install it from python.org or with your package manager."
        say "Installing Python 3.11 with Homebrew"
        brew install python@3.11 || exit 1
        base="$(brew --prefix python@3.11)/bin/python3.11"
    fi
    say "Making the environment in .venv"
    "$base" -m venv "$venv" || exit 1
fi
say "Installing the packages of requirements.txt, without torch"
grep -v -e '^#' -e '^torch' "$here/requirements.txt" | "$venv/bin/python" -m pip install --disable-pip-version-check -r /dev/stdin || exit 1

# Step 2: the compiler
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
if ! printf 'int main() { return 0; }\n' | c++ -x c++ -std=c++14 -o "$scratch/empty" - 2> /dev/null; then
    if [ "$(uname)" = "Darwin" ]; then
        xcode-select --install 2> /dev/null
        stop "A C++ compiler is missing. macOS is asking to install its command line tools: let that finish."
    fi
    stop "A C++ compiler is missing. Install one (on Debian or Ubuntu: sudo apt install build-essential)."
fi

# Step 3: ffmpeg
if ! have ffmpeg; then
    have brew || stop "ffmpeg is missing. Install it with your package manager."
    say "Installing ffmpeg with Homebrew"
    brew install ffmpeg || exit 1
fi

# Step 4: the check. Six seconds of a C major chord (C3, C4, E4 and G4, each with five overtones that fall
# off), named by the model ./chords uses when none is given.
[ -f "$here/models/distilled_every4/data.bin" ] || stop "models/distilled_every4/data.bin is missing. It comes with the repository: clone it again."
"$venv/bin/python" -I -B - "$scratch/test_chord.wav" << 'EOF' || exit 1
import sys
import numpy as np
import soundfile
rate = 22050
t = np.arange(6 * rate) / rate
sound = sum(np.sin(2 * np.pi * pitch * k * t) / k for pitch in (130.81, 261.63, 329.63, 392.00) for k in range(1, 7))
soundfile.write(sys.argv[1], 0.2 * sound / np.abs(sound).max(), rate)
EOF
if ! TINYCHORD_PYTHON="$venv/bin/python" "$here/chords" --terminal "$scratch/test_chord.wav" --laptop --no-open --out "$scratch" > "$scratch/said.txt" 2>&1; then
    cat "$scratch/said.txt"
    say "The check did not run: the lines above say why."
    exit 1
fi
if ! grep -q "C:maj" "$scratch/test_chord.lab"; then
    say "The model ran, but did not name the test chord C major. It named:"
    cat "$scratch/test_chord.lab"
    exit 1
fi
say "Check: the model named the test chord, C major."
say "Ready. Run ./chords"
