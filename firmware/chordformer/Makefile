# The whole ChordFormer network on the board.
TARGET = chordformer

CPP_SOURCES = chordformer.cpp

# Runs under the Daisy bootloader, executing from the QSPI flash.
APP_TYPE = BOOT_QSPI

# The data file holds the model, the chord table and a test clip. tools/make_models/export_model.py
# writes the whole model to models/full/data.bin, and tools/make_models/prune.py writes smaller ones.
# To put another one on the board, name it with its full path:
#   DATA=$PWD/models/distilled_every4/data.bin tools/flash.sh chordformer 20
# The file gets its own place in the QSPI flash, 768 KB after the start of the
# program, so that changing code re-sends only the program and not 7 MB of weights.
# The program must stay smaller than 768 KB.
DATA ?= ../../models/full/data.bin
DATA_ADDRESS = 0x90100000
C_DEFS += -DDATA_ADDRESS=$(DATA_ADDRESS)

# Left to itself, a compiler may merge a multiply and an add into one step that
# rounds once instead of twice, and each compiler picks different places to do
# it. Turning that off here and in the laptop build (tools/score/evaluate.py) makes
# the board and the laptop compute the same numbers, bit for bit.
C_DEFS += -ffp-contract=off

# The audio front end's tables (common/frontend_tables.h) are read for every frame.
# Left const they would stay in the QSPI flash, which is slow to read. TABLES_IN_RAM alone
# has five of the nine copied to RAM at startup; TABLES_ALL_IN_RAM moves the other four
# (6,400 bytes) too, which the compiler would leave in flash (common/frontend_tables.h).
C_DEFS += -DTABLES_IN_RAM
C_DEFS += -DTABLES_ALL_IN_RAM

# Live chords call a window silent when its loudest value in the front end is below this
# (kLiveQuiet in chordformer.cpp says why). With nothing plugged in, the hum's loudest value
# is 0.0044 to 0.0067 while the board works, and 0.0005 to 0.0007 before it starts. Music's is
# above 0.1, the front end's own quiet mark. LIVE_QUIET=0.0f names every window, for measuring
# the hum again.
LIVE_QUIET ?= 0.02f
C_DEFS += -DLIVE_QUIET=$(LIVE_QUIET)

# libDaisy is the copy already built inside DaisyExamples.
# A teammate with a different location runs: make LIBDAISY_DIR=/their/path
LIBDAISY_DIR ?= $(HOME)/Desktop/DaisyExamples/libDaisy

SYSTEM_FILES_DIR = $(LIBDAISY_DIR)/core
include $(SYSTEM_FILES_DIR)/Makefile

# Plain "make" only builds. Without this, a libDaisy makefile that cannot be read
# leaves program-data below as the first rule, and "make" would try to send a data
# file to the board.
.DEFAULT_GOAL := all

# Sends the data file to the board, unless these same bytes were the last ones sent:
# build/data.flashed remembers cksum's output for them, and is removed before a send so that one cut short
# is sent again. tools/flash.sh runs this just before it flashes the program.
# tools/board/dfu_send.py does the sending, and says why it is not dfu-util.
program-data: | $(BUILD_DIR)
	@if [ "$$(cksum < $(DATA))" != "$$(cat $(BUILD_DIR)/data.flashed 2>/dev/null)" ]; then \
		rm -f $(BUILD_DIR)/data.flashed; \
		../../tools/board/dfu_send.py $(DATA) $(DATA_ADDRESS) && cksum < $(DATA) > $(BUILD_DIR)/data.flashed; \
	fi
