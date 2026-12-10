# The 256 KB program: chordformer_256k.cpp, clips of SMALL_RAM_SECONDS seconds as audio, the front
# end writing into the network's stream, one arena for every stage's scratch sized for the model
# it is made for (TINY_ARENA_FLOATS: tools/laptop/tiny_check.cpp prints what a model needs), the model
# read in place from the QSPI flash. Flash it as tools/flash.sh chordformer_256k.
TARGET = chordformer_256k

CPP_SOURCES = chordformer_256k.cpp

# Runs under the Daisy bootloader, executing from the QSPI flash.
APP_TYPE = BOOT_QSPI

# The data file goes where firmware/chordformer puts it. The default is the model this build is sized
# for: the model of TinyChord-256KB-5s, which is TinyChord-0.17MB with its floats in 32 bits. A model that
# reads every frame, or stores its floats in 16 bits, is refused when the program starts.
DATA ?= ../../models/distilled_prune_93.75_conv75_heads75_rank24_mrank24_every4_3bit_cut9_packed/data.bin
DATA_ADDRESS = 0x90100000
C_DEFS += -DDATA_ADDRESS=$(DATA_ADDRESS)

# The same arithmetic as the laptop's build: no merged multiply-adds (see ../chordformer/Makefile).
C_DEFS += -ffp-contract=off
C_DEFS += -DTABLES_IN_RAM

SMALL_RAM_SECONDS ?= 5
C_DEFS += -DSMALL_RAM_SECONDS=$(SMALL_RAM_SECONDS)
C_DEFS += -DFRONTEND_STREAM
# That model (93.75 / 75 / 75 removed) needs 8,448 floats on 5 s clips.
TINY_ARENA_FLOATS ?= 8448
C_DEFS += -DTINY_ARENA_FLOATS=$(TINY_ARENA_FLOATS)

LIBDAISY_DIR ?= $(HOME)/Desktop/DaisyExamples/libDaisy
SYSTEM_FILES_DIR = $(LIBDAISY_DIR)/core
include $(SYSTEM_FILES_DIR)/Makefile

.DEFAULT_GOAL := all

# Sends the data file to the board unless these same bytes were the last ones sent
# (firmware/chordformer's record, since both builds read the same place in the flash).
FLASHED = ../chordformer/build/data.flashed
program-data: | $(BUILD_DIR)
	@[ -f "$(DATA)" ] || { echo "There is no model file at $(DATA). Name one with DATA=, with its full path."; exit 1; }
	@if [ "$$(cksum < $(DATA))" != "$$(cat $(FLASHED) 2>/dev/null)" ]; then \
		rm -f $(FLASHED); \
		../../tools/board/dfu_send.py $(DATA) $(DATA_ADDRESS) && mkdir -p $(dir $(FLASHED)) && cksum < $(DATA) > $(FLASHED); \
	fi
