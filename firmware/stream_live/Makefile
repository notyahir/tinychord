# The streaming program: live chords from the streaming model (stream_live.cpp says what it takes and prints).
# The model comes over USB into the SDRAM (the app sends it); nothing is written to the flash but this program.
# Flash: tools/flash.sh stream_live 8
TARGET = stream_live

CPP_SOURCES = stream_live.cpp

APP_TYPE = BOOT_QSPI

# The same arithmetic as the laptop's build: no merged multiply-adds (see ../chordformer/Makefile).
C_DEFS += -ffp-contract=off

# Past frames attention keeps (54: 5 s at every 4th frame) and the room set aside for them.
STREAM_KEYS ?= 54
C_DEFS += -DSTREAM_KEYS=$(STREAM_KEYS) -DSTREAM_KEYS_MOST=64

# What the decoder charges for changing chord. At 15 the chord shown changes about as often as it does when the
# main program names 5-second windows, measured on the held-out sets on a laptop.
SWITCH_COST ?= 15.0f
C_DEFS += -DSWITCH_COST=$(SWITCH_COST)

C_INCLUDES += -I../common

LIBDAISY_DIR ?= $(HOME)/Desktop/DaisyExamples/libDaisy
SYSTEM_FILES_DIR = $(LIBDAISY_DIR)/core
include $(SYSTEM_FILES_DIR)/Makefile

.DEFAULT_GOAL := all
