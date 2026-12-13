#!/usr/bin/python3
"""Write a file into the Daisy's QSPI flash through the Daisy bootloader.

    tools/board/dfu_send.py models/distilled_every4/data.bin 0x90100000

It sends dfu-util's own requests (ST's DfuSe: set the address, erase a 64 KB sector, write blocks of
4096 bytes) through the same libusb, but waits as long as an erase takes. dfu-util allows an erase 5 s
and then stops with an ERASE_PAGE error; this board's erases have taken up to 6.6 s. A sector that
fails is tried again. A send that stops in the middle leaves the board without a model.

Nothing is read back, because this bootloader does not read its flash back. The check is the
program's own, when it starts. The board must be in its bootloader, or running a program that goes
there when asked (firmware/common/remote_flash.h); this script leaves it there, and tools/flash.sh
then starts the program.
"""
import ctypes
import glob
import os
import platform
import re
import struct
import sys
import time
from pathlib import Path

# The libusb here is the one our dfu-util is linked to (otool -L $(which dfu-util)), the Daisy toolchain's, an Intel library.
# So this script runs as an Intel program, as dfu-util does, and starts itself again that way if it was
# started otherwise.
LIBUSB = "/usr/local/opt/libusb/lib/libusb-1.0.0.dylib"
if platform.machine() != "x86_64": os.execv("/usr/bin/arch", ["arch", "-x86_64", "/usr/bin/python3", "-u", *sys.argv])

VENDOR, PRODUCT = 0x0483, 0xDF11  # the Daisy bootloader, as in tools/flash.sh
SECTOR = 64 * 1024  # of the flash from 0x90040000 on, by the map the bootloader gives dfu-util: 0x90040000/60*064Kg
BLOCK = 4096  # dfu-util: "Device returned transfer size 4096"
PATIENCE = 60_000  # ms allowed for one answer: nine times the slowest erase seen (6.6 s)
TRIES = 3  # for one sector: three tell a passing fault from a board that is gone
DFU_UTIL_LIMIT = 5.0  # s: the erases longer than this are counted at the end, to say what dfu-util would have done
DNLOAD, GETSTATUS, CLRSTATUS, ABORT = 1, 3, 4, 6  # DFU requests
IDLE, BUSY, DNLOAD_IDLE, ERROR = 2, 4, 5, 10  # DFU states
SET_ADDRESS, ERASE = 0x21, 0x41  # DfuSe commands, sent as the data of a DNLOAD with wValue 0

if len(sys.argv) != 3: sys.exit(__doc__)
file, address = Path(sys.argv[1]), int(sys.argv[2], 16)
if address % SECTOR or address < 0x90040000: sys.exit(f"{address:#x} is not the start of a 64 KB sector of the flash the Daisy bootloader writes")
data = file.read_bytes()
try: usb = ctypes.CDLL(LIBUSB)
except OSError as wrong: sys.exit(f"cannot load {LIBUSB}: {wrong}. `otool -L $(which dfu-util)` shows the libusb to name in tools/board/dfu_send.py.")
usb.libusb_open_device_with_vid_pid.restype = ctypes.c_void_p
usb.libusb_open_device_with_vid_pid.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16]
usb.libusb_claim_interface.argtypes = [ctypes.c_void_p, ctypes.c_int]
usb.libusb_set_interface_alt_setting.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
usb.libusb_release_interface.argtypes = [ctypes.c_void_p, ctypes.c_int]
usb.libusb_close.argtypes = [ctypes.c_void_p]
usb.libusb_control_transfer.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_char_p, ctypes.c_uint16, ctypes.c_uint]
board = None


class Dropped(Exception):
    """The bootloader did not do what was asked: the sector in hand is done again."""


# Opens the bootloader. A board that is running a program is asked to go to it, as tools/flash.sh asks.
def open_board():
    global board
    asked = False
    for _ in range(40):  # half a second apart: 20 s, more than the 6 s tools/flash.sh allows for the same wait
        board = usb.libusb_open_device_with_vid_pid(None, VENDOR, PRODUCT)
        if board:
            if not usb.libusb_claim_interface(board, 0) and not usb.libusb_set_interface_alt_setting(board, 0, 0):
                go_idle()
                return
            usb.libusb_close(board)
        ports = sorted(glob.glob("/dev/cu.usbmodem*"))
        ports = [port for port in ports if re.fullmatch(r"/dev/cu\.usbmodem[0-9A-F]{12}\d", port)] or ports  # a Daisy's port is named after its chip's serial number; a debug probe's is not
        if ports and not asked:
            os.system(f"printf 'tinychord:flash' > {ports[0]}")  # the shell's plain write, as in tools/flash.sh: opened and closed at once without blocking, the words did not arrive
            asked = True
        time.sleep(0.5)
    board = None
    raise Dropped("no Daisy in its bootloader after 20 s")


# Lets go of the bootloader, if it is open.
def close_board():
    global board
    if board:
        usb.libusb_release_interface(board, 0)
        usb.libusb_close(board)
    board = None


# Sends one DFU request with its data. Anything but the whole block taken is a drop.
def send(request, value, block=b""):
    got = usb.libusb_control_transfer(board, 0x21, request, value, 0, block, len(block), PATIENCE)
    if got != len(block): raise Dropped(f"USB gave {got} for request {request}")


# Sends one DFU request that asks for up to `size` bytes, and returns what came.
def receive(request, value, size):
    buffer = ctypes.create_string_buffer(size)
    got = usb.libusb_control_transfer(board, 0xA1, request, value, 0, buffer, size, PATIENCE)
    if got < 0: raise Dropped(f"USB gave {got} for request {request}")
    return buffer.raw[:got]


# The bootloader's state, once it is no longer busy. A status other than 0 is an error it reports.
def state():
    while True:
        answer = receive(GETSTATUS, 0, 6)
        if len(answer) < 6 or answer[0]: raise Dropped(f"the bootloader reports {answer.hex()}")
        if answer[4] != BUSY: return answer[4]
        time.sleep(int.from_bytes(answer[1:4], "little") / 1000)  # the wait the bootloader itself asks for


# Brings the bootloader to its idle state, whatever it was left in.
def go_idle():
    for _ in range(4):  # an error is cleared and a transfer in hand is ended; neither takes more than two requests
        answer = receive(GETSTATUS, 0, 6)
        if len(answer) == 6 and answer[4] == IDLE and not answer[0]: return
        send(CLRSTATUS if len(answer) == 6 and answer[4] == ERROR else ABORT, 0)
    raise Dropped("the bootloader does not go idle")


# Sends one DfuSe command (SET_ADDRESS or ERASE) with its address, and waits until it is done.
def command(code, at):
    send(DNLOAD, 0, bytes([code]) + struct.pack("<I", at))
    if state() != DNLOAD_IDLE: raise Dropped(f"command {code:#x} at {at:#x} was not taken")


# Erases the sector that the file's byte `first` falls in, then writes that part of the file, block by block.
def write(first):
    start = time.time()
    command(ERASE, address + first)
    erases.append(time.time() - start)
    for at in range(first, min(first + SECTOR, len(data)), BLOCK):
        command(SET_ADDRESS, address + at)
        send(DNLOAD, 2, data[at:at + BLOCK])  # wValue 2: at the address just set
        if state() != DNLOAD_IDLE: raise Dropped(f"the block at byte {at} was not taken")


sectors, erases, drops, began = -(-len(data) // SECTOR), [], 0, time.time()
if usb.libusb_init(None): sys.exit("libusb does not start")
for number, first in enumerate(range(0, len(data), SECTOR)):
    for attempt in range(1, TRIES + 1):
        try:
            if not board: open_board()
            write(first)
            break
        except Dropped as why:
            drops += 1
            print(f"{time.strftime('%H:%M:%S')} sector {number + 1} dropped on try {attempt}: {why}", flush=True)
            close_board()
            time.sleep(2)  # the bootloader was seen again 6 s after a drop, not in the same second; open_board waits out the rest
    else:
        sys.exit(f"Sector {number + 1} of {file.name} was dropped {TRIES} times. Stopped there: " + ("the flash holds part of the file." if erases else "nothing was written."))
    print(f"Wrote sector {number + 1} of {sectors} of {file.name}, {100 * (number + 1) // sectors}%", flush=True)
if board: go_idle()
close_board()
slow = sum(took > DFU_UTIL_LIMIT for took in erases)
print(f"Sent {file.name}: {len(data)} bytes to {address:#x} in {(time.time() - began) / 60:.1f} minutes, {drops} drops. An erase took {min(erases):.1f} to {max(erases):.1f} s, "
      f"{sum(erases) / len(erases):.1f} on average; {slow} of {len(erases)} took over {DFU_UTIL_LIMIT:g} s, dfu-util's limit.", flush=True)
