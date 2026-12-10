#!/bin/bash
# Build one firmware program, flash it over USB, then show what the board prints.
#
#   tools/flash.sh PROGRAM          a folder of firmware/; listen until Ctrl-C
#   tools/flash.sh PROGRAM 6        listen for 6 seconds, then stop
#   tools/flash.sh bootloader       reinstall the Daisy bootloader itself
#   DATA=$PWD/models/distilled_every4/data.bin tools/flash.sh chordformer 20
#                                   send that model to the board first (see firmware/chordformer/Makefile)

program="$1"
seconds="$2"
root="$(dirname "$0")/../firmware"

# Print a message and stop.
fail() { echo "flash.sh: $1" >&2; exit 1; }

# Print the board's serial port, or nothing while it is absent. A Daisy's port is named after its
# chip's serial number, 12 hex digits and one more digit. Another serial device on USB (a debug
# probe) is named otherwise, and is passed over when a port with a Daisy's name is there.
serial_port() {
    ls /dev/cu.usbmodem* 2>/dev/null | grep -E 'usbmodem[0-9A-F]{12}[0-9]$' | head -1 | grep . || ls /dev/cu.usbmodem* 2>/dev/null | head -1
}

# True once dfu-util itself can see the loader this flash needs.
board_in_flash_mode() { dfu-util -l 2>/dev/null | grep "Found DFU" | grep -q "$address"; }

# Step 1: work out which of the board's two loaders takes this flash. They are
# told apart by the address they offer.
#   0x08000000  the chip's built-in loader, which writes the 128 KB internal flash
#   0x90040000  the Daisy bootloader, which writes the QSPI flash
# Programs with APP_TYPE in their Makefile go through the Daisy bootloader. All
# others go to the internal flash, where the Daisy bootloader itself also lives.
if [ "$program" = "bootloader" ]; then
    # Any program folder will do: the rule that installs the bootloader is in every Makefile.
    dir="$root/chordformer"; rule="program-boot"; address="0x08000000"
else
    dir="$root/$program"; rule="program-dfu"
    [ -f "$dir/Makefile" ] || fail "no program '$program' in firmware/. Usage: tools/flash.sh <program> [seconds]"
    if grep -q "^APP_TYPE *= *BOOT_" "$dir/Makefile"; then
        address="0x90040000"
    else
        address="0x08000000"
        echo "Note: $program goes to the internal flash and replaces the Daisy bootloader."
        echo "      Put it back afterwards with: tools/flash.sh bootloader"
    fi
fi

if [ "$address" = "0x90040000" ]; then
    buttons="tap RESET, then press BOOT once while the LED pulses"
else
    buttons="hold BOOT, tap RESET, release BOOT"
fi

# Only one flash at a time: two downloads to one board corrupt each other.
lock="$(dirname "$0")/.flash.pid"
if [ -f "$lock" ] && kill -0 "$(cat "$lock")" 2>/dev/null; then
    fail "another flash.sh is already waiting or flashing. Stop it with: kill $(cat "$lock")"
fi
echo $$ > "$lock"
trap 'rm -f "$lock" "$log"' EXIT

# Step 2: build. The bootloader is a ready-made file, so it has nothing to build.
if [ "$rule" = "program-dfu" ]; then
    make -s -C "$dir" || fail "build failed, nothing flashed"
fi

# Step 3: get the board into flash mode. A running program that includes
# firmware/common/remote_flash.h drops into the Daisy bootloader when it hears
# this command, so try that before asking for buttons.
port="$(serial_port)"
if ! board_in_flash_mode && [ "$address" = "0x90040000" ] && [ -n "$port" ]; then
    echo "Asking the running program to enter flash mode."
    printf 'tinychord:flash' > "$port" 2>/dev/null
    for try in 1 2 3 4 5 6 7 8 9 10 11 12; do
        board_in_flash_mode && break
        sleep 0.5
    done
fi

# Ask dfu-util, not the USB bus: right after the board shows up on the bus
# dfu-util still cannot open it, and a flash fails.
if ! board_in_flash_mode; then
    echo "Put the board in flash mode: $buttons."
    until board_in_flash_mode; do sleep 0.5; done
fi

# Step 4: send the program's model file first, if it has one. Its Makefile skips
# this when the file has not changed since it was last sent.
if grep -q "^program-data:" "$dir/Makefile"; then
    make -s -C "$dir" program-data || fail "sending the model file failed"
fi

# Step 5: flash. Through the Daisy bootloader the program goes with tools/board/dfu_send.py,
# as the model file did: dfu-util gives an erase 5 s and this board has taken up to 6.6 s.
# dfu-util then only tells the bootloader to start the program, which takes no erase.
# The built-in loader is fast enough for dfu-util. It ends a good flash with
# "Error 74" and a failed one too, so there success is judged by the download line,
# not the exit code.
if [ "$address" = "0x90040000" ]; then
    "$(dirname "$0")/board/dfu_send.py" "$dir/build/$program.bin" "$address" || fail "flash failed"
    dfu-util -a 0 -s "$address:leave" -d ,0483:df11 > /dev/null 2>&1
else
    log="$(mktemp)"
    make -s -C "$dir" "$rule" 2>&1 | tee "$log"
    grep -q "File downloaded successfully" "$log" || fail "flash failed"
    grep -q "Error 74" "$log" && echo "The Error 74 line above is expected after a successful download."
fi
echo "Flashed $program."
[ "$rule" = "program-boot" ] && exit 0

# Step 6: listen. Opening 0.5 s after the port appears is the timing that was tested.
until [ -n "$(serial_port)" ]; do sleep 0.2; done
port="$(serial_port)"
sleep 0.5
echo "--- $port"
if [ -n "$seconds" ]; then
    cat "$port" &
    sleep "$seconds"
    kill $!
else
    cat "$port"
fi
