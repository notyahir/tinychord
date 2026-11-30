#pragma once
#include "daisy_seed.h"
#include <cstring>

// Lets the laptop send the board back to the Daisy bootloader over the USB
// serial port, so flashing needs no buttons. tools/flash.sh sends the command.
// Only for programs that the Daisy bootloader starts (APP_TYPE in the Makefile).

const char kFlashCommand[] = "tinychord:flash";

// Bytes from the laptop that are not the flash command are passed on to this
// function, if the program sets one. Every program here is one source file, so
// this is the only copy.
static void (*other_laptop_bytes)(uint8_t *bytes, uint32_t *length) = nullptr;

// Runs inside the USB interrupt whenever the laptop sends bytes, so it still
// works while the program is busy in a loop or waiting on a print.
inline void OnLaptopBytes(uint8_t *bytes, uint32_t *length)
{
    size_t n = sizeof(kFlashCommand) - 1;
    if(*length >= n && memcmp(bytes, kFlashCommand, n) == 0)
        daisy::System::ResetToBootloader(daisy::System::BootloaderMode::DAISY_INFINITE_TIMEOUT);
    else if(other_laptop_bytes)
        other_laptop_bytes(bytes, length);
}

// Starts listening for the command. Call it before StartLog(), so the board can
// be reached even while StartLog(true) is waiting for the laptop.
inline void EnableRemoteFlash()
{
    daisy::UsbHandle usb;
    usb.SetReceiveCallback(OnLaptopBytes, daisy::UsbHandle::FS_INTERNAL);
}
