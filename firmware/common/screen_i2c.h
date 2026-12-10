#pragma once
#include "daisy_seed.h"

#include "chord_screen.h"

// Sends chord_screen.h's picture to the Daisy Pod's screen: a 0.96 inch OLED of 128 by 64 pixels
// with an SSD1306 controller, on the Pod's I2C pins. Needs libDaisy, so only the board compiles it.
//
//   screen SCL -> D11    SDA -> D12    VCC -> 3V3 digital    GND -> GND
//
// A Pod with no screen runs the same without it: the screen is looked for once, at the start, and if none
// answers the pins are left alone from then on. So is a screen that stops answering.
//
// libDaisy has a driver for this screen (dev/oled_ssd130x.h), and the start-up commands below are
// its own. Its picture is not sent with it, because over I2C it sends each byte as a message of its
// own, 1,048 messages for one picture. Here a page of 128 bytes is one message, and only the pages
// that changed are sent: a new chord changes 4 of the 8.

const uint8_t  kScreenAddress  = 0x3C; // the screen's I2C address, as the module comes
const uint32_t kScreenPatience = 50;   // ms to wait for one message to go, many times what a page needs

struct ScreenWire
{
    daisy::I2CHandle i2c;
    bool             there;                         // a screen answered every message so far
    bool             whole;                         // the next picture is sent whole: the screen holds none of ours yet
    uint8_t          shown[sizeof(Screen::pixels)]; // the picture the screen holds
};

// Sends one command byte. The 0x00 before it says that a command follows. False if no screen took it.
inline bool ScreenCommand(ScreenWire &wire, uint8_t command)
{
    uint8_t message[2] = {0x00, command};
    return wire.i2c.TransmitBlocking(kScreenAddress, message, sizeof(message), kScreenPatience) == daisy::I2CHandle::Result::OK;
}

// Sets up the I2C pins and sends the screen its start-up commands. wire.there says whether a screen
// answered all of them. The 400 kHz setting gives 480 kHz under the 480 MHz clock the main program runs at.
inline void StartScreen(ScreenWire &wire)
{
    daisy::I2CHandle::Config config;
    config.periph         = daisy::I2CHandle::Config::Peripheral::I2C_1;
    config.mode           = daisy::I2CHandle::Config::Mode::I2C_MASTER;
    config.speed          = daisy::I2CHandle::Config::Speed::I2C_400KHZ;
    config.pin_config.scl = daisy::seed::D11;
    config.pin_config.sda = daisy::seed::D12;
    wire.i2c.Init(config);
    // Off; clock; 64 rows; how the rows are wired; no offset; start at row 0; not inverted; show the
    // picture; charge pump on; left to right; top to bottom; contrast; pre-charge; VCOM level; on.
    static const uint8_t kStart[] = {0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xDA, 0x12, 0xD3, 0x00, 0x40, 0xA6, 0xA4,
                                     0x8D, 0x14, 0xA1, 0xC8, 0x81, 0x8F, 0xD9, 0x25, 0xDB, 0x34, 0xAF};
    wire.there = wire.whole = true;
    for(uint8_t command : kStart)
        if(wire.there) wire.there = ScreenCommand(wire, command);
}

// Sends the pages of the picture that differ from what the screen holds, and returns how many it sent.
// A page goes as three commands (which page, and column 0 in two halves) and one message of its 128
// bytes after a 0x40, which says that the picture's bytes follow.
inline size_t ShowScreen(ScreenWire &wire, const Screen &screen)
{
    size_t sent = 0;
    for(size_t page = 0; wire.there && page < kScreenPages; page++)
    {
        const uint8_t *now = screen.pixels + page * kScreenWide;
        if(!wire.whole && memcmp(now, wire.shown + page * kScreenWide, kScreenWide) == 0) continue;
        uint8_t message[1 + kScreenWide];
        message[0] = 0x40;
        memcpy(message + 1, now, kScreenWide);
        wire.there = ScreenCommand(wire, 0xB0 + page) && ScreenCommand(wire, 0x00) && ScreenCommand(wire, 0x10)
                     && wire.i2c.TransmitBlocking(kScreenAddress, message, sizeof(message), kScreenPatience) == daisy::I2CHandle::Result::OK;
        memcpy(wire.shown + page * kScreenWide, now, kScreenWide);
        sent++;
    }
    wire.whole = false;
    return sent;
}
