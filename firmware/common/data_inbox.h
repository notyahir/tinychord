#pragma once
#include "clip_inbox.h"

// Two messages more than clip_inbox.h knows, for a program that takes its model over USB
// (firmware/stream_live):
//   "tinychord:data"  a 4-byte byte count, the 4-byte Adler-32 checksum of those bytes, then the
//                     bytes of a data.bin, which are kept in the SDRAM
//   "tinychord:fft"   a request to time the FFTs. The streaming program has no such timing and
//                     refuses it
// The app is the sender (stream_model_onto in tools/app/server.py). Every other packet is handed
// to ClipBytes.

const char kDataCommand[] = "tinychord:data";
const char kFftCommand[]  = "tinychord:fft";

struct DataInbox
{
    uint8_t          *bytes;    // where the data file is put
    size_t            room;     // and how many bytes fit there
    volatile uint32_t count;    // bytes in the file that is arriving or has arrived
    volatile uint32_t sum;      // the checksum the laptop gave for them
    volatile size_t   wanted;   // bytes still to come, 0 when no file is on its way
    volatile size_t   received; // bytes that have arrived so far
    volatile uint32_t last_ms;  // when bytes last arrived
    volatile bool     arrived;  // the whole file is there, or its size was refused (count says)
    volatile bool     fft;      // the laptop asked for the FFT timings
};
static DataInbox data_inbox;

// Runs inside the USB interrupt for every packet that is not the flash command. A message is taken
// only while nothing else is going on, and sets inbox.ready as well, so that no clip is taken until
// the main loop has dealt with it. While a file is on its way every packet belongs to it.
inline void LabBytes(uint8_t *bytes, uint32_t *length)
{
    uint8_t *p = bytes;
    size_t   n = *length;
    if(data_inbox.wanted == 0)
    {
        const bool   idle = inbox.wanted == 0 && !inbox.ready;
        const size_t data = sizeof(kDataCommand) - 1, fft = sizeof(kFftCommand) - 1;
        if(idle && n >= fft && memcmp(p, kFftCommand, fft) == 0)
        {
            data_inbox.fft = inbox.ready = true;
            return;
        }
        if(!idle || n < data + 8 || memcmp(p, kDataCommand, data) != 0)
        {
            ClipBytes(bytes, length);
            return;
        }
        uint32_t count, sum;
        memcpy(&count, p + data, 4);
        memcpy(&sum, p + data + 4, 4);
        data_inbox.count    = count;
        data_inbox.sum      = sum;
        data_inbox.received = 0;
        if(count == 0 || count > data_inbox.room)
        {
            data_inbox.arrived = inbox.ready = true; // nothing is kept: the main loop says why
            return;
        }
        data_inbox.wanted = count;
        p += data + 8;
        n -= data + 8;
    }
    size_t take = n < data_inbox.wanted ? n : data_inbox.wanted;
    memcpy(data_inbox.bytes + data_inbox.received, p, take);
    data_inbox.received += take;
    data_inbox.wanted -= take;
    data_inbox.last_ms = daisy::System::GetNow();
    if(data_inbox.wanted == 0) data_inbox.arrived = inbox.ready = true;
}

// Starts accepting data files into the given memory. Call it after ListenForClips().
inline void ListenForData(uint8_t *bytes, size_t room)
{
    data_inbox.bytes   = bytes;
    data_inbox.room    = room;
    data_inbox.wanted  = 0;
    data_inbox.arrived = false;
    data_inbox.fft     = false;
    other_laptop_bytes = LabBytes;
}

// Gives up on a file whose bytes stopped arriving, as DropStalledClip does for a clip. Returns true
// when it dropped one. The order of the three reads matters, because a packet can arrive between any
// two of them: last_ms before the clock, or the difference could wrap round, and after wanted, or it
// could be the last file's.
inline bool DropStalledData()
{
    if(data_inbox.wanted == 0) return false;
    const uint32_t last = data_inbox.last_ms;
    if(daisy::System::GetNow() - last < 3000) return false;
    data_inbox.wanted = 0;
    return true;
}
