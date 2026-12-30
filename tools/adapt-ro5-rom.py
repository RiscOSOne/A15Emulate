#!/usr/bin/env python3
# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
"""Adapt a supplied, uncompressed RO5 ROM to the CoreV5 virtual devices."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import zipfile


def word(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


def read_image(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            images = [i for i in archive.infolist() if 5 * 1024 * 1024 <= i.file_size <= 5 * 1024 * 1024 + 64]
            if len(images) != 1:
                raise ValueError("Expected one 5 MiB ROM image in the archive")
            data = archive.read(images[0])
    else:
        data = path.read_bytes()
    if data[:4] == bytes.fromhex("27051956"):
        if struct.unpack_from(">I", data, 12)[0] != len(data) - 64:
            raise ValueError("U-Boot image length does not match its header")
        data = data[64:]
    if len(data) != 0x500000 or data[0x10000:0x10004] != b"OSIm":
        raise ValueError("Expected a 5 MiB image with a 64 KiB HAL")
    if word(data, 0x10018) != 0:
        raise ValueError("Compressed ROM images are not supported")
    return data


def modules(data):
    # Kernel hdr:OSEntries describes the uncompressed OS header. Its
    # compression boundary follows the kernel and precedes SysModules_Info.
    # Kernel s:ModHand walks that list using each module's preceding size
    # word, including the size word itself, until a zero terminator.
    boundary = 0x10000 + word(data, 0x1001C)
    offset = boundary
    result = []
    while word(data, offset):
        size = word(data, offset)
        if size < 56 or size & 3 or offset + size > len(data):
            raise ValueError(f"Invalid ROM module length at {offset:#x}")
        base = offset + 4
        title_offset = word(data, base + 16)
        if title_offset >= size - 4:
            raise ValueError("Module title is outside its image")
        title = data[base + title_offset:offset + size].split(b"\0", 1)[0].decode("ascii")
        result.append((title, data[offset:offset + size]))
        offset += size
    return boundary, result


# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
def update_ether(module):
    """Update only the known EtherV7 1.00 donor, never a stock board driver."""
    size = 0xd4c
    body = bytearray(module[4:4+size])
    if hashlib.sha256(body).hexdigest() != "ef695f1e449ade40aa4ab26985c5e49cecb182a5900c33117238f4d1f53c1f02":
        return module
    # DCIShim looks for the version at column 16. Two tabs are needed
    # after a seven-character name. Use one byte of existing padding.
    body[0xdc:0xdc+len(b"EtherV7\t\t1.00 (2026) ARMv7 Ethernet driver\0")] = b"EtherV7\t\t1.00 (2026) ARMv7 Ethernet driver\0"
    rx = Path(__file__).with_name("ether-v7-rx.bin").read_bytes()
    if hashlib.sha256(rx).hexdigest() != "b73a36e2688058e77d860f51badac2bed908b18a9865a916097a285f65742f83":
        raise ValueError("EtherV7 callback image mismatch")
    body.extend(b"\xff" * (len(rx)-size))
    for start, end in [(0x284,0x28c),(0x314,0x31c),(0x324,0x328),(0xd34,0xd38),(0xe00,len(rx))]:
        body[start:end] = rx[start:end]
    return struct.pack("<I", len(body)+4) + bytes(body)


def adapt(stock_path, donor_path, output, hal_path=None):
    if output.resolve() in (stock_path.resolve(), donor_path.resolve()):
        raise ValueError("Output must be separate from the original images")
    stock = read_image(stock_path)
    donor = read_image(donor_path)
    boundary, standard = modules(stock)
    _, emulated = modules(donor)
    devices = dict(emulated)
    required = ("CoreV5TEGfx", "CoreV5TEIn", "HostFS3", "EtherV7")
    if not all(name in devices for name in required):
        raise ValueError("Donor lacks one of the four virtual-device modules")
    devices["EtherV7"] = update_ether(devices["EtherV7"])
    # These are board-specific drivers for hardware this virtual machine does
    # not expose. Standard OS/application modules remain byte-for-byte intact.
    omit = {"GC320Video", "OMAPHDMI", "EtherCPSW", "EtherUSB", "SATADriver",
            "ADFS", "ADFSFiler", "SDIODriver", "SDFS", "SDFSFiler", "SDCMOS",
            "SoundDMA", "SharedSound", "GPIO", "Portable"}
    # ROM-target C modules contain linked absolute addresses and an init-time
    # relocator. Moving one makes that relocator try to write into ROM. Keep
    # every stock OS/application module at its original address. The board's
    # display and network driver slots have ample room for the four virtual
    # device modules. Omitted hardware slots are skipped by extending the
    # preceding module's size word; its code and data stay unchanged.
    image = bytearray(stock)
    hal = hal_path.read_bytes() if hal_path else donor[:0x10000]
    if not hal or len(hal) > 0x10000:
        raise ValueError("Emulator HAL must fit the original 64 KiB window")
    image[:0x10000] = hal.ljust(0x10000, b"\0")
    selected = []
    previous = None
    offset = boundary
    for title, blob in standard:
        if title in {"GC320Video", "OMAPHDMI"}:
            replacement = [(n, devices[n]) for n in ("CoreV5TEGfx", "CoreV5TEIn", "HostFS3")]
        elif title in {"EtherCPSW", "EtherUSB"}:
            replacement = [("EtherV7", devices["EtherV7"])]
        else:
            replacement = None
        if replacement is not None:
            used = sum(len(b) for _, b in replacement)
            if used > len(blob):
                raise ValueError(f"Virtual devices do not fit in {title}'s ROM slot")
            cursor = offset
            image[offset:offset + len(blob)] = b"\xff" * len(blob)
            for index, (name, module) in enumerate(replacement):
                allocated = len(module)
                if index == len(replacement) - 1:
                    allocated += len(blob) - used
                image[cursor:cursor + len(module)] = module
                struct.pack_into("<I", image, cursor, allocated)
                selected.append((name, cursor, module, "emulator"))
                previous = cursor
                cursor += allocated
        elif title in omit:
            if previous is None:
                raise ValueError("Cannot omit the first ROM module")
            struct.pack_into("<I", image, previous, word(image, previous) + len(blob))
        else:
            selected.append((title, offset, blob, "supplied RO5"))
            previous = offset
        offset += len(blob)
    assert image[0x10000:boundary] == stock[0x10000:boundary]
    _, check = modules(image)
    assert [n for n, _ in check] == [n for n, _, _, _ in selected]
    for name, address, original, origin in selected:
        if origin == "supplied RO5":
            assert image[address + 4:address + len(original)] == original[4:]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(image)
    manifest = {
        "copyright": "Copyright (c) RISC OS Technologies 2026. All rights reserved.",
        "source_archive": str(stock_path),
        "source_image_sha256": hashlib.sha256(stock).hexdigest(),
        "emulator_donor": str(donor_path),
        "emulator_hal": str(hal_path) if hal_path else str(donor_path),
        "emulator_hal_sha256": hashlib.sha256(image[:0x10000]).hexdigest(),
        "output_sha256": hashlib.sha256(image).hexdigest(),
        "stock_kernel_unchanged": True,
        "virtual_device_modules": list(required),
        "omitted_board_drivers": sorted(omit & {n for n, _ in standard}),
        "stock_module_addresses_preserved": True,
        "modules": [{"title": n, "source": origin, "offset": address,
                     "code_sha256": hashlib.sha256(blob[4:]).hexdigest()}
                    for n, address, blob, origin in selected],
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {output}: unchanged supplied RO5 kernel, {len(selected)} modules, four virtual-device modules")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--emulator-rom", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hal", type=Path, help="Optional freshly linked CoreV5 HAL")
    args = parser.parse_args()
    adapt(args.source, args.emulator_rom, args.output, args.hal)
