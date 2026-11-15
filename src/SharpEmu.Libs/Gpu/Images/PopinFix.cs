// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Gpu.Images;

[Flags]
internal enum PopinFixVariant { None = 0, ImageRead = 1, DepthCopy = 2 }

internal static class PopinFix
{
    internal static readonly PopinFixVariant Variant = Parse(Environment.GetEnvironmentVariable("SHARPEMU_POPIN_FIX"));

    // On by default: a CPU read of a GPU-written image must see the GPU's latest write (Ghost of Yotei culls with
    // CPU reads of its Hi-Z pyramids). SHARPEMU_POPIN_FIX=0 (or off) restores the old, unsynchronized reads.
    internal static PopinFixVariant Parse(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "0" or "off" or "none" => PopinFixVariant.None,
        "image-read" => PopinFixVariant.ImageRead,
        "depth-copy" => PopinFixVariant.DepthCopy,
        _ => PopinFixVariant.ImageRead | PopinFixVariant.DepthCopy,
    };
}
