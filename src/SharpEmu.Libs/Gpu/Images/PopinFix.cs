// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Gpu.Images;

[Flags]
internal enum PopinFixVariant { None = 0, ImageRead = 1, DepthCopy = 2 }

internal static class PopinFix
{
    internal static readonly PopinFixVariant Variant = Parse(Environment.GetEnvironmentVariable("SHARPEMU_POPIN_FIX"));

    internal static PopinFixVariant Parse(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "image-read" => PopinFixVariant.ImageRead,
        "depth-copy" => PopinFixVariant.DepthCopy,
        "all" => PopinFixVariant.ImageRead | PopinFixVariant.DepthCopy,
        _ => PopinFixVariant.None,
    };
}
