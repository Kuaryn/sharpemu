// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Libs.Gpu.Images;

// A streamed image can have unmapped pages between resident tiles or mip levels.
internal static class ResidentImageBacking
{
    private const ulong Page = 1UL << 12;

    internal static bool TryRead(IGuestBackedSpace backing, ulong address, Span<byte> destination)
    {
        if (destination.IsEmpty || (ulong)destination.Length > ulong.MaxValue - address)
        {
            return false;
        }

        return backing.TryReadBacking(address, destination) ||
            KernelMemoryCompatExports.TryReadPrtBacking(backing, address, destination) ||
            TryReadPartialBacking(backing, address, destination);
    }

    // Outside explicit PRT reservations, require a mapped start before treating missing pages as holes.
    private static bool TryReadPartialBacking(IGuestBackedSpace backing, ulong address, Span<byte> destination)
    {
        var size = (ulong)destination.Length;
        for (ulong offset = 0; offset < size;)
        {
            var pageAddress = address + offset;
            var chunk = Math.Min(Page - (pageAddress & (Page - 1)), size - offset);
            var target = destination.Slice((int)offset, (int)chunk);
            if (!backing.IsBackedRange(pageAddress, chunk))
            {
                if (offset == 0)
                {
                    return false;
                }

                target.Clear();
            }
            else if (!backing.TryReadBacking(pageAddress, target))
            {
                return false;
            }

            offset += chunk;
        }

        return true;
    }
}
