// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Images;

public sealed partial class GuestImageCache
{
    private long _cpuImageFirstReads;
    private long _depthCopyReadbacksScheduled;

    // GPU writes already run under the cache lock. Keep the normal write watch separate so releasing
    // a read watch never loses CPU-write invalidation. Unsupported layouts retain the baseline behavior.
    private void ArmCpuReadWatch(CachedImage image)
    {
        var range = image.Description.Data;
        if (image.CpuReadWatch == range) return;
        ReleaseCpuReadWatch(image);
        if (!image.Registered || image.DepthOwner.IsValid || ImageDescription.IsEmptyRange(range) ||
            !CanPlanCpuReadDownload(image) || !PlanDownload(image).Valid)
            return;

        image.CpuReadWatch = range;
        _pages.EnableSharedReadWatches();
        _pages.AddWatch(range.Address, range.Size, blockReads: true);
    }

    // PlanDownload ends the process on a layout it cannot transfer, and this runs on every first GPU write of an
    // image: arm only depth-plane images and linear images whose element layout is known.
    private static bool CanPlanCpuReadDownload(CachedImage image)
    {
        ref readonly var info = ref image.Description;
        if (info.HasDepthPlaneLayout) return true;
        if (info.IsTiled) return false;
        var format = UploadRole(image) == ImageRole.ColorTarget
            ? info.BytesPerBlock is 1 or 2 or 4 or 8 or 16 ? ImageDescription.RenderTargetTransferFormat(info.BytesPerBlock) : GuestPixelFormat.Invalid
            : info.GuestFormat;
        return format != GuestPixelFormat.Invalid && TileGeometry.TryGetElementLayout(format, out _);
    }

    private void ReleaseCpuReadWatch(CachedImage image)
    {
        var range = image.CpuReadWatch;
        if (range.Size == 0) return;
        image.CpuReadWatch = default;
        _pages.RemoveWatch(range.Address, range.Size, blockReads: true);
    }

    // A write beside an image can release its edge page without releasing the remaining read watch.
    private void TrimCpuReadWatch(CachedImage image, ulong begin, ulong end)
    {
        var range = image.CpuReadWatch;
        if (range.Size == 0) return;
        var keptBegin = Math.Max(begin, range.Address);
        var keptEnd = Math.Min(end, range.End);
        if (keptBegin >= keptEnd) { ReleaseCpuReadWatch(image); return; }
        if (keptBegin > range.Address) _pages.RemoveWatch(range.Address, keptBegin - range.Address, blockReads: true);
        if (keptEnd < range.End) _pages.RemoveWatch(keptEnd, range.End - keptEnd, blockReads: true);
        image.CpuReadWatch = new GuestSpan(keptBegin, keptEnd - keptBegin);
    }

    // Both native read faults and managed reads arrive through the buffer store. Relay before taking
    // ownership: a fault thread must never record Vulkan work or hold the image lock while waiting.
    internal bool SynchronizeCpuImageRead(ulong address, ulong size, IGpuQueueRelay relay, out bool handled)
    {
        handled = false;
        if (!_pageOwners.MayHaveOwners(address, size)) return true;
        using (var held = _lock.Hold())
        {
            foreach (var id in FindImagesInRange(address, size, pageOverlap: true, includeParked: true))
                if (_slots[id].CpuReadWatch.Size != 0) { handled = true; break; }
        }
        if (!handled) return true;
        return relay.TryRunOnGpuQueue(() => SynchronizeCpuImageReadOnGpu(address, size));
    }

    private void SynchronizeCpuImageReadOnGpu(ulong address, ulong size)
    {
        List<CachedImage> images = [];
        using (var held = _lock.Hold())
            foreach (var id in FindImagesInRange(address, size, pageOverlap: true, includeParked: true))
                if (_slots[id].CpuReadWatch.Size != 0) images.Add(_slots[id]);
        images.Sort((left, right) => left.GpuWriteSequence.CompareTo(right.GpuWriteSequence));

        foreach (var image in images)
        {
            var range = image.Description.Data;
            bool needsPublication;
            using (var held = _lock.Hold())
                needsPublication = image.IsGpuModified && !image.IsCpuDirty && !image.IsBufferModified && !image.RawWriteAfterGpuWrite &&
                    Volatile.Read(ref image.CpuReadPublishedSequence) != image.GpuWriteSequence;

            if (needsPublication)
            {
                NoteCpuReadSync("read_before_publication", image, ref _cpuImageFirstReads);
                // Use the existing alias/ownership rules, then wait for those buffer bytes. Synchronize
                // the whole image before releasing its whole watch, including reads of padding pages.
                PublishPartlyWrittenImages(range.Address, range.Size, wholeImages: true, includeParked: true);
                if (HasUnsynchronizedGpuImage(range.Address, range.Size))
                    throw SubmissionScheduler.Fatal($"The GPU-written image could not be synchronized for a CPU read: address=0x{range.Address:X} size=0x{range.Size:X}.");
            }

            // A newer raw buffer writer owns its bytes even while the image retains GPU ownership.
            // Wait for that writer too, without copying older image contents over its result.
            _bufferCache.ReadMemory(range.Address, range.Size);

            using (var held = _lock.Hold()) ReleaseCpuReadWatch(image);
        }
    }

    private void NoteCpuReadSync(string hazard, CachedImage image, ref long counter)
    {
        var count = Interlocked.Increment(ref counter);
        if (!SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled || (count > 16 && (count & (count - 1)) != 0)) return;
        Console.Error.WriteLine($"[PERF][IMAGE_READ_SYNC] hazard={hazard} count={count} " +
            $"address=0x{image.Description.Data.Address:X} size=0x{image.Description.Data.Size:X} " +
            $"format={image.Description.PixelFormat} tiled={image.Description.IsTiled} depth={image.Description.IsDepth} " +
            $"extent={image.Description.Extent.Width}x{image.Description.Extent.Height} levels={image.Description.Resources.Levels} " +
            $"write_seq={image.GpuWriteSequence} published_seq={Volatile.Read(ref image.CpuReadPublishedSequence)} tick={_scheduler.CurrentTick}");
    }
}
