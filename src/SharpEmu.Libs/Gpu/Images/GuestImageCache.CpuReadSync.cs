// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Images;

public sealed partial class GuestImageCache
{
    private long _cpuImageReadFrame;
    private readonly Dictionary<ulong, CpuReadFrameWrites> _cpuReadFrameWrites = new();

    private sealed class CpuReadFrameWrites
    {
        public long Frame = -1;
        public int Writes;
        public int LastWrites;
    }

    // A guest read that lands part way through an image's writes of this frame waits at most this long in all, and stops
    // waiting when no write arrives for the stall limit (the rest of the frame has not been submitted yet).
    internal static long CpuReadWaitLimit = Stopwatch.Frequency * 4 / 1000;
    internal static long CpuReadStallLimit = Stopwatch.Frequency / 1000;

    // The render thread reached a guest flip.
    internal void NoteCpuReadFlip() => Interlocked.Increment(ref _cpuImageReadFrame);

    // Ghost of Yotei rebuilds a Hi-Z pyramid with a run of GPU writes (level 0 from the depth buffer, then the mips) in
    // every other frame, and its culling thread reads the pyramid while the render thread is part way through the run.
    // The cache recreates those images, so the writes are counted per guest address, for the addresses guests read.
    private void CountCpuReadFrameWrite(ulong address)
    {
        var frame = Volatile.Read(ref _cpuImageReadFrame);
        lock (_cpuReadFrameWrites)
        {
            if (!_cpuReadFrameWrites.TryGetValue(address, out var entry)) return;
            if (entry.Frame != frame) (entry.LastWrites, entry.Writes, entry.Frame) = (entry.Writes, 0, frame);
            entry.Writes++;
        }
    }

    // A read that arrives part way through an address's writes of this frame would publish a half-built pyramid (new
    // level 0 with older mips), and the title culls with it. Wait until the render thread has recorded as many writes of
    // the address as in its last written frame; a read before the frame's first write or after its last does not wait.
    private void WaitForCpuReadFrameWrites(List<ulong> addresses)
    {
        long started = 0, progressed = 0;
        var seen = -1;
        for (var spin = new SpinWait(); ; spin.SpinOnce(sleep1Threshold: -1))
        {
            var frame = Volatile.Read(ref _cpuImageReadFrame);
            var writes = 0;
            var partial = false;
            lock (_cpuReadFrameWrites)
            {
                foreach (var address in addresses)
                {
                    if (!_cpuReadFrameWrites.TryGetValue(address, out var entry))
                    {
                        if (_cpuReadFrameWrites.Count >= 64) _cpuReadFrameWrites.Clear();
                        _cpuReadFrameWrites[address] = new CpuReadFrameWrites();
                        continue;
                    }

                    writes += entry.Writes;
                    partial |= entry.Frame == frame && entry.Writes < entry.LastWrites;
                }
            }

            var now = Stopwatch.GetTimestamp();
            if (!partial || (started != 0 && (now - started >= CpuReadWaitLimit || now - progressed >= CpuReadStallLimit)))
            {
                return;
            }

            if (started == 0) started = progressed = now;
            if (writes != seen) (seen, progressed) = (writes, now);
        }
    }

    // GPU writes already run under the cache lock. Keep the normal write watch separate so releasing
    // a read watch never loses CPU-write invalidation. Unsupported layouts retain the baseline behavior.
    private void ArmCpuReadWatch(CachedImage image)
    {
        var range = image.Description.Data;
        CountCpuReadFrameWrite(range.Address);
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
        List<ulong>? watched = null;
        using (var held = _lock.Hold())
        {
            foreach (var id in FindImagesInRange(address, size, pageOverlap: true, includeParked: true))
                if (_slots[id].CpuReadWatch.Size != 0) (watched ??= []).Add(_slots[id].Description.Data.Address);
        }
        if (watched is null) return true;
        handled = true;
        if (!relay.IsGpuQueueThread) WaitForCpuReadFrameWrites(watched);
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
}
