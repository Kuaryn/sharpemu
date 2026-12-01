// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Buffers;
using Silk.NET.Vulkan;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Images.ImageCacheTestSupport;

namespace SharpEmu.Libs.Tests.Gpu.Images;

public sealed partial class GuestImageCacheTests
{
    private static ImageRequest CpuReadSyncDepth(ulong address) => AsDepthTarget(
        LinearRequest(address, 4, Format.R32Sfloat, GuestPixelFormat.Bits32Float,
            GuestImageType.Color2D, new Extent3D(1, 1, 1), 1, 4, 1), Format.D32Sfloat);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CpuImageRead_FirstReadSeesEachGpuWriteBeforeFramePublication(bool depth)
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = depth ? CpuReadSyncDepth(address) : Color32(address);
        harness.Acquire(ref request);
        foreach (var value in new[] { 0x3E800000u, 0x3F400000u })
        {
            harness.Worker.Run(() => Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, value)));
            Assert.False(harness.Gpu.Pages.Allows(address, FaultKind.Read));
            Assert.True(harness.ReadFault(address));
            Assert.True(harness.Gpu.Pages.Allows(address, FaultKind.Read));
            Assert.Equal(value, harness.ReadUInt32(address));
        }
        harness.Shutdown();
    }

    [Fact]
    public void CpuImageRead_ManagedReadSynchronizesTheImageToo()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = CpuReadSyncDepth(address);
        harness.Acquire(ref request);
        harness.Worker.Run(() => Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, 0x3E800000)));
        Assert.True(harness.Cache.TrySynchronizeCpuRead(address, 4));
        Assert.Equal(0x3E800000u, harness.ReadUInt32(address));
        Assert.True(harness.Gpu.Pages.Allows(address, FaultKind.Read));
        harness.Shutdown();
    }

    [Fact]
    public void CpuImageRead_ParkedGpuOwnerStillPublishesOnFirstRead()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = CpuReadSyncDepth(address);
        var id = harness.Acquire(ref request);
        harness.Worker.Run(() =>
        {
            Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, 0x3E800000));
            // Parking retains the native image and its GPU ownership.
            harness.Image(id).Parked = true;
        });
        Assert.True(harness.ReadFault(address));
        Assert.Equal(0x3E800000u, harness.ReadUInt32(address));
        Assert.True(harness.Gpu.Pages.Allows(address, FaultKind.Read));
        harness.Shutdown();
    }

    [Fact]
    public void CpuImageRead_OlderFramePublicationDoesNotSatisfyANewerWrite()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan, readbackLinearImages: true);
        var address = harness.MapBacked(0x20000, ReadWrite);
        var source = CpuReadSyncDepth(address);
        var destination = CpuReadSyncDepth(address + 0x10000);
        harness.Acquire(ref source);
        harness.Acquire(ref destination);
        harness.Worker.Run(() =>
        {
            Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, 0x3E800000));
            Assert.True(harness.Images.TryCopyImage(source, destination));
            harness.Images.FlushScheduledReadbacks();
            // The older download has been recorded but its completion has not been awaited.
            Assert.True(harness.Images.TryClearImageFromBuffer(destination.Description.Data.Address, 4, 0x3F400000));
        });
        Assert.True(harness.ReadFault(destination.Description.Data.Address));
        Assert.Equal(0x3F400000u, harness.ReadUInt32(destination.Description.Data.Address));
        Assert.True(harness.Gpu.Pages.Allows(destination.Description.Data.Address, FaultKind.Read));
        harness.Shutdown();
    }

    [Fact]
    public void CpuImageRead_DepthCopySchedulesReadbackAndPublishes()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan, readbackLinearImages: true);
        var address = harness.MapBacked(0x20000, ReadWrite);
        var source = CpuReadSyncDepth(address);
        var destination = CpuReadSyncDepth(address + 0x10000);
        harness.Acquire(ref source);
        var destinationId = harness.Acquire(ref destination);
        harness.Worker.Run(() =>
        {
            Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, 0x3E800000));
            Assert.True(harness.Images.TryCopyImage(source, destination));
            Assert.True(harness.Images.IsReadbackScheduled(destinationId));
            harness.Images.FlushScheduledReadbacks();
            harness.Scheduler.FinishMemoryAccess();
        });
        Assert.Equal(0x3E800000u, harness.ReadUInt32(destination.Description.Data.Address));
        harness.Shutdown();
    }

    [Fact]
    public void CpuImageRead_NewerRawBufferWriteKeepsItsBytesAndSharedReadWatch()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = Color32(address, 8192);
        var id = harness.Acquire(ref request);
        harness.Worker.Run(() =>
        {
            Assert.True(harness.Images.TryClearImageFromBuffer(address, 0x8000, 0x11111111));
            harness.Images.PublishImagesUnderRawWrite(address, 0x10000);
            var (buffer, offset) = harness.Cache.ObtainBuffer(address, 0x10000, isWritten: true);
            harness.Images.InvalidateMemoryCopiesFromGpu(address, 0x10000);
            buffer.Fill(offset + 0x5000, 4, 0x33333333);
            Assert.True(harness.Image(id).RawWriteAfterGpuWrite);
        });
        Assert.True(harness.ReadFault(address + 0x5000));
        Assert.Equal(0x33333333u, harness.ReadUInt32(address + 0x5000));
        Assert.True(harness.Gpu.Pages.Allows(address + 0x5000, FaultKind.Read));
        harness.Shutdown();
    }

    [Fact]
    public void CpuImageRead_CpuOverwriteAndUnmapReleaseReadWatches()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = CpuReadSyncDepth(address);
        harness.Acquire(ref request);
        harness.Worker.Run(() => Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, 0x3E800000)));
        Assert.True(harness.WriteFault(address));
        harness.Write(address, Bytes(0x3F000000u));
        Assert.True(harness.Gpu.Pages.Allows(address, FaultKind.Read));
        Assert.True(harness.Cache.TrySynchronizeCpuRead(address, 4));
        Assert.Equal(0x3F000000u, harness.ReadUInt32(address));
        harness.Acquire(ref request);
        harness.Worker.Run(() => Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, 0x3F400000)));
        harness.Gpu.Unregister(address, 0x10000);
        Assert.True(harness.Gpu.Pages.Allows(address, FaultKind.Read));
        harness.Shutdown();
    }

    // Ghost of Yotei's culling thread reads a Hi-Z pyramid while the render thread is part way through that frame's rebuild
    // (level 0, then the mips). Publishing at the read gave the title a half-built pyramid; the read waits for the frame's
    // remaining writes to that address.
    [Fact]
    public void CpuImageRead_ReadPartWayThroughTheFramesWritesGetsTheCompleteImage()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        var (waitLimit, stallLimit) = (GuestImageCache.CpuReadWaitLimit, GuestImageCache.CpuReadStallLimit);
        GuestImageCache.CpuReadWaitLimit = GuestImageCache.CpuReadStallLimit = Stopwatch.Frequency * 5;
        try
        {
            using var harness = new CacheHarness(_vulkan);
            var address = harness.MapBacked(0x10000, ReadWrite);
            var request = CpuReadSyncDepth(address);
            harness.Acquire(ref request);
            void Write(uint value) => harness.Worker.Run(() => Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, value)));

            Write(0x3E000000);
            Assert.True(harness.ReadFault(address));
            harness.Images.NoteCpuReadFlip();
            Write(0x3E800000);
            Write(0x3F000000);
            harness.Images.NoteCpuReadFlip();
            Write(0x3F400000);
            var read = Task.Run(() =>
            {
                Assert.True(harness.ReadFault(address));
                return harness.ReadUInt32(address);
            });
            Thread.Sleep(200);
            Write(0x3F800000);
            Assert.Equal(0x3F800000u, read.Result);
            harness.Shutdown();
        }
        finally
        {
            (GuestImageCache.CpuReadWaitLimit, GuestImageCache.CpuReadStallLimit) = (waitLimit, stallLimit);
        }
    }
}
