// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Buffers;
using Silk.NET.Vulkan;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Images.ImageCacheTestSupport;

namespace SharpEmu.Libs.Tests.Gpu.Images;

public sealed partial class GuestImageCacheTests
{
    private static ImageRequest PopinDepth(ulong address) => AsDepthTarget(
        LinearRequest(address, 4, Format.R32Sfloat, GuestPixelFormat.Bits32Float,
            GuestImageType.Color2D, new Extent3D(1, 1, 1), 1, 4, 1), Format.D32Sfloat);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Popin_FirstCpuReadSeesEachGpuWriteBeforeFramePublication(bool depth)
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        harness.Images.PopinVariant = PopinFixVariant.ImageRead;
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = depth ? PopinDepth(address) : Color32(address);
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
    public void Popin_ManagedReadSynchronizesTheImageToo()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        harness.Images.PopinVariant = PopinFixVariant.ImageRead;
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = PopinDepth(address);
        harness.Acquire(ref request);
        harness.Worker.Run(() => Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, 0x3E800000)));
        Assert.True(harness.Cache.TrySynchronizeCpuRead(address, 4));
        Assert.Equal(0x3E800000u, harness.ReadUInt32(address));
        Assert.True(harness.Gpu.Pages.Allows(address, FaultKind.Read));
        harness.Shutdown();
    }

    [Fact]
    public void Popin_ParkedGpuOwnerStillPublishesOnFirstRead()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        harness.Images.PopinVariant = PopinFixVariant.ImageRead;
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = PopinDepth(address);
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
    public void Popin_OlderFramePublicationDoesNotSatisfyANewerWrite()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan, readbackLinearImages: true);
        harness.Images.PopinVariant = PopinFixVariant.ImageRead | PopinFixVariant.DepthCopy;
        var address = harness.MapBacked(0x20000, ReadWrite);
        var source = PopinDepth(address);
        var destination = PopinDepth(address + 0x10000);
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

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void Popin_DepthCopyPublicationFollowsTheVariant(int variantValue)
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        var variant = (PopinFixVariant)variantValue;
        using var harness = new CacheHarness(_vulkan, readbackLinearImages: true);
        harness.Images.PopinVariant = variant;
        var address = harness.MapBacked(0x20000, ReadWrite);
        var source = PopinDepth(address);
        var destination = PopinDepth(address + 0x10000);
        harness.Acquire(ref source);
        var destinationId = harness.Acquire(ref destination);
        harness.Worker.Run(() =>
        {
            Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, 0x3E800000));
            Assert.True(harness.Images.TryCopyImage(source, destination));
            Assert.Equal(variant == PopinFixVariant.DepthCopy, harness.Images.IsReadbackScheduled(destinationId));
            Assert.True(harness.Gpu.Pages.Allows(destination.Description.Data.Address, FaultKind.Read));
            harness.Images.FlushScheduledReadbacks();
            harness.Scheduler.FinishMemoryAccess();
        });
        Assert.Equal(variant == PopinFixVariant.DepthCopy ? 0x3E800000u : 0u,
            harness.ReadUInt32(destination.Description.Data.Address));
        harness.Shutdown();
    }

    [Fact]
    public void Popin_NewerRawBufferWriteKeepsItsBytesAndSharedReadWatch()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        harness.Images.PopinVariant = PopinFixVariant.ImageRead;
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
    public void Popin_CpuOverwriteAndUnmapReleaseReadWatches()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        harness.Images.PopinVariant = PopinFixVariant.ImageRead;
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = PopinDepth(address);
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

    // Ghost of Yotei reads its Hi-Z pyramids on the CPU for occlusion culling. Without the default read watch the
    // CPU saw a pyramid from before a camera cut, and the next frames culled whole hillsides, fences and gates.
    [Fact]
    public void Popin_DefaultCacheSynchronizesTheFirstCpuReadOfAGpuWrite()
    {
        if (!GatePrerequisites.Ready(_vulkan)) return;
        using var harness = new CacheHarness(_vulkan);
        var address = harness.MapBacked(0x10000, ReadWrite);
        var request = Color32(address);
        harness.Acquire(ref request);
        harness.Worker.Run(() => Assert.True(harness.Images.TryClearImageFromBuffer(address, 4, 0x3F400000)));
        Assert.False(harness.Gpu.Pages.Allows(address, FaultKind.Read));
        Assert.True(harness.ReadFault(address));
        Assert.Equal(0x3F400000u, harness.ReadUInt32(address));
        harness.Shutdown();
    }

    [Theory]
    [InlineData(null, 3)]
    [InlineData("", 3)]
    [InlineData("1", 3)]
    [InlineData("typo", 3)]
    [InlineData("0", 0)]
    [InlineData("off", 0)]
    [InlineData("image-read", 1)]
    [InlineData("depth-copy", 2)]
    [InlineData("all", 3)]
    public void Popin_VariantsDefaultOn(string? text, int expected) =>
        Assert.Equal(expected, (int)PopinFix.Parse(text));
}
