// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;
using Silk.NET.Vulkan;

namespace SharpEmu.Libs.Gpu.Buffers;

// A device-local buffer that gets memory, in 1 MiB chunks, only where it is written. The device-address page table
// covers the whole 40-bit guest space (512 MiB) but holds entries only for the few guest windows with buffers (about
// 12 MB in Ghost of Yotei). Unbound pages read as zero (residencyNonResidentStrict), as the empty entries of a dense table.
internal sealed unsafe class SparseGpuBuffer : GpuBuffer
{
    private const ulong TargetChunkBytes = 1UL << 20;
    private static readonly SharpEmu.Logging.SharpEmuLogger Log = SharpEmu.Logging.SharpEmuLog.For("GPU");
    private readonly ulong _chunkBytes;
    private readonly ulong _requiredBytes;
    private readonly uint _memoryType;
    private readonly DeviceMemory[] _chunks;
    private readonly Queue _bindQueue;
    private readonly Fence _fence;
    private int _residentChunks;

    public SparseGpuBuffer(GpuDeviceInfo device, SubmissionScheduler scheduler, Queue bindQueue, BufferUsageFlags flags, ulong size)
        : base(device, scheduler, flags, size, out var requirements)
    {
        var alignment = Math.Max(requirements.Alignment, 1);
        _chunkBytes = (TargetChunkBytes + alignment - 1) / alignment * alignment;
        _requiredBytes = requirements.Size;
        _chunks = new DeviceMemory[(requirements.Size + _chunkBytes - 1) / _chunkBytes];
        _bindQueue = bindQueue;
        var type = -1;
        for (var pass = 0; pass < 2 && type < 0; pass++)
        {
            foreach (var index in RankMemoryTypes(device, requirements.MemoryTypeBits, GpuBufferUsage.DeviceLocal))
            {
                var typeFlags = device.GetMemoryTypeFlags(index);
                if ((typeFlags & MemoryPropertyFlags.DeviceLocalBit) != 0 && (pass == 1 || (typeFlags & MemoryPropertyFlags.HostVisibleBit) == 0))
                {
                    type = (int)index;
                    break;
                }
            }
        }

        if (type < 0)
            throw SubmissionScheduler.Fatal("The sparse buffer has no device-local memory type.");
        _memoryType = (uint)type;
        var fenceInfo = new FenceCreateInfo { SType = StructureType.FenceCreateInfo };
        if (device.Vk.CreateFence(device.Device, &fenceInfo, null, out _fence) != Result.Success)
            throw SubmissionScheduler.Fatal("vkCreateFence(sparse) failed.");
    }

    public ulong ResidentBytes => (ulong)Volatile.Read(ref _residentChunks) * _chunkBytes;

    // Sparse residency for buffers with unbound pages that read as zero, and a second queue in the main family for the
    // binds, so that a bind never waits behind the main queue's work.
    public static bool IsSupported(Vk vk, PhysicalDevice physicalDevice, uint queueFamily)
    {
        vk.GetPhysicalDeviceFeatures(physicalDevice, out var features);
        vk.GetPhysicalDeviceProperties(physicalDevice, out var properties);
        uint count = 0;
        vk.GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, null);
        var families = new QueueFamilyProperties[count];
        fixed (QueueFamilyProperties* pointer = families)
        {
            vk.GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, pointer);
        }

        return features.SparseBinding && features.SparseResidencyBuffer && properties.SparseProperties.ResidencyNonResidentStrict &&
            queueFamily < count && (families[queueFamily].QueueFlags & QueueFlags.SparseBindingBit) != 0 && families[queueFamily].QueueCount >= 2;
    }

    // Binds device memory under [offset, offset + size) before the caller records a write there, after the submitted
    // work and before any later submission (host waits on both sides). A new dedicated allocation arrives zeroed, as the
    // dense table's did.
    public void EnsureResident(ulong offset, ulong size)
    {
        if (size == 0)
            return;
        var first = offset / _chunkBytes;
        var last = Math.Min((offset + size - 1) / _chunkBytes, (ulong)_chunks.Length - 1);
        lock (_chunks)
        {
            var missing = 0;
            for (var chunk = first; chunk <= last; chunk++)
            {
                if (_chunks[chunk].Handle == 0)
                    missing++;
            }

            if (missing == 0)
                return;

            // Submitted work may still read entries under these chunks (an unregistered address reads 0 and reports a
            // fault, which is what registers it), and binding memory under a range the device is reading is undefined.
            if (Scheduler.CurrentTick > 0)
                Scheduler.Wait(Scheduler.CurrentTick - 1);
            var binds = new SparseMemoryBind[missing];
            var count = 0;
            for (var chunk = first; chunk <= last; chunk++)
            {
                if (_chunks[chunk].Handle != 0)
                    continue;
                var allocateInfo = new MemoryAllocateInfo
                {
                    SType = StructureType.MemoryAllocateInfo,
                    AllocationSize = _chunkBytes,
                    MemoryTypeIndex = _memoryType,
                };
                var result = Device.AllocateMemory(allocateInfo, out var memory);
                if (result != Result.Success)
                    throw SubmissionScheduler.Fatal($"vkAllocateMemory(sparse chunk) failed with {result}");
                _chunks[chunk] = memory;
                binds[count++] = new SparseMemoryBind
                {
                    ResourceOffset = chunk * _chunkBytes,
                    Size = Math.Min(_chunkBytes, _requiredBytes - chunk * _chunkBytes),
                    Memory = memory,
                };
            }

            var vk = Device.Vk;
            var fence = _fence;
            fixed (SparseMemoryBind* pointer = binds)
            {
                var bufferBind = new SparseBufferMemoryBindInfo { Buffer = Handle, BindCount = (uint)count, PBinds = pointer };
                var bindInfo = new BindSparseInfo { SType = StructureType.BindSparseInfo, BufferBindCount = 1, PBufferBinds = &bufferBind };
                var bound = vk.QueueBindSparse(_bindQueue, 1, &bindInfo, fence);
                if (bound != Result.Success)
                    throw SubmissionScheduler.Fatal($"vkQueueBindSparse failed with {bound}");
            }

            var waited = vk.WaitForFences(Device.Device, 1, &fence, true, ulong.MaxValue);
            if (waited != Result.Success)
                throw SubmissionScheduler.Fatal($"vkWaitForFences(sparse bind) failed with {waited}");
            vk.ResetFences(Device.Device, 1, &fence);
            Volatile.Write(ref _residentChunks, _residentChunks + count);
            Log.Info(FormattableString.Invariant($"Sparse buffer: bound {count} chunk(s) at 0x{first * _chunkBytes:X}, resident {ResidentBytes >> 20} MiB"));
        }
    }

    protected override void ReleaseBoundMemory()
    {
        for (var index = 0; index < _chunks.Length; index++)
        {
            Device.FreeMemory(_chunks[index]);
            _chunks[index] = default;
        }

        Device.Vk.DestroyFence(Device.Device, _fence, null);
    }
}
