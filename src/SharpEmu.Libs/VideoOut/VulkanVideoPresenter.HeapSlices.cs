// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Gpu.Vulkan;
using SharpEmu.ShaderCompiler.Resources;
using Silk.NET.Vulkan;

namespace SharpEmu.Libs.VideoOut;

// Stages that read the bindless heap (set 1), recorded by render workers. A worker cannot know which run of set-1 elements a
// heap view gets: only the render thread hands them out, in stream order. The worker leaves the run words of the stage's shader
// data open and notes where they are; the join prepares the heap once, gives each distinct heap its run in first-use order and
// writes the words before the segment is submitted. Workers bind the set and record GPU dependencies in their command buffer.
// Operations that can require a different image backing or a prologue clear keep their stream-order boundary.
// Runs and the heap's views stay live until the tick that submits the segment.
internal static unsafe partial class VulkanVideoPresenter
{
    // Dev only: SHARPEMU_HEAP_WORKERS=0 = workers hand every heap stage to the render thread.
    internal static readonly bool HeapWorkersOff = Environment.GetEnvironmentVariable("SHARPEMU_HEAP_WORKERS") == "0";
    private static readonly string[] HeapWorkerNames =
        ["stages", "noset", "b_raw", "b_war", "b_set", "joined", "heaps", "r_set", "r_held", "r_bytes", "barrier_raw", "barrier_war"];
    private static readonly SharpEmu.HLE.Diagnostics.ThreadCounter[] _heapWorker = [.. HeapWorkerNames.Select(static _ => new SharpEmu.HLE.Diagnostics.ThreadCounter())];
    private static readonly SharpEmu.HLE.Diagnostics.ThreadCounter _heapJoinTicks = new();
    private static void NoteHeapWorker(int counter, long count = 1) => _heapWorker[counter].Add(count);

    internal static string TakeHeapWorkerReport() =>
        "heap_worker=" + string.Join(',', HeapWorkerNames.Select(static (name, index) => FormattableString.Invariant($"{name}:{_heapWorker[index].Take()}"))) +
        FormattableString.Invariant($",join_ms:{_heapJoinTicks.Take() * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1} ");

    private sealed partial class Presenter
    {
        // The heap set once its fixed descriptors are written (EnsureBindlessHeap), zero while there is none.
        internal ulong _heapReadySet;
        private readonly List<BindlessHeapViewTable.Region> _segmentHeapRegions = [];

        internal void BindBindlessHeapSet(CommandBuffer command, PipelineBindPoint bindPoint, PipelineLayout layout, ulong handle)
        {
            var set = new DescriptorSet(handle);
            _vk.CmdBindDescriptorSets(command, bindPoint, layout, BindlessHeap.DescriptorSet, 1, &set, 0, null);
        }

        // Join of a segment with heap stages, before its prologue: false refuses the segment.
        private bool PrepareSegmentHeap(SliceRequests requests)
        {
            var started = System.Diagnostics.Stopwatch.GetTimestamp();
            try
            {
                var refusal = PrepareSegmentHeapCore(requests);
                NoteHeapWorker(refusal < 0 ? 5 : refusal);
                if (refusal < 0) NoteHeapWorker(6, requests.HeapViews.Count);
                return refusal < 0;
            }
            finally
            {
                _heapJoinTicks.Add(System.Diagnostics.Stopwatch.GetTimestamp() - started);
            }
        }

        // -1 = joined, else the heap_worker refusal counter.
        private int PrepareSegmentHeapCore(SliceRequests requests)
        {
            _segmentHeapRegions.Clear();
            if (requests.HeapSet != _heapSet.Handle)
            {
                return 7;
            }

            Recording.EndRendering();
            ForgetHeapPreparation(requests);
            PrepareBindlessHeap(requests);
            var heaps = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(requests.HeapViews);
            var words = requests.HeapWords(heaps.Length * (int)HeapView.DwordCount);
            WriteHeapViewsInto(heaps, words, _segmentHeapRegions);
            foreach (var (index, arena, upload, offset) in requests.HeapPatches)
            {
                var run = words.Slice(index * (int)HeapView.DwordCount, (int)HeapView.DwordCount);
                System.Runtime.InteropServices.MemoryMarshal.AsBytes(run).CopyTo(upload.Destination[offset..]);
                arena.Commit(in upload);
            }

            // A new heap member or alias can invalidate the worker's decision about where to synchronize.
            foreach (var use in requests.Images)
            {
                if (use.Request.Role is not ImageRole.Texture && HeapWriteChanged(requests, use.Expected))
                {
                    return 8;
                }
            }

            foreach (var clear in requests.DepthClears)
            {
                if (HeapWriteChanged(requests, clear.Expected) ||
                    (clear.FollowsHeapRead && TouchesHeapImage(clear.Expected) && _imageCache.IsMetadataCleared(clear.Htile, clear.BaseLayer)))
                {
                    return 8;
                }
            }

            // Likewise an image registered over memory the segment writes after the worker took its snapshot.
            if (_imageCache.LookupGeneration != requests.LookupGeneration)
            {
                foreach (var use in requests.Buffers)
                {
                    if (use.Written && _bufferCache.MayHaveImageBytes(use.Address, use.Size))
                    {
                        return 9;
                    }
                }
            }

            return -1;
        }

        private static bool HeapWriteChanged(SliceRequests requests, CachedImage image) =>
            (TouchesHeapImage(image) && !requests.HeapHeldWrites.Contains(image)) ||
            (HeapWriteNeedsOrderedPreparation(image) && !requests.HeapRefreshWrites.Contains(image));

        // After the segment is submitted: its heap runs and the heap's views stay live until that tick completes.
        private void NoteSegmentHeapSubmitted(ulong tick)
        {
            foreach (var region in _segmentHeapRegions)
            {
                region.LastUsedTick = Math.Max(region.LastUsedTick, tick);
            }

            _segmentHeapRegions.Clear();
            _heapLastBoundTick = Math.Max(_heapLastBoundTick, tick);
        }
    }

    // Writes to a related image may change which backing is sampled or need a copy between images.
    private static bool HasHeapAlias(CachedImage image) =>
        image.KeptAlias?.HeapChanged is not null || image.DimensionTwin?.HeapChanged is not null;

    private static bool TouchesHeapImage(CachedImage image) => image.HeapChanged is not null || HasHeapAlias(image);

    private static bool HeapWriteNeedsOrderedPreparation(CachedImage image) =>
        HasHeapAlias(image) || (image.HeapChanged is not null &&
            (image.KeptAlias is not null || image.DimensionTwin is not null));

    private sealed partial class RecordingHost
    {
        private const PipelineStageFlags HeapShaderStages = PipelineStageFlags.AllGraphicsBit | PipelineStageFlags.ComputeShaderBit;
        private static readonly MemoryBarrierRequest HeapReadAfterWrite = new(
            PipelineStageFlags.AllCommandsBit, HeapShaderStages, AccessFlags.MemoryWriteBit, AccessFlags.ShaderReadBit);
        private static readonly MemoryBarrierRequest HeapWriteAfterRead = new(
            HeapShaderStages, PipelineStageFlags.AllCommandsBit, AccessFlags.ShaderReadBit, AccessFlags.MemoryWriteBit);

        private int _heapItemBuffers;
        private bool _heapReadBefore;
        private int _heapCheckedBuffers;
        private bool _heapNeedsOrderedPreparation;
        private bool _heapItemNeedsOrderedPreparation;
        private bool _heapItemWrote;
        private bool _heapItemRead;
        private bool _heapWritesPending;
        private bool _heapReadsPending;
        private SliceRequests? _heapCheckedRequests;

        private void BeginHeapItem(SliceRequests requests)
        {
            if (!ReferenceEquals(_heapCheckedRequests, requests))
            {
                _heapCheckedRequests = requests;
                _heapCheckedBuffers = 0;
                _heapNeedsOrderedPreparation = false;
                _heapWritesPending = false;
                _heapReadsPending = false;
            }
            else
            {
                _heapNeedsOrderedPreparation |= _heapItemNeedsOrderedPreparation;
                _heapWritesPending |= _heapItemWrote;
                _heapReadsPending |= _heapItemRead;
            }

            _heapItemNeedsOrderedPreparation = false;
            _heapItemWrote = false;
            _heapItemRead = false;
            _heapItemBuffers = requests.Buffers.Count;
            _heapReadBefore = requests.HeapSet != 0;
        }

        // A GPU dependency can't resolve another backing or make buffer contents available in a separate image.
        private bool EarlierItemsNeedHeapPreparation(SliceRequests requests)
        {
            for (; !_heapNeedsOrderedPreparation && _heapCheckedBuffers < _heapItemBuffers; _heapCheckedBuffers++)
            {
                var use = requests.Buffers[_heapCheckedBuffers];
                _heapNeedsOrderedPreparation = use.Written && _bufferCache.MayHaveImageBytes(use.Address, use.Size);
            }

            return _heapNeedsOrderedPreparation;
        }

        // A worker's stage that reads set 1, noted for the join (its run words follow in NoteHeapWords); throws when the render
        // thread must prepare the heap between the earlier items and this one (boundary) or record the stage itself (serial).
        private void RecordHeapStage(ReadOnlySpan<BindlessHeapDescriptor> heaps)
        {
            var requests = Requests;
            if (HeapWorkersOff)
            {
                throw Serial("bindless heap", resumable: true);
            }

            if (EarlierItemsNeedHeapPreparation(requests))
            {
                NoteHeapWorker(2);
                throw new SerialRequiredException("bindless heap after an image alias or raw memory write", boundary: true);
            }

            var set = Volatile.Read(ref _presenter._heapReadySet);
            if (set == 0)
            {
                NoteHeapWorker(1);
                throw Serial("bindless heap", resumable: true);
            }

            if (requests.HeapSet != 0 && requests.HeapSet != set)
            {
                NoteHeapWorker(4);
                throw new SerialRequiredException("bindless heap set changed", boundary: true);
            }

            foreach (ref readonly var heap in heaps)
            {
                requests.AddHeapView(in heap);
            }

            requests.HeapSet = set;
            _heapItemRead = true;
            if (_heapWritesPending)
            {
                EndRendering(ScopeBreak.SliceImage);
                RequestGuestMemoryBarrier(HeapReadAfterWrite);
                _heapWritesPending = false;
                NoteHeapWorker(10);
            }

            NoteHeapWorker(0);
        }

        // The shader data a worker uploads for a stage with heap views: the join writes each view's run into it.
        private BufferView UploadHeapShaderData(uint[] shaderData, BindingLayout layout, ReadOnlySpan<BindlessHeapDescriptor> heaps)
        {
            var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(shaderData);
            var alignment = Math.Max(TransientDataAlignment, (uint)_presenter._minStorageBufferOffsetAlignment);
            if (!_arena!.TryReserve((ulong)bytes.Length, alignment, out var upload))
            {
                throw Serial("arena", resumable: true);
            }

            bytes.CopyTo(upload.Destination);
            for (var index = 0; index < heaps.Length; index++)
            {
                var offset = (int)(layout.HeapViewsDword + (uint)index * HeapView.DwordCount) * sizeof(uint);
                Requests.HeapPatches.Add((Requests.AddHeapView(in heaps[index]), _arena, upload, offset));
            }

            return new BufferView(upload.Buffer, upload.Offset, upload.Size);
        }

        private const AccessFlags HeapInputWriteAccess = AccessFlags.ShaderWriteBit | AccessFlags.ColorAttachmentWriteBit |
            AccessFlags.DepthStencilAttachmentWriteBit | AccessFlags.TransferWriteBit | AccessFlags.HostWriteBit | AccessFlags.MemoryWriteBit;

        private void CheckHeapImageWrite(CachedImage image)
        {
            if (!_worker || !TouchesHeapImage(image))
            {
                return;
            }

            if (HeapWriteNeedsOrderedPreparation(image))
            {
                if (_heapReadBefore)
                {
                    NoteHeapWorker(3);
                    throw new SerialRequiredException("image alias write after bindless heap", boundary: true);
                }

                Requests.HeapRefreshWrites.Add(image);
                _heapItemNeedsOrderedPreparation = true;
            }

            Requests.HeapHeldWrites.Add(image);
            _heapItemWrote = true;
            if (_heapReadsPending)
            {
                EndRendering(ScopeBreak.SliceImage);
                RequestGuestMemoryBarrier(HeapWriteAfterRead);
                _heapReadsPending = false;
                NoteHeapWorker(11);
            }
        }

        private void CheckHeapMemoryWrite(ulong address, ulong size)
        {
            if (_worker && _heapReadBefore && _bufferCache.MayHaveImageBytes(address, size))
            {
                NoteHeapWorker(3);
                throw new SerialRequiredException("raw image memory write after bindless heap", boundary: true);
            }
        }
    }
}
