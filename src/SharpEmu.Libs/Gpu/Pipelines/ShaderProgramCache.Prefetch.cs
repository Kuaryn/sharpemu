// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Pipelines;

// Prepare recorded graphics programs in order on below-normal workers. Until a live lookup validates and takes a
// candidate, its decoded code, plan and translation belong to the prefetch window, outside the stream's caches.
internal sealed partial class ShaderProgramCache
{
    internal const int DefaultPrefetchUnusedCap = 1024;

    private static readonly long BurstQuietTicks = System.Diagnostics.Stopwatch.Frequency / 5;
    private static readonly int PrefetchWorkerCount = Math.Clamp(Environment.ProcessorCount / 5, 1, 4);

    internal int PrefetchUnusedCap { get; set; } = DefaultPrefetchUnusedCap;

    private sealed record PrefetchedProgram(PrewarmStage Stage, int Position, Gen5ShaderProgram Decoded, ProgramSourceEntry Entry,
        PrefetchedTranslation? Translation);

    private sealed record PrefetchedTranslation(ShaderResourcePlan Plan, ResourceSpecialization Specialization, DeferredTranslation Translation);

    // Admission, publication and the stream's miss path share _gate. A reservation covers each queued, running, ready
    // or claimed candidate until it is dropped or the first live use finishes with its translation.
    private readonly Dictionary<ProgramKey, PrefetchedProgram> _prefetchedPrograms = new(ProgramKeyComparer.Instance);
    private readonly Dictionary<ProgramKey, TaskCompletionSource> _prefetchInFlight = new(ProgramKeyComparer.Instance);
    private IReadOnlyList<PrewarmStage>? _prefetchStages;
    private Dictionary<(ShaderStage Stage, ulong Hash, uint CodeSize, ulong ContinuationAddressOffset), int>? _prefetchPositions;
    private readonly HashSet<int> _prefetchQueued = [];
    private BlockingCollection<int>? _prefetchQueue;
    private Thread[] _prefetchWorkers = [];
    private int _prefetchNext;
    private int _prefetchReserved;
    private bool _prefetchStarted;
    private volatile bool _prefetchStopped;
    private long _lastBurstProgram;
    private long _prefetchPlanned;
    private long _prefetchUsed;
    private long _prefetchTranslationsUsed;
    private long _prefetchWaits;
    private int _prefetchFailures;

    internal long PrefetchPlanned => Interlocked.Read(ref _prefetchPlanned);
    internal long PrefetchUsed => Interlocked.Read(ref _prefetchUsed);
    internal long PrefetchTranslationsUsed => Interlocked.Read(ref _prefetchTranslationsUsed);

    // Tests can run the queued work on their own thread.
    internal bool PrefetchWorkersDisabled { get; set; }

    internal void StartPrefetch()
    {
        if (Volatile.Read(ref _prefetchStarted) || _host.ShaderPrewarm is not { } list)
        {
            return;
        }

        lock (_gate)
        {
            if (_prefetchStarted || _prefetchStopped)
            {
                return;
            }

            Volatile.Write(ref _prefetchStarted, true);
            var stages = list.LoadedStageSequence();
            if (stages.Count == 0)
            {
                return;
            }

            _prefetchStages = stages;
            _prefetchPositions = [];
            for (var index = 0; index < stages.Count; index++)
            {
                var code = stages[index].Record.CodeKey;
                _prefetchPositions.TryAdd((stages[index].Record.Stage, code.Hash, code.CodeSize, code.ContinuationAddressOffset), index);
            }

            if (!PrefetchWorkersDisabled)
            {
                var queue = new BlockingCollection<int>();
                _prefetchQueue = queue;
                _prefetchWorkers = new Thread[PrefetchWorkerCount];
                for (var worker = 0; worker < _prefetchWorkers.Length; worker++)
                {
                    var thread = new Thread(() => RunPrefetch(queue))
                    {
                        IsBackground = true, Priority = ThreadPriority.BelowNormal, Name = $"SharpEmu program prefetch {worker}",
                    };
                    _prefetchWorkers[worker] = thread;
                    thread.Start();
                }
            }

            SchedulePrefetch();
            Console.Error.WriteLine($"[LOADER][INFO] Program prefetch: records={stages.Count} workers={_prefetchWorkers.Length} " +
                $"unused_cap={PrefetchUnusedCap}");
        }
    }

    internal void CancelPrefetch() => _prefetchStopped = true;

    internal void StopPrefetch()
    {
        CancelPrefetch();
        Thread[] workers;
        lock (_gate)
        {
            Volatile.Write(ref _prefetchStarted, true);
            _prefetchQueue?.CompleteAdding();
            workers = _prefetchWorkers;
        }

        foreach (var worker in workers)
        {
            worker.Join();
        }

        lock (_gate)
        {
            _prefetchQueue?.Dispose();
            _prefetchQueue = null;
            _prefetchWorkers = [];
            _prefetchStages = null;
            _prefetchPositions = null;
            _prefetchReserved -= _prefetchQueued.Count + _prefetchedPrograms.Count;
            _prefetchQueued.Clear();
            _prefetchedPrograms.Clear();
        }
    }

    private void NoteCreatedProgram(ShaderSource source)
    {
        if (_speculative || source.Stage is not (ShaderStage.Vertex or ShaderStage.Pixel))
        {
            return;
        }

        Volatile.Write(ref _lastBurstProgram, System.Diagnostics.Stopwatch.GetTimestamp());
        lock (_gate)
        {
            if (_prefetchPositions?.TryGetValue((source.Stage, source.Hash, source.CodeSize, source.ContinuationAddressOffset),
                    out var position) == true)
            {
                _prefetchNext = Math.Max(_prefetchNext, position + 1);
                SchedulePrefetch();
            }
        }
    }

    // Under _gate. Work skipped or rejected by a worker immediately makes room for the next record.
    private void SchedulePrefetch()
    {
        while (!_prefetchStopped && _prefetchStages is { } stages && _prefetchNext < stages.Count &&
            _prefetchReserved < PrefetchUnusedCap)
        {
            var next = _prefetchNext++;
            _prefetchQueued.Add(next);
            _prefetchReserved++;
            _prefetchQueue?.Add(next);
        }
    }

    internal bool IsPrefetchScheduled(int position)
    {
        lock (_gate)
        {
            return _prefetchQueued.Contains(position);
        }
    }

    private void RunPrefetch(BlockingCollection<int> queue)
    {
        foreach (var position in queue.GetConsumingEnumerable())
        {
            while (!_prefetchStopped && System.Diagnostics.Stopwatch.GetTimestamp() - Volatile.Read(ref _lastBurstProgram) < BurstQuietTicks)
            {
                Thread.Sleep(50);
            }

            if (_prefetchStopped)
            {
                return;
            }

            PrefetchStage(_prefetchStages![position], position);
        }
    }

    internal bool PrefetchStage(PrewarmStage stage, int position)
    {
        lock (_gate)
        {
            if (_prefetchStopped)
            {
                return false;
            }

            if (!_prefetchQueued.Remove(position))
            {
                if (_prefetchReserved >= PrefetchUnusedCap)
                {
                    return false;
                }

                _prefetchReserved++;
            }
        }

        var retained = false;
        var previous = SubmissionScheduler.ThrowOnFatal;
        SubmissionScheduler.ThrowOnFatal = true;
        try
        {
            retained = PrefetchStageCore(stage, position);
            return retained;
        }
        catch (Exception exception)
        {
            // A bad recording falls back to live planning when the guest actually requests the program.
            if (Interlocked.Increment(ref _prefetchFailures) <= 8)
            {
                Console.Error.WriteLine($"[LOADER][WARN] Program prefetch failed: position={position} error={exception.Message}");
            }

            return false;
        }
        finally
        {
            SubmissionScheduler.ThrowOnFatal = previous;
            if (!retained)
            {
                ReleasePrefetchSlot();
            }
        }
    }

    private bool PrefetchStageCore(PrewarmStage stage, int position)
    {
        var record = stage.Record;
        var code = stage.Code;
        if (record.Stage is not (ShaderStage.Vertex or ShaderStage.Pixel) || record.Options.Tessellation is not null ||
            record.Options.TessellationHull is not null || record.UserDataCount > UserScalarRegisters.Capacity ||
            code.FrontendDomain != 0 || code.Generation != _context.TargetGeneration || record.CodeKey != code.Key)
        {
            return false;
        }

        var registered = record.Registered with { Frontend = null, FrontendUserData = code.FrontendUserData };
        var source = new ShaderSource(registered, record.Hash, new uint[record.UserDataCount], record.UserDataBase, record.Stage);
        if ((source.Hash, source.CodeSize, source.Address, source.ContinuationAddressOffset) != code.Key)
        {
            return false;
        }

        var key = KeyFor(source, record.Options);
        var completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        lock (_gate)
        {
            if (_prefetchStopped || _programs.ContainsKey(key) || _rejectedPrograms.ContainsKey(key) ||
                _prefetchedPrograms.ContainsKey(key) || !_prefetchInFlight.TryAdd(key, completion))
            {
                return false;
            }
        }

        try
        {
            if (!TryDecodeGraphicsPrewarm(code, record.Stage, null, out var program, out _, out _) ||
                program.Instructions.Any(instruction => instruction.Opcode == "SSwappcB64" ||
                    (code.Fused is null && instruction.Opcode == "SSetpcB64")))
            {
                return false;
            }

            var entry = CreateEntry(source, record.Options, program);
            if (_prefetchStopped)
            {
                return false;
            }

            var translation = PrefetchTranslation(source, record, entry, key);
            lock (_gate)
            {
                if (_prefetchStopped)
                {
                    return false;
                }

                _prefetchedPrograms.Add(key, new(stage, position, program, entry, translation));
                Interlocked.Increment(ref _prefetchPlanned);
                return true;
            }
        }
        finally
        {
            lock (_gate)
            {
                _prefetchInFlight.Remove(key);
                completion.SetResult();
            }
        }
    }

    private PrefetchedTranslation? PrefetchTranslation(ShaderSource source, StagePrewarmRecord record, ProgramSourceEntry entry, ProgramKey key)
    {
        var plan = entry.Plan;
        try
        {
            if (GraphicsPrewarmResources(plan, record.Specialization, out var specialization) is not { } resources)
            {
                return null;
            }

            var layout = AllocatePermutationLayout(source, record.Options, entry.Program, plan, resources, record.PushDataCursor);
            var request = BuildRequest(source, record.Options, entry, resources, layout);
            var translated = TranslatePermutation(source, key, specialization, layout, request, null, out var compiled, out var error);
            return translated && compiled is not null
                ? new(plan, specialization, new DeferredTranslation(resources, layout, request, translated, compiled, error))
                : null;
        }
        catch (Exception exception) when (exception is ResourcePlanException or InvalidOperationException or ArgumentException)
        {
            return null;
        }
    }

    // Under _gate. A declared shader hash is not proof that the recording contains the live instructions.
    private PrefetchedProgram? TakePrefetchedProgram(ProgramKey key, ShaderSource source)
    {
        if (_prefetchStopped || !_prefetchedPrograms.Remove(key, out var candidate))
        {
            return null;
        }

        var capture = candidate.Stage.Code;
        var decodedKey = (source.Hash, source.CodeSize, source.ContinuationAddressOffset);
        if (candidate.Stage.Record.UserDataBase == source.UserDataBase && LiveCodeMatches(source, capture) &&
            (_decoded.TryAdd(decodedKey, candidate.Decoded) ||
                (_codeCaptures.TryGetValue(decodedKey, out var prior) && SameCode(prior, capture))))
        {
            _codeCaptures.TryAdd(decodedKey, capture);
            _prefetchNext = Math.Max(_prefetchNext, candidate.Position + 1);
            Volatile.Write(ref _lastBurstProgram, System.Diagnostics.Stopwatch.GetTimestamp());
            var used = Interlocked.Increment(ref _prefetchUsed);
            if (used is 1 or 10 or 100 or 1000 || used % 500 == 0)
            {
                Console.Error.WriteLine($"[LOADER][INFO] Program prefetch: used={used} planned={PrefetchPlanned} " +
                    $"unused={_prefetchedPrograms.Count} translations_used={PrefetchTranslationsUsed} " +
                    $"stream_waits={Interlocked.Read(ref _prefetchWaits)}");
            }

            return candidate;
        }

        _prefetchReserved--;
        SchedulePrefetch();
        return null;
    }

    private bool LiveCodeMatches(ShaderSource source, ShaderCodeCapture capture)
    {
        if (source.Registered.Frontend is not null || source.Address != capture.Address || capture.Ranges.Length == 0)
        {
            return false;
        }

        var liveFused = Gen5ShaderTranslator.TryGetFusedProgramParts(_context, source.Address, out var continuation, out _);
        if (capture.Fused is { } fused
            ? !liveFused || fused.ContinuationAddress != continuation || continuation != source.Registered.ContinuationAddress ||
                fused.Descriptor is not { } recorded ||
                !Gen5ShaderTranslator.TryGetFusedProgramDescriptor(_context, source.Address, out var descriptor) ||
                recorded.EntrySizeBytes != descriptor.EntrySizeBytes || recorded.ContinuationSizeBytes != descriptor.ContinuationSizeBytes ||
                recorded.OriginalEntryAddress != descriptor.OriginalEntryAddress
            : liveFused || source.Registered.IsFused)
        {
            return false;
        }

        Span<byte> bytes = stackalloc byte[512];
        foreach (var range in capture.Ranges)
        {
            for (var offset = 0; offset < range.Bytes.Length; offset += bytes.Length)
            {
                var recordedBytes = range.Bytes.AsSpan(offset, Math.Min(bytes.Length, range.Bytes.Length - offset));
                var liveBytes = bytes[..recordedBytes.Length];
                if (!_context.Memory.TryRead(range.Address + (ulong)offset, liveBytes) || !liveBytes.SequenceEqual(recordedBytes))
                {
                    return false;
                }
            }
        }

        return true;
    }

    private static bool SameCode(ShaderCodeCapture prior, ShaderCodeCapture capture)
    {
        if (ReferenceEquals(prior, capture))
        {
            return true;
        }

        if (prior.Address != capture.Address || prior.Generation != capture.Generation || prior.FrontendDomain != 0 ||
            prior.Fused != capture.Fused || prior.Ranges.Length != capture.Ranges.Length)
        {
            return false;
        }

        for (var index = 0; index < prior.Ranges.Length; index++)
        {
            var left = prior.Ranges[index];
            var right = capture.Ranges[index];
            if (left.Address != right.Address || !left.Bytes.AsSpan().SequenceEqual(right.Bytes))
            {
                return false;
            }
        }

        return true;
    }

    private void ReleasePrefetchSlot()
    {
        lock (_gate)
        {
            _prefetchReserved--;
            SchedulePrefetch();
        }
    }

    private DeferredTranslation? TakePrefetchedTranslation(PrefetchedTranslation? prefetched, ShaderResourcePlan plan,
        ResourceSpecialization specialization, uint pushDataCursor)
    {
        if (prefetched is null || !ReferenceEquals(prefetched.Plan, plan) ||
            !StartsAt(prefetched.Translation.Layout, pushDataCursor) || !prefetched.Specialization.Equals(specialization))
        {
            return null;
        }

        Interlocked.Increment(ref _prefetchTranslationsUsed);
        return prefetched.Translation;
    }

    // Wait outside _gate so the worker can publish or abandon its candidate.
    private void WaitForPrefetch(Task planning)
    {
        Interlocked.Increment(ref _prefetchWaits);
        using var clockHold = GuestClockHold.Scope.Begin();
        using var stall = HostCompileStall.Shared.Begin();
        _ = Task.WaitAny(planning);
    }
}
