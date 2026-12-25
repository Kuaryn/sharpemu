// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.ShaderCompiler.Vulkan;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// The programs a scene brings are planned and translated ahead of the stream from the prewarm list's stage records, in
// the order an earlier session created them, so their first draws do not plan and translate them one at a time.
[Collection(SchedulingStateCollection.Name)]
public sealed class ProgramPrefetchTests : IDisposable
{
    private const ulong CodeAddress = PipelineTestGuest.MemoryBase + 0x1_0000;
    private const ulong HeaderAddress = PipelineTestGuest.MemoryBase + 0x8000;
    private const ulong SecondCodeAddress = PipelineTestGuest.MemoryBase + 0x2_0000;
    private const ulong SecondHeaderAddress = PipelineTestGuest.MemoryBase + 0x9000;
    private const ulong BufferAddress = PipelineTestGuest.MemoryBase + 0x4_0000;

    // buffer_load_format_x v1 instead of v0: another program than FormatLoadProgram.
    private static readonly uint[] SecondLoadProgram = [0xE0000000, 0x80000100, 0xBF810000];

    // buffer_store_format_x v0, off, s[0:3], 0 then s_endpgm: a formatted store keeps its buffer's format in the module, so
    // two formats are two specializations.
    private static readonly uint[] FormatStoreProgram = [0xE0100000, 0x80000000, 0xBF810000];

    // buffer_load_format_x v2: a program no session recorded.
    private static readonly uint[] UnrecordedLoadProgram = [0xE0000000, 0x80000200, 0xBF810000];
    private const ulong UnrecordedCodeAddress = PipelineTestGuest.MemoryBase + 0x3_0000;
    private const ulong UnrecordedHeaderAddress = PipelineTestGuest.MemoryBase + 0xA000;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "SharpEmuTests", Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    private ShaderPrewarmList Open() => ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not open.");

    private static byte[] Compile(ShaderCompileRequest request)
    {
        Assert.True(Gen5SpirvTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return shader.Spirv;
    }

    private static StageCompileOptions PixelOptions(uint enable = 2, uint address = 2) => new()
    {
        PixelInfo = new PixelInputInfo { InputCount = 1 },
        PixelOutputs = [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float)],
        PixelInputEnable = enable,
        PixelInputAddress = address,
    };

    private static PipelineTestGuest Guest(ShaderPrewarmList list, uint[]? first = null, Func<ShaderCompileRequest, byte[]>? compile = null)
    {
        var guest = new PipelineTestGuest(compile ?? Compile);
        guest.Host.ShaderPrewarm = list;
        guest.Programs.PrefetchWorkersDisabled = true;
        guest.RegisterProgram(CodeAddress, HeaderAddress, first ?? PipelineTestGuest.FormatLoadProgram);
        guest.RegisterProgram(SecondCodeAddress, SecondHeaderAddress, SecondLoadProgram);
        return guest;
    }

    private static void Draw(PipelineTestGuest guest, ulong codeAddress, uint format = BufferDescriptorWords.Format32UInt,
        StageCompileOptions? options = null)
    {
        var cursor = 0u;
        var userData = PipelineTestGuest.BufferDescriptor(BufferAddress, 4, 64, format);
        guest.Programs.GetOrCompile(guest.Source(codeAddress, ShaderStage.Pixel, userData), options ?? PixelOptions(), ref cursor, out _);
    }

    // A session that draws the given programs in order, so the list records their stages in that order.
    private byte[][] Record(uint[]? first, params ulong[] codeAddresses)
    {
        using var list = Open();
        var guest = Guest(list, first);
        foreach (var codeAddress in codeAddresses)
        {
            Draw(guest, codeAddress);
        }

        return [.. guest.Compiler.Shaders.Select(static shader => shader.Spirv)];
    }

    [Fact]
    public void APrefetchedProgramLeavesTheStreamOnlyItsModuleToCreate()
    {
        var recorded = Record(null, CodeAddress);

        using var list = Open();
        var stage = Assert.Single(list.LoadedStageSequence());
        var guest = Guest(list);
        Assert.True(guest.Programs.PrefetchStage(stage, 0));
        Assert.Single(guest.Compiler.Shaders);
        Assert.Empty(guest.Host.Modules);

        Draw(guest, CodeAddress);

        // The stream translated nothing: its module is the prefetched translation, the same SPIR-V the first session made.
        Assert.Single(guest.Compiler.Shaders);
        Assert.Equal(recorded[0], Assert.IsType<FakeCompiledShader>(Assert.Single(guest.Host.CompiledShaders)).Spirv);
        Assert.Equal(1, guest.Programs.PrefetchUsed);
        Assert.Equal(1, guest.Programs.PrefetchTranslationsUsed);

        // A program the cache has already is not planned again.
        Assert.False(guest.Programs.PrefetchStage(stage, 0));
    }

    [Fact]
    public void TheStreamCreatingARecordedProgramQueuesTheProgramsRecordedAfterIt()
    {
        Record(null, CodeAddress, SecondCodeAddress);

        using var list = Open();
        var stages = list.LoadedStageSequence();
        Assert.Equal(2, stages.Count);
        var guest = Guest(list);
        Assert.False(guest.Programs.IsPrefetchScheduled(1));

        Draw(guest, CodeAddress);

        Assert.True(guest.Programs.IsPrefetchScheduled(1));
        Assert.True(guest.Programs.PrefetchStage(stages[1], 1));
        var translations = guest.Compiler.Shaders.Count;
        Draw(guest, SecondCodeAddress);
        Assert.Equal(translations, guest.Compiler.Shaders.Count);
        Assert.Equal(1, guest.Programs.PrefetchUsed);
        Assert.Equal(2, guest.Host.CompiledShaders.Count);
    }

    [Fact]
    public void APrefetchedTranslationServesOnlyTheSpecializationItWasMadeFor()
    {
        // A formatted store keeps its buffer's format in the module: two formats are two specializations.
        Record(FormatStoreProgram, CodeAddress);

        using var list = Open();
        var guest = Guest(list, FormatStoreProgram);
        Assert.True(guest.Programs.PrefetchStage(Assert.Single(list.LoadedStageSequence()), 0));

        // Another buffer format: the stream translates its own permutation and discards the prefetched one.
        Draw(guest, CodeAddress, BufferDescriptorWords.Format32x4UInt);
        Assert.Equal(2, guest.Compiler.Shaders.Count);
        Assert.Equal(0, guest.Programs.PrefetchTranslationsUsed);
        Assert.Equal(1, guest.Programs.PrefetchUsed);

        Draw(guest, CodeAddress);
        Assert.Equal(3, guest.Compiler.Shaders.Count);
        Assert.Equal(0, guest.Programs.PrefetchTranslationsUsed);
    }

    [Theory]
    [InlineData(0x0002u, 0x2002u)]
    [InlineData(0x2002u, 0x0002u)]
    public void EachPixelInputMaskMustMatchTheLiveDraw(uint recordedEnable, uint recordedAddress)
    {
        byte[] recorded;
        using (var list = Open())
        {
            var guest = Guest(list);
            Draw(guest, CodeAddress, options: PixelOptions(recordedEnable, recordedAddress));
            recorded = Assert.Single(guest.Compiler.Shaders).Spirv;
        }

        var live = PixelOptions(0x2002, 0x2002);
        var cold = new PipelineTestGuest(Compile);
        cold.RegisterProgram(CodeAddress, HeaderAddress, PipelineTestGuest.FormatLoadProgram);
        Draw(cold, CodeAddress, options: live);
        var expected = Assert.Single(cold.Compiler.Shaders).Spirv;
        Assert.False(recorded.AsSpan().SequenceEqual(expected));

        using var replay = Open();
        var prefetched = Guest(replay);
        Assert.True(prefetched.Programs.PrefetchStage(Assert.Single(replay.LoadedStageSequence()), 0));
        Draw(prefetched, CodeAddress, options: live);

        Assert.Equal(expected, Assert.IsType<FakeCompiledShader>(Assert.Single(prefetched.Host.CompiledShaders)).Spirv);
        Assert.Equal(0, prefetched.Programs.PrefetchTranslationsUsed);
    }

    [Fact]
    public void ADeclaredHashCannotSubstituteRecordedBytesForLiveCode()
    {
        // Same shader size and binary-info hash, with a patched V_MOV destination in the live code.
        uint[] original = [ShaderBinaryInfo.MarkerWord, 1, 0x7E000280, 0xBF810000, 0, 0, 0, 0, 0x10203040, 0x50607080, 0];
        uint[] patched = [.. original];
        patched[2] = 0x7E020280;
        Record(original, CodeAddress);

        using var list = Open();
        var stage = Assert.Single(list.LoadedStageSequence());
        var guest = Guest(list, patched);
        Assert.Equal(stage.Record.Hash, guest.Source(CodeAddress, ShaderStage.Pixel, []).Hash);
        Assert.True(guest.Programs.PrefetchStage(stage, 0));
        Draw(guest, CodeAddress);

        var move = Assert.Single(guest.Compiler.Requests.Last().Program.Instructions, instruction => instruction.Opcode == "VMovB32");
        Assert.Equal(patched[2], move.Words[0]);
        Assert.Equal(0, guest.Programs.PrefetchUsed);
    }

    [Fact]
    public void RejectedWorkerPlanningFallsBackWithoutInvokingTheFatalHandler()
    {
        uint[] fetch = [0xF4080303, 0xFA000000, 0x02020B08, 0xE00C2000, 0x80030401, 0xBF810000];
        using (var recording = Open())
        {
            var recorded = Guest(recording, fetch);
            var source = recorded.Source(CodeAddress, ShaderStage.Vertex, new uint[8]);
            var capture = new ShaderCodeCapture
            {
                Hash = source.Hash, CodeSize = source.CodeSize, Address = source.Address, Generation = Generation.Gen5,
                Ranges = [new CodeRange(source.Address, System.Runtime.InteropServices.MemoryMarshal.AsBytes(fetch.AsSpan()).ToArray())],
            };
            recording.RecordStage(capture, 1, new StagePrewarmRecord
            {
                Stage = source.Stage, CodeKey = capture.Key, Registered = source.Registered, Hash = source.Hash,
                UserDataBase = 0, UserDataCount = 8, PushDataCursor = 0, Specialization = new(),
                Options = new StageCompileOptions
                {
                    // The recorded attribute table is empty although the program fetches attribute 0.
                    VertexInfo = new VertexInputInfo { FetchEmbedded = true, FetchAttributeRegister = 4, FetchBufferRegister = 6 },
                },
            });
        }
        Record(null, SecondCodeAddress);

        using var list = Open();
        var guest = Guest(list, fetch);
        using var fatal = new FatalScope();
        guest.Programs.PrefetchWorkersDisabled = false;
        guest.Programs.PrefetchUnusedCap = 1;
        bool planned;
        try
        {
            guest.Programs.StartPrefetch();
            planned = SpinWait.SpinUntil(() => guest.Programs.PrefetchPlanned == 1, TimeSpan.FromSeconds(5));
        }
        finally
        {
            guest.Programs.StopPrefetch();
        }

        Assert.Empty(fatal.Messages);
        Assert.True(planned);
        var liveSource = guest.Source(CodeAddress, ShaderStage.Vertex, new uint[8]);
        var descriptor = PipelineTestGuest.BufferDescriptor(BufferAddress, 16, 4, BufferDescriptorWords.Format32x4UInt);
        var live = new StageCompileOptions
        {
            VertexInfo = new VertexInputInfo
            {
                FetchEmbedded = true, FetchAttributeRegister = 4, FetchBufferRegister = 6,
                Attributes = [new VertexAttributeResource(new(descriptor[0], descriptor[1], descriptor[2], descriptor[3]), 4, 4, 0, 0, 0, 0)],
                Buffers = [new VertexInputBuffer(BufferAddress, 16, 4)],
            },
        };
        var cursor = 0u;
        Assert.True(guest.Programs.GetOrCompile(liveSource, live, ref cursor, out _).IsValid);
    }

    [Fact]
    public void RejectedRecordReleasesItsSlotWithoutAnotherStreamLookup()
    {
        Record(null, CodeAddress, SecondCodeAddress);
        using var list = Open();
        var stages = list.LoadedStageSequence();
        var guest = Guest(list);
        guest.Programs.PrefetchUnusedCap = 1;
        guest.Programs.StartPrefetch();
        Assert.True(guest.Programs.IsPrefetchScheduled(0));
        var unusableCode = new ShaderCodeCapture
        {
            Hash = stages[0].Code.Hash, Address = CodeAddress, CodeSize = stages[0].Code.CodeSize,
            Generation = Generation.Gen5, Ranges = [],
        };

        Assert.False(guest.Programs.PrefetchStage(stages[0] with { Code = unusableCode }, 0));
        Assert.True(guest.Programs.IsPrefetchScheduled(1));
        Assert.True(guest.Programs.PrefetchStage(stages[1], 1));
    }

    [Fact]
    public async Task StopJoinsAnActiveWorkerAndDoesNotRefillOrRestart()
    {
        Record(null, CodeAddress, SecondCodeAddress);
        using var list = Open();
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var guest = Guest(list, compile: request =>
        {
            entered.Set();
            Assert.True(release.Wait(TimeSpan.FromSeconds(10)));
            return Compile(request);
        });
        guest.Programs.PrefetchWorkersDisabled = false;
        guest.Programs.PrefetchUnusedCap = 1;
        guest.Programs.StartPrefetch();
        Task? stop = null;
        try
        {
            Assert.True(entered.Wait(TimeSpan.FromSeconds(5)));
            stop = Task.Run(() => guest.Programs.StopPrefetch());
            Assert.NotSame(stop, await Task.WhenAny(stop, Task.Delay(100)));
        }
        finally
        {
            release.Set();
            await (stop ?? Task.Run(() => guest.Programs.StopPrefetch())).WaitAsync(TimeSpan.FromSeconds(5));
        }

        guest.Programs.StartPrefetch();
        Assert.False(guest.Programs.IsPrefetchScheduled(1));
        Assert.Single(guest.Compiler.Shaders);
        Assert.Equal(0, guest.Programs.PrefetchPlanned);
    }

    [Fact]
    public async Task AWorkerDoesNotPlanWhileTheStreamIsAlreadyDecodingTheProgram()
    {
        Record(null, CodeAddress);
        using var list = Open();
        using var decoding = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var prefetchStarted = new ManualResetEventSlim();
        using var translationStarted = new ManualResetEventSlim();
        var guest = Guest(list, compile: request =>
        {
            translationStarted.Set();
            return Compile(request);
        });
        var stage = Assert.Single(list.LoadedStageSequence());
        var programs = new ShaderProgramCache(new CpuContext(new PausedDecodeMemory(guest.Memory, Read), Generation.Gen5), guest.Compiler,
            guest.Host) { PrefetchWorkersDisabled = true };
        var source = guest.Source(CodeAddress, ShaderStage.Pixel,
            PipelineTestGuest.BufferDescriptor(BufferAddress, 4, 64, BufferDescriptorWords.Format32UInt));
        var stream = Task.Run(() =>
        {
            var cursor = 0u;
            programs.GetOrCompile(source, PixelOptions(), ref cursor, out _);
        });
        Task<bool>? prefetch = null;
        try
        {
            Assert.True(decoding.Wait(TimeSpan.FromSeconds(5)));
            prefetch = Task.Run(() =>
            {
                prefetchStarted.Set();
                return programs.PrefetchStage(stage, 0);
            });
            Assert.True(prefetchStarted.Wait(TimeSpan.FromSeconds(5)));
            Assert.False(translationStarted.Wait(TimeSpan.FromMilliseconds(200)));
        }
        finally
        {
            release.Set();
            await stream.WaitAsync(TimeSpan.FromSeconds(5));
            if (prefetch is not null)
            {
                await prefetch.WaitAsync(TimeSpan.FromSeconds(5));
            }
        }

        Assert.Single(guest.Compiler.Requests);

        // Pause only the live decoder. The worker reads the copy from the recording.
        bool Read(ulong address, Span<byte> bytes)
        {
            if (address == CodeAddress)
            {
                decoding.Set();
                Assert.True(release.Wait(TimeSpan.FromSeconds(10)));
            }

            return guest.Memory.TryRead(address, bytes);
        }
    }

    private delegate bool ReadMemory(ulong address, Span<byte> bytes);

    private sealed class PausedDecodeMemory(ICpuMemory inner, ReadMemory read) : ICpuMemory, ICpuMemoryWrapper
    {
        public ICpuMemory Inner => inner;
        public bool TryRead(ulong address, Span<byte> bytes) => read(address, bytes);
        public bool TryWrite(ulong address, ReadOnlySpan<byte> bytes) => inner.TryWrite(address, bytes);
    }

    [Fact]
    public void TheStreamsFirstLookupPreparesTheRecordedProgramsBeforeTheStreamMeetsThem()
    {
        // A scene's programs used to be queued only once the stream created the first of them, so the workers began when the
        // scene's burst did. Now the stream's first lookup of any program (here one no session recorded) queues the records.
        Record(null, CodeAddress, SecondCodeAddress);

        using var list = Open();
        var stages = list.LoadedStageSequence();
        var guest = Guest(list);
        guest.RegisterProgram(UnrecordedCodeAddress, UnrecordedHeaderAddress, UnrecordedLoadProgram);

        Draw(guest, UnrecordedCodeAddress);

        Assert.True(guest.Programs.IsPrefetchScheduled(0));
        Assert.True(guest.Programs.IsPrefetchScheduled(1));
        Assert.True(guest.Programs.PrefetchStage(stages[0], 0));
        Assert.True(guest.Programs.PrefetchStage(stages[1], 1));
        var translations = guest.Compiler.Shaders.Count;

        Draw(guest, CodeAddress);
        Draw(guest, SecondCodeAddress);

        // Neither program was planned or translated on the stream.
        Assert.Equal(translations, guest.Compiler.Shaders.Count);
        Assert.Equal(2, guest.Programs.PrefetchUsed);
        Assert.Equal(2, guest.Programs.PrefetchTranslationsUsed);
    }

    [Fact]
    public void AtMostTheUnusedCapOfPreparedProgramsWaitAhead()
    {
        Record(null, CodeAddress, SecondCodeAddress);

        using var list = Open();
        var stages = list.LoadedStageSequence();
        var guest = Guest(list);
        guest.Programs.PrefetchUnusedCap = 1;

        guest.Programs.StartPrefetch();
        Assert.True(guest.Programs.IsPrefetchScheduled(0));
        Assert.False(guest.Programs.IsPrefetchScheduled(1));

        // Planned and not taken yet, the entry fills the cap.
        Assert.True(guest.Programs.PrefetchStage(stages[0], 0));
        Assert.False(guest.Programs.IsPrefetchScheduled(1));

        // The stream takes it: the next record in order is queued.
        Draw(guest, CodeAddress);
        Assert.True(guest.Programs.IsPrefetchScheduled(1));
    }
}
