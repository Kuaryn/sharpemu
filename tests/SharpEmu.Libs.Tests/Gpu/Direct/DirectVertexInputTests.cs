// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Direct;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Tests.Gpu.Direct;

public sealed unsafe class DirectVertexInputTests
{
    private const ulong AttributeTable = 0x10_0000;
    private const ulong BufferTable = 0x20_0000;
    private const int AttributeRegister = 2;
    private const int BufferRegister = 4;

    private readonly uint[] _attributes = GC.AllocateArray<uint>(32, pinned: true);
    private readonly uint[] _buffers = GC.AllocateArray<uint>(32 * 4, pinned: true);
    private readonly uint[] _words = GC.AllocateArray<uint>(256, pinned: true);
    private readonly uint[] _userData = [7, 9, (uint)AttributeTable, 0, (uint)BufferTable, 0, 0, 0];

    // The tables as the general path reads them: this is what a recipe draw must reproduce.
    [Fact]
    public void ADrawResolvesTheBuffersAndAttributesOfTheGeneralPath()
    {
        var random = new System.Random(1263);
        var shared = 0;
        for (var round = 0; round < 2000; round++)
        {
            var semantics = Fill(random);
            var (buffers, attributes) = General(semantics);
            shared += attributes.Length - buffers.Length;
            var input = InputOf(buffers, attributes);
            Assert.True(TryEvaluate(input));
            fixed (uint* words = _words)
            {
                var resolved = input.Resolve(words, attributes);
                Assert.Equal(buffers, resolved.Buffers);
                Assert.Equal(attributes, resolved.Attributes);
            }
        }

        Assert.True(shared > 1000);
    }

    [Fact]
    public void OnlyWhatThePipelineDependsOnEntersTheKey()
    {
        SetAttribute(0, buffer: 0, format: 0, offset: 0);
        SetAttribute(1, buffer: 1, format: 0, offset: 0);
        SetBuffer(0, 0x5000_0000, stride: 32, records: 100);
        SetBuffer(1, 0x5000_000C, stride: 32, records: 100);
        var input = InputOf([0, 1]);
        var key = KeyOf(input);

        SetBuffer(0, 0x6000_0000, stride: 32, records: 7);
        SetBuffer(1, 0x6000_000C, stride: 32, records: 7);
        Assert.Equal(key, KeyOf(input));

        SetBuffer(1, 0x6000_0010, stride: 32, records: 7);
        Assert.NotEqual(key, KeyOf(input));
        SetBuffer(1, 0x7000_0000, stride: 32, records: 7);
        Assert.NotEqual(key, KeyOf(input));
        SetBuffer(0, 0x6000_0000, stride: 36, records: 7);
        SetBuffer(1, 0x6000_000C, stride: 36, records: 7);
        Assert.NotEqual(key, KeyOf(input));
        SetBuffer(0, 0x6000_0000, stride: 32, records: 7);
        SetBuffer(1, 0x6000_000C, stride: 32, records: 7);
        SetAttribute(1, buffer: 1, format: 0x13C, offset: 0);
        Assert.NotEqual(key, KeyOf(input));
    }

    [Fact]
    public void UnreadableTablesAndSharedBuffersOfDifferentLengthsTakeTheGeneralPath()
    {
        SetAttribute(0, buffer: 0, format: 0, offset: 0);
        SetAttribute(1, buffer: 1, format: 0, offset: 0);
        SetBuffer(0, 0x5000_0000, stride: 32, records: 100);
        SetBuffer(1, 0x5000_000C, stride: 32, records: 100);
        var input = InputOf([0, 1]);
        Assert.True(TryEvaluate(input));
        SetBuffer(1, 0x5000_000C, stride: 32, records: 99);
        Assert.False(TryEvaluate(input));
        SetBuffer(1, 0x5000_000C, stride: 32, records: 100);
        _userData[BufferRegister] = 0;
        Assert.False(TryEvaluate(input));
        _userData[BufferRegister] = 0x30_0000;
        Assert.False(TryEvaluate(input));
    }

    [Fact]
    public void TheOffsetsComeFromTheScalarsTheFetchNames()
    {
        var program = new ShaderProgramInfo { UserDataBase = 8, VertexOffsetScalarRegister = 9, InstanceOffsetScalarRegister = 8 };
        var input = new DirectVertexInput(new VertexInputInfo { Stage = StageOf(program) }, 0);
        Assert.Equal((9u, 7u), (input.VertexOffset(_userData), input.InstanceOffset(_userData)));
        Assert.Equal(0, input.WordCount);
        input = InputOf([0]);
        Assert.Equal((0u, 0u), (input.VertexOffset(_userData), input.InstanceOffset(_userData)));
    }

    private uint[] Fill(System.Random random)
    {
        var semantics = Enumerable.Range(0, 32).OrderBy(_ => random.Next()).Take(random.Next(1, 9)).Select(static value => (uint)value).ToArray();
        ReadOnlySpan<uint> strides = [0, 16, 32, 32, 48];
        for (var buffer = 0; buffer < 8; buffer++)
            SetBuffer(buffer, 0x12_5000_0000ul + (ulong)random.Next(4) * 0x1000 + (ulong)random.Next(8) * 4, strides[random.Next(strides.Length)], 50, (uint)random.Next(4) << 28 | 0x24FACu);
        foreach (var semantic in semantics) SetAttribute((int)semantic, random.Next(8), random.Next(2) == 0 ? 0u : (uint)random.Next(0x200), (uint)random.Next(5) * 4, (uint)random.Next(2));
        return semantics;
    }

    private (VertexInputBuffer[] Buffers, VertexAttributeResource[] Attributes) General(uint[] semantics)
    {
        var first = semantics.Min();
        var count = (int)(semantics.Max() - first) + 1;
        var words = new uint[count + _buffers.Length];
        _attributes.AsSpan((int)first, count).CopyTo(words);
        _buffers.CopyTo(words, count);
        var tables = new VertexTableWords { FirstAttribute = first, AttributeCount = count, FirstBuffer = 0, BufferCount = 32, Words = words };
        var attributes = VertexInputResolver.ApplySemantics(semantics.Select(static semantic => semantic | semantic << 8 | 4u << 16).ToArray(), tables);
        var buffers = VertexInputResolver.MergeBuffers(attributes, 0);
        return (buffers, [.. attributes]);
    }

    private DirectVertexInput InputOf(uint[] semantics)
    {
        var (buffers, attributes) = General(semantics);
        return InputOf(buffers, attributes);
    }

    private DirectVertexInput InputOf(VertexInputBuffer[] buffers, VertexAttributeResource[] attributes) => new(new VertexInputInfo
    {
        Buffers = buffers,
        Attributes = attributes,
        FetchEmbedded = true,
        FetchAttributeRegister = AttributeRegister,
        FetchBufferRegister = BufferRegister,
        Stage = StageOf(new ShaderProgramInfo { UserDataBase = 8 }),
    }, 0);

    private ShaderStageResources StageOf(ShaderProgramInfo program) => new(program, new ResourceSnapshot { UserData = _userData });

    private bool TryEvaluate(DirectVertexInput input)
    {
        var memory = new TableMemory(this);
        fixed (uint* words = _words) return input.TryEvaluate(ref memory, _userData, words);
    }

    private DirectKey KeyOf(DirectVertexInput input)
    {
        Assert.True(TryEvaluate(input));
        var digest = new DirectDigest(default);
        fixed (uint* words = _words) input.AddKey(ref digest, words);
        return digest.Key;
    }

    private void SetAttribute(int semantic, int buffer, uint format, uint offset, uint fetch = 0) => _attributes[semantic] = (uint)buffer | format << 5 | offset << 14 | fetch << 26;

    private void SetBuffer(int buffer, ulong address, uint stride, uint records, uint word3 = 0x24FAC)
    {
        _buffers[buffer * 4] = (uint)address;
        _buffers[buffer * 4 + 1] = (uint)(address >> 32) | stride << 16;
        _buffers[buffer * 4 + 2] = records;
        _buffers[buffer * 4 + 3] = word3;
    }

    private readonly struct TableMemory(DirectVertexInputTests owner) : IDirectTableMemory
    {
        public byte* Resolve(ulong address, uint bytes)
        {
            foreach (var (table, begin) in new[] { (owner._attributes, AttributeTable), (owner._buffers, BufferTable) })
                if (address >= begin && address + bytes <= begin + (ulong)table.Length * sizeof(uint)) return (byte*)Marshal.UnsafeAddrOfPinnedArrayElement(table, 0) + (address - begin);
            return null;
        }
    }
}
