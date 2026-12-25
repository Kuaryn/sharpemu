// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Libs.Gpu.Direct;

// The vertex tables of a draw, read again for every draw. What the pipeline and the shader depend on (formats, strides and
// how the attributes share buffers) enters the recipe key; the addresses and record counts are bound per draw.
// Words: buffer count, then per attribute its table word, its placement (buffer << 16 | offset), the high half of descriptor
// word 1 and descriptor word 3, then per buffer its address (two words) and its record count.
internal sealed unsafe class DirectVertexInput
{
    private const ulong AddressMask = 0xFFFF_FFFF_FFFFul;
    private const int AttributeWords = 4;
    private const int BufferWords = 3;

    private readonly uint[] _semantics;
    private readonly uint _firstAttribute;
    private readonly int _attributeSpan;
    private readonly int _attributeRegister;
    private readonly int _bufferRegister;
    private readonly int _vertexOffsetScalar;
    private readonly int _instanceOffsetScalar;

    internal readonly int WordOffset;

    internal DirectVertexInput(VertexInputInfo input, int wordOffset)
    {
        WordOffset = wordOffset;
        _semantics = Array.ConvertAll(input.Attributes, static attribute => (uint)attribute.AttributeId);
        _firstAttribute = _semantics.Length == 0 ? 0 : _semantics.Min();
        _attributeSpan = _semantics.Length == 0 ? 0 : (int)(_semantics.Max() - _firstAttribute) + 1;
        _attributeRegister = input.FetchAttributeRegister;
        _bufferRegister = input.FetchBufferRegister;
        var program = input.Stage.Program!;
        _vertexOffsetScalar = ScalarOf(program.VertexOffsetScalarRegister);
        _instanceOffsetScalar = ScalarOf(program.InstanceOffsetScalarRegister);

        int ScalarOf(int register) =>
            register >= (int)program.UserDataBase && register - (int)program.UserDataBase < input.Stage.Resources.UserData.Length ? register - (int)program.UserDataBase : -1;
    }

    internal int AttributeCount => _semantics.Length;
    internal int WordCount => _semantics.Length == 0 ? 0 : 1 + _semantics.Length * (AttributeWords + BufferWords);

    internal uint VertexOffset(ReadOnlySpan<uint> userData) => _vertexOffsetScalar < 0 ? 0 : userData[_vertexOffsetScalar];

    internal uint InstanceOffset(ReadOnlySpan<uint> userData) => _instanceOffsetScalar < 0 ? 0 : userData[_instanceOffsetScalar];

    // False when a table is unreadable or its attributes disagree: the draw then takes the general path.
    internal bool TryEvaluate<TMemory>(ref TMemory memory, ReadOnlySpan<uint> userData, uint* words) where TMemory : IDirectTableMemory
    {
        var count = _semantics.Length;
        if (count == 0) return true;
        var attributeTable = VertexInputResolver.ReadTablePointer(userData, _attributeRegister);
        var bufferTable = VertexInputResolver.ReadTablePointer(userData, _bufferRegister);
        if (attributeTable == 0 || bufferTable == 0 || attributeTable > AddressMask || bufferTable > AddressMask) return false;
        var source = (uint*)memory.Resolve(attributeTable + (ulong)_firstAttribute * sizeof(uint), (uint)_attributeSpan * sizeof(uint));
        if (source == null) return false;
        var attributes = words + 1;
        var first = uint.MaxValue;
        var last = 0u;
        for (var index = 0; index < count; index++)
        {
            var attribute = source[_semantics[index] - _firstAttribute];
            attributes[index * AttributeWords] = attribute;
            first = Math.Min(first, attribute & 0x1F);
            last = Math.Max(last, attribute & 0x1F);
        }

        source = (uint*)memory.Resolve(bufferTable + (ulong)first * 16, (last - first + 1) * 16);
        if (source == null) return false;
        var buffers = attributes + count * AttributeWords;
        var addresses = stackalloc ulong[count];
        var bases = stackalloc ulong[count];
        var keys = stackalloc uint[count];
        var used = 0;
        for (var index = 0; index < count; index++)
        {
            var words4 = attributes + index * AttributeWords;
            var attribute = words4[0];
            var descriptor = source + ((attribute & 0x1F) - first) * 4;
            var address = ((descriptor[0] | ((ulong)descriptor[1] << 32)) + ((attribute >> 14) & 0xFFF)) & AddressMask;
            words4[2] = descriptor[1] >> 16;
            words4[3] = descriptor[3];
            var stride = (descriptor[1] >> 16) & 0x3FFF;
            var key = stride | ((attribute >> 26) & 1) << 31;
            var records = descriptor[2];
            addresses[index] = address;
            var buffer = 0;
            for (; buffer < used; buffer++)
            {
                if (keys[buffer] != key) continue;
                var lowest = Math.Min(address, bases[buffer]);
                if (address - lowest >= stride || bases[buffer] - lowest >= stride) continue;
                if (buffers[buffer * BufferWords + 2] != records) return false;
                bases[buffer] = lowest;
                break;
            }

            if (buffer == used)
            {
                keys[used] = key;
                bases[used] = address;
                buffers[used++ * BufferWords + 2] = records;
            }

            words4[1] = (uint)buffer << 16;
        }

        words[0] = (uint)used;
        for (var index = 0; index < count; index++)
        {
            ref var placement = ref attributes[index * AttributeWords + 1];
            placement |= (uint)(addresses[index] - bases[placement >> 16]);
        }

        for (var buffer = 0; buffer < used; buffer++)
        {
            buffers[buffer * BufferWords] = (uint)bases[buffer];
            buffers[buffer * BufferWords + 1] = (uint)(bases[buffer] >> 32);
        }

        for (var word = used * BufferWords; word < count * BufferWords; word++) buffers[word] = 0;
        return true;
    }

    internal void AddKey(ref DirectDigest digest, uint* words)
    {
        if (_semantics.Length == 0) return;
        digest.Add(words[0], (ulong)_semantics.Length);
        for (var index = 0; index < _semantics.Length; index++)
        {
            var attribute = words + 1 + index * AttributeWords;
            digest.Add(*(ulong*)attribute, *(ulong*)(attribute + 2));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal (ulong Address, uint Records) BufferOf(uint* words, int buffer)
    {
        var source = words + 1 + _semantics.Length * AttributeWords + buffer * BufferWords;
        return (*(ulong*)source, source[2]);
    }

    // The buffers and attributes the general path resolves from the same tables.
    internal (VertexInputBuffer[] Buffers, VertexAttributeResource[] Attributes) Resolve(uint* words, VertexAttributeResource[] template)
    {
        if (_semantics.Length == 0) return ([], []);
        var buffers = new VertexInputBuffer[words[0]];
        var attributes = new VertexAttributeResource[_semantics.Length];
        for (var index = 0; index < attributes.Length; index++)
        {
            var source = words + 1 + index * AttributeWords;
            var slot = (int)(source[1] >> 16);
            var offset = source[1] & 0xFFFF;
            var (address, records) = BufferOf(words, slot);
            var descriptor = new BufferDescriptorWords(0, source[2] << 16, records, source[3]).WithAddress(address + offset);
            attributes[index] = template[index] with
            {
                Descriptor = VertexInputResolver.WithAttributeFormat(descriptor, (source[0] >> 5) & 0x1FF),
                FetchIndex = (source[0] >> 26) & 1,
                BufferIndex = slot,
                OffsetBytes = offset,
            };
            buffers[slot] = new VertexInputBuffer(address, descriptor.Stride, records, attributes[index].FetchIndex != 0);
        }

        return (buffers, attributes);
    }
}
