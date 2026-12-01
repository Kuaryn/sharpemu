// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.ShaderCompiler.Tests.Resources;
using SharpEmu.ShaderCompiler.Vulkan;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed class Gen5NormalizedBufferLoadTests
{
    [Theory]
    [InlineData(2, 44u, false)]
    [InlineData(2, 45u, true)]
    [InlineData(8, 1u, false)]
    [InlineData(8, 2u, true)]
    [InlineData(10, 37u, false)]
    [InlineData(10, 38u, true)]
    [InlineData(11, 30u, false)]
    [InlineData(11, 31u, true)]
    [InlineData(16, 7u, false)]
    [InlineData(16, 8u, true)]
    public void NormalizedLoadsMatchCorrectlyRoundedFloatForEveryInput(int width, uint format, bool signed)
    {
        uint raw = 0;
        var executor = new SpirvExecutor(Compile(format, typed: false))
        {
            UseReciprocalForFloatDivision = true,
            HostWord = (name, path) => name == "guestBuffers" && path == ".0.0.0" ? raw : null,
        };

        var limit = 1u << width;
        for (; raw < limit; raw++)
        {
            executor.Run(_ => 0, (_, _) => throw new InvalidOperationException("Expected a bound buffer store"));
            var actual = executor.ReadVariable("guestBuffers", ".0.0.1");
            var expected = ReferenceBits(raw, width, signed);
            if (expected != actual)
                Assert.Fail($"Raw {raw:X4}: expected {expected:X8}, got {actual:X8}");
        }
    }

    [Fact]
    public void RuntimeDescriptorDecodesNormalizedFormats()
    {
        var program = Program(
            ReadFirstLane(0, 12, 0),
            MoveScalar(4, 13, 0),
            ScalarLoad(8, 12, 16, count: 4),
            BufferLoad(16, 16, formatted: true),
            BufferStore(24, 4),
            EndProgram(32));
        var plan = Extract(program, userDataCount: 8);
        Assert.True(plan.Memory.Find(16)!.DeviceDescriptor);
        plan.Info.UsesDeviceAddressFallback = true;
        var spirv = Compile(plan, ResourceSpecialization.Default(plan.Info));
        Assert.DoesNotContain((ushort)SpirvOp.FDiv, new SpirvModuleInspector(spirv).Opcodes);
        Gen5MipStatisticsTests.ValidateWhenAvailable(spirv);
        var executor = new SpirvExecutor(spirv);

        foreach (var (width, unorm, snorm) in new[] { (2, 44u, 45u), (8, 1u, 2u), (10, 37u, 38u), (11, 30u, 31u), (16, 7u, 8u) })
        {
            var half = 1u << (width - 1);
            foreach (var raw in new[] { 0u, 1u, half - 1, half, half + 1, 2 * half - 1, 0xFC6Fu & (2 * half - 1) })
            {
                Check(unorm, false, raw, width);
                Check(snorm, true, raw, width);
            }
        }

        void Check(uint format, bool signed, uint raw, int width)
        {
            var descriptorWord3 = (format << 12) | DescriptorConstants.IdentityDestinationSelect;
            var result = Assert.IsType<object[]>(executor.RunFunction("decodeTypedElement",
                (ulong)raw, 0ul, 0ul, 0ul, 0ul, 0ul, 4ul, (ulong)descriptorWord3, 1ul));
            Assert.Equal((ulong)ReferenceBits(raw, width, signed), (ulong)result[0]);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NormalizedLoadsEmitNoFloatDivision(bool typed)
    {
        var spirv = Compile(8, typed);
        var executor = new SpirvExecutor(spirv)
        {
            UseReciprocalForFloatDivision = true,
            HostWord = (name, path) => name == "guestBuffers" && path == ".0.0.0" ? 0xFC6Ful : null,
        };
        executor.Run(_ => 0, (_, _) => throw new InvalidOperationException("Expected a bound buffer store"));
        Assert.Equal(0xBCE4_41C9ul, executor.ReadVariable("guestBuffers", ".0.0.1"));
        var opcodes = new SpirvModuleInspector(spirv).Opcodes;
        Assert.DoesNotContain((ushort)SpirvOp.FDiv, opcodes);
        Assert.DoesNotContain((ushort)SpirvOp.FMul, opcodes);
        Gen5MipStatisticsTests.ValidateWhenAvailable(spirv);
    }

    private static byte[] Compile(uint format, bool typed)
    {
        var load = BufferLoad(0, 4, formatted: true);
        if (typed)
        {
            load = load with
            {
                Encoding = Gen5ShaderEncoding.Mtbuf,
                Opcode = "T" + load.Opcode,
                Control = ((Gen5BufferMemoryControl)load.Control!) with { Typed = true, TypedFormat = format },
            };
        }

        var program = Program(load, BufferStore(8, 4, offset: 4), EndProgram(16));
        var plan = Extract(program, userDataCount: 8);
        Assert.Single(plan.Info.Buffers);
        var specialization = new ResourceSpecialization
        {
            BaseBufferCount = 1,
            Buffers = [new BufferSpecialization(typed ? 5u : format, DescriptorConstants.IdentityDestinationSelect)],
        };
        return Compile(plan, specialization);
    }

    private static byte[] Compile(ShaderResourcePlan plan, ResourceSpecialization specialization)
    {
        var resources = ResourceMaterializer.ApplyTo(plan, specialization);
        var program = plan.Graph.Program;
        var layout = BindingLayout.Allocate(resources.Info,
            BindingLayout.CollectUserDataRegisters(program, plan.UserDataBase, plan.UserDataCount, plan.Graph.ExcludedUserDataRegisters),
            false, ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false);
        Assert.True(Gen5SpirvTranslator.TryCompileProgram(new ShaderCompileRequest(plan, resources, layout),
            out var shader, out var error), error);
        return shader.Spirv;
    }

    private static uint ReferenceBits(uint raw, int width, bool signed)
    {
        var limit = 1u << width;
        var sign = limit >> 1;
        var divisor = signed ? sign - 1 : limit - 1;
        var numerator = signed && raw >= sign ? (int)raw - (int)limit : (int)raw;
        return BitConverter.SingleToUInt32Bits((float)Math.Max((double)numerator / divisor, -1));
    }
}
