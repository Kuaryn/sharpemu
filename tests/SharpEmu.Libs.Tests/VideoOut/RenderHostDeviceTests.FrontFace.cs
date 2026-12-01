// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.ShaderCompiler.Vulkan;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Images.ImageCacheTestSupport;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.Libs.Tests.VideoOut;

public sealed unsafe partial class RenderHostDeviceTests
{
    // Ghost of Yotei's two-sided leaves multiply their normal by FRONT_FACE (v_mul_f32 face, rsq(len)). Without
    // SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS only the sign of the register tells the faces apart, so a back face must
    // read negative: as 0 it zeroed the normal, the next normalize gave NaN and the temporal upscaler turned the
    // leaves into black specks. With FRONT_FACE_ALL_BITS a back face reads 0 for the integer tests compiled then.
    // The program writes face * 0.25 + 0.5: front 0.75, back 0.25 (signed) or 0.5 (zero).
    [Theory]
    [InlineData(false, 64)]
    [InlineData(true, 128)]
    public void FrontFace_BackFaceReadsNegativeUnlessAllBits(bool allBits, int back)
    {
        if (!Ready()) return;
        var program = Program(
            MoveVector(0, 2, 0x3E800000),
            Vop3(8, "VMadF32", 1, Gen5Operand.Vector(0), Gen5Operand.Vector(2), Operand(0x3F000000)),
            MoveVector(16, 3, 0x3F800000),
            new Gen5ShaderInstruction(24, Gen5ShaderEncoding.Exp, "Exp", [],
                [Gen5Operand.Vector(1), Gen5Operand.Vector(1), Gen5Operand.Vector(1), Gen5Operand.Vector(3)],
                [], new Gen5ExportControl(0, 15, false, true, true)),
            EndProgram(28));
        var (plan, resources, layout) = Prepare(program, ShaderStage.Pixel, userDataCount: 0);
        var request = new ShaderCompileRequest(plan, resources, layout)
        {
            PixelInputAddress = 1u << 12,
            PixelInputEnable = 1u << 12,
            PixelFrontFaceAllBits = allBits,
            PixelOutputs = [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float)],
            EnableGraphicsSubgroupOperations = false,
        };
        Assert.True(Gen5SpirvTranslator.TryCompileProgram(request, out var shader, out var error), error);

        // Both windings with culling off: one triangle is front facing, the other back facing.
        var values = new List<int>();
        foreach (var triangle in new[] { Triangle(-1f, -1f, 3f, -1f, -1f, 3f), Triangle(-1f, -1f, -1f, 3f, 3f, -1f) })
        {
            using var presenter = new PresenterUnderTest(_vulkan);
            presenter.LoadRenderingCommands();
            var harness = presenter.Harness;
            var target = harness.MapBacked(0x10000, ReadWrite);
            var vertices = harness.MapBacked(0x10000, ReadWrite);
            var words = RegisterWords.Color(target, Size, Size);
            harness.Write(vertices, triangle);
            var provider = new FixedProgramProvider((IShaderPipelineHost)presenter.Instance, vertices,
                interpolationShader: shader.Spirv);
            var executor = new RenderExecutor(presenter.RenderHost, provider);
            presenter.Run(() => executor.DrawAuto(1, Banks(words), Draw()));
            presenter.Run(() => presenter.InvokeMethod("FlushBatchedGuestCommands"));
            harness.Finish();
            var actual = Pixel(harness.ReadImageBytes(TargetImage(presenter, words)), Size / 2, Size / 2);
            Assert.Equal(255u, actual >> 24);
            values.Add((int)(actual & 255));
            harness.Shutdown();
        }

        values.Sort();
        Assert.InRange(values[0], back - 1, back + 1);
        Assert.InRange(values[1], 190, 192);
        _vulkan.AssertNoValidationMessages();
    }
}
