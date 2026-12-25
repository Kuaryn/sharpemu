// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Numerics;
using SharpEmu.HLE;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Tests.Resources;
using SharpEmu.ShaderCompiler.Vulkan;
using Xunit;

namespace SharpEmu.Libs.Tests.Agc;

public sealed class Gen5RayIntersectSpirvTests
{
    // The native box planes need SignedZeroInfNanPreserve and round-to-nearest-even 32-bit float operations; without them
    // the planes take the integer sequence alone.
    private static readonly Lazy<byte[]> NumericalModule = new(() => Compile(true, false, preserveFloat: true));
    private static readonly Lazy<byte[]> IntegerModule = new(() => Compile(true, false));

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void NodeBranchesRequireDescriptorAndAddressChecks(bool widePointer, bool halfDirections)
    {
        var spirv = Compile(widePointer, halfDirections);
        var inspector = new SpirvModuleInspector(spirv);
        var descriptorCheck = Assert.Single(inspector.Names, pair => pair.Value == "rayDescriptorTypeValid").Key;
        var addressCheck = Assert.Single(inspector.Names, pair => pair.Value == "rayNodeAddressValid").Key;
        var words = new uint[spirv.Length / sizeof(uint)];
        Buffer.BlockCopy(spirv, 0, words, 0, spirv.Length);
        var conjunctions = new Dictionary<uint, (uint Left, uint Right)>();
        var conditions = new List<uint>();
        for (var offset = 5; offset < words.Length;)
        {
            var count = checked((int)(words[offset] >> 16));
            Assert.True(count > 0);
            var opcode = (SpirvOp)(words[offset] & 0xFFFF);
            if (opcode == SpirvOp.LogicalAnd)
                conjunctions.Add(words[offset + 2], (words[offset + 3], words[offset + 4]));
            if (opcode == SpirvOp.BranchConditional)
                conditions.Add(words[offset + 1]);
            offset += count;
        }

        bool Requires(uint condition, uint check) => condition == check ||
            conjunctions.TryGetValue(condition, out var inputs) &&
            (Requires(inputs.Left, check) || Requires(inputs.Right, check));

        // The triangle and both box formats must reject invalid addresses before loading.
        Assert.Equal(3, conditions.Count(condition =>
            Requires(condition, descriptorCheck) && Requires(condition, addressCheck)));
        ValidateWithInstalledSdk(spirv);
    }

    // A node test reads its node with 16-byte loads: a triangle (dwords 0-15) and a float16 box (0-15) four each, a float32
    // box (0-27) seven, and no node dword alone.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NodeTestsReadTheirNodeSixteenBytesAtATime(bool widePointer)
    {
        var spirv = Compile(widePointer, false, preserveFloat: true);
        var words = new uint[spirv.Length / sizeof(uint)];
        Buffer.BlockCopy(spirv, 0, words, 0, spirv.Length);
        var alignedLoads = new Dictionary<uint, int>();
        for (var offset = 5; offset < words.Length; offset += checked((int)(words[offset] >> 16)))
        {
            // OpLoad result type, result, pointer, Aligned (2), alignment.
            if ((SpirvOp)(words[offset] & 0xFFFF) == SpirvOp.Load && words[offset] >> 16 == 6 && words[offset + 4] == 2)
                alignedLoads[words[offset + 5]] = alignedLoads.GetValueOrDefault(words[offset + 5]) + 1;
        }

        Assert.Equal(15, alignedLoads.GetValueOrDefault(16u));
        Assert.Equal(0, alignedLoads.GetValueOrDefault(4u));
        ValidateWithInstalledSdk(spirv);
    }

    private static byte[] Compile(bool widePointer, bool halfDirections, bool preserveFloat = false)
    {
        const ulong address = 0x1_0000_0000;
        var memory = new FakeCpuMemory(address, 0x2000);
        var context = new CpuContext(memory, Generation.Gen5);
        Gen5ShaderAtomicDecodeTests.WriteProgram(memory, address,
            [widePointer ? 0xF19C9F01u : 0xF1989F01u, halfDirections ? 0x40010C00u : 0x00010C00u]);
        Assert.True(Gen5ShaderTranslator.TryDecodeProgram(context, address, out var program, out var error), error);
        var (plan, resources, layout) = ResourceTestProgram.Prepare(program, userDataCount: 16);
        var request = new ShaderCompileRequest(plan, resources, layout)
        {
            ShaderSignedZeroInfNanPreserveFloat32Supported = preserveFloat,
        };
        Assert.True(request.Resources.Info.UsesDeviceAddresses);
        Assert.True(Gen5SpirvTranslator.TryCompileProgram(request,
            out var shader, out error), error);

        return shader.Spirv;
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 1)]
    [InlineData(2, 2)]
    [InlineData(3, 0)]
    public void FanTypesReturnHitDistanceAndAdjustedId(uint type, int dominantAxis)
    {
        var evaluator = Triangle(type, dominantAxis, 2f);
        Assert.Equal(1u, evaluator.Read("rayTriangleOutput3"));
        Assert.Equal(100u + type, evaluator.Read("rayTriangleOutput2"));
        Assert.Equal(2f, evaluator.ReadFloat("rayTriangleOutput0") / evaluator.ReadFloat("rayTriangleOutput1"));
    }

    [Theory]
    [InlineData(-2f)]
    [InlineData(float.NaN)]
    public void TriangleRejectsBehindRayAndNan(float depth)
    {
        var evaluator = Triangle(0, 2, depth);
        Assert.Equal(0u, evaluator.Read("rayTriangleOutput3"));
        Assert.Equal(float.PositiveInfinity, evaluator.ReadFloat("rayTriangleOutput0"));
        Assert.Equal(1f, evaluator.ReadFloat("rayTriangleOutput1"));
    }

    [Fact]
    public void TriangleRejectsZeroDirection()
    {
        var evaluator = Triangle(0, 2, 2f);
        evaluator.SetFloat("rayDirection2", 0f);
        Assert.Equal(0u, evaluator.Read("rayTriangleOutput3"));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TriangleAcceptsEitherWinding(bool reversed)
    {
        var evaluator = Triangle(0, 2, 2f);
        if (reversed)
        {
            evaluator.SetFloat("rayTriangleVertex0Axis0", 1f);
            evaluator.SetFloat("rayTriangleVertex1Axis0", -1f);
        }
        Assert.Equal(1u, evaluator.Read("rayTriangleOutput3"));
        Assert.Equal(2f, evaluator.ReadFloat("rayTriangleOutput0") / evaluator.ReadFloat("rayTriangleOutput1"));
    }

    [Fact]
    public void SharedFanEdgeBelongsToExactlyOneTriangle()
    {
        var evaluator = Triangle(0, 2, 2f);
        float[][] vertices = [[-1f, -1f, 2f], [1f, -1f, 2f], [-1f, 1f, 2f], [1f, 1f, 2f]];
        for (var vertex = 0; vertex < 4; vertex++)
            for (var axis = 0; axis < 3; axis++)
                evaluator.SetFloat($"rayTriangleVertex{vertex}Axis{axis}", vertices[vertex][axis]);
        var firstHit = evaluator.Read("rayTriangleOutput3");
        evaluator.Set("rayTriangleType", 1);
        Assert.Equal(1u, firstHit + evaluator.Read("rayTriangleOutput3"));
    }

    [Fact]
    public void CollapsedTriangleMisses()
    {
        var evaluator = Triangle(0, 2, 2f);
        evaluator.SetFloat("rayTriangleVertex2Axis0", 1f);
        evaluator.SetFloat("rayTriangleVertex2Axis1", -1f);
        Assert.Equal(0u, evaluator.Read("rayTriangleOutput3"));
    }

    [Fact]
    public void BarycentricModeReturnsUnnormalizedWeights()
    {
        var evaluator = Triangle(0, 2, 2f);
        evaluator.Set("rayTriangleBarycentrics", 1);
        evaluator.Set("rayTriangleId", 1 | (2 << 2));
        var denominator = evaluator.ReadFloat("rayTriangleOutput1");
        Assert.Equal(0.25f, evaluator.ReadFloat("rayTriangleOutput2") / denominator);
        Assert.Equal(0.5f, evaluator.ReadFloat("rayTriangleOutput3") / denominator);
    }

    private static RayExpressionEvaluator Triangle(uint type, int axis, float depth)
    {
        var evaluator = new RayExpressionEvaluator(NumericalModule.Value);
        evaluator.Set("rayTriangleType", type);
        evaluator.Set("rayTriangleBarycentrics", 0);
        evaluator.Set("rayTriangleId", 100);
        int[][] triangles = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];
        float[][] positions = [[-1f, -1f, depth], [1f, -1f, depth], [0f, 1f, depth]];
        for (var component = 0; component < 3; component++)
        {
            evaluator.SetFloat($"rayOrigin{component}", 0f);
            evaluator.SetFloat($"rayDirection{component}", component == axis ? 1f : 0f);
            for (var vertex = 0; vertex < 5; vertex++)
                evaluator.SetFloat($"rayTriangleVertex{vertex}Axis{component}", 100f);
        }
        for (var component = 0; component < 3; component++)
        {
            for (var vertex = 0; vertex < 3; vertex++)
                evaluator.SetFloat($"rayTriangleVertex{triangles[type][vertex]}Axis{(component + axis + 1) % 3}", positions[vertex][component]);
        }
        return evaluator;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BoxExtentIsExclusiveAndSortingKeepsEqualDepths(bool half)
    {
        var evaluator = Boxes(half);
        var label = half ? "rayBox16" : "rayBox32";
        evaluator.SetFloat("rayExtent", 1f);
        Assert.Equal(uint.MaxValue, evaluator.Read($"{label}Output0"));
        evaluator.SetFloat("rayExtent", 2f);
        for (var child = 0; child < 4; child++)
            Assert.Equal((uint)child + 8, evaluator.Read($"{label}Output{child}"));
    }

    [Theory]
    [InlineData(0u, false)]
    [InlineData(1u, true)]
    public void BoxGrowthAddsOneUlpWithoutGrowingExtent(uint growth, bool hit)
    {
        var evaluator = Boxes(false);
        evaluator.Set("rayBoxGrow", growth);
        evaluator.SetFloat("rayExtent", 4f);
        evaluator.SetFloat("rayBox32Child0Min0", MathF.BitIncrement(1.5f));
        evaluator.SetFloat("rayBox32Child0Max1", 1.5f);
        evaluator.Set("rayBoxSort", 0);
        Assert.Equal(hit ? 8u : uint.MaxValue, evaluator.Read("rayBox32Output0"));
        evaluator.SetFloat("rayExtent", MathF.BitIncrement(1.5f));
        Assert.Equal(uint.MaxValue, evaluator.Read("rayBox32Output0"));
    }

    [Fact]
    public void BoxSortingUsesEntryDistanceAndCanBeDisabled()
    {
        var evaluator = Boxes(false);
        evaluator.SetFloat("rayExtent", 10f);
        float[] entries = [4f, 2f, 3f, 1f];
        for (var child = 0; child < 4; child++)
            for (var axis = 0; axis < 3; axis++)
            {
                evaluator.SetFloat($"rayBox32Child{child}Min{axis}", entries[child]);
                evaluator.SetFloat($"rayBox32Child{child}Max{axis}", entries[child] + 1f);
            }
        Assert.Equal(new uint[] { 11, 9, 10, 8 }, Enumerable.Range(0, 4).Select(child => evaluator.Read($"rayBox32Output{child}")));
        evaluator.Set("rayBoxSort", 0);
        Assert.Equal(new uint[] { 8, 9, 10, 11 }, Enumerable.Range(0, 4).Select(child => evaluator.Read($"rayBox32Output{child}")));
    }

    [Theory]
    [InlineData(-2f, -1f, false)]
    [InlineData(float.NaN, 2f, true)]
    [InlineData(1f, float.NaN, true)]
    public void BoxSlabsSkipIndividualNanPlanes(float minimum, float maximum, bool hit)
    {
        var evaluator = Boxes(false);
        evaluator.SetFloat("rayExtent", 10f);
        evaluator.Set("rayBoxSort", 0);
        evaluator.SetFloat("rayBox32Child0Min0", minimum);
        evaluator.SetFloat("rayBox32Child0Max0", maximum);
        Assert.Equal(hit ? 8u : uint.MaxValue, evaluator.Read("rayBox32Output0"));
    }

    // A builder fills an unused child slot with inverted infinite bounds (minimum +inf, maximum -inf). Their plane distances
    // are infinite, so the rounded distances decide the node and the slot misses; only a subnormal inverse direction, which
    // a device may flush to zero (infinity times zero), takes the exact sequence.
    [Theory]
    [InlineData(false, 1f, false)]
    [InlineData(false, -0.37f, false)]
    [InlineData(false, 3.5e-12f, false)]
    [InlineData(true, 1f, false)]
    [InlineData(true, -0.37f, false)]
    [InlineData(false, float.Epsilon, true)]
    public void InvertedInfiniteChildIsDecidedByTheRoundedDistancesAndMisses(bool half, float inverse, bool exact)
    {
        var evaluator = Boxes(half);
        var label = half ? "rayBox16" : "rayBox32";
        evaluator.SetFloat("rayExtent", 100f);
        evaluator.Set("rayBoxSort", 0);
        for (var axis = 0; axis < 3; axis++)
        {
            evaluator.SetFloat($"rayOrigin{axis}", inverse < 0 ? 3f : 0.25f);
            evaluator.SetFloat($"rayInverseDirection{axis}", inverse);
            evaluator.SetFloat($"{label}Child3Min{axis}", float.PositiveInfinity);
            evaluator.SetFloat($"{label}Child3Max{axis}", float.NegativeInfinity);
        }
        evaluator.Set($"{label}Child3", uint.MaxValue);
        Assert.Equal(exact ? 1u : 0u, evaluator.Read($"{label}Undecided"));
        Assert.Equal(uint.MaxValue, evaluator.Read($"{label}Output3"));
        if (inverse != float.Epsilon)
            for (var child = 0; child < 3; child++)
                Assert.Equal((uint)child + 8, evaluator.Read($"{label}Output{child}"));
    }

    // A child decides by its planes' IEEE values, also on a device that flushes subnormal operands of float comparisons:
    // an entry of 2^-148 after an exit of 2^-149 misses, and an exit of 2^-148 after an entry of 2^-149 hits.
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void SubnormalPlanesDecideTheChildByTheirValues(bool integerPlanes, bool flushSubnormals)
    {
        var evaluator = Boxes(false, flushSubnormals, integerPlanes);
        evaluator.Set("rayBoxSort", 0);
        evaluator.SetFloat("rayExtent", 2f);
        evaluator.SetFloat("rayBox32Child0Min0", 2 * float.Epsilon);
        evaluator.SetFloat("rayBox32Child0Max0", 1f);
        evaluator.SetFloat("rayBox32Child0Min1", 0f);
        evaluator.SetFloat("rayBox32Child0Max1", float.Epsilon);
        evaluator.SetFloat("rayBox32Child0Min2", 0f);
        evaluator.SetFloat("rayBox32Child0Max2", 1f);
        Assert.Equal(uint.MaxValue, evaluator.Read("rayBox32Output0"));
        evaluator.SetFloat("rayBox32Child0Min0", float.Epsilon);
        evaluator.SetFloat("rayBox32Child0Max1", 2 * float.Epsilon);
        Assert.Equal(8u, evaluator.Read("rayBox32Output0"));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BoxPlaneDistancesMatchTruncationAcrossFiniteBinary32Inputs(bool integerPlanes)
    {
        // Integer units of 2^-149 give an independent exact arithmetic reference.
        static BigInteger Units(float x)
        {
            uint word = BitConverter.SingleToUInt32Bits(MathF.Abs(x));
            int exponent = (int)(word >> 23);
            var significand = (word & 0x7fffff) | (exponent == 0 ? 0u : 0x800000u);
            var units = new BigInteger(significand) << Math.Max(0, exponent - 1);
            return x < 0 ? -units : units;
        }
        static float TruncateMagnitude(BigInteger magnitude)
        {
            int shift = Math.Max(0, (int)magnitude.GetBitLength() - 24);
            return (float)Math.Min(float.MaxValue, Math.ScaleB((double)(magnitude >> shift), shift - 149));
        }

        var evaluator = Boxes(false, integerPlanes: integerPlanes);
        evaluator.Set("rayBoxSort", 0);
        evaluator.SetFloat("rayExtent", float.PositiveInfinity);
        void Check(float bound, float origin, float reciprocalMagnitude)
        {
            var distance = TruncateMagnitude(BigInteger.Abs(Units(bound) - Units(origin)));
            var expected = TruncateMagnitude((Units(distance) * Units(reciprocalMagnitude)) >> 149);
            evaluator.SetFloat("rayOrigin0", origin);
            evaluator.SetFloat("rayInverseDirection0", bound < origin ? -reciprocalMagnitude : reciprocalMagnitude);
            evaluator.SetFloat("rayBox32Child0Min0", bound);
            evaluator.SetFloat("rayBox32Child0Max0", bound);
            foreach (int axis in new[] { 1, 2 })
            {
                evaluator.SetFloat($"rayBox32Child0Min{axis}", expected);
                evaluator.SetFloat($"rayBox32Child0Max{axis}", expected);
            }
            Assert.Equal(8u, evaluator.Read("rayBox32Output0"));
            // The next plane is one representable step away. It must now miss.
            evaluator.SetFloat("rayBox32Child0Min1", MathF.BitIncrement(expected));
            evaluator.SetFloat("rayBox32Child0Max1", MathF.BitIncrement(expected));
            Assert.Equal(uint.MaxValue, evaluator.Read("rayBox32Output0"));
        }
        Check(float.Epsilon, 0, 1);
        Check(float.MaxValue, -float.MaxValue, 0.5f);
        Check(MathF.BitIncrement(1), 1, float.Epsilon);
        Check(0, -0f, float.MaxValue);
        var random = new System.Random(650);
        float Magnitude() => BitConverter.UInt32BitsToSingle((uint)random.Next(0x7f800000));
        for (var i = 0; i < 256; i++)
            Check(i % 2 == 0 ? -Magnitude() : Magnitude(), Magnitude(), Magnitude());
    }

    // The rounded distances may decide a child only as the exact ones do. Entries, exits, the extent and the entries of two
    // children lie a few representable steps apart or on the same bound; the other nodes are arbitrary. The same
    // hits must come in the same order with another extent, which can leave a decision open on one visit and not on the next.
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void QuickBoxDecisionsMatchTheExactOnes(bool half, bool flushSubnormals)
    {
        var evaluators = new[] { Boxes(half, flushSubnormals), Boxes(half, integerPlanes: true) };
        var label = half ? "rayBox16" : "rayBox32";
        var random = new System.Random(4070);
        static float Float(uint word) => BitConverter.UInt32BitsToSingle(word);
        float Exponent(int low, int high) =>
            Float(((uint)random.Next(2) << 31) | ((uint)random.Next(low, high) << 23) | (uint)random.Next(0x800000));
        float Step(float value, int steps) => Float((uint)((int)BitConverter.SingleToUInt32Bits(value) + steps));
        var decided = 0;
        const int nodes = 4000;
        for (var node = 0; node < nodes; node++)
        {
            var wild = node % 8 == 7;
            var axisOrigin = new float[3];
            var inverse = new float[3];
            for (var axis = 0; axis < 3; axis++)
            {
                axisOrigin[axis] = wild ? Exponent(0, 256) : Exponent(122, 132);
                inverse[axis] = wild ? Exponent(0, 256) : random.Next(12) == 0 ? float.PositiveInfinity : Exponent(127, 133);
            }

            var near = MathF.Abs(Exponent(124, 132));
            var shared = random.Next(3) == 0;
            void Set(string name, float value)
            {
                foreach (var evaluator in evaluators) evaluator.SetFloat(name, value);
            }
            for (var axis = 0; axis < 3; axis++)
            {
                Set($"rayOrigin{axis}", axisOrigin[axis]);
                Set($"rayInverseDirection{axis}", inverse[axis]);
                for (var child = 0; child < 4; child++)
                {
                    // Planes at about the same distance on every axis, or a box around it.
                    float At(float distance) => wild ? Exponent(0, 256) : float.IsInfinity(inverse[axis])
                        ? axisOrigin[axis] + (distance < near ? -1f : 1f)
                        : Step(axisOrigin[axis] + distance / inverse[axis], shared ? 0 : random.Next(-2, 3));
                    var close = At(random.Next(3) == 0 ? near : near * 0.5f);
                    var far = At(random.Next(3) == 0 ? near : near * 2f);
                    var swap = BitConverter.SingleToInt32Bits(inverse[axis]) < 0;
                    Set($"{label}Child{child}Min{axis}", swap ? far : close);
                    Set($"{label}Child{child}Max{axis}", swap ? close : far);
                }
            }

            var extent = random.Next(2) == 0 ? Step(near, random.Next(-5, 6)) : near * 4f;
            Set("rayExtent", extent);
            var growth = (uint)random.Next(0, 8);
            foreach (var evaluator in evaluators)
            {
                evaluator.Set("rayBoxGrow", growth);
                evaluator.Set("rayBoxSort", 0);
            }

            uint[] Children(RayExpressionEvaluator evaluator) =>
                Enumerable.Range(0, 4).Select(child => evaluator.Read($"{label}Output{child}")).ToArray();
            if (evaluators[0].Read($"{label}Undecided") == 0) decided++;
            var hits = Children(evaluators[1]);
            Assert.True(hits.SequenceEqual(Children(evaluators[0])), $"node {node}");
            evaluators[0].Set("rayBoxSort", 1);
            var sorted = Children(evaluators[0]);
            Assert.Equal(hits.Order(), sorted.Order());
            evaluators[0].SetFloat("rayExtent", MathF.Abs(extent) * 8f);
            var again = Children(evaluators[0]);
            if (again.Order().SequenceEqual(sorted.Order())) Assert.Equal(sorted, again);
        }
        // Both outcomes are exercised.
        Assert.InRange(decided, nodes / 10, nodes * 9 / 10);
    }

    private static RayExpressionEvaluator Boxes(bool half, bool flushSubnormals = false, bool integerPlanes = false)
    {
        var evaluator = new RayExpressionEvaluator((integerPlanes ? IntegerModule : NumericalModule).Value, flushSubnormals);
        var label = half ? "rayBox16" : "rayBox32";
        evaluator.Set("rayBoxGrow", 0);
        evaluator.Set("rayBoxSort", 1);
        for (var axis = 0; axis < 3; axis++)
        {
            evaluator.SetFloat($"rayOrigin{axis}", 0f);
            evaluator.SetFloat($"rayInverseDirection{axis}", 1f);
            for (var child = 0; child < 4; child++)
            {
                evaluator.Set($"{label}Child{child}", (uint)child + 8);
                evaluator.SetFloat($"{label}Child{child}Min{axis}", 1f);
                evaluator.SetFloat($"{label}Child{child}Max{axis}", 2f);
            }
        }
        return evaluator;
    }

    private static void ValidateWithInstalledSdk(byte[] spirv)
    {
        var sdk = Environment.GetEnvironmentVariable("VULKAN_SDK");
        if (sdk is null) return;
        var validator = Path.Combine(sdk, OperatingSystem.IsWindows() ? "Bin/spirv-val.exe" : "bin/spirv-val");
        if (!File.Exists(validator)) return;
        var path = Path.Combine(Path.GetTempPath(), $"sharpemu-ray-{Guid.NewGuid():N}.spv");
        try
        {
            File.WriteAllBytes(path, spirv);
            using var process = Process.Start(new ProcessStartInfo(validator)
            {
                ArgumentList = { "--target-env", "vulkan1.2", path },
                RedirectStandardError = true,
                RedirectStandardOutput = true,
                CreateNoWindow = true,
            })!;
            var output = process.StandardError.ReadToEnd() + process.StandardOutput.ReadToEnd();
            process.WaitForExit();
            Assert.True(process.ExitCode == 0, output);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
