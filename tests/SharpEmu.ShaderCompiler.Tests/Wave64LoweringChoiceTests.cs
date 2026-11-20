// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Vulkan;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed class Wave64LoweringChoiceTests
{
    // A one-wave (or partial-wave) workgroup runs its halves as two host subgroups, a larger one is paired.
    [Theory]
    [InlineData(32, false)]
    [InlineData(64, false)]
    [InlineData(65, true)]
    [InlineData(1024, true)]
    public void PairedLanesOnlyForWorkgroupsOfMoreThanOneWave(ulong threads, bool paired) =>
        Assert.Equal(paired, Gen5SpirvTranslator.PairsWave64Lanes(threads));
}
