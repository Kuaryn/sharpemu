// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Vulkan;

public static partial class Gen5SpirvTranslator
{
    private sealed partial class CompilationContext
    {
        // The BVH4 intersection unit rounds each operation toward zero, independently of
        // shader FP mode (gfx1030). Keep the guest shader's other math intact.
        private uint BoxSignificand(uint magnitude)
        {
            var fraction = BitwiseAnd(magnitude, UInt(0x007fffff));
            return SelectU(UCmp(SpirvOp.ULessThan, magnitude, UInt(0x00800000)), fraction,
                BitwiseOr(fraction, UInt(0x00800000)));
        }

        private uint BoxExponent(uint magnitude) =>
            Ext(41, _uintType, ShiftRightLogical(magnitude, UInt(23)), UInt(1)); // subnormal grid = exponent 1

        // significand has its leading one at bit 23, or is zero. exponent is biased by 127
        // and may be negative. Insert a subnormal directly on its grid, truncating discarded bits.
        private uint PackBoxMagnitude(uint significand, uint exponent)
        {
            uint Clamp(uint value, uint maximum) => Bitcast(_uintType,
                Ext(45, _intType, Bitcast(_intType, value), _module.Constant(_intType, 0), _module.Constant(_intType, maximum)));
            var shift = Clamp(ISubU(UInt(1), exponent), 24);
            var exponentField = Clamp(ISubU(exponent, UInt(1)), 253);
            var packed = IAdd(ShiftLeftLogical(exponentField, UInt(23)), ShiftRightLogical(significand, shift));
            var overflow = UCmp(SpirvOp.SGreaterThan, exponent, UInt(254));
            return SelectU(Equal(significand, 0), UInt(0), SelectU(overflow, UInt(0x7f7fffff), packed));
        }

        private uint BoxDifference(uint boundBits, uint origin)
        {
            // Add the bound and negated origin in decreasing order of absolute value.
            var a = boundBits;
            var b = BitwiseXor(Bitcast(_uintType, origin), UInt(0x80000000));
            var absA = BitwiseAnd(a, UInt(0x7fffffff));
            var absB = BitwiseAnd(b, UInt(0x7fffffff));
            var largerA = UCmp(SpirvOp.UGreaterThanEqual, absA, absB);
            var major = SelectU(largerA, absA, absB);
            var minor = SelectU(largerA, absB, absA);
            var majorSign = BitwiseAnd(SelectU(largerA, a, b), UInt(0x80000000));
            var opposite = IsNotZero(BitwiseAnd(BitwiseXor(a, b), UInt(0x80000000)));
            var exponent = BoxExponent(major);
            var shift = Ext(38, _uintType, ISubU(exponent, BoxExponent(minor)), UInt(31));

            // One guard bit suffices: exponent gaps 0 and 1 align exactly, and at a
            // larger gap cancellation can remove at most one leading bit. Round a
            // subtracted minor upward so the magnitude of the difference rounds down.
            var large = ShiftLeftLogical(BoxSignificand(major), UInt(1));
            var small = ShiftLeftLogical(BoxSignificand(minor), UInt(1));
            var aligned = ShiftRightLogical(small, shift);
            var discarded = UCmp(SpirvOp.INotEqual, ShiftLeftLogical(aligned, shift), small);
            var difference = ISubU(ISubU(large, aligned), SelectU(discarded, UInt(1), UInt(0)));
            var value = SelectU(opposite, difference, IAdd(large, aligned));
            var top = Ext(75, _uintType, value);
            var normalized = ShiftRightLogical(ShiftLeftLogical(value, ISubU(UInt(31), top)), UInt(8));
            var magnitude = PackBoxMagnitude(normalized, ISubU(IAdd(exponent, top), UInt(24)));

            // Exact cancellation has +0, except for adding two negative zeros.
            var finite = BitwiseOr(SelectU(LogicalAnd(opposite, Equal(value, 0)), UInt(0), majorSign), magnitude);
            var undefined = LogicalOr(UCmp(SpirvOp.UGreaterThan, major, UInt(0x7f800000)),
                LogicalAnd(opposite, Equal(minor, 0x7f800000)));
            var special = SelectU(undefined, UInt(0x7fc00000), BitwiseOr(majorSign, UInt(0x7f800000)));
            return SelectU(UCmp(SpirvOp.ULessThan, major, UInt(0x7f800000)), finite, special);
        }

        private (uint Mantissa, uint Exponent) BoxProductOperand(uint magnitude)
        {
            var significand = BoxSignificand(magnitude);
            var shift = ISubU(UInt(23), Ext(75, _uintType, significand));
            return (ShiftLeftLogical(significand, IAdd(shift, UInt(8))), ISubU(BoxExponent(magnitude), shift));
        }

        private uint BoxPlaneDistance(uint boundBits, uint origin, uint inverseDirection)
        {
            var difference = BoxDifference(boundBits, origin);
            var inverse = Bitcast(_uintType, inverseDirection);
            var sign = BitwiseAnd(BitwiseXor(difference, inverse), UInt(0x80000000));
            var a = BitwiseAnd(difference, UInt(0x7fffffff));
            var b = BitwiseAnd(inverse, UInt(0x7fffffff));
            var left = BoxProductOperand(a);
            var right = BoxProductOperand(b);
            // Both significands start at bit 31. The high product holds at least 31
            // significant bits, sufficient for truncation even if the result is subnormal.
            var product = MultiplyExtended(left.Mantissa, right.Mantissa, signed: false).High;
            var carry = ShiftRightLogical(product, UInt(31));
            var significand = ShiftRightLogical(product, IAdd(UInt(7), carry));
            var exponent = ISubU(IAdd(IAdd(left.Exponent, right.Exponent), carry), UInt(127));
            var magnitude = PackBoxMagnitude(significand, exponent);
            var largest = Ext(41, _uintType, a, b);
            var invalid = LogicalOr(UCmp(SpirvOp.UGreaterThan, largest, UInt(0x7f800000)),
                LogicalOr(Equal(a, 0), Equal(b, 0)));
            var special = SelectU(invalid, UInt(0x7fc00000), UInt(0x7f800000));
            var bits = SelectU(UCmp(SpirvOp.ULessThan, largest, UInt(0x7f800000)), magnitude, special);
            return Bitcast(_floatType, BitwiseOr(sign, bits));
        }

        // The nodes the rounded distances leave open call BoxPlaneDistance in one function, which keeps its integer
        // sequence out of every plane.
        private uint _boxPlaneFunction;

        private uint BoxPlaneDistanceCall(uint boundBits, uint origin, uint inverseDirection)
        {
            if (_boxPlaneFunction == 0) _boxPlaneFunction = _module.AllocateId();
            return _module.AddInstruction(SpirvOp.FunctionCall, _floatType, _boxPlaneFunction, boundBits, origin, inverseDirection);
        }

        // After every function that may call it.
        private void EmitBoxPlaneFunction()
        {
            if (_boxPlaneFunction == 0)
            {
                return;
            }

            const uint dontInline = 2;
            _module.BeginFunction(_floatType, _module.TypeFunction(_floatType, _uintType, _floatType, _floatType), dontInline,
                _boxPlaneFunction);
            _module.AddName(_boxPlaneFunction, "boxPlaneDistance");
            var boundBits = _module.AddFunctionParameter(_uintType);
            var origin = _module.AddFunctionParameter(_floatType);
            var inverseDirection = _module.AddFunctionParameter(_floatType);
            _module.AddLabel();
            _module.AddStatement(SpirvOp.ReturnValue, BoxPlaneDistance(boundBits, origin, inverseDirection));
            _module.EndFunction();
        }
    }
}
