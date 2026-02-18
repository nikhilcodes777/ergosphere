const std = @import("std");
const math = std.math;

pub const Complex = struct {
    re: f32,
    im: f32,

    pub inline fn add(self: Complex, other: Complex) Complex {
        return .{ .re = self.re + other.re, .im = self.im + other.im };
    }

    pub inline fn sub(self: Complex, other: Complex) Complex {
        return .{ .re = self.re - other.re, .im = self.im - other.im };
    }

    pub inline fn mul(self: Complex, other: Complex) Complex {
        return .{
            .re = self.re * other.re - self.im * other.im,
            .im = self.re * other.im + self.im * other.re,
        };
    }

    pub inline fn magnitude(self: Complex) f32 {
        return math.sqrt(self.re * self.re + self.im * self.im);
    }
};

pub const FFT = struct {
    size: usize,
    bit_reverse: []usize,
    roots: []Complex,
    window_table: []f32,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, size: usize) !FFT {
        std.debug.assert((size & (size - 1)) == 0); // Must be power of 2

        const bit_reverse = try allocator.alloc(usize, size);
        const roots = try allocator.alloc(Complex, size / 2);
        const window_table = try allocator.alloc(f32, size);

        // 1. Precompute Bit Reversal
        const bits = math.log2(size);
        for (bit_reverse, 0..) |*rev, i| {
            rev.* = @bitReverse(@as(u32, @intCast(i))) >> @intCast(32 - bits);
        }

        // 2. Precompute Roots of Unity (Twiddle Factors)
        for (roots, 0..) |*root, i| {
            const angle = -2.0 * math.pi * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(size));
            root.* = .{ .re = @cos(angle), .im = @sin(angle) };
        }

        // 3. Precompute Hanning Window (for smooth edges)
        for (window_table, 0..) |*val, i| {
            const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(size - 1));
            val.* = 0.5 * (1.0 - @cos(2.0 * math.pi * t));
        }

        return FFT{
            .size = size,
            .bit_reverse = bit_reverse,
            .roots = roots,
            .window_table = window_table,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *FFT) void {
        self.allocator.free(self.bit_reverse);
        self.allocator.free(self.roots);
        self.allocator.free(self.window_table);
    }

    /// Applies window function and performs FFT
    pub fn forward(self: FFT, input: []f32, output: []Complex) void {
        // 1. Windowing & Bit-Reverse Copy
        for (0..self.size) |i| {
            const val = if (i < input.len) input[i] * self.window_table[i] else 0.0;
            output[self.bit_reverse[i]] = .{ .re = val, .im = 0.0 };
        }

        // 2. Cooley-Tukey Butterfly
        var step: usize = 1;
        while (step < self.size) : (step *= 2) {
            const jump = step * 2;
            const root_step = self.size / jump;

            var i: usize = 0;
            while (i < self.size) : (i += jump) {
                var k: usize = 0;
                while (k < step) : (k += 1) {
                    const idx_even = i + k;
                    const idx_odd = i + k + step;

                    const root = self.roots[k * root_step];
                    const temp = output[idx_odd].mul(root);
                    const val_even = output[idx_even];

                    output[idx_even] = val_even.add(temp);
                    output[idx_odd] = val_even.sub(temp);
                }
            }
        }
    }
};
