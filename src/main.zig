const std = @import("std");
const rl = @import("c.zig").raylib; 
const FFT = @import("fft.zig").FFT;
const Complex = @import("fft.zig").Complex;

const FFT_SIZE = 1024;
const VISUAL_BARS = 64;

const AudioMonitor = struct {
    buffer: [FFT_SIZE]f32,
    write_idx: usize,
    mutex: std.Thread.Mutex,

    var instance: AudioMonitor = undefined;

    pub fn init() void {
        instance = .{
            .buffer = std.mem.zeroes([FFT_SIZE]f32),
            .write_idx = 0,
            .mutex = .{},
        };
    }

    /// The C-compatible callback
    fn callback(buffer: ?*anyopaque, frames: c_uint) callconv(.c) void {
        const samples = @as([*]f32, @ptrCast(@alignCast(buffer)));
        
        instance.mutex.lock();
        defer instance.mutex.unlock();

        for (0..frames) |i| {
            instance.buffer[instance.write_idx] = (samples[i * 2] + samples[2*i + 1]) / 2.0; // Take Left channel only
            // NOTE: Can optimize this by using & instead of mod
            instance.write_idx = (instance.write_idx + 1) % FFT_SIZE;
        }
    }

    pub fn snapshot(output: []f32) void {
        instance.mutex.lock();
        defer instance.mutex.unlock();

        const idx = instance.write_idx;
        const first_chunk = FFT_SIZE - idx;
        
        @memcpy(output[0..first_chunk], instance.buffer[idx..FFT_SIZE]);
        @memcpy(output[first_chunk..FFT_SIZE], instance.buffer[0..idx]);
    }
};

const Visualizer = struct {
    bars: [VISUAL_BARS]f32,
    max_volume: f32,

    pub fn init() Visualizer {
        return .{
            .bars = std.mem.zeroes([VISUAL_BARS]f32),
            .max_volume = 1.0,
        };
    }

    pub fn update(self: *Visualizer, fft_data: []Complex) void {
        // Auto-gain decay
        self.max_volume *= 0.995;
        self.max_volume = @max(self.max_volume,0.1);

        for (0..VISUAL_BARS) |i| {
            // 1. Calculate Frequency Range (Quadratic/Logarithmic distribution)
            const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(VISUAL_BARS));
            const next_t = @as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(VISUAL_BARS));
            
            const max_bin = FFT_SIZE / 2;
            var start_bin = @as(usize, @intFromFloat((t * t) * @as(f32, @floatFromInt(max_bin))));
            var end_bin = @as(usize, @intFromFloat((next_t * next_t) * @as(f32, @floatFromInt(max_bin))));

            // Safety clamps
            if (start_bin < 1) start_bin = 1; 
            if (end_bin <= start_bin) end_bin = start_bin + 1;
            if (end_bin > max_bin) end_bin = max_bin;

            // 2. Get Max Amplitude in this frequency band
            var current_amp: f32 = 0.0;
            for (start_bin..end_bin) |b| {
                const mag = fft_data[b].magnitude();
                if (mag > current_amp) current_amp = mag;
            }

            // 3. Slope Compensation (Boost Highs)
            current_amp *= (1.0 + (t * 8.0));

            // 4. Temporal Smoothing (Gravity)
            const rise = 0.5;
            const fall = 0.08;
            
            if (current_amp > self.bars[i]) {
                self.bars[i] = std.math.lerp(self.bars[i], current_amp, rise);
            } else {
                self.bars[i] = std.math.lerp(self.bars[i], current_amp, fall);
            }

            // Track volume for auto-gain
            if (self.bars[i] > self.max_volume) self.max_volume = self.bars[i];
        }
    }

    pub fn draw(self: *Visualizer, screen_w: f32, screen_h: f32) void {
        const bar_w = screen_w / @as(f32, @floatFromInt(VISUAL_BARS));

        for (self.bars, 0..) |amp, i| {
            const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(VISUAL_BARS));
            
            // Normalize height against max_volume
            const norm_h = amp / self.max_volume;
            const final_h = norm_h * (screen_h * 0.8);

            // Dynamic color
            const color = rl.ColorFromHSV(160.0 + (t * 60.0), 0.8, 0.9);
            
            rl.DrawRectangleV(
                .{ .x = @as(f32, @floatFromInt(i)) * bar_w, .y = screen_h - final_h },
                .{ .x = bar_w - 2.0, .y = final_h },
                color
            );
        }
    }
};

pub fn main() !void {
    // 1. Initialization
    const file_name = "music.mp3";
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    var fft = try FFT.init(allocator, FFT_SIZE);
    defer fft.deinit();

    // Buffers
    const fft_input = try allocator.alloc(f32, FFT_SIZE);
    defer allocator.free(fft_input);
    const fft_output = try allocator.alloc(Complex, FFT_SIZE);
    defer allocator.free(fft_output);

    // Audio & Window Init
    AudioMonitor.init();
    
    const win_scale = 50;
    const screen_w = 16 * win_scale;
    const screen_h = 9 * win_scale;
    
    rl.InitWindow(screen_w, screen_h, "Ergosphere");
    defer rl.CloseWindow();
    rl.SetTargetFPS(60);

    rl.InitAudioDevice();
    defer rl.CloseAudioDevice();

    const music = rl.LoadMusicStream(file_name);
    if (!rl.IsMusicValid(music)) {
        std.debug.print("Error: Could not load {s}\n", .{file_name});
        return;
    }
    rl.PlayMusicStream(music);
    rl.AttachAudioStreamProcessor(music.stream, AudioMonitor.callback);

    var visualizer = Visualizer.init();

    // 2. Main Loop
    while (!rl.WindowShouldClose()) {
        rl.UpdateMusicStream(music);

        // A. Capture & Transform
        AudioMonitor.snapshot(fft_input);
        fft.forward(fft_input, fft_output);

        // B. Update Visual State
        visualizer.update(fft_output);

        // C. Render
        rl.BeginDrawing();
        defer rl.EndDrawing();
        rl.ClearBackground(rl.GetColor(0x181825ff));
        
        visualizer.draw(@as(f32, @floatFromInt(screen_w)), @as(f32, @floatFromInt(screen_h)));
    }
}
