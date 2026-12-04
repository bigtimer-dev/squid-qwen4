// Native Zero-Malloc OpenAI HTTP/1.1 + SSE Server for Qwen4-35B-A3B (`squid-qwen4 serve`).
// Exposes /v1/chat/completions (streaming & non-streaming with reasoning_content + reasoning_effort),
// /v1/models, and /health on a single POSIX socket loop.
const std = @import("std");
const constants = @import("constants.zig");
const engine_mod = @import("engine.zig");
const tiger = @import("../tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    model_name: []const u8 = "qwen4-35b-a3b",
    default_effort: []const u8 = "high",
    default_temperature: f32 = 1.0,
    default_top_p: f32 = 0.95,
    default_top_k: i32 = 20,
    default_max_tokens: u32 = 16384,
};

var g_stop = std.atomic.Value(bool).init(false);

fn handle_sig(_: std.posix.SIG) callconv(.c) void {
    g_stop.store(true, .release);
}

const ServerBufs = struct {
    req: []u8,
    resp: []u8,
    content: []u8,
    reasoning: []u8,
    tokens: []i32,
    tok_scratch: tokenizer_mod.TokenizerScratch,

    fn init() ServerBufs {
        return .{
            .req = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024),
            .resp = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024),
            .content = tiger.alloc_host_zeroed(u8, 2 * 1024 * 1024),
            .reasoning = tiger.alloc_host_zeroed(u8, 2 * 1024 * 1024),
            .tokens = tiger.alloc_host_zeroed(i32, 262_144),
            .tok_scratch = tokenizer_mod.TokenizerScratch.init(),
        };
    }

    fn deinit(self: *ServerBufs) void {
        tiger.free_host_slice(u8, self.req);
        tiger.free_host_slice(u8, self.resp);
        tiger.free_host_slice(u8, self.content);
        tiger.free_host_slice(u8, self.reasoning);
        tiger.free_host_slice(i32, self.tokens);
        self.tok_scratch.deinit();
    }
};

pub fn run_server(
    eng: *engine_mod.Engine,
    tok: *const tokenizer_mod.Tokenizer,
    cfg: ServerConfig,
) void {
    const sa = std.posix.Sigaction{
        .handler = .{ .handler = handle_sig },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(std.posix.SIG.INT, &sa, null);
    std.posix.sigaction(std.posix.SIG.TERM, &sa, null);

    var bufs = ServerBufs.init();
    defer bufs.deinit();

    const sock = tiger.socket(tiger.AF_INET, tiger.SOCK_STREAM, 0);
    tiger.assert(sock >= 0);
    defer _ = tiger.close(sock);

    var one: i32 = 1;
    _ = tiger.setsockopt(sock, tiger.SOL_SOCKET, tiger.SO_REUSEADDR, &one, @sizeOf(i32));

    var addr: tiger.SockaddrIn = .{
        .sin_family = tiger.AF_INET,
        .sin_port = tiger.htons(cfg.port),
        .sin_addr = parse_ipv4(cfg.host),
    };
    if (tiger.bind(sock, &addr, @sizeOf(tiger.SockaddrIn)) < 0) {
        tiger.print_stderr("[server] bind({s}:{d}) failed\n", .{ cfg.host, cfg.port });
        return;
    }
    if (tiger.listen(sock, 16) < 0) {
        tiger.print_stderr("[server] listen failed\n", .{});
        return;
    }

    tiger.print_stdout("[server] Qwen4 OpenAI API listening on http://{s}:{d}/v1 (model={s})\n", .{ cfg.host, cfg.port, cfg.model_name });

    while (!g_stop.load(.acquire)) {
        const client = tiger.accept(sock, null, null);
        if (client < 0) continue;
        defer _ = tiger.close(client);
        handle_client(client, eng, tok, &bufs, cfg);
    }
    tiger.print_stdout("\n[server] Shutting down cleanly.\n", .{});
}

fn handle_client(
    fd: i32,
    eng: *engine_mod.Engine,
    tok: *const tokenizer_mod.Tokenizer,
    bufs: *ServerBufs,
    cfg: ServerConfig,
) void {
    // Read HTTP headers + body
    var got: usize = 0;
    var hdr_end: ?usize = null;
    var content_len: usize = 0;
    while (got < bufs.req.len) {
        const n = tiger.read(fd, bufs.req.ptr + got, bufs.req.len - got);
        if (n <= 0) break;
        got += @intCast(n);
        if (hdr_end == null) {
            if (std.mem.indexOf(u8, bufs.req[0..got], "\r\n\r\n")) |idx| {
                hdr_end = idx + 4;
                content_len = parse_content_length(bufs.req[0..idx]);
            }
        }
        if (hdr_end) |he| {
            if (got >= he + content_len) break;
        }
    }
    if (hdr_end == null) return;
    const req_head = bufs.req[0 .. hdr_end.? - 4];
    const body = bufs.req[hdr_end.? .. @min(got, hdr_end.? + content_len)];

    if (std.mem.startsWith(u8, req_head, "GET /health")) {
        send_json(fd, 200, "{\"status\":\"ok\"}");
        return;
    }
    if (std.mem.startsWith(u8, req_head, "GET /v1/models")) {
        var b: [512]u8 = undefined;
        const s = std.fmt.bufPrint(&b, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"qwen\"}}]}}", .{cfg.model_name}) catch return;
        send_json(fd, 200, s);
        return;
    }
    if (!std.mem.startsWith(u8, req_head, "POST /v1/chat/completions")) {
        send_json(fd, 404, "{\"error\":\"not found\"}");
        return;
    }

    // Parse OpenAI JSON request (zero-malloc flat extraction)
    var msgs: [256]tokenizer_mod.Tokenizer.ChatMessage = undefined;
    var msg_storage_off: usize = 0;
    const n_msgs = extract_messages(body, &msgs, bufs.resp, &msg_storage_off);
    if (n_msgs == 0) {
        send_json(fd, 400, "{\"error\":\"missing messages\"}");
        return;
    }

    const stream = json_find_bool(body, "\"stream\"") orelse false;
    const temp = json_find_f32(body, "\"temperature\"") orelse cfg.default_temperature;
    const top_p = json_find_f32(body, "\"top_p\"") orelse cfg.default_top_p;
    const top_k = json_find_i32(body, "\"top_k\"") orelse cfg.default_top_k;
    const max_toks: u32 = @intCast(@max(1, json_find_i32(body, "\"max_tokens\"") orelse json_find_i32(body, "\"max_completion_tokens\"") orelse @as(i32, @intCast(cfg.default_max_tokens))));
    const preserve = json_find_bool(body, "\"preserve_thinking\"") orelse true;
    var eff_buf: [16]u8 = undefined;
    const effort = blk: {
        if (json_find_bool(body, "\"enable_thinking\"")) |et| {
            if (!et) break :blk "off";
        }
        if (json_find_str(body, "\"reasoning_effort\"", &eff_buf)) |s| break :blk s;
        break :blk cfg.default_effort;
    };

    const n_prompt = tok.render_chat_tokens(msgs[0..n_msgs], effort, preserve, &bufs.tok_scratch, bufs.tokens);
    if (n_prompt == 0 or n_prompt >= eng.max_ctx) {
        send_json(fd, 400, "{\"error\":\"prompt empty or exceeds context\"}");
        return;
    }
    const eff_max = @min(max_toks, eng.max_ctx - @as(u32, @intCast(n_prompt)));

    const GenCtx = struct {
        fd: i32,
        tok: *const tokenizer_mod.Tokenizer,
        model: []const u8,
        stream: bool,
        in_think: bool,
        content_buf: []u8,
        content_len: usize = 0,
        reason_buf: []u8,
        reason_len: usize = 0,
        sse_buf: [4096]u8 = undefined,

        fn on_token(raw: *anyopaque, id: i32) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (id == self.tok.id_im_end or id == self.tok.id_eos) return false;
            if (id == self.tok.id_think_close) {
                self.in_think = false;
                return true;
            }
            if (id == self.tok.id_think_open) {
                self.in_think = true;
                return true;
            }
            const piece = self.tok.token_bytes(id);
            if (piece.len == 0) return true;

            if (self.stream) {
                const field = if (self.in_think) "reasoning_content" else "content";
                var w: usize = 0;
                const pfx = std.fmt.bufPrint(self.sse_buf[w..], "data: {{\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":\"", .{ self.model, field }) catch return true;
                w += pfx.len;
                w += json_escape(piece, self.sse_buf[w..]);
                const sfx = "\"},\"finish_reason\":null}]}\n\n";
                if (w + sfx.len <= self.sse_buf.len) {
                    @memcpy(self.sse_buf[w .. w + sfx.len], sfx);
                    w += sfx.len;
                    _ = write_all(self.fd, self.sse_buf[0..w]);
                }
            } else {
                if (self.in_think) {
                    if (self.reason_len + piece.len <= self.reason_buf.len) {
                        @memcpy(self.reason_buf[self.reason_len .. self.reason_len + piece.len], piece);
                        self.reason_len += piece.len;
                    }
                } else {
                    if (self.content_len + piece.len <= self.content_buf.len) {
                        @memcpy(self.content_buf[self.content_len .. self.content_len + piece.len], piece);
                        self.content_len += piece.len;
                    }
                }
            }
            return true;
        }
    };

    var gctx: GenCtx = .{
        .fd = fd,
        .tok = tok,
        .model = cfg.model_name,
        .stream = stream,
        .in_think = !std.mem.eql(u8, effort, "off"),
        .content_buf = bufs.content,
        .reason_buf = bufs.reasoning,
    };

    if (stream) {
        const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        _ = write_all(fd, hdr);
    }

    const st = eng.generate(
        bufs.tokens[0..n_prompt],
        eff_max,
        .{ .temperature = temp, .top_p = top_p, .top_k = top_k },
        tok.id_im_end,
        @ptrCast(&gctx),
        GenCtx.on_token,
    );

    const dec_tps = if (st.decode_ms > 0.0) (@as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms) else 0.0;
    tiger.print_stdout(
        "[req] prompt={d} (cached={d}) gen={d} | prefill={d:.1}ms | decode={d:.1}ms ({d:.1} tok/s)\n",
        .{ st.prompt_tokens, st.cached_tokens, st.generated_tokens, st.prefill_ms, st.decode_ms, dec_tps },
    );

    if (stream) {
        var fin_buf: [512]u8 = undefined;
        const fin = std.fmt.bufPrint(
            &fin_buf,
            "data: {{\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion.chunk\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\ndata: [DONE]\n\n",
            .{ cfg.model_name, st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens },
        ) catch return;
        _ = write_all(fd, fin);
    } else {
        var w: usize = 0;
        const head = std.fmt.bufPrint(bufs.resp[w..], "{{\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion\",\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"", .{cfg.model_name}) catch return;
        w += head.len;
        w += json_escape(gctx.content_buf[0..gctx.content_len], bufs.resp[w..]);
        if (gctx.reason_len > 0) {
            const mid = "\",\"reasoning_content\":\"";
            @memcpy(bufs.resp[w .. w + mid.len], mid);
            w += mid.len;
            w += json_escape(gctx.reason_buf[0..gctx.reason_len], bufs.resp[w..]);
        }
        const tail = std.fmt.bufPrint(
            bufs.resp[w..],
            "\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
            .{ st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens },
        ) catch return;
        w += tail.len;
        send_json(fd, 200, bufs.resp[0..w]);
    }
}

fn write_all(fd: i32, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const w = tiger.write(fd, data.ptr + off, data.len - off);
        if (w <= 0) return false;
        off += @intCast(w);
    }
    return true;
}

fn send_json(fd: i32, status: u16, body: []const u8) void {
    var hbuf: [256]u8 = undefined;
    const msg = if (status == 200) "OK" else if (status == 400) "Bad Request" else "Not Found";
    const hdr = std.fmt.bufPrint(&hbuf, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, msg, body.len }) catch return;
    _ = write_all(fd, hdr);
    _ = write_all(fd, body);
}

fn parse_ipv4(host: []const u8) u32 {
    if (std.mem.eql(u8, host, "0.0.0.0")) return 0;
    var parts: [4]u8 = .{ 127, 0, 0, 1 };
    var it = std.mem.splitScalar(u8, host, '.');
    var i: usize = 0;
    while (it.next()) |p| : (i += 1) {
        if (i >= 4) break;
        parts[i] = std.fmt.parseInt(u8, p, 10) catch 0;
    }
    return @bitCast(parts);
}

fn parse_content_length(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len > 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

fn json_escape(src: []const u8, dst: []u8) usize {
    var o: usize = 0;
    for (src) |c| {
        if (o + 6 >= dst.len) break;
        switch (c) {
            '"' => { dst[o] = '\\'; dst[o + 1] = '"'; o += 2; },
            '\\' => { dst[o] = '\\'; dst[o + 1] = '\\'; o += 2; },
            '\n' => { dst[o] = '\\'; dst[o + 1] = 'n'; o += 2; },
            '\r' => { dst[o] = '\\'; dst[o + 1] = 'r'; o += 2; },
            '\t' => { dst[o] = '\\'; dst[o + 1] = 't'; o += 2; },
            else => if (c < 0x20) {
                const hex = "0123456789abcdef";
                dst[o] = '\\'; dst[o + 1] = 'u'; dst[o + 2] = '0'; dst[o + 3] = '0';
                dst[o + 4] = hex[c >> 4]; dst[o + 5] = hex[c & 0xf];
                o += 6;
            } else {
                dst[o] = c;
                o += 1;
            },
        }
    }
    return o;
}

fn json_find_bool(s: []const u8, key: []const u8) ?bool {
    const idx = std.mem.indexOf(u8, s, key) orelse return null;
    var p = idx + key.len;
    while (p < s.len and (s[p] == ' ' or s[p] == ':' or s[p] == '\t')) p += 1;
    if (p + 4 <= s.len and std.mem.eql(u8, s[p .. p + 4], "true")) return true;
    if (p + 5 <= s.len and std.mem.eql(u8, s[p .. p + 5], "false")) return false;
    return null;
}

fn json_find_f32(s: []const u8, key: []const u8) ?f32 {
    const idx = std.mem.indexOf(u8, s, key) orelse return null;
    var p = idx + key.len;
    while (p < s.len and (s[p] == ' ' or s[p] == ':' or s[p] == '\t')) p += 1;
    const st = p;
    while (p < s.len and ((s[p] >= '0' and s[p] <= '9') or s[p] == '.' or s[p] == '-' or s[p] == 'e' or s[p] == 'E')) p += 1;
    if (p == st) return null;
    return std.fmt.parseFloat(f32, s[st..p]) catch null;
}

fn json_find_i32(s: []const u8, key: []const u8) ?i32 {
    const idx = std.mem.indexOf(u8, s, key) orelse return null;
    var p = idx + key.len;
    while (p < s.len and (s[p] == ' ' or s[p] == ':' or s[p] == '\t')) p += 1;
    const st = p;
    if (p < s.len and s[p] == '-') p += 1;
    while (p < s.len and s[p] >= '0' and s[p] <= '9') p += 1;
    if (p == st) return null;
    return std.fmt.parseInt(i32, s[st..p], 10) catch null;
}

fn json_find_str(s: []const u8, key: []const u8, out: []u8) ?[]const u8 {
    const idx = std.mem.indexOf(u8, s, key) orelse return null;
    var p = idx + key.len;
    while (p < s.len and (s[p] == ' ' or s[p] == ':' or s[p] == '\t')) p += 1;
    if (p >= s.len or s[p] != '"') return null;
    const n = unescape_str(s, &p, out);
    return out[0..n];
}

fn extract_messages(body: []const u8, out: []tokenizer_mod.Tokenizer.ChatMessage, store: []u8, store_off: *usize) usize {
    const midx = std.mem.indexOf(u8, body, "\"messages\"") orelse return 0;
    var p = midx + "\"messages\"".len;
    while (p < body.len and body[p] != '[') p += 1;
    if (p >= body.len) return 0;
    p += 1;
    var count: usize = 0;
    while (p < body.len and count < out.len) {
        while (p < body.len and (body[p] == ' ' or body[p] == '\n' or body[p] == '\r' or body[p] == '\t' or body[p] == ',')) p += 1;
        if (p >= body.len or body[p] == ']') break;
        if (body[p] != '{') break;
        p += 1;
        var role: []const u8 = "";
        var content: []const u8 = "";
        var reasoning: []const u8 = "";
        while (p < body.len) {
            while (p < body.len and (body[p] == ' ' or body[p] == '\n' or body[p] == '\r' or body[p] == '\t' or body[p] == ',')) p += 1;
            if (p >= body.len or body[p] == '}') { if (p < body.len) p += 1; break; }
            var kbuf: [64]u8 = undefined;
            const klen = unescape_str(body, &p, &kbuf);
            const k = kbuf[0..klen];
            while (p < body.len and (body[p] == ' ' or body[p] == ':' or body[p] == '\t')) p += 1;
            if (std.mem.eql(u8, k, "role") and p < body.len and body[p] == '"') {
                const st = store_off.*;
                const n = unescape_str(body, &p, store[st..]);
                store_off.* += n;
                role = store[st .. st + n];
            } else if (std.mem.eql(u8, k, "content") and p < body.len and body[p] == '"') {
                const st = store_off.*;
                const n = unescape_str(body, &p, store[st..]);
                store_off.* += n;
                content = store[st .. st + n];
            } else if ((std.mem.eql(u8, k, "reasoning_content") or std.mem.eql(u8, k, "reasoning")) and p < body.len and body[p] == '"') {
                const st = store_off.*;
                const n = unescape_str(body, &p, store[st..]);
                store_off.* += n;
                reasoning = store[st .. st + n];
            } else {
                skip_val(body, &p);
            }
        }
        if (role.len > 0) {
            out[count] = .{ .role = role, .content = content, .reasoning = reasoning };
            count += 1;
        }
    }
    return count;
}

fn unescape_str(s: []const u8, p: *usize, out: []u8) usize {
    if (p.* >= s.len or s[p.*] != '"') return 0;
    p.* += 1;
    var o: usize = 0;
    while (p.* < s.len) {
        const c = s[p.*];
        p.* += 1;
        if (c == '"') break;
        if (c == '\\' and p.* < s.len) {
            const e = s[p.*];
            p.* += 1;
            const ch: u8 = switch (e) {
                'n' => '\n', 'r' => '\r', 't' => '\t', '"' => '"', '\\' => '\\', '/' => '/',
                else => e,
            };
            if (o < out.len) { out[o] = ch; o += 1; }
        } else {
            if (o < out.len) { out[o] = c; o += 1; }
        }
    }
    return o;
}

fn skip_val(s: []const u8, p: *usize) void {
    while (p.* < s.len and (s[p.*] == ' ' or s[p.*] == '\t' or s[p.*] == '\n' or s[p.*] == '\r')) p.* += 1;
    if (p.* >= s.len) return;
    if (s[p.*] == '"') { var d: [1]u8 = undefined; _ = unescape_str(s, p, &d); return; }
    if (s[p.*] == '{' or s[p.*] == '[') {
        var depth: i32 = 0;
        while (p.* < s.len) {
            if (s[p.*] == '"') { var d: [1]u8 = undefined; _ = unescape_str(s, p, &d); continue; }
            if (s[p.*] == '{' or s[p.*] == '[') depth += 1 else if (s[p.*] == '}' or s[p.*] == ']') {
                depth -= 1;
                p.* += 1;
                if (depth == 0) return;
                continue;
            }
            p.* += 1;
        }
        return;
    }
    while (p.* < s.len and s[p.*] != ',' and s[p.*] != '}' and s[p.*] != ']') p.* += 1;
}
