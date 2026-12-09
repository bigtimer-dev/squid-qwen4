// Native Zero-Malloc OpenAI HTTP/1.1 + SSE Server for Qwen4-35B-A3B (`squid-qwen4 serve`).
// Exposes /v1/chat/completions (streaming & non-streaming with reasoning_content, reasoning_effort,
// multipart content arrays, OpenAI `tools` + Qwen4 `<tool_call>` XML parsing/replay),
// /v1/models (with max_model_len & max_output_tokens), and /health on a single POSIX socket loop.
const std = @import("std");
const constants = @import("constants.zig");
const engine_mod = @import("engine.zig");
const tiger = @import("../tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");
const vision_mod = @import("vision.zig");

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    model_name: []const u8 = "qwen4-35b-a3b",
    default_effort: []const u8 = "high",
    default_temperature: f32 = 1.0,
    default_top_p: f32 = 0.95,
    default_top_k: i32 = 20,
    default_min_p: f32 = 0.0,
    default_presence_penalty: f32 = 0.0,
    default_max_tokens: u32 = 16384,
    default_max_think_tokens: i32 = 0, // 0 = auto by effort (4096 low / 12288 high / 24576 xhigh), <0 = unlimited
    detect_think_loop: bool = true,
    keep_history_thinking: bool = false,
};

pub const max_messages: usize = 1024;
pub const max_in_tool_calls: usize = 2048;
pub const max_out_tool_calls: usize = 64;
pub const max_tools: usize = 256;
pub const max_tool_params: usize = 2048;
pub const max_content_parts: usize = 4096;
pub const max_req_bytes: usize = 64 * 1024 * 1024;
pub const max_image_bytes: usize = 48 * 1024 * 1024;

pub const ParamKind = enum(u8) {
    unknown = 0,
    string = 1,
    integer = 2,
    number = 3,
    boolean = 4,
    object = 5,
    array = 6,
    null_type = 7,
};

pub const ToolParamEntry = struct {
    fn_name: []const u8,
    param_name: []const u8,
    kind: ParamKind,
};

pub const ToolSchemaTable = struct {
    entries: []ToolParamEntry,
    count: usize = 0,

    pub fn lookup(self: *const ToolSchemaTable, fn_name: []const u8, param_name: []const u8) ParamKind {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const e = self.entries[i];
            if (std.mem.eql(u8, e.fn_name, fn_name) and std.mem.eql(u8, e.param_name, param_name)) {
                return e.kind;
            }
        }
        return .unknown;
    }

    pub fn add(self: *ToolSchemaTable, fn_name: []const u8, param_name: []const u8, kind: ParamKind) void {
        if (self.count >= self.entries.len or fn_name.len == 0 or param_name.len == 0) return;
        self.entries[self.count] = .{
            .fn_name = fn_name,
            .param_name = param_name,
            .kind = kind,
        };
        self.count += 1;
    }
};

pub const ParsedToolCall = struct {
    id_hex: [12]u8 = @splat('0'),
    name: []const u8 = "",
    arguments_json: []const u8 = "{}",
};

var g_stop = std.atomic.Value(bool).init(false);

fn handle_sig(_: std.posix.SIG) callconv(.c) void {
    g_stop.store(true, .release);
}

const ServerBufs = struct {
    req: []u8,
    resp: []u8,
    msg_store: []u8,
    tool_schema_store: []u8,
    content: []u8,
    reasoning: []u8,
    tool_raw: []u8,
    tool_store: []u8,
    sse_buf: []u8,
    image_bytes: []u8,
    images: []vision_mod.ImageRef,
    content_parts: []tokenizer_mod.Tokenizer.ContentPart,
    tokens: []i32,
    msgs: []tokenizer_mod.Tokenizer.ChatMessage,
    in_tool_calls: []tokenizer_mod.Tokenizer.ToolCall,
    tools_items: [][]const u8,
    tool_params: []ToolParamEntry,
    tok_scratch: tokenizer_mod.TokenizerScratch,

    fn init(max_ctx: u32) ServerBufs {
        return .{
            .req = tiger.alloc_host_zeroed(u8, max_req_bytes),
            .resp = tiger.alloc_host_zeroed(u8, 4 * 1024 * 1024),
            .msg_store = tiger.alloc_host_zeroed(u8, 16 * 1024 * 1024),
            .tool_schema_store = tiger.alloc_host_zeroed(u8, 1024 * 1024),
            .content = tiger.alloc_host_zeroed(u8, 2 * 1024 * 1024),
            .reasoning = tiger.alloc_host_zeroed(u8, 2 * 1024 * 1024),
            .tool_raw = tiger.alloc_host_zeroed(u8, 1024 * 1024),
            .tool_store = tiger.alloc_host_zeroed(u8, 2 * 1024 * 1024),
            .sse_buf = tiger.alloc_host_zeroed(u8, 65536),
            .image_bytes = tiger.alloc_host_zeroed(u8, max_image_bytes),
            .images = tiger.alloc_host_zeroed(vision_mod.ImageRef, vision_mod.images_per_request_max),
            .content_parts = tiger.alloc_host_zeroed(tokenizer_mod.Tokenizer.ContentPart, max_content_parts),
            .tokens = tiger.alloc_host_zeroed(i32, @max(@as(usize, 262_144), @as(usize, max_ctx))),
            .msgs = tiger.alloc_host_zeroed(tokenizer_mod.Tokenizer.ChatMessage, max_messages),
            .in_tool_calls = tiger.alloc_host_zeroed(tokenizer_mod.Tokenizer.ToolCall, max_in_tool_calls),
            .tools_items = tiger.alloc_host_zeroed([]const u8, max_tools),
            .tool_params = tiger.alloc_host_zeroed(ToolParamEntry, max_tool_params),
            .tok_scratch = tokenizer_mod.TokenizerScratch.init(),
        };
    }

    fn deinit(self: *ServerBufs) void {
        tiger.free_host_slice(u8, self.req);
        tiger.free_host_slice(u8, self.resp);
        tiger.free_host_slice(u8, self.msg_store);
        tiger.free_host_slice(u8, self.tool_schema_store);
        tiger.free_host_slice(u8, self.content);
        tiger.free_host_slice(u8, self.reasoning);
        tiger.free_host_slice(u8, self.tool_raw);
        tiger.free_host_slice(u8, self.tool_store);
        tiger.free_host_slice(u8, self.sse_buf);
        tiger.free_host_slice(u8, self.image_bytes);
        tiger.free_host_slice(vision_mod.ImageRef, self.images);
        tiger.free_host_slice(tokenizer_mod.Tokenizer.ContentPart, self.content_parts);
        tiger.free_host_slice(i32, self.tokens);
        tiger.free_host_slice(tokenizer_mod.Tokenizer.ChatMessage, self.msgs);
        tiger.free_host_slice(tokenizer_mod.Tokenizer.ToolCall, self.in_tool_calls);
        tiger.free_host_slice([]const u8, self.tools_items);
        tiger.free_host_slice(ToolParamEntry, self.tool_params);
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
    _ = tiger.signal(tiger.SIGPIPE, tiger.SIG_IGN);

    var bufs = ServerBufs.init(eng.max_ctx);
    defer bufs.deinit();

    const rcv_timeout_s = env_timeout_s("SQUID_HTTP_RECV_TIMEOUT_S", 30);
    const snd_timeout_s = env_timeout_s("SQUID_HTTP_SEND_TIMEOUT_S", 60);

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

    var prng_state: u64 = tiger.clock_monotonic_ns() ^ 0x9e3779b97f4a7c15;
    tiger.print_stdout("[server] Qwen4 OpenAI API listening on http://{s}:{d}/v1 (model={s})\n", .{ cfg.host, cfg.port, cfg.model_name });

    while (!g_stop.load(.acquire)) {
        const client = tiger.accept(sock, null, null);
        if (client < 0) continue;
        defer _ = tiger.close(client);
        if (rcv_timeout_s > 0) {
            const tv: tiger.Timeval = .{ .tv_sec = rcv_timeout_s, .tv_usec = 0 };
            _ = tiger.setsockopt(client, tiger.SOL_SOCKET, tiger.SO_RCVTIMEO, &tv, @sizeOf(tiger.Timeval));
        }
        if (snd_timeout_s > 0) {
            const tv: tiger.Timeval = .{ .tv_sec = snd_timeout_s, .tv_usec = 0 };
            _ = tiger.setsockopt(client, tiger.SOL_SOCKET, tiger.SO_SNDTIMEO, &tv, @sizeOf(tiger.Timeval));
        }
        handle_client(client, eng, tok, &bufs, cfg, &prng_state);
    }
    tiger.print_stdout("\n[server] Shutting down cleanly.\n", .{});
}

fn handle_client(
    fd: i32,
    eng: *engine_mod.Engine,
    tok: *const tokenizer_mod.Tokenizer,
    bufs: *ServerBufs,
    cfg: ServerConfig,
    prng_state: *u64,
) void {
    // Read HTTP headers + body (supports Expect: 100-continue)
    var got: usize = 0;
    var hdr_end: ?usize = null;
    var content_len: usize = 0;
    var sent_continue = false;
    while (got < bufs.req.len) {
        const n = tiger.read(fd, bufs.req.ptr + got, bufs.req.len - got);
        if (n < 0) {
            if (tiger.get_errno() == tiger.EINTR) continue;
            break;
        }
        if (n == 0) break;
        got += @intCast(n);
        if (hdr_end == null) {
            if (std.mem.indexOf(u8, bufs.req[0..got], "\r\n\r\n")) |idx| {
                hdr_end = idx + 4;
                content_len = parse_content_length(bufs.req[0..idx]);
                if (content_len > bufs.req.len or hdr_end.? > bufs.req.len - content_len) {
                    send_json(fd, 413, "{\"error\":\"request body exceeds 64 MiB limit\"}");
                    return;
                }
                if (!sent_continue and has_expect_continue(bufs.req[0..idx]) and got < hdr_end.? + content_len) {
                    _ = write_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
                    sent_continue = true;
                }
            }
        }
        if (hdr_end) |he| {
            if (content_len > bufs.req.len or he > bufs.req.len - content_len) {
                send_json(fd, 413, "{\"error\":\"request body exceeds 64 MiB limit\"}");
                return;
            }
            if (got >= he + content_len) break;
        }
    }
    if (hdr_end == null) return;
    const req_head = bufs.req[0 .. hdr_end.? - 4];
    const body = bufs.req[hdr_end.? .. @min(got, hdr_end.? + content_len)];

    const req_line_end = std.mem.indexOf(u8, req_head, "\r\n") orelse req_head.len;
    const req_line = req_head[0..req_line_end];
    const sp1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse 0;
    const method = req_line[0..sp1];
    const rest = if (sp1 + 1 <= req_line.len) req_line[sp1 + 1 ..] else "";
    const sp2 = std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len;
    const full_target = rest[0..sp2];
    const qmark = std.mem.indexOfScalar(u8, full_target, '?') orelse full_target.len;
    const path = full_target[0..qmark];

    if (std.mem.eql(u8, method, "OPTIONS")) {
        _ = write_all(fd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        send_json(fd, 200, "{\"status\":\"ok\"}");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        var bw = tiger.ByteWriter.init(bufs.resp);
        const ok = bw.try_append_slice("{\"object\":\"list\",\"data\":[{\"id\":") and
            bw.try_append_json_escaped(cfg.model_name) and
            bw.try_append_fmt(",\"object\":\"model\",\"created\":{d},\"owned_by\":\"qwen\",\"max_model_len\":{d},\"max_output_tokens\":{d},\"vision\":{s}}}]}}", .{
                tiger.epoch_seconds(),
                eng.max_ctx,
                cfg.default_max_tokens,
                if (eng.vision.max_tokens > 0 and !eng.vision.load_failed) "true" else "false",
            });
        if (ok) send_json(fd, 200, bw.slice());
        return;
    }
    if (!std.mem.eql(u8, method, "POST") or
        (!std.mem.eql(u8, path, "/v1/chat/completions") and !std.mem.eql(u8, path, "/chat/completions")))
    {
        send_json(fd, 404, "{\"error\":\"not found\"}");
        return;
    }

    // Parse top-level OpenAI JSON object cleanly (never confused by keys inside user text!)
    var messages_json: []const u8 = "";
    var tools_json: []const u8 = "";
    var stream: bool = false;
    var temp: f32 = cfg.default_temperature;
    var top_p: f32 = cfg.default_top_p;
    var top_k: i32 = cfg.default_top_k;
    var min_p: f32 = cfg.default_min_p;
    var presence_penalty: f32 = cfg.default_presence_penalty;
    var max_toks_i32: i32 = @intCast(cfg.default_max_tokens);
    var max_think_i32: i32 = cfg.default_max_think_tokens;
    var preserve: bool = cfg.keep_history_thinking;
    var enable_thinking: ?bool = null;
    var has_reasoning_effort: bool = false;
    var eff_buf: [32]u8 = undefined;
    var eff_len: usize = 0;
    var tool_choice_none: bool = false;

    {
        var pos: usize = 0;
        tokenizer_mod.skip_ws(body, &pos);
        if (pos >= body.len or body[pos] != '{') {
            send_json(fd, 400, "{\"error\":\"invalid json body\"}");
            return;
        }
        pos += 1;
        var kbuf: [64]u8 = undefined;
        while (pos < body.len) {
            tokenizer_mod.skip_ws(body, &pos);
            if (pos >= body.len or body[pos] == '}') break;
            if (body[pos] == ',') {
                pos += 1;
                continue;
            }
            if (body[pos] != '"') break;
            const klen = tokenizer_mod.parse_json_str(body, &pos, &kbuf);
            const k = kbuf[0..klen];
            tokenizer_mod.skip_ws(body, &pos);
            if (pos >= body.len or body[pos] != ':') break;
            pos += 1;
            tokenizer_mod.skip_ws(body, &pos);
            if (pos >= body.len) break;

            if (std.mem.eql(u8, k, "messages")) {
                const st = pos;
                tokenizer_mod.skip_json_val(body, &pos);
                messages_json = body[st..pos];
            } else if (std.mem.eql(u8, k, "tools")) {
                const st = pos;
                tokenizer_mod.skip_json_val(body, &pos);
                tools_json = body[st..pos];
            } else if (std.mem.eql(u8, k, "stream")) {
                if (parse_json_bool(body, &pos)) |v| stream = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "temperature")) {
                if (parse_json_f32(body, &pos)) |v| temp = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "top_p")) {
                if (parse_json_f32(body, &pos)) |v| top_p = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "top_k")) {
                if (parse_json_i32(body, &pos)) |v| top_k = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "min_p")) {
                if (parse_json_f32(body, &pos)) |v| min_p = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "presence_penalty")) {
                if (parse_json_f32(body, &pos)) |v| presence_penalty = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "max_tokens") or std.mem.eql(u8, k, "max_completion_tokens")) {
                if (parse_json_i32(body, &pos)) |v| max_toks_i32 = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "max_think_tokens")) {
                if (parse_json_i32(body, &pos)) |v| max_think_i32 = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "preserve_thinking")) {
                if (parse_json_bool(body, &pos)) |v| preserve = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "enable_thinking")) {
                if (parse_json_bool(body, &pos)) |v| enable_thinking = v else tokenizer_mod.skip_json_val(body, &pos);
            } else if (std.mem.eql(u8, k, "reasoning_effort") and body[pos] == '"') {
                eff_len = tokenizer_mod.parse_json_str(body, &pos, &eff_buf);
                has_reasoning_effort = true;
            } else if (std.mem.eql(u8, k, "tool_choice")) {
                if (body[pos] == '"') {
                    var tc_buf: [32]u8 = undefined;
                    const tc_len = tokenizer_mod.parse_json_str(body, &pos, &tc_buf);
                    if (std.mem.eql(u8, tc_buf[0..tc_len], "none")) tool_choice_none = true;
                } else {
                    tokenizer_mod.skip_json_val(body, &pos);
                }
            } else {
                tokenizer_mod.skip_json_val(body, &pos);
            }
        }
    }

    var msg_store_off: usize = 0;
    var in_tc_off: usize = 0;
    var parts_off: usize = 0;
    var imgs: ImageCollector = .{
        .max_tokens = eng.vision.max_tokens,
        .bytes_buf = bufs.image_bytes,
        .refs = bufs.images,
    };
    const n_msgs = extract_messages_with_images(
        messages_json,
        bufs.msgs,
        bufs.in_tool_calls,
        &in_tc_off,
        bufs.content_parts,
        &parts_off,
        bufs.msg_store,
        &msg_store_off,
        &imgs,
    );
    if (msg_store_off >= bufs.msg_store.len - 256) {
        send_json(fd, 413, "{\"error\":\"message payload exceeds 16 MiB store limit\"}");
        return;
    }
    if (imgs.err) |emsg| {
        var bw = tiger.ByteWriter.init(bufs.resp);
        if (bw.try_append_slice("{\"error\":{\"message\":") and
            bw.try_append_json_escaped(emsg) and
            bw.try_append_slice(",\"type\":\"invalid_request_error\"}}"))
        {
            send_json(fd, 400, bw.slice());
        } else {
            send_json(fd, 400, "{\"error\":\"invalid image\"}");
        }
        return;
    }
    if (n_msgs == 0) {
        send_json(fd, 400, "{\"error\":\"missing messages\"}");
        return;
    }
    if (imgs.count > 0 and !eng.vision.ready()) {
        send_json(fd, 500, "{\"error\":{\"message\":\"vision encoder failed to load\",\"type\":\"server_error\"}}");
        return;
    }

    var schema_table: ToolSchemaTable = .{ .entries = bufs.tool_params, .count = 0 };
    var tool_schema_off: usize = 0;
    const n_tools = if (tool_choice_none) 0 else extract_tools(
        tools_json,
        bufs.tools_items,
        bufs.tool_schema_store,
        &tool_schema_off,
        &schema_table,
    );

    const max_toks: u32 = @intCast(@max(1, max_toks_i32));
    const effort = blk: {
        if (enable_thinking) |et| {
            if (!et) break :blk "off";
        }
        if (has_reasoning_effort) break :blk tokenizer_mod.Tokenizer.normalize_reasoning_effort(eff_buf[0..eff_len]);
        break :blk tokenizer_mod.Tokenizer.normalize_reasoning_effort(cfg.default_effort);
    };

    const n_prompt = tok.render_chat_tokens_with_tools_and_images(
        bufs.msgs[0..n_msgs],
        bufs.tools_items[0..n_tools],
        imgs.refs[0..imgs.count],
        effort,
        preserve,
        &bufs.tok_scratch,
        bufs.tokens,
    );
    if (n_prompt == 0 or n_prompt >= eng.max_ctx) {
        send_json(fd, 400, "{\"error\":\"prompt empty or exceeds context\"}");
        return;
    }
    const eff_max = @min(max_toks, eng.max_ctx - @as(u32, @intCast(n_prompt)));

    var req_id_buf: [32]u8 = undefined;
    var req_hex: [12]u8 = undefined;
    fill_random_hex(prng_state, &req_hex);
    const req_id = std.fmt.bufPrint(&req_id_buf, "chatcmpl-q4-{s}", .{req_hex}) catch "chatcmpl-q4";
    const created: i64 = tiger.epoch_seconds();

    var parser = Qwen4StreamParser.init(
        tok,
        !std.mem.eql(u8, effort, "off"),
        &schema_table,
        bufs.content,
        bufs.reasoning,
        bufs.tool_raw,
        bufs.tool_store,
        prng_state,
    );

    const GenCtx = struct {
        fd: i32,
        req_id: []const u8,
        created: i64,
        model: []const u8,
        stream: bool,
        sse_buf: []u8,
        parser: *Qwen4StreamParser,
        conn_ok: bool = true,

        fn on_token(raw: *anyopaque, id: i32) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (g_stop.load(.acquire)) {
                self.conn_ok = false;
                return false;
            }
            const ev = self.parser.feed(id);
            if (ev.stop) return false;
            if (!self.stream) return true;

            if (ev.reasoning.len > 0) {
                if (!send_sse_text_delta(self.fd, self.sse_buf, self.req_id, self.created, self.model, "reasoning_content", ev.reasoning)) {
                    self.conn_ok = false;
                    return false;
                }
            }
            if (ev.content.len > 0) {
                if (!send_sse_text_chunked(self.fd, self.sse_buf, self.req_id, self.created, self.model, "content", ev.content)) {
                    self.conn_ok = false;
                    return false;
                }
            }
            if (ev.completed_tool_idx) |ti| {
                if (!send_sse_tool_call(self.fd, self.sse_buf, self.req_id, self.created, self.model, ti, self.parser.tool_calls[ti])) {
                    self.conn_ok = false;
                    return false;
                }
            }
            return true;
        }
    };

    var gctx: GenCtx = .{
        .fd = fd,
        .req_id = req_id,
        .created = created,
        .model = cfg.model_name,
        .stream = stream,
        .sse_buf = bufs.sse_buf,
        .parser = &parser,
    };

    if (stream) {
        const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if (!write_all(fd, hdr)) return;
        if (!send_sse_role_delta(fd, bufs.sse_buf, req_id, created, cfg.model_name)) return;
    }

    // Identify end of the system+tools prefix (skipping short built-in effort header < 256 tok)
    // for PrefixStore checkpointing so branching requests with the same system prompt hit RAM/disk cache!
    var ckpt_pos: u32 = 0;
    {
        var ti: usize = 0;
        while (ti < n_prompt) : (ti += 1) {
            if (bufs.tokens[ti] == tok.id_im_end) {
                if (ti + 1 >= 256 and ti + 1 + 16 < n_prompt) {
                    ckpt_pos = @intCast(ti + 1);
                    break;
                }
            }
        }
    }

    const eff_max_think: u32 = blk: {
        if (std.mem.eql(u8, effort, "off") or max_think_i32 < 0) break :blk 0;
        const raw_cap: u32 = if (max_think_i32 > 0)
            @intCast(max_think_i32)
        else if (std.mem.eql(u8, effort, "low"))
            2048
        else if (std.mem.eql(u8, effort, "xhigh"))
            24576
        else
            12288;
        if (eff_max >= 512) {
            break :blk @min(raw_cap, (eff_max * 3) / 4);
        }
        break :blk raw_cap;
    };

    const st = eng.generate_with_images_ckpt(
        bufs.tokens[0..n_prompt],
        imgs.refs[0..imgs.count],
        eff_max,
        .{
            .temperature = temp,
            .top_p = top_p,
            .top_k = top_k,
            .min_p = min_p,
            .presence_penalty = presence_penalty,
            .max_think_tokens = eff_max_think,
            .detect_think_loop = cfg.detect_think_loop,
        },
        tok.id_im_end,
        @ptrCast(&gctx),
        GenCtx.on_token,
        ckpt_pos,
    );
    if (st.vision_error) {
        if (!stream) send_json(fd, 500, "{\"error\":{\"message\":\"vision encoding failed\",\"type\":\"server_error\"}}");
        return;
    }

    if (!gctx.conn_ok) {
        tiger.print_stdout(
            "[req] aborted (client disconnected) prompt={d} gen={d}\n",
            .{ st.prompt_tokens, st.generated_tokens },
        );
        return;
    }

    // Flush any remaining UTF-8 bytes or incomplete tool call (e.g., max_tokens hit mid-call)
    const flush_ev = parser.flush_incomplete();
    if (stream) {
        if (flush_ev.reasoning.len > 0) {
            if (!send_sse_text_delta(fd, bufs.sse_buf, req_id, created, cfg.model_name, "reasoning_content", flush_ev.reasoning)) return;
        }
        if (flush_ev.content.len > 0) {
            if (!send_sse_text_chunked(fd, bufs.sse_buf, req_id, created, cfg.model_name, "content", flush_ev.content)) return;
        }
    }

    const hit_stop_tok = (st.last_token_id == tok.id_im_end or st.last_token_id == tok.id_eos);
    const finish_reason: []const u8 = if (parser.tool_call_count > 0)
        "tool_calls"
    else if (hit_stop_tok)
        "stop"
    else
        "length";

    const dec_tps = if (st.decode_ms > 0.0) (@as(f64, @floatFromInt(st.generated_tokens)) * 1000.0 / st.decode_ms) else 0.0;
    const cut_tag: []const u8 = if (st.think_cut != .none) st.think_cut.name() else "";
    if (st.spec_steps > 0) {
        const acc = if (st.total_drafts > 0) (@as(f64, @floatFromInt(st.total_accepted)) * 100.0 / @as(f64, @floatFromInt(st.total_drafts))) else 0.0;
        const dl = @as(f64, @floatFromInt(st.total_accepted + st.spec_steps)) / @as(f64, @floatFromInt(st.spec_steps));
        if (cut_tag.len > 0) {
            tiger.print_stdout(
                "[req] prompt={d} (cached={d}) gen={d} tools={d} tc={d} think_cut={s}({d}) spec={d:.1}%/{d:.2} | prefill={d:.1}ms | decode={d:.1}ms ({d:.1} tok/s)\n",
                .{ st.prompt_tokens, st.cached_tokens, st.generated_tokens, n_tools, parser.tool_call_count, cut_tag, st.think_tokens, acc, dl, st.prefill_ms, st.decode_ms, dec_tps },
            );
        } else {
            tiger.print_stdout(
                "[req] prompt={d} (cached={d}) gen={d} tools={d} tc={d} spec={d:.1}%/{d:.2} | prefill={d:.1}ms | decode={d:.1}ms ({d:.1} tok/s)\n",
                .{ st.prompt_tokens, st.cached_tokens, st.generated_tokens, n_tools, parser.tool_call_count, acc, dl, st.prefill_ms, st.decode_ms, dec_tps },
            );
        }
    } else {
        if (cut_tag.len > 0) {
            tiger.print_stdout(
                "[req] prompt={d} (cached={d}) gen={d} tools={d} tc={d} think_cut={s}({d}) | prefill={d:.1}ms | decode={d:.1}ms ({d:.1} tok/s)\n",
                .{ st.prompt_tokens, st.cached_tokens, st.generated_tokens, n_tools, parser.tool_call_count, cut_tag, st.think_tokens, st.prefill_ms, st.decode_ms, dec_tps },
            );
        } else {
            tiger.print_stdout(
                "[req] prompt={d} (cached={d}) gen={d} tools={d} tc={d} | prefill={d:.1}ms | decode={d:.1}ms ({d:.1} tok/s)\n",
                .{ st.prompt_tokens, st.cached_tokens, st.generated_tokens, n_tools, parser.tool_call_count, st.prefill_ms, st.decode_ms, dec_tps },
            );
        }
    }

    if (stream) {
        var bw = tiger.ByteWriter.init(bufs.sse_buf);
        const ok = bw.try_append_slice("data: {\"id\":") and
            bw.try_append_json_escaped(req_id) and
            bw.try_append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}) and
            bw.try_append_json_escaped(cfg.model_name) and
            bw.try_append_slice(",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":") and
            bw.try_append_json_escaped(finish_reason) and
            bw.try_append_fmt("}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n", .{
                st.prompt_tokens,
                st.generated_tokens,
                st.prompt_tokens + st.generated_tokens,
                st.cached_tokens,
            });
        if (ok) _ = write_all(fd, bw.slice());
    } else {
        var bw = tiger.ByteWriter.init(bufs.resp);
        var ok = bw.try_append_slice("{\"id\":") and
            bw.try_append_json_escaped(req_id) and
            bw.try_append_fmt(",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created}) and
            bw.try_append_json_escaped(cfg.model_name) and
            bw.try_append_slice(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (ok) {
            if (parser.content_writer.length > 0 or parser.tool_call_count == 0) {
                ok = bw.try_append_json_escaped(parser.content_writer.slice());
            } else {
                ok = bw.try_append_slice("null");
            }
        }
        if (ok and parser.reasoning_writer.length > 0) {
            ok = bw.try_append_slice(",\"reasoning_content\":") and
                bw.try_append_json_escaped(parser.reasoning_writer.slice());
        }
        if (ok and parser.tool_call_count > 0) {
            ok = bw.try_append_slice(",\"tool_calls\":[");
            var ti: usize = 0;
            while (ok and ti < parser.tool_call_count) : (ti += 1) {
                if (ti > 0) ok = bw.try_append_byte(',');
                if (!ok) break;
                const tc = parser.tool_calls[ti];
                ok = bw.try_append_slice("{\"id\":\"call_") and
                    bw.try_append_slice(&tc.id_hex) and
                    bw.try_append_slice("\",\"type\":\"function\",\"function\":{\"name\":") and
                    bw.try_append_json_escaped(tc.name) and
                    bw.try_append_slice(",\"arguments\":") and
                    bw.try_append_json_escaped(tc.arguments_json) and
                    bw.try_append_slice("}}");
            }
            if (ok) ok = bw.try_append_byte(']');
        }
        if (ok) {
            ok = bw.try_append_slice("},\"finish_reason\":") and
                bw.try_append_json_escaped(finish_reason) and
                bw.try_append_fmt("}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}", .{
                    st.prompt_tokens,
                    st.generated_tokens,
                    st.prompt_tokens + st.generated_tokens,
                    st.cached_tokens,
                });
        }
        if (!ok) {
            send_json(fd, 500, "{\"error\":\"response buffer overflow\"}");
            return;
        }
        send_json(fd, 200, bw.slice());
    }
}

// ---- Qwen4 Token Stream Parser (`<think>` + `<tool_call>` XML + UTF-8 framing) ----

pub const Qwen4StreamParser = struct {
    tok: *const tokenizer_mod.Tokenizer,
    schema_table: *const ToolSchemaTable,
    in_think: bool,
    in_tool: bool = false,
    pending_utf8: [16]u8 = undefined,
    pending_utf8_len: usize = 0,
    content_writer: tiger.ByteWriter,
    reasoning_writer: tiger.ByteWriter,
    tool_raw_writer: tiger.ByteWriter,
    tool_store_writer: tiger.ByteWriter,
    tool_calls: [max_out_tool_calls]ParsedToolCall = undefined,
    tool_call_count: usize = 0,
    prng_state: *u64,

    pub const FeedResult = struct {
        stop: bool = false,
        reasoning: []const u8 = &.{},
        content: []const u8 = &.{},
        completed_tool_idx: ?usize = null,
    };

    pub fn init(
        tok: *const tokenizer_mod.Tokenizer,
        in_think: bool,
        schema_table: *const ToolSchemaTable,
        content_buf: []u8,
        reasoning_buf: []u8,
        tool_raw_buf: []u8,
        tool_store_buf: []u8,
        prng_state: *u64,
    ) Qwen4StreamParser {
        return .{
            .tok = tok,
            .schema_table = schema_table,
            .in_think = in_think,
            .content_writer = tiger.ByteWriter.init(content_buf),
            .reasoning_writer = tiger.ByteWriter.init(reasoning_buf),
            .tool_raw_writer = tiger.ByteWriter.init(tool_raw_buf),
            .tool_store_writer = tiger.ByteWriter.init(tool_store_buf),
            .prng_state = prng_state,
        };
    }

    pub fn feed(self: *Qwen4StreamParser, id: i32) FeedResult {
        if (id == self.tok.id_im_end or id == self.tok.id_eos) {
            return .{ .stop = true };
        }
        if (id == self.tok.id_think_close and !self.in_tool) {
            const flushed = self.flush_pending_utf8(self.in_think);
            self.in_think = false;
            return flushed;
        }
        if (id == self.tok.id_think_open and !self.in_tool) {
            const flushed = self.flush_pending_utf8(self.in_think);
            self.in_think = true;
            return flushed;
        }
        if (id == self.tok.id_tool_open and !self.in_think) {
            const flushed = self.flush_pending_utf8(false);
            self.in_tool = true;
            self.tool_raw_writer.reset();
            return flushed;
        }
        if (id == self.tok.id_tool_close and self.in_tool) {
            self.in_tool = false;
            const raw = self.tool_raw_writer.slice();
            if (self.tool_call_count < max_out_tool_calls) {
                if (parse_qwen4_tool_call(raw, self.schema_table, &self.tool_store_writer)) |parsed| {
                    var tc = parsed;
                    fill_random_hex(self.prng_state, &tc.id_hex);
                    const idx = self.tool_call_count;
                    self.tool_calls[idx] = tc;
                    self.tool_call_count += 1;
                    self.tool_raw_writer.reset();
                    return .{ .completed_tool_idx = idx };
                }
            }
            // Fallback: malformed XML tool block -> emit as content so nothing is lost
            const start = self.content_writer.length;
            _ = self.content_writer.try_append_slice("<tool_call>");
            _ = self.content_writer.try_append_slice(raw);
            _ = self.content_writer.try_append_slice("</tool_call>");
            self.tool_raw_writer.reset();
            return .{ .content = self.content_writer.buffer[start..self.content_writer.length] };
        }

        const piece = self.tok.token_bytes(id);
        if (piece.len == 0) return .{};

        if (self.in_tool) {
            _ = self.tool_raw_writer.try_append_slice(piece);
            return .{};
        }
        return self.push_utf8_bytes(piece, self.in_think);
    }

    pub fn flush_incomplete(self: *Qwen4StreamParser) FeedResult {
        var res = self.flush_pending_utf8(self.in_think);
        if (self.in_tool and self.tool_raw_writer.length > 0) {
            const start = self.content_writer.length;
            _ = self.content_writer.try_append_slice("<tool_call>");
            _ = self.content_writer.try_append_slice(self.tool_raw_writer.slice());
            self.tool_raw_writer.reset();
            self.in_tool = false;
            res.content = self.content_writer.buffer[start..self.content_writer.length];
        }
        return res;
    }

    fn flush_pending_utf8(self: *Qwen4StreamParser, is_reasoning: bool) FeedResult {
        if (self.pending_utf8_len == 0) return .{};
        const rem = self.pending_utf8[0..self.pending_utf8_len];
        self.pending_utf8_len = 0;
        if (is_reasoning) {
            const start = self.reasoning_writer.length;
            if (!self.reasoning_writer.try_append_slice(rem)) return .{};
            return .{ .reasoning = self.reasoning_writer.buffer[start..self.reasoning_writer.length] };
        } else {
            const start = self.content_writer.length;
            if (!self.content_writer.try_append_slice(rem)) return .{};
            return .{ .content = self.content_writer.buffer[start..self.content_writer.length] };
        }
    }

    fn push_utf8_bytes(self: *Qwen4StreamParser, bytes: []const u8, is_reasoning: bool) FeedResult {
        var combined: [256]u8 = undefined;
        var comb_len: usize = 0;
        if (self.pending_utf8_len > 0) {
            @memcpy(combined[0..self.pending_utf8_len], self.pending_utf8[0..self.pending_utf8_len]);
            comb_len = self.pending_utf8_len;
        }
        const copy_len = @min(bytes.len, combined.len - comb_len);
        @memcpy(combined[comb_len .. comb_len + copy_len], bytes[0..copy_len]);
        comb_len += copy_len;

        const valid_len = valid_utf8_prefix_len(combined[0..comb_len]);
        const rem_len = comb_len - valid_len;
        if (rem_len <= self.pending_utf8.len) {
            @memcpy(self.pending_utf8[0..rem_len], combined[valid_len..comb_len]);
            self.pending_utf8_len = rem_len;
        } else {
            self.pending_utf8_len = 0;
        }
        if (valid_len == 0) return .{};

        const ready = combined[0..valid_len];
        if (is_reasoning) {
            const start = self.reasoning_writer.length;
            if (!self.reasoning_writer.try_append_slice(ready)) return .{};
            return .{ .reasoning = self.reasoning_writer.buffer[start..self.reasoning_writer.length] };
        } else {
            const start = self.content_writer.length;
            if (!self.content_writer.try_append_slice(ready)) return .{};
            return .{ .content = self.content_writer.buffer[start..self.content_writer.length] };
        }
    }
};

/// Parse Qwen4 XML tool-call body (`\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n`)
/// into OpenAI `{name, arguments_json}` with JSON-Schema type-aware parameter encoding
/// (matching `qwen4_detector.py`).
pub fn parse_qwen4_tool_call(
    raw: []const u8,
    schema_table: *const ToolSchemaTable,
    store: *tiger.ByteWriter,
) ?ParsedToolCall {
    const fn_open_idx = std.mem.indexOf(u8, raw, "<function=") orelse return null;
    const name_start = fn_open_idx + "<function=".len;
    const name_gt_rel = std.mem.indexOfScalar(u8, raw[name_start..], '>') orelse return null;
    const fn_name = std.mem.trim(u8, raw[name_start .. name_start + name_gt_rel], " \t\r\n");
    if (fn_name.len == 0) return null;

    var body_start = name_start + name_gt_rel + 1;
    if (body_start < raw.len and raw[body_start] == '\r') body_start += 1;
    if (body_start < raw.len and raw[body_start] == '\n') body_start += 1;

    const fn_close_idx = std.mem.lastIndexOf(u8, raw[body_start..], "</function>") orelse return null;
    const body = raw[body_start .. body_start + fn_close_idx];

    const saved_len = store.length;
    const name_off = store.length;
    if (!store.try_append_slice(fn_name)) {
        store.length = saved_len;
        return null;
    }
    const stored_name = store.buffer[name_off .. name_off + fn_name.len];

    const args_off = store.length;
    if (!store.try_append_byte('{')) {
        store.length = saved_len;
        return null;
    }

    var p: usize = 0;
    var param_count: usize = 0;
    while (p < body.len) {
        const p_open_rel = std.mem.indexOf(u8, body[p..], "<parameter=") orelse break;
        const key_start = p + p_open_rel + "<parameter=".len;
        const key_gt_rel = std.mem.indexOfScalar(u8, body[key_start..], '>') orelse break;
        const param_key = body[key_start .. key_start + key_gt_rel];

        var val_start = key_start + key_gt_rel + 1;
        if (val_start < body.len and body[val_start] == '\r') val_start += 1;
        if (val_start < body.len and body[val_start] == '\n') val_start += 1;

        const close_hit = find_param_close(body, val_start) orelse break;
        var val_end = close_hit.val_end;
        // Strip single trailing \r\n or \n before </parameter> (matches Qwen4's `\r?\n</parameter>`)
        if (val_end > val_start and body[val_end - 1] == '\n') {
            val_end -= 1;
            if (val_end > val_start and body[val_end - 1] == '\r') val_end -= 1;
        }
        const raw_val = body[val_start..val_end];
        p = close_hit.after_close;

        if (param_count > 0) {
            if (!store.try_append_byte(',')) {
                store.length = saved_len;
                return null;
            }
        }
        if (!store.try_append_json_escaped(param_key) or !store.try_append_byte(':')) {
            store.length = saved_len;
            return null;
        }
        const kind = schema_table.lookup(fn_name, param_key);
        if (!append_typed_param_json(raw_val, kind, store)) {
            store.length = saved_len;
            return null;
        }
        param_count += 1;
    }

    if (!store.try_append_byte('}')) {
        store.length = saved_len;
        return null;
    }
    return .{
        .name = stored_name,
        .arguments_json = store.buffer[args_off..store.length],
    };
}

const ParamCloseHit = struct {
    val_end: usize,
    after_close: usize,
};

/// Find the closing `</parameter>` for a parameter starting at `val_start`.
/// Prefers a `</parameter>` followed by whitespace + `<parameter=` or end-of-body so that
/// literal `</parameter>` text inside a code/file argument does not prematurely terminate it.
fn find_param_close(body: []const u8, val_start: usize) ?ParamCloseHit {
    const tag = "</parameter>";
    var search = val_start;
    var first_hit: ?ParamCloseHit = null;
    while (search < body.len) {
        const rel = std.mem.indexOf(u8, body[search..], tag) orelse break;
        const hit_pos = search + rel;
        const after = hit_pos + tag.len;
        const hit: ParamCloseHit = .{ .val_end = hit_pos, .after_close = after };
        if (first_hit == null) first_hit = hit;

        // Check what follows </parameter> after optional whitespace/newlines
        var nxt = after;
        while (nxt < body.len and (body[nxt] == ' ' or body[nxt] == '\t' or body[nxt] == '\r' or body[nxt] == '\n')) : (nxt += 1) {}
        if (nxt == body.len or std.mem.startsWith(u8, body[nxt..], "<parameter=")) {
            return hit;
        }
        search = after;
    }
    return first_hit;
}

fn append_typed_param_json(raw: []const u8, kind: ParamKind, store: *tiger.ByteWriter) bool {
    if (kind == .string) {
        return store.try_append_json_escaped(raw);
    }
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) {
        return store.try_append_json_escaped(raw);
    }
    switch (kind) {
        .integer => {
            if (is_valid_json_integer(trimmed)) return store.try_append_slice(trimmed);
            return store.try_append_json_escaped(raw);
        },
        .number => {
            if (is_valid_json_number(trimmed)) return store.try_append_slice(trimmed);
            return store.try_append_json_escaped(raw);
        },
        .boolean => {
            if (std.mem.eql(u8, trimmed, "true") or std.mem.eql(u8, trimmed, "false")) {
                return store.try_append_slice(trimmed);
            }
            return store.try_append_json_escaped(raw);
        },
        .null_type => {
            if (std.mem.eql(u8, trimmed, "null")) return store.try_append_slice("null");
            return store.try_append_json_escaped(raw);
        },
        .object => {
            if (trimmed[0] == '{' and is_valid_json_complete(trimmed)) {
                return store.try_append_slice(trimmed);
            }
            return store.try_append_json_escaped(raw);
        },
        .array => {
            if (trimmed[0] == '[' and is_valid_json_complete(trimmed)) {
                return store.try_append_slice(trimmed);
            }
            return store.try_append_json_escaped(raw);
        },
        .unknown => {
            // Match qwen4_detector.py: try json.loads(raw), fall back to string
            if (is_valid_json_complete(trimmed)) {
                return store.try_append_slice(trimmed);
            }
            return store.try_append_json_escaped(raw);
        },
        .string => unreachable,
    }
}

fn is_valid_json_integer(s: []const u8) bool {
    if (s.len == 0) return false;
    var p: usize = 0;
    if (s[p] == '-') p += 1;
    if (p >= s.len) return false;
    if (s[p] == '0') {
        return p + 1 == s.len;
    }
    if (s[p] < '1' or s[p] > '9') return false;
    while (p < s.len) : (p += 1) {
        if (s[p] < '0' or s[p] > '9') return false;
    }
    return true;
}

fn is_valid_json_number(s: []const u8) bool {
    var p: usize = 0;
    if (!validate_json_number(s, &p)) return false;
    return p == s.len;
}

fn is_valid_json_complete(s: []const u8) bool {
    var p: usize = 0;
    if (!validate_json_value(s, &p, 0)) return false;
    tokenizer_mod.skip_ws(s, &p);
    return p == s.len;
}

fn validate_json_number(s: []const u8, p: *usize) bool {
    if (p.* >= s.len) return false;
    if (s[p.*] == '-') p.* += 1;
    if (p.* >= s.len) return false;
    if (s[p.*] == '0') {
        p.* += 1;
    } else if (s[p.*] >= '1' and s[p.*] <= '9') {
        while (p.* < s.len and s[p.*] >= '0' and s[p.*] <= '9') p.* += 1;
    } else {
        return false;
    }
    if (p.* < s.len and s[p.*] == '.') {
        p.* += 1;
        if (p.* >= s.len or s[p.*] < '0' or s[p.*] > '9') return false;
        while (p.* < s.len and s[p.*] >= '0' and s[p.*] <= '9') p.* += 1;
    }
    if (p.* < s.len and (s[p.*] == 'e' or s[p.*] == 'E')) {
        p.* += 1;
        if (p.* < s.len and (s[p.*] == '+' or s[p.*] == '-')) p.* += 1;
        if (p.* >= s.len or s[p.*] < '0' or s[p.*] > '9') return false;
        while (p.* < s.len and s[p.*] >= '0' and s[p.*] <= '9') p.* += 1;
    }
    return true;
}

fn validate_json_string(s: []const u8, p: *usize) bool {
    if (p.* >= s.len or s[p.*] != '"') return false;
    p.* += 1;
    while (p.* < s.len) {
        const c = s[p.*];
        p.* += 1;
        if (c == '"') return true;
        if (c < 0x20) return false;
        if (c == '\\') {
            if (p.* >= s.len) return false;
            const e = s[p.*];
            p.* += 1;
            switch (e) {
                '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {},
                'u' => {
                    if (p.* + 4 > s.len) return false;
                    for (s[p.* .. p.* + 4]) |h| {
                        const ok = (h >= '0' and h <= '9') or (h >= 'a' and h <= 'f') or (h >= 'A' and h <= 'F');
                        if (!ok) return false;
                    }
                    p.* += 4;
                },
                else => return false,
            }
        }
    }
    return false;
}

fn validate_json_value(s: []const u8, p: *usize, depth: u32) bool {
    if (depth > 64) return false;
    tokenizer_mod.skip_ws(s, p);
    if (p.* >= s.len) return false;
    switch (s[p.*]) {
        '"' => return validate_json_string(s, p),
        '{' => {
            p.* += 1;
            tokenizer_mod.skip_ws(s, p);
            if (p.* < s.len and s[p.*] == '}') {
                p.* += 1;
                return true;
            }
            while (p.* < s.len) {
                tokenizer_mod.skip_ws(s, p);
                if (!validate_json_string(s, p)) return false;
                tokenizer_mod.skip_ws(s, p);
                if (p.* >= s.len or s[p.*] != ':') return false;
                p.* += 1;
                if (!validate_json_value(s, p, depth + 1)) return false;
                tokenizer_mod.skip_ws(s, p);
                if (p.* >= s.len) return false;
                if (s[p.*] == '}') {
                    p.* += 1;
                    return true;
                }
                if (s[p.*] != ',') return false;
                p.* += 1;
            }
            return false;
        },
        '[' => {
            p.* += 1;
            tokenizer_mod.skip_ws(s, p);
            if (p.* < s.len and s[p.*] == ']') {
                p.* += 1;
                return true;
            }
            while (p.* < s.len) {
                if (!validate_json_value(s, p, depth + 1)) return false;
                tokenizer_mod.skip_ws(s, p);
                if (p.* >= s.len) return false;
                if (s[p.*] == ']') {
                    p.* += 1;
                    return true;
                }
                if (s[p.*] != ',') return false;
                p.* += 1;
            }
            return false;
        },
        't' => {
            if (p.* + 4 <= s.len and std.mem.eql(u8, s[p.* .. p.* + 4], "true")) {
                p.* += 4;
                return true;
            }
            return false;
        },
        'f' => {
            if (p.* + 5 <= s.len and std.mem.eql(u8, s[p.* .. p.* + 5], "false")) {
                p.* += 5;
                return true;
            }
            return false;
        },
        'n' => {
            if (p.* + 4 <= s.len and std.mem.eql(u8, s[p.* .. p.* + 4], "null")) {
                p.* += 4;
                return true;
            }
            return false;
        },
        '-', '0'...'9' => return validate_json_number(s, p),
        else => return false,
    }
}

// ---- OpenAI Request Parsing (`messages` with multipart text+image content + `tool_calls`, and `tools`) ----

/// Collects inline base64 images from OpenAI multipart `content` arrays, probing and planning each one.
pub const ImageCollector = struct {
    max_tokens: u32 = 0,
    bytes_buf: []u8 = &.{},
    refs: []vision_mod.ImageRef = &.{},
    used: usize = 0,
    count: usize = 0,
    total_pixels: u64 = 0,
    err: ?[]const u8 = null,

    pub fn fail(self: *ImageCollector, msg: []const u8) void {
        if (self.err == null) self.err = msg;
    }

    fn extract_raw_field(obj: []const u8, field: []const u8) ?[]const u8 {
        var p: usize = 0;
        tokenizer_mod.skip_ws(obj, &p);
        if (p >= obj.len or obj[p] != '{') return null;
        p += 1;
        var kbuf: [64]u8 = undefined;
        while (p < obj.len) {
            tokenizer_mod.skip_ws(obj, &p);
            if (p >= obj.len or obj[p] == '}') break;
            if (obj[p] == ',') {
                p += 1;
                continue;
            }
            if (obj[p] != '"') break;
            const klen = tokenizer_mod.parse_json_str(obj, &p, &kbuf);
            tokenizer_mod.skip_ws(obj, &p);
            if (p >= obj.len or obj[p] != ':') break;
            p += 1;
            tokenizer_mod.skip_ws(obj, &p);
            if (p >= obj.len) break;
            const vs = p;
            tokenizer_mod.skip_json_val(obj, &p);
            if (std.mem.eql(u8, kbuf[0..klen], field)) return obj[vs..p];
        }
        return null;
    }

    /// Parse an image content part (`image_url` / `input_image` / `image`) and return its image index on success.
    pub fn add(self: *ImageCollector, part_obj: []const u8) ?u32 {
        if (self.err != null) return null;
        if (self.max_tokens == 0) {
            self.fail("This server was started without image support (SQUID_VISION=0 or insufficient scratch)");
            return null;
        }
        var raw = extract_raw_field(part_obj, "image_url");
        if (raw) |obj| {
            if (obj.len > 0 and obj[0] == '{') raw = extract_raw_field(obj, "url");
        }
        if (raw == null) raw = extract_raw_field(part_obj, "image");
        if (raw == null) raw = extract_raw_field(part_obj, "url");
        if (raw == null) raw = extract_raw_field(part_obj, "base64");
        const r = raw orelse {
            self.fail("Image part without an image_url");
            return null;
        };
        if (r.len < 2 or r[0] != '"' or r[r.len - 1] != '"') {
            self.fail("Image part without an image_url string");
            return null;
        }
        const url = r[1 .. r.len - 1];
        var payload: []const u8 = url;
        if (std.mem.startsWith(u8, url, "data:")) {
            const comma = std.mem.indexOfScalar(u8, url, ',') orelse {
                self.fail("Malformed image data URL");
                return null;
            };
            if (std.mem.indexOf(u8, url[0..comma], ";base64") == null) {
                self.fail("Image data URLs must be base64");
                return null;
            }
            payload = url[comma + 1 ..];
        } else if (std.mem.startsWith(u8, url, "http://") or std.mem.startsWith(u8, url, "https://")) {
            self.fail("Images must be sent inline as base64 data URLs (this server does not fetch URLs)");
            return null;
        }
        if (self.count >= self.refs.len) {
            self.fail("Too many images in one request (64 at most)");
            return null;
        }
        const n = vision_mod.base64_decode(payload, self.bytes_buf[self.used..]) orelse {
            self.fail("Image data is not valid base64, or request images exceed 48 MiB");
            return null;
        };
        const bytes = self.bytes_buf[self.used .. self.used + n];
        switch (vision_mod.probe(bytes)) {
            .unsupported => {
                self.fail("Unsupported image format (PNG, JPEG, and WebP are supported)");
                return null;
            },
            .broken => {
                self.fail("Image could not be decoded or exceeds size limits");
                return null;
            },
            .ok => |dims| {
                const px = @as(u64, dims.w) * @as(u64, dims.h);
                if (self.total_pixels + px > vision_mod.request_pixels_max) {
                    self.fail("Total image pixels in one request exceed 64 megapixels");
                    return null;
                }
                self.total_pixels += px;
                const pl = vision_mod.plan(dims.w, dims.h, self.max_tokens);
                const idx: u32 = @intCast(self.count);
                self.refs[self.count] = .{
                    .hash = tiger.hash_bytes_u64(bytes),
                    .bytes = bytes,
                    .w = dims.w,
                    .h = dims.h,
                    .tw = pl.tw,
                    .th = pl.th,
                    .gw = pl.gw,
                    .gh = pl.gh,
                    .mw = pl.mw,
                    .mh = pl.mh,
                    .tokens = pl.tokens,
                };
                self.used += n;
                self.count += 1;
                return idx;
            },
        }
    }
};

pub fn extract_messages(
    messages_json: []const u8,
    out: []tokenizer_mod.Tokenizer.ChatMessage,
    tc_pool: []tokenizer_mod.Tokenizer.ToolCall,
    tc_pool_off: *usize,
    store: []u8,
    store_off: *usize,
) usize {
    var dummy_parts: [1]tokenizer_mod.Tokenizer.ContentPart = undefined;
    var dummy_parts_off: usize = 0;
    return extract_messages_with_images(messages_json, out, tc_pool, tc_pool_off, &dummy_parts, &dummy_parts_off, store, store_off, null);
}

pub fn extract_messages_with_images(
    messages_json: []const u8,
    out: []tokenizer_mod.Tokenizer.ChatMessage,
    tc_pool: []tokenizer_mod.Tokenizer.ToolCall,
    tc_pool_off: *usize,
    parts_pool: []tokenizer_mod.Tokenizer.ContentPart,
    parts_pool_off: *usize,
    store: []u8,
    store_off: *usize,
    imgs: ?*ImageCollector,
) usize {
    var p: usize = 0;
    tokenizer_mod.skip_ws(messages_json, &p);
    if (p >= messages_json.len or messages_json[p] != '[') return 0;
    p += 1;

    var count: usize = 0;
    while (p < messages_json.len and count < out.len) {
        tokenizer_mod.skip_ws(messages_json, &p);
        if (p >= messages_json.len or messages_json[p] == ']') break;
        if (messages_json[p] == ',') {
            p += 1;
            continue;
        }
        if (messages_json[p] != '{') break;
        p += 1;

        var role: []const u8 = "";
        var content: []const u8 = "";
        var parts: []const tokenizer_mod.Tokenizer.ContentPart = &.{};
        var reasoning: []const u8 = "";
        var tool_call_id: []const u8 = "";
        var msg_tcs: []const tokenizer_mod.Tokenizer.ToolCall = &.{};

        var kbuf: [64]u8 = undefined;
        while (p < messages_json.len) {
            tokenizer_mod.skip_ws(messages_json, &p);
            if (p >= messages_json.len) break;
            if (messages_json[p] == '}') {
                p += 1;
                break;
            }
            if (messages_json[p] == ',') {
                p += 1;
                continue;
            }
            if (messages_json[p] != '"') break;
            const klen = tokenizer_mod.parse_json_str(messages_json, &p, &kbuf);
            const k = kbuf[0..klen];
            tokenizer_mod.skip_ws(messages_json, &p);
            if (p >= messages_json.len or messages_json[p] != ':') break;
            p += 1;
            tokenizer_mod.skip_ws(messages_json, &p);
            if (p >= messages_json.len) break;

            if (std.mem.eql(u8, k, "role") and messages_json[p] == '"') {
                const st = store_off.*;
                const n = tokenizer_mod.parse_json_str(messages_json, &p, store[st..]);
                store_off.* += n;
                role = store[st .. st + n];
            } else if (std.mem.eql(u8, k, "content")) {
                const parsed = parse_content_field_with_images(messages_json, &p, parts_pool, parts_pool_off, store, store_off, imgs);
                content = parsed.text;
                parts = parsed.parts;
            } else if (std.mem.eql(u8, k, "reasoning_content") or std.mem.eql(u8, k, "reasoning")) {
                reasoning = parse_content_field(messages_json, &p, store, store_off);
            } else if (std.mem.eql(u8, k, "tool_call_id") and messages_json[p] == '"') {
                const st = store_off.*;
                const n = tokenizer_mod.parse_json_str(messages_json, &p, store[st..]);
                store_off.* += n;
                tool_call_id = store[st .. st + n];
            } else if (std.mem.eql(u8, k, "tool_calls") and messages_json[p] == '[') {
                msg_tcs = parse_in_tool_calls(messages_json, &p, tc_pool, tc_pool_off, store, store_off);
            } else {
                tokenizer_mod.skip_json_val(messages_json, &p);
            }
        }
        if (parts.len > 0 and !std.mem.eql(u8, role, "user") and !std.mem.eql(u8, role, "tool")) {
            if (imgs) |ic| ic.fail("Image content is only supported for user and tool messages");
        }
        if (role.len > 0) {
            out[count] = .{
                .role = role,
                .content = content,
                .parts = parts,
                .reasoning = reasoning,
                .tool_calls = msg_tcs,
                .tool_call_id = tool_call_id,
            };
            count += 1;
        }
    }
    return count;
}

const ParsedContent = struct {
    text: []const u8 = "",
    parts: []const tokenizer_mod.Tokenizer.ContentPart = &.{},
};

fn parse_content_field_with_images(
    s: []const u8,
    p: *usize,
    parts_pool: []tokenizer_mod.Tokenizer.ContentPart,
    parts_pool_off: *usize,
    store: []u8,
    store_off: *usize,
    imgs: ?*ImageCollector,
) ParsedContent {
    if (p.* >= s.len) return .{};
    if (s[p.*] == '"') {
        const st = store_off.*;
        const n = tokenizer_mod.parse_json_str(s, p, store[st..]);
        store_off.* += n;
        return .{ .text = store[st .. st + n] };
    }
    if (s[p.*] == '[') {
        p.* += 1;
        const text_all_start = store_off.*;
        const parts_start = parts_pool_off.*;
        var has_any_image = false;
        var kbuf: [64]u8 = undefined;
        var tbuf: [32]u8 = undefined;
        while (p.* < s.len) {
            tokenizer_mod.skip_ws(s, p);
            if (p.* >= s.len) break;
            if (s[p.*] == ']') {
                p.* += 1;
                break;
            }
            if (s[p.*] == ',') {
                p.* += 1;
                continue;
            }
            if (s[p.*] == '"') {
                const ts = store_off.*;
                const n = tokenizer_mod.parse_json_str(s, p, store[ts..]);
                store_off.* += n;
                if (n > 0 and parts_pool_off.* < parts_pool.len) {
                    parts_pool[parts_pool_off.*] = .{ .is_image = false, .text = store[ts .. ts + n] };
                    parts_pool_off.* += 1;
                }
            } else if (s[p.*] == '{') {
                const obj_start = p.*;
                p.* += 1;
                var part_type_len: usize = 0;
                var has_type = false;
                var text_start: usize = 0;
                var text_len: usize = 0;
                var has_text = false;
                while (p.* < s.len) {
                    tokenizer_mod.skip_ws(s, p);
                    if (p.* >= s.len) break;
                    if (s[p.*] == '}') {
                        p.* += 1;
                        break;
                    }
                    if (s[p.*] == ',') {
                        p.* += 1;
                        continue;
                    }
                    if (s[p.*] != '"') break;
                    const klen = tokenizer_mod.parse_json_str(s, p, &kbuf);
                    const k = kbuf[0..klen];
                    tokenizer_mod.skip_ws(s, p);
                    if (p.* >= s.len or s[p.*] != ':') break;
                    p.* += 1;
                    tokenizer_mod.skip_ws(s, p);
                    if (p.* >= s.len) break;

                    if (std.mem.eql(u8, k, "type") and s[p.*] == '"') {
                        part_type_len = tokenizer_mod.parse_json_str(s, p, &tbuf);
                        has_type = true;
                    } else if (std.mem.eql(u8, k, "text") and s[p.*] == '"') {
                        text_start = store_off.*;
                        text_len = tokenizer_mod.parse_json_str(s, p, store[store_off.*..]);
                        store_off.* += text_len;
                        has_text = true;
                    } else {
                        tokenizer_mod.skip_json_val(s, p);
                    }
                }
                const obj_slice = s[obj_start..p.*];
                const ptype = if (has_type) tbuf[0..part_type_len] else "";
                const is_img_part = has_type and (std.mem.eql(u8, ptype, "image_url") or
                    std.mem.eql(u8, ptype, "input_image") or
                    std.mem.eql(u8, ptype, "image"));
                if (is_img_part) {
                    if (has_text) store_off.* = text_start;
                    if (imgs) |ic| {
                        if (ic.add(obj_slice)) |img_idx| {
                            has_any_image = true;
                            if (parts_pool_off.* < parts_pool.len) {
                                parts_pool[parts_pool_off.*] = .{ .is_image = true, .image_idx = img_idx };
                                parts_pool_off.* += 1;
                            }
                        }
                    }
                } else if (has_text and has_type and !std.mem.eql(u8, ptype, "text")) {
                    // Roll back non-text part if type was explicitly something else
                    store_off.* = text_start;
                } else if (has_text and text_len > 0) {
                    if (parts_pool_off.* < parts_pool.len) {
                        parts_pool[parts_pool_off.*] = .{ .is_image = false, .text = store[text_start .. text_start + text_len] };
                        parts_pool_off.* += 1;
                    }
                }
            } else {
                tokenizer_mod.skip_json_val(s, p);
            }
        }
        if (has_any_image) {
            return .{
                .text = store[text_all_start..store_off.*],
                .parts = parts_pool[parts_start..parts_pool_off.*],
            };
        }
        // No images in this message: rewind parts_pool_off so text-only messages use fast string path
        parts_pool_off.* = parts_start;
        return .{ .text = store[text_all_start..store_off.*] };
    }
    tokenizer_mod.skip_json_val(s, p);
    return .{};
}

/// Extract text from OpenAI `content` / `reasoning_content`: accepts string, array of strings or
/// `{"type":"text","text":"..."}` objects, or `null`.
fn parse_content_field(s: []const u8, p: *usize, store: []u8, store_off: *usize) []const u8 {
    var dummy_parts: [1]tokenizer_mod.Tokenizer.ContentPart = undefined;
    var dummy_off: usize = 0;
    return parse_content_field_with_images(s, p, &dummy_parts, &dummy_off, store, store_off, null).text;
}

fn parse_in_tool_calls(
    s: []const u8,
    p: *usize,
    tc_pool: []tokenizer_mod.Tokenizer.ToolCall,
    tc_pool_off: *usize,
    store: []u8,
    store_off: *usize,
) []const tokenizer_mod.Tokenizer.ToolCall {
    if (p.* >= s.len or s[p.*] != '[') return &.{};
    p.* += 1;
    const pool_start = tc_pool_off.*;
    var kbuf: [64]u8 = undefined;
    while (p.* < s.len) {
        tokenizer_mod.skip_ws(s, p);
        if (p.* >= s.len) break;
        if (s[p.*] == ']') {
            p.* += 1;
            break;
        }
        if (s[p.*] == ',') {
            p.* += 1;
            continue;
        }
        if (s[p.*] != '{') {
            tokenizer_mod.skip_json_val(s, p);
            continue;
        }
        p.* += 1;
        var tc_id: []const u8 = "";
        var fn_name: []const u8 = "";
        var fn_args: []const u8 = "";
        while (p.* < s.len) {
            tokenizer_mod.skip_ws(s, p);
            if (p.* >= s.len) break;
            if (s[p.*] == '}') {
                p.* += 1;
                break;
            }
            if (s[p.*] == ',') {
                p.* += 1;
                continue;
            }
            if (s[p.*] != '"') break;
            const klen = tokenizer_mod.parse_json_str(s, p, &kbuf);
            const k = kbuf[0..klen];
            tokenizer_mod.skip_ws(s, p);
            if (p.* >= s.len or s[p.*] != ':') break;
            p.* += 1;
            tokenizer_mod.skip_ws(s, p);
            if (p.* >= s.len) break;

            if (std.mem.eql(u8, k, "id") and s[p.*] == '"') {
                const st = store_off.*;
                const n = tokenizer_mod.parse_json_str(s, p, store[st..]);
                store_off.* += n;
                tc_id = store[st .. st + n];
            } else if (std.mem.eql(u8, k, "function") and s[p.*] == '{') {
                parse_tool_call_function_obj(s, p, &fn_name, &fn_args, store, store_off);
            } else if (std.mem.eql(u8, k, "name") and s[p.*] == '"' and fn_name.len == 0) {
                const st = store_off.*;
                const n = tokenizer_mod.parse_json_str(s, p, store[st..]);
                store_off.* += n;
                fn_name = store[st .. st + n];
            } else if (std.mem.eql(u8, k, "arguments") and fn_args.len == 0) {
                fn_args = parse_arguments_field(s, p, store, store_off);
            } else {
                tokenizer_mod.skip_json_val(s, p);
            }
        }
        if (fn_name.len > 0 and tc_pool_off.* < tc_pool.len) {
            tc_pool[tc_pool_off.*] = .{
                .id = tc_id,
                .name = fn_name,
                .arguments_json = fn_args,
            };
            tc_pool_off.* += 1;
        }
    }
    return tc_pool[pool_start..tc_pool_off.*];
}

fn parse_tool_call_function_obj(
    s: []const u8,
    p: *usize,
    fn_name: *[]const u8,
    fn_args: *[]const u8,
    store: []u8,
    store_off: *usize,
) void {
    p.* += 1; // skip '{'
    var kbuf: [64]u8 = undefined;
    while (p.* < s.len) {
        tokenizer_mod.skip_ws(s, p);
        if (p.* >= s.len) break;
        if (s[p.*] == '}') {
            p.* += 1;
            break;
        }
        if (s[p.*] == ',') {
            p.* += 1;
            continue;
        }
        if (s[p.*] != '"') break;
        const klen = tokenizer_mod.parse_json_str(s, p, &kbuf);
        const k = kbuf[0..klen];
        tokenizer_mod.skip_ws(s, p);
        if (p.* >= s.len or s[p.*] != ':') break;
        p.* += 1;
        tokenizer_mod.skip_ws(s, p);
        if (p.* >= s.len) break;

        if (std.mem.eql(u8, k, "name") and s[p.*] == '"') {
            const st = store_off.*;
            const n = tokenizer_mod.parse_json_str(s, p, store[st..]);
            store_off.* += n;
            fn_name.* = store[st .. st + n];
        } else if (std.mem.eql(u8, k, "arguments")) {
            fn_args.* = parse_arguments_field(s, p, store, store_off);
        } else {
            tokenizer_mod.skip_json_val(s, p);
        }
    }
}

fn parse_arguments_field(s: []const u8, p: *usize, store: []u8, store_off: *usize) []const u8 {
    if (p.* >= s.len) return "";
    if (s[p.*] == '"') {
        const st = store_off.*;
        const n = tokenizer_mod.parse_json_str(s, p, store[st..]);
        store_off.* += n;
        return store[st .. st + n];
    }
    if (s[p.*] == '{' or s[p.*] == '[') {
        const st = p.*;
        tokenizer_mod.skip_json_val(s, p);
        return s[st..p.*];
    }
    tokenizer_mod.skip_json_val(s, p);
    return "";
}

/// Extract normalized OpenAI tool JSON items (for `<tools>`) and populate parameter JSON-Schema types
/// (for type-safe XML -> JSON decoding in `parse_qwen4_tool_call`).
pub fn extract_tools(
    tools_json: []const u8,
    out_items: [][]const u8,
    store: []u8,
    store_off: *usize,
    schema_table: *ToolSchemaTable,
) usize {
    var p: usize = 0;
    tokenizer_mod.skip_ws(tools_json, &p);
    if (p >= tools_json.len or tools_json[p] != '[') return 0;
    p += 1;

    var count: usize = 0;
    while (p < tools_json.len and count < out_items.len) {
        tokenizer_mod.skip_ws(tools_json, &p);
        if (p >= tools_json.len or tools_json[p] == ']') break;
        if (tools_json[p] == ',') {
            p += 1;
            continue;
        }
        if (tools_json[p] != '{') {
            tokenizer_mod.skip_json_val(tools_json, &p);
            continue;
        }
        const obj_start = p;
        tokenizer_mod.skip_json_val(tools_json, &p);
        const raw_obj = tools_json[obj_start..p];

        // Inspect top-level keys of the tool object
        var has_type_function = false;
        var fn_obj_slice: []const u8 = "";
        {
            var q: usize = 1; // skip '{'
            var kbuf: [64]u8 = undefined;
            var vbuf: [32]u8 = undefined;
            while (q < raw_obj.len) {
                tokenizer_mod.skip_ws(raw_obj, &q);
                if (q >= raw_obj.len or raw_obj[q] == '}') break;
                if (raw_obj[q] == ',') {
                    q += 1;
                    continue;
                }
                if (raw_obj[q] != '"') break;
                const klen = tokenizer_mod.parse_json_str(raw_obj, &q, &kbuf);
                const k = kbuf[0..klen];
                tokenizer_mod.skip_ws(raw_obj, &q);
                if (q >= raw_obj.len or raw_obj[q] != ':') break;
                q += 1;
                tokenizer_mod.skip_ws(raw_obj, &q);
                if (q >= raw_obj.len) break;
                if (std.mem.eql(u8, k, "type") and raw_obj[q] == '"') {
                    const vlen = tokenizer_mod.parse_json_str(raw_obj, &q, &vbuf);
                    if (std.mem.eql(u8, vbuf[0..vlen], "function")) has_type_function = true;
                } else if (std.mem.eql(u8, k, "function") and raw_obj[q] == '{') {
                    const fs = q;
                    tokenizer_mod.skip_json_val(raw_obj, &q);
                    fn_obj_slice = raw_obj[fs..q];
                } else {
                    tokenizer_mod.skip_json_val(raw_obj, &q);
                }
            }
        }

        if (has_type_function and fn_obj_slice.len > 0) {
            out_items[count] = raw_obj;
            extract_fn_param_schemas(fn_obj_slice, store, store_off, schema_table);
            count += 1;
        } else {
            const target_fn = if (fn_obj_slice.len > 0) fn_obj_slice else raw_obj;
            const prefix = "{\"type\":\"function\",\"function\":";
            const need = prefix.len + target_fn.len + 1;
            if (store_off.* + need <= store.len) {
                const st = store_off.*;
                @memcpy(store[st .. st + prefix.len], prefix);
                @memcpy(store[st + prefix.len .. st + prefix.len + target_fn.len], target_fn);
                store[st + prefix.len + target_fn.len] = '}';
                store_off.* += need;
                out_items[count] = store[st .. st + need];
                extract_fn_param_schemas(target_fn, store, store_off, schema_table);
                count += 1;
            }
        }
    }
    return count;
}

fn extract_fn_param_schemas(
    fn_obj: []const u8,
    store: []u8,
    store_off: *usize,
    schema_table: *ToolSchemaTable,
) void {
    var q: usize = 0;
    tokenizer_mod.skip_ws(fn_obj, &q);
    if (q >= fn_obj.len or fn_obj[q] != '{') return;
    q += 1;

    var fn_name: []const u8 = "";
    var params_obj: []const u8 = "";
    var kbuf: [64]u8 = undefined;
    while (q < fn_obj.len) {
        tokenizer_mod.skip_ws(fn_obj, &q);
        if (q >= fn_obj.len or fn_obj[q] == '}') break;
        if (fn_obj[q] == ',') {
            q += 1;
            continue;
        }
        if (fn_obj[q] != '"') break;
        const klen = tokenizer_mod.parse_json_str(fn_obj, &q, &kbuf);
        const k = kbuf[0..klen];
        tokenizer_mod.skip_ws(fn_obj, &q);
        if (q >= fn_obj.len or fn_obj[q] != ':') break;
        q += 1;
        tokenizer_mod.skip_ws(fn_obj, &q);
        if (q >= fn_obj.len) break;

        if (std.mem.eql(u8, k, "name") and fn_obj[q] == '"') {
            const st = store_off.*;
            const n = tokenizer_mod.parse_json_str(fn_obj, &q, store[st..]);
            store_off.* += n;
            fn_name = store[st .. st + n];
        } else if (std.mem.eql(u8, k, "parameters") and fn_obj[q] == '{') {
            const ps = q;
            tokenizer_mod.skip_json_val(fn_obj, &q);
            params_obj = fn_obj[ps..q];
        } else {
            tokenizer_mod.skip_json_val(fn_obj, &q);
        }
    }
    if (fn_name.len == 0 or params_obj.len == 0) return;

    // Find "properties" inside parameters object
    var r: usize = 1;
    var props_obj: []const u8 = "";
    while (r < params_obj.len) {
        tokenizer_mod.skip_ws(params_obj, &r);
        if (r >= params_obj.len or params_obj[r] == '}') break;
        if (params_obj[r] == ',') {
            r += 1;
            continue;
        }
        if (params_obj[r] != '"') break;
        const klen = tokenizer_mod.parse_json_str(params_obj, &r, &kbuf);
        const k = kbuf[0..klen];
        tokenizer_mod.skip_ws(params_obj, &r);
        if (r >= params_obj.len or params_obj[r] != ':') break;
        r += 1;
        tokenizer_mod.skip_ws(params_obj, &r);
        if (r >= params_obj.len) break;

        if (std.mem.eql(u8, k, "properties") and params_obj[r] == '{') {
            const ps = r;
            tokenizer_mod.skip_json_val(params_obj, &r);
            props_obj = params_obj[ps..r];
            break;
        } else {
            tokenizer_mod.skip_json_val(params_obj, &r);
        }
    }
    if (props_obj.len == 0) return;

    // Walk each property in properties
    var s: usize = 1;
    while (s < props_obj.len) {
        tokenizer_mod.skip_ws(props_obj, &s);
        if (s >= props_obj.len or props_obj[s] == '}') break;
        if (props_obj[s] == ',') {
            s += 1;
            continue;
        }
        if (props_obj[s] != '"') break;
        const st = store_off.*;
        const n = tokenizer_mod.parse_json_str(props_obj, &s, store[st..]);
        store_off.* += n;
        const prop_name = store[st .. st + n];

        tokenizer_mod.skip_ws(props_obj, &s);
        if (s >= props_obj.len or props_obj[s] != ':') break;
        s += 1;
        tokenizer_mod.skip_ws(props_obj, &s);
        if (s >= props_obj.len) break;

        const vs = s;
        tokenizer_mod.skip_json_val(props_obj, &s);
        const prop_schema = props_obj[vs..s];
        const kind = infer_schema_kind(prop_schema, 0);
        if (kind != .unknown) {
            schema_table.add(fn_name, prop_name, kind);
        }
    }
}

fn map_type_name(name: []const u8) ParamKind {
    if (std.ascii.eqlIgnoreCase(name, "string")) return .string;
    if (std.ascii.eqlIgnoreCase(name, "integer")) return .integer;
    if (std.ascii.eqlIgnoreCase(name, "number")) return .number;
    if (std.ascii.eqlIgnoreCase(name, "boolean")) return .boolean;
    if (std.ascii.eqlIgnoreCase(name, "object")) return .object;
    if (std.ascii.eqlIgnoreCase(name, "array")) return .array;
    if (std.ascii.eqlIgnoreCase(name, "null")) return .null_type;
    return .unknown;
}

fn infer_schema_kind(schema_obj: []const u8, depth: u32) ParamKind {
    if (depth > 8) return .unknown;
    var p: usize = 0;
    tokenizer_mod.skip_ws(schema_obj, &p);
    if (p >= schema_obj.len or schema_obj[p] != '{') return .unknown;
    p += 1;

    var has_properties = false;
    var has_items = false;
    var union_kind: ParamKind = .unknown;
    var kbuf: [64]u8 = undefined;
    var vbuf: [32]u8 = undefined;

    while (p < schema_obj.len) {
        tokenizer_mod.skip_ws(schema_obj, &p);
        if (p >= schema_obj.len or schema_obj[p] == '}') break;
        if (schema_obj[p] == ',') {
            p += 1;
            continue;
        }
        if (schema_obj[p] != '"') break;
        const klen = tokenizer_mod.parse_json_str(schema_obj, &p, &kbuf);
        const k = kbuf[0..klen];
        tokenizer_mod.skip_ws(schema_obj, &p);
        if (p >= schema_obj.len or schema_obj[p] != ':') break;
        p += 1;
        tokenizer_mod.skip_ws(schema_obj, &p);
        if (p >= schema_obj.len) break;

        if (std.mem.eql(u8, k, "type")) {
            if (schema_obj[p] == '"') {
                const vlen = tokenizer_mod.parse_json_str(schema_obj, &p, &vbuf);
                const direct = map_type_name(vbuf[0..vlen]);
                if (direct != .unknown) return direct;
            } else if (schema_obj[p] == '[') {
                p += 1;
                var picked: ParamKind = .unknown;
                while (p < schema_obj.len) {
                    tokenizer_mod.skip_ws(schema_obj, &p);
                    if (p >= schema_obj.len) break;
                    if (schema_obj[p] == ']') {
                        p += 1;
                        break;
                    }
                    if (schema_obj[p] == ',') {
                        p += 1;
                        continue;
                    }
                    if (schema_obj[p] == '"') {
                        const vlen = tokenizer_mod.parse_json_str(schema_obj, &p, &vbuf);
                        const cand = map_type_name(vbuf[0..vlen]);
                        if (picked == .unknown or (picked == .null_type and cand != .null_type and cand != .unknown)) {
                            picked = cand;
                        }
                    } else {
                        tokenizer_mod.skip_json_val(schema_obj, &p);
                    }
                }
                if (picked != .unknown) return picked;
            } else {
                tokenizer_mod.skip_json_val(schema_obj, &p);
            }
        } else if ((std.mem.eql(u8, k, "anyOf") or std.mem.eql(u8, k, "oneOf")) and schema_obj[p] == '[') {
            p += 1;
            while (p < schema_obj.len) {
                tokenizer_mod.skip_ws(schema_obj, &p);
                if (p >= schema_obj.len) break;
                if (schema_obj[p] == ']') {
                    p += 1;
                    break;
                }
                if (schema_obj[p] == ',') {
                    p += 1;
                    continue;
                }
                const cs = p;
                tokenizer_mod.skip_json_val(schema_obj, &p);
                if (union_kind == .unknown) {
                    const ck = infer_schema_kind(schema_obj[cs..p], depth + 1);
                    if (ck != .unknown and ck != .null_type) union_kind = ck;
                }
            }
        } else if (std.mem.eql(u8, k, "properties")) {
            has_properties = true;
            tokenizer_mod.skip_json_val(schema_obj, &p);
        } else if (std.mem.eql(u8, k, "items")) {
            has_items = true;
            tokenizer_mod.skip_json_val(schema_obj, &p);
        } else {
            tokenizer_mod.skip_json_val(schema_obj, &p);
        }
    }
    if (union_kind != .unknown) return union_kind;
    if (has_properties) return .object;
    if (has_items) return .array;
    return .unknown;
}

// ---- SSE Emission Helpers ----

fn send_sse_role_delta(fd: i32, sse_buf: []u8, req_id: []const u8, created: i64, model: []const u8) bool {
    var bw = tiger.ByteWriter.init(sse_buf);
    const ok = bw.try_append_slice("data: {\"id\":") and
        bw.try_append_json_escaped(req_id) and
        bw.try_append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}) and
        bw.try_append_json_escaped(model) and
        bw.try_append_slice(",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");
    return ok and write_all(fd, bw.slice());
}

fn send_sse_text_delta(
    fd: i32,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    model: []const u8,
    field: []const u8,
    text: []const u8,
) bool {
    var bw = tiger.ByteWriter.init(sse_buf);
    const ok = bw.try_append_slice("data: {\"id\":") and
        bw.try_append_json_escaped(req_id) and
        bw.try_append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}) and
        bw.try_append_json_escaped(model) and
        bw.try_append_slice(",\"choices\":[{\"index\":0,\"delta\":{\"") and
        bw.try_append_slice(field) and
        bw.try_append_slice("\":") and
        bw.try_append_json_escaped(text) and
        bw.try_append_slice("},\"finish_reason\":null}]}\n\n");
    return ok and write_all(fd, bw.slice());
}

fn send_sse_text_chunked(
    fd: i32,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    model: []const u8,
    field: []const u8,
    text: []const u8,
) bool {
    const chunk_max: usize = 8192;
    var off: usize = 0;
    while (off < text.len) {
        const take_max = @min(text.len - off, chunk_max);
        const raw_slice = text[off .. off + take_max];
        const valid_n = if (off + take_max < text.len) valid_utf8_prefix_len(raw_slice) else raw_slice.len;
        const step = if (valid_n > 0) valid_n else raw_slice.len;
        if (!send_sse_text_delta(fd, sse_buf, req_id, created, model, field, text[off .. off + step])) return false;
        off += step;
    }
    return true;
}

fn send_sse_tool_call(
    fd: i32,
    sse_buf: []u8,
    req_id: []const u8,
    created: i64,
    model: []const u8,
    tool_index: usize,
    tc: ParsedToolCall,
) bool {
    const chunk_max: usize = 8192;
    var off: usize = 0;
    var first = true;
    while (first or off < tc.arguments_json.len) {
        const rem = tc.arguments_json.len - off;
        const take_max = @min(rem, chunk_max);
        const raw_slice = tc.arguments_json[off .. off + take_max];
        const valid_n = if (off + take_max < tc.arguments_json.len) valid_utf8_prefix_len(raw_slice) else raw_slice.len;
        const step = if (valid_n > 0) valid_n else raw_slice.len;
        const arg_chunk = tc.arguments_json[off .. off + step];

        var bw = tiger.ByteWriter.init(sse_buf);
        var ok = bw.try_append_slice("data: {\"id\":") and
            bw.try_append_json_escaped(req_id) and
            bw.try_append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created}) and
            bw.try_append_json_escaped(model);
        if (ok) {
            if (first) {
                ok = bw.try_append_fmt(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_", .{tool_index}) and
                    bw.try_append_slice(&tc.id_hex) and
                    bw.try_append_slice("\",\"type\":\"function\",\"function\":{\"name\":") and
                    bw.try_append_json_escaped(tc.name) and
                    bw.try_append_slice(",\"arguments\":") and
                    bw.try_append_json_escaped(arg_chunk) and
                    bw.try_append_slice("}}]},\"finish_reason\":null}]}\n\n");
            } else {
                ok = bw.try_append_fmt(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"function\":{{\"arguments\":", .{tool_index}) and
                    bw.try_append_json_escaped(arg_chunk) and
                    bw.try_append_slice("}}]},\"finish_reason\":null}]}\n\n");
            }
        }
        if (!ok or !write_all(fd, bw.slice())) return false;
        off += step;
        first = false;
    }
    return true;
}

// ---- Low-level Socket, HTTP, UTF-8, PRNG & JSON Primitive Helpers ----

fn valid_utf8_prefix_len(bytes: []const u8) usize {
    var i: usize = 0;
    while (i < bytes.len) {
        const b = bytes[i];
        const seq_len: usize = if (b < 0x80)
            1
        else if (b >= 0xC2 and b <= 0xDF)
            2
        else if (b >= 0xE0 and b <= 0xEF)
            3
        else if (b >= 0xF0 and b <= 0xF4)
            4
        else
            1;
        if (i + seq_len > bytes.len) return i;
        i += seq_len;
    }
    return bytes.len;
}

fn fill_random_hex(state: *u64, out: *[12]u8) void {
    const hex = "0123456789abcdef";
    state.* = tiger.hash_pair_u64(state.* +% 1);
    var v = state.*;
    for (out) |*c| {
        c.* = hex[@as(usize, @intCast(v & 0xf))];
        v >>= 4;
    }
}

fn write_all(fd: i32, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const w = tiger.send(fd, data.ptr + off, data.len - off, tiger.MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 and tiger.get_errno() == tiger.EINTR) continue;
            return false;
        }
        off += @intCast(w);
    }
    return true;
}

fn env_timeout_s(name: [*:0]const u8, default_s: i64) i64 {
    const raw = tiger.getenv(name) orelse return default_s;
    const v = std.fmt.parseInt(i64, std.mem.span(raw), 10) catch return default_s;
    return if (v < 0) 0 else @min(v, 86400);
}

fn send_json(fd: i32, status: u16, body: []const u8) void {
    var hbuf: [256]u8 = undefined;
    const msg = if (status == 200)
        "OK"
    else if (status == 400)
        "Bad Request"
    else if (status == 413)
        "Payload Too Large"
    else if (status == 500)
        "Internal Server Error"
    else
        "Not Found";
    const hdr = std.fmt.bufPrint(&hbuf, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, msg, body.len }) catch return;
    _ = write_all(fd, hdr);
    _ = write_all(fd, body);
}

fn parse_ipv4(host: []const u8) u32 {
    if (std.mem.eql(u8, host, "0.0.0.0")) return 0;
    if (std.mem.eql(u8, host, "localhost")) return @bitCast([4]u8{ 127, 0, 0, 1 });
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

fn has_expect_continue(headers: []const u8) bool {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len > 7 and std.ascii.eqlIgnoreCase(line[0..7], "expect:")) {
            const val = std.mem.trim(u8, line[7..], " \t");
            if (std.ascii.eqlIgnoreCase(val, "100-continue")) return true;
        }
    }
    return false;
}

fn parse_json_bool(s: []const u8, pos: *usize) ?bool {
    if (pos.* + 4 <= s.len and std.mem.eql(u8, s[pos.* .. pos.* + 4], "true")) {
        pos.* += 4;
        return true;
    }
    if (pos.* + 5 <= s.len and std.mem.eql(u8, s[pos.* .. pos.* + 5], "false")) {
        pos.* += 5;
        return false;
    }
    return null;
}

fn parse_json_f32(s: []const u8, pos: *usize) ?f32 {
    const st = pos.*;
    if (!validate_json_number(s, pos)) {
        pos.* = st;
        return null;
    }
    return std.fmt.parseFloat(f32, s[st..pos.*]) catch {
        pos.* = st;
        return null;
    };
}

fn parse_json_i32(s: []const u8, pos: *usize) ?i32 {
    const st = pos.*;
    if (!validate_json_number(s, pos)) {
        pos.* = st;
        return null;
    }
    const tok = s[st..pos.*];
    if (std.mem.indexOfAny(u8, tok, ".eE") == null) {
        return std.fmt.parseInt(i32, tok, 10) catch {
            pos.* = st;
            return null;
        };
    }
    const fv = std.fmt.parseFloat(f64, tok) catch {
        pos.* = st;
        return null;
    };
    if (!std.math.isFinite(fv) or @floor(fv) != fv or
        fv < @as(f64, @floatFromInt(std.math.minInt(i32))) or
        fv > @as(f64, @floatFromInt(std.math.maxInt(i32))))
    {
        pos.* = st;
        return null;
    }
    return @intFromFloat(fv);
}
