//! Pure-std Model Context Protocol (MCP) JSON-RPC 2.0 server engine over stdio.
//!
//! Enforces bounded line sizes, ReadOnly tool filtering and invocation denial,
//! automatic `<stored-data>` fencing, and panic isolation via `catch_unwind`.

use std::io::{self, BufRead, BufReader, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};

use super::fence::fence_stored_data;
use super::json::JsonValue;

/// Supported MCP protocol versions, ordered newest-first.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// Hard per-line byte ceiling for JSON-RPC 2.0 messages (4 MiB).
pub const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Access policy for an MCP session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    ReadWrite,
    ReadOnly,
}

/// Structured error categories mapped to JSON-RPC error codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorClass {
    InvalidParams,
    NotFound,
    Conflict,
    PolicyDenied,
    Internal,
}

impl ErrorClass {
    /// Returns the JSON-RPC 2.0 numeric error code for this error class.
    pub fn code(self) -> i64 {
        match self {
            ErrorClass::InvalidParams => -32602,
            ErrorClass::NotFound => -32004,
            ErrorClass::Conflict => -32009,
            ErrorClass::PolicyDenied => -32003,
            ErrorClass::Internal => -32603,
        }
    }

    /// Returns a stable machine-readable slug for this error class.
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorClass::InvalidParams => "invalid_params",
            ErrorClass::NotFound => "not_found",
            ErrorClass::Conflict => "conflict",
            ErrorClass::PolicyDenied => "policy_denied",
            ErrorClass::Internal => "internal",
        }
    }
}

/// MCP tool behavior annotations.
#[derive(Debug, Clone)]
pub struct ToolAnnotations {
    pub title: String,
    pub read_only_hint: bool,
    pub destructive_hint: bool,
    pub idempotent_hint: bool,
    pub open_world_hint: bool,
}

/// Specification of a single MCP tool.
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: JsonValue,
    pub annotations: ToolAnnotations,
}

/// Specification of an MCP resource.
#[derive(Debug, Clone)]
pub struct ResourceSpec {
    pub uri: String,
    pub name: String,
    pub description: String,
    pub mime_type: String,
}

/// Specification of an MCP prompt template.
#[derive(Debug, Clone)]
pub struct PromptSpec {
    pub name: String,
    pub description: String,
    /// `(name, description, required)` tuples.
    pub arguments: Vec<(String, String, bool)>,
}

/// Metadata advertised in the MCP `initialize` response.
#[derive(Debug, Clone)]
pub struct McpServerInfo {
    pub name: String,
    pub version: String,
    pub instructions: String,
}

/// Result returned by [`McpHandler::call_tool`].
#[derive(Debug, Clone)]
pub struct ToolResult {
    pub text: String,
    pub is_error: bool,
    pub fence_stored_data: bool,
}

impl ToolResult {
    /// Successful unfenced tool output.
    pub fn ok(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: false,
            fence_stored_data: false,
        }
    }

    /// Successful tool output that will be wrapped in `<stored-data>` tags.
    pub fn ok_fenced(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: false,
            fence_stored_data: true,
        }
    }

    /// Structured tool-level error output.
    pub fn err(class: ErrorClass, msg: impl Into<String>) -> Self {
        Self {
            text: format!("[{}] {}", class.as_str(), msg.into()),
            is_error: true,
            fence_stored_data: false,
        }
    }
}

/// Domain handler trait implemented by MCP servers (e.g. Mnema, Atlas).
pub trait McpHandler {
    fn server_info(&self) -> McpServerInfo;
    fn tools(&self) -> Vec<ToolSpec>;
    fn call_tool(&self, name: &str, args: &JsonValue) -> ToolResult;

    fn resources(&self) -> Vec<ResourceSpec> {
        Vec::new()
    }

    fn read_resource(&self, _uri: &str) -> Result<String, (ErrorClass, String)> {
        Err((ErrorClass::NotFound, "not found".to_string()))
    }

    fn prompts(&self) -> Vec<PromptSpec> {
        Vec::new()
    }

    fn get_prompt(&self, _name: &str, _args: &JsonValue) -> Result<String, (ErrorClass, String)> {
        Err((ErrorClass::NotFound, "not found".to_string()))
    }
}

fn jsonrpc_result(id: JsonValue, result: JsonValue) -> String {
    JsonValue::object(vec![
        ("jsonrpc", JsonValue::Str("2.0".to_string())),
        ("id", id),
        ("result", result),
    ])
    .to_json_string()
}

fn jsonrpc_error(id: JsonValue, code: i64, message: &str) -> String {
    JsonValue::object(vec![
        ("jsonrpc", JsonValue::Str("2.0".to_string())),
        ("id", id),
        (
            "error",
            JsonValue::object(vec![
                ("code", JsonValue::Int(code)),
                ("message", JsonValue::Str(message.to_string())),
            ]),
        ),
    ])
    .to_json_string()
}

/// Processes a single JSON-RPC 2.0 line and returns an optional serialized JSON response.
///
/// Returns `None` for empty lines and JSON-RPC notifications (such as
/// `notifications/initialized`). Panics inside `handler` are caught and converted
/// into JSON-RPC `-32603` internal errors.
pub fn handle_jsonrpc_line(handler: &dyn McpHandler, access: Access, line: &str) -> Option<String> {
    if line.len() > MAX_LINE_BYTES {
        return Some(jsonrpc_error(
            JsonValue::Null,
            -32600,
            "request exceeds maximum line size",
        ));
    }

    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    let parsed = match JsonValue::parse(trimmed) {
        Ok(v) => v,
        Err(e) => {
            return Some(jsonrpc_error(
                JsonValue::Null,
                -32700,
                &format!("Parse error: {e}"),
            ));
        }
    };

    if parsed.as_object().is_none() {
        return Some(jsonrpc_error(
            JsonValue::Null,
            -32600,
            "Invalid Request: expected JSON object",
        ));
    }

    let id_opt = parsed.get("id").cloned();
    if let Some(ref id_val) = id_opt {
        let valid_id = matches!(
            id_val,
            JsonValue::Null | JsonValue::Int(_) | JsonValue::Float(_) | JsonValue::Str(_)
        );
        if !valid_id {
            return Some(jsonrpc_error(
                JsonValue::Null,
                -32600,
                "Invalid Request: id must be string, number, or null",
            ));
        }
    }

    let resp_id = id_opt.clone().unwrap_or(JsonValue::Null);

    match parsed.get("jsonrpc").and_then(JsonValue::as_str) {
        Some("2.0") => {}
        _ => {
            return Some(jsonrpc_error(
                resp_id,
                -32600,
                "Invalid Request: jsonrpc must be \"2.0\"",
            ));
        }
    }

    let method = match parsed.get("method").and_then(JsonValue::as_str) {
        Some(m) if !m.is_empty() => m,
        _ => {
            return Some(jsonrpc_error(
                resp_id,
                -32600,
                "Invalid Request: missing method",
            ));
        }
    };

    // Notifications produce no response per JSON-RPC 2.0 and MCP specs.
    if method == "notifications/initialized"
        || method.starts_with("notifications/")
        || id_opt.is_none()
    {
        return None;
    }

    let params = parsed
        .get("params")
        .cloned()
        .unwrap_or_else(|| JsonValue::Object(Vec::new()));

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        dispatch_method(handler, access, method, &params)
    }));

    match outcome {
        Ok(Ok(result)) => Some(jsonrpc_result(resp_id, result)),
        Ok(Err((code, msg))) => Some(jsonrpc_error(resp_id, code, &msg)),
        Err(_) => Some(jsonrpc_error(
            resp_id,
            ErrorClass::Internal.code(),
            "internal server error: handler panicked",
        )),
    }
}

fn dispatch_method(
    handler: &dyn McpHandler,
    access: Access,
    method: &str,
    params: &JsonValue,
) -> Result<JsonValue, (i64, String)> {
    match method {
        "initialize" => Ok(handle_initialize(handler, params)),
        "ping" => Ok(JsonValue::Object(Vec::new())),
        "tools/list" => Ok(handle_tools_list(handler, access)),
        "tools/call" => handle_tools_call(handler, access, params),
        "resources/list" => Ok(handle_resources_list(handler)),
        "resources/read" => handle_resources_read(handler, params),
        "prompts/list" => Ok(handle_prompts_list(handler)),
        "prompts/get" => handle_prompts_get(handler, params),
        _ => Err((-32601, format!("Method not found: {method}"))),
    }
}

fn handle_initialize(handler: &dyn McpHandler, params: &JsonValue) -> JsonValue {
    let requested = params.get("protocolVersion").and_then(JsonValue::as_str);
    let negotiated = match requested {
        Some(v) if SUPPORTED_PROTOCOL_VERSIONS.contains(&v) => v,
        _ => SUPPORTED_PROTOCOL_VERSIONS[0],
    };

    let info = handler.server_info();
    let capabilities = JsonValue::object(vec![
        ("tools", JsonValue::Object(Vec::new())),
        ("resources", JsonValue::Object(Vec::new())),
        ("prompts", JsonValue::Object(Vec::new())),
    ]);
    let server_info = JsonValue::object(vec![
        ("name", JsonValue::Str(info.name)),
        ("version", JsonValue::Str(info.version)),
    ]);

    let mut entries = vec![
        ("protocolVersion", JsonValue::Str(negotiated.to_string())),
        ("capabilities", capabilities),
        ("serverInfo", server_info),
    ];
    if !info.instructions.is_empty() {
        entries.push(("instructions", JsonValue::Str(info.instructions)));
    }
    JsonValue::object(entries)
}

fn handle_tools_list(handler: &dyn McpHandler, access: Access) -> JsonValue {
    let tools: Vec<JsonValue> = handler
        .tools()
        .into_iter()
        .filter(|spec| access == Access::ReadWrite || spec.annotations.read_only_hint)
        .map(|spec| {
            let ann = JsonValue::object(vec![
                ("title", JsonValue::Str(spec.annotations.title)),
                (
                    "readOnlyHint",
                    JsonValue::Bool(spec.annotations.read_only_hint),
                ),
                (
                    "destructiveHint",
                    JsonValue::Bool(spec.annotations.destructive_hint),
                ),
                (
                    "idempotentHint",
                    JsonValue::Bool(spec.annotations.idempotent_hint),
                ),
                (
                    "openWorldHint",
                    JsonValue::Bool(spec.annotations.open_world_hint),
                ),
            ]);
            JsonValue::object(vec![
                ("name", JsonValue::Str(spec.name)),
                ("description", JsonValue::Str(spec.description)),
                ("inputSchema", spec.input_schema),
                ("annotations", ann),
            ])
        })
        .collect();

    JsonValue::object(vec![("tools", JsonValue::Array(tools))])
}

fn handle_tools_call(
    handler: &dyn McpHandler,
    access: Access,
    params: &JsonValue,
) -> Result<JsonValue, (i64, String)> {
    let name = params
        .get("name")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                ErrorClass::InvalidParams.code(),
                "missing or invalid tool name".to_string(),
            )
        })?;

    let args = match params.get("arguments") {
        None | Some(JsonValue::Null) => JsonValue::Object(Vec::new()),
        Some(v) if v.as_object().is_some() => v.clone(),
        Some(_) => {
            return Err((
                ErrorClass::InvalidParams.code(),
                "tool arguments must be a JSON object".to_string(),
            ));
        }
    };

    let spec = handler
        .tools()
        .into_iter()
        .find(|t| t.name == name)
        .ok_or_else(|| (ErrorClass::NotFound.code(), format!("unknown tool: {name}")))?;

    if access == Access::ReadOnly && !spec.annotations.read_only_hint {
        return Err((
            ErrorClass::PolicyDenied.code(),
            format!("tool '{name}' is not permitted in read-only mode"),
        ));
    }

    let result = handler.call_tool(name, &args);
    let text = if result.fence_stored_data {
        fence_stored_data(&result.text)
    } else {
        result.text
    };

    let content = JsonValue::Array(vec![JsonValue::object(vec![
        ("type", JsonValue::Str("text".to_string())),
        ("text", JsonValue::Str(text)),
    ])]);

    Ok(JsonValue::object(vec![
        ("content", content),
        ("isError", JsonValue::Bool(result.is_error)),
    ]))
}

fn handle_resources_list(handler: &dyn McpHandler) -> JsonValue {
    let items: Vec<JsonValue> = handler
        .resources()
        .into_iter()
        .map(|r| {
            JsonValue::object(vec![
                ("uri", JsonValue::Str(r.uri)),
                ("name", JsonValue::Str(r.name)),
                ("description", JsonValue::Str(r.description)),
                ("mimeType", JsonValue::Str(r.mime_type)),
            ])
        })
        .collect();
    JsonValue::object(vec![("resources", JsonValue::Array(items))])
}

fn handle_resources_read(
    handler: &dyn McpHandler,
    params: &JsonValue,
) -> Result<JsonValue, (i64, String)> {
    let uri = params
        .get("uri")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                ErrorClass::InvalidParams.code(),
                "missing resource uri".to_string(),
            )
        })?;

    let mime_type = handler
        .resources()
        .into_iter()
        .find(|r| r.uri == uri)
        .map(|r| r.mime_type)
        .unwrap_or_else(|| "text/plain".to_string());

    let text = handler
        .read_resource(uri)
        .map_err(|(class, msg)| (class.code(), msg))?;

    let contents = JsonValue::Array(vec![JsonValue::object(vec![
        ("uri", JsonValue::Str(uri.to_string())),
        ("mimeType", JsonValue::Str(mime_type)),
        ("text", JsonValue::Str(text)),
    ])]);

    Ok(JsonValue::object(vec![("contents", contents)]))
}

fn handle_prompts_list(handler: &dyn McpHandler) -> JsonValue {
    let items: Vec<JsonValue> = handler
        .prompts()
        .into_iter()
        .map(|p| {
            let args: Vec<JsonValue> = p
                .arguments
                .into_iter()
                .map(|(name, desc, req)| {
                    JsonValue::object(vec![
                        ("name", JsonValue::Str(name)),
                        ("description", JsonValue::Str(desc)),
                        ("required", JsonValue::Bool(req)),
                    ])
                })
                .collect();
            JsonValue::object(vec![
                ("name", JsonValue::Str(p.name)),
                ("description", JsonValue::Str(p.description)),
                ("arguments", JsonValue::Array(args)),
            ])
        })
        .collect();
    JsonValue::object(vec![("prompts", JsonValue::Array(items))])
}

fn handle_prompts_get(
    handler: &dyn McpHandler,
    params: &JsonValue,
) -> Result<JsonValue, (i64, String)> {
    let name = params
        .get("name")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            (
                ErrorClass::InvalidParams.code(),
                "missing prompt name".to_string(),
            )
        })?;

    let args = match params.get("arguments") {
        None | Some(JsonValue::Null) => JsonValue::Object(Vec::new()),
        Some(v) if v.as_object().is_some() => v.clone(),
        Some(_) => {
            return Err((
                ErrorClass::InvalidParams.code(),
                "prompt arguments must be a JSON object".to_string(),
            ));
        }
    };

    let description = handler
        .prompts()
        .into_iter()
        .find(|p| p.name == name)
        .map(|p| p.description)
        .unwrap_or_default();

    let text = handler
        .get_prompt(name, &args)
        .map_err(|(class, msg)| (class.code(), msg))?;

    let messages = JsonValue::Array(vec![JsonValue::object(vec![
        ("role", JsonValue::Str("user".to_string())),
        (
            "content",
            JsonValue::object(vec![
                ("type", JsonValue::Str("text".to_string())),
                ("text", JsonValue::Str(text)),
            ]),
        ),
    ])]);

    Ok(JsonValue::object(vec![
        ("description", JsonValue::Str(description)),
        ("messages", messages),
    ]))
}

enum BoundedLine {
    Eof,
    Line(String),
    TooLong,
    InvalidUtf8,
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<BoundedLine> {
    let mut buf = Vec::new();
    let mut overflowed = false;

    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if buf.is_empty() && !overflowed {
                return Ok(BoundedLine::Eof);
            }
            break;
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            if !overflowed {
                if buf.len() + nl_pos > max_bytes {
                    overflowed = true;
                } else {
                    buf.extend_from_slice(&available[..nl_pos]);
                }
            }
            reader.consume(nl_pos + 1);
            break;
        } else {
            let take = available.len();
            if !overflowed {
                if buf.len() + take > max_bytes {
                    overflowed = true;
                    buf.clear();
                } else {
                    buf.extend_from_slice(available);
                }
            }
            reader.consume(take);
        }
    }

    if overflowed {
        return Ok(BoundedLine::TooLong);
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    match String::from_utf8(buf) {
        Ok(s) => Ok(BoundedLine::Line(s)),
        Err(_) => Ok(BoundedLine::InvalidUtf8),
    }
}

/// Serves an MCP JSON-RPC 2.0 session over arbitrary buffered I/O streams with
/// bounded line reading, rejecting lines exceeding [`MAX_LINE_BYTES`] and non-UTF-8 frames.
pub fn serve_io<R: BufRead, W: Write>(
    handler: &dyn McpHandler,
    access: Access,
    reader: &mut R,
    writer: &mut W,
) -> io::Result<()> {
    loop {
        match read_bounded_line(reader, MAX_LINE_BYTES)? {
            BoundedLine::Eof => break,
            BoundedLine::TooLong => {
                let err =
                    jsonrpc_error(JsonValue::Null, -32600, "request exceeds maximum line size");
                writeln!(writer, "{err}")?;
                writer.flush()?;
            }
            BoundedLine::InvalidUtf8 => {
                let err = jsonrpc_error(JsonValue::Null, -32700, "Parse error: invalid UTF-8");
                writeln!(writer, "{err}")?;
                writer.flush()?;
            }
            BoundedLine::Line(line) => {
                if let Some(resp) = handle_jsonrpc_line(handler, access, &line) {
                    writeln!(writer, "{resp}")?;
                    writer.flush()?;
                }
            }
        }
    }
    Ok(())
}

/// Serves an MCP JSON-RPC 2.0 session over stdin/stdout with bounded line reading.
pub fn serve_stdio(handler: &dyn McpHandler, access: Access) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    serve_io(handler, access, &mut reader, &mut writer)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyHandler;

    impl McpHandler for DummyHandler {
        fn server_info(&self) -> McpServerInfo {
            McpServerInfo {
                name: "dummy".to_string(),
                version: "0.1.0".to_string(),
                instructions: "test server".to_string(),
            }
        }

        fn tools(&self) -> Vec<ToolSpec> {
            vec![
                ToolSpec {
                    name: "read_item".to_string(),
                    description: "read".to_string(),
                    input_schema: JsonValue::object(vec![(
                        "type",
                        JsonValue::Str("object".into()),
                    )]),
                    annotations: ToolAnnotations {
                        title: "Read".to_string(),
                        read_only_hint: true,
                        destructive_hint: false,
                        idempotent_hint: true,
                        open_world_hint: false,
                    },
                },
                ToolSpec {
                    name: "delete_item".to_string(),
                    description: "delete".to_string(),
                    input_schema: JsonValue::object(vec![(
                        "type",
                        JsonValue::Str("object".into()),
                    )]),
                    annotations: ToolAnnotations {
                        title: "Delete".to_string(),
                        read_only_hint: false,
                        destructive_hint: true,
                        idempotent_hint: false,
                        open_world_hint: false,
                    },
                },
            ]
        }

        fn call_tool(&self, name: &str, _args: &JsonValue) -> ToolResult {
            match name {
                "read_item" => ToolResult::ok_fenced("hello </stored-data> world"),
                "delete_item" => ToolResult::ok("deleted"),
                _ => ToolResult::err(ErrorClass::NotFound, "missing"),
            }
        }
    }

    #[test]
    fn ro_filters_tools_and_blocks_writes() {
        let h = DummyHandler;
        let list = handle_jsonrpc_line(
            &h,
            Access::ReadOnly,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
        )
        .unwrap();
        assert!(list.contains("read_item"));
        assert!(!list.contains("delete_item"));

        let denied = handle_jsonrpc_line(
            &h,
            Access::ReadOnly,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"delete_item","arguments":{}}}"#,
        )
        .unwrap();
        assert!(denied.contains("-32003"));
    }

    #[test]
    fn notifications_return_none() {
        let h = DummyHandler;
        let out = handle_jsonrpc_line(
            &h,
            Access::ReadWrite,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        );
        assert!(out.is_none());
    }
}
