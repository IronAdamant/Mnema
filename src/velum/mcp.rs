//! Pure-std Model Context Protocol (MCP) JSON-RPC 2.0 server types and handler trait.
//!
//! Enforces bounded line sizes, read-only tool filtering and invocation denial,
//! automatic `<stored-data>` fencing, and panic isolation via `catch_unwind`.

use super::json::JsonValue;
pub use super::mcp_dispatch::{handle_jsonrpc_line, serve_io, serve_stdio};

/// Supported MCP protocol versions, ordered newest-first.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// Hard per-line byte ceiling for JSON-RPC 2.0 messages (4 MiB).
pub const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum prefix bytes retained when draining an oversized JSON-RPC 2.0 line
/// so a primitive top-level `"id"` can still be echoed in the `-32600` error (8 KiB).
pub const OVERSIZED_ID_PREFIX_BYTES: usize = 8 * 1024;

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

/// Domain handler trait implemented by MCP servers.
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

fn skip_json_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn scan_json_string(bytes: &[u8], pos: &mut usize) -> bool {
    if bytes.get(*pos) != Some(&b'"') {
        return false;
    }
    *pos += 1;
    while *pos < bytes.len() {
        match bytes[*pos] {
            b'\\' => {
                *pos += 2;
                if *pos > bytes.len() {
                    *pos = bytes.len();
                    return false;
                }
            }
            b'"' => {
                *pos += 1;
                return true;
            }
            _ => *pos += 1,
        }
    }
    false
}

fn skip_json_value(bytes: &[u8], pos: &mut usize) -> bool {
    match bytes.get(*pos) {
        None => false,
        Some(b'"') => scan_json_string(bytes, pos),
        Some(b'{' | b'[') => {
            let mut depth = 1usize;
            *pos += 1;
            while *pos < bytes.len() && depth > 0 {
                match bytes[*pos] {
                    b'"' => {
                        if !scan_json_string(bytes, pos) {
                            return false;
                        }
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        *pos += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        *pos += 1;
                    }
                    _ => *pos += 1,
                }
            }
            depth == 0
        }
        Some(_) => {
            while *pos < bytes.len()
                && !matches!(
                    bytes[*pos],
                    b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']'
                )
            {
                *pos += 1;
            }
            *pos < bytes.len()
        }
    }
}

/// Extracts a primitive top-level `"id"` (string or finite JSON number; never object,
/// array, boolean, or truncated literal) from the retained prefix of an oversized
/// JSON-RPC 2.0 request line.
///
/// Uses an iterative O(n) single-pass scanner over at most [`OVERSIZED_ID_PREFIX_BYTES`]
/// bytes so deeply nested or truncated frames can never stack-overflow or misattribute
/// nested `"id"` fields.
pub fn extract_oversized_id(prefix: &[u8]) -> Option<JsonValue> {
    let bounded = &prefix[..prefix.len().min(OVERSIZED_ID_PREFIX_BYTES)];
    let text = match std::str::from_utf8(bounded) {
        Ok(s) => s,
        Err(e) => std::str::from_utf8(&bounded[..e.valid_up_to()]).ok()?,
    };
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    skip_json_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;

    let mut found: Option<JsonValue> = None;
    loop {
        skip_json_ws(bytes, &mut pos);
        match bytes.get(pos) {
            None | Some(b'}') => break,
            Some(b'"') => {}
            Some(_) => break,
        }
        let key_start = pos;
        if !scan_json_string(bytes, &mut pos) {
            break;
        }
        let Ok(JsonValue::Str(key)) = JsonValue::parse(&text[key_start..pos]) else {
            break;
        };
        skip_json_ws(bytes, &mut pos);
        if bytes.get(pos) != Some(&b':') {
            break;
        }
        pos += 1;
        skip_json_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            break;
        }

        if key == "id" {
            match bytes[pos] {
                b'"' => {
                    let v_start = pos;
                    if !scan_json_string(bytes, &mut pos) {
                        found = None;
                        break;
                    }
                    match JsonValue::parse(&text[v_start..pos]) {
                        Ok(v @ JsonValue::Str(_)) => found = Some(v),
                        _ => {
                            found = None;
                            break;
                        }
                    }
                }
                b'-' | b'0'..=b'9' => {
                    let v_start = pos;
                    while pos < bytes.len()
                        && matches!(bytes[pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                    {
                        pos += 1;
                    }
                    // Require a valid JSON delimiter after the number so a literal
                    // truncated at the 8 KiB boundary is never misparsed.
                    if !matches!(
                        bytes.get(pos),
                        Some(b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}')
                    ) {
                        found = None;
                        break;
                    }
                    match JsonValue::parse(&text[v_start..pos]) {
                        Ok(v @ (JsonValue::Int(_) | JsonValue::Float(_))) => found = Some(v),
                        _ => {
                            found = None;
                            break;
                        }
                    }
                }
                _ => {
                    found = None;
                    if !skip_json_value(bytes, &mut pos) {
                        break;
                    }
                }
            }
        } else if !skip_json_value(bytes, &mut pos) {
            break;
        }

        skip_json_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(b',') => pos += 1,
            _ => break,
        }
    }
    found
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
