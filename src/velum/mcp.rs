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
