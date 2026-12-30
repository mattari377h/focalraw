//! Pure-Rust stdio Model Context Protocol (MCP) server for FocalRAW (`focalraw --mcp`).
//!
//! Connects strictly to the local loopback `127.0.0.1` `agent_bridge.json` endpoint
//! written by a running FocalRAW GUI instance (`0600` bearer token, zero external network).

use serde_json::{json, Value};
use std::fs;
use std::io::{self, BufRead, Write};
use std::time::Duration;

const PROTOCOL_VERSION: &str = "2024-11-05";

struct BridgeConn {
    port: u16,
    token: String,
}

fn read_bridge_conn() -> Result<BridgeConn, String> {
    let p = miru_core::style_ai::user_data_dir().join("agent_bridge.json");
    let raw = fs::read_to_string(&p).map_err(|_| {
        format!(
            "FocalRAW GUI is not running (bridge file not found at {}). Launch FocalRAW first.",
            p.display()
        )
    })?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| format!("invalid bridge json: {e}"))?;
    let host = v.get("host").and_then(|x| x.as_str()).unwrap_or("");
    if host != "127.0.0.1" {
        return Err(format!("refusing non-loopback bridge host: {host}"));
    }
    let port = v
        .get("port")
        .and_then(|x| x.as_u64())
        .filter(|&n| n > 0 && n <= 65535)
        .ok_or("invalid bridge port")? as u16;
    let token = v
        .get("token")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .ok_or("missing bridge token")?
        .to_string();
    Ok(BridgeConn { port, token })
}

fn call_bridge(path: &str, payload: &Value) -> Result<Value, String> {
    let conn = read_bridge_conn()?;
    let url = format!("http://127.0.0.1:{}{path}", conn.port);
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(60)))
        .build()
        .new_agent();
    let body_str = serde_json::to_string(payload).map_err(|e| format!("json: {e}"))?;
    let mut resp = agent
        .post(&url)
        .header("Authorization", &format!("Bearer {}", conn.token))
        .header("Content-Type", "application/json")
        .send(body_str.as_bytes())
        .map_err(|e| format!("bridge HTTP error: {e}"))?;
    let txt = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("bridge read: {e}"))?;
    serde_json::from_str(&txt).map_err(|e| format!("bridge response json: {e}"))
}

fn tool_defs() -> Value {
    json!([
        {"name": "focalraw_state", "description": "Get live FocalRAW state, active layer adjustments, dimensions, and language.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "focalraw_open", "description": "Open an image file or directory in FocalRAW.", "inputSchema": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}},
        {"name": "focalraw_set_adjustments", "description": "Adjust active layer sliders live on canvas.", "inputSchema": {"type": "object", "properties": {
            "exposure": {"type": "number", "minimum": -3.0, "maximum": 3.0},
            "brightness": {"type": "number", "minimum": 0.0, "maximum": 2.0},
            "contrast": {"type": "number", "minimum": 0.0, "maximum": 2.0},
            "saturation": {"type": "number", "minimum": 0.0, "maximum": 2.0},
            "shadows": {"type": "integer", "minimum": -100, "maximum": 100},
            "highlights": {"type": "integer", "minimum": -100, "maximum": 100},
            "temperature": {"type": "integer", "minimum": -100, "maximum": 100},
            "tint": {"type": "integer", "minimum": -100, "maximum": 100},
            "sharpness": {"type": "number", "minimum": 0.0, "maximum": 3.0},
            "blur": {"type": "number", "minimum": 0.0, "maximum": 15.0},
            "vignette": {"type": "integer", "minimum": -100, "maximum": 100},
            "grayscale": {"type": "boolean"}
        }}},
        {"name": "focalraw_reset", "description": "Reset active layer adjustments to neutral.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "focalraw_auto_levels", "description": "Apply histogram-based auto levels.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "focalraw_auto_edit", "description": "Apply locally learned personal style (style_ai v3).", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "focalraw_cutout", "description": "Run local subject cutout (auto/birefnet/isnet/v4/fast_kmeans).", "inputSchema": {"type": "object", "properties": {"engine": {"type": "string"}}}},
        {"name": "focalraw_select_text", "description": "Select region by text prompt using local CLIPSeg model.", "inputSchema": {"type": "object", "required": ["prompt"], "properties": {"prompt": {"type": "string"}}}},
        {"name": "focalraw_export", "description": "Export image (JPEG, PNG 8/16-bit, TIFF 8/16-bit, WebP).", "inputSchema": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}, "quality": {"type": "integer", "minimum": 50, "maximum": 100}, "bit_depth": {"type": "integer", "enum": [8, 16]}}}},
        {"name": "focalraw_export_xmp", "description": "Export Adobe XMP/Camera Raw sidecar (.xmp) for Lightroom/darktable.", "inputSchema": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}},
        {"name": "focalraw_import_xmp", "description": "Import Adobe XMP/Camera Raw sidecar (.xmp) onto active layer.", "inputSchema": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}},
        {"name": "focalraw_save_project", "description": "Save full lossless project (.focalraw) with all layers, masks, curves, and adjustments.", "inputSchema": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}},
        {"name": "focalraw_load_project", "description": "Open a saved .focalraw project file.", "inputSchema": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}},
        {"name": "focalraw_undo", "description": "Undo last edit.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "focalraw_redo", "description": "Redo last undone edit.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "focalraw_model_status", "description": "List optional ONNX models, install status, and commercial license flags.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "focalraw_screenshot", "description": "Capture current FocalRAW UI screenshot to PNG path.", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}}
    ])
}

fn dispatch_tool(name: &str, args: &Value) -> Result<Value, String> {
    let mut payload = match args.as_object() {
        Some(m) => Value::Object(m.clone()),
        None => json!({}),
    };
    let action = match name {
        "focalraw_state" => "state",
        "focalraw_open" => "open",
        "focalraw_set_adjustments" => "set_adjustments",
        "focalraw_reset" => "reset",
        "focalraw_auto_levels" => "auto_levels",
        "focalraw_auto_edit" => "auto_edit",
        "focalraw_cutout" => "auto_cutout",
        "focalraw_select_text" => "select_text",
        "focalraw_export" => "export",
        "focalraw_export_xmp" => "export_xmp",
        "focalraw_import_xmp" => "import_xmp",
        "focalraw_save_project" => "save_project",
        "focalraw_load_project" => "load_project",
        "focalraw_undo" => "undo",
        "focalraw_redo" => "redo",
        "focalraw_model_status" => "model_status",
        "focalraw_screenshot" => "screenshot",
        other => return Err(format!("unknown tool: {other}")),
    };
    payload["action"] = json!(action);
    call_bridge("/cmd", &payload)
}

fn handle_jsonrpc(req: &Value) -> Option<Value> {
    // Notifications carry no id and expect no reply.
    let id = req.get("id").cloned()?;
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = req.get("params").unwrap_or(&Value::Null);

    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": "focalraw-mcp",
                "version": env!("CARGO_PKG_VERSION")
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_defs() })),
        "tools/call" => {
            let name = params.get("name").and_then(|x| x.as_str()).unwrap_or("");
            let args = params.get("arguments").unwrap_or(&Value::Null);
            match dispatch_tool(name, args) {
                Ok(val) => Ok(json!({
                    "content": [{ "type": "text", "text": serde_json::to_string_pretty(&val).unwrap_or_default() }],
                    "isError": false
                })),
                Err(msg) => Ok(json!({
                    "content": [{ "type": "text", "text": msg }],
                    "isError": true
                })),
            }
        }
        other => Err((-32601, format!("method not found: {other}"))),
    };

    Some(match result {
        Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
        Err((code, msg)) => {
            json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } })
        }
    })
}

pub fn run_stdio() -> i32 {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":format!("parse error: {e}")}});
                let _ = writeln!(out, "{err}");
                let _ = out.flush();
                continue;
            }
        };
        if let Some(resp) = handle_jsonrpc(&req) {
            if let Ok(s) = serde_json::to_string(&resp) {
                let _ = writeln!(out, "{s}");
                let _ = out.flush();
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_initialize_and_tools_list_are_valid() {
        let init =
            handle_jsonrpc(&json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}))
                .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "focalraw-mcp");
        assert_eq!(init["result"]["protocolVersion"], PROTOCOL_VERSION);

        let list =
            handle_jsonrpc(&json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}))
                .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert!(tools.iter().any(|t| t["name"] == "focalraw_export_xmp"));
        assert!(tools
            .iter()
            .any(|t| t["name"] == "focalraw_set_adjustments"));
        assert!(tools.iter().any(|t| t["name"] == "focalraw_model_status"));

        assert!(
            handle_jsonrpc(&json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
                .is_none()
        );
    }
}
