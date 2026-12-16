//! Registre d'outils (skills) exposés au modèle + parsing des appels d'outils.

use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

/// Extrait les appels d'outils d'une réponse du modèle.
/// Format attendu : bloc ```json contenant {"tool_calls": [{"name": ..., "arguments": {...}}]}
/// ou JSON brut équivalent.
pub fn parse_tool_calls(text: &str) -> Result<Vec<ToolCall>, String> {
    let json_str = extract_json(text).ok_or("aucun bloc JSON trouvé")?;
    let v: Value = serde_json::from_str(json_str).map_err(|e| format!("JSON invalide: {e}"))?;
    let calls = v
        .get("tool_calls")
        .and_then(|c| c.as_array())
        .ok_or("champ tool_calls absent")?;
    let mut out = Vec::new();
    for c in calls {
        let name = c
            .get("name")
            .and_then(|n| n.as_str())
            .ok_or("tool sans name")?
            .to_string();
        let arguments = c.get("arguments").cloned().unwrap_or(Value::Null);
        out.push(ToolCall { name, arguments });
    }
    Ok(out)
}

fn extract_json(text: &str) -> Option<&str> {
    if let Some(start) = text.find("```json") {
        let rest = &text[start + 7..];
        let end = rest.find("```")?;
        return Some(rest[..end].trim());
    }
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    Some(&text[start..=end])
}

/// Un outil appelable par le modèle.
pub trait Tool: Send {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    /// Exécute l'outil. Les vrais connecteurs (HA, Taohoma...) arrivent ici.
    fn execute(&self, arguments: &Value) -> Result<String, String>;
}

/// Outil stub : le connecteur réel (HTTP/WS vers le service) sera branché ici.
struct StubTool {
    name: &'static str,
    desc: &'static str,
}

impl Tool for StubTool {
    fn name(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        self.desc
    }
    fn execute(&self, args: &Value) -> Result<String, String> {
        Ok(format!("[stub {}] args={}", self.name, args))
    }
}

/// Contrôle média local (hors-ligne, sans compte) : play/pause/next/volume/current.
struct MediaLocalTool;

impl Tool for MediaLocalTool {
    fn name(&self) -> &str {
        "media_local"
    }
    fn description(&self) -> &str {
        "Contrôle la lecture locale (Spotify ou autre) SANS compte : play, pause, next, previous, volume, current"
    }
    fn execute(&self, args: &Value) -> Result<String, String> {
        let action = args["action"].as_str().unwrap_or("current");
        crate::platform::media_command(action)
    }
}

/// Registre des outils disponibles.
pub fn registry() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(MediaLocalTool),
        Box::new(crate::homeassistant::HaTool::new(
            &std::env::var("HA_BASE_URL").unwrap_or_else(|_| "http://homeassistant.local:8123".into()),
            "ha_token.txt",
        )),
        Box::new(crate::taohoma::TaohomaTool {
            client_id: std::env::var("SOMFY_CLIENT_ID").unwrap_or_default(),
            client_secret: std::env::var("SOMFY_CLIENT_SECRET").unwrap_or_default(),
            tokens_path: "somfy_tokens.json".into(),
        }),
        Box::new(crate::aldes::AldesTool {
            email: std::env::var("ALDES_EMAIL").unwrap_or_default(),
            password: std::env::var("ALDES_PASSWORD").unwrap_or_default(),
            tokens_path: "aldes_tokens.json".into(),
        }),
        Box::new(StubTool {
            name: "spotify",
            desc: "Contrôle Spotify (lecture, playlists, volume)",
        }),
    ]
}

/// Schéma JSON des outils, à passer au modèle pour le function calling.
pub fn tools_schema() -> Value {
    let tools: Vec<Value> = registry()
        .iter()
        .map(|t| {
            serde_json::json!({
                "type": "function",
                "function": { "name": t.name(), "description": t.description() }
            })
        })
        .collect();
    serde_json::json!({ "tools": tools })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fenced_tool_call() {
        let text = r#"Voici: ```json
        {"tool_calls": [{"name": "home_assistant", "arguments": {"service": "light.turn_on"}}]}
        ```"#;
        let calls = parse_tool_calls(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "home_assistant");
        assert_eq!(calls[0].arguments["service"], "light.turn_on");
    }

    #[test]
    fn parses_raw_json() {
        let calls = parse_tool_calls(r#"{"tool_calls": []}"#).unwrap();
        assert!(calls.is_empty());
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse_tool_calls("pas de json ici").is_err());
        assert!(parse_tool_calls("{invalid").is_err());
    }

    #[test]
    fn registry_has_all_skills() {
        let reg = registry();
        let names: Vec<&str> = reg.iter().map(|t| t.name()).collect();
        assert_eq!(names, ["media_local", "home_assistant", "tahoma", "aldes", "spotify"]);
    }

    #[test]
    fn schema_is_valid_json_with_tools() {
        let s = tools_schema();
        assert_eq!(s["tools"].as_array().unwrap().len(), 5);
    }
}
