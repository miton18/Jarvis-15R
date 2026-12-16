//! Connecteur Home Assistant : REST API (call_service, states).
//! Token long-lived dans un fichier (ha_token.txt). HTTP via ureq (feature `ha`).

use crate::tools::Tool;
use serde_json::{json, Value};

pub struct HaTool {
    pub base_url: String, // ex: http://homeassistant.local:8123
    pub token_path: String,
}

impl HaTool {
    pub fn new(base_url: &str, token_path: &str) -> Self {
        HaTool {
            base_url: base_url.trim_end_matches('/').to_string(),
            token_path: token_path.to_string(),
        }
    }

    fn token(&self) -> Result<String, String> {
        std::fs::read_to_string(&self.token_path)
            .map(|s| s.trim().to_string())
            .map_err(|e| format!("token HA illisible ({}): {e}", self.token_path))
    }

    fn service_url(&self, domain: &str, service: &str) -> String {
        format!("{}/api/services/{domain}/{service}", self.base_url)
    }
}

/// Appel API HA authentifié (feature `ha`).
#[cfg(feature = "ha")]
fn ha_api(token: &str, base: &str, method: &str, path: &str, body: Option<Value>) -> Result<Value, String> {
    let url = format!("{}{path}", base.trim_end_matches('/'));
    let req = match method {
        "GET" => ureq::get(&url),
        "POST" => ureq::post(&url),
        _ => return Err(format!("méthode {method} non supportée")),
    };
    let req = req.header("Authorization", &format!("Bearer {token}"));
    let resp = match body {
        Some(b) => req.send_json(b),
        None => req.send_empty(),
    }
    .map_err(|e| e.to_string())?;
    if resp.status() == 204 {
        return Ok(Value::Null);
    }
    resp.into_json().map_err(|e| e.to_string())
}

impl Tool for HaTool {
    fn name(&self) -> &str {
        "home_assistant"
    }
    fn description(&self) -> &str {
        "Home Assistant : call_service {domain, service, service_data}, state {entity_id}, states (liste)"
    }
    fn execute(&self, args: &Value) -> Result<String, String> {
        let action = args["action"].as_str().unwrap_or("");
        #[cfg(feature = "ha")]
        {
            let token = self.token()?;
            match action {
                "call_service" => {
                    let domain = args["domain"].as_str().ok_or("domain manquant")?;
                    let service = args["service"].as_str().ok_or("service manquant")?;
                    let data = args.get("service_data").cloned().unwrap_or(json!({}));
                    ha_api(&token, &self.base_url, "POST", &format!("/api/services/{domain}/{service}"), Some(data))?;
                    return Ok(format!("{domain}.{service} exécuté"));
                }
                "state" => {
                    let entity = args["entity_id"].as_str().ok_or("entity_id manquant")?;
                    let v = ha_api(&token, &self.base_url, "GET", &format!("/api/states/{entity}"), None)?;
                    let state = v["state"].as_str().unwrap_or("?");
                    let attrs = v["attributes"].to_string();
                    return Ok(format!("{entity} = {state} {attrs}"));
                }
                "states" => {
                    let v = ha_api(&token, &self.base_url, "GET", "/api/states", None)?;
                    let list: Vec<String> = v.as_array().map(|a| {
                        a.iter()
                            .filter_map(|e| {
                                let id = e["entity_id"].as_str()?;
                                let st = e["state"].as_str()?;
                                Some(format!("{id}={st}"))
                            })
                            .collect()
                    }).unwrap_or_default();
                    return Ok(list.join(", "));
                }
                other => return Err(format!("action HA inconnue: {other}")),
            }
        }
        #[cfg(not(feature = "ha"))]
        {
            let _ = (action, args);
            Err("feature ha non compilée".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_url_built() {
        let t = HaTool::new("http://ha.local:8123/", "/tmp/tok");
        assert_eq!(t.service_url("light", "turn_on"), "http://ha.local:8123/api/services/light/turn_on");
    }

    #[test]
    fn tool_metadata() {
        let t = HaTool::new("http://ha.local:8123", "/tmp/tok");
        assert_eq!(t.name(), "home_assistant");
        assert!(t.description().contains("call_service"));
    }

    #[test]
    fn execute_without_feature_errors_cleanly() {
        #[cfg(not(feature = "ha"))]
        {
            let t = HaTool::new("http://ha.local:8123", "/tmp/tok");
            let r = t.execute(&json!({"action": "states"}));
            assert!(r.is_err());
        }
    }
}
