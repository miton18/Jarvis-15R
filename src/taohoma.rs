//! Connecteur Somfy Taohoma : OAuth2 (portail développeur Somfy) + API gateway.
//! Actions : list (devices), execute (commande), state. HTTP via ureq (feature `tahoma`).

use crate::tools::Tool;
use serde_json::{json, Value};

const AUTH: &str = "https://accounts.somfy.com/oauth/oauth/v2/token";
const API: &str = "https://ha101-1.overkiz.com/enduser-mobile-web/enduserAPI";

pub struct TaohomaTool {
    pub client_id: String,
    pub client_secret: String,
    pub tokens_path: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SomfyTokens {
    pub access_token: String,
    pub refresh_token: String,
}

impl SomfyTokens {
    pub fn load(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        serde_json::from_str(&s).map_err(|e| e.to_string())
    }
    pub fn save(&self, path: &str) -> Result<(), String> {
        std::fs::write(path, serde_json::to_string(self).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    }
}

#[cfg(feature = "tahoma")]
fn api(token: &str, method: &str, path: &str, body: Option<Value>) -> Result<Value, String> {
    let url = format!("{API}{path}");
    let req = match method {
        "GET" => ureq::get(&url),
        "POST" => ureq::post(&url),
        _ => return Err("méthode non supportée".into()),
    };
    let req = req.header("Authorization", &format!("Bearer {token}"));
    let resp = match body {
        Some(b) => req.send_json(b),
        None => req.send_empty(),
    }
    .map_err(|e| e.to_string())?;
    resp.into_json().map_err(|e| e.to_string())
}

/// Auth client_credentials (compte développeur Somfy requis).
#[cfg(feature = "tahoma")]
pub fn login(client_id: &str, client_secret: &str) -> Result<SomfyTokens, String> {
    let body = format!(
        "grant_type=client_credentials&client_id={client_id}&client_secret={client_secret}"
    );
    let resp = ureq::post(AUTH)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .send(body.as_bytes())
        .map_err(|e| e.to_string())?;
    let v: Value = resp.into_json().map_err(|e| e.to_string())?;
    Ok(SomfyTokens {
        access_token: v["access_token"].as_str().ok_or("pas d'access_token")?.into(),
        refresh_token: v["refresh_token"].as_str().unwrap_or("").into(),
    })
}

impl Tool for TaohomaTool {
    fn name(&self) -> &str {
        "tahoma"
    }
    fn description(&self) -> &str {
        "Somfy Taohoma : list (devices), execute {device_url, commands:[{name,parameters}]}, state {device_url}"
    }
    fn execute(&self, args: &Value) -> Result<String, String> {
        #[cfg(feature = "tahoma")]
        {
            let tokens = SomfyTokens::load(&self.tokens_path)?;
            match args["action"].as_str().unwrap_or("") {
                "list" => {
                    let v = api(&tokens.access_token, "GET", "/setup/devices", None)?;
                    let names: Vec<String> = v.as_array().map(|a| {
                        a.iter()
                            .filter_map(|d| {
                                let label = d["label"].as_str()?;
                                let url = d["url"].as_str()?;
                                Some(format!("{label} ({url})"))
                            })
                            .collect()
                    }).unwrap_or_default();
                    Ok(names.join(", "))
                }
                "execute" => {
                    let device = args["device_url"].as_str().ok_or("device_url manquant")?;
                    let commands = args["commands"].clone();
                    api(&tokens.access_token, "POST", "/exec/apply", Some(json!({
                        "label": "Jarvis",
                        "actions": [{"deviceURL": device, "commands": commands}]
                    })))?;
                    Ok("commande envoyée".into())
                }
                "state" => {
                    let device = args["device_url"].as_str().ok_or("device_url manquant")?;
                    let v = api(&tokens.access_token, "GET", &format!("/setup/devices/{}", urlencode_path(device)), None)?;
                    Ok(v["states"].to_string())
                }
                other => Err(format!("action taohoma inconnue: {other}")),
            }
        }
        #[cfg(not(feature = "tahoma"))]
        {
            let _ = args;
            Err("feature tahoma non compilée".into())
        }
    }
}

fn urlencode_path(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_encoding() {
        assert_eq!(urlencode_path("https://ha101-1.overkiz.com/x/y"), "https%3A%2F%2Fha101-1.overkiz.com%2Fx%2Fy");
    }

    #[test]
    fn tokens_roundtrip() {
        let t = SomfyTokens { access_token: "a".into(), refresh_token: "r".into() };
        let p = std::env::temp_dir().join("jarvis_tahoma_test.json");
        t.save(p.to_str().unwrap()).unwrap();
        assert_eq!(SomfyTokens::load(p.to_str().unwrap()).unwrap().access_token, "a");
        std::fs::remove_file(&p).ok();
    }
}
