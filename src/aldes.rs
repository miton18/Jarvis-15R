//! Connecteur Aldes Connect (VMC / PAC Aldes) : login email/password -> token -> devices.
//! API cloud Aldes. HTTP via ureq (feature `aldes`).

use crate::tools::Tool;
use serde_json::{json, Value};

const API: &str = "https://api.aldesconnect.com/api"; // base publique Aldes Connect

pub struct AldesTool {
    pub email: String,
    pub password: String,
    pub tokens_path: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AldesTokens {
    pub access_token: String,
}

impl AldesTokens {
    pub fn load(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        serde_json::from_str(&s).map_err(|e| e.to_string())
    }
    pub fn save(&self, path: &str) -> Result<(), String> {
        std::fs::write(path, serde_json::to_string(self).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    }
}

#[cfg(feature = "aldes")]
pub fn login(email: &str, password: &str) -> Result<AldesTokens, String> {
    let resp = ureq::post(&format!("{API}/login"))
        .send_json(json!({"email": email, "password": password}))
        .map_err(|e| e.to_string())?;
    let v: Value = resp.into_json().map_err(|e| e.to_string())?;
    let tok = v["access_token"].as_str().or(v["token"].as_str()).ok_or("pas de token")?;
    Ok(AldesTokens { access_token: tok.into() })
}

#[cfg(feature = "aldes")]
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

impl Tool for AldesTool {
    fn name(&self) -> &str {
        "aldes"
    }
    fn description(&self) -> &str {
        "Aldes Connect (VMC/PAC) : list (devices), command {device_id, command}, state {device_id}"
    }
    fn execute(&self, args: &Value) -> Result<String, String> {
        #[cfg(feature = "aldes")]
        {
            let tokens = AldesTokens::load(&self.tokens_path)
                .or_else(|_| login(&self.email, &self.password).and_then(|t| t.save(&self.tokens_path).map(|_| t)))?;
            match args["action"].as_str().unwrap_or("") {
                "list" => {
                    let v = api(&tokens.access_token, "GET", "/devices", None)?;
                    Ok(v.to_string())
                }
                "command" => {
                    let id = args["device_id"].as_str().ok_or("device_id manquant")?;
                    let cmd = args["command"].clone();
                    api(&tokens.access_token, "POST", &format!("/devices/{id}/command"), Some(cmd))?;
                    Ok("commande envoyée".into())
                }
                "state" => {
                    let id = args["device_id"].as_str().ok_or("device_id manquant")?;
                    let v = api(&tokens.access_token, "GET", &format!("/devices/{id}"), None)?;
                    Ok(v.to_string())
                }
                other => Err(format!("action aldes inconnue: {other}")),
            }
        }
        #[cfg(not(feature = "aldes"))]
        {
            let _ = args;
            Err("feature aldes non compilée".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_roundtrip() {
        let t = AldesTokens { access_token: "x".into() };
        let p = std::env::temp_dir().join("jarvis_aldes_test.json");
        t.save(p.to_str().unwrap()).unwrap();
        assert_eq!(AldesTokens::load(p.to_str().unwrap()).unwrap().access_token, "x");
        std::fs::remove_file(&p).ok();
    }
}
