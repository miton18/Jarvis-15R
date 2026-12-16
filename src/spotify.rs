//! Connecteur Spotify : OAuth2 PKCE + Web API (lecture, pause, volume, playlists).
//! HTTP via `ureq` (feature `spotify`). Tokens persistés en JSON (files dir).

use crate::sha256::{base64url, sha256};
use crate::tools::Tool;
use serde_json::{json, Value};

pub const SPOTIFY_SCOPES: &str = "user-modify-playback-control user-read-playback-state user-read-currently-playing playlist-read-private";
const AUTH_URL: &str = "https://accounts.spotify.com/authorize";
const TOKEN_URL: &str = "https://accounts.spotify.com/api/token";
const API: &str = "https://api.spotify.com/v1";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Tokens {
    pub access_token: String,
    pub refresh_token: String,
    pub expires_in: u64,
}

impl Tokens {
    pub fn save(&self, path: &str) -> Result<(), String> {
        std::fs::write(path, serde_json::to_string(self).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    }
    pub fn load(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        serde_json::from_str(&s).map_err(|e| e.to_string())
    }
}

/// Génère (verifier, challenge) PKCE.
pub fn pkce_pair() -> (String, String) {
    let raw: Vec<u8> = (0..32).map(|_| rand_byte()).collect();
    let verifier = base64url(&raw);
    let challenge = base64url(&sha256(verifier.as_bytes()));
    (verifier, challenge)
}

fn rand_byte() -> u8 {
    // xorshift déterministe seedé par l'adresse + temps ; suffisant pour un verifier.
    use std::time::{SystemTime, UNIX_EPOCH};
    static mut S: u64 = 0x9e3779b97f4a7c15;
    unsafe {
        S ^= (SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64).rotate_left(17);
        S ^= (S << 13); S ^= (S >> 7); S ^= (S << 17);
        (S >> 32) as u8
    }
}

/// Construit l'URL d'autorisation (à ouvrir dans le navigateur de l'app).
pub fn auth_url(client_id: &str, redirect_uri: &str, challenge: &str, state: &str) -> String {
    format!(
        "{AUTH_URL}?response_type=code&client_id={client_id}&scope={}&redirect_uri={}&code_challenge_method=S256&code_challenge={challenge}&state={state}",
        urlencode(SPOTIFY_SCOPES),
        urlencode(redirect_uri),
    )
}

/// Échange le code d'autorisation contre les tokens (PKCE).
#[cfg(feature = "spotify")]
pub fn exchange_code(code: &str, verifier: &str, client_id: &str, redirect_uri: &str) -> Result<Tokens, String> {
    let body = format!(
        "grant_type=authorization_code&code={}&redirect_uri={}&client_id={}&code_verifier={}",
        urlencode(code),
        urlencode(redirect_uri),
        urlencode(client_id),
        urlencode(verifier)
    );
    let resp = ureq::post(TOKEN_URL)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .send(body.as_bytes())
        .map_err(|e| e.to_string())?;
    let v: Value = resp.into_json().map_err(|e| e.to_string())?;
    Ok(Tokens {
        access_token: v["access_token"].as_str().ok_or("pas d'access_token")?.to_string(),
        refresh_token: v["refresh_token"].as_str().ok_or("pas de refresh_token")?.to_string(),
        expires_in: v["expires_in"].as_u64().unwrap_or(3600),
    })
}

/// Rafraîchit les tokens.
#[cfg(feature = "spotify")]
pub fn refresh(tokens: &Tokens, client_id: &str) -> Result<Tokens, String> {
    let body = format!(
        "grant_type=refresh_token&refresh_token={}&client_id={}",
        urlencode(&tokens.refresh_token),
        urlencode(client_id)
    );
    let resp = ureq::post(TOKEN_URL)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .send(body.as_bytes())
        .map_err(|e| e.to_string())?;
    let v: Value = resp.into_json().map_err(|e| e.to_string())?;
    Ok(Tokens {
        access_token: v["access_token"].as_str().ok_or("pas d'access_token")?.to_string(),
        refresh_token: tokens.refresh_token.clone(),
        expires_in: v["expires_in"].as_u64().unwrap_or(3600),
    })
}

/// Appel API Spotify authentifié.
#[cfg(feature = "spotify")]
fn api(token: &str, method: &str, path: &str, body: Option<Value>) -> Result<Value, String> {
    let url = format!("{API}{path}");
    let req = match method {
        "GET" => ureq::get(&url),
        "POST" => ureq::post(&url),
        "PUT" => ureq::put(&url),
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

/// Exécute une commande lecteur Spotify.
#[cfg(feature = "spotify")]
pub fn player_command(token: &str, action: &str, args: &Value) -> Result<String, String> {
    match action {
        "play" => {
            let body = match args.get("uri") {
                Some(u) => json!({"uris": [u]}),
                None => json!({}),
            };
            api(token, "PUT", "/me/player/play", Some(body))?;
            Ok("lecture".into())
        }
        "pause" => { api(token, "PUT", "/me/player/pause", None)?; Ok("pause".into()) }
        "next" => { api(token, "POST", "/me/player/next", None)?; Ok("piste suivante".into()) }
        "previous" => { api(token, "POST", "/me/player/previous", None)?; Ok("piste précédente".into()) }
        "volume" => {
            let v = args["percent"].as_u64().unwrap_or(50);
            api(token, "PUT", &format!("/me/player/volume?volume_percent={v}"), None)?;
            Ok(format!("volume {v}%"))
        }
        "playlists" => {
            let v = api(token, "GET", "/me/playlists?limit=20", None)?;
            let names: Vec<String> = v["items"].as_array().map(|a| {
                a.iter().filter_map(|p| p["name"].as_str().map(String::from)).collect()
            }).unwrap_or_default();
            Ok(names.join(", "))
        }
        "current" => {
            let v = api(token, "GET", "/me/player/currently-playing", None)?;
            let name = v["item"]["name"].as_str().unwrap_or("?");
            let artist = v["item"]["artists"][0]["name"].as_str().unwrap_or("?");
            Ok(format!("{name} — {artist}"))
        }
        other => Err(format!("action spotify inconnue: {other}")),
    }
}

fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Tool exposé au modèle.
pub struct SpotifyTool {
    pub tokens_path: String,
    pub client_id: String,
}

impl Tool for SpotifyTool {
    fn name(&self) -> &str {
        "spotify"
    }
    fn description(&self) -> &str {
        "Contrôle Spotify : play, pause, next, previous, volume {percent}, playlists, current. Args JSON: {\"action\": ..., ...}"
    }
    fn execute(&self, args: &Value) -> Result<String, String> {
        let action = args["action"].as_str().ok_or("action manquante")?;
        #[cfg(feature = "spotify")]
        {
            let tokens = Tokens::load(&self.tokens_path)?;
            return player_command(&tokens.access_token, action, args);
        }
        #[cfg(not(feature = "spotify"))]
        {
            let _ = (action, args);
            Err("feature spotify non compilée".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkce_pair_shape() {
        let (v, c) = pkce_pair();
        assert_eq!(v.len(), 43); // 32 octets en base64url
        assert_eq!(c.len(), 43);
        assert_ne!(v, c);
    }

    #[test]
    fn urlencode_works() {
        assert_eq!(urlencode("a b&c=d"), "a%20b%26c%3Dd");
        assert_eq!(urlencode("abc-_.~"), "abc-_.~");
    }

    #[test]
    fn auth_url_contains_params() {
        let u = auth_url("cid", "http://127.0.0.1:8888/cb", "chal", "st");
        assert!(u.contains("client_id=cid"));
        assert!(u.contains("code_challenge=chal"));
        assert!(u.contains("code_challenge_method=S256"));
        assert!(u.contains("redirect_uri=http%3A%2F%2F127.0.0.1%3A8888%2Fcb"));
    }

    #[test]
    fn tokens_roundtrip() {
        let t = Tokens {
            access_token: "a".into(),
            refresh_token: "r".into(),
            expires_in: 3600,
        };
        let p = std::env::temp_dir().join("jarvis_spotify_tokens_test.json");
        t.save(p.to_str().unwrap()).unwrap();
        let t2 = Tokens::load(p.to_str().unwrap()).unwrap();
        assert_eq!(t2.access_token, "a");
        std::fs::remove_file(&p).ok();
    }
}
