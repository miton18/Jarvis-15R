//! Hook plateforme : contrôle média local (Android MediaSession) exposé au moteur.

/// Exécute une commande média locale (play/pause/next/previous/volume/current).
#[cfg(target_os = "android")]
pub fn media_command(action: &str) -> Result<String, String> {
    crate::jni::call_media_command(action)
}

/// Stub host (tests).
#[cfg(not(target_os = "android"))]
pub fn media_command(action: &str) -> Result<String, String> {
    Ok(format!("[stub media_local] {action}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_media_command() {
        assert!(media_command("play").unwrap().contains("play"));
    }
}
