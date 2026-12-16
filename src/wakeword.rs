//! Détection du mot d'activation "Jarvis" sur la sortie STT.

pub const WAKE_WORD: &str = "jarvis";

/// Normalise un texte : minuscules, ponctuation supprimée, espaces collapsés.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_space = false;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            out.extend(ch.to_lowercase());
            last_space = false;
        } else if !last_space && !out.is_empty() {
            out.push(' ');
            last_space = true;
        }
    }
    out.trim().to_string()
}

/// Vrai si le mot d'activation apparaît comme mot entier dans la transcription.
pub fn is_wake_word(transcript: &str) -> bool {
    normalize(transcript).split(' ').any(|w| w == WAKE_WORD)
}

/// Retire la première occurrence du mot d'activation du texte *original*
/// (sans toucher au reste, ex. JSON de tool call), puis nettoie les espaces.
pub fn strip_wake_word(transcript: &str) -> String {
    let bytes = transcript.as_bytes();
    let mut i = 0;
    while i + WAKE_WORD.len() <= bytes.len() {
        let boundary_before = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        let end = i + WAKE_WORD.len();
        let boundary_after = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if boundary_before
            && boundary_after
            && transcript[i..end].eq_ignore_ascii_case(WAKE_WORD)
        {
            let mut out = String::with_capacity(transcript.len());
            out.push_str(&transcript[..i]);
            out.push_str(&transcript[end..]);
            return out.trim().to_string();
        }
        i += 1;
    }
    transcript.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_simple_wake_word() {
        assert!(is_wake_word("Jarvis"));
        assert!(is_wake_word("jarvis, allume la cuisine"));
        assert!(is_wake_word("Bonjour JARVIS !"));
    }

    #[test]
    fn rejects_non_wake_words() {
        assert!(!is_wake_word("bonjour"));
        assert!(!is_wake_word("jarxiv")); // mot différent
        assert!(!is_wake_word(""));
    }

    #[test]
    fn normalize_handles_punctuation_and_case() {
        assert_eq!(normalize("  Jarvis,   Allume ! "), "jarvis allume");
    }

    #[test]
    fn strip_removes_first_occurrence() {
        assert_eq!(strip_wake_word("Jarvis allume jarvis"), "allume jarvis");
    }
}
