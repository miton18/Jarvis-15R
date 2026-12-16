//! TTS local. Trait `Speaker` ; implémentation réelle = Piper (feature `tts`,
//! voix fr_FR-tom-medium embarquée), stub par défaut pour les tests host.
//!
//! Le timbre « majordome » s'obtient en baissant le pitch et le débit :
//! réglages dans le JSON de config Piper (length_scale > 1 = plus lent).

/// Un synthétiseur texte -> PCM16 mono 16 kHz (ou sample_rate du modèle).
pub trait Speaker {
    fn sample_rate(&self) -> u32;
    fn speak(&self, text: &str) -> Result<Vec<i16>, String>;
}

/// Stub host (tests).
pub struct StubSpeaker;

impl Speaker for StubSpeaker {
    fn sample_rate(&self) -> u32 {
        16000
    }
    fn speak(&self, text: &str) -> Result<Vec<i16>, String> {
        if text.is_empty() {
            return Err("texte vide".into());
        }
        Ok(vec![0i16; 1600]) // 100 ms de silence
    }
}

/// Piper local (feature `tts`). Voix : fr_FR-tom-medium + config pitchée.
#[cfg(feature = "tts")]
pub struct PiperSpeaker {
    voice: piper_rs::PiperVoice,
    sample_rate: u32,
}

#[cfg(feature = "tts")]
impl PiperSpeaker {
    /// `config_path` = .json Piper (avec length_scale/pitch ajustés),
    /// `model_path` = .onnx de la voix.
    pub fn new(config_path: &str, model_path: &str) -> Result<Self, String> {
        let voice = piper_rs::PiperVoice::new(model_path, config_path).map_err(|e| e.to_string())?;
        let sample_rate = voice.config.sample_rate;
        Ok(PiperSpeaker { voice, sample_rate })
    }
}

#[cfg(feature = "tts")]
impl Speaker for PiperSpeaker {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    fn speak(&self, text: &str) -> Result<Vec<i16>, String> {
        use piper_rs::{AudioSink, SynthesisConfig};
        struct Sink {
            samples: Vec<i16>,
            sample_rate: u32,
        }
        impl AudioSink for Sink {
            fn sample_rate(&self) -> u32 {
                self.sample_rate
            }
            fn append(&mut self, s: f32) {
                self.samples.push((s.clamp(-1.0, 1.0) * 32767.0) as i16);
            }
        }
        let mut sink = Sink {
            samples: Vec::new(),
            sample_rate: self.sample_rate,
        };
        // length_scale > 1 ralentit (registre posé), bruit réduit = voix plus nette.
        let cfg = SynthesisConfig {
            length_scale: Some(1.12),
            noise_scale: Some(0.55),
            noise_w: Some(0.7),
        };
        self.voice
            .synthesize(text, &mut sink, &cfg)
            .map_err(|e| e.to_string())?;
        Ok(sink.samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_speaker() {
        let s = StubSpeaker;
        assert_eq!(s.sample_rate(), 16000);
        assert_eq!(s.speak("bonjour").unwrap().len(), 1600);
        assert!(s.speak("").is_err());
    }
}
