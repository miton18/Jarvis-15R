//! STT local. Trait `Transcriber` ; implémentation réelle = whisper.cpp
//! (feature `stt`, modèle ggml embarqué), stub par défaut pour les tests host.

/// Un transcripteur audio -> texte.
pub trait Transcriber {
    /// Transcrit un buffer PCM16 mono 16 kHz.
    fn transcribe(&self, pcm: &[i16]) -> Result<String, String>;
}

/// Stub host (tests) : renvoie une transcription factice.
pub struct StubTranscriber;

impl Transcriber for StubTranscriber {
    fn transcribe(&self, pcm: &[i16]) -> Result<String, String> {
        if pcm.is_empty() {
            return Err("buffer vide".into());
        }
        Ok("[stub stt]".into())
    }
}

/// Whisper local (feature `stt`) : ggml model (tiny/base) embarqué en assets.
#[cfg(feature = "stt")]
pub struct WhisperTranscriber {
    ctx: whisper_rs::WhisperContext,
}

#[cfg(feature = "stt")]
impl WhisperTranscriber {
    pub fn new(model_path: &str) -> Result<Self, String> {
        let ctx = whisper_rs::WhisperContext::new_with_params(
            model_path,
            whisper_rs::WhisperContextParameters::default(),
        )
        .map_err(|e| e.to_string())?;
        Ok(WhisperTranscriber { ctx })
    }
}

#[cfg(feature = "stt")]
impl Transcriber for WhisperTranscriber {
    fn transcribe(&self, pcm: &[i16]) -> Result<String, String> {
        let samples: Vec<f32> = pcm.iter().map(|&s| s as f32 / 32768.0).collect();
        let mut params = whisper_rs::FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some("fr"));
        params.set_translate(false);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        self.ctx.full(params, &samples).map_err(|e| e.to_string())?;
        let n = self.ctx.full_n_segments().map_err(|e| e.to_string())?;
        let mut text = String::new();
        for i in 0..n {
            if let Ok(seg) = self.ctx.full_get_segment_text(i) {
                text.push_str(&seg);
            }
        }
        Ok(text.trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_transcriber() {
        let t = StubTranscriber;
        assert_eq!(t.transcribe(&[0i16; 1600]).unwrap(), "[stub stt]");
        assert!(t.transcribe(&[]).is_err());
    }
}
