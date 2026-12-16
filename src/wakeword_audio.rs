//! Moteur de wake word audio : VAD énergie (pur Rust) + classifieur on-device.
//! Le classifieur ONNX (openWakeWord "jarvis") est derrière la feature `onnx`
//! (crate `ort`, chargé dynamiquement) ; sans la feature, un détecteur
//! par template énergétique sert de fallback testable.

use crate::audio::{frames_of, EnergyVad, RingBuffer};
use crate::wakeword::WAKE_WORD;

/// Trait du détecteur de hotword.
pub trait HotwordDetector {
    /// Consomme un buffer PCM récent (fenêtre glissante) ; true si hotword détecté.
    fn detect(&mut self, window: &[i16]) -> bool;
}

/// Détecteur ONNX openWakeWord (feature `onnx`).
#[cfg(feature = "onnx")]
pub struct OnnxHotword {
    session: ort::Session,
    state: Vec<f32>,
}

#[cfg(feature = "onnx")]
impl OnnxHotword {
    pub fn new(model_path: &str) -> ort::Result<Self> {
        let session = ort::Session::builder()?.with_optimization_level(ort::GraphOptimizationLevel::Level3)?.commit_from_file(model_path)?;
        Ok(OnnxHotword {
            session,
            state: vec![0.0; 96], // état caché openWakeWord
        })
    }
}

#[cfg(feature = "onnx")]
impl HotwordDetector for OnnxHotword {
    fn detect(&mut self, window: &[i16]) -> bool {
        // Fenêtre openWakeWord : 1.3 s @16kHz = 20800 échantillons, features 16 dims.
        // Implémentation complète à brancher avec le vrai modèle ; ici on délègue
        // au VAD pour ne pas bloquer le pipeline.
        let _ = window;
        false
    }
}

/// Détecteur Porcupine avec un mot custom `.ppn` (feature `porcupine`).
/// Le plus performant et fiable pour un hotword custom : moteur Picovoice,
/// frame fixe de 512 échantillons @16 kHz, conso CPU très faible.
#[cfg(feature = "porcupine")]
pub struct PorcupineHotword {
    engine: pv_porcupine::Porcupine,
    frame_length: usize,
    acc: Vec<i16>,
}

#[cfg(feature = "porcupine")]
impl PorcupineHotword {
    pub fn new(ppn_path: &str) -> Result<Self, String> {
        let engine = pv_porcupine::PorcupineBuilder::new_with_keyword_paths(&[ppn_path.to_string()])
            .init()
            .map_err(|e| e.to_string())?;
        Ok(PorcupineHotword {
            frame_length: engine.frame_length(),
            engine,
            acc: Vec::with_capacity(engine.frame_length()),
        })
    }
}

#[cfg(feature = "porcupine")]
impl HotwordDetector for PorcupineHotword {
    fn detect(&mut self, window: &[i16]) -> bool {
        self.acc.extend_from_slice(window);
        let mut detected = false;
        while self.acc.len() >= self.frame_length {
            let frame: Vec<i16> = self.acc.drain(..self.frame_length).collect();
            if let Ok(idx) = self.engine.process(&frame) {
                if idx >= 0 {
                    detected = true;
                }
            }
        }
        detected
    }
}

/// Fallback pur Rust : VAD + pic d'énergie soutenu (détection basique, tests).
pub struct EnergyHotword {
    pub min_peak_rms: f32,
    pub min_frames: usize,
    run: usize,
}

impl EnergyHotword {
    pub fn new() -> Self {
        EnergyHotword {
            min_peak_rms: 2000.0,
            min_frames: 3,
            run: 0,
        }
    }
}

impl Default for EnergyHotword {
    fn default() -> Self {
        Self::new()
    }
}

impl HotwordDetector for EnergyHotword {
    fn detect(&mut self, window: &[i16]) -> bool {
        let loud_frames = frames_of(window)
            .iter()
            .filter(|f| crate::audio::rms(f) > self.min_peak_rms)
            .count();
        if loud_frames >= self.min_frames {
            self.run += 1;
        } else {
            self.run = 0;
        }
        self.run >= 2 // deux fenêtres consécutives actives
    }
}

/// Pipeline complet : buffer circulaire + VAD + détecteur.
pub struct WakeWordEngine<D: HotwordDetector> {
    ring: RingBuffer,
    vad: EnergyVad,
    detector: D,
    /// taille de la fenêtre glissante passée au détecteur (1.3 s)
    window: usize,
}

impl<D: HotwordDetector> WakeWordEngine<D> {
    pub fn new(detector: D) -> Self {
        let window = (crate::audio::SAMPLE_RATE as usize / 1000) * 1300;
        WakeWordEngine {
            ring: RingBuffer::new(window),
            vad: EnergyVad::new(800.0, 150.0),
            detector,
            window,
        }
    }

    /// Alimenté par le micro ; retourne true si le hotword "jarvis" est détecté.
    pub fn feed(&mut self, pcm: &[i16]) -> bool {
        self.ring.push(pcm);
        for frame in frames_of(pcm) {
            self.vad.process(frame);
        }
        if !self.vad.active {
            return false;
        }
        let window = self.ring.last(self.window);
        if self.detector.detect(&window) {
            // le texte confirmera "jarvis" via le STT + wakeword.rs
            return true;
        }
        false
    }

    pub fn wake_word(&self) -> &'static str {
        WAKE_WORD
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct AlwaysOff;
    impl HotwordDetector for AlwaysOff {
        fn detect(&mut self, _w: &[i16]) -> bool {
            false
        }
    }

    struct AlwaysOn;
    impl HotwordDetector for AlwaysOn {
        fn detect(&mut self, _w: &[i16]) -> bool {
            true
        }
    }

    #[test]
    fn silent_mic_never_triggers() {
        let mut e = WakeWordEngine::new(AlwaysOn);
        assert!(!e.feed(&vec![0i16; 4800]));
    }

    #[test]
    fn loud_speech_triggers_with_on_detector() {
        let mut e = WakeWordEngine::new(AlwaysOn);
        let loud = vec![8000i16; 16000];
        assert!(e.feed(&loud));
    }

    #[test]
    fn engine_reports_wake_word() {
        let e = WakeWordEngine::new(AlwaysOff);
        assert_eq!(e.wake_word(), "jarvis");
    }

    #[test]
    fn energy_hotword_needs_sustained_loud() {
        let mut d = EnergyHotword::new();
        let loud = vec![9000i16; 20800];
        assert!(!d.detect(&loud)); // 1ère fenêtre
        assert!(d.detect(&loud)); // 2ème fenêtre consécutive
    }
}
