//! Keyword spotting "à la main" : DTW sur features MFCC contre des templates
//! enrollés par l'utilisateur (ex. 5 échantillons de « jarvis »).
//! Persistance JSON (serde_json, seule dépendance du projet).

use crate::features::{mfcc, N_MFCC};
use serde_json::{json, Value};

/// Distance euclidienne entre deux vecteurs de features.
fn frame_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

/// DTW entre deux séquences de features (band Sakoe-Chiba = 10%).
pub fn dtw(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return f64::MAX;
    }
    let (n, m) = (a.len(), b.len());
    let band = (n.max(m) as f64 * 0.1) as usize;
    let mut d = vec![vec![f64::INFINITY; m + 1]; n + 1];
    d[0][0] = 0.0;
    for i in 1..=n {
        let j_start = (i.saturating_sub(band)).max(1);
        let j_end = (i + band).min(m);
        for j in j_start..=j_end {
            let cost = frame_dist(&a[i - 1], &b[j - 1]);
            d[i][j] = cost + d[i - 1][j].min(d[i][j - 1]).min(d[i - 1][j - 1]);
        }
    }
    d[n][m] / (n + m) as f64 // normalisé par la longueur du chemin
}

/// Spotter de mot-clé par templates enrollés.
pub struct KeywordSpotter {
    pub templates: Vec<Vec<Vec<f64>>>,
    pub threshold: f64,
}

impl KeywordSpotter {
    pub fn new(threshold: f64) -> Self {
        KeywordSpotter {
            templates: Vec::new(),
            threshold,
        }
    }

    /// Enrolle un nouvel échantillon (PCM de l'utilisateur disant le mot).
    pub fn enroll(&mut self, pcm: &[i16]) {
        let feats = mfcc(pcm, crate::audio::SAMPLE_RATE);
        if !feats.is_empty() {
            self.templates.push(feats);
        }
    }

    /// true si la fenêtre ressemble à un template enrollé.
    pub fn detect(&self, window_pcm: &[i16]) -> bool {
        if self.templates.is_empty() {
            return false;
        }
        // Gate d'énergie : on ne fait tourner le DTW que sur de la parole.
        if crate::audio::rms(window_pcm) < 300.0 {
            return false;
        }
        let feats = mfcc(window_pcm, crate::audio::SAMPLE_RATE);
        if feats.is_empty() {
            return false;
        }
        let best = self
            .templates
            .iter()
            .map(|t| dtw(&feats, t))
            .fold(f64::INFINITY, f64::min);
        best < self.threshold
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        let v = json!({
            "threshold": self.threshold,
            "templates": self.templates,
        });
        std::fs::write(path, v.to_string()).map_err(|e| e.to_string())
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&s).map_err(|e| e.to_string())?;
        let threshold = v["threshold"].as_f64().unwrap_or(30.0);
        let templates = v["templates"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|t| {
                        t.as_array().map(|frames| {
                            frames
                                .iter()
                                .filter_map(|f| {
                                    f.as_array().map(|c| c.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<f64>>())
                                })
                                .collect::<Vec<Vec<f64>>>()
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(KeywordSpotter { templates, threshold })
    }
}

/// Bruit blanc déterministe (tests reproductibles).
fn noise(n: usize, seed: u64) -> Vec<i16> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 33) as i16 % 3000)
        })
        .collect()
}

/// Signal "voix" synthétique : somme de sinusoïdes modulées (proxy de parole).
fn speech_like(n: usize, f0: f64) -> Vec<i16> {
    (0..n)
        .map(|i| {
            let t = i as f64 / 16000.0;
            let env = (0.5 + 0.5 * (t * 6.0).sin()).max(0.0);
            (env * (2.0 * std::f64::consts::PI * f0 * t).sin() * 9000.0) as i16
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtw_identical_is_zero() {
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        assert!(dtw(&a, &a) < 1e-9);
    }

    #[test]
    fn dtw_orders_distance() {
        let a = vec![vec![0.0; N_MFCC], vec![1.0; N_MFCC]];
        let b = vec![vec![0.2; N_MFCC], vec![0.9; N_MFCC]];
        let c = vec![vec![5.0; N_MFCC], vec![-5.0; N_MFCC]];
        assert!(dtw(&a, &b) < dtw(&a, &c));
    }

    #[test]
    fn spotter_detects_enrolled_word_rejects_other_sounds() {
        let mut sp = KeywordSpotter::new(60.0);
        let word = speech_like(16000, 180.0);
        for _ in 0..3 {
            sp.enroll(&word);
        }
        assert!(sp.detect(&speech_like(16000, 182.0))); // même "mot"
        assert!(!sp.detect(&speech_like(16000, 420.0))); // "autre mot" (autre timbre)
        assert!(!sp.detect(&noise(16000, 42))); // bruit
        assert!(!sp.detect(&vec![0i16; 16000])); // silence (gate énergie)
    }

    #[test]
    fn spotter_without_templates_never_fires() {
        let sp = KeywordSpotter::new(60.0);
        assert!(!sp.detect(&speech_like(16000, 180.0)));
    }

    #[test]
    fn save_load_roundtrip() {
        let mut sp = KeywordSpotter::new(55.0);
        sp.enroll(&speech_like(16000, 200.0));
        let path = std::env::temp_dir().join("jarvis_templates_test.json");
        sp.save(path.to_str().unwrap()).unwrap();
        let sp2 = KeywordSpotter::load(path.to_str().unwrap()).unwrap();
        assert_eq!(sp2.templates.len(), 1);
        assert!((sp2.threshold - 55.0).abs() < 1e-9);
        std::fs::remove_file(&path).ok();
    }
}
