//! Extraction de features MFCC en pur Rust (aucune dépendance) :
//! pré-accentuation -> fenêtrage Hamming -> FFT radix-2 -> filtres mel -> DCT-II.

use std::f64::consts::PI;

pub const N_MFCC: usize = 13;
pub const N_MEL: usize = 26;
pub const N_FFT: usize = 512;
pub const FRAME_LEN: usize = 400; // 25 ms @ 16 kHz
pub const HOP: usize = 160; // 10 ms

/// FFT radix-2 itérative, en place. `re`/`im` doivent avoir une taille puissance de 2.
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    // bit-reversal
    let mut j = 0usize;
    for i in 0..n {
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
        let mut m = n >> 1;
        while m >= 1 && j & m != 0 {
            j &= !m;
            m >>= 1;
        }
        j |= m;
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        let (wr, wi) = (ang.cos(), ang.sin());
        let mut i = 0;
        while i < n {
            let (mut cr, mut ci) = (1.0f64, 0.0f64);
            for k in 0..len / 2 {
                let ur = re[i + k];
                let ui = im[i + k];
                let vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
                let vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
                let ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn hz_to_mel(f: f64) -> f64 {
    2595.0 * (1.0 + f / 700.0).ln()
}

fn mel_to_hz(m: f64) -> f64 {
    700.0 * ((m / 2595.0).exp() - 1.0)
}

/// Construit la banque de filtres mel (N_MEL filtres sur le spectre N_FFT/2+1).
pub fn mel_filterbank(sample_rate: u32, n_fft: usize) -> Vec<Vec<f64>> {
    let low = hz_to_mel(0.0);
    let high = hz_to_mel(sample_rate as f64 / 2.0);
    let points: Vec<f64> = (0..N_MEL + 2).map(|i| mel_to_hz(low + (high - low) * i as f64 / (N_MEL + 1) as f64)).collect();
    let bins: Vec<f64> = points.iter().map(|&f| (f * n_fft as f64 / sample_rate as f64).floor()).collect();
    let mut fb = vec![vec![0.0; n_fft / 2 + 1]; N_MEL];
    for m in 0..N_MEL {
        let (l, c, r) = (bins[m], bins[m + 1], bins[m + 2]);
        for k in l as usize..=c as usize {
            if c > l {
                fb[m][k] = (k as f64 - l) / (c - l);
            }
        }
        for k in c as usize..=r as usize {
            if r > c {
                fb[m][k] = (r - k as f64) / (r - c);
            }
        }
    }
    fb
}

/// Extrait les MFCC d'un signal PCM16 mono.
pub fn mfcc(pcm: &[i16], sample_rate: u32) -> Vec<Vec<f64>> {
    let fb = mel_filterbank(sample_rate, N_FFT);
    let mut prev = 0.0f64;
    let emphasized: Vec<f64> = pcm
        .iter()
        .map(|&s| {
            let v = s as f64 - 0.97 * prev;
            prev = s as f64;
            v
        })
        .collect();
    let mut frames = Vec::new();
    if emphasized.len() >= FRAME_LEN {
        let mut start = 0;
        while start + FRAME_LEN <= emphasized.len() {
            frames.push(&emphasized[start..start + FRAME_LEN]);
            start += HOP;
        }
    }
    let mut out = Vec::with_capacity(frames.len());
    for frame in frames {
        // fenêtre de Hamming + zero-padding
        let mut re = vec![0.0f64; N_FFT];
        let mut im = vec![0.0f64; N_FFT];
        for (i, &s) in frame.iter().enumerate() {
            let w = 0.54 - 0.46 * (2.0 * PI * i as f64 / (FRAME_LEN - 1) as f64).cos();
            re[i] = s * w;
        }
        fft(&mut re, &mut im);
        // spectre de puissance
        let mut power = vec![0.0f64; N_FFT / 2 + 1];
        for k in 0..power.len() {
            power[k] = (re[k] * re[k] + im[k] * im[k]) / N_FFT as f64;
        }
        // filtres mel + log
        let mut mel_e = vec![0.0f64; N_MEL];
        for m in 0..N_MEL {
            let mut e = 0.0;
            for k in 0..power.len() {
                e += power[k] * fb[m][k];
            }
            mel_e[m] = e.ln().max(1e-10);
        }
        // DCT-II -> N_MFCC coefficients
        let mut coeffs = vec![0.0f64; N_MFCC];
        for c in 0..N_MFCC {
            let mut sum = 0.0;
            for m in 0..N_MEL {
                sum += mel_e[m] * (PI * c as f64 * (2 * m + 1) as f64 / (2 * N_MEL) as f64).cos();
            }
            coeffs[c] = sum * (2.0 / N_MEL as f64).sqrt();
        }
        out.push(coeffs);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_of_impulse_is_flat() {
        let mut re = vec![1.0, 0.0, 0.0, 0.0];
        let mut im = vec![0.0; 4];
        fft(&mut re, &mut im);
        for v in &re {
            assert!((v - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn fft_matches_dft_on_cosine() {
        let n = 8;
        let mut re: Vec<f64> = (0..n).map(|i| (2.0 * PI * 2.0 * i as f64 / n as f64).cos()).collect();
        let mut im = vec![0.0; n];
        fft(&mut re, &mut im);
        // cosinus de fréquence 2 -> pics en k=2 et k=6 d'amplitude n/2
        assert!((re[2] - n as f64 / 2.0).abs() < 1e-6);
        assert!((re[6] - n as f64 / 2.0).abs() < 1e-6);
    }

    #[test]
    fn mfcc_shape() {
        let pcm: Vec<i16> = (0..16000).map(|i| ((i as f64 * 0.1).sin() * 8000.0) as i16).collect();
        let f = mfcc(&pcm, 16000);
        assert!(!f.is_empty());
        assert_eq!(f[0].len(), N_MFCC);
    }

    #[test]
    fn mel_roundtrip() {
        let f = 1000.0;
        assert!((mel_to_hz(hz_to_mel(f)) - f).abs() < 1e-6);
    }
}
