//! Son d'une sonde (FORLATER.md A4) : spectre, niveau sonore et fichier WAV d'une colonne des mesures d'une expérience.
//!
//! Le signal est la colonne relevée toutes les `mesurer toutes les <période>` (une pression, le plus souvent) : la période fixe la
//! plus haute fréquence vue, 1/(2 période) (Nyquist). Sa moyenne est ôtée (la pression du dehors) ; reste p′.
//! * Spectre : transformée de Fourier rapide (radix 2, signal complété de zéros) sous une fenêtre de Hann ; amplitude d'une
//!   sinusoïde de fréquence f = |X(f)| · 2/Σ w (gain cohérent de la fenêtre) ; niveau en dB SPL, 20 log10(A/√2 / 20 µPa).
//! * Pic : la raie la plus forte au-dessus de 0, sa fréquence affinée par une parabole sur le logarithme des trois raies autour
//!   (fenêtre de Hann : erreur de quelques millièmes de l'écart des raies).
//! * Niveau global : valeur efficace de p′ sur toute la durée, en dB SPL.
//! * WAV : PCM 16 bits mono à 44.1 kHz, en temps réel (une seconde simulée, une seconde de son), p′ interpolé linéairement entre
//!   les relevés et ramené à 90 % de la pleine échelle (le niveau absolu est dans le spectre, pas dans le fichier).

use std::f64::consts::PI;

/// pression de référence du dB SPL (seuil d'audition à 1 kHz), Pa
pub const P_REF: f64 = 20e-6;
/// fréquence d'échantillonnage des fichiers WAV (Hz)
pub const WAV_RATE: u32 = 44_100;

/// Transformée de Fourier rapide en place (radix 2, Cooley–Tukey), `re.len()` puissance de 2.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// signal échantillonné uniformément : (pas de temps, valeurs moins leur moyenne) depuis des relevés (t, x) croissants, la période
/// étant l'écart médian (un dernier relevé hors de la grille, à la fin de l'expérience, est réinterpolé)
pub fn uniform(samples: &[(f64, f64)]) -> Option<(f64, Vec<f64>)> {
    if samples.len() < 4 {
        return None;
    }
    let mut gaps: Vec<f64> = samples.windows(2).map(|w| w[1].0 - w[0].0).filter(|d| *d > 0.0).collect();
    if gaps.is_empty() {
        return None;
    }
    gaps.sort_by(f64::total_cmp);
    let h = gaps[gaps.len() / 2];
    let (t0, t1) = (samples[0].0, samples[samples.len() - 1].0);
    let n = ((t1 - t0) / h + 1e-9).floor() as usize + 1;
    let x = resample(samples, t0, h, n);
    let mean = x.iter().sum::<f64>() / n as f64;
    Some((h, x.into_iter().map(|v| v - mean).collect()))
}

/// valeurs interpolées linéairement aux instants t0 + k h, k < n
fn resample(samples: &[(f64, f64)], t0: f64, h: f64, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    let mut s = 0;
    for k in 0..n {
        let t = t0 + k as f64 * h;
        while s + 2 < samples.len() && samples[s + 1].0 <= t {
            s += 1;
        }
        let ((ta, a), (tb, b)) = (samples[s], samples[(s + 1).min(samples.len() - 1)]);
        out.push(if tb > ta { a + (b - a) * ((t - ta) / (tb - ta)).clamp(0.0, 1.0) } else { a });
    }
    out
}

/// Spectre d'amplitude : (fréquence en Hz, amplitude de la sinusoïde équivalente) de 0 à Nyquist.
pub fn spectrum(h: f64, x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    let m = n.next_power_of_two().max(2);
    let w: Vec<f64> = (0..n).map(|k| if n > 1 { 0.5 - 0.5 * (2.0 * PI * k as f64 / (n - 1) as f64).cos() } else { 1.0 }).collect();
    let gain: f64 = w.iter().sum::<f64>().max(1e-300);
    let mut re = vec![0.0; m];
    let mut im = vec![0.0; m];
    for k in 0..n {
        re[k] = x[k] * w[k];
    }
    fft(&mut re, &mut im);
    (0..=m / 2).map(|k| (k as f64 / (m as f64 * h), 2.0 * re[k].hypot(im[k]) / gain)).collect()
}

/// pic du spectre au-dessus de la fréquence nulle : (fréquence affinée par une parabole sur ln A, amplitude de la raie)
pub fn peak(spec: &[(f64, f64)]) -> Option<(f64, f64)> {
    let k = (2..spec.len().saturating_sub(1)).max_by(|&a, &b| spec[a].1.total_cmp(&spec[b].1))?;
    let (a, b, c) = (spec[k - 1].1.max(1e-300).ln(), spec[k].1.max(1e-300).ln(), spec[k + 1].1.max(1e-300).ln());
    let d = a - 2.0 * b + c;
    let off = if d < 0.0 { (0.5 * (a - c) / d).clamp(-0.5, 0.5) } else { 0.0 };
    let df = spec[1].0 - spec[0].0;
    Some((spec[k].0 + off * df, spec[k].1))
}

/// niveau en dB SPL d'une pression efficace (Pa)
pub fn db_spl(p_rms: f64) -> f64 {
    20.0 * (p_rms.max(1e-300) / P_REF).log10()
}

/// valeur efficace d'un signal centré
pub fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

/// Fichier WAV (PCM 16 bits mono à `WAV_RATE`) du signal centré `x` échantillonné tous les `h` s, en temps réel, normalisé à 90 %
/// de la pleine échelle.
pub fn wav_bytes(h: f64, x: &[f64]) -> Vec<u8> {
    let dur = h * (x.len().saturating_sub(1)) as f64;
    let n = (dur * WAV_RATE as f64 + 1e-6).floor() as usize + 1;
    let samples: Vec<(f64, f64)> = x.iter().enumerate().map(|(k, v)| (k as f64 * h, *v)).collect();
    let y = resample(&samples, 0.0, 1.0 / WAV_RATE as f64, n);
    let peak = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = if peak > 0.0 { 0.9 * i16::MAX as f64 / peak } else { 0.0 };
    let data = (n * 2) as u32;
    let mut out = Vec::with_capacity(44 + n * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&WAV_RATE.to_le_bytes());
    out.extend_from_slice(&(WAV_RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for v in y {
        out.extend_from_slice(&((v * scale).round().clamp(i16::MIN as f64, i16::MAX as f64) as i16).to_le_bytes());
    }
    out
}

/// Analyse d'une colonne : (niveau global en dB SPL, pression efficace, pic (fréquence, amplitude), spectre, pas d'échantillonnage,
/// signal centré)
pub struct Analysis {
    pub level_db: f64,
    pub p_rms: f64,
    pub peak: Option<(f64, f64)>,
    pub spectrum: Vec<(f64, f64)>,
    pub h: f64,
    pub signal: Vec<f64>,
}

pub fn analyse(samples: &[(f64, f64)]) -> Option<Analysis> {
    let (h, x) = uniform(samples)?;
    let spec = spectrum(h, &x);
    let p_rms = rms(&x);
    Some(Analysis { level_db: db_spl(p_rms), p_rms, peak: peak(&spec), spectrum: spec, h, signal: x })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sampled_tone_gives_its_frequency_amplitude_level_and_a_readable_wav() {
        // 440 Hz de 2 Pa d'amplitude (√2 Pa efficaces : 20 log10(√2 / 20 µPa) = 96.99 dB SPL) sur 1 bar, relevé toutes les 20 µs pendant 0.1 s
        let s: Vec<(f64, f64)> = (0..=5000).map(|k| {
            let t = k as f64 * 2e-5;
            (t, 1e5 + 2.0 * (2.0 * PI * 440.0 * t).sin())
        }).collect();
        let a = analyse(&s).unwrap();
        let (f, amp) = a.peak.unwrap();
        assert!((f - 440.0).abs() < 0.5, "pic à {f} Hz");
        assert!((amp - 2.0).abs() < 0.05, "amplitude {amp}");
        assert!((a.level_db - 96.99).abs() < 0.05, "niveau {} dB", a.level_db);
        let w = wav_bytes(a.h, &a.signal);
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(&w[8..16], b"WAVEfmt ");
        let n = u32::from_le_bytes([w[40], w[41], w[42], w[43]]) as usize / 2;
        assert_eq!(n, (0.1 * WAV_RATE as f64).floor() as usize + 1);
        assert_eq!(w.len(), 44 + 2 * n);
        let peak = (0..n).map(|k| i16::from_le_bytes([w[44 + 2 * k], w[45 + 2 * k]]).unsigned_abs()).max().unwrap();
        assert!((peak as f64 / i16::MAX as f64 - 0.9).abs() < 0.01, "crête {peak}");
    }
}
