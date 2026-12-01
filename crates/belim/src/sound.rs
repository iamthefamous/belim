//! Alert sounds.
//!
//! Every sound is a file in the sounds folder of the data dir. The built-in ones are generated
//! there on first run; the user adds their own by copying audio files into the folder. Playback
//! is handed to the audio player that ships with the OS, so the app links no audio library.

use anyhow::{Context, Result};
use std::f32::consts::TAU;
use std::path::Path;
use std::process::{Command, Stdio};

pub const SAD_TROMBONE: &str = "Sad trombone.wav";
pub const BELL: &str = "Bell.wav";
pub const CHIME: &str = "Chime.wav";
const BEEP: &str = "Beep.wav";

const RATE: u32 = 44_100;

/// File types offered in the settings.
const EXTENSIONS: [&str; 6] = ["wav", "ogg", "oga", "flac", "mp3", "aiff"];

/// Whether `name` is empty (no sound) or a plain file name, not a path out of the sounds folder.
pub fn is_file_name(name: &str) -> bool {
    !name.contains(['/', '\\']) && name != ".." && name != "."
}

/// Sample `f(t)` for `seconds`.
fn render(seconds: f32, f: impl Fn(f32) -> f32) -> Vec<f32> {
    (0..(seconds * RATE as f32) as usize)
        .map(|i| f(i as f32 / RATE as f32))
        .collect()
}

/// A struck tone: `partials` are (frequency ratio, level, decay per second) over `freq`.
fn struck(t: f32, freq: f32, partials: &[(f32, f32, f32)]) -> f32 {
    if t < 0.0 {
        return 0.0;
    }
    // A 2 ms attack avoids a click.
    let attack = (t / 0.002).min(1.0);
    partials
        .iter()
        .map(|&(ratio, level, decay)| level * (-decay * t).exp() * (TAU * freq * ratio * t).sin())
        .sum::<f32>()
        * attack
}

/// Two soft rising notes.
fn chime() -> Vec<f32> {
    let note = [(1.0, 0.6, 5.0), (2.0, 0.2, 8.0), (3.0, 0.08, 12.0)];
    render(1.1, |t| {
        struck(t, 880.0, &note) + struck(t - 0.22, 1174.66, &note)
    })
}

/// Three short alarm beeps.
fn beep() -> Vec<f32> {
    render(0.62, |t| {
        let in_beep = t % 0.22;
        if in_beep > 0.12 {
            return 0.0;
        }
        let edge = (in_beep / 0.005).min((0.12 - in_beep) / 0.005).min(1.0);
        0.5 * edge * ((TAU * 1000.0 * t).sin() + 0.3 * (TAU * 3000.0 * t).sin())
    })
}

/// A ringside bell struck twice: the round is over.
fn bell() -> Vec<f32> {
    let partials = [
        (1.0, 0.45, 2.2),
        (2.0, 0.3, 3.0),
        (2.76, 0.25, 3.6),
        (4.07, 0.15, 5.0),
        (5.4, 0.1, 7.0),
    ];
    render(2.0, |t| {
        struck(t, 620.0, &partials) + struck(t - 0.42, 620.0, &partials)
    })
}

/// "Wah, wah, wah, waaah": four falling brass notes, the last one long and drooping.
fn sad_trombone() -> Vec<f32> {
    // (start, length, frequency) of each note, seconds and Hz.
    const NOTES: [(f32, f32, f32); 4] = [
        (0.0, 0.42, 233.08),
        (0.45, 0.42, 220.0),
        (0.9, 0.42, 207.65),
        (1.35, 1.3, 196.0),
    ];
    let mut phase = 0.0f32;
    let mut out = Vec::new();
    for (n, &(_, length, freq)) in NOTES.iter().enumerate() {
        let last = n == NOTES.len() - 1;
        let samples = (length * RATE as f32) as usize;
        for i in 0..samples {
            let t = i as f32 / RATE as f32;
            let x = t / length;
            // The last note sags by about three semitones and wobbles.
            let bend = if last {
                (1.0 - 0.16 * x * x) * (1.0 + 0.012 * (TAU * 5.5 * t).sin())
            } else {
                1.0
            };
            phase = (phase + freq * bend / RATE as f32).fract();
            // The "wah": the tone opens up and closes again over each note.
            let open = (std::f32::consts::PI * x).sin();
            let tone: f32 = (1..=10)
                .map(|h| {
                    let h = h as f32;
                    (TAU * h * phase).sin() / h * (0.25 + open).min(1.0).powf(h - 1.0)
                })
                .sum();
            let envelope = (t / 0.03).min((length - t) / 0.08).clamp(0.0, 1.0);
            out.push(0.45 * tone * envelope);
        }
        // A short gap between notes.
        out.extend(std::iter::repeat_n(0.0, (0.03 * RATE as f32) as usize));
    }
    out
}

/// Loudest sample of every built-in sound, of a full scale of 1.
const PEAK: f32 = 0.8;

/// Encode mono samples as a 16-bit WAV file, scaled so the loudest one is at [`PEAK`].
fn wav(samples: &[f32]) -> Vec<u8> {
    let loudest = samples
        .iter()
        .fold(f32::MIN_POSITIVE, |m, s| m.max(s.abs()));
    let gain = PEAK / loudest * f32::from(i16::MAX);
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&RATE.to_le_bytes());
    out.extend_from_slice(&(RATE * 2).to_le_bytes()); // bytes per second
    out.extend_from_slice(&2u16.to_le_bytes()); // bytes per sample
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        let v = (s * gain) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Create the sounds folder and write the built-in sounds that are missing from it.
pub fn install_builtin(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let install = |name: &str, make: fn() -> Vec<f32>| {
        let path = dir.join(name);
        if path.exists() {
            return Ok(());
        }
        std::fs::write(&path, wav(&make())).with_context(|| format!("writing {}", path.display()))
    };
    install(SAD_TROMBONE, sad_trombone)?;
    install(BELL, bell)?;
    install(CHIME, chime)?;
    install(BEEP, beep)
}

/// Names of the sound files in `dir`, sorted.
pub fn list(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().is_file())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| {
            Path::new(name)
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| EXTENSIONS.iter().any(|known| x.eq_ignore_ascii_case(known)))
        })
        .collect();
    names.sort_by_key(|n| n.to_lowercase());
    names
}

/// The sound's name without its file extension, for menus.
pub fn title(name: &str) -> &str {
    Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(name)
}

/// The OS audio players to try, in order.
fn players(path: &Path) -> Vec<Command> {
    let with_path = |program: &str| {
        let mut c = Command::new(program);
        c.arg(path);
        c
    };
    if cfg!(target_os = "macos") {
        vec![with_path("afplay")]
    } else if cfg!(target_os = "windows") {
        // The path travels in an environment variable, so it is never parsed as script.
        let mut c = Command::new("powershell");
        c.args([
            "-NoProfile",
            "-Command",
            "(New-Object Media.SoundPlayer $env:BELIM_SOUND).PlaySync()",
        ])
        .env("BELIM_SOUND", path);
        vec![c]
    } else {
        ["pw-play", "paplay", "aplay"].map(with_path).into()
    }
}

/// Play sound `name` from `dir` without waiting for it. An empty name plays nothing.
pub fn play(dir: &Path, name: &str) {
    if name.is_empty() || !is_file_name(name) {
        return;
    }
    let path = dir.join(name);
    if !path.is_file() {
        return log::warn!("sound {} is missing", path.display());
    }
    for mut player in players(&path) {
        player
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Ok(mut child) = player.spawn() {
            // Collect the exit status so no finished player process is left behind.
            std::thread::spawn(move || {
                let _ = child.wait();
            });
            return;
        }
    }
    log::warn!("no audio player found to play {}", path.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_sounds_are_valid_and_audible() {
        for make in [sad_trombone, bell, chime, beep] {
            let samples = make();
            let bytes = wav(&samples);
            assert_eq!(bytes.len(), 44 + samples.len() * 2);
            assert_eq!(&bytes[..4], b"RIFF");
            let loudest = bytes[44..]
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]).unsigned_abs())
                .max();
            let want = (PEAK * f32::from(i16::MAX)) as u16;
            assert!(
                loudest.is_some_and(|l| l.abs_diff(want) <= 1),
                "{loudest:?}"
            );
        }
    }

    #[test]
    fn names_stay_inside_the_folder() {
        assert!(is_file_name(""));
        assert!(is_file_name("Bell.wav"));
        assert!(!is_file_name("../Bell.wav"));
        assert!(!is_file_name("a\\b.wav"));
        assert!(!is_file_name(".."));
    }

    #[test]
    fn lists_only_sound_files() {
        let dir = std::env::temp_dir().join(format!("belim-sounds-{}", std::process::id()));
        install_builtin(&dir).unwrap();
        std::fs::write(dir.join("notes.txt"), "x").unwrap();
        std::fs::write(dir.join("meme.MP3"), "x").unwrap();
        let names = list(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            names,
            [
                "Beep.wav",
                "Bell.wav",
                "Chime.wav",
                "meme.MP3",
                "Sad trombone.wav"
            ]
        );
    }
}
