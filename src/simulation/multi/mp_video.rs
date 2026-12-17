//! Vidéos d'un champ (MP4 par ffmpeg, `Mp4Video`, ou GIF animés) : une image tous les dt de temps simulé, lue à 25 images/s
//! (`vidéo "nom" <dt> …` des protocoles, EXPERIENCES.md). Pour le GIF : Chaque image a sa palette de 256 couleurs : celles du champ (toutes, s'il en a assez peu ; sinon une coupe
//! médiane, `quantize`), puis celles des tracés (contours des zones et des corps), gardées exactes. L'image est agrandie d'un
//! facteur entier comme les images PNG (`image_scale`) ; une image qui tient plusieurs instants (pas plus long que dt) dure
//! d'autant plus ; la dernière reste une seconde de plus avant que la vidéo ne reprenne. Le GIF se lit partout (navigateur,
//! visionneuse, diaporama).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// durée d'une image à 25 images/s, en centièmes de seconde (l'unité du GIF)
pub const FRAME_CS: u16 = 4;
/// images par seconde à la lecture
pub const FPS: f64 = 100.0 / FRAME_CS as f64;
/// pause sur la dernière image avant que la vidéo ne reprenne (centièmes de seconde)
pub const HOLD_CS: u16 = 100;
/// opacité d'une zone large (trait de pinceau) teintée sur le champ, comme dans la fenêtre
pub const TINT: f32 = 0.35;

/// Facteur d'agrandissement (entier, au plus 16) jusqu'à ~800 pixels de côté : celui des images PNG des protocoles.
pub fn image_scale(nx: usize, ny: usize) -> usize {
    (800 / nx.max(ny).max(1)).clamp(1, 16)
}

/// Tracés par-dessus le champ.
#[derive(Clone, Debug, Default)]
pub struct Overlay {
    /// mailles teintées à l'opacité `TINT` (indices de la grille : c = j·nx + i, j vers le haut)
    pub tints: Vec<(Vec<usize>, [u8; 3])>,
    /// lignes brisées en pixels de l'image agrandie (x vers la droite, y vers le bas) : points, fermée, couleur
    pub strokes: Vec<(Vec<[f64; 2]>, bool, [u8; 3])>,
    /// bandeau sous le champ (`legend_height` pixels de plus)
    pub legend: Option<Legend>,
}

/// Bandeau de légende sous le champ, blanc sur noir : une ligne de texte (à gauche, à droite), puis s'il y a lieu une barre de
/// couleurs et ses bornes sous ses deux bouts. Police de 5 × 7 pixels (`glyph`), agrandie deux fois dès 400 pixels de large.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Legend {
    /// texte à gauche (« t = 0.125 s »)
    pub left: String,
    /// texte à droite (la grandeur affichée)
    pub right: String,
    /// couleurs de la barre de gauche à droite (au plus `LEGEND_COLORS`), borne de gauche, borne de droite
    pub bar: Option<(Vec<[u8; 3]>, String, String)>,
}

/// couleurs au plus d'une barre de légende (gardées exactes dans la palette de chaque image)
pub const LEGEND_COLORS: usize = 48;
const LEGEND_BG: [u8; 3] = [0, 0, 0];
const LEGEND_FG: [u8; 3] = [255, 255, 255];

/// agrandissement de la police et des marges du bandeau pour une image de `w` pixels de large
fn legend_scale(w: usize) -> usize {
    if w >= 400 { 2 } else { 1 }
}

/// Hauteur (pixels) du bandeau de légende d'une image de `w` pixels de large, avec ou sans barre de couleurs.
pub fn legend_height(w: usize, bar: bool) -> usize {
    let f = legend_scale(w);
    let (m, row) = (3 * f, 7 * f);
    if bar { m + row + m + 6 * f + m + row + m } else { m + row + m }
}

/// GIF animé en cours d'écriture. Une image attend la suivante (la dernière prend la pause de fin) ; `finish` termine le fichier, et à
/// défaut l'abandon de la vidéo (`Drop`), pour qu'une expérience arrêtée laisse un fichier lisible.
pub struct GifVideo {
    enc: Option<gif::Encoder<BufWriter<File>>>,
    pending: Option<gif::Frame<'static>>,
    pub width: usize,
    pub height: usize,
    /// images reçues (celle qui attend comprise)
    pub frames: usize,
}

impl GifVideo {
    /// Crée le fichier d'une vidéo de `width` × `height` pixels, qui reprend au début quand elle est finie.
    pub fn create(path: &Path, width: usize, height: usize) -> Result<Self, String> {
        if width == 0 || height == 0 || width > u16::MAX as usize || height > u16::MAX as usize {
            return Err(format!("image de {width} × {height} pixels : un GIF a de 1 à 65535 pixels de côté"));
        }
        let f = File::create(path).map_err(|e| format!("{} : {e}", path.display()))?;
        let mut enc = gif::Encoder::new(BufWriter::new(f), width as u16, height as u16, &[]).map_err(|e| e.to_string())?;
        enc.set_repeat(gif::Repeat::Infinite).map_err(|e| e.to_string())?;
        Ok(GifVideo { enc: Some(enc), pending: None, width, height, frames: 0 })
    }

    /// Ajoute une image, de `delay` centièmes de seconde : le champ `rgba` (nx × ny pixels, ligne 0 en haut, comme
    /// `mp_view::render_rgba`) agrandi `k` fois, avec ses tracés et son bandeau de légende (`legend_height` pixels sous le champ).
    pub fn push(&mut self, rgba: &[u8], nx: usize, ny: usize, k: usize, overlay: &Overlay, delay: u16) -> Result<(), String> {
        let band = overlay.legend.as_ref().map_or(0, |l| legend_height(nx * k, l.bar.is_some()));
        if (nx * k, ny * k + band) != (self.width, self.height) || rgba.len() < nx * ny * 4 {
            return Err(format!("image de {} × {} pixels dans une vidéo de {} × {}", nx * k, ny * k + band, self.width, self.height));
        }
        let mut frame = compose(rgba, nx, ny, k, overlay);
        frame.delay = delay;
        if let Some(f) = self.pending.replace(frame) {
            self.write(&f)?;
        }
        self.frames += 1;
        Ok(())
    }

    /// Termine le fichier : la dernière image, avec sa pause, puis la fin du GIF. Rien à faire la seconde fois.
    pub fn finish(&mut self) -> Result<(), String> {
        if let Some(mut f) = self.pending.take() {
            f.delay = f.delay.saturating_add(HOLD_CS);
            self.write(&f)?;
        }
        if let Some(enc) = self.enc.take() {
            enc.into_inner().map_err(|e| e.to_string())?.flush().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn write(&mut self, f: &gif::Frame) -> Result<(), String> {
        match self.enc.as_mut() {
            Some(e) => e.write_frame(f).map_err(|e| e.to_string()),
            None => Err("vidéo déjà terminée".into()),
        }
    }
}

impl Drop for GifVideo {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// ffmpeg pour les vidéos MP4 : la variable d'environnement `FLUIDSIM_FFMPEG`, puis le PATH, puis l'installation de winget
/// (`winget install Gyan.FFmpeg` : `%LOCALAPPDATA%\Microsoft\WinGet\Links` ou `…\Packages\Gyan.FFmpeg*\*\bin`). Cherché une fois.
pub fn ffmpeg() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    static FOUND: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOUND
        .get_or_init(|| {
            let works = |p: &Path| {
                std::process::Command::new(p)
                    .arg("-version")
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success())
            };
            if let Some(p) = std::env::var_os("FLUIDSIM_FFMPEG").map(PathBuf::from) {
                return works(&p).then_some(p);
            }
            if works(Path::new("ffmpeg")) {
                return Some(PathBuf::from("ffmpeg"));
            }
            let local = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("Microsoft").join("WinGet");
            let link = local.join("Links").join("ffmpeg.exe");
            if works(&link) {
                return Some(link);
            }
            for e in std::fs::read_dir(local.join("Packages")).ok()?.flatten() {
                if !e.file_name().to_string_lossy().to_lowercase().contains("ffmpeg") {
                    continue;
                }
                for sub in std::fs::read_dir(e.path()).into_iter().flatten().flatten() {
                    let p = sub.path().join("bin").join("ffmpeg.exe");
                    if works(&p) {
                        return Some(p);
                    }
                }
            }
            None
        })
        .clone()
}

/// Vidéo MP4 (H.264, yuv420p, 25 images/s) écrite par ffmpeg, qui reçoit les images en RGB brut sur son entrée : les mêmes
/// images que le GIF (`compose` : champ, tracés, bandeau), chacune répétée autant d'images que les instants qu'elle tient
/// (`delay` / `FRAME_CS`). Dimensions complétées à un nombre pair (yuv420p). Se lit partout (lecteurs, navigateurs, diaporamas).
pub struct Mp4Video {
    child: Option<std::process::Child>,
    pub width: usize,
    pub height: usize,
    /// images reçues
    pub frames: usize,
}

impl Mp4Video {
    pub fn create(path: &Path, width: usize, height: usize) -> Result<Self, String> {
        let exe = ffmpeg().ok_or("ffmpeg introuvable (winget install Gyan.FFmpeg, ou la variable FLUIDSIM_FFMPEG)")?;
        if width == 0 || height == 0 {
            return Err(format!("image de {width} × {height} pixels"));
        }
        let child = std::process::Command::new(exe)
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{width}x{height}"), "-r"])
            .arg(format!("{FPS}"))
            .args(["-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"])
            .args(["-movflags", "+faststart"])
            .arg(path)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("ffmpeg : {e}"))?;
        Ok(Mp4Video { child: Some(child), width, height, frames: 0 })
    }

    /// Ajoute une image (mêmes arguments que `GifVideo::push`), qui dure `delay` centièmes de seconde.
    pub fn push(&mut self, rgba: &[u8], nx: usize, ny: usize, k: usize, overlay: &Overlay, delay: u16) -> Result<(), String> {
        let band = overlay.legend.as_ref().map_or(0, |l| legend_height(nx * k, l.bar.is_some()));
        if (nx * k, ny * k + band) != (self.width, self.height) || rgba.len() < nx * ny * 4 {
            return Err(format!("image de {} × {} pixels dans une vidéo de {} × {}", nx * k, ny * k + band, self.width, self.height));
        }
        let f = compose(rgba, nx, ny, k, overlay);
        let pal = f.palette.as_deref().unwrap_or(&[]);
        let mut rgb = Vec::with_capacity(self.width * self.height * 3);
        for &i in f.buffer.iter() {
            let i = i as usize * 3;
            rgb.extend_from_slice(pal.get(i..i + 3).unwrap_or(&[0, 0, 0]));
        }
        let stdin = self.child.as_mut().and_then(|c| c.stdin.as_mut()).ok_or("vidéo déjà terminée")?;
        for _ in 0..(delay / FRAME_CS).max(1) {
            stdin.write_all(&rgb).map_err(|e| format!("ffmpeg : {e}"))?;
        }
        self.frames += 1;
        Ok(())
    }

    /// Termine le fichier (ffmpeg finit d'encoder). Rien à faire la seconde fois.
    pub fn finish(&mut self) -> Result<(), String> {
        let Some(mut child) = self.child.take() else { return Ok(()) };
        drop(child.stdin.take());
        let out = child.wait_with_output().map_err(|e| format!("ffmpeg : {e}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(format!("ffmpeg : {}", String::from_utf8_lossy(&out.stderr).trim()))
        }
    }
}

impl Drop for Mp4Video {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// Vidéo en cours d'écriture : GIF animé ou MP4.
pub enum VideoOut {
    Gif(GifVideo),
    Mp4(Mp4Video),
}

impl VideoOut {
    /// MP4 si `mp4`, GIF sinon
    pub fn create(path: &Path, width: usize, height: usize, mp4: bool) -> Result<Self, String> {
        Ok(if mp4 { VideoOut::Mp4(Mp4Video::create(path, width, height)?) } else { VideoOut::Gif(GifVideo::create(path, width, height)?) })
    }

    pub fn push(&mut self, rgba: &[u8], nx: usize, ny: usize, k: usize, overlay: &Overlay, delay: u16) -> Result<(), String> {
        match self {
            VideoOut::Gif(g) => g.push(rgba, nx, ny, k, overlay, delay),
            VideoOut::Mp4(m) => m.push(rgba, nx, ny, k, overlay, delay),
        }
    }

    pub fn finish(&mut self) -> Result<(), String> {
        match self {
            VideoOut::Gif(g) => g.finish(),
            VideoOut::Mp4(m) => m.finish(),
        }
    }
}

/// Image indexée : le champ teinté et quantifié, agrandi, puis les tracés (couleurs en fin de palette).
fn compose(rgba: &[u8], nx: usize, ny: usize, k: usize, o: &Overlay) -> gif::Frame<'static> {
    let mut field = rgba[..nx * ny * 4].to_vec();
    for (cells, col) in &o.tints {
        for &c in cells.iter().filter(|&&c| c < nx * ny) {
            let p = ((ny - 1 - c / nx) * nx + c % nx) * 4;
            for q in 0..3 {
                field[p + q] = ((1.0 - TINT) * field[p + q] as f32 + TINT * col[q] as f32).round() as u8;
            }
        }
    }
    let mut marks: Vec<[u8; 3]> = vec![];
    for (_, _, c) in &o.strokes {
        if !marks.contains(c) && marks.len() < 64 {
            marks.push(*c);
        }
    }
    // couleurs du bandeau : fond, texte, barre (exactes, en fin de palette)
    let bar: &[[u8; 3]] = o.legend.as_ref().and_then(|l| l.bar.as_ref()).map_or(&[], |b| &b.0[..b.0.len().min(LEGEND_COLORS)]);
    let n_legend = if o.legend.is_some() { 2 + bar.len() } else { 0 };
    let (mut palette, idx) = quantize(&field, 256 - marks.len() - n_legend);
    let n_field = palette.len() / 3;
    for m in &marks {
        palette.extend_from_slice(m);
    }
    let (w, h) = (nx * k, ny * k);
    let mut buf = vec![0u8; w * h];
    for (row, src) in idx.chunks_exact(nx).enumerate() {
        let line: Vec<u8> = (0..w).map(|x| src[x / k]).collect();
        for y in row * k..(row + 1) * k {
            buf[y * w..(y + 1) * w].copy_from_slice(&line);
        }
    }
    let thick = if w.max(h) >= 400 { 2 } else { 1 };
    for (pts, closed, col) in &o.strokes {
        if let Some(m) = marks.iter().position(|c| c == col) {
            polyline(&mut buf, w, h, pts, *closed, (n_field + m) as u8, thick);
        }
    }
    let mut height = h;
    if let Some(l) = &o.legend {
        let first = (palette.len() / 3) as u8;
        for c in [LEGEND_BG, LEGEND_FG].iter().chain(bar) {
            palette.extend_from_slice(c);
        }
        let band = legend_band(l, w, bar.len(), first);
        height += band.len() / w;
        buf.extend_from_slice(&band);
    }
    gif::Frame::from_palette_pixels(w as u16, height as u16, buf, palette, None)
}

/// Pixels (indices de palette) du bandeau de légende, `w` de large : fond `first`, texte `first + 1`, barre de `n_bar` couleurs
/// à partir de `first + 2`.
fn legend_band(l: &Legend, w: usize, n_bar: usize, first: u8) -> Vec<u8> {
    let f = legend_scale(w);
    let h = legend_height(w, l.bar.is_some());
    let (m, row) = (3 * f, 7 * f);
    let (bg, fg) = (first, first + 1);
    let mut b = vec![bg; w * h];
    text(&mut b, w, h, m as i64, m as i64, &l.left, f, fg);
    let rw = text_width(&l.right, f);
    text(&mut b, w, h, w as i64 - m as i64 - rw as i64, m as i64, &l.right, f, fg);
    if let (Some((_, lo, hi)), true) = (&l.bar, n_bar > 0) {
        let y0 = m + row + m;
        let (x0, x1) = (m, w.saturating_sub(m).max(m + 1));
        for x in x0..x1 {
            let c = ((x - x0) * n_bar / (x1 - x0)).min(n_bar - 1);
            for y in y0..y0 + 6 * f {
                b[y * w + x] = first + 2 + c as u8;
            }
        }
        let y = (y0 + 6 * f + m) as i64;
        text(&mut b, w, h, m as i64, y, lo, f, fg);
        let hw = text_width(hi, f);
        text(&mut b, w, h, w as i64 - m as i64 - hw as i64, y, hi, f, fg);
    }
    b
}

/// largeur en pixels d'un texte de la police 5 × 7 agrandie `f` fois (un pixel d'espace entre deux caractères)
fn text_width(s: &str, f: usize) -> usize {
    (6 * s.chars().count()).saturating_sub(1) * f
}

/// Écrit `s` en (x, y) (coin haut gauche), dans la police 5 × 7 agrandie `f` fois ; ce qui sort de l'image est coupé.
fn text(buf: &mut [u8], w: usize, h: usize, x: i64, y: i64, s: &str, f: usize, id: u8) {
    for (n, ch) in s.chars().enumerate() {
        let Some(g) = glyph(ch) else { continue };
        let cx = x + (6 * n * f) as i64;
        for (r, bits) in g.iter().enumerate() {
            for col in 0..5 {
                if bits >> (4 - col) & 1 == 0 {
                    continue;
                }
                for dy in 0..f {
                    for dx in 0..f {
                        let (px, py) = (cx + (col * f + dx) as i64, y + (r * f + dy) as i64);
                        if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                            buf[py as usize * w + px as usize] = id;
                        }
                    }
                }
            }
        }
    }
}

/// Caractère de la police 5 × 7 (sept lignes de cinq bits, le bit fort à gauche) : chiffres, minuscules (les lettres accentuées
/// sans leur accent), quelques majuscules (les autres en minuscules) et ponctuation ; None pour un blanc.
fn glyph(c: char) -> Option<[u8; 7]> {
    let c = match c {
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'à' | 'â' => 'a',
        'î' | 'ï' => 'i',
        'ô' => 'o',
        'ù' | 'û' => 'u',
        'ç' => 'c',
        '−' | '–' => '-',
        '×' => 'x',
        '³' => '3',
        '²' => '2',
        c if c.is_uppercase() && !matches!(c, 'K' | 'P' | 'T' | 'W') => c.to_lowercase().next().unwrap_or(c),
        c => c,
    };
    Some(match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x0E, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '/' => [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        _ => return None,
    })
}

/// Palette (RVB, au plus `max_colors` couleurs) et indice de chaque pixel d'une image RGBA, par coupe médiane sur les couleurs
/// DISTINCTES : la boîte de couleurs la plus étendue (sur une composante) est coupée en deux à la médiane, jusqu'à `max_colors`
/// boîtes ; chaque couleur prend la moyenne de sa boîte, pondérée par les pixels (le fond reste juste). Une couleur rare (le petit
/// point chaud d'un allumage) a sa boîte comme une autre ; avec assez peu de couleurs, chacune a la sienne : l'image est exacte.
fn quantize(rgba: &[u8], max_colors: usize) -> (Vec<u8>, Vec<u8>) {
    let key = |p: &[u8]| (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32;
    let mut keys: Vec<u32> = rgba.chunks_exact(4).map(key).collect();
    keys.sort_unstable();
    // couleurs distinctes et leurs nombres de pixels
    let mut cols: Vec<([u8; 3], u32)> = vec![];
    for k in keys {
        let c = [(k >> 16) as u8, (k >> 8) as u8, k as u8];
        match cols.last_mut() {
            Some((l, n)) if *l == c => *n += 1,
            _ => cols.push((c, 1)),
        }
    }
    // (début, fin, axe, étendue) de chaque boîte
    let extent = |c: &[([u8; 3], u32)]| {
        let (mut lo, mut hi) = ([255u8; 3], [0u8; 3]);
        for (p, _) in c {
            for q in 0..3 {
                lo[q] = lo[q].min(p[q]);
                hi[q] = hi[q].max(p[q]);
            }
        }
        (0..3).map(|q| (q, hi[q].saturating_sub(lo[q]))).fold((0, 0), |a, b| if b.1 > a.1 { b } else { a })
    };
    let mut boxes = vec![];
    if !cols.is_empty() {
        let (axis, e) = extent(&cols);
        boxes.push((0, cols.len(), axis, e));
    }
    while boxes.len() < max_colors {
        let Some(b) = (0..boxes.len()).filter(|&b| boxes[b].3 > 0).fold(None, |a: Option<usize>, b| match a {
            Some(a) if boxes[a].3 >= boxes[b].3 => Some(a),
            _ => Some(b),
        }) else {
            break;
        };
        let (s, e, axis, _) = boxes[b];
        cols[s..e].sort_unstable_by_key(|(p, _)| (p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]));
        let mid = s + (e - s) / 2;
        let ((a1, e1), (a2, e2)) = (extent(&cols[s..mid]), extent(&cols[mid..e]));
        boxes[b] = (s, mid, a1, e1);
        boxes.push((mid, e, a2, e2));
    }
    let mut palette = Vec::with_capacity(boxes.len() * 3);
    let mut index: HashMap<u32, u8> = HashMap::with_capacity(cols.len());
    for (k, &(s, e, _, _)) in boxes.iter().enumerate() {
        let (mut sum, mut n) = ([0u64; 3], 0u64);
        for (p, c) in &cols[s..e] {
            for q in 0..3 {
                sum[q] += p[q] as u64 * *c as u64;
            }
            n += *c as u64;
            index.insert(key(p), k as u8);
        }
        palette.extend((0..3).map(|q| ((sum[q] + n / 2) / n) as u8));
    }
    (palette, rgba.chunks_exact(4).map(|p| index[&key(p)]).collect())
}

/// Ligne brisée d'épaisseur `thick` pixels (couleur d'indice `id`) ; un seul point : un carré.
fn polyline(buf: &mut [u8], w: usize, h: usize, pts: &[[f64; 2]], closed: bool, id: u8, thick: usize) {
    match pts.len() {
        0 => {}
        1 => segment(buf, w, h, pts[0], pts[0], id, thick),
        n => {
            for s in 0..if closed { n } else { n - 1 } {
                segment(buf, w, h, pts[s], pts[(s + 1) % n], id, thick);
            }
        }
    }
}

/// Segment de a à b (pixels), coupé au bord de l'image.
fn segment(buf: &mut [u8], w: usize, h: usize, a: [f64; 2], b: [f64; 2], id: u8, thick: usize) {
    let Some((a, b)) = clip(a, b, [-2.0, -2.0], [w as f64 + 2.0, h as f64 + 2.0]) else { return };
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
    let off = (thick as f64 - 1.0) / 2.0;
    for s in 0..=steps {
        let t = s as f64 / steps as f64;
        let (x0, y0) = ((a[0] + t * dx - off).floor() as i64, (a[1] + t * dy - off).floor() as i64);
        for y in y0.max(0)..(y0 + thick as i64).min(h as i64) {
            for x in x0.max(0)..(x0 + thick as i64).min(w as i64) {
                buf[y as usize * w + x as usize] = id;
            }
        }
    }
}

/// Partie du segment ab dans la boîte [lo, hi] (Liang–Barsky).
fn clip(a: [f64; 2], b: [f64; 2], lo: [f64; 2], hi: [f64; 2]) -> Option<([f64; 2], [f64; 2])> {
    if !(a.iter().chain(&b).all(|v| v.is_finite())) {
        return None;
    }
    let d = [b[0] - a[0], b[1] - a[1]];
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for q in 0..2 {
        for (p, r) in [(-d[q], a[q] - lo[q]), (d[q], hi[q] - a[q])] {
            if p == 0.0 {
                if r < 0.0 {
                    return None;
                }
            } else {
                let t = r / p;
                if p < 0.0 {
                    t0 = t0.max(t);
                } else {
                    t1 = t1.min(t);
                }
            }
        }
    }
    (t0 <= t1).then(|| ([a[0] + t0 * d[0], a[1] + t0 * d[1]], [a[0] + t1 * d[0], a[1] + t1 * d[1]]))
}

/// Cercle (pixels) en ligne brisée fermée : un sommet tous les ~2 pixels.
pub fn circle(c: [f64; 2], r: f64) -> Vec<[f64; 2]> {
    let n = (std::f64::consts::PI * r).ceil().clamp(12.0, 720.0) as usize;
    (0..n)
        .map(|s| {
            let a = std::f64::consts::TAU * s as f64 / n as f64;
            [c[0] + r * a.cos(), c[1] + r * a.sin()]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fluid-sim-video-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// images d'un GIF : (largeur, hauteur, délai, pixels RGB)
    fn decode(path: &Path) -> Vec<(u16, u16, u16, Vec<[u8; 3]>)> {
        let mut o = gif::DecodeOptions::new();
        o.set_color_output(gif::ColorOutput::RGBA);
        let mut d = o.read_info(File::open(path).unwrap()).unwrap();
        let mut v = vec![];
        while let Some(f) = d.read_next_frame().unwrap() {
            v.push((f.width, f.height, f.delay, f.buffer.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect()));
        }
        v
    }

    #[test]
    fn a_video_keeps_few_colours_exact_and_its_strokes_in_their_own_colours() {
        let dir = tmp("exact");
        let path = dir.join("v.gif");
        // 4 × 3 mailles de trois couleurs, agrandies 5 fois ; un trait rouge en travers, un contour vert fermé
        let (nx, ny, k) = (4, 3, 5);
        let cols = [[10u8, 20, 30], [200, 100, 0], [0, 0, 255]];
        let rgba: Vec<u8> = (0..nx * ny)
            .flat_map(|p| {
                let c = cols[p % 3];
                [c[0], c[1], c[2], 255]
            })
            .collect();
        let o = Overlay {
            tints: vec![],
            strokes: vec![
                (vec![[0.0, 7.5], [19.0, 7.5]], false, [255, 0, 0]),
                (vec![[2.0, 2.0], [17.0, 2.0], [17.0, 12.0], [2.0, 12.0]], true, [0, 255, 0]),
            ],
            legend: None,
        };
        let mut v = GifVideo::create(&path, nx * k, ny * k).unwrap();
        v.push(&rgba, nx, ny, k, &o, 4).unwrap();
        v.push(&rgba, nx, ny, k, &Overlay::default(), 12).unwrap();
        assert!(v.push(&rgba, nx + 1, ny, k, &o, 4).is_err(), "taille changée");
        v.finish().unwrap();
        let f = decode(&path);
        assert_eq!(f.iter().map(|f| (f.0, f.1, f.2)).collect::<Vec<_>>(), [(20, 15, 4), (20, 15, 12 + HOLD_CS)]);
        // deuxième image : le champ exact, pixel par pixel (ligne 0 en haut)
        for y in 0..15 {
            for x in 0..20 {
                assert_eq!(f[1].3[y * 20 + x], cols[((y / k) * nx + x / k) % 3], "({x}, {y})");
            }
        }
        // première : les tracés par-dessus, dans leurs couleurs exactes
        assert_eq!(f[0].3[7 * 20 + 10], [255, 0, 0]);
        assert_eq!(f[0].3[2 * 20 + 10], [0, 255, 0]);
        assert_eq!(f[0].3[10 * 20 + 2], [0, 255, 0]);
        assert_eq!(f[0].3[5 * 20 + 10], f[1].3[5 * 20 + 10], "hors des tracés, le champ");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_video_of_many_colours_is_quantized_close_and_an_abandoned_one_is_still_readable() {
        let dir = tmp("quant");
        let path = dir.join("v.gif");
        // dégradé de 64 × 64 couleurs (4096 > 256 ; vert selon la ligne de l'image, 0 en haut) teinté sur la rangée j = 10 de la
        // grille ; vidéo abandonnée sans finish
        let (nx, ny, k) = (64, 64, 2);
        let mut rgba: Vec<u8> = (0..nx * ny).flat_map(|p| [(p % nx * 4) as u8, (p / nx * 4) as u8, 128, 255]).collect();
        // un seul pixel rouge vif (le point chaud d'un allumage) : il garde sa couleur
        rgba[(30 * nx + 30) * 4..(30 * nx + 30) * 4 + 3].copy_from_slice(&[255, 0, 0]);
        let band: Vec<usize> = (0..nx).map(|i| 10 * nx + i).collect();
        let o = Overlay { tints: vec![(band, [255, 255, 255])], strokes: vec![], legend: None };
        {
            let mut v = GifVideo::create(&path, nx * k, ny * k).unwrap();
            v.push(&rgba, nx, ny, k, &o, 4).unwrap();
            v.push(&rgba, nx, ny, k, &o, 4).unwrap();
        }
        let f = decode(&path);
        assert_eq!(f.len(), 2);
        assert_eq!(f[1].2, 4 + HOLD_CS);
        let (mut worst, mut sum) = (0i32, 0i64);
        for row in 0..ny {
            for i in 0..nx {
                let mut want = [(i * 4) as f32, (row * 4) as f32, 128.0];
                if (row, i) == (30, 30) {
                    want = [255.0, 0.0, 0.0];
                }
                if ny - 1 - row == 10 {
                    for c in &mut want {
                        *c = ((1.0 - TINT) * *c + TINT * 255.0).round();
                    }
                }
                let got = f[0].3[(row * k) * nx * k + i * k];
                for q in 0..3 {
                    let d = (got[q] as i32 - want[q] as i32).abs();
                    worst = worst.max(d);
                    sum += d as i64;
                }
                if (row, i) == (30, 30) {
                    assert_eq!(got, [255, 0, 0], "point chaud");
                }
            }
        }
        // (4096 couleurs du dégradé et 65 de plus pour 256 : des boîtes de 4 × 8 valeurs, à 4 près ; NeuQuant : 38 au plus, et le
        // point chaud perdu)
        let mean = sum as f64 / (3 * nx * ny) as f64;
        assert!(worst <= 16 && mean < 4.0, "écart de couleur : au plus {worst}, en moyenne {mean:.2}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_legend_band_holds_the_time_and_an_exact_colour_bar_under_the_field() {
        let dir = tmp("legende");
        let path = dir.join("v.gif");
        // champ gris de 50 × 40 mailles agrandi 10 fois (500 pixels de large : police agrandie deux fois) ; barre de 48 couleurs
        let (nx, ny, k) = (50, 40, 10);
        let rgba: Vec<u8> = (0..nx * ny).flat_map(|_| [90u8, 90, 90, 255]).collect();
        let bar: Vec<[u8; 3]> = (0..LEGEND_COLORS).map(|c| [(c * 5) as u8, 0, 255 - (c * 5) as u8]).collect();
        let legend = Legend { left: "t = 0.125 s".into(), right: "T".into(), bar: Some((bar.clone(), "193".into(), "393 K".into())) };
        let o = Overlay { legend: Some(legend), ..Default::default() };
        let (w, band) = (nx * k, legend_height(nx * k, true));
        assert_eq!(band, 3 * 2 + 7 * 2 + 3 * 2 + 6 * 2 + 3 * 2 + 7 * 2 + 3 * 2);
        let mut v = GifVideo::create(&path, w, ny * k + band).unwrap();
        v.push(&rgba, nx, ny, k, &o, 4).unwrap();
        // sans légende, la taille ne va plus
        assert!(v.push(&rgba, nx, ny, k, &Overlay::default(), 4).is_err());
        v.finish().unwrap();
        let f = decode(&path).remove(0);
        assert_eq!((f.0 as usize, f.1 as usize), (w, ny * k + band));
        let px = |x: usize, y: usize| f.3[y * w + x];
        assert_eq!(px(250, 200), [90, 90, 90], "le champ");
        // barre : rangée du milieu, de gauche à droite, les couleurs exactes dans l'ordre
        let y_bar = ny * k + 6 + 14 + 6 + 6;
        let seen: Vec<[u8; 3]> = (6..w - 6).map(|x| px(x, y_bar)).fold(vec![], |mut s, c| {
            if s.last() != Some(&c) {
                s.push(c);
            }
            s
        });
        assert_eq!(seen, bar);
        // texte blanc sur fond noir : le temps en haut à gauche, la grandeur à droite, les bornes sous la barre
        let white = |x0: usize, x1: usize, y0: usize, y1: usize| (x0..x1).flat_map(|x| (y0..y1).map(move |y| (x, y))).filter(|&(x, y)| px(x, y) == [255, 255, 255]).count();
        let top = ny * k + 6;
        assert!(white(6, 6 + text_width("t = 0.125 s", 2), top, top + 14) > 60);
        assert!(white(w - 6 - 10, w - 6, top, top + 14) >= 10, "« T » à droite");
        let low = y_bar - 6 + 12 + 6;
        assert!(white(6, 60, low, low + 14) > 20 && white(w - 80, w - 6, low, low + 14) > 30, "bornes");
        assert_eq!(px(w / 2, top + 13), [0, 0, 0], "fond noir entre les textes");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_character_of_a_legend_has_a_glyph() {
        // ce qu'écrivent les légendes : temps, grandeurs, unités et nombres
        for s in [
            "t = 0.0125 s",
            "p - 1 atm",
            "T",
            "vitesse (teinte : direction)",
            "masse volumique (log)",
            "vapeur",
            "divergence",
            "vorticite",
            "chaleur degagee (log)",
            "phases",
            "flamme",
            "-1.23e5 Pa",
            "393 K",
            "m/s",
            "kg/m3",
            "W/m3",
            "1/s",
        ] {
            let missing: Vec<char> = s.chars().filter(|&c| c != ' ' && glyph(c).is_none()).collect();
            assert!(missing.is_empty(), "« {s} » : {missing:?}");
        }
        assert_eq!(glyph('é'), glyph('e'));
        assert_eq!(glyph('A'), glyph('a'));
        assert_ne!(glyph('T'), glyph('t'));
    }

    #[test]
    fn segments_are_clipped_to_the_image() {
        let mut buf = vec![0u8; 10 * 10];
        segment(&mut buf, 10, 10, [-1e9, 5.0], [1e9, 5.0], 7, 1);
        assert_eq!(buf.iter().filter(|&&b| b == 7).count(), 10);
        segment(&mut buf, 10, 10, [-50.0, -50.0], [-40.0, 60.0], 8, 2);
        assert!(!buf.contains(&8));
        assert_eq!(clip([f64::NAN, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]), None);
    }
}
