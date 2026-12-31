// tinyasr-cli: standalone transcription CLI for the tinyasr library (zero dependencies).
// Modes: 16 kHz WAV file, video/any-audio via ffmpeg pipe (long files stream), live mic via ffmpeg dshow.
// LLM-chat use: each committed utterance is one flushed stdout line; partials go to stderr.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::collections::VecDeque;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use tinyasr::{Event, Files, Models, Options, Session, Transcription, Word, SAMPLE_RATE, DEFAULT_CONTEXT_SCORE};

fn main() -> std::process::ExitCode {
    winint::install();
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

struct Args {
    model: Option<PathBuf>,
    vad: Option<PathBuf>,
    lang: Option<String>,
    beam: usize,
    out: Option<PathBuf>,
    ts: bool,
    mic: bool,
    device: Option<String>,
    ffmpeg: Option<PathBuf>,
    duration: f64,
    list_devices: bool,
    standby: bool,
    input: Option<PathBuf>,
    help: bool,
    ctx_sources: Vec<String>,
    ctx_phrases: Vec<String>,
}

fn run() -> Result<(), String> {
    let a = parse_args()?;
    if a.help {
        return Ok(());
    }
    if a.list_devices {
        return list_audio_devices(&find_ffmpeg(a.ffmpeg.as_deref())?);
    }
    let (asr, vad_bytes) = load_model_bytes(&a)?;
    let mut models = Models::load(Files { asr: &asr, vad: &vad_bytes })
        .map_err(|e| format!("model load failed: {e}"))?;
    if let Ok(n) = std::thread::available_parallelism() {
        models.set_threads(n.get());
    }
    let langs = models.langs();
    let lang = match a.lang.as_deref() {
        Some(l) => l.to_string(),
        None if langs.len() == 1 => langs[0].to_string(),
        None => return Err(format!("model has several languages, pick one with -l: {}", langs.join(", "))),
    };

    if a.mic {
        mic_loop(&models, &lang, &a)
    } else {
        file_loop(&models, &lang, &a)
    }
}

fn parse_args() -> Result<Args, String> {
    let mut r = Args {
        model: None, vad: None, lang: None, beam: 0, out: None, ts: false,
        mic: false, device: None, ffmpeg: None, duration: 0.0, list_devices: false, standby: false, input: None, help: false,
        ctx_sources: vec![], ctx_phrases: vec![],
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let s = args[i].clone();
        let val = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| format!("{s} needs a value"))
        };
        match s.as_str() {
            "-m" | "--model" => r.model = Some(PathBuf::from(val(&mut i)?)),
            "-v" | "--vad" => r.vad = Some(PathBuf::from(val(&mut i)?)),
            "-l" | "--lang" => r.lang = Some(val(&mut i)?),
            "-b" | "--beam" => r.beam = val(&mut i)?.parse().map_err(|_| "beam must be a number")?,
            "-o" | "--output" => r.out = Some(PathBuf::from(val(&mut i)?)),
            "-d" | "--device" => r.device = Some(val(&mut i)?),
            "-C" | "--context" => r.ctx_sources.push(val(&mut i)?),
            "-P" | "--phrases" => r.ctx_phrases.push(val(&mut i)?),
            "-F" | "--ffmpeg" => r.ffmpeg = Some(PathBuf::from(val(&mut i)?)),
            "-D" | "--duration" => r.duration = val(&mut i)?.parse().map_err(|_| "duration must be a number")?,
            "--ts" => r.ts = true,
            "--mic" => r.mic = true,
            "--list-devices" => r.list_devices = true,
            "--standby" => r.standby = true,
            "-h" | "--help" => {
                print!("{HELP}");
                r.help = true;
                return Ok(r);
            }
            t if t.starts_with('-') => return Err(format!("unknown option {t}")),
            _ => {
                if r.input.is_some() {
                    return Err("only one input allowed".into());
                }
                r.input = Some(PathBuf::from(&s));
            }
        }
        i += 1;
    }
    Ok(r)
}

const HELP: &str = "\
Usage: tinyasr-cli [options] <audio|video file>      transcribe a file (long files stream)
       tinyasr-cli --mic [options]                   live microphone transcription
       tinyasr-cli --list-devices                    list dshow audio input devices

Self-contained: zh + en models embedded (en-es-it-pt bundle for -l en*). ffmpeg NOT bundled — needed for --mic / video / non-16k input;
searched in: -F arg, exe dir, cwd, $FFMPEG_PATH, PATH. Missing ffmpeg = refuse and exit.

  -m, --model <p>    override ASR model (.tzf/.tzf.gz) — pair with -v
  -v, --vad <p>      override Silero VAD (.onnx/.onnx.gz)
  -l, --lang <code>  one language code (required if the model has several)
  -b, --beam <n>     beam width (default 4; 1 = greedy, fastest)
  -C, --context <t>   raw text source for context biasing (repeatable)
  -P, --phrases <p>   comma-separated phrases for context biasing (repeatable)
  -o, --output <p>   write text to file (default stdout)
      --ts           prefix each sentence with [start-end] seconds
  -d, --device <n>   mic device name (default: auto-pick, see --list-devices)
  -F, --ffmpeg <p>   ffmpeg binary
  -D, --duration <s> stop after s seconds of audio (0 = unlimited)
      --list-devices list dshow audio devices and exit
      --standby      with --mic: resident standby (mic+model hot, 5 s pre-roll);
                     host sends 'rec' on stdin to go live, 'stop' to exit
Ctrl+C interrupts: file mode stops; mic mode finalizes and exits. Mic mode also stops on a 'stop' line on stdin.
LLM-chat pipeline: committed utterances = one flushed stdout line each; stderr carries in-place [lvl N] + partial status lines.
Non-WAV input is decoded by ffmpeg to 16 kHz mono; WAV must already be 16 kHz mono PCM.
";

fn find_ffmpeg(p: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = p {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("-F: {} is not a file", p.display()));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let c = dir.join("ffmpeg.exe");
            if c.is_file() {
                return Ok(c);
            }
        }
    }
    let cwd = std::env::current_dir().map(|d| d.join("ffmpeg.exe")).ok().filter(|c| c.is_file());
    if let Some(c) = cwd {
        return Ok(c);
    }
    if let Ok(e) = std::env::var("FFMPEG_PATH") {
        if !e.is_empty() && Path::new(&e).is_file() {
            return Ok(PathBuf::from(e));
        }
    }
    if let Some(c) = find_in_path() {
        return Ok(c);
    }
    Err("ffmpeg not found: put ffmpeg.exe next to this exe or in cwd, set FFMPEG_PATH, or pass -F <path>".into())
}

fn find_in_path() -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&paths) {
        let c = dir.join("ffmpeg.exe");
        if c.is_file() {
            return Some(c);
        }
    }
    None
}

fn spawn_ffmpeg(ffmpeg: &Path, args: &[&str]) -> Result<std::process::Child, String> {
    Command::new(ffmpeg)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run ffmpeg {}: {e} (pass --ffmpeg)", ffmpeg.display()))
}

fn list_audio_devices(ffmpeg: &Path) -> Result<(), String> {
    let mut c = spawn_ffmpeg(
        ffmpeg,
        &["-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
    )?;
    let mut err = String::new();
    if let Some(mut se) = c.stderr.take() {
        let _ = se.read_to_string(&mut err);
    }
    let _ = c.wait();
    let mut found = false;
    for line in err.lines() {
        if !line.contains("(audio)") {
            continue;
        }
        let parts: Vec<&str> = line.split('"').collect();
        if parts.len() >= 2 {
            println!("{}", parts[1]);
            found = true;
        }
    }
    if !found {
        eprintln!("(no dshow audio devices found)");
    }
    Ok(())
}

fn pick_device(cands: &[String], want: Option<&str>) -> Result<String, String> {
    if let Some(w) = want {
        return Ok(w.to_string());
    }
    let pref = ["麦克风", "Mic", "MIC", "Micro"];
    for c in cands {
        if pref.iter().any(|p| c.contains(p)) {
            return Ok(c.clone());
        }
    }
    cands.first().cloned().ok_or_else(|| "no dshow audio devices; pass -d".to_string())
}

fn dshow_device_names(ffmpeg: &Path) -> Result<Vec<String>, String> {
    let mut c = spawn_ffmpeg(
        ffmpeg,
        &["-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
    )?;
    let mut err = String::new();
    if let Some(mut se) = c.stderr.take() {
        let _ = se.read_to_string(&mut err);
    }
    let _ = c.wait();
    let mut out = Vec::new();
    for line in err.lines().filter(|l| l.contains("(audio)")) {
        let parts: Vec<&str> = line.split('"').collect();
        if parts.len() >= 2 {
            out.push(parts[1].to_string());
        }
    }
    Ok(out)
}

// ---------- output ----------

struct Out {
    f: Option<File>,
    ts: bool,
}

impl Out {
    fn new(a: &Args) -> Result<Self, String> {
        let f = match a.out.as_deref() {
            Some(p) => Some(File::create(p).map_err(|e| format!("cannot create {}: {e}", p.display()))?),
            None => None,
        };
        Ok(Self { f, ts: a.ts })
    }
    fn line(&mut self, s: &str) {
        match &mut self.f {
            Some(f) => {
                let _ = writeln!(f, "{s}");
            }
            None => println!("{s}"),
        }
    }
    fn sentence(&mut self, ws: &[Word]) {
        let mut line = String::new();
        for (k, w) in ws.iter().enumerate() {
            if k > 0 && !w.join {
                line.push(' ');
            }
            line.push_str(&w.text);
        }
        if self.ts && !ws.is_empty() {
            line = format!("[{:.2}-{:.2}] {}", ws[0].start, ws[ws.len() - 1].end, line);
        }
        self.line(&line);
    }
}

// ---------- file mode ----------

fn file_loop(models: &Models, lang: &str, a: &Args) -> Result<(), String> {
    let input = a.input.as_ref().ok_or_else(|| "usage: tinyasr-cli [options] <file> (or --mic)".to_string())?;
    let mut out = Out::new(a)?;
    // fast path: 16 kHz PCM WAV already
    if let Ok(pcm) = read_wav(input) {
        let mut tr = Transcription::new(models, lang, beam(a))?;
        apply_ctx_tr(&mut tr, &a);
        tr.push(&pcm);
        tr.finish();
        for piece in tr {
            out.sentence(&piece);
        }
        return Ok(());
    }
    // stream path: ffmpeg decodes anything (video included) to 16 kHz mono f32
    let ffmpeg = find_ffmpeg(a.ffmpeg.as_deref())?;
    let mut child = spawn_ffmpeg(
        &ffmpeg,
        &[
            "-hide_banner", "-loglevel", "error", "-i",
            &input.display().to_string(), "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1",
        ],
    )?;
    let stdout = child.stdout.take().ok_or("no stdout from ffmpeg")?;
    let mut reader = stdout;
    let mut tr = Transcription::new(models, lang, beam(a))?;
    apply_ctx_tr(&mut tr, &a);
    let t0 = Instant::now();
    let mut buf = vec![0f32; 4000]; // 0.25 s
    let mut pushed = 0.0f64;
    let mut last_prog = 0.0f64;
    'feed: loop {
        if winint::STOP.load(Ordering::SeqCst) || (a.duration > 0.0 && pushed >= a.duration) {
            break 'feed;
        }
        let raw = read_f32_chunk(&mut reader, &mut buf)?;
        if raw == 0 {
            break 'feed;
        }
        tr.push(&buf[..raw]);
        pushed += raw as f64 / SAMPLE_RATE as f64;
        while let Some(piece) = tr.next() {
            out.sentence(&piece);
        }
        if pushed - last_prog >= 30.0 {
            last_prog = pushed;
            eprintln!("\r[transcribing] {pushed:.0}s audio, decoded to {:.0}s ({:.1}s wall)", tr.position(), t0.elapsed().as_secs_f64());
        }
    }
    tr.finish();
    while let Some(piece) = tr.next() {
        out.sentence(&piece);
    }
    eprintln!();
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

fn split_phrases(v: &[String]) -> Vec<&str> {
    v.iter().flat_map(|s| s.split(',')).map(str::trim).filter(|s| !s.is_empty()).collect()
}

fn apply_ctx_tr(tr: &mut Transcription, a: &Args) {
    let ph = split_phrases(&a.ctx_phrases);
    if !ph.is_empty() {
        tr.set_context_phrases(&ph, DEFAULT_CONTEXT_SCORE);
    }
    if !a.ctx_sources.is_empty() {
        let src: Vec<(&str, f32)> = a.ctx_sources.iter().map(|s| (s.as_str(), 1.0)).collect();
        tr.set_context(&src, DEFAULT_CONTEXT_SCORE);
    }
}

fn apply_ctx_ses(ses: &mut Session, a: &Args) {
    let mut src: Vec<(&str, f32)> = a.ctx_sources.iter().map(|s| (s.as_str(), 1.0)).collect();
    src.extend(split_phrases(&a.ctx_phrases).into_iter().map(|p| (p, 1.0)));
    if !src.is_empty() {
        ses.set_context(&src, DEFAULT_CONTEXT_SCORE);
    }
}

fn beam(a: &Args) -> usize {
    if a.beam > 0 {
        a.beam
    } else {
        tinyasr::DEFAULT_BEAM
    }
}

fn feed_events(events: Vec<Event>, partial: &mut String, out: &mut Out) {
    for e in events {
        match e {
            Event::Commit(ws) => {
                partial.clear();
                out.sentence(&ws);
            }
            Event::Partial { open, tail } => {
                partial.clear();
                for w in open.iter().chain(tail.iter()) {
                    if !partial.is_empty() && !w.join {
                        partial.push(' ');
                    }
                    partial.push_str(&w.text);
                }
            }
            Event::Eou { .. } | Event::Replace(_) => {}
        }
    }
}

// ---------- mic mode ----------

fn mic_loop(models: &Models, lang: &str, a: &Args) -> Result<(), String> {
    // A spawned child never receives Ctrl+C on Windows; the host stops us by
    // writing a "stop" line on stdin. Same STOP flag, same graceful finalize.
    // "rec" wakes a standby instance into live mode.
    let live = Arc::new(AtomicBool::new(false));
    let live_th = live.clone();
    std::thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::stdin().lock().lines() {
            match line.as_deref().unwrap_or("").trim() {
                "stop" => {
                    winint::STOP.store(true, Ordering::SeqCst);
                    break;
                }
                "rec" => live_th.store(true, Ordering::SeqCst),
                _ => {}
            }
        }
    });
    let ffmpeg = find_ffmpeg(a.ffmpeg.as_deref())?;
    let cands = dshow_device_names(&ffmpeg)?;
    let dev = pick_device(&cands, a.device.as_deref())?;
    eprintln!("[mic] device: {dev}");
    let mut child = spawn_ffmpeg(
        &ffmpeg,
        &[
            "-hide_banner", "-loglevel", "error", "-f", "dshow",
            "-i", &format!("audio={dev}"), "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1",
        ],
    )?;
    let stdout = child.stdout.take().ok_or("no stdout from ffmpeg")?;
    // 并发排空：Session::new（解压+加载模型）耗时秒级，期间 ffmpeg 已在采集；
    // 管道缓冲小会溢出丢帧——开头几秒说话直接丢。先收进内存，模型就绪后再喂。
    let (tx, rx) = std::sync::mpsc::channel::<Vec<f32>>();
    std::thread::spawn(move || {
        let mut r = stdout;
        let mut b = vec![0f32; 4000]; // 0.25 s
        loop {
            match read_f32_chunk(&mut r, &mut b) {
                Ok(0) | Err(_) => break,
                Ok(n) => if tx.send(b[..n].to_vec()).is_err() { break; },
            }
        }
    });

    let mut opt = Options::default();
    opt.beam = beam(a);
    let mut ses = Session::new(models, lang, opt).map_err(|e| format!("session failed: {e}"))?;
    apply_ctx_ses(&mut ses, &a);
    let mut out = Out::new(a)?;
    let t0 = Instant::now();
    let mut partial = String::new();

    if a.standby {
        // 常驻待命：麦克风+模型已热。音频进 5 s 滚动缓冲不识别；stdin "rec" 转直播，
        // 先喂缓冲再走常规循环——按键前开始说的话也保住。
        eprintln!("[standby] ready");
        let cap = (SAMPLE_RATE * 5) as usize;
        let mut ring: VecDeque<f32> = VecDeque::with_capacity(cap);
        loop {
            if winint::STOP.load(Ordering::SeqCst) {
                let _ = child.kill();
                let _ = child.wait();
                return Ok(()); // 待命中止：静默退出，无 commit
            }
            let Ok(buf) = rx.recv() else {
                eprintln!("[mic] capture ended");
                let _ = child.kill();
                let _ = child.wait();
                return Ok(());
            };
            for &s in &buf {
                if ring.len() == cap {
                    ring.pop_front();
                }
                ring.push_back(s);
            }
            // 音量条锚定麦克风真实状态：待命期也发 [lvl]（16Hz 分段），宿主只更新条不碰输入框
            for sub in buf.chunks(1000) {
                let ms: f64 = sub.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / sub.len() as f64;
                eprint!("\r\x1b[K[lvl {}]", ((ms.sqrt() * 100.0) as u32).min(100));
            }
            if live.load(Ordering::SeqCst) {
                break;
            }
        }
        let all: Vec<f32> = ring.into_iter().collect();
        for c in all.chunks(4000) {
            feed_events(ses.push(c), &mut partial, &mut out);
        }
    }

    'feed: loop {
        if winint::STOP.load(Ordering::SeqCst) || (a.duration > 0.0 && t0.elapsed().as_secs_f64() >= a.duration) {
            break 'feed;
        }
        let Ok(buf) = rx.recv() else {
            eprintln!("[mic] capture ended");
            break 'feed;
        };
        feed_events(ses.push(&buf), &mut partial, &mut out);
        // 音量条 16Hz 分段刷新（用户裁决：面板及时响应）：每 1000 样本发一次 [lvl]＋当前 partial；
        // 识别喂入粒度不变（4000/次），打印频率与录音功能解耦
        for sub in buf.chunks(1000) {
            let ms: f64 = sub.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / sub.len() as f64;
            let lvl = ((ms.sqrt() * 100.0) as u32).min(100);
            eprint!("\r\x1b[K[lvl {lvl}] {partial}");
        }
    }
    eprint!("\r\x1b[K");
    for e in ses.finish() {
        match e {
            Event::Commit(ws) => out.sentence(&ws),
            Event::Replace(ws) => out.sentence(&ws),
            _ => {}
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

fn read_f32_chunk<R: Read>(r: &mut R, buf: &mut [f32]) -> Result<usize, String> {
    let mut bytes = vec![0u8; buf.len() * 4];
    let mut off = 0usize;
    while off < bytes.len() {
        match r.read(&mut bytes[off..]) {
            Ok(0) => break,
            Ok(n) => off += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("capture read failed: {e}")),
        }
    }
    let full = off / 4; // trailing partial frame is dropped
    for i in 0..full {
        buf[i] = f32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]);
    }
    Ok(full)
}

// ---------- models ----------

// Embedded models (TelegramMessenger/TinyASR @7a22af6) so the exe is self-contained.
// models/ is gitignored: run scripts/fetch-models.ps1 first (see README).
const EMBEDDED_TZF: &[u8] = include_bytes!("../../models/zh.tzf.gz");
const EMBEDDED_VAD: &[u8] = include_bytes!("../../models/silero_vad.onnx.gz");
// TinyASR ships one language group per model; -l en* picks the en bundle (en-es-it-pt).
const EMBEDDED_TZF_EN: &[u8] = include_bytes!("../../models/en-es-it-pt.tzf.gz");

fn load_model_bytes(a: &Args) -> Result<(Vec<u8>, Vec<u8>), String> {
    match (&a.model, &a.vad) {
        (Some(m), Some(v)) => Ok((read_maybe_gz(m)?, read_maybe_gz(v)?)),
        (None, None) => {
            let tzf = if a.lang.as_deref().is_some_and(|l| l.starts_with("en")) {
                EMBEDDED_TZF_EN
            } else {
                EMBEDDED_TZF
            };
            Ok((gunzip(tzf)?, gunzip(EMBEDDED_VAD)?))
        }
        _ => Err("pass -m and -v together, or neither (embedded model used)".into()),
    }
}

// ---------- io helpers ----------

fn read_maybe_gz(p: &Path) -> Result<Vec<u8>, String> {
    let raw = std::fs::read(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    if raw.len() > 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        gunzip(&raw).map_err(|e| format!("bad gzip {}: {e}", p.display()))
    } else {
        Ok(raw)
    }
}

fn read_wav(p: &Path) -> Result<Vec<f32>, String> {
    let b = std::fs::read(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(format!("{} is not a RIFF/WAVE file", p.display()));
    }
    let mut fmt: u16 = 1;
    let mut ch = 0u16;
    let mut rate = 0u32;
    let mut bits = 0u16;
    let mut data: &[u8] = &[];
    let mut i = 12usize;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let sz = le_u32(&b[i + 4..i + 8]) as usize;
        let end = (i + 8 + sz).min(b.len());
        if id == b"fmt " && sz >= 16 {
            fmt = le_u16(&b[i + 8..i + 10]);
            ch = le_u16(&b[i + 10..i + 12]);
            rate = le_u32(&b[i + 12..i + 16]);
            bits = le_u16(&b[i + 22..i + 24]);
        } else if id == b"data" {
            data = &b[i + 8..end];
        }
        i += 8 + sz + (sz & 1);
    }
    if ch == 0 || rate == 0 {
        return Err("wav has no fmt chunk".into());
    }
    if rate != SAMPLE_RATE {
        return Err(format!("sample rate {rate} Hz (need {SAMPLE_RATE})"));
    }
    let bytes = match (fmt, bits) {
        (1, 8) | (1, 16) | (1, 24) | (1, 32) | (3, 32) => data,
        (f, bi) => return Err(format!("unsupported wav: format {f} {bi}-bit")),
    };
    let stride = (bits as usize + 7) / 8 * ch as usize;
    let mut out = Vec::with_capacity(bytes.len() / stride.max(1));
    let mut c = 0usize;
    while c + stride <= bytes.len() {
        let mut acc = 0.0f32;
        for k in 0..ch as usize {
            let s = &bytes[c + k * (bits as usize / 8)..][..(bits as usize + 7) / 8];
            acc += match (fmt, bits) {
                (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                (1, 16) => le_i16(s) as f32 / 32768.0,
                (1, 24) => {
                    let v = (s[0] as i32) | (s[1] as i32) << 8 | (s[2] as i32) << 16;
                    (if v & 0x800000 != 0 { v | !0xffffff } else { v }) as f32 / 8388608.0
                }
                (1, 32) => le_i32(s) as f32 / 2147483648.0,
                _ => f32::from_bits(le_u32(s)),
            };
        }
        out.push(acc / ch as f32);
        c += stride;
    }
    if out.is_empty() {
        return Err("wav contains no audio".into());
    }
    Ok(out)
}

fn le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn le_i16(b: &[u8]) -> i16 {
    i16::from_le_bytes([b[0], b[1]])
}
fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
fn le_i32(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

// ---------- Ctrl+C ----------

#[cfg(windows)]
mod winint {
    use std::sync::atomic::AtomicBool;
    pub static STOP: AtomicBool = AtomicBool::new(false);
    type Handler = unsafe extern "system" fn(u32, *mut std::ffi::c_void) -> i32;
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(h: Option<Handler>, add: i32) -> i32;
    }
    unsafe extern "system" fn h(t: u32, _: *mut std::ffi::c_void) -> i32 {
        if t == 0 || t == 2 {
            // CTRL_C_EVENT / CTRL_BREAK_EVENT: first press asks to stop, second exits hard
            use std::sync::atomic::Ordering;
            if STOP.swap(true, Ordering::SeqCst) {
                std::process::exit(130);
            }
            return 1;
        }
        0
    }
    pub fn install() {
        unsafe {
            SetConsoleCtrlHandler(Some(h), 1);
        }
    }
}

#[cfg(not(windows))]
mod winint {
    use std::sync::atomic::AtomicBool;
    pub static STOP: AtomicBool = AtomicBool::new(false);
    pub fn install() {}
}

// ---------- minimal gzip/DEFLATE (RFC 1951/1952), CRC32 checked ----------

fn gunzip(g: &[u8]) -> Result<Vec<u8>, String> {
    if g.len() < 18 || g[0] != 0x1f || g[1] != 0x8b || g[2] != 8 {
        return Err("not gzip".into());
    }
    let flags = g[3];
    let mut i = 10usize;
    if flags & 4 != 0 {
        let x = le_u16(&g[i..i + 2]) as usize;
        i += 2 + x;
    }
    if flags & 8 != 0 {
        while g.get(i).copied().unwrap_or(0) != 0 {
            i += 1;
        }
        i += 1;
    }
    if flags & 16 != 0 {
        while g.get(i).copied().unwrap_or(0) != 0 {
            i += 1;
        }
        i += 1;
    }
    if flags & 2 != 0 {
        i += 2;
    }
    let out = inflate(&g[i..])?;
    let want_crc = le_u32(&g[g.len() - 8..]);
    let got = crc32(&out);
    if got != want_crc {
        return Err(format!("CRC mismatch (got {got:#010x}, want {want_crc:#010x})"));
    }
    Ok(out)
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];
const CL_ORDER: [u8; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

struct Bits<'a> {
    d: &'a [u8],
    p: usize,
    acc: u32,
    n: u32,
}

impl<'a> Bits<'a> {
    fn take(&mut self, k: u32) -> Option<u32> {
        while self.n < k {
            if self.p >= self.d.len() {
                return None;
            }
            self.acc |= (self.d[self.p] as u32) << self.n;
            self.p += 1;
            self.n += 8;
        }
        let v = if k == 32 { self.acc } else { self.acc & ((1u32 << k) - 1) };
        self.acc >>= k;
        self.n -= k;
        Some(v)
    }
    fn align(&mut self) {
        self.acc = 0;
        self.n = 0;
    }
}

fn huff(lens: &[u8]) -> (Vec<u16>, Vec<u16>) {
    let mut counts = vec![0u16; 16];
    for &l in lens {
        counts[l as usize] += 1;
    }
    counts[0] = 0;
    let mut offs = vec![0u16; 16];
    for i in 1..16 {
        offs[i] = offs[i - 1] + counts[i - 1];
    }
    let mut syms = vec![0u16; lens.len()];
    for (i, &l) in lens.iter().enumerate() {
        if l > 0 {
            syms[offs[l as usize] as usize] = i as u16;
            offs[l as usize] += 1;
        }
    }
    (counts, syms)
}

fn huff_sym(r: &mut Bits, counts: &[u16], syms: &[u16]) -> Option<u16> {
    let (mut code, mut first, mut idx) = (0i32, 0i32, 0i32);
    for len in 1..=15usize {
        code |= r.take(1)? as i32;
        let cnt = counts[len] as i32;
        if code - first < cnt {
            return Some(syms[(idx + code - first) as usize]);
        }
        idx += cnt;
        first = (first + cnt) << 1;
        code <<= 1;
    }
    None
}

fn inflate(d: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = Bits { d, p: 0, acc: 0, n: 0 };
    let mut out: Vec<u8> = Vec::new();
    loop {
        let final_block = r.take(1).ok_or("truncated deflate")?;
        let typ = r.take(2).ok_or("truncated deflate")?;
        match typ {
            0 => {
                r.align();
                if r.p + 4 > r.d.len() {
                    return Err("truncated stored block".into());
                }
                let len = u16::from_le_bytes([r.d[r.p], r.d[r.p + 1]]) as usize;
                r.p += 4;
                if r.p + len > r.d.len() {
                    return Err("truncated stored data".into());
                }
                out.extend_from_slice(&r.d[r.p..r.p + len]);
                r.p += len;
            }
            1 | 2 => {
                let (lc, ls, dc, ds) = if typ == 1 {
                    let mut l = vec![0u8; 288];
                    for (i, v) in l.iter_mut().enumerate() {
                        *v = if i < 144 {
                            8
                        } else if i < 256 {
                            9
                        } else if i < 280 {
                            7
                        } else {
                            8
                        };
                    }
                    {
                        let (lc, ls) = huff(&l);
                        let (dc, ds) = huff(&[5u8; 30]);
                        (lc, ls, dc, ds)
                    }
                } else {
                    let hlit = r.take(5).ok_or("bad hlit")? as usize + 257;
                    let hdist = r.take(5).ok_or("bad hdist")? as usize + 1;
                    let hclen = r.take(4).ok_or("bad hclen")? as usize + 4;
                    let mut cl = [0u8; 19];
                    for k in 0..hclen {
                        cl[CL_ORDER[k] as usize] = r.take(3).ok_or("bad clen")? as u8;
                    }
                    let (cc, cs) = huff(&cl);
                    let mut lens: Vec<u8> = Vec::with_capacity(hlit + hdist);
                    while lens.len() < hlit + hdist {
                        let s = huff_sym(&mut r, &cc, &cs).ok_or("bad code length")?;
                        match s {
                            0..=15 => lens.push(s as u8),
                            16 => {
                                let prev = *lens.last().ok_or("repeat with no prev")?;
                                let n = 3 + r.take(2).ok_or("bad repeat")? as usize;
                                for _ in 0..n {
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let n = 3 + r.take(3).ok_or("bad repeat")? as usize;
                                for _ in 0..n {
                                    lens.push(0);
                                }
                            }
                            _ => {
                                let n = 11 + r.take(7).ok_or("bad repeat")? as usize;
                                for _ in 0..n {
                                    lens.push(0);
                                }
                            }
                        }
                    }
                    if lens.len() > hlit + hdist {
                        return Err("too many code lengths".into());
                    }
                    {
                        let (lc, ls) = huff(&lens[..hlit]);
                        let (dc, ds) = huff(&lens[hlit..hlit + hdist]);
                        (lc, ls, dc, ds)
                    }
                };
                loop {
                    let s = huff_sym(&mut r, &lc, &ls).ok_or("bad lit/len")?;
                    if s < 256 {
                        out.push(s as u8);
                    } else if s == 256 {
                        break;
                    } else {
                        let li = (s - 257) as usize;
                        if li >= LEN_BASE.len() {
                            return Err("bad length symbol".into());
                        }
                        let len = LEN_BASE[li] as usize + r.take(LEN_EXTRA[li]).ok_or("bad len extra")? as usize;
                        let di = huff_sym(&mut r, &dc, &ds).ok_or("bad dist")? as usize;
                        if di >= DIST_BASE.len() {
                            return Err("bad distance symbol".into());
                        }
                        let dist =
                            DIST_BASE[di] as usize + r.take(DIST_EXTRA[di]).ok_or("bad dist extra")? as usize;
                        if dist > out.len() {
                            return Err("distance beyond output".into());
                        }
                        let src = out.len() - dist;
                        for k in 0..len {
                            let v = out[src + k];
                            out.push(v);
                        }
                    }
                }
            }
            _ => return Err("bad deflate block type".into()),
        }
        if final_block == 1 {
            break;
        }
    }
    r.align();
    Ok(out)
}

fn crc32(d: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in d {
        crc ^= b as u32;
        for _ in 0..8 {
            let m = crc & 1;
            crc >>= 1;
            if m == 1 {
                crc ^= 0xedb8_8320;
            }
        }
    }
    !crc
}