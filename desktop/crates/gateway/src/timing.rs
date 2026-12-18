//! Synthetic diagnostics only. Capture numeric boundaries on the serving
//! thread. The optional private file writer never sees a socket or message.

use super::{Input, Timing, RATE};
use std::{
    io::Write,
    sync::mpsc::{sync_channel, SyncSender},
    time::Duration,
};
use tokio::time::Instant;

#[derive(Default)]
pub(super) struct Ingress {
    first: Option<Instant>,
    last: Option<Instant>,
    gap: Duration,
    samples: usize,
    pass: usize,
    partial: usize,
}

pub(super) struct Snapshot {
    first: Instant,
    last: Instant,
    gap: Duration,
    samples: usize,
    new_samples: usize,
}

impl Ingress {
    pub(super) fn arrive(&mut self, now: Instant) {
        self.first.get_or_insert(now);
        if let Some(previous) = self.last.replace(now) {
            self.gap = self.gap.max(now - previous);
        }
    }

    // Freeze the observed input at model admission. Frames collected by
    // drain() during this pass belong to the *next* observation.
    pub(super) fn snapshot(&mut self, samples: usize) -> Snapshot {
        self.pass += 1;
        Snapshot {
            first: self.first.expect("decode requires PCM"),
            last: self.last.expect("decode requires PCM"),
            gap: std::mem::take(&mut self.gap),
            samples,
            new_samples: samples - std::mem::replace(&mut self.samples, samples),
        }
    }
}

#[derive(serde::Serialize)]
pub(super) struct Row {
    socket: u64,
    segment: u64,
    pass: usize,
    partial: usize,
    first_pcm_ms: f64,
    last_pcm_ms: f64,
    max_gap_ms: f64,
    eligible_ms: f64,
    lock_ms: f64,
    spawn_ms: f64,
    queue_ms: f64,
    age_ms: f64,
    decode_ms: f64,
    join_ms: f64,
    send_ms: f64,
    end_ms: f64,
    samples: usize,
    new_samples: usize,
    eligible_samples: usize,
    lock_samples: usize,
    pending_samples: usize,
    pending_ms: usize,
    stale: u8,
    superseded: u8,
    blank: u8,
    done: u8,
    sent: u8,
}

impl Timing {
    pub(super) fn record(&self, input: &mut Input, sent: bool, end: Instant) -> Row {
        let ms = |start: Instant, stop: Instant| (stop - start).as_micros() as f64 / 1000.;
        let pcm = &self.snapshot;
        let partial = if sent && !self.done && !self.blank {
            input.timing.partial += 1;
            input.timing.partial
        } else {
            0
        };
        Row {
            socket: self.socket_id,
            segment: input.completed + 1,
            pass: input.timing.pass,
            partial,
            first_pcm_ms: ms(self.opened, pcm.first),
            last_pcm_ms: ms(self.opened, pcm.last),
            max_gap_ms: pcm.gap.as_micros() as f64 / 1000.,
            eligible_ms: ms(self.opened, self.eligible),
            lock_ms: ms(self.eligible, self.acquired),
            spawn_ms: ms(self.queued, self.started),
            queue_ms: ms(self.eligible, self.started),
            age_ms: ms(pcm.last, self.started),
            decode_ms: ms(self.started, self.finished),
            join_ms: ms(self.finished, self.joined),
            send_ms: if sent { ms(self.joined, end) } else { 0. },
            end_ms: ms(self.opened, end),
            samples: pcm.samples,
            new_samples: pcm.new_samples,
            eligible_samples: self.eligible_samples,
            lock_samples: pcm.samples - self.eligible_samples,
            pending_samples: input.pending.len(),
            pending_ms: input.pending.len() * 1000 / RATE,
            stale: u8::from(!self.done && input.pending.len() > RATE / 2),
            superseded: u8::from(!self.done && input.committed()),
            blank: u8::from(self.blank),
            done: u8::from(self.done),
            sent: u8::from(sent),
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct Output(Option<SyncSender<Row>>);

impl Output {
    pub(super) fn load() -> Result<Self, String> {
        match std::env::var_os("RT_ASR_TIMING_FILE") {
            None => Ok(Self::default()),
            Some(path) => Self::file(std::path::Path::new(&path)),
        }
    }

    #[cfg(unix)]
    pub(super) fn file(path: &std::path::Path) -> Result<Self, String> {
        use std::os::unix::fs::OpenOptionsExt;
        if !path.is_absolute() {
            return Err("RT_ASR_TIMING_FILE must be absolute.".into());
        }
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(path)
            .map_err(|_| "Cannot create a private ASR diagnostic file.")?;
        let (tx, rx) = sync_channel::<Row>(128);
        std::thread::Builder::new()
            .name("asr-timing".into())
            .spawn(move || {
                let end = std::time::Instant::now() + Duration::from_secs(3600);
                for _ in 0..32_768 {
                    let Some(left) = end.checked_duration_since(std::time::Instant::now()) else {
                        break;
                    };
                    let Ok(row) = rx.recv_timeout(left) else {
                        break;
                    };
                    if write_row(&mut file, &row).is_err() {
                        break;
                    }
                }
            })
            .map_err(|_| "Could not start ASR diagnostic writer.")?;
        Ok(Self(Some(tx)))
    }

    #[cfg(not(unix))]
    fn file(_: &std::path::Path) -> Result<Self, String> {
        Err("Private ASR diagnostics require Unix.".into())
    }

    pub(super) fn report(&self, timing: Timing, input: &mut Input, sent: bool) {
        let row = timing.record(input, sent, Instant::now());
        if let Some(tx) = &self.0 {
            // A stalled diagnostic sink must never backpressure recognition.
            // Gaps in pass numbers invalidate a comparison.
            let _ = tx.try_send(row);
        } else {
            let _ = write_row(&mut std::io::stderr().lock(), &row);
        }
    }
}

fn write_row(out: &mut impl Write, row: &Row) -> std::io::Result<()> {
    let mut bytes = serde_json::to_vec(row)?;
    bytes.push(b'\n');
    out.write_all(&bytes)
}
