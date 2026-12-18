//! Pull the planner response directly into HTTP without a read-ahead queue.
//! A separate watchdog must remain runnable even when the client stops reading.
use axum::body::{Body, Bytes};
use futures_util::{stream::BoxStream, Stream, StreamExt};
use std::{
    io,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll, Waker},
};
use tokio::{sync::OwnedSemaphorePermit, task::JoinHandle, time::Instant};

const MAX_BYTES: usize = 4 * 1024 * 1024;
type Source = BoxStream<'static, reqwest::Result<Bytes>>;

struct Active {
    source: Source,
    _permit: OwnedSemaphorePermit,
    reader: Option<Waker>,
}

struct Relay {
    active: Arc<Mutex<Option<Active>>>,
    alarm: JoinHandle<()>,
    deadline: Instant,
    remaining: usize,
    done: bool,
}

pub(super) fn body(
    response: reqwest::Response,
    permit: OwnedSemaphorePermit,
    deadline: Instant,
) -> Body {
    Body::from_stream(Relay::new(
        response.bytes_stream().boxed(),
        permit,
        deadline,
    ))
}

impl Relay {
    fn new(source: Source, permit: OwnedSemaphorePermit, deadline: Instant) -> Self {
        let active = Arc::new(Mutex::new(Some(Active {
            source,
            _permit: permit,
            reader: None,
        })));
        let weak = Arc::downgrade(&active);
        let alarm = tokio::spawn(async move {
            tokio::time::sleep_until(deadline).await;
            if let Some(shared) = weak.upgrade() {
                let expired = shared.lock().unwrap().take();
                // Drop the response and release admission outside the lock.
                // Wake a consumer blocked on a now-dropped silent upstream.
                if let Some(reader) = expired.and_then(|s| s.reader) {
                    reader.wake();
                }
            }
        });
        Self {
            active,
            alarm,
            deadline,
            remaining: MAX_BYTES,
            done: false,
        }
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        self.alarm.abort();
        // Abort is asynchronous. Release the slot here even when the alarm
        // has briefly upgraded its weak reference on another runtime thread.
        let active = self.active.lock().unwrap().take();
        drop(active);
    }
}

impl Stream for Relay {
    type Item = io::Result<Bytes>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        // One nonblocking poll per lock. Only this response's alarm can
        // contend. A missing upstream means timeout, never successful EOF.
        let mut guard = this.active.lock().unwrap();
        let end = match guard.as_mut() {
            Some(active) if Instant::now() < this.deadline => {
                match active.source.as_mut().poll_next(cx) {
                    Poll::Pending => {
                        active.reader = Some(cx.waker().clone());
                        return Poll::Pending;
                    }
                    Poll::Ready(Some(Ok(chunk))) if chunk.len() <= this.remaining => {
                        active.reader = None;
                        this.remaining -= chunk.len();
                        return Poll::Ready(Some(Ok(chunk)));
                    }
                    Poll::Ready(Some(Ok(_))) => {
                        Some(Err(io::Error::other("Oversized planner response")))
                    }
                    Poll::Ready(Some(Err(_))) => {
                        Some(Err(io::Error::other("Planner response interrupted")))
                    }
                    Poll::Ready(None) => None,
                }
            }
            _ => Some(Err(io::ErrorKind::TimedOut.into())),
        };
        let active = guard.take();
        drop(guard);
        drop(active);
        this.alarm.abort();
        this.done = true;
        Poll::Ready(end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream;
    use std::{sync::Weak, time::Duration};
    use tokio::{sync::Semaphore, time::timeout};

    const BUDGET: Duration = Duration::from_secs(25);
    const LIMIT: Duration = Duration::from_secs(30);

    fn fixture(source: Source) -> (Arc<Semaphore>, Relay) {
        let pool = Arc::new(Semaphore::new(1));
        let slot = pool.clone().try_acquire_owned().unwrap();
        (pool, Relay::new(source, slot, Instant::now() + BUDGET))
    }

    // A silent provider never wakes the reader. Its final strong reference
    // lives in the stream so the tests can distinguish drop from abandonment.
    fn silent() -> (Source, Weak<()>) {
        let owner = Arc::new(());
        let probe = Arc::downgrade(&owner);
        let source = stream::poll_fn(move |_| {
            let _keep = &owner;
            Poll::Pending
        });
        (source.boxed(), probe)
    }

    #[tokio::test(start_paused = true)]
    async fn unread_body_loses_its_slot_without_a_downstream_poll() {
        let (upstream, probe) = silent();
        let source = stream::iter([Ok(Bytes::from_static(b"buffered"))]).chain(upstream);
        let (pool, relay) = fixture(source.boxed());
        let mut stalled = Body::from_stream(relay).into_data_stream();
        assert_eq!(pool.available_permits(), 0);
        let _fresh = timeout(LIMIT, pool.acquire()).await.unwrap().unwrap();
        assert!(probe.upgrade().is_none());
        // The consumer is still alive. It gets an error instead of stale data
        // or a successful, truncated response when it eventually reads.
        assert!(stalled.next().await.unwrap().is_err());
        assert!(stalled.next().await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn watchdog_wakes_a_reader_blocked_on_a_silent_provider() {
        let (source, probe) = silent();
        let before = Instant::now();
        let (pool, mut relay) = fixture(source);
        let item = timeout(LIMIT, relay.next()).await.unwrap().unwrap();
        assert_eq!(item.unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert!((BUDGET..LIMIT).contains(&before.elapsed()));
        assert!(probe.upgrade().is_none());
        assert_eq!(pool.available_permits(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn first_chunk_is_immediate_and_body_drop_cancels_a_pending_read() {
        let (upstream, probe) = silent();
        let source = stream::iter([Ok(Bytes::from_static(b"first"))]).chain(upstream);
        let (pool, relay) = fixture(source.boxed());
        let mut body = Body::from_stream(relay).into_data_stream();
        let Poll::Ready(Some(Ok(chunk))) = futures_util::poll!(Box::pin(body.next())) else {
            panic!("first chunk should not wait for another task");
        };
        assert_eq!(chunk, "first");
        assert!(futures_util::poll!(Box::pin(body.next())).is_pending());
        assert!(probe.upgrade().is_some());
        drop(body);
        // No yield, timer advance or upstream bytes are needed for cleanup.
        assert!(probe.upgrade().is_none());
        assert_eq!(pool.available_permits(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn clean_eof_only_after_a_complete_bounded_response() {
        for extra in [false, true] {
            let chunks = std::iter::repeat_n(Bytes::from(vec![0; 4096]), MAX_BYTES / 4096)
                .chain(extra.then(|| Bytes::from_static(b"!")))
                .map(Ok);
            let (pool, mut relay) = fixture(stream::iter(chunks).boxed());
            for _ in 0..MAX_BYTES / 4096 {
                assert_eq!(relay.next().await.unwrap().unwrap().len(), 4096);
            }
            if extra {
                assert!(relay.next().await.unwrap().is_err());
            }
            assert!(relay.next().await.is_none());
            assert_eq!(pool.available_permits(), 1);
        }
        let error = reqwest::Client::new()
            .get("invalid-url")
            .build()
            .unwrap_err();
        let (pool, mut relay) = fixture(stream::iter([Err(error)]).boxed());
        let error = relay.next().await.unwrap().unwrap_err();
        assert_eq!(error.to_string(), "Planner response interrupted");
        assert!(relay.next().await.is_none());
        assert_eq!(pool.available_permits(), 1);
    }
}
