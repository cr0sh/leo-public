//! Traces: the OTLP/HTTP (protobuf) exporter behind the SDK's BatchSpanProcessor, which exports on its own thread
//! with reqwest's blocking client, so nothing is sent from the MLX thread or a request handler. Export failures are
//! counted and logged at most once a minute; they never reach a caller.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use opentelemetry::KeyValue;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_otlp::WithExportConfig;
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::error::OTelSdkResult;
use opentelemetry_sdk::trace::{
    BatchConfigBuilder, BatchSpanProcessor, Sampler, SdkTracer, SdkTracerProvider, SpanData,
    SpanExporter,
};

use crate::Every;

/// Spans that failed to export so far.
pub(crate) static FAILED_SPANS: AtomicU64 = AtomicU64::new(0);

/// Wraps the OTLP exporter: counts failures, warns at most once a minute, always reports success to the SDK (so
/// the SDK's own error path, which would log per batch, stays quiet).
#[derive(Debug)]
struct Counting<E> {
    inner: E,
    warn: Mutex<Every>,
    endpoint: String,
}

impl<E: SpanExporter> SpanExporter for Counting<E> {
    async fn export(&self, batch: Vec<SpanData>) -> OTelSdkResult {
        let n = batch.len() as u64;
        if let Err(e) = self.inner.export(batch).await {
            let total = FAILED_SPANS.fetch_add(n, Ordering::Relaxed) + n;
            if self.warn.lock().unwrap_or_else(|e| e.into_inner()).ready() {
                tracing::warn!(
                    failed_spans = total,
                    endpoint = %self.endpoint,
                    "leo-obs: span export failed: {e}"
                );
            }
        }
        Ok(())
    }

    fn shutdown_with_timeout(&self, timeout: Duration) -> OTelSdkResult {
        self.inner.shutdown_with_timeout(timeout)
    }

    fn force_flush(&self) -> OTelSdkResult {
        self.inner.force_flush()
    }

    fn set_resource(&mut self, resource: &Resource) {
        self.inner.set_resource(resource)
    }
}

/// The tracer provider for `service` exporting to `endpoint`, sampling `ratio` of root traces.
pub(crate) fn provider(
    service: &'static str,
    rank: Option<usize>,
    host: &str,
    endpoint: &str,
    ratio: f64,
) -> Result<SdkTracerProvider, String> {
    let exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_endpoint(endpoint)
        .with_timeout(Duration::from_secs(5))
        .build()
        .map_err(|e| format!("OTLP exporter: {e}"))?;
    let exporter = Counting {
        inner: exporter,
        warn: Mutex::new(Every::minute()),
        endpoint: endpoint.to_string(),
    };
    let batch = BatchConfigBuilder::default()
        .with_scheduled_delay(Duration::from_secs(2))
        .build();
    let processor = BatchSpanProcessor::builder(exporter)
        .with_batch_config(batch)
        .build();
    let mut attrs = vec![KeyValue::new("host.name", host.to_string())];
    if let Some(r) = rank {
        attrs.push(KeyValue::new("leo.rank", r as i64));
    }
    let resource = Resource::builder()
        .with_service_name(service)
        .with_attributes(attrs)
        .build();
    Ok(SdkTracerProvider::builder()
        .with_span_processor(processor)
        .with_resource(resource)
        .with_sampler(Sampler::ParentBased(Box::new(Sampler::TraceIdRatioBased(
            ratio,
        ))))
        .build())
}

pub(crate) fn tracer(p: &SdkTracerProvider, service: &'static str) -> SdkTracer {
    p.tracer(service)
}
