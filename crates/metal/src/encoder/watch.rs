//! `ROSEMARY_TRACE_BOUND_BYTES=STAGE:INDEX:OFFSET:LENGTH`: the bytes a render
//! pass with a depth attachment has bound at one buffer index when it first
//! draws, as floats, each time they change, and for every pass that
//! `ROSEMARY_PASS_OUT` captures.
//!
//! Per-frame constants such as a camera live in such a buffer. Seeing how they
//! change from frame to frame tells which values a frame interpolator can use.

use super::state::{FRAGMENT, VERTEX};
use super::{Encoder, SLOTS};
use crate::{object, resource::Buffer};

pub(super) struct Watch {
    stage: usize,
    index: usize,
    offset: usize,
    length: usize,
}

#[static_init::dynamic]
static WATCH: Option<Watch> = std::env::var("ROSEMARY_TRACE_BOUND_BYTES")
    .ok()
    .and_then(|value| parse(&value));

fn parse(value: &str) -> Option<Watch> {
    let mut parts = value.split(':');
    let stage = match parts.next()? {
        "vertex" => VERTEX,
        "fragment" => FRAGMENT,
        _ => return None,
    };
    let mut number = || parts.next()?.trim().parse::<usize>().ok();
    let watch = Watch {
        stage,
        index: number()?,
        offset: number()?,
        length: number()?,
    };
    (watch.index < SLOTS && watch.length > 0).then_some(watch)
}

/// Whether `-setBytes:` at this stage and index needs a copy kept for us.
pub(super) fn wants_copy(stage: usize, index: u64) -> bool {
    WATCH
        .as_ref()
        .is_some_and(|watch| watch.stage == stage && watch.index as u64 == index)
}

/// The pass description to report under, for a pass worth watching.
pub(super) fn pass(
    depth: bool,
    width: u32,
    height: u32,
    samples: ash::vk::SampleCountFlags,
) -> Option<String> {
    (WATCH.is_some() && depth).then(|| format!("{width}x{height} samples {samples:?}"))
}

/// Report the watched bytes for the first draw of a watched pass.
pub(super) fn first_draw(encoder: &mut Encoder) {
    let Some(watch) = WATCH.as_ref() else {
        return;
    };
    let Some(pass) = encoder.watched_pass.take() else {
        return;
    };
    let binding = encoder.buffers[watch.stage][watch.index];
    let bytes: Vec<u8> = if binding.object.is_null() {
        if !binding.uploaded {
            return;
        }
        let Some(copy) = encoder.watched_bytes.as_deref() else {
            return;
        };
        copy.get(watch.offset..)
            .unwrap_or_default()
            .iter()
            .take(watch.length)
            .copied()
            .collect()
    } else {
        // SAFETY: only a buffer of this crate's is ever bound.
        let buffer = unsafe { object::body::<Buffer>(binding.object) };
        let contents = buffer.inner.contents;
        let start = binding.offset as usize + watch.offset;
        let end = (start + watch.length).min(buffer.inner.length as usize);
        if contents.is_null() || start >= end {
            return;
        }
        // SAFETY: inside the buffer's own host mapping.
        unsafe { std::slice::from_raw_parts(contents.add(start), end - start) }.to_vec()
    };
    static LAST: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
    let mut last = LAST.lock().unwrap_or_else(|error| error.into_inner());
    // A captured pass is always reported, so its attachments can be read
    // with the constants that drew them.
    let captured = encoder.capture_pass;
    if *last == bytes && captured.is_none() {
        return;
    }
    last.clone_from(&bytes);
    drop(last);
    #[static_init::dynamic]
    static START: std::time::Instant = std::time::Instant::now();
    let floats: Vec<String> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_ne_bytes(*word).to_string())
        .collect();
    // Not behind `ROSEMARY_TRACE_METAL`, which would bury it.
    let capture = captured
        .map(|serial| format!(" capture pass{serial:04}"))
        .unwrap_or_default();
    eprintln!(
        "rosemary: Metal: bound bytes {pass}{capture} t {:.6} [{}]",
        START.elapsed().as_secs_f64(),
        floats.join(" ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_vertex_buffer_range() {
        let watch = parse("vertex:0:16:224").expect("valid");
        assert_eq!(
            (watch.stage, watch.index, watch.offset, watch.length),
            (VERTEX, 0, 16, 224)
        );
    }

    #[test]
    fn refuses_an_unknown_stage_or_empty_range() {
        assert!(parse("compute:0:0:4").is_none());
        assert!(parse("vertex:0:0:0").is_none());
        assert!(parse("vertex:99:0:4").is_none());
    }
}
