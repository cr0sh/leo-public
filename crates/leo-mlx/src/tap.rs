//! An opt-in, thread-local interception point for the operator probes (`leo-rank probe decode-ops`, `batch-ops`): kernel
//! calls, collectives, named MLX primitives and layer marks pass through here. Unarmed, each is one relaxed atomic load.

use std::{
    cell::RefCell,
    marker::PhantomData,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
};

use anyhow::{Result, ensure};

use crate::{Array, KernelCall, MetalKernel};

static ACTIVE: AtomicUsize = AtomicUsize::new(0);
thread_local! { static TAP: RefCell<Option<Box<dyn Tap>>> = const { RefCell::new(None) }; }

/// Builds the intercepted kernel, with its own or replaced call arguments.
pub type Build<'a> = dyn FnMut(&KernelCall<'_>) -> Result<Vec<Array>> + 'a;

/// Builds an MLX primitive from its inputs alone, so that a probe can also run it later.
pub type Primitive = Rc<dyn Fn(&[&Array]) -> Result<Array>>;

pub trait Tap {
    fn kernel(
        &mut self,
        kernel: &MetalKernel,
        args: &KernelCall<'_>,
        build: &mut Build<'_>,
    ) -> Result<Vec<Array>>;
    fn collective(
        &mut self,
        _name: &str,
        input: &Array,
        build: &mut dyn FnMut(&Array) -> Result<Array>,
    ) -> Result<Array> {
        build(input)
    }
    fn primitive(&mut self, _name: &str, inputs: &[&Array], build: Primitive) -> Result<Array> {
        build(inputs)
    }
    fn layer(&mut self, _layer: usize) {}
    fn part(&mut self, _name: &'static str, _index: usize) {}
    fn role(&mut self, _name: &'static str) {}
    fn eval_layer(&mut self, _layer: usize, _layers: usize) -> bool {
        true
    }
    fn root(&mut self, _name: &str, _value: &mut Array) -> Result<()> {
        Ok(())
    }
    fn half(&mut self, _chunk: usize, _half: usize) {}
    fn stage(&mut self, _name: &'static str, _outputs: &[&Array]) -> Result<()> {
        Ok(())
    }
}

/// Disarms on the installing thread, including during unwinding.
pub struct Guard(PhantomData<Rc<()>>);

pub fn arm(tap: impl Tap + 'static) -> Result<Guard> {
    TAP.with(|slot| {
        let mut slot = slot.borrow_mut();
        ensure!(
            slot.is_none(),
            "a kernel tap is already installed on this thread"
        );
        *slot = Some(Box::new(tap));
        ACTIVE.fetch_add(1, Ordering::Relaxed);
        Ok(Guard(PhantomData))
    })
}

impl Drop for Guard {
    fn drop(&mut self) {
        TAP.with(|slot| *slot.borrow_mut() = None);
        ACTIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

/// `f` on this thread's tap: None when it has none, and for what the tap itself builds (it is borrowed then).
#[inline]
fn with<T>(f: impl FnOnce(Option<&mut Box<dyn Tap>>) -> T) -> T {
    if ACTIVE.load(Ordering::Relaxed) == 0 {
        return f(None);
    }
    TAP.with(|slot| match slot.try_borrow_mut() {
        Ok(mut slot) => f(slot.as_mut()),
        Err(_) => f(None),
    })
}

#[inline]
pub(crate) fn kernel(
    kernel: &MetalKernel,
    args: &KernelCall<'_>,
    mut build: impl FnMut(&KernelCall<'_>) -> Result<Vec<Array>>,
) -> Result<Vec<Array>> {
    with(|tap| match tap {
        Some(tap) => tap.kernel(kernel, args, &mut build),
        None => build(args),
    })
}

/// A collective, before it is submitted.
#[inline]
pub fn collective(
    name: &str,
    input: &Array,
    mut build: impl FnMut(&Array) -> Result<Array>,
) -> Result<Array> {
    with(|tap| match tap {
        Some(tap) => tap.collective(name, input, &mut build),
        None => build(input),
    })
}

/// An MLX primitive that does an operator's work (a product, an attention), to be seen as one. `build` takes every
/// array it needs from its argument.
#[inline]
pub fn primitive(
    name: &str,
    inputs: &[&Array],
    build: impl Fn(&[&Array]) -> Result<Array> + 'static,
) -> Result<Array> {
    with(|tap| match tap {
        Some(tap) => tap.primitive(name, inputs, Rc::new(build)),
        None => build(inputs),
    })
}

/// The kernels and collectives from here on belong to `layer`.
#[inline]
pub fn layer(layer: usize) {
    with(|tap| {
        if let Some(tap) = tap {
            tap.layer(layer);
        }
    })
}

/// The calls from here on belong to part `index` of `name` (a draft stage, a stream's sampling), until the next part or
/// layer.
#[inline]
pub fn part(name: &'static str, index: usize) {
    with(|tap| {
        if let Some(tap) = tap {
            tap.part(name, index);
        }
    })
}

/// The calls from here on do the work called `name`, until the next role, part or layer.
#[inline]
pub fn role(name: &'static str) {
    with(|tap| {
        if let Some(tap) = tap {
            tap.role(name);
        }
    })
}

/// Whether to submit the layer just built (always, unarmed).
#[inline]
pub fn eval_layer(layer: usize, layers: usize) -> bool {
    with(|tap| tap.is_none_or(|tap| tap.eval_layer(layer, layers)))
}

/// What is built from here on belongs to half-layer `half` of prefill chunk `chunk`.
#[inline]
pub fn half(chunk: usize, half: usize) {
    with(|tap| {
        if let Some(tap) = tap {
            tap.half(chunk, half);
        }
    })
}

/// Marks what was built since the marks before it as the prefill stage `name`. `outputs`: all of it that later work
/// reads.
#[inline]
pub fn stage(name: &'static str, outputs: &[&Array]) -> Result<()> {
    with(|tap| tap.map_or(Ok(()), |tap| tap.stage(name, outputs)))
}

/// Offers a lazy output that no tapped kernel consumes (a cache slot, a packet).
#[inline]
pub fn root(name: &str, value: &mut Array) -> Result<()> {
    with(|tap| tap.map_or(Ok(()), |tap| tap.root(name, value)))
}
