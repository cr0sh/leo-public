//! Stage marks for the prefill operator probe (leo-mlx-sys cpp/stage.h): labels on the native timeline's dispatch rows,
//! an encoder per stage, and dispatches issued again in place.

use std::{marker::PhantomData, rc::Rc};

use anyhow::Result;
pub use leo_mlx_sys::stage::{StageCount, StageCounts};
use leo_mlx_sys::{shim, stage as ffi};

use crate::{Array, list};

/// The armed marks of this thread; disarmed when dropped.
pub struct Marks(PhantomData<Rc<()>>);

impl Marks {
    /// `split`: a new encoder wherever the stage changes.
    pub fn arm(split: bool) -> Result<Self> {
        ffi::stage_arm(split)?;
        Ok(Self(PhantomData))
    }

    /// The next work evaluated starts in an encoder that waits for every earlier one.
    pub fn serial(&self) -> Result<()> {
        Ok(ffi::stage_serial()?)
    }

    /// Tags the GPU work that leads to `outputs` and that no earlier mark reached as `label`, its dispatches to be
    /// issued `repeats` more times.
    pub fn mark(&self, outputs: &[&Array], label: &str, repeats: i32) -> Result<()> {
        ffi::stage_mark(&list(outputs), label, repeats)?;
        Ok(())
    }

    /// Before the mark of the stage with these `outputs`: what it reads, each with the label of the stage it comes from
    /// ("": scheduled already, or a leaf).
    pub fn inputs(&self, outputs: &[&Array]) -> Result<Vec<(Array, String)>> {
        let mut labels = Vec::new();
        let list = ffi::stage_inputs(&list(outputs), &mut labels)?;
        let read = |(i, label)| Ok((Array::from_ffi(shim::list_get(&list, i)?), label));
        labels.into_iter().enumerate().map(read).collect()
    }

    /// Forgets the tags of a pass and returns its counts.
    pub fn finish(&self) -> Result<StageCounts> {
        Ok(ffi::stage_finish()?)
    }
}

impl Drop for Marks {
    fn drop(&mut self) {
        ffi::stage_disarm();
    }
}
