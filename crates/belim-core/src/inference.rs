//! ONNX inference with tract: one optimised plan per model, fixed input shape, single thread,
//! and a reused input tensor.

use std::path::Path;
use std::sync::Arc;
use tract_onnx::prelude::*;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("model {path}: {source}")]
    Load {
        path: String,
        #[source]
        source: TractError,
    },
    #[error("inference failed: {0}")]
    Run(#[source] TractError),
    #[error("model output {index} has {got} values, expected {expected}")]
    OutputShape {
        index: usize,
        got: usize,
        expected: usize,
    },
}

pub type Result<T> = std::result::Result<T, ModelError>;

pub struct OnnxModel {
    state: TypedSimpleState,
    input: Arc<Tensor>,
    outputs: TVec<TValue>,
}

impl OnnxModel {
    /// Load and optimise a model with one f32 input of fixed `shape`.
    pub fn load(path: &Path, shape: &[usize]) -> Result<OnnxModel> {
        let err = |source: TractError| ModelError::Load {
            path: path.display().to_string(),
            source,
        };
        let plan = tract_onnx::onnx()
            .model_for_path(path)
            .and_then(|m| m.with_input_fact(0, f32::fact(shape).into()))
            .and_then(|m| m.into_optimized())
            .and_then(|m| m.into_runnable())
            .map_err(|e| err(e.into()))?;
        let state = plan.spawn().map_err(|e| err(e.into()))?;
        let input = Arc::new(Tensor::zero::<f32>(shape).map_err(|e| err(e.into()))?);
        Ok(OnnxModel {
            state,
            input,
            outputs: tvec!(),
        })
    }

    /// The input tensor, to be filled in place before [`OnnxModel::run`].
    pub fn input_mut(&mut self) -> &mut [f32] {
        Arc::get_mut(&mut self.input)
            .expect("input tensor is not shared between runs")
            .to_plain_array_view_mut::<f32>()
            .ok()
            .and_then(|v| v.into_slice())
            .expect("input tensor is contiguous f32")
    }

    /// Run the model on the current input.
    pub fn run(&mut self) -> Result<()> {
        self.outputs.clear();
        let input = TValue::from_const(self.input.clone());
        self.outputs = self
            .state
            .run(tvec!(input))
            .map_err(|e| ModelError::Run(e.into()))?;
        Ok(())
    }

    /// Output `index` of the last run as a flat f32 slice of `expected` values.
    pub fn output(&self, index: usize, expected: usize) -> Result<&[f32]> {
        let v = self.outputs.get(index).ok_or(ModelError::OutputShape {
            index,
            got: 0,
            expected,
        })?;
        let s = v
            .try_as_plain_ram()
            .and_then(|p| p.as_slice::<f32>())
            .map_err(|e| ModelError::Run(e.into()))?;
        if s.len() != expected {
            return Err(ModelError::OutputShape {
                index,
                got: s.len(),
                expected,
            });
        }
        Ok(s)
    }
}
