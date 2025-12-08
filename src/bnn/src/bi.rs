use burn::{
    tensor::{backend::Backend, Tensor},
    module::Module,
};

use crate::mlp::Layers;

#[derive(Module, Debug)]
pub struct Bi<B: Backend> {
    fwd: Layers<B>,
    bwd: Layers<B>,
}

impl<B: Backend> Bi<B> {
    pub fn new(
        input: usize,
        hidden: &[usize],
        output: usize,
        device: &B::Device
    ) -> Self {
        Self {
            fwd: Layers::new(input, hidden, output, device),
            bwd: Layers::new(input, hidden, output, device),
        }
    }

    /// Forward message along the edge (i -> j)
    pub fn forward(
        &self,
        x: Tensor<B, 2>,
        device: &B::Device,
    ) -> (Tensor<B, 2>, Tensor<B, 1>) {
        self.fwd.forward(x, device)
    }

    /// Backward message along the edge (j -> i)
    pub fn backward(
        &self,
        x_rev: Tensor<B, 2>,
        device: &B::Device,
    ) -> (Tensor<B, 2>, Tensor<B, 1>) {
        self.bwd.forward(x_rev, device)
    }

    /// Deterministic prediction in the backward direction (i -> j)
    pub fn predict_forward(&self, x: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 1>) {
        self.fwd.predict(x)
    }

    /// Deterministic prediction in the backward direction (j -> i)
    pub fn predict_backward(&self, x_rev: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 1>) {
        self.bwd.predict(x_rev)
    }

    /// Total KL for both directions (can be accumulated over steps)
    pub fn kl(&self) -> Tensor<B, 1> {
        self.fwd.kl() + self.bwd.kl()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{
        ndarray::{NdArray, NdArrayDevice},
    };
    use burn::tensor::{Distribution, Tensor};

    #[test]
    pub fn run() {
        let device = NdArrayDevice::Cpu;
        type Device = NdArray;
        let x: Tensor<Device, 2> = Tensor::random([32, 32], Distribution::Default, &device);
        let bi: Bi<Device> = Bi::new(4, &[8, 8], 2, &device);


        let x = Tensor::random([4, 3], Distribution::Normal(0.0, 0.1), &device);
        let x_rev = Tensor::random([4, 3], Distribution::Normal(0.0, 0.1), &device);

        let (y_fwd, kl_fwd) = bi.forward(x.clone(), &device);
        let (y_bwd, kl_bwd) = bi.backward(x_rev.clone(), &device);

        // Shapes
        assert_eq!(y_fwd.shape(), [2, 3].into());
        assert_eq!(y_bwd.shape(), [2, 3].into());

        // // KL is non-negative
        // assert!(kl_fwd.to_data().max() >= 0.0);
        // assert!(kl_bwd.to_data().max() >= 0.0);
    }
}
