use ::bnn::bi::Bi;
use burn::{Tensor, prelude::Backend};

#[derive(Debug)]
pub struct Edge<B: Backend> {
    pub edge: Bi<B>,
}

impl<B: Backend> Edge<B> {
    pub fn new(input: usize, hidden: &[usize], output: usize, device: &B::Device) -> Self {
        Self {
            edge: Bi::new(input, hidden, output, device),
        }
    }

    pub fn forward(&self, x_source: &Tensor<B, 2>, device: &B::Device) -> (Tensor<B, 2>, Tensor<B, 1>) {
        self.edge.forward(x_source.clone(), device)
    }

    pub fn backward(&self, x_target: &Tensor<B, 2>, device: &B::Device) -> (Tensor<B, 2>, Tensor<B, 1>) {
        self.edge.backward(x_target.clone(), device)
    }

    pub fn predict_forward(&self, x: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 1>) {
        self.edge.predict_forward(x)
    }

    pub fn predict_backward(&self, x_rev: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 1>) {
        self.edge.predict_backward(x_rev)
    }

    pub fn kl(&self) -> Tensor<B, 1> {
        self.edge.kl()
    }
}
