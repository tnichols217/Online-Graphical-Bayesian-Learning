use burn::{
    module::Module, tensor::{Distribution, Tensor, backend::Backend}
};
use crate::weight::Weight;

#[derive(Module, Debug)]
pub struct Linear<B: Backend> {
    weight: Weight<B>,
    bias: Weight<B>,
}

impl<B: Backend> Linear<B> {
    pub fn new(in_dim: usize, out_dim: usize, device: &B::Device) -> Self {
        // Initialize weights
        let w_mu = Tensor::<B, 2>::random(
            [out_dim, in_dim], 
            Distribution::Normal(0.0, 0.1), 
            &device
        );
        let w_logsigma = Tensor::<B, 2>::zeros([out_dim, in_dim], &device);

        // Initialize bias
        let b_mu = Tensor::<B, 2>::random([out_dim, 1], Distribution::Normal(0.0, 0.1), &device);
        let b_logsigma = Tensor::<B, 2>::zeros([out_dim, 1], &device);

        Self {
            weight: Weight::new(w_mu, w_logsigma),
            bias: Weight::new(b_mu, b_logsigma),
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>, device: &B::Device) -> (Tensor<B, 2>, Tensor<B, 1>) {
        let w = self.weight.sample(device);
        let b = self.bias.sample(device);

        let y = w.matmul(x) + b;
        let kl = self.weight.kl() + self.bias.kl();

        (y, kl)
    }

    pub fn predict(&self, x: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 1>) {
        let w_mu = self.weight.mu.val();
        let b_mu = self.bias.mu.val();

        let y = w_mu.matmul(x) + b_mu;
        let kl = self.weight.kl() + self.bias.kl();

        (y, kl)
    }

    /// Compute KL divergence for the Linear layer
    pub fn kl(&self) -> Tensor<B, 1> {
        self.weight.kl() + self.bias.kl()
    }
}
