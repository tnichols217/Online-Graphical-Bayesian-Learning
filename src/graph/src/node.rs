use burn::{Tensor, module::{Param, ParamId}, prelude::Backend, tensor::Distribution};

const MIN_WEIGHT: f64 = -10.0;
const MAX_WEIGHT: f64 = -10.0;

#[derive(Debug)]
pub struct LatentNode<B: Backend> {
    pub mu: Param<Tensor<B, 2>>,
    pub log_sigma: Param<Tensor<B, 2>>,
}

impl<B: Backend> LatentNode<B> {
    pub fn new(dim: usize, device: &B::Device) -> Self {
        Self {
            mu: Param::initialized(ParamId::new(), Tensor::<B, 2>::zeros([dim, 1], device)),
            log_sigma: Param::initialized(ParamId::new(), Tensor::<B, 2>::zeros([dim, 1], device)),
        }
    }

    /// Sample latent node features using reparameterization
    pub fn sample(&self, device: &B::Device) -> Tensor<B, 2> {
        let eps = Tensor::<B, 2>::random(self.mu.shape(), Distribution::Normal(0.0,1.0), device);
        self.mu.val() + self.log_sigma.val().exp() * eps
    }

    /// KL divergence of latent node to standard Normal
    pub fn kl(&self) -> Tensor<B, 1> {
        let log_sigma = self.log_sigma.val().clamp(MIN_WEIGHT, MAX_WEIGHT);

        let mu2 = self.mu.val().powf_scalar(2.0);
        let sigma2 = log_sigma.clone().exp().powf_scalar(2.0);

        let kl_elem: Tensor<B, 2> =
            0.5 * (mu2 + sigma2 - 1.0 - 2.0 * log_sigma);

        kl_elem.sum()
    }
}