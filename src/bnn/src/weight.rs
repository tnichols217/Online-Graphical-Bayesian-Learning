use burn::{
    module::{Param, ParamId, Module},
    tensor::{Distribution, Tensor, backend::Backend}
};

const MIN_WEIGHT: f64 = -10.0;
const MAX_WEIGHT: f64 = -10.0;

#[derive(Module, Debug)]
pub struct Weight<B: Backend> {
    pub mu: Param<Tensor<B, 2>>,
    pub log_sigma: Param<Tensor<B, 2>>,
}

impl<B: Backend> Weight<B> {
    pub fn new(mu: Tensor<B, 2>, log_sigma: Tensor<B, 2>) -> Self {
        Self {
            mu: Param::initialized(ParamId::new(), mu),
            log_sigma: Param::initialized(ParamId::new(), log_sigma),
        }
    }

    pub fn sample(&self, device: &B::Device) -> Tensor<B, 2> {
        let eps = Tensor::<B, 2>::random(
            self.mu.shape(),
            Distribution::Normal(0.0, 1.0),
            device
        );

        let log_sigma = self.log_sigma.val().clamp(MIN_WEIGHT, MAX_WEIGHT);
        self.mu.val() + log_sigma.exp() * eps
    }

    pub fn sample_k(&self, k: usize, device: &B::Device) -> Tensor<B, 3> {
        let shape = self.mu.shape();
        let out = shape.dims[0];
        let inn = shape.dims[1];

        let eps = Tensor::<B, 3>::random(
            [k, out, inn],
            Distribution::Normal(0.0, 1.0),
            device
        );

        let mu = self.mu.val().unsqueeze::<3>().repeat(&[k, 1, 1]);
        let log_sigma = self.log_sigma.val().unsqueeze::<3>().repeat(&[k, 1, 1]);

        mu + log_sigma.exp() * eps
    }

    pub fn kl(&self) -> Tensor<B, 1> {
        let log_sigma = self.log_sigma.val().clamp(MIN_WEIGHT, MAX_WEIGHT);

        let mu2 = self.mu.val().powf_scalar(2.0);
        let sigma2 = log_sigma.clone().exp().powf_scalar(2.0);

        let kl_elem: Tensor<B, 2> =
            0.5 * (mu2 + sigma2 - 1.0 - 2.0 * log_sigma);

        kl_elem.sum()
    }
}
