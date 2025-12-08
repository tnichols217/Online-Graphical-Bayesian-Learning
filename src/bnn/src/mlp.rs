use burn::{
    module::Module,
    tensor::{Tensor, activation::relu, backend::Backend}
};

use crate::linear::Linear;

#[derive(Module, Debug)]
pub struct Layers<B: Backend> {
    layers: Vec<Linear<B>>,
}

impl<B: Backend> Layers<B> {
    pub fn new(
        input: usize,
        dims: &[usize],
        output: usize,
        device: &B::Device
    ) -> Self {
        let mut layers = Vec::new();

        // input -> first hidden
        if !dims.is_empty() {
            layers.push(Linear::new(input, dims[0], device));

            // hidden -> hidden
            for i in 0..dims.len() - 1 {
                layers.push(Linear::new(dims[i], dims[i + 1], device));
            }

            // last hidden -> output
            layers.push(Linear::new(*dims.last().unwrap(), output, device));
        } else {
            // direct input -> output
            layers.push(Linear::new(input, output, device));
        }

        Self { layers }
    }

    pub fn forward(
        &self,
        mut x: Tensor<B, 2>,
        device: &B::Device
    ) -> (Tensor<B, 2>, Tensor<B, 1>) {

        let mut kl_total: Option<Tensor<B, 1>> = None;

        for (i, layer) in self.layers.iter().enumerate() {
            let (y, kl) = layer.forward(x, device);

            // accumulate KL
            kl_total = Some(match kl_total {
                Some(acc) => acc + kl,
                None => kl,
            });

            // apply activation except last layer
            if i != self.layers.len() - 1 {
                x = relu(y);
            } else {
                x = y;
            }
        }

        (x, kl_total.expect("Layer must contain at least one Linear"))
    }

    /// Predict deterministically using mean weights
    pub fn predict(&self, mut x: Tensor<B, 2>) -> (Tensor<B, 2>, Tensor<B, 1>)  {
        let mut kl_total: Option<Tensor<B, 1>> = None;

        for (i, layer) in self.layers.iter().enumerate() {
            let (y, kl) = layer.predict(x);

            // accumulate KL
            kl_total = Some(match kl_total {
                Some(acc) => acc + kl,
                None => kl,
            });

            // apply activation except last layer
            if i != self.layers.len() - 1 {
                x = relu(y);
            } else {
                x = y;
            }
        }

        (x, kl_total.expect("Layer must contain at least one Linear"))
    }

    pub fn kl(&self) -> Tensor<B, 1> {
        self.layers
            .iter()
            .map(|layer| layer.kl())
            .reduce(|acc, kl| acc + kl)
            .expect("Layers must contain at least one Linear")
    }
}
