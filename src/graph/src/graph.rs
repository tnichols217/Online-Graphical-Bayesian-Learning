use std::default;

use burn::{Tensor, prelude::Backend};

use crate::{edge::Edge, node::LatentNode};

#[derive(Debug)]
pub struct Graph<B: Backend> {
    pub nodes: Vec<LatentNode<B>>,                 // latent nodes
    pub edges: Vec<((usize, usize), Edge<B>)>,     // edges with source/target indices
}

impl<B: Backend> Graph<B> {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// Add a latent node
    pub fn add_node(&mut self, dim: usize, device: &B::Device) {
        self.nodes.push(LatentNode::new(dim, device));
    }

    /// Add an edge (source -> target)
    pub fn add_edge(&mut self, source: usize, target: usize, edge: Edge<B>) {
        self.edges.push(((source, target), edge));
    }

    fn update_node_samples(&self, node_samples: &mut Vec<Tensor<B, 2>>, device: &B::Device) -> Tensor::<B, 1> {
        let mut total_kl = Tensor::<B, 1>::zeros([1], device);
        // Propagate messages along edges
        for ((src, tgt), edge) in &self.edges {
            // forward
            let (msg_fwd, kl_fwd) = edge.forward(&node_samples[*src], device);
            // Perform KL weighted parameter update
            let alpha: Tensor<B, 2> = 1.0 / (1.0 + kl_fwd.clone().expand(msg_fwd.clone().shape()));
            node_samples[*tgt] = node_samples[*tgt].clone() * (1.0 - alpha.clone()) + msg_fwd * alpha;
            total_kl = total_kl.clone() + kl_fwd;

            // backward
            let (msg_bwd, kl_bwd) = edge.backward(&node_samples[*tgt], device);
            // Perform KL weighted parameter update
            let alpha: Tensor<B, 2> = 1.0 / (1.0 + kl_bwd.clone().expand(msg_bwd.clone().shape()));
            node_samples[*tgt] = node_samples[*tgt].clone() * (1.0 - alpha.clone()) + msg_bwd * alpha;
            total_kl = total_kl.clone() + kl_bwd;
        }
        total_kl
    }

    /// Single-step message passing
    /// x_observed: vector of Option<Tensor> representing observed nodes
    pub fn message_pass(&mut self, node_samples: &mut Vec<Tensor<B, 2>> , device: &B::Device) -> Tensor<B, 1> {
        let mut total_kl = self.update_node_samples(node_samples, device);

        // Add KL for all edges
        for (_, edge) in &self.edges {
            total_kl = total_kl + edge.kl();
        }

        total_kl
    }

    pub fn forward(&mut self, x_observed: &Vec<Option<Tensor<B, 2>>>, device: &B::Device) -> Tensor<B, 1>  {
        // Sample latent nodes or use observed features
        let mut node_samples: Vec<Tensor<B, 2>> = self.nodes.iter().enumerate().map(|(i,node)| {
            if let Some(obs) = &x_observed[i] {
                obs.clone()
            } else {
                node.sample(device)
            }
        }).collect();

        let mut kl = self.message_pass(&mut node_samples, device);

        // Add latent KLs for unobserved nodes
        for (i, node) in self.nodes.iter().enumerate() {
            if x_observed[i].is_none() {
                kl = kl + node.kl();
            }
        }

        let mut likelihood = Tensor::<B, 1>::zeros([1], device);
        for (i, obs) in x_observed.iter().enumerate() {
            if let Some(x_obs) = obs {
                // For simplicity, assume Gaussian likelihood
                // log p(x | z) ~ -0.5 * ||x_obs - z||^2
                let diff = node_samples[i].clone() - x_obs.clone();
                likelihood = likelihood.clone() - 0.5 * diff.powf_scalar(2.0).sum();
            }
        }

        // Calculate ELBO
        kl - likelihood
    }

    /// Predict latent node features given observations
    ///
    /// x_observed: Vec<Option<Tensor>> for each node (None if latent)
    /// num_message_rounds: how many forward/backward rounds to perform
    pub fn predict(
        &self,
        x_observed: &Vec<Option<Tensor<B, 2>>>,
        num_message_rounds: usize,
        device: &B::Device
    ) -> (Vec<Tensor<B, 2>>, Tensor<B, 1>) {

        let mut node_samples: Vec<Tensor<B, 2>> = self.nodes.iter().enumerate()
            .map(|(i, node)| {
                if let Some(obs) = &x_observed[i] {
                    obs.clone() // observed nodes pinned
                } else {
                    node.mu.val().clone() // start with mean for deterministic prediction
                }
            }).collect();

        let mut kl_total = Tensor::<B, 1>::full([1], 0.0, device);

        for _round in 0..num_message_rounds {
            for ((src, tgt), edge) in &self.edges {
                // forward message
                let (msg_fwd, fwd_kl) = edge.predict_forward(node_samples[*src].clone());
                kl_total = kl_total + fwd_kl;
                node_samples[*tgt] = node_samples[*tgt].clone() + msg_fwd;

                // backward message
                let (msg_bwd, bwd_kl) = edge.predict_backward(node_samples[*tgt].clone());
                kl_total = kl_total + bwd_kl;
                node_samples[*src] = node_samples[*src].clone() + msg_bwd;
            }
        }

        (node_samples, kl_total)
    }
}
