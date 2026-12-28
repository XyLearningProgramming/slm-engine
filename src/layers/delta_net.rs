use crate::kernels;
use crate::layers::layernorm::RmsNorm;
use crate::layers::linear::Linear;

pub struct DeltaNetState {
    pub ssm: Vec<f32>,
    pub conv: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(n_heads: usize, head_dim: usize, conv_width: usize, conv_kernel: usize) -> Self {
        Self {
            ssm: vec![0.0; n_heads * head_dim * head_dim],
            conv: vec![0.0; (conv_kernel - 1) * conv_width],
        }
    }
}

pub struct DeltaNetScratch {
    qkv: Vec<f32>,
    z: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    conv: Vec<f32>,
    o: Vec<f32>,
    delta: Vec<f32>,
}

impl DeltaNetScratch {
    pub fn new(n_heads: usize, head_dim: usize, value_dim: usize, conv_width: usize) -> Self {
        Self {
            qkv: vec![0.0; conv_width],
            z: vec![0.0; value_dim],
            alpha: vec![0.0; n_heads],
            beta: vec![0.0; n_heads],
            conv: vec![0.0; conv_width],
            o: vec![0.0; value_dim],
            delta: vec![0.0; head_dim],
        }
    }
}

pub struct GatedDeltaNet<'a> {
    pub qkv: Linear<'a>,
    pub gate: Linear<'a>,
    pub alpha: Linear<'a>,
    pub beta: Linear<'a>,
    pub out: Linear<'a>,
    pub dt_bias: Vec<f32>,
    pub a: Vec<f32>,
    pub conv_weight: Vec<f32>,
    pub norm: RmsNorm,
    pub n_heads: usize,
    pub n_k_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub conv_width: usize,
    pub eps: f32,
}

impl GatedDeltaNet<'_> {
    pub fn forward(
        &self,
        out: &mut [f32],
        x: &[f32],
        state: &mut DeltaNetState,
        s: &mut DeltaNetScratch,
    ) {
        let hd = self.head_dim;
        let key_dim = self.n_k_heads * hd;
        let width = self.conv_width;
        let kernel = self.conv_kernel;

        self.qkv.forward(&mut s.qkv, x);
        self.gate.forward(&mut s.z, x);
        self.alpha.forward(&mut s.alpha, x);
        self.beta.forward(&mut s.beta, x);

        for c in 0..width {
            let mut acc = 0.0f32;
            for j in 0..kernel {
                let input = if j + 1 < kernel {
                    state.conv[j * width + c]
                } else {
                    s.qkv[c]
                };
                acc += self.conv_weight[c * kernel + j] * input;
            }
            s.conv[c] = kernels::silu(acc);
        }
        state.conv.copy_within(width.., 0);
        state.conv[(kernel - 2) * width..].copy_from_slice(&s.qkv);

        for h in 0..self.n_k_heads {
            kernels::l2_norm(&mut s.conv[h * hd..][..hd], self.eps);
        }
        for h in 0..self.n_k_heads {
            kernels::l2_norm(&mut s.conv[key_dim + h * hd..][..hd], self.eps);
        }

        let scale = 1.0 / (hd as f32).sqrt();
        for h in 0..self.n_heads {
            let q = &s.conv[h * hd..][..hd];
            let k = &s.conv[key_dim + h * hd..][..hd];
            let v = &s.conv[2 * key_dim + h * hd..][..hd];
            let m = &mut state.ssm[h * hd * hd..][..hd * hd];
            let beta = kernels::sigmoid(s.beta[h]);
            let decay = (self.a[h] * kernels::softplus(s.alpha[h] + self.dt_bias[h])).exp();
            for value in m.iter_mut() {
                *value *= decay;
            }
            for j in 0..hd {
                let mut sum = 0.0f64;
                for i in 0..hd {
                    sum += f64::from(m[j * hd + i] * k[i]);
                }
                s.delta[j] = (v[j] - sum as f32) * beta;
            }
            for j in 0..hd {
                let d = s.delta[j];
                for i in 0..hd {
                    m[j * hd + i] += k[i] * d;
                }
            }
            for j in 0..hd {
                let mut sum = 0.0f64;
                for i in 0..hd {
                    sum += f64::from(m[j * hd + i] * q[i]);
                }
                s.o[h * hd + j] = sum as f32 * scale;
            }
        }

        for h in 0..self.n_heads {
            let o = &mut s.o[h * hd..][..hd];
            self.norm.forward(o);
            let z = &s.z[h * hd..][..hd];
            for j in 0..hd {
                o[j] *= kernels::silu(z[j]);
            }
        }
        self.out.forward(out, &s.o);
    }
}
