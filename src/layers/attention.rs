use crate::kernels;
use crate::layers::layernorm::RmsNorm;
use crate::layers::linear::Linear;
use crate::layers::rotary_embedding::RotaryEmbedding;
use half::f16;

pub struct KvCache {
    k: Vec<f16>,
    v: Vec<f16>,
    n_kv_heads: usize,
    head_dim: usize,
}

impl KvCache {
    pub fn new(n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            n_kv_heads,
            head_dim,
        }
    }

    pub fn len(&self) -> u32 {
        (self.k.len() / (self.n_kv_heads * self.head_dim)) as u32
    }

    pub fn is_empty(&self) -> bool {
        self.k.is_empty()
    }

    fn store(&mut self, k: &[f32], v: &[f32]) {
        let len = self.n_kv_heads * self.head_dim;
        assert_eq!(k.len(), len);
        assert_eq!(v.len(), len);
        self.k.extend(k.iter().map(|&x| f16::from_f32(x)));
        self.v.extend(v.iter().map(|&x| f16::from_f32(x)));
    }

    fn k_head(&self, pos: u32, head: usize) -> &[f16] {
        &self.k[pos as usize * self.n_kv_heads * self.head_dim + head * self.head_dim..]
            [..self.head_dim]
    }

    fn v_head(&self, pos: u32, head: usize) -> &[f16] {
        &self.v[pos as usize * self.n_kv_heads * self.head_dim + head * self.head_dim..]
            [..self.head_dim]
    }
}

pub struct AttentionScratch {
    qg: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gated: Vec<f32>,
    vkq: Vec<f32>,
}

impl AttentionScratch {
    pub fn new(n_heads: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            qg: vec![0.0; n_heads * 2 * head_dim],
            k: vec![0.0; n_kv_heads * head_dim],
            v: vec![0.0; n_kv_heads * head_dim],
            gated: vec![0.0; n_heads * head_dim],
            vkq: vec![0.0; head_dim],
        }
    }
}

pub struct GatedAttention<'a> {
    pub q: Linear<'a>,
    pub k: Linear<'a>,
    pub v: Linear<'a>,
    pub out: Linear<'a>,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub rope: RotaryEmbedding,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl GatedAttention<'_> {
    pub fn forward(
        &self,
        out: &mut [f32],
        x: &[f32],
        pos: u32,
        cache: &mut KvCache,
        s: &mut AttentionScratch,
    ) {
        let hd = self.head_dim;
        assert!(
            cache.len() == pos,
            "the key/value cache must be filled in position order"
        );
        self.q.forward(&mut s.qg, x);
        self.k.forward(&mut s.k, x);
        self.v.forward(&mut s.v, x);
        for h in 0..self.n_heads {
            self.q_norm.forward(&mut s.qg[h * 2 * hd..][..hd]);
        }
        for h in 0..self.n_kv_heads {
            self.k_norm.forward(&mut s.k[h * hd..][..hd]);
        }
        for h in 0..self.n_heads {
            self.rope.apply(&mut s.qg[h * 2 * hd..][..hd], pos);
        }
        for h in 0..self.n_kv_heads {
            self.rope.apply(&mut s.k[h * hd..][..hd], pos);
        }
        cache.store(&s.k, &s.v);

        let group = self.n_heads / self.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        for h in 0..self.n_heads {
            let kv = h / group;
            let q = &s.qg[h * 2 * hd..][..hd];
            let gate = &s.qg[h * 2 * hd + hd..][..hd];
            let vkq = &mut s.vkq[..hd];
            vkq.fill(0.0);
            let mut m = f32::NEG_INFINITY;
            let mut sum = 0.0f32;
            for t in 0..=pos {
                let k = cache.k_head(t, kv);
                let mut dot = 0.0f64;
                for i in 0..hd {
                    dot += f64::from(k[i].to_f32() * f16::from_f32(q[i]).to_f32());
                }
                let score = dot as f32 * scale;
                let (ms, vs);
                if score > m {
                    let old = m;
                    m = score;
                    ms = (old - m).exp();
                    vs = 1.0;
                    for value in vkq.iter_mut() {
                        *value *= ms;
                    }
                } else {
                    ms = 1.0;
                    vs = (score - m).exp();
                }
                let v = cache.v_head(t, kv);
                for i in 0..hd {
                    vkq[i] += v[i].to_f32() * vs;
                }
                sum = sum * ms + vs;
            }
            let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
            let gated = &mut s.gated[h * hd..][..hd];
            for i in 0..hd {
                gated[i] = vkq[i] * inv * kernels::sigmoid(gate[i]);
            }
        }
        self.out.forward(out, &s.gated);
    }
}
