mod scalar;

// These run per element, thousands of times per step, so timing them would cost more than they do.

pub use scalar::sigmoid;
pub use scalar::silu;
pub use scalar::softplus;
