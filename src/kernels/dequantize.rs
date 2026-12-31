mod scalar;

use crate::kernels::timing::timed;
use crate::weights::Quant;

pub fn dequantize(bytes: &[u8], format: Quant, out: &mut [f32]) {
    timed(
        |times, spent| times.dequantize += spent,
        || scalar::dequantize(bytes, format, out),
    )
}
