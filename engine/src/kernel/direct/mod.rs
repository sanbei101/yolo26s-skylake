//! ZERO-`pack_a` direct-`nChw16c` Skylake-SP AVX-512F microkernels split by responsibility:
//! - `macros`: shared ASM fragments (`silu_*_asm!`, `fma_*_step!`, `Direct3x3Args`, `ZERO_BIAS`, `epilogue_span`)
//! - `conv1x1`: 1x1 microkernels (including in-register `SiLU`, alias-safe residual, zero-copy concat, and factored `Up2`)
//! - `conv3x3`: 3x3 stride 1/2 interior + border + tail microkernels and cache-blocked tile driver

#[macro_use]
mod macros;
mod conv1x1;
mod conv3x3;

pub use conv1x1::{
    direct_conv1x1_concat_tile,
    direct_conv1x1_tile,
    direct_conv1x1_up2_split_tile,
};
pub use conv3x3::{direct_conv3x3_tile, run_3x3_row_q4_ext};
