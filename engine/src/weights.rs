#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::kernel::AlignedF32;

pub struct TensorMeta {
    pub offset: usize,
    pub shape: Vec<usize>,
    pub numel: usize,
}

pub struct RawWeights {
    bytes: Vec<u8>,
    pub tensors: HashMap<String, TensorMeta>,
}

impl RawWeights {
    pub fn load(bin_path: &Path, manifest_path: &Path) -> Self {
        let bytes = fs::read(bin_path).expect("failed to read weights bin");
        let text = fs::read_to_string(manifest_path).expect("failed to read manifest json");
        let tensors = parse_manifest(&text);
        Self { bytes, tensors }
    }

    pub fn get_f32(&self, name: &str) -> (&[usize], Vec<f32>) {
        let meta = self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor in manifest: {}", name));
        let start = meta.offset;
        let end = start + meta.numel * 4;
        let slice = &self.bytes[start..end];
        let mut out = Vec::with_capacity(meta.numel);
        for chunk in slice.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        (&meta.shape, out)
    }

    /// Pack Layer 0 stem [oc=32, ic=3, kh=3, kw=3] -> [oc_blk=2, ic=3, 9, 16]
    pub fn pack_stem_3to32(&self, name: &str) -> AlignedF32 {
        let (shape, w) = self.get_f32(name);
        assert_eq!(shape, &[32, 3, 3, 3]);
        let mut packed = AlignedF32::zeros(2 * 3 * 9 * 16);
        for ocb in 0..2 {
            for ic in 0..3 {
                for k in 0..9 {
                    let dst = ((ocb * 3 + ic) * 9 + k) * 16;
                    for oi in 0..16 {
                        let oc = ocb * 16 + oi;
                        packed[dst + oi] = w[(oc * 3 + ic) * 9 + k];
                    }
                }
            }
        }
        packed
    }

    /// Pack 1x1 Conv weight [oc, ic, 1, 1] for **98%-peak SGEMM**:
    /// - Groups of 4 oc_blks: `[k=ic, 64]` contiguous 64B cache lines
    /// - Tail pair (if oc_blks % 4 >= 2): `[k=ic, 32]`
    /// - Tail single (if oc_blks % 2 == 1): `[ic_blks, 16, 16]`
    pub fn pack_conv1x1_sgemm(&self, name: &str) -> (usize, usize, AlignedF32) {
        let (shape, w) = self.get_f32(name);
        let oc = shape[0];
        let ic = shape[1];
        let oc_blks = oc / 16;
        let ic_blks = ic / 16;
        assert_eq!(oc_blks * 16, oc, "oc not mult of 16: {} {}", name, oc);
        assert_eq!(ic_blks * 16, ic, "ic not mult of 16: {} {}", name, ic);
        let packed = Self::pack_1x1_range(&w, oc_blks, ic, 0, ic_blks);
        (ic_blks, oc_blks, packed)
    }

    /// Split a 1x1 Conv weight `[oc, ic_a + ic_b, 1, 1]` along the input channel axis into two
    /// compactly packed matrices `W_a [oc, ic_a]` and `W_b [oc, ic_b]` so `Upsample2x(A)` can be
    /// computed at low resolution before adding to `B @ W_b` (4x fewer FLOPs on the `up` branch!).
    pub fn pack_conv1x1_split_sgemm(
        &self,
        name: &str,
        ic_a_blks: usize,
        ic_b_blks: usize,
    ) -> (usize, AlignedF32, AlignedF32) {
        let (shape, w) = self.get_f32(name);
        let oc = shape[0];
        let ic = shape[1];
        let oc_blks = oc / 16;
        assert_eq!(oc_blks * 16, oc, "oc not mult of 16: {} {}", name, oc);
        assert_eq!((ic_a_blks + ic_b_blks) * 16, ic, "ic split mismatch: {} {}", name, ic);
        let w_a = Self::pack_1x1_range(&w, oc_blks, ic, 0, ic_a_blks);
        let w_b = Self::pack_1x1_range(&w, oc_blks, ic, ic_a_blks, ic_b_blks);
        (oc_blks, w_a, w_b)
    }

    fn pack_1x1_range(
        w: &[f32],
        oc_blks: usize,
        total_ic: usize,
        ic_blk_start: usize,
        ic_blks: usize,
    ) -> AlignedF32 {
        let ic = ic_blks * 16;
        let k_off = ic_blk_start * 16;
        let mut packed = AlignedF32::zeros(oc_blks * ic * 16);

        let n_q4 = oc_blks / 4;
        for g in 0..n_q4 {
            let ocb_base = g * 4;
            let dst_base = ocb_base * ic * 16;
            for k in 0..ic {
                let row = dst_base + k * 64;
                for r in 0..4 {
                    let oc_start = (ocb_base + r) * 16;
                    for oi in 0..16 {
                        packed[row + r * 16 + oi] = w[(oc_start + oi) * total_ic + k_off + k];
                    }
                }
            }
        }
        let mut cur = n_q4 * 4;
        if oc_blks - cur >= 2 {
            let dst_base = cur * ic * 16;
            for k in 0..ic {
                let row = dst_base + k * 32;
                for r in 0..2 {
                    let oc_start = (cur + r) * 16;
                    for oi in 0..16 {
                        packed[row + r * 16 + oi] = w[(oc_start + oi) * total_ic + k_off + k];
                    }
                }
            }
            cur += 2;
        }
        if cur < oc_blks {
            let dst_base = cur * ic * 16;
            for icb in 0..ic_blks {
                for ii in 0..16 {
                    let k = icb * 16 + ii;
                    let row = dst_base + icb * 256 + ii * 16;
                    for oi in 0..16 {
                        packed[row + oi] = w[(cur * 16 + oi) * total_ic + k_off + k];
                    }
                }
            }
        }
        packed
    }

    /// Pack 3x3 Conv weight [oc, ic, 3, 3] for **98%-peak SGEMM**:
    /// K order matches `pack_a_3x3_nchw16c`: `(icb, kh, kw, c_in_blk)`.
    /// - Groups of 4 oc_blks: `[k=9*ic, 64]` contiguous
    /// - Tail pair: `[k=9*ic, 32]`
    /// - Tail single: `[ic_blks, 9, 16, 16]`
    pub fn pack_conv3x3_sgemm(&self, name: &str) -> (usize, usize, AlignedF32) {
        let (shape, w) = self.get_f32(name);
        let oc = shape[0];
        let ic = shape[1];
        let oc_blks = oc / 16;
        let ic_blks = ic / 16;
        let k_total = 9 * ic;
        assert_eq!(oc_blks * 16, oc, "oc not mult of 16: {} {}", name, oc);
        assert_eq!(ic_blks * 16, ic, "ic not mult of 16: {} {}", name, ic);
        let mut packed = AlignedF32::zeros(oc_blks * k_total * 16);

        let w_at = |c_out: usize, icb: usize, k3: usize, ii: usize| -> f32 {
            let c_in = icb * 16 + ii;
            w[(c_out * ic + c_in) * 9 + k3]
        };

        let n_q4 = oc_blks / 4;
        for g in 0..n_q4 {
            let ocb_base = g * 4;
            let dst_base = ocb_base * k_total * 16;
            let mut k_idx = 0;
            for icb in 0..ic_blks {
                for k3 in 0..9 {
                    for ii in 0..16 {
                        let row = dst_base + k_idx * 64;
                        for r in 0..4 {
                            let oc_start = (ocb_base + r) * 16;
                            for oi in 0..16 {
                                packed[row + r * 16 + oi] = w_at(oc_start + oi, icb, k3, ii);
                            }
                        }
                        k_idx += 1;
                    }
                }
            }
        }
        let mut cur = n_q4 * 4;
        if oc_blks - cur >= 2 {
            let dst_base = cur * k_total * 16;
            let mut k_idx = 0;
            for icb in 0..ic_blks {
                for k3 in 0..9 {
                    for ii in 0..16 {
                        let row = dst_base + k_idx * 32;
                        for r in 0..2 {
                            let oc_start = (cur + r) * 16;
                            for oi in 0..16 {
                                packed[row + r * 16 + oi] = w_at(oc_start + oi, icb, k3, ii);
                            }
                        }
                        k_idx += 1;
                    }
                }
            }
            cur += 2;
        }
        if cur < oc_blks {
            let dst_base = cur * k_total * 16;
            let mut k_idx = 0;
            for icb in 0..ic_blks {
                for k3 in 0..9 {
                    for ii in 0..16 {
                        let row = dst_base + k_idx * 16;
                        for oi in 0..16 {
                            packed[row + oi] = w_at(cur * 16 + oi, icb, k3, ii);
                        }
                        k_idx += 1;
                    }
                }
            }
        }
        (ic_blks, oc_blks, packed)
    }

    /// Pre-transform 3x3 weight [oc, ic, 3, 3] offline into **Winograd F(4x4, 3x3)** domain (4.0x FLOP cut!):
    ///   U = G g G^T, shape [36 (p), packed B for `direct_conv1x1`]
    pub fn pack_conv3x3_winograd4x4(&self, name: &str) -> (usize, usize, AlignedF32) {
        let (shape, w) = self.get_f32(name);
        let oc = shape[0];
        let ic = shape[1];
        let oc_blks = oc / 16;
        let ic_blks = ic / 16;
        assert_eq!(oc_blks * 16, oc);
        assert_eq!(ic_blks * 16, ic);

        let g_mat: [[f64; 3]; 6] = [
            [ 1.0 / 4.0,   0.0,        0.0],
            [-1.0 / 6.0,  -1.0 / 6.0, -1.0 / 6.0],
            [-1.0 / 6.0,   1.0 / 6.0, -1.0 / 6.0],
            [ 1.0 / 24.0,  1.0 / 12.0, 1.0 / 6.0],
            [ 1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
            [ 0.0,         0.0,        1.0],
        ];
        let p_stride = oc_blks * ic * 16;
        let mut packed = AlignedF32::zeros(36 * p_stride);

        let mut u_tmp = [0.0_f32; 36];
        let n_q4 = oc_blks / 4;
        let has_tail2 = (oc_blks - n_q4 * 4) >= 2;
        let tail_start = n_q4 * 4;
        let tail_single_start = tail_start + if has_tail2 { 2 } else { 0 };

        for c_out in 0..oc {
            for c_in in 0..ic {
                let g_base = (c_out * ic + c_in) * 9;
                let mut t = [[0.0_f64; 3]; 6];
                for r in 0..6 {
                    for c in 0..3 {
                        t[r][c] = g_mat[r][0] * w[g_base + 0 * 3 + c] as f64
                                + g_mat[r][1] * w[g_base + 1 * 3 + c] as f64
                                + g_mat[r][2] * w[g_base + 2 * 3 + c] as f64;
                    }
                }
                for r in 0..6 {
                    for c in 0..6 {
                        u_tmp[r * 6 + c] = (t[r][0] * g_mat[c][0]
                                          + t[r][1] * g_mat[c][1]
                                          + t[r][2] * g_mat[c][2]) as f32;
                    }
                }
                let ocb = c_out / 16;
                let oi = c_out % 16;
                for p in 0..36 {
                    let base = p * p_stride;
                    let idx = if ocb < tail_start {
                        let grp = ocb / 4;
                        let r = ocb % 4;
                        base + (grp * 4) * ic * 16 + c_in * 64 + r * 16 + oi
                    } else if has_tail2 && ocb < tail_single_start {
                        let r = ocb - tail_start;
                        base + tail_start * ic * 16 + c_in * 32 + r * 16 + oi
                    } else {
                        let icb = c_in / 16;
                        let ii = c_in % 16;
                        base + ocb * ic * 16 + icb * 256 + ii * 16 + oi
                    };
                    packed[idx] = u_tmp[p];
                }
            }
        }
        (ic_blks, oc_blks, packed)
    }

    /// Pack depthwise 3x3 weight [c, 1, 3, 3] -> [c_blks, 9, 16]
    pub fn pack_dwconv3x3(&self, name: &str) -> (usize, AlignedF32) {
        let (shape, w) = self.get_f32(name);
        let c = shape[0];
        assert_eq!(shape[1], 1);
        let c_blks = c / 16;
        assert_eq!(c_blks * 16, c);
        let mut packed = AlignedF32::zeros(c_blks * 9 * 16);
        for cb in 0..c_blks {
            for k in 0..9 {
                let dst = (cb * 9 + k) * 16;
                for ci in 0..16 {
                    let ch = cb * 16 + ci;
                    packed[dst + ci] = w[ch * 9 + k];
                }
            }
        }
        (c_blks, packed)
    }

    pub fn pack_bias(&self, name: &str) -> AlignedF32 {
        let (_, b) = self.get_f32(name);
        AlignedF32::from_vec(&b)
    }

    pub fn pack_plain(&self, name: &str) -> AlignedF32 {
        let (_, w) = self.get_f32(name);
        AlignedF32::from_vec(&w)
    }
}

/// Minimal zero-dependency parser tailored for `yolo26s_face_manifest.json`.
fn parse_manifest(text: &str) -> HashMap<String, TensorMeta> {
    let mut map = HashMap::new();
    let idx = text.find("\"tensors\"").expect("no tensors key in manifest");
    let rest = &text[idx..];
    let mut pos = rest.find('{').expect("no opening brace") + 1;
    let bytes = rest.as_bytes();

    while pos < bytes.len() {
        // Skip whitespace and commas
        while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\n' | b'\r' | b'\t' | b',') {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] == b'}' {
            break;
        }
        // Key string
        assert_eq!(bytes[pos], b'"');
        pos += 1;
        let k_start = pos;
        while bytes[pos] != b'"' {
            pos += 1;
        }
        let key = rest[k_start..pos].to_string();
        pos += 1;

        // Find object { ... }
        let obj_start = rest[pos..].find('{').unwrap() + pos;
        let obj_end = rest[obj_start..].find('}').unwrap() + obj_start;
        let obj = &rest[obj_start + 1..obj_end];
        pos = obj_end + 1;

        let offset = extract_usize(obj, "\"offset\"");
        let numel = extract_usize(obj, "\"numel\"");
        let shape = extract_usize_array(obj, "\"shape\"");
        map.insert(key, TensorMeta { offset, shape, numel });
    }
    map
}

fn extract_usize(s: &str, key: &str) -> usize {
    let i = s.find(key).unwrap() + key.len();
    let colon = s[i..].find(':').unwrap() + i + 1;
    let digits: String = s[colon..]
        .chars()
        .skip_while(|c| c.is_whitespace())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().unwrap()
}

fn extract_usize_array(s: &str, key: &str) -> Vec<usize> {
    let i = s.find(key).unwrap() + key.len();
    let lb = s[i..].find('[').unwrap() + i + 1;
    let rb = s[lb..].find(']').unwrap() + lb;
    s[lb..rb]
        .split(',')
        .map(|t| t.trim().parse::<usize>().unwrap())
        .collect()
}
