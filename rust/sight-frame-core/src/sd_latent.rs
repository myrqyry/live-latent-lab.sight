//! Bounded SD1/TAESD FP32 CHW transforms. No allocations or model runtime.
//! Model and VAE identities are caller-verified SHA256 digests.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentMeta {
    pub version: u32,
    pub width: u32,
    pub height: u32,
    pub stream: u64,
    pub epoch: u64,
    pub sequence: u64,
    pub model: [u8; 32],
    pub vae: [u8; 32],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LatentEdit {
    pub mode: u32,
    pub channels: u32,
    pub amount: f32,
    pub dx: i32,
    pub dy: i32,
    pub step: f32,
}
fn len(m: &LatentMeta) -> Option<usize> {
    if m.version != 1
        || !(8..=128).contains(&m.width)
        || !(8..=128).contains(&m.height)
        || m.width % 8 != 0
        || m.height % 8 != 0
        || m.stream == 0
        || m.epoch == 0
        || m.sequence == 0
        || m.model == [0; 32]
        || m.vae == [0; 32]
    {
        return None;
    }
    Some(m.width as usize * m.height as usize * 4)
}
fn values_valid(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite() && x.abs() <= 64.)
}
/// Returns false without modifying output on invalid inputs.
/// Modes: 0 identity, 1 suppress, 2 wrapped displacement, 3 quantize,
/// 4 compatible-source blend, 5 same-stream older-frame feedback.
pub fn process(
    m: &LatentMeta,
    input: &[f32],
    reference: Option<(&LatentMeta, &[f32])>,
    e: LatentEdit,
    out: &mut [f32],
) -> bool {
    if len(m) != Some(input.len())
        || out.len() != input.len()
        || e.mode > 5
        || e.channels > 15
        || !e.amount.is_finite()
        || !(0. ..=1.).contains(&e.amount)
        || !values_valid(input)
    {
        return false;
    }
    if e.mode == 3 && (!e.step.is_finite() || !(0.001..=64.).contains(&e.step)) {
        return false;
    }
    let r = if e.mode >= 4 {
        let Some((rm, r)) = reference else {
            return false;
        };
        if len(rm) != Some(r.len())
            || rm.width != m.width
            || rm.height != m.height
            || rm.model != m.model
            || rm.vae != m.vae
            || !values_valid(r)
            || (e.mode == 5
                && (rm.stream != m.stream || rm.epoch != m.epoch || rm.sequence >= m.sequence))
        {
            return false;
        }
        r
    } else {
        &[]
    };
    out.copy_from_slice(input);
    if e.mode == 0 || e.amount == 0. || e.channels == 0 {
        return true;
    }
    let w = m.width as usize;
    let h = m.height as usize;
    let plane = w * h;
    let dx = e.dx.rem_euclid(w as i32) as usize;
    let dy = e.dy.rem_euclid(h as i32) as usize;
    for c in 0..4 {
        if e.channels & (1 << c) == 0 {
            continue;
        }
        let offset = c * plane;
        for i in 0..plane {
            let index = offset + i;
            let original = input[index];
            let target = match e.mode {
                1 => 0.,
                2 => input[offset + ((i / w + h - dy) % h) * w + (i % w + w - dx) % w],
                3 => (original / e.step)
                    .round()
                    .mul_add(e.step, 0.)
                    .clamp(-64., 64.),
                4 | 5 => r[index],
                _ => original,
            };
            out[index] = if e.amount == 1. {
                target
            } else {
                (original * (1. - e.amount) + target * e.amount).clamp(-64., 64.)
            };
        }
    }
    true
}
fn aligned<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) % std::mem::align_of::<T>() == 0
}
fn disjoint(a: usize, b: usize, n: usize) -> bool {
    match (a.checked_add(n), b.checked_add(n)) {
        (Some(ae), Some(be)) => ae <= b || be <= a,
        _ => false,
    }
}
/// # Safety
/// Caller provides readable metadata and float allocations, and a writable
/// output allocation of the stated size. Metadata and parameters are copied
/// by value; inputs may alias one another, but may not overlap output.
/// No pointers retained. Returns 1 on success, 0 without output mutation.
#[no_mangle]
pub unsafe extern "C" fn sight_sd_latent_process_v1(
    m: LatentMeta,
    input: *const f32,
    input_len: usize,
    rm: LatentMeta,
    reference: *const f32,
    reference_len: usize,
    e: LatentEdit,
    out: *mut f32,
    out_len: usize,
) -> i32 {
    if len(&m) != Some(input_len)
        || out_len != input_len
        || !aligned(input)
        || !aligned(out)
        || !disjoint(input as usize, out as usize, input_len * 4)
    {
        return 0;
    }
    let r = if e.mode == 4 || e.mode == 5 {
        if len(&rm) != Some(reference_len)
            || reference_len != input_len
            || !aligned(reference)
            || !disjoint(reference as usize, out as usize, input_len * 4)
        {
            return 0;
        }
        Some((&rm, std::slice::from_raw_parts(reference, reference_len)))
    } else {
        None
    };
    i32::from(process(
        &m,
        std::slice::from_raw_parts(input, input_len),
        r,
        e,
        std::slice::from_raw_parts_mut(out, out_len),
    ))
}
