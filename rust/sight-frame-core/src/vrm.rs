//! Allocation-free CPU deformation candidate. No OBS or model ownership.
pub type Vec3 = [f32; 3];
pub type Mat4 = [f32; 16];
pub const IDENTITY: Mat4 = [
    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
];

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub u: f32,
    pub v: f32,
    pub joints: [i32; 4],
    pub weights: [f32; 4],
}
#[derive(Clone, Copy)]
pub struct Morph<'a> {
    pub deltas: &'a [Vec3],
    pub weight: f32,
}

#[inline]
fn transform(m: &Mat4, p: Vec3) -> Vec3 {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

// Preserve scalar operation order, including non-unit weights and invalid joint
// fallback. Morph target-major traversal enables contiguous memory access.
pub fn deform_surface(
    vertices: &[Vertex],
    morphs: &[Morph<'_>],
    palette: &[Mat4],
    fallback: &Mat4,
    output: &mut [Vec3],
) -> bool {
    if vertices.len() != output.len() || morphs.iter().any(|m| m.deltas.len() != vertices.len()) {
        return false;
    }
    for (v, p) in vertices.iter().zip(output.iter_mut()) {
        *p = v.position;
    }
    for morph in morphs {
        if morph.weight <= 0. {
            continue;
        }
        for (p, d) in output.iter_mut().zip(morph.deltas) {
            p[0] += d[0] * morph.weight;
            p[1] += d[1] * morph.weight;
            p[2] += d[2] * morph.weight;
        }
    }
    for (v, p) in vertices.iter().zip(output.iter_mut()) {
        let mut mixed = [0.; 3];
        let mut sum = 0.;
        for (&joint, &w) in v.joints.iter().zip(&v.weights) {
            if w <= 0. {
                continue;
            }
            let Some(matrix) = palette.get(joint as usize) else {
                continue;
            };
            let q = transform(matrix, *p);
            mixed[0] += q[0] * w;
            mixed[1] += q[1] * w;
            mixed[2] += q[2] * w;
            sum += w;
        }
        *p = if sum > 0. {
            [mixed[0] / sum, mixed[1] / sum, mixed[2] / sum]
        } else {
            transform(fallback, *p)
        };
    }
    true
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawMorph {
    pub deltas: *const Vec3,
    pub weight: f32,
}

// Check arithmetic, alignment and overlap before forming slices. Allocation
// validity is necessarily the foreign caller's responsibility.
fn range<T>(ptr: *const T, len: usize) -> Option<(usize, usize)> {
    if len == 0 {
        return Some((0, 0));
    }
    let start = ptr as usize;
    let bytes = len.checked_mul(std::mem::size_of::<T>())?;
    if ptr.is_null() || !ptr.is_aligned() || bytes > isize::MAX as usize {
        return None;
    }
    Some((start, start.checked_add(bytes)?))
}
fn overlaps(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < a.1 && b.0 < b.1 && a.0 < b.1 && b.0 < a.1
}

/// # Safety
/// All nonempty inputs and output must refer to valid allocations of the
/// specified type/length for this call; no concurrent writes, no output alias.
/// The function retains no pointers. A rejected contract leaves output alone.
#[no_mangle]
pub unsafe extern "C" fn sight_vrm_deform_surface_v1(
    vertices: *const Vertex,
    count: usize,
    morphs: *const RawMorph,
    morph_count: usize,
    palette: *const Mat4,
    joint_count: usize,
    fallback: *const Mat4,
    output: *mut Vec3,
    output_count: usize,
) -> i32 {
    if count == 0 || count != output_count || morph_count > 128 {
        return 0;
    }
    let Some(dst) = range(output, output_count) else {
        return 0;
    };
    for input in [
        range(vertices, count),
        range(morphs, morph_count),
        range(palette, joint_count),
        range(fallback, 1),
    ] {
        let Some(input) = input else {
            return 0;
        };
        if overlaps(input, dst) {
            return 0;
        }
    }
    let descriptors = if morph_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(morphs, morph_count) }
    };
    let mut targets = [Morph {
        deltas: &[],
        weight: 0.,
    }; 128];
    for (index, raw) in descriptors.iter().enumerate() {
        let Some(input) = range(raw.deltas, count) else {
            return 0;
        };
        if overlaps(input, dst) {
            return 0;
        }
        targets[index] = Morph {
            deltas: unsafe { std::slice::from_raw_parts(raw.deltas, count) },
            weight: raw.weight,
        };
    }
    let matrices = if joint_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(palette, joint_count) }
    };
    i32::from(deform_surface(
        unsafe { std::slice::from_raw_parts(vertices, count) },
        &targets[..morph_count],
        matrices,
        unsafe { &*fallback },
        unsafe { std::slice::from_raw_parts_mut(output, output_count) },
    ))
}
