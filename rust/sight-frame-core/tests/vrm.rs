use sight_frame_core::vrm::{deform_surface, Morph, Vertex, IDENTITY};

#[test]
fn ordered_morphs_and_weighted_skinning() {
    let mut moved = IDENTITY;
    moved[12] = 4.0;
    let vertices = [
        Vertex {
            position: [1., 2., 3.],
            joints: [0, 1, -1, 9],
            weights: [0.25, 0.5, 0.1, 0.1],
            ..Default::default()
        },
        Vertex {
            position: [2., 3., 4.],
            ..Default::default()
        },
    ];
    let first = [[1., 0., 0.], [0., 1., 0.]];
    let second = [[0., 2., 0.], [0., 0., 2.]];
    let targets = [
        Morph {
            deltas: &first,
            weight: 0.5,
        },
        Morph {
            deltas: &second,
            weight: 0.25,
        },
    ];
    let mut output = [[0.; 3]; 2];
    assert!(deform_surface(
        &vertices,
        &targets,
        &[IDENTITY, moved],
        &moved,
        &mut output
    ));
    assert_eq!(output[0], [(1.5 * 0.25 + 5.5 * 0.5) / 0.75, 2.5, 3.]);
    assert_eq!(output[1], [6., 3.5, 4.5]);
    assert!(deform_surface(&vertices, &[], &[], &IDENTITY, &mut output));
    assert_eq!(output[1], [2., 3., 4.]);
}

#[test]
fn invalid_lengths_do_not_modify_destination() {
    let vertices = [Vertex::default(); 2];
    let bad = [[1.; 3]];
    let mut output = [[99.; 3]; 2];
    assert!(!deform_surface(
        &vertices,
        &[Morph {
            deltas: &bad,
            weight: 1.
        }],
        &[],
        &IDENTITY,
        &mut output
    ));
    assert_eq!(output, [[99.; 3]; 2]);
    assert!(!deform_surface(
        &vertices,
        &[],
        &[],
        &IDENTITY,
        &mut output[..1]
    ));
    assert_eq!(output, [[99.; 3]; 2]);
}

#[test]
fn ffi_rejects_invalid_contract_before_writing() {
    use sight_frame_core::vrm::{sight_vrm_deform_surface_v1 as run, RawMorph};
    let vertices = [Vertex::default(); 2];
    let mut output = [[99.; 3]; 2];
    let invalid = RawMorph {
        deltas: std::ptr::null(),
        weight: 1.,
    };
    unsafe {
        assert_eq!(
            run(
                vertices.as_ptr(),
                2,
                &invalid,
                1,
                std::ptr::null(),
                0,
                &IDENTITY,
                output.as_mut_ptr(),
                2
            ),
            0
        );
        assert_eq!(
            run(
                vertices.as_ptr(),
                2,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &IDENTITY,
                output.as_mut_ptr(),
                1
            ),
            0
        );
        let alias = RawMorph {
            deltas: output.as_ptr(),
            weight: 1.,
        };
        assert_eq!(
            run(
                vertices.as_ptr(),
                2,
                &alias,
                1,
                std::ptr::null(),
                0,
                &IDENTITY,
                output.as_mut_ptr(),
                2
            ),
            0
        );
        assert_eq!(output, [[99.; 3]; 2]);
        assert_eq!(
            run(
                vertices.as_ptr(),
                2,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                &IDENTITY,
                output.as_mut_ptr(),
                2
            ),
            1
        );
        assert_eq!(output, [[0.; 3]; 2]);
    }
}
