use sight_frame_core::sd_latent::*;
fn meta(stream: u64, seq: u64) -> LatentMeta {
    LatentMeta {
        version: 1,
        width: 8,
        height: 8,
        stream,
        epoch: 1,
        sequence: seq,
        model: [1; 32],
        vae: [2; 32],
    }
}
fn edit(mode: u32) -> LatentEdit {
    LatentEdit {
        mode,
        channels: 1,
        amount: 1.0,
        dx: 1,
        dy: 0,
        step: 2.0,
    }
}
#[test]
fn independent_channel_operations() {
    let a: Vec<f32> = (0..256).map(|i| (i % 64) as f32 / 2.0).collect();
    let mut out = vec![99.; 256];
    assert!(process(&meta(1, 1), &a, None, edit(1), &mut out));
    assert!(out[..64].iter().all(|&x| x == 0.));
    assert_eq!(&out[64..], &a[64..]);
    assert!(process(&meta(1, 1), &a, None, edit(2), &mut out));
    assert_eq!(&out[..8], &[3.5, 0., 0.5, 1., 1.5, 2., 2.5, 3.]);
    assert!(process(&meta(1, 1), &a, None, edit(3), &mut out));
    assert_eq!(&out[..8], &[0., 0., 2., 2., 2., 2., 4., 4.]);
    assert_eq!(&out[64..], &a[64..]);
}
#[test]
fn mix_and_feedback_respect_identity_and_history() {
    let a = vec![2.; 256];
    let b = vec![-4.; 256];
    let mut out = vec![77.; 256];
    let mut e = edit(4);
    e.amount = 0.25;
    assert!(process(
        &meta(1, 2),
        &a,
        Some((&meta(2, 8), &b)),
        e,
        &mut out
    ));
    assert_eq!(&out[..64], &[0.5; 64]);
    assert_eq!(&out[64..], &[2.; 192]);
    let mut wrong = meta(2, 8);
    wrong.vae[0] = 0;
    let saved = out.clone();
    assert!(!process(&meta(1, 2), &a, Some((&wrong, &b)), e, &mut out));
    assert_eq!(out, saved);
    e.mode = 5;
    e.amount = 1.;
    assert!(process(
        &meta(1, 2),
        &a,
        Some((&meta(1, 1), &b)),
        e,
        &mut out
    ));
    assert_eq!(&out[..64], &[-4.; 64]);
    let saved = out.clone();
    for prev in [
        meta(2, 1),
        meta(1, 2),
        meta(1, 3),
        LatentMeta {
            epoch: 2,
            ..meta(1, 1)
        },
    ] {
        assert!(!process(&meta(1, 2), &a, Some((&prev, &b)), e, &mut out));
        assert_eq!(out, saved);
    }
}
#[test]
fn validation_is_transactional_and_zero_amount_is_exact() {
    let mut a = vec![1.; 256];
    a[0] = -0.;
    let mut out = vec![77.; 256];
    let mut e = edit(2);
    e.amount = 0.;
    assert!(process(&meta(1, 1), &a, None, e, &mut out));
    assert_eq!(out[0].to_bits(), a[0].to_bits());
    assert_eq!(out, a);
    let saved = out.clone();
    a[255] = f32::NAN;
    assert!(!process(&meta(1, 1), &a, None, e, &mut out));
    assert_eq!(out, saved);
    a[255] = 65.;
    assert!(!process(&meta(1, 1), &a, None, e, &mut out));
    assert_eq!(out, saved);
    a[255] = 1.;
    e.amount = f32::NAN;
    assert!(!process(&meta(1, 1), &a, None, e, &mut out));
    assert_eq!(out, saved);
    assert!(!process(
        &LatentMeta {
            width: 0,
            ..meta(1, 1)
        },
        &a,
        None,
        edit(0),
        &mut out
    ));
    assert!(!process(&meta(1, 1), &a[..255], None, edit(0), &mut out));
}
