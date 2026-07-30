pub(crate) fn borrowed(owned: &[Vec<f32>]) -> Vec<(u64, &[f32])> {
    owned
        .iter()
        .enumerate()
        .map(|(index, vector)| {
            (
                u64::try_from(index).expect("key fits u64"),
                vector.as_slice(),
            )
        })
        .collect()
}

pub(crate) fn corpus(count: usize, dimensions: usize) -> Vec<Vec<f32>> {
    let clusters = count.clamp(1, 256);
    (0..count)
        .map(|index| {
            let cluster = index % clusters;
            (0..dimensions)
                .map(|dimension| {
                    let center = sample(
                        u64::try_from(cluster)
                            .expect("cluster fits u64")
                            .rotate_left(17)
                            ^ u64::try_from(dimension).expect("dimension fits u64"),
                    );
                    let noise = sample(
                        u64::try_from(index)
                            .expect("index fits u64")
                            .rotate_left(29)
                            ^ u64::try_from(dimension)
                                .expect("dimension fits u64")
                                .rotate_left(7),
                    );
                    center.mul_add(0.92, noise * 0.08)
                })
                .collect()
        })
        .collect()
}

fn sample(seed: u64) -> f32 {
    let bits = splitmix64(seed) >> 40;
    let unit = bits as f32 / ((1_u32 << 24) - 1) as f32;
    unit.mul_add(2.0, -1.0)
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d_49bb_1331_11eb);
    value ^ (value >> 31)
}
