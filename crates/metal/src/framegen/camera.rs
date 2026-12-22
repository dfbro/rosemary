//! What frame generation needs to know of a camera, worked out from its
//! world-to-clip matrix alone, so no program has to describe more than where
//! that matrix lives.

/// Row-major: clip = M * position.
pub(crate) type Matrix = [[f64; 4]; 4];
type Vector = [f64; 3];

/// A 4x4 float matrix from `bytes`, stored by rows or by columns.
pub(crate) fn from_bytes(bytes: &[u8], columns: bool) -> Option<Matrix> {
    let floats: Vec<f64> = bytes
        .get(..64)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f64::from(f32::from_ne_bytes(*word)))
        .collect();
    let at = |r: usize, c: usize| {
        if columns {
            floats[4 * c + r]
        } else {
            floats[4 * r + c]
        }
    };
    Some(std::array::from_fn(|r| std::array::from_fn(|c| at(r, c))))
}

pub(super) fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

pub(super) fn invert(m: &Matrix) -> Option<Matrix> {
    let mut a: [[f64; 8]; 4] = std::array::from_fn(|r| {
        std::array::from_fn(|c| match c {
            0..4 => m[r][c],
            _ if c - 4 == r => 1.0,
            _ => 0.0,
        })
    });
    for c in 0..4 {
        let pivot = (c..4).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        a.swap(c, pivot);
        let d = a[c][c];
        if d == 0.0 || !d.is_finite() {
            return None;
        }
        a[c].iter_mut().for_each(|x| *x /= d);
        for r in (0..4).filter(|&r| r != c) {
            let k = a[r][c];
            let row = a[c];
            a[r].iter_mut().zip(row).for_each(|(x, y)| *x -= k * y);
        }
    }
    Some(std::array::from_fn(|r| {
        std::array::from_fn(|c| a[r][c + 4])
    }))
}

/// Rows first, as the bridge takes matrices.
pub(super) fn flat(m: &Matrix) -> [f32; 16] {
    std::array::from_fn(|i| m[i / 4][i % 4] as f32)
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: Vector, b: Vector) -> Vector {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn length(a: Vector) -> f64 {
    dot(a, a).sqrt()
}

fn normalize(a: Vector) -> Vector {
    let l = length(a);
    a.map(|v| v / l)
}

/// `rows * x = rhs`, by Cramer's rule.
fn solve(rows: [Vector; 3], rhs: Vector) -> Option<Vector> {
    let det = |m: [Vector; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let whole = det(rows);
    if whole == 0.0 || !whole.is_finite() {
        return None;
    }
    Some(std::array::from_fn(|column| {
        let mut replaced = rows;
        for (row, value) in replaced.iter_mut().zip(rhs) {
            row[column] = value;
        }
        det(replaced) / whole
    }))
}

#[derive(Debug)]
pub(super) struct View {
    pub position: Vector,
    pub forward: Vector,
    pub right: Vector,
    pub up: Vector,
    /// Distances along `forward` where depth is the near and far value.
    pub near: f64,
    pub far: f64,
    /// Vertical, in radians.
    pub fov: f64,
    pub aspect: f64,
    /// Depth falls with distance: 1 at near, 0 at far.
    pub inverted: bool,
    pub view_to_clip: Matrix,
}

/// A far plane at infinity, as a distance the bridge can take.
const INFINITE: f64 = f32::MAX as f64;

/// The camera a world-to-clip matrix describes. Clip x and y run right and
/// up, as in Metal.
pub(super) fn view(view_projection: &Matrix) -> Option<View> {
    let m = view_projection;
    let row = |r: usize| [m[r][0], m[r][1], m[r][2]];
    let screen = [row(0), row(1), row(3)];
    // Where clip x, y and w are all 0.
    let position = solve(screen, [-m[0][3], -m[1][3], -m[3][3]])?;
    // The direction from the camera through a point of the screen, scaled
    // to w = 1.
    let through = |x: f64, y: f64| solve(screen, [x, y, 1.0]);
    let centre = through(0.0, 0.0)?;
    let across = sub(through(1.0, 0.0)?, centre);
    let upward = sub(through(0.0, 1.0)?, centre);
    let half_height = length(upward) / length(centre);
    let half_width = length(across) / length(centre);
    let forward = normalize(centre);

    // Along `forward`, depth = a + b / distance.
    let w_per_unit = dot(row(3), forward);
    let a = dot(row(2), forward) / w_per_unit;
    let b = (dot(row(2), position) + m[2][3]) / w_per_unit;
    let inverted = b > 0.0;
    let (near_depth, far_depth) = if inverted { (1.0, 0.0) } else { (0.0, 1.0) };
    let distance_at = |depth: f64| b / (depth - a);
    let near = distance_at(near_depth);
    let far = Some(distance_at(far_depth))
        .filter(|far| far.is_finite() && *far > near)
        .unwrap_or(INFINITE);

    let right = normalize(across);
    let up = normalize(upward);
    let back = forward.map(|v| -v);
    let axis = |axis: Vector| [axis[0], axis[1], axis[2], -dot(axis, position)];
    let world_to_view: Matrix = [axis(right), axis(up), axis(back), [0.0, 0.0, 0.0, 1.0]];
    Some(View {
        position,
        forward,
        right,
        up,
        near,
        far,
        fov: 2.0 * half_height.atan(),
        aspect: half_width / half_height,
        inverted,
        view_to_clip: multiply(m, &invert(&world_to_view)?),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame's world-to-clip matrix from a game with reversed, nearly
    /// infinite depth, and the camera axes the same game stored beside it.
    const CAPTURED: Matrix = [
        [-1.0943857, 0.0, -0.80403847, -9.386094],
        [-0.21215145, 2.7240117, 0.2887617, -6819.8525],
        [
            0.0000005870203,
            0.0000001304171,
            -0.0000007989998,
            0.09966059,
        ],
        [-0.5870197, -0.13041697, 0.79899895, 339.50653],
    ];

    fn close(a: Vector, b: Vector, tolerance: f64) -> bool {
        length(sub(a, b)) < tolerance
    }

    #[test]
    fn finds_the_camera_of_a_reversed_depth_projection() {
        let view = view(&CAPTURED).expect("a camera");
        assert!(close(
            view.position,
            [2.0575883, 2505.3008, -14.474295],
            0.01
        ));
        assert!(close(
            view.forward,
            [-0.5870197, -0.13041697, 0.79899895],
            1e-4
        ));
        assert!(close(view.right, [-0.8058818, 0.0, -0.5920764], 1e-4));
        assert!(close(view.up, [-0.07721682, 0.99145925, 0.10510067], 1e-4));
        assert!(view.inverted);
        assert!((view.near - 0.1).abs() < 0.001, "near {}", view.near);
        assert!(view.far > 1000.0 * view.near, "far {}", view.far);
        assert!(
            (view.fov.to_degrees() - 40.0).abs() < 0.1,
            "fov {}",
            view.fov
        );
        assert!(
            (view.aspect - 1920.0 / 949.0).abs() < 0.01,
            "aspect {}",
            view.aspect
        );
    }

    #[test]
    fn the_view_to_clip_matrix_projects_like_the_whole() {
        let view = view(&CAPTURED).expect("a camera");
        let point = [10.0, 2500.0, 5.0, 1.0];
        let whole: Vec<f64> = CAPTURED
            .iter()
            .map(|r| (0..4).map(|c| r[c] * point[c]).sum())
            .collect();
        let relative = sub([point[0], point[1], point[2]], view.position);
        let in_view = [
            dot(view.right, relative),
            dot(view.up, relative),
            -dot(view.forward, relative),
            1.0,
        ];
        let parts: Vec<f64> = view
            .view_to_clip
            .iter()
            .map(|r| (0..4).map(|c| r[c] * in_view[c]).sum())
            .collect();
        for (a, b) in whole.iter().zip(&parts) {
            assert!(
                (a - b).abs() < 1e-3 * a.abs().max(1.0),
                "{whole:?} against {parts:?}"
            );
        }
    }

    #[test]
    fn reads_a_matrix_stored_by_columns() {
        let bytes: Vec<u8> = (0..16).flat_map(|i| (i as f32).to_ne_bytes()).collect();
        let rows = from_bytes(&bytes, false).expect("16 floats");
        let columns = from_bytes(&bytes, true).expect("16 floats");
        assert_eq!(rows[0][1], 1.0);
        assert_eq!(columns[0][1], 4.0);
        assert!(from_bytes(&bytes[..60], false).is_none());
    }
}
