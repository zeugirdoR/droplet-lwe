// Fast O(d)-per-swap LLL reducer (Cohen Algorithm 2.6.3 with periodic MGS refresh & i128 basis).
use std::io::{self, Read, Write};

fn full_mgs(basis: &Vec<Vec<i128>>, b_star: &mut Vec<Vec<f64>>, mu: &mut Vec<Vec<f64>>, b_norm: &mut Vec<f64>) {
    let d = basis.len();
    for i in 0..d {
        for l in 0..d {
            b_star[i][l] = basis[i][l] as f64;
        }
        for j in 0..i {
            let mut dot = 0.0f64;
            for l in 0..d {
                dot += b_star[i][l] * b_star[j][l];
            }
            let m = if b_norm[j] > 1e-12 { dot / b_norm[j] } else { 0.0 };
            mu[i][j] = m;
            for l in 0..d {
                b_star[i][l] -= m * b_star[j][l];
            }
        }
        let mut sq = 0.0f64;
        for l in 0..d {
            sq += b_star[i][l] * b_star[i][l];
        }
        b_norm[i] = sq;
    }
}

fn red(basis: &mut Vec<Vec<i128>>, mu: &mut Vec<Vec<f64>>, k: usize, l: usize, d: usize) {
    let q = mu[k][l].round();
    if q.abs() >= 1.0 {
        let q_int = q as i128;
        for col in 0..d {
            basis[k][col] -= q_int * basis[l][col];
        }
        mu[k][l] -= q;
        for j in 0..l {
            mu[k][j] -= q * mu[l][j];
        }
    }
}

fn lll_reduce(basis: &mut Vec<Vec<i128>>, delta: f64) {
    let d = basis.len();
    let mut b_star = vec![vec![0.0f64; d]; d];
    let mut mu = vec![vec![0.0f64; d]; d];
    let mut b_norm = vec![0.0f64; d];

    full_mgs(basis, &mut b_star, &mut mu, &mut b_norm);

    let mut k: usize = 1;
    let mut swaps: usize = 0;

    while k < d {
        red(basis, &mut mu, k, k - 1, d);
        let mu_kk1 = mu[k][k - 1];
        if b_norm[k] < (delta - mu_kk1 * mu_kk1) * b_norm[k - 1] {
            // Cohen Alg 2.6.3 SWAP(k): O(d) operations!
            let b_new = b_norm[k] + mu_kk1 * mu_kk1 * b_norm[k - 1];
            if b_new <= 1e-12 {
                full_mgs(basis, &mut b_star, &mut mu, &mut b_norm);
                k = 1;
                continue;
            }
            let mu_new = mu_kk1 * b_norm[k - 1] / b_new;
            b_norm[k] = b_norm[k - 1] * b_norm[k] / b_new;
            b_norm[k - 1] = b_new;
            mu[k][k - 1] = mu_new;

            basis.swap(k, k - 1);
            for j in 0..(k - 1) {
                let tmp = mu[k - 1][j];
                mu[k - 1][j] = mu[k][j];
                mu[k][j] = tmp;
            }
            for i in (k + 1)..d {
                let t = mu[i][k];
                mu[i][k] = mu[i][k - 1] - mu_kk1 * t;
                mu[i][k - 1] = t + mu_new * mu[i][k];
            }

            swaps += 1;
            if swaps % 2500 == 0 {
                full_mgs(basis, &mut b_star, &mut mu, &mut b_norm);
            }
            if swaps > d * d * 25 {
                break;
            }
            if k > 1 {
                k -= 1;
            }
        } else {
            for l in (0..(k - 1)).rev() {
                red(basis, &mut mu, k, l, d);
            }
            k += 1;
        }
    }
}

fn main() {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).unwrap();
    if input.len() < 8 {
        return;
    }
    let d = u64::from_le_bytes(input[0..8].try_into().unwrap()) as usize;
    let mut basis = vec![vec![0i128; d]; d];
    let mut offset = 8;
    for i in 0..d {
        for j in 0..d {
            let val = i64::from_le_bytes(input[offset..offset + 8].try_into().unwrap()) as i128;
            basis[i][j] = val;
            offset += 8;
        }
    }
    lll_reduce(&mut basis, 0.99);
    let mut out = Vec::with_capacity(d * d * 8);
    for i in 0..d {
        for j in 0..d {
            let v64 = basis[i][j].clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            out.extend_from_slice(&v64.to_le_bytes());
        }
    }
    io::stdout().write_all(&out).unwrap();
}
