// Fast multi-threaded Rust Riemann-Siegel Z(t) evaluator for Smoke Test B2.
// Usage: smoke_b2_zeta <T_start> <n_blocks> <pts_per_block>
// Evaluates log|zeta(1/2 + it)| across n_blocks consecutive intervals of length 2*pi,
// outputting binary f64 array of shape (n_blocks, pts_per_block) to stdout.
use std::env;
use std::f64::consts::PI;
use std::io::{self, Write};
use std::thread;

#[inline]
fn hardy_theta(t: f64) -> f64 {
    let half_t = 0.5 * t;
    let inv_t = 1.0 / t;
    let inv_t2 = inv_t * inv_t;
    half_t * (t / (2.0 * PI)).ln() - half_t - PI / 8.0
        + inv_t / 48.0
        + 7.0 * inv_t * inv_t2 / 5760.0
}

#[inline]
fn rs_c0(p: f64) -> f64 {
    let denom = (2.0 * PI * p).cos();
    if denom.abs() > 1e-5 {
        (2.0 * PI * (p * p - p - 0.0625)).cos() / denom
    } else {
        // Smooth L'Hopital expansion near p = 0.25 or p = 0.75
        let target = if (p - 0.25).abs() < 0.25 { 0.25 } else { 0.75 };
        let eps = p - target;
        if target == 0.25 {
            0.5 - PI * eps * 0.0 + (2.0 * PI * ((target + eps).powi(2) - (target + eps) - 0.0625 + 1e-7)).cos()
                / (2.0 * PI * (target + eps + 1e-7)).cos()
        } else {
            (2.0 * PI * ((target + eps + 1e-7).powi(2) - (target + eps + 1e-7) - 0.0625)).cos()
                / (2.0 * PI * (target + eps + 1e-7)).cos()
        }
    }
}

fn zeta_half_abs(t: f64) -> f64 {
    let x = (t / (2.0 * PI)).sqrt();
    let m = x.floor() as usize;
    let p = x - (m as f64);
    let theta = hardy_theta(t);

    let mut sum = 0.0f64;
    for n in 1..=m {
        let nf = n as f64;
        sum += (theta - t * nf.ln()).cos() / nf.sqrt();
    }
    let main_term = 2.0 * sum;
    let sign = if (m - 1) % 2 == 0 { 1.0 } else { -1.0 };
    let rem = sign * x.powf(-0.5) * rs_c0(p);
    (main_term + rem).abs()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let t_start: f64 = args[1].parse().unwrap();
    let n_blocks: usize = args[2].parse().unwrap();
    let pts_per_block: usize = args[3].parse().unwrap();

    let total_pts = n_blocks * pts_per_block;
    let dt = (2.0 * PI) / (pts_per_block as f64);
    let n_threads = 12usize;
    let chunk_size = (total_pts + n_threads - 1) / n_threads;

    let mut handles = Vec::new();
    for th in 0..n_threads {
        let start_idx = th * chunk_size;
        let end_idx = ((th + 1) * chunk_size).min(total_pts);
        if start_idx >= end_idx {
            continue;
        }
        handles.push(thread::spawn(move || {
            let mut buf = Vec::with_capacity(end_idx - start_idx);
            for idx in start_idx..end_idx {
                let t = t_start + (idx as f64) * dt;
                let v = zeta_half_abs(t).max(1e-12).ln();
                buf.push(v);
            }
            buf
        }));
    }

    let mut out_bytes = Vec::with_capacity(total_pts * 8);
    for h in handles {
        let chunk = h.join().unwrap();
        for v in chunk {
            out_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    io::stdout().write_all(&out_bytes).unwrap();
}
