//! What a recipe pin materializes against what shipping the same bytes
//! costs: two elementwise f64 ops, a square and a degree-15 sine polynomial,
//! and a dense f32 matrix product, each pinned at several sizes on a team as
//! wide as the device.
//!
//! The ops are composed with `--fmad=false`, and each has a host twin doing
//! the same IEEE operations in the same order, so the bytes agree to the
//! bit. An op's first call is a small one, which proves that. Each size then
//! runs `rounds` calls through `pin_recipe`, timed from the call to the op's
//! completion, with the output read back and compared with the host twin's
//! bytes on the first and last round. Beside them are the same bytes shipped
//! with `pin_bulk` and computed on one host thread.
//!
//! Rows: `HOST`, `PROOF op residual_bytes`, `ROW op bytes round route ms
//! gb_per_s`, and per size `SIZE op bytes route device_gb_per_s
//! host_gb_per_s bus_gb_per_s ship_gb_per_s host_compute_ms
//! median_recipe_gb_per_s`. Requires a CUDA device and NVRTC.
//!
//! ```sh
//! cargo run --release --example gpu_recipe_pins -- 8 512
//! ```

use std::time::{Duration, Instant};

use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, ResidentHandle};

const OP_SQUARE: u32 = 100;
const OP_SINE: u32 = 101;
const OP_PRODUCT: u32 = 102;

/// The three ops. Thread 0 of each block reads the arguments once, and each
/// block takes every `team_size`-th stride of the output.
const OPS: &str = r#"
__shared__ long long recipe_a;
__shared__ long long recipe_b;
__shared__ unsigned recipe_n;

__device__ double recipe_sine(double x)
{
    const double s = x * x;
    double p = -7.647163731819816e-13;
    p = p * s + 1.6059043836821613e-10;
    p = p * s + -2.505210838544172e-08;
    p = p * s + 2.755731922398589e-06;
    p = p * s + -0.0001984126984126984;
    p = p * s + 0.008333333333333333;
    p = p * s + -0.16666666666666666;
    return x + x * s * p;
}

extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload, unsigned team_rank, unsigned team_size)
{
    if (threadIdx.x == 0u) {
        const unsigned inputs = *(volatile unsigned*)payload;
        recipe_a = *(volatile long long*)(payload + 8u);
        recipe_b = inputs > 1u ? *(volatile long long*)(payload + 24u) : 0;
        recipe_n = inputs > 1u ? *(volatile unsigned*)(payload + 40u) : 0u;
    }
    __syncthreads();
    const unsigned first = threadIdx.x + blockDim.x * team_rank;
    const unsigned stride = blockDim.x * team_size;
    if (op == 100u || op == 101u) {
        const double* x = (const double*)(block + recipe_a);
        double* y = (double*)block;
        const unsigned n = count / 8u;
        if (op == 100u) {
            for (unsigned i = first; i < n; i += stride) y[i] = x[i] * x[i];
        } else {
            for (unsigned i = first; i < n; i += stride) y[i] = recipe_sine(x[i]);
        }
        return 0u;
    }
    if (op == 102u) {
        const float* a = (const float*)(block + recipe_a);
        const float* b = (const float*)(block + recipe_b);
        float* c = (float*)block;
        const unsigned n = recipe_n;
        const unsigned total = n * n;
        for (unsigned e = first; e < total; e += stride) {
            const unsigned i = e / n;
            const unsigned j = e - i * n;
            float sum = 0.0f;
            for (unsigned k = 0u; k < n; ++k) sum = sum + a[i * n + k] * b[k * n + j];
            c[e] = sum;
        }
        return 0u;
    }
    return 1u;
}
"#;

fn sine(x: f64) -> f64 {
    let s = x * x;
    let mut p = -7.647163731819816e-13;
    p = p * s + 1.6059043836821613e-10;
    p = p * s + -2.505210838544172e-08;
    p = p * s + 2.755731922398589e-06;
    p = p * s + -0.0001984126984126984;
    p = p * s + 0.008333333333333333;
    p = p * s + -0.16666666666666666;
    x + x * s * p
}

fn f64_op(input: &[u8], output: &mut [u8], f: impl Fn(f64) -> f64) {
    for (slot, chunk) in output.as_chunks_mut::<8>().0.iter_mut().zip(input.as_chunks::<8>().0) {
        *slot = f(f64::from_le_bytes(*chunk)).to_le_bytes();
    }
}

fn square_host(inputs: &[&[u8]], _params: &[u8], output: &mut [u8]) {
    f64_op(inputs[0], output, |x| x * x);
}

fn sine_host(inputs: &[&[u8]], _params: &[u8], output: &mut [u8]) {
    f64_op(inputs[0], output, sine);
}

/// `c = a * b` for `n` by `n` f32 matrices whose side is the first four
/// bytes of `params`. Each element adds its terms in `k` order, as the
/// device's does.
fn product_host(inputs: &[&[u8]], params: &[u8], output: &mut [u8]) {
    let n = match params.first_chunk::<4>() {
        Some(side) => u32::from_le_bytes(*side) as usize,
        None => panic!("the product takes its side as a param"),
    };
    let read = |bytes: &[u8]| -> Vec<f32> {
        bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect()
    };
    let (a, b) = (read(inputs[0]), read(inputs[1]));
    let mut c = vec![0.0f32; n * n];
    for (a_row, c_row) in a.chunks_exact(n).zip(c.chunks_exact_mut(n)) {
        for (a_ik, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
            for (cell, b_kj) in c_row.iter_mut().zip(b_row) {
                *cell += a_ik * b_kj;
            }
        }
    }
    for (slot, value) in output.as_chunks_mut::<4>().0.iter_mut().zip(&c) {
        *slot = value.to_le_bytes();
    }
}

fn arg(n: usize, default: usize) -> usize {
    match std::env::args().nth(n) {
        None => default,
        Some(text) => match text.parse() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("argument {n} is not a count: {text:?} ({e})");
                std::process::exit(2);
            }
        },
    }
}

/// `count` f64 values in about [-1.5, 1.5], each with low bits a square and
/// a polynomial round.
fn angles(count: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count << 3);
    let mut x = 0.123456789012345f64;
    for _ in 0..count {
        x = (x * 1.618_033_988_749_895 + 0.381_966_011_250_105_1).fract();
        bytes.extend_from_slice(&((x - 0.5) * 3.0).to_le_bytes());
    }
    bytes
}

/// An `n` by `n` f32 matrix with no denormal in it or in its product.
fn matrix(n: usize, seed: f32) -> Vec<u8> {
    (0..n * n)
        .flat_map(|e| (seed + (e % 1009) as f32 * 1.0e-3).to_le_bytes())
        .collect()
}

fn pin_input(peer: &mut GpuPeer, data: &[u8]) -> ResidentHandle {
    match peer.pin_bulk(data) {
        Ok(handle) => handle,
        Err(e) => {
            eprintln!("FAIL pin an input of {} bytes: {e:?}", data.len());
            std::process::exit(1);
        }
    }
}

/// An op's first call, on a small input, whose residual is what admits it.
fn prove(peer: &mut GpuPeer, name: &str, op: u32, inputs: &[&ResidentHandle], params: &[u8], bytes: usize, failures: &mut u32) {
    match peer.pin_recipe(op, inputs, params, bytes) {
        Ok(pin) => {
            if let Err(e) = peer.unpin(pin.handle) {
                eprintln!("FAIL unpin {name}'s proof: {e:?}");
                *failures += 1;
            }
        }
        Err(e) => {
            eprintln!("FAIL {name}'s first call: {e:?}");
            *failures += 1;
        }
    }
    println!("PROOF op={name} residual_bytes={:?}", peer.recipe_residual(op));
}

struct Case<'a> {
    name: &'a str,
    op: u32,
    inputs: &'a [&'a ResidentHandle],
    params: &'a [u8],
    want: &'a [u8],
    host_compute_ms: f64,
    ship_gb_per_s: f64,
}

fn run_size(peer: &mut GpuPeer, case: &Case<'_>, rounds: usize, failures: &mut u32) {
    let bytes = case.want.len();
    let mut rates = Vec::with_capacity(rounds);
    let mut back = vec![0u8; bytes];
    for round in 0..rounds {
        let t0 = Instant::now();
        let pin = match peer.pin_recipe(case.op, case.inputs, case.params, bytes) {
            Ok(pin) => pin,
            Err(e) => {
                eprintln!("FAIL {} at {bytes} bytes, round {round}: {e:?}", case.name);
                *failures += 1;
                return;
            }
        };
        let route = if pin.ticket.is_some() { "device" } else { "host" };
        if let Some(ticket) = pin.ticket
            && let Err(e) = peer.wait(ticket, Duration::from_secs(60))
        {
            eprintln!("FAIL {} at {bytes} bytes, round {round}, wait: {e:?}", case.name);
            *failures += 1;
            return;
        }
        let elapsed = t0.elapsed();
        if let Some(ticket) = pin.ticket
            && let Err(e) = peer.reap(ticket)
        {
            eprintln!("FAIL {} at {bytes} bytes, round {round}, reap: {e:?}", case.name);
            *failures += 1;
            return;
        }
        let gb_per_s = bytes as f64 / elapsed.as_nanos().max(1) as f64;
        rates.push(gb_per_s);
        println!(
            "ROW op={} bytes={bytes} round={round} route={route} ms={:.3} gb_per_s={gb_per_s:.2}",
            case.name,
            elapsed.as_secs_f64() * 1e3
        );
        if round == 0 || round + 1 == rounds {
            if let Err(e) = peer.fetch_bulk(&pin.handle, &mut back) {
                eprintln!("FAIL {} at {bytes} bytes, round {round}, read back: {e:?}", case.name);
                *failures += 1;
            } else if back != case.want {
                let differing = back.iter().zip(case.want).filter(|(a, b)| a != b).count();
                eprintln!("FAIL {} at {bytes} bytes, round {round}: {differing} bytes differ from the host's", case.name);
                *failures += 1;
            }
        }
        if let Err(e) = peer.unpin(pin.handle) {
            eprintln!("FAIL {} at {bytes} bytes, round {round}, unpin: {e:?}", case.name);
            *failures += 1;
        }
    }
    rates.sort_by(f64::total_cmp);
    let median = rates[rates.len() / 2];
    match peer.recipe_rates(case.op, bytes) {
        Some(rated) => println!(
            "SIZE op={} bytes={bytes} route={} device_gb_per_s={:.2} host_gb_per_s={} bus_gb_per_s={:.2} ship_gb_per_s={:.2} host_compute_ms={:.2} median_recipe_gb_per_s={median:.2}",
            case.name,
            if rated.on_device { "device" } else { "host" },
            rated.device_gb_per_s,
            rated.host_gb_per_s.map_or_else(|| "none".to_string(), |rate| format!("{rate:.2}")),
            rated.bus_gb_per_s,
            case.ship_gb_per_s,
            case.host_compute_ms,
        ),
        None => {
            eprintln!("FAIL {} at {bytes} bytes has no rates", case.name);
            *failures += 1;
        }
    }
}

/// The time of `pin_bulk` for these bytes, as gigabytes per second, best of
/// three.
fn ship_rate(peer: &mut GpuPeer, data: &[u8], failures: &mut u32) -> f64 {
    let mut best = 0.0f64;
    for _ in 0..3 {
        let t0 = Instant::now();
        match peer.pin_bulk(data) {
            Ok(handle) => {
                best = best.max(data.len() as f64 / t0.elapsed().as_nanos().max(1) as f64);
                if let Err(e) = peer.unpin(handle) {
                    eprintln!("FAIL unpin a shipped span: {e:?}");
                    *failures += 1;
                }
            }
            Err(e) => {
                eprintln!("FAIL ship {} bytes: {e:?}", data.len());
                *failures += 1;
            }
        }
    }
    best
}

fn main() {
    let rounds = arg(1, 8);
    let top_mib = arg(2, 512);
    let config = GpuPeerConfig {
        user_ops_cuda: Some(OPS.to_string()),
        user_ops_nvrtc_options: vec!["--fmad=false".to_string()],
        lanes: 1,
        blocks_per_lane: 256,
        // Room for the top size's input, output and shipped copy.
        vram_block_bytes: 1 << 20,
        vram_blocks: (top_mib * 3 + 64) as u32,
        ..GpuPeerConfig::default()
    };
    let mut peer = match GpuPeer::init(config) {
        Ok(peer) => peer,
        Err(e) => {
            eprintln!("no peer: {e:?}");
            std::process::exit(2);
        }
    };
    println!("HOST rounds={rounds} top_mib={top_mib} team_size={}", peer.team_size());
    for (op, name) in [(OP_SQUARE, "square"), (OP_SINE, "sine"), (OP_PRODUCT, "product")] {
        let registered = match op {
            OP_SQUARE => peer.register_recipe(op, square_host),
            OP_SINE => peer.register_recipe(op, sine_host),
            _ => peer.register_recipe(op, product_host),
        };
        if let Err(e) = registered {
            eprintln!("FAIL register {name}: {e:?}");
            std::process::exit(1);
        }
    }
    let mut failures = 0u32;

    let small = angles(1024);
    let small_x = pin_input(&mut peer, &small);
    prove(&mut peer, "square", OP_SQUARE, &[&small_x], &[], small.len(), &mut failures);
    prove(&mut peer, "sine", OP_SINE, &[&small_x], &[], small.len(), &mut failures);
    let (side, a_small, b_small) = (64usize, matrix(64, 0.5), matrix(64, 1.25));
    let a_h = pin_input(&mut peer, &a_small);
    let b_h = pin_input(&mut peer, &b_small);
    let side_param = (side as u32).to_le_bytes();
    prove(&mut peer, "product", OP_PRODUCT, &[&a_h, &b_h], &side_param, side * side * 4, &mut failures);
    for handle in [small_x, a_h, b_h] {
        if let Err(e) = peer.unpin(handle) {
            eprintln!("FAIL unpin a proof's input: {e:?}");
            failures += 1;
        }
    }

    for kib in [4usize, 16, 64, 256, 1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 19] {
        if kib > top_mib << 10 {
            break;
        }
        let source = angles((kib << 10) >> 3);
        let x = pin_input(&mut peer, &source);
        for (op, name, host) in [
            (OP_SQUARE, "square", square_host as fn(&[&[u8]], &[u8], &mut [u8])),
            (OP_SINE, "sine", sine_host),
        ] {
            let mut want = vec![0u8; source.len()];
            let t0 = Instant::now();
            host(&[&source], &[], &mut want);
            let host_compute_ms = t0.elapsed().as_secs_f64() * 1e3;
            let ship_gb_per_s = ship_rate(&mut peer, &want, &mut failures);
            let case = Case { name, op, inputs: &[&x], params: &[], want: &want, host_compute_ms, ship_gb_per_s };
            run_size(&mut peer, &case, rounds, &mut failures);
        }
        if let Err(e) = peer.unpin(x) {
            eprintln!("FAIL unpin an input: {e:?}");
            failures += 1;
        }
    }

    for side in [32usize, 64, 128, 256, 512, 1024, 2048] {
        let (a, b) = (matrix(side, 0.5), matrix(side, 1.25));
        let a_h = pin_input(&mut peer, &a);
        let b_h = pin_input(&mut peer, &b);
        let params = (side as u32).to_le_bytes();
        let mut want = vec![0u8; a.len()];
        let t0 = Instant::now();
        product_host(&[&a, &b], &params, &mut want);
        let host_compute_ms = t0.elapsed().as_secs_f64() * 1e3;
        let ship_gb_per_s = ship_rate(&mut peer, &want, &mut failures);
        let case = Case {
            name: "product",
            op: OP_PRODUCT,
            inputs: &[&a_h, &b_h],
            params: &params,
            want: &want,
            host_compute_ms,
            ship_gb_per_s,
        };
        run_size(&mut peer, &case, rounds, &mut failures);
        for handle in [a_h, b_h] {
            if let Err(e) = peer.unpin(handle) {
                eprintln!("FAIL unpin a product's input: {e:?}");
                failures += 1;
            }
        }
    }

    let (stalls, depth) = peer.barrier_stalls();
    println!(
        "GPU_RECIPE_PINS_DONE failures={failures} barrier_stalls={stalls} stall_depth={depth} barrier_wait_max_ns={}",
        peer.barrier_wait_max_ns()
    );
    if failures > 0 {
        std::process::exit(1);
    }
}
