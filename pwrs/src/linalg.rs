//! Batched linear algebra on the running GPU peer, and the crate's CPU
//! reference for each operation.
//!
//! Every matrix is row-major and a batch is its matrices packed back to
//! back, as the crate takes them. Shapes are checked here before anything
//! gets to the device, because the device path pins every operand into
//! the peer's resident pool before it checks a dimension, and a refusal
//! after pinning leaves those blocks held.
//!
//! -OnCpu runs the crate's single-threaded reference for the same
//! operation, which needs no device and no peer: the device kernels are
//! tested against it, so it is also the reference to compare a device
//! result with.

use pwrs::prelude::*;

use flynnel::gpu_peer::linalg::{self, EinsumSpec, JacobiShape, LINALG_MAX_N, LINALG_THR_MAX_N};
use flynnel::gpu_peer::ozaki;

use crate::gpupeer::{JacobiShapeKind, peer_err, with_running};
use crate::host::arg_err;
use crate::numbers::Doubles;
use crate::validate::above_zero_u32;

/// Refuses an array whose length is not the batch's.
pub(crate) fn check_len(name: &str, got: usize, want: usize, shape: &str) -> PsResult<()> {
    if got == want {
        return Ok(());
    }
    Err(arg_err(format!(
        "{name} has {got} element(s) and {shape} needs {want}; a batch is its matrices packed \
         back to back, row-major"
    ))
    .terminating())
}

/// Refuses a dimension past the device kernels' largest.
pub(crate) fn check_max(name: &str, v: u32) -> PsResult<()> {
    if v as usize <= LINALG_MAX_N {
        return Ok(());
    }
    Err(arg_err(format!(
        "{name} is {v} and the device kernels take at most {LINALG_MAX_N}; -OnCpu has no limit"
    ))
    .terminating())
}

/// The Jacobi shape a call names, or the crate's default for it.
fn jacobi_shape(asked: Option<JacobiShapeKind>, n: u32, batch: u32) -> PsResult<JacobiShape> {
    let shape = match asked {
        Some(s) => s.into(),
        None => linalg::jacobi_shape_for(n as usize, batch as usize),
    };
    if matches!(shape, JacobiShape::ThreadPerMatrix) && n as usize > LINALG_THR_MAX_N {
        return Err(arg_err(format!(
            "a thread per matrix takes at most {LINALG_THR_MAX_N} rows and this has {n}"
        ))
        .terminating());
    }
    Ok(shape)
}

// ---------------------------------------------------------------------
// GEMM
// ---------------------------------------------------------------------

/// How a batched GEMM is computed.
#[psenum(name = "Flynnel.GpuGemmMethod")]
#[derive(Clone, Copy, Default)]
pub enum GpuGemmMethodKind {
    /// The device's f64 kernel, bit-identical to the CPU reference.
    #[default]
    Exact,
    /// Ozaki's scheme on the tensor cores: f64 split into integer slices,
    /// multiplied exactly and recombined. Not bit-identical to Exact;
    /// -ErrorBound reports how far it may be from the exact product.
    Ozaki,
    /// The batch split between the device and Flynnel's CPU workers by a
    /// share this call site measures, the same bits on either side.
    Tandem,
}

/// One batched GEMM's result.
#[psclass(name = "Flynnel.GpuGemm")]
#[derive(Clone, Default)]
pub struct GpuGemm {
    /// C for every item, Batch by M by N, row-major.
    pub values: Vec<f64>,
    /// Items.
    pub batch: u32,
    /// Rows of each C.
    pub m: u32,
    /// Columns of each C.
    pub n: u32,
    /// How it was computed.
    pub method: GpuGemmMethodKind,
    /// Whether the CPU reference computed it.
    pub on_cpu: bool,
    /// Items the CPU took, under Tandem.
    pub cpu_items: Option<u64>,
    /// Items the device took, under Tandem.
    pub device_items: Option<u64>,
    /// The CPU's share in parts per thousand, under Tandem.
    pub cpu_share_per_mille: Option<u32>,
    /// Under Ozaki with -ErrorBound, the largest bound on any element's
    /// distance from the exact product: 2^-53 times K times the largest
    /// magnitudes in its row of A and column of B.
    pub error_bound: Option<f64>,
}

/// Multiplies a batch of matrices on the running GPU peer: C = A x B for
/// each item.
///
/// A is Batch by M by K and B is Batch by K by N, row-major and packed.
/// Ozaki needs M and N multiples of 32 and K a multiple of 32 up to
/// 16,384. Tandem sets its split per call site and batch size from what
/// it measures, starting half and half.
///
/// # Examples
///
/// `Invoke-FlynnelGpuGemm -A $a -B $b -Batch 64 -M 16 -N 16 -K 16`
///
/// `Invoke-FlynnelGpuGemm -A $a -B $b -Batch 4 -M 64 -N 64 -K 64 -Method Ozaki -ErrorBound`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelGpuGemm",
    alias = "Invoke-FlyGpuGemm",
    output = ["Flynnel.GpuGemm"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelGpuGemm {
    /// The numbers of every matrix A, one matrix after the other, each row
    /// by row: an array or a list.
    #[param(mandatory, position = 0)]
    pub a: Doubles,
    /// The numbers of every matrix B, in the same order.
    #[param(mandatory, position = 1)]
    pub b: Doubles,
    /// How many matrices or operands are in the batch.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub batch: u32,
    /// Rows of A and C.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub m: u32,
    /// Columns of B and C.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub n: u32,
    /// Columns of A and rows of B.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub k: u32,
    /// How to compute it. Exact when unset.
    #[param]
    pub method: GpuGemmMethodKind,
    /// Compute it with the CPU reference instead.
    #[param]
    pub on_cpu: bool,
    /// Under Ozaki, also report the error bound.
    #[param]
    pub error_bound: bool,
    /// The plan whose call site records the measurements for the Tandem
    /// split. A bare plan at the batch's size when unset.
    #[param]
    pub plan: Option<crate::plan::Plan>,
}

impl Cmdlet for InvokeFlynnelGpuGemm {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelGpuGemm {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelGpuGemm {
    /// Multiplies the batch and writes the result to `out`: the pipeline,
    /// or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let (batch, m, n, k) = (self.batch, self.m, self.n, self.k);
        let a = std::mem::take(&mut self.a);
        let b = std::mem::take(&mut self.b);
        let (bu, mu, nu, ku) = (batch as usize, m as usize, n as usize, k as usize);
        check_len("A", a.len(), bu * mu * ku, "Batch x M x K")?;
        check_len("B", b.len(), bu * ku * nu, "Batch x K x N")?;
        let method = self.method;
        if self.error_bound && !matches!(method, GpuGemmMethodKind::Ozaki) {
            return Err(arg_err("-ErrorBound goes with -Method Ozaki").terminating());
        }
        let mut row = GpuGemm {
            batch,
            m,
            n,
            method,
            on_cpu: self.on_cpu,
            ..GpuGemm::default()
        };
        if self.on_cpu {
            row.values = linalg::cpu::gemm_batched(&a, &b, bu, mu, nu, ku);
        } else {
            match method {
                GpuGemmMethodKind::Exact => {
                    row.values = with_running(|run| {
                        let (peer, kern) = run.peer_and_linalg()?;
                        linalg::gemm_batched(peer, kern, &a, &b, batch, m, n, k).map_err(peer_err)
                    })?;
                }
                GpuGemmMethodKind::Ozaki => {
                    ozaki::check_shape(batch, m, n, k).map_err(peer_err)?;
                    row.values = with_running(|run| {
                        let (peer, kern) = run.peer_and_ozaki()?;
                        ozaki::ozaki_gemm_batched(peer, kern, &a, &b, batch, m, n, k).map_err(peer_err)
                    })?;
                    if self.error_bound {
                        row.error_bound = Some(ozaki_bound(&a, &b, bu, mu, nu, ku));
                    }
                }
                GpuGemmMethodKind::Tandem => {
                    let mut plan = match self.plan.as_ref() {
                        Some(p) => p.to_job_plan()?,
                        None => flynnel::JobPlan::bare(0, batch),
                    };
                    plan.batch_size = batch;
                    let plan = crate::scope::lane(plan);
                    let (values, split) = with_running(|run| {
                        let (peer, kern) = run.peer_and_linalg()?;
                        linalg::gemm_tandem_batched(
                            peer,
                            kern,
                            &plan,
                            &a,
                            &b,
                            batch,
                            m,
                            n,
                            k,
                        )
                        .map_err(peer_err)
                    })?;
                    row.values = values;
                    row.cpu_items = Some(split.cpu_items as u64);
                    row.device_items = Some(split.backend_items as u64);
                    row.cpu_share_per_mille = Some(split.cpu_share_per_mille);
                }
            }
        }
        out.write(row)
    }
}

/// The largest Ozaki error bound over every element of every item.
fn ozaki_bound(a: &[f64], b: &[f64], batch: usize, m: usize, n: usize, k: usize) -> f64 {
    let mut worst = 0f64;
    let mut col = vec![0f64; k];
    for item in 0..batch {
        let a_item = &a[item * m * k..(item + 1) * m * k];
        let b_item = &b[item * k * n..(item + 1) * k * n];
        for j in 0..n {
            for (r, slot) in col.iter_mut().enumerate() {
                *slot = b_item[r * n + j];
            }
            for i in 0..m {
                let bound = ozaki::error_bound(&a_item[i * k..(i + 1) * k], &col);
                worst = worst.max(bound);
            }
        }
    }
    worst
}

// ---------------------------------------------------------------------
// Symmetric eigenvalues and singular values
// ---------------------------------------------------------------------

/// Which decomposition kernel a call uses.
#[psenum(name = "Flynnel.GpuSolver")]
#[derive(Clone, Copy, Default)]
pub enum GpuSolverKind {
    /// Whichever the crate measured faster at this size: bisection from
    /// 32 rows for eigenvalues and from 64 for singular values, Jacobi
    /// below. The output order follows the kernel unless -Sorted.
    #[default]
    Auto,
    /// The Jacobi kernels: eigenvalues in diagonal order, singular values
    /// in column order.
    Jacobi,
    /// Householder reduction and bisection: eigenvalues ascending,
    /// singular values descending.
    Bisection,
    /// The batch split between the device and Flynnel's CPU workers by a
    /// measured share, every item sorted.
    Tandem,
}

/// One batched symmetric eigendecomposition.
#[psclass(name = "Flynnel.GpuEigen")]
#[derive(Clone, Default)]
pub struct GpuEigen {
    /// Eigenvalues, Batch by N.
    pub values: Vec<f64>,
    /// Eigenvectors as columns, Batch by N by N, row-major; empty unless
    /// -Vectors.
    pub vectors: Vec<f64>,
    /// Items.
    pub batch: u32,
    /// Rows of each matrix.
    pub n: u32,
    /// The solver asked for.
    pub solver: GpuSolverKind,
    /// Whether every item's values are ascending, with their vectors
    /// permuted to match.
    pub sorted: bool,
    /// Whether the CPU reference computed it.
    pub on_cpu: bool,
}

/// Computes the eigenvalues, and optionally eigenvectors, of a batch of
/// symmetric matrices on the running GPU peer.
///
/// A is Batch by N by N; only symmetric input has a meaningful result.
/// N is at most 64 on the device. -Sorted puts every item's eigenvalues
/// ascending with their vectors permuted to match, whatever order the
/// kernel left them in.
///
/// # Examples
///
/// `Invoke-FlynnelGpuEigen -A $a -Batch 256 -N 8 -Vectors -Sorted`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelGpuEigen",
    alias = "Invoke-FlyGpuEigen",
    output = ["Flynnel.GpuEigen"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelGpuEigen {
    /// The numbers of every matrix, one matrix after the other, each row by
    /// row: an array or a list.
    #[param(mandatory, position = 0)]
    pub a: Doubles,
    /// How many matrices or operands are in the batch.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub batch: u32,
    /// Rows of each matrix.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub n: u32,
    /// Also compute the eigenvectors.
    #[param]
    pub vectors: bool,
    /// Which kernel. Auto when unset.
    #[param]
    pub solver: GpuSolverKind,
    /// Put every item's eigenvalues in ascending order.
    #[param]
    pub sorted: bool,
    /// Jacobi sweeps; the crate's default for N when unset.
    #[param]
    pub sweeps: Option<u32>,
    /// The Jacobi shape; the crate's default for N and Batch when unset.
    #[param]
    pub shape: Option<JacobiShapeKind>,
    /// Compute it with the CPU reference instead.
    #[param]
    pub on_cpu: bool,
    /// The plan whose call site records the measurements for the Tandem
    /// split.
    #[param]
    pub plan: Option<crate::plan::Plan>,
}

impl Cmdlet for InvokeFlynnelGpuEigen {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelGpuEigen {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelGpuEigen {
    /// Solves the batch's eigenproblems and writes the result to `out`:
    /// the pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let (batch, n) = (self.batch, self.n);
        let a = std::mem::take(&mut self.a);
        let nu = n as usize;
        check_len("A", a.len(), batch as usize * nu * nu, "Batch x N x N")?;
        let want_v = self.vectors;
        let sweeps = self.sweeps.unwrap_or_else(|| linalg::default_sweeps(nu));
        let solver = self.solver;
        let (mut w, mut v) = if self.on_cpu {
            linalg::cpu::syev_jacobi_batched(&a, batch as usize, nu, sweeps, want_v)
        } else {
            check_max("N", n)?;
            let shape = jacobi_shape(self.shape, n, batch)?;
            let plan = crate::scope::lane(match self.plan.as_ref() {
                Some(p) => p.to_job_plan()?,
                None => flynnel::JobPlan::bare(0, batch),
            });
            with_running(|run| {
                let (peer, k) = run.peer_and_linalg()?;
                match solver {
                    GpuSolverKind::Auto => linalg::syev_auto_batched(peer, k, &a, batch, n, want_v),
                    GpuSolverKind::Jacobi => {
                        linalg::syev_batched(peer, k, &a, batch, n, sweeps, want_v, shape)
                    }
                    GpuSolverKind::Bisection => {
                        linalg::syev_bisect_batched(peer, k, &a, batch, n, want_v)
                    }
                    GpuSolverKind::Tandem => {
                        linalg::syev_tandem_batched(peer, k, &plan, &a, batch, n, want_v)
                            .map(|(pairs, _split)| pairs)
                    }
                }
                .map_err(peer_err)
            })?
        };
        if self.sorted {
            for item in 0..batch as usize {
                let wi = &mut w[item * nu..(item + 1) * nu];
                let vi = v.as_mut().map(|v| &mut v[item * nu * nu..(item + 1) * nu * nu]);
                linalg::sort_eigenpairs_ascending(wi, vi, nu);
            }
        }
        out.write(GpuEigen {
            values: w,
            vectors: v.unwrap_or_default(),
            batch,
            n,
            solver,
            sorted: self.sorted || matches!(solver, GpuSolverKind::Tandem | GpuSolverKind::Bisection),
            on_cpu: self.on_cpu,
        })
    }
}

/// One batched singular value decomposition.
#[psclass(name = "Flynnel.GpuSvd")]
#[derive(Clone, Default)]
pub struct GpuSvd {
    /// U for every item, Batch by M by N, row-major.
    pub u: Vec<f64>,
    /// Singular values, Batch by N.
    pub sigma: Vec<f64>,
    /// V for every item, Batch by N by N; empty unless -Vectors.
    pub v: Vec<f64>,
    /// Items.
    pub batch: u32,
    /// Rows of each matrix.
    pub m: u32,
    /// Columns of each matrix.
    pub n: u32,
    /// The solver asked for.
    pub solver: GpuSolverKind,
    /// Whether every item's singular values are descending, with U and V
    /// permuted to match.
    pub sorted: bool,
    /// Whether the CPU reference computed it.
    pub on_cpu: bool,
}

/// Computes the thin singular value decomposition of a batch of matrices
/// on the running GPU peer.
///
/// A is Batch by M by N with M at least N, and M at most 64 on the
/// device. -Sorted puts every item's singular values descending with U
/// and V permuted to match.
///
/// # Examples
///
/// `Invoke-FlynnelGpuSvd -A $a -Batch 64 -M 16 -N 8 -Vectors -Sorted`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelGpuSvd",
    alias = "Invoke-FlyGpuSvd",
    output = ["Flynnel.GpuSvd"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelGpuSvd {
    /// The numbers of every matrix, one matrix after the other, each row by
    /// row: an array or a list.
    #[param(mandatory, position = 0)]
    pub a: Doubles,
    /// How many matrices or operands are in the batch.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub batch: u32,
    /// Rows of each matrix.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub m: u32,
    /// Columns of each matrix.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub n: u32,
    /// Also compute V.
    #[param]
    pub vectors: bool,
    /// Which kernel. Auto when unset.
    #[param]
    pub solver: GpuSolverKind,
    /// Put every item's singular values in descending order.
    #[param]
    pub sorted: bool,
    /// Jacobi sweeps; the crate's default for N when unset.
    #[param]
    pub sweeps: Option<u32>,
    /// The Jacobi shape; the crate's default for M and Batch when unset.
    #[param]
    pub shape: Option<JacobiShapeKind>,
    /// Compute it with the CPU reference instead.
    #[param]
    pub on_cpu: bool,
    /// The plan whose call site records the measurements for the Tandem
    /// split.
    #[param]
    pub plan: Option<crate::plan::Plan>,
}

impl Cmdlet for InvokeFlynnelGpuSvd {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelGpuSvd {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelGpuSvd {
    /// Decomposes the batch and writes the result to `out`: the pipeline,
    /// or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let (batch, m, n) = (self.batch, self.m, self.n);
        if m < n {
            return Err(arg_err(format!(
                "M is {m} and N is {n}; the thin decomposition needs at least as many rows as \
                 columns, so transpose A first"
            ))
            .terminating());
        }
        let a = std::mem::take(&mut self.a);
        let (mu, nu) = (m as usize, n as usize);
        check_len("A", a.len(), batch as usize * mu * nu, "Batch x M x N")?;
        let want_v = self.vectors;
        let sweeps = self.sweeps.unwrap_or_else(|| linalg::default_sweeps(nu));
        let solver = self.solver;
        let mut r = if self.on_cpu {
            let (u, sigma, v) = linalg::cpu::gesvd_jacobi_batched(&a, batch as usize, mu, nu, sweeps, want_v);
            linalg::GesvdResult { u, sigma, v }
        } else {
            check_max("M", m)?;
            let shape = jacobi_shape(self.shape, m, batch)?;
            let plan = crate::scope::lane(match self.plan.as_ref() {
                Some(p) => p.to_job_plan()?,
                None => flynnel::JobPlan::bare(0, batch),
            });
            with_running(|run| {
                let (peer, k) = run.peer_and_linalg()?;
                match solver {
                    GpuSolverKind::Auto => linalg::gesvd_auto_batched(peer, k, &a, batch, m, n, want_v),
                    GpuSolverKind::Jacobi => {
                        linalg::gesvd_batched(peer, k, &a, batch, m, n, sweeps, want_v, shape)
                    }
                    GpuSolverKind::Bisection => {
                        linalg::gesvd_bisect_batched(peer, k, &a, batch, m, n, want_v)
                    }
                    GpuSolverKind::Tandem => {
                        linalg::gesvd_tandem_batched(peer, k, &plan, &a, batch, m, n, want_v)
                            .map(|(r, _split)| r)
                    }
                }
                .map_err(peer_err)
            })?
        };
        if self.sorted {
            for item in 0..batch as usize {
                let ui = &mut r.u[item * mu * nu..(item + 1) * mu * nu];
                let si = &mut r.sigma[item * nu..(item + 1) * nu];
                let vi = r.v.as_mut().map(|v| &mut v[item * nu * nu..(item + 1) * nu * nu]);
                linalg::sort_singular_descending(ui, si, vi, mu, nu);
            }
        }
        out.write(GpuSvd {
            u: r.u,
            sigma: r.sigma,
            v: r.v.unwrap_or_default(),
            batch,
            m,
            n,
            solver,
            sorted: self.sorted || matches!(solver, GpuSolverKind::Tandem | GpuSolverKind::Bisection),
            on_cpu: self.on_cpu,
        })
    }
}

// ---------------------------------------------------------------------
// LU
// ---------------------------------------------------------------------

/// One batched LU factorization.
#[psclass(name = "Flynnel.GpuLu")]
#[derive(Clone, Default)]
pub struct GpuLu {
    /// U and the unit-lower L packed together, Batch by N by N.
    pub lu: Vec<f64>,
    /// The row swapped in at each step, from zero, Batch by N.
    pub pivots: Vec<i32>,
    /// Per item, zero, or one plus the first step whose pivot was exactly
    /// zero.
    pub info: Vec<i32>,
    /// Per item, the determinant.
    pub determinants: Vec<f64>,
    /// Items.
    pub batch: u32,
    /// Rows of each matrix.
    pub n: u32,
    /// Whether the CPU reference computed it.
    pub on_cpu: bool,
}

/// Factors a batch of square matrices as P A = L U with partial pivoting
/// on the running GPU peer, and reports each determinant.
///
/// N is at most 64 on the device. The result is bit-identical to the CPU
/// reference.
///
/// # Examples
///
/// `$f = Invoke-FlynnelGpuLu -A $a -Batch 128 -N 8`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelGpuLu",
    alias = "Invoke-FlyGpuLu",
    output = ["Flynnel.GpuLu"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelGpuLu {
    /// The numbers of every matrix, one matrix after the other, each row by
    /// row: an array or a list.
    #[param(mandatory, position = 0)]
    pub a: Doubles,
    /// How many matrices or operands are in the batch.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub batch: u32,
    /// Rows of each matrix.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub n: u32,
    /// Compute it with the CPU reference instead.
    #[param]
    pub on_cpu: bool,
}

impl Cmdlet for InvokeFlynnelGpuLu {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelGpuLu {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelGpuLu {
    /// Factors the batch and writes the factorization to `out`: the
    /// pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let (batch, n) = (self.batch, self.n);
        let a = std::mem::take(&mut self.a);
        let nu = n as usize;
        check_len("A", a.len(), batch as usize * nu * nu, "Batch x N x N")?;
        let (lu, piv, info) = if self.on_cpu {
            linalg::cpu::getrf_batched(&a, batch as usize, nu)
        } else {
            check_max("N", n)?;
            let r = with_running(|run| {
                let (peer, k) = run.peer_and_linalg()?;
                linalg::getrf_batched(peer, k, &a, batch, n).map_err(peer_err)
            })?;
            (r.lu, r.piv, r.info)
        };
        let determinants = linalg::lu_det_batched(&lu, &piv, batch as usize, nu);
        out.write(GpuLu {
            lu,
            pivots: piv,
            info,
            determinants,
            batch,
            n,
            on_cpu: self.on_cpu,
        })
    }
}

/// Solves A X = B for a batch, or inverts every A, from an LU
/// factorization Invoke-FlynnelGpuLu made.
///
/// B is Batch by N by Rhs and the solution replaces it. -Inverse takes no
/// B and writes every inverse, Batch by N by N. An item whose Info is
/// not zero has an exactly zero pivot and no meaningful result.
///
/// # Examples
///
/// `Invoke-FlynnelGpuSolve -Factors $f -B $b -Rhs 1`
///
/// `Invoke-FlynnelGpuSolve -Factors $f -Inverse`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelGpuSolve",
    alias = "Invoke-FlyGpuSolve",
    output = ["System.Double[]"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelGpuSolve {
    /// The factorization.
    #[param(mandatory, position = 0)]
    pub factors: GpuLu,
    /// Right-hand sides, Batch by N by Rhs.
    #[param(position = 1)]
    pub b: Option<Doubles>,
    /// Right-hand sides per item.
    #[param(validate_with = above_zero_u32)]
    pub rhs: Option<u32>,
    /// Write every inverse instead.
    #[param]
    pub inverse: bool,
    /// Compute it with the CPU reference instead.
    #[param]
    pub on_cpu: bool,
}

impl Cmdlet for InvokeFlynnelGpuSolve {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelGpuSolve {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelGpuSolve {
    /// Solves or inverts from the factorization and writes the result to
    /// `out`: the pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let f = self.factors.clone();
        let (batch, n) = (f.batch, f.n);
        let (bu, nu) = (batch as usize, n as usize);
        check_len("Factors.Lu", f.lu.len(), bu * nu * nu, "Batch x N x N")?;
        check_len("Factors.Pivots", f.pivots.len(), bu * nu, "Batch x N")?;
        let answer = if self.inverse {
            if self.b.is_some() || self.rhs.is_some() {
                return Err(arg_err("-Inverse takes no B and no Rhs").terminating());
            }
            if self.on_cpu {
                linalg::cpu::getri_batched(&f.lu, &f.pivots, bu, nu)
            } else {
                check_max("N", n)?;
                with_running(|run| {
                    let (peer, k) = run.peer_and_linalg()?;
                    linalg::getri_batched(peer, k, &f.lu, &f.pivots, batch, n).map_err(peer_err)
                })?
            }
        } else {
            let (Some(b), Some(rhs)) = (self.b.take(), self.rhs) else {
                return Err(arg_err("a solve needs B and Rhs, or -Inverse").terminating());
            };
            check_len("B", b.len(), bu * nu * rhs as usize, "Batch x N x Rhs")?;
            if self.on_cpu {
                linalg::cpu::getrs_batched(&f.lu, &f.pivots, &b, bu, nu, rhs as usize)
            } else {
                check_max("N", n)?;
                check_max("Rhs", rhs)?;
                with_running(|run| {
                    let (peer, k) = run.peer_and_linalg()?;
                    linalg::getrs_batched(peer, k, &f.lu, &f.pivots, &b, batch, n, rhs).map_err(peer_err)
                })?
            }
        };
        out.write(PsArray(answer))
    }
}

// ---------------------------------------------------------------------
// Einsum
// ---------------------------------------------------------------------

/// One batched einsum's result.
#[psclass(name = "Flynnel.GpuEinsum")]
#[derive(Clone, Default)]
pub struct GpuEinsum {
    /// The result for every item, packed.
    pub values: Vec<f64>,
    /// One item's result shape.
    pub shape: Vec<u64>,
    /// Items.
    pub batch: u32,
    /// Whether the CPU reference computed it.
    pub on_cpu: bool,
}

/// Parses an einsum spec against operand shapes, refusing it as the
/// crate would, before any data is involved.
fn parse_spec(spec: &str, a_shape: &[u64], b_shape: Option<&[u64]>) -> PsResult<EinsumSpec> {
    let a: Vec<usize> = a_shape.iter().map(|&d| d as usize).collect();
    let b: Option<Vec<usize>> = b_shape.map(|s| s.iter().map(|&d| d as usize).collect());
    EinsumSpec::parse(spec, &a, b.as_deref()).map_err(|e| {
        arg_err(format!("the einsum spec '{spec}' does not fit these shapes: {e:?}")).terminating()
    })
}

/// Evaluates an einsum over a batch on the running GPU peer, for one or
/// two operands.
///
/// The spec names its output explicitly with `->`, uses ASCII letters,
/// and takes a diagonal where a letter repeats within one operand;
/// letters missing from the output are summed over. AShape and BShape are
/// one item's operand shapes. The result is bit-identical to the CPU
/// reference.
///
/// # Examples
///
/// `Invoke-FlynnelGpuEinsum -Spec 'ij,jk->ik' -A $a -AShape 4,8 -B $b -BShape 8,2 -Batch 16`
///
/// `Invoke-FlynnelGpuEinsum -Spec 'ii->' -A $a -AShape 5,5 -Batch 100`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelGpuEinsum",
    alias = "Invoke-FlyGpuEinsum",
    output = ["Flynnel.GpuEinsum"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelGpuEinsum {
    /// The spec, with an explicit output after `->`.
    #[param(mandatory, position = 0)]
    pub spec: String,
    /// The numbers of every first operand, one operand after the other: an
    /// array or a list.
    #[param(mandatory, position = 1)]
    pub a: Doubles,
    /// One item's first operand shape.
    #[param(mandatory)]
    pub a_shape: Vec<u64>,
    /// The numbers of every second operand, for a spec with two operands.
    #[param]
    pub b: Option<Doubles>,
    /// One item's second operand shape.
    #[param]
    pub b_shape: Option<Vec<u64>>,
    /// How many matrices or operands are in the batch.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub batch: u32,
    /// Compute it with the CPU reference instead.
    #[param]
    pub on_cpu: bool,
}

impl Cmdlet for InvokeFlynnelGpuEinsum {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelGpuEinsum {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelGpuEinsum {
    /// Evaluates the spec over the batch and writes the result to `out`:
    /// the pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let batch = self.batch;
        if self.b.is_some() != self.b_shape.is_some() {
            return Err(arg_err("B and BShape go together").terminating());
        }
        let spec = parse_spec(&self.spec, &self.a_shape, self.b_shape.as_deref())?;
        let a = std::mem::take(&mut self.a);
        let b = self.b.take();
        let bu = batch as usize;
        check_len("A", a.len(), bu * spec.a_size(), "Batch x the product of AShape")?;
        if let Some(b) = &b {
            check_len("B", b.len(), bu * spec.b_size(), "Batch x the product of BShape")?;
        }
        let values = if self.on_cpu {
            linalg::cpu::einsum(&spec, &a, b.as_deref(), bu)
        } else {
            with_running(|run| {
                let (peer, k) = run.peer_and_linalg()?;
                linalg::einsum_batched(peer, k, &spec, &a, b.as_deref(), batch).map_err(peer_err)
            })?
        };
        out.write(GpuEinsum {
            values,
            shape: spec.out_shape().iter().map(|&d| d as u64).collect(),
            batch,
            on_cpu: self.on_cpu,
        })
    }
}

/// What an einsum spec computes for given operand shapes.
#[psclass(name = "Flynnel.EinsumSpec")]
#[derive(Clone, Default)]
pub struct EinsumSpecRow {
    /// The spec as given.
    pub spec: String,
    /// One item's result shape.
    pub output_shape: Vec<u64>,
    /// Elements in one item's first operand.
    pub a_size: u64,
    /// Elements in one item's second operand; zero for a one-operand spec.
    pub b_size: u64,
    /// Elements in one item's result.
    pub output_size: u64,
}

/// Parses an einsum spec against operand shapes and says what it would
/// compute, with no device and no data.
///
/// # Examples
///
/// `Get-FlynnelEinsumSpec -Spec 'bij,bjk->bik' -AShape 2,3,4 -BShape 2,4,5`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelEinsumSpec",
    alias = "Get-FlyEinsumSpec",
    output = ["Flynnel.EinsumSpec"]
)]
#[derive(Default)]
pub struct GetFlynnelEinsumSpec {
    /// The einsum spec, its output named after `->`.
    #[param(mandatory, position = 0)]
    pub spec: String,
    /// One item's first operand shape.
    #[param(mandatory)]
    pub a_shape: Vec<u64>,
    /// One item's second operand shape, for a two-operand spec.
    #[param]
    pub b_shape: Option<Vec<u64>>,
}

impl Cmdlet for GetFlynnelEinsumSpec {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let spec = parse_spec(&self.spec, &self.a_shape, self.b_shape.as_deref())?;
        ps.write(EinsumSpecRow {
            spec: self.spec.clone(),
            output_shape: spec.out_shape().iter().map(|&d| d as u64).collect(),
            a_size: spec.a_size() as u64,
            b_size: if self.b_shape.is_some() { spec.b_size() as u64 } else { 0 },
            output_size: spec.out_size() as u64,
        })
    }
}
