//! suu_native: the heavy loops of S.T.A.L.K.E.R. Ultimate Unpacker, for Python (PyO3). Everything here has a pure
//! Python twin in suu/core that is used when this module is not built.

#![allow(clippy::too_many_arguments, clippy::large_enum_variant, clippy::type_complexity)]

mod bvh;
mod foura;
mod geo;
mod grass;
mod near;
mod dxt;
mod kraken;
mod particles;
mod rng;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

/// Grass placement: (slots u32 (cells, 4), offs_x, offs_z, size_x, size_z, triangles per model u32, collision
/// vertices f32 (n, 3), collision triangles u32 (m, 3), triangle budget, seed)
/// -> (model i32, x, y, z f32 arrays, candidates, keep share)
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn grass_place<'py>(
    py: Python<'py>, slots: PyReadonlyArray2<'py, u32>, offs_x: i32, offs_z: i32, size_x: usize, size_z: usize,
    tri_of: PyReadonlyArray1<'py, u32>, verts: PyReadonlyArray2<'py, f32>, tris: PyReadonlyArray2<'py, u32>,
    budget: f64, seed: u64,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    usize,
    f32,
)> {
    let (s, t, v, tr) = (
        slots.as_slice()?,
        tri_of.as_slice()?,
        verts.as_slice()?,
        tris.as_slice()?,
    );
    if s.len() < size_x * size_z * 4 {
        return Err(pyo3::exceptions::PyValueError::new_err("slots are cut"));
    }
    let r = py.allow_threads(|| grass::place(s, offs_x, offs_z, size_x, size_z, t, v, tr, budget, seed));
    Ok((
        r.obj.into_pyarray(py),
        r.x.into_pyarray(py),
        r.y.into_pyarray(py),
        r.z.into_pyarray(py),
        r.candidates,
        r.keep,
    ))
}

/// One particle effect (see particles_sim.NativeEffect for how Python builds it).
#[pyclass(unsendable)]
struct Effect {
    e: particles::Effect,
}

#[pymethods]
impl Effect {
    #[new]
    #[pyo3(signature = (flags, max_particles, time_limit, frame, vel_scale, actions, seed))]
    fn new(
        flags: u32, max_particles: u32, time_limit: f32, frame: Option<(i32, i32, f32, f32, f32)>,
        vel_scale: Option<(f32, f32)>, actions: Vec<(u32, u32, Vec<f32>)>, seed: u64,
    ) -> Self {
        let frame = frame.map(|f| particles::Frame {
            count: f.0,
            dim_x: f.1,
            speed: f.2,
            tex: [f.3, f.4],
        });
        let acts = actions
            .iter()
            .map(|(id, fl, p)| {
                let mut p = p.clone();
                p.resize(p.len().max(120), 0.0);
                particles::Action::read(*id, *fl, &p)
            })
            .collect();
        Effect {
            e: particles::Effect::new(
                flags,
                max_particles,
                time_limit,
                frame,
                vel_scale.map(|v| [v.0, v.1]),
                acts,
                seed,
            ),
        }
    }

    fn step(&mut self) {
        self.e.step(particles::STEP);
    }

    fn advance(&mut self, seconds: f32) {
        self.e.advance(seconds);
    }

    fn stop(&mut self) {
        self.e.emitting = false;
    }

    fn alive(&self) -> bool {
        self.e.alive()
    }

    #[getter]
    fn n(&self) -> usize {
        self.e.n()
    }

    #[getter]
    fn emitting(&self) -> bool {
        self.e.emitting
    }

    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let n = self.e.n();
        self.e.positions().into_pyarray(py).reshape([n, 3])
    }

    /// -> float32 (6 x sprites, 9): pos, uv, colour of the sprite triangles
    #[pyo3(signature = (right, up, fwd, matrix=None, eye=None, whole=false))]
    fn triangles<'py>(
        &self, py: Python<'py>, right: [f32; 3], up: [f32; 3], fwd: [f32; 3], matrix: Option<[f32; 16]>,
        eye: Option<[f32; 3]>, whole: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let v = self.e.triangles(right, up, fwd, matrix, eye, whole);
        let k = v.len() / 9;
        v.into_pyarray(py).reshape([k, 9])
    }
}

/// Rays against a triangle mesh (see suu/core/raycast.py: Mesh uses this when the module is built).
#[pyclass]
struct Geo {
    g: geo::Grid,
}

#[pymethods]
impl Geo {
    #[new]
    fn new(
        verts: PyReadonlyArray2<'_, f32>, tris: PyReadonlyArray2<'_, u32>, x0: f32, z0: f32, cell: f32, nx: i32,
        nz: i32,
    ) -> PyResult<Self> {
        let (v, t) = (verts.as_slice()?.to_vec(), tris.as_slice()?.to_vec());
        if let Some(&m) = t.iter().max() {
            if m as usize * 3 >= v.len() {
                return Err(pyo3::exceptions::PyValueError::new_err("vertex index out of range"));
            }
        }
        Ok(Geo {
            g: geo::Grid::new(v, t, x0, z0, cell, nx.max(1), nz.max(1)),
        })
    }

    /// (origins (n, 3), directions (n, 3), tmax (n,), mode) -> (t, triangle id): -1 where nothing is hit
    fn cast<'py>(
        &self, py: Python<'py>, o: PyReadonlyArray2<'py, f32>, d: PyReadonlyArray2<'py, f32>,
        tmax: PyReadonlyArray1<'py, f32>, mode: i32,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<i32>>)> {
        let (o, d, tm) = (o.as_slice()?, d.as_slice()?, tmax.as_slice()?);
        if o.len() != tm.len() * 3 || d.len() != tm.len() * 3 {
            return Err(pyo3::exceptions::PyValueError::new_err("rays: shapes differ"));
        }
        let (t, id) = py.allow_threads(|| self.g.cast(o, d, tm, mode));
        Ok((t.into_pyarray(py), id.into_pyarray(py)))
    }

    #[pyo3(name = "box")]
    fn boxq<'py>(&self, py: Python<'py>, lx: f32, lz: f32, hx: f32, hz: f32) -> Bound<'py, PyArray1<u32>> {
        self.g.boxq(lx, lz, hx, hz).into_pyarray(py)
    }
}

/// Shadow rays of the lighting compiler (suu/core/shadow_scene.py): faces with how much light passes each.
#[pyclass]
struct Shadow {
    b: bvh::Bvh,
}

#[pymethods]
impl Shadow {
    /// corners (n, 9) a b c, pass (n,): 0 opaque .. 1 clear
    #[new]
    fn new(corners: PyReadonlyArray2<'_, f32>, pass: PyReadonlyArray1<'_, f32>) -> PyResult<Self> {
        let (v, p) = (corners.as_slice()?, pass.as_slice()?);
        if v.len() != p.len() * 9 {
            return Err(pyo3::exceptions::PyValueError::new_err("faces: shapes differ"));
        }
        Ok(Shadow { b: bvh::Bvh::new(v, p) })
    }

    /// (origins (n, 3), directions (n, 3), tmax (n,)) -> how much light passes (n,), t in units of |direction|
    fn transmit<'py>(
        &self, py: Python<'py>, o: PyReadonlyArray2<'py, f32>, d: PyReadonlyArray2<'py, f32>,
        tmax: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (o, d, tm) = (o.as_slice()?, d.as_slice()?, tmax.as_slice()?);
        if o.len() != tm.len() * 3 || d.len() != tm.len() * 3 {
            return Err(pyo3::exceptions::PyValueError::new_err("rays: shapes differ"));
        }
        let r = py.allow_threads(|| self.b.transmit_many(o, d, tm));
        Ok(r.into_pyarray(py))
    }

    /// (nodes (n, 8) u32: lo xyz, hi xyz as f32 bits, idx, n; faces (m, 10) f32) for the GPU
    fn arrays<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>) {
        let (n, t) = self.b.raw();
        let (nn, nt) = (n.len() / 8, t.len() / 10);
        (
            numpy::ndarray::Array2::from_shape_vec((nn, 8), n)
                .unwrap()
                .into_pyarray(py),
            numpy::ndarray::Array2::from_shape_vec((nt, 10), t)
                .unwrap()
                .into_pyarray(py),
        )
    }

    /// (boxes entered, faces tested) over these rays - to see how good the tree is
    fn stats(
        &self, o: PyReadonlyArray2<'_, f32>, d: PyReadonlyArray2<'_, f32>, tmax: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<(u64, u64)> {
        let st = self.b.stats(o.as_slice()?, d.as_slice()?, tmax.as_slice()?);
        Ok((st[0], st[1]))
    }

    /// LightPoint for points P, normals N (n, 3): (n, 5) r g b sun hemi, not halved. what: 1 lamps, 2 sun, 4 sky.
    #[allow(clippy::too_many_arguments)]
    fn light_points<'py>(
        &self, py: Python<'py>, p: PyReadonlyArray2<'py, f32>, n: PyReadonlyArray2<'py, f32>,
        hemi: PyReadonlyArray2<'py, f32>, hemi_energy: f32, sun: PyReadonlyArray2<'py, f32>, sun_energy: f32,
        lamp_pos: PyReadonlyArray2<'py, f32>, lamp_color: PyReadonlyArray2<'py, f32>,
        lamp_par: PyReadonlyArray2<'py, f32>, what: u32, lift: f32,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (p, n) = (p.as_slice()?, n.as_slice()?);
        if p.len() != n.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("points: shapes differ"));
        }
        let l = bvh::Lights {
            hemi: hemi.as_slice()?,
            hemi_energy,
            sun: sun.as_slice()?,
            sun_energy,
            lamp_pos: lamp_pos.as_slice()?,
            lamp_color: lamp_color.as_slice()?,
            lamp_par: lamp_par.as_slice()?,
        };
        let r = py.allow_threads(|| self.b.light_points(p, n, &l, what, lift));
        let flat: Vec<f32> = r.into_iter().flatten().collect();
        Ok(numpy::ndarray::Array2::from_shape_vec((p.len() / 3, 5), flat)
            .unwrap()
            .into_pyarray(py))
    }
}

/// Nearest original points (suu/core/static_carry.py): pos, nor (n, 3), cell size
#[pyclass]
struct Near {
    n: near::Near,
}

#[pymethods]
impl Near {
    #[new]
    fn new(pos: PyReadonlyArray2<'_, f32>, nor: PyReadonlyArray2<'_, f32>, cell: f32) -> PyResult<Self> {
        Ok(Near {
            n: near::Near::new(pos.as_slice()?, nor.as_slice()?, cell),
        })
    }

    /// query points P, normals N (n, 3), min normal dot -> index (n,) of the nearest point, -1 for none
    fn find<'py>(
        &self, py: Python<'py>, p: PyReadonlyArray2<'py, f32>, n: PyReadonlyArray2<'py, f32>, min_dot: f32,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let (p, n) = (p.as_slice()?, n.as_slice()?);
        let r = py.allow_threads(|| self.n.find(p, n, min_dot));
        Ok(r.into_pyarray(py))
    }
}

/// 4A (Metro) archives: a QuickLZ-3 block chain -> `size` bytes
#[pyfunction]
fn quicklz<'py>(py: Python<'py>, src: &[u8], size: usize) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let r = py
        .allow_threads(|| foura::quicklz(src, size))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(pyo3::types::PyBytes::new(py, &r))
}

/// 4A Redux archives: a chain of LZ4 blocks with a shared history -> `size` bytes
#[pyfunction]
fn lz4_chain<'py>(py: Python<'py>, src: &[u8], size: usize) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let r = py
        .allow_threads(|| foura::lz4_chain(src, size))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(pyo3::types::PyBytes::new(py, &r))
}

/// Oodle (Kraken) stream -> `size` bytes (Unreal Engine 5 IoStore / pak blocks)
#[pyfunction]
fn oodle<'py>(py: Python<'py>, src: &[u8], size: usize) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let r = py
        .allow_threads(|| kraken::decompress(src, size))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(pyo3::types::PyBytes::new(py, &r))
}

/// DXT5 blocks of RGBA texels (n × 64 bytes, 16 texels each) -> n × 16 bytes (core/dxt.py's encoder, in parallel)
#[pyfunction]
fn dxt5<'py>(py: Python<'py>, blocks: &[u8]) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let r = py
        .allow_threads(|| dxt::encode(blocks))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(pyo3::types::PyBytes::new(py, &r))
}

#[pymodule]
fn suu_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grass_place, m)?)?;
    m.add_class::<Effect>()?;
    m.add_class::<Geo>()?;
    m.add_class::<Shadow>()?;
    m.add_class::<Near>()?;
    m.add_function(wrap_pyfunction!(quicklz, m)?)?;
    m.add_function(wrap_pyfunction!(lz4_chain, m)?)?;
    m.add_function(wrap_pyfunction!(oodle, m)?)?;
    m.add_function(wrap_pyfunction!(dxt5, m)?)?;
    m.add("VERSION", 8)?;
    Ok(())
}
