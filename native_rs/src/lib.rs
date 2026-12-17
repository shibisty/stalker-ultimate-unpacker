//! suu_native: the heavy loops of S.T.A.L.K.E.R. Ultimate Unpacker, for Python (PyO3). Everything here has a pure
//! Python twin in suu/core that is used when this module is not built.

#![allow(clippy::too_many_arguments, clippy::large_enum_variant, clippy::type_complexity)]

mod geo;
mod grass;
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

#[pymodule]
fn suu_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grass_place, m)?)?;
    m.add_class::<Effect>()?;
    m.add_class::<Geo>()?;
    m.add("VERSION", 2)?;
    Ok(())
}
