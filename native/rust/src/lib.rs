use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Clone, Debug)]
struct Gate {
    name: String,
    qubits: Vec<usize>,
    params: Vec<f64>,
}

#[pyclass(skip_from_py_object)]
#[derive(Clone)]
pub struct NativeGate {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub qubits: Vec<usize>,
    #[pyo3(get)]
    pub params: Vec<f64>,
}

impl From<&Gate> for NativeGate {
    fn from(gate: &Gate) -> Self {
        Self {
            name: gate.name.clone(),
            qubits: gate.qubits.clone(),
            params: gate.params.clone(),
        }
    }
}

#[pyclass]
pub struct NativeCircuit {
    num_qubits: usize,
    gates: Vec<Gate>,
}

#[pymethods]
impl NativeCircuit {
    #[new]
    fn new(num_qubits: usize) -> PyResult<Self> {
        if num_qubits == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "num_qubits must be greater than zero",
            ));
        }
        Ok(Self {
            num_qubits,
            gates: Vec::new(),
        })
    }

    #[pyo3(signature = (name, qubits, params=None))]
    fn add_gate(
        &mut self,
        name: &str,
        qubits: Vec<usize>,
        params: Option<Vec<f64>>,
    ) -> PyResult<()> {
        if qubits.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a gate requires at least one qubit",
            ));
        }
        if qubits.iter().any(|q| *q >= self.num_qubits) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "gate qubit outside the circuit register",
            ));
        }
        let mut unique = HashSet::new();
        if qubits.iter().any(|q| !unique.insert(*q)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a gate cannot repeat the same qubit",
            ));
        }
        self.gates.push(Gate {
            name: name.to_lowercase(),
            qubits,
            params: params.unwrap_or_default(),
        });
        Ok(())
    }

    fn gates(&self) -> Vec<NativeGate> {
        self.gates.iter().map(NativeGate::from).collect()
    }

    fn remove_barriers(&mut self) {
        self.gates.retain(|gate| gate.name != "barrier");
    }

    fn cancel_adjacent_inverse_pairs(&mut self) -> usize {
        let mut changed = true;
        let mut removed = 0usize;

        while changed {
            changed = false;
            let mut i = 0usize;
            while i + 1 < self.gates.len() {
                let left = &self.gates[i];
                let right = &self.gates[i + 1];
                if left.qubits == right.qubits && gates_cancel(left, right) {
                    self.gates.drain(i..=i + 1);
                    removed += 2;
                    changed = true;
                    break;
                }
                i += 1;
            }
        }
        removed
    }

    fn merge_rz(&mut self) -> usize {
        let mut merged = 0usize;
        let mut i = 0usize;
        while i + 1 < self.gates.len() {
            let left = &self.gates[i];
            let right = &self.gates[i + 1];
            if left.name == "rz" && right.name == "rz" && left.qubits == right.qubits {
                let angle = left.params.first().copied().unwrap_or(0.0)
                    + right.params.first().copied().unwrap_or(0.0);
                self.gates[i].params = vec![angle];
                self.gates.remove(i + 1);
                merged += 1;
                continue;
            }
            i += 1;
        }
        merged
    }

    fn route_linear(&mut self, coupling_edges: Vec<(usize, usize)>) -> PyResult<usize> {
        let mut adjacency = vec![Vec::new(); self.num_qubits];
        for (a, b) in coupling_edges {
            if a >= self.num_qubits || b >= self.num_qubits {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "coupling qubit outside the circuit register",
                ));
            }
            adjacency[a].push(b);
            adjacency[b].push(a);
        }

        let mut routed = Vec::new();
        let mut swap_count = 0usize;
        let mut layout: Vec<usize> = (0..self.num_qubits).collect();

        for gate in &self.gates {
            if gate.qubits.len() < 2 {
                let mut routed_gate = gate.clone();
                routed_gate.qubits = gate.qubits.iter().map(|q| layout[*q]).collect();
                routed.push(routed_gate);
                continue;
            }

            let mut physical = gate.qubits.iter().map(|q| layout[*q]).collect::<Vec<_>>();
            if physical.len() >= 2 && !adjacency[physical[0]].contains(&physical[1]) {
                let path =
                    shortest_path(&adjacency, physical[0], physical[1]).ok_or_else(|| {
                        pyo3::exceptions::PyRuntimeError::new_err(
                            "no connected route for two-qubit gate",
                        )
                    })?;

                for pair in path.windows(2).take(path.len().saturating_sub(2)) {
                    let a = pair[0];
                    let b = pair[1];
                    routed.push(Gate {
                        name: "swap".to_string(),
                        qubits: vec![a, b],
                        params: Vec::new(),
                    });
                    swap_count += 1;
                    swap_layout(&mut layout, a, b);
                }
                physical = gate.qubits.iter().map(|q| layout[*q]).collect::<Vec<_>>();
            }

            let mut routed_gate = gate.clone();
            routed_gate.qubits = physical;
            routed.push(routed_gate);
        }

        self.gates = routed;
        Ok(swap_count)
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for gate in &self.gates {
            *counts.entry(gate.name.clone()).or_insert(0) += 1;
        }
        let dict = PyDict::new(py);
        dict.set_item("num_qubits", self.num_qubits)?;
        dict.set_item("gate_count", counts)?;
        dict.set_item("gate_count_total", self.gates.len())?;
        Ok(dict)
    }

    fn gate_count(&self) -> usize {
        self.gates.len()
    }
}

fn gates_cancel(left: &Gate, right: &Gate) -> bool {
    match (left.name.as_str(), right.name.as_str()) {
        ("h", "h")
        | ("x", "x")
        | ("y", "y")
        | ("z", "z")
        | ("cx", "cx")
        | ("cy", "cy")
        | ("cz", "cz")
        | ("swap", "swap") => true,
        ("rx", "rx") | ("ry", "ry") | ("rz", "rz") => {
            let a = left.params.first().copied().unwrap_or(0.0);
            let b = right.params.first().copied().unwrap_or(0.0);
            (a + b).abs() < 1e-12
        }
        _ => false,
    }
}

fn shortest_path(adjacency: &[Vec<usize>], start: usize, goal: usize) -> Option<Vec<usize>> {
    let mut queue = VecDeque::new();
    let mut parent = vec![None; adjacency.len()];
    queue.push_back(start);

    while let Some(node) = queue.pop_front() {
        if node == goal {
            break;
        }
        for &neighbor in &adjacency[node] {
            if parent[neighbor].is_none() && neighbor != start {
                parent[neighbor] = Some(node);
                queue.push_back(neighbor);
            }
        }
    }

    if parent[goal].is_none() && start != goal {
        return None;
    }
    let mut path = vec![goal];
    let mut node = goal;
    while node != start {
        node = parent[node]?;
        path.push(node);
    }
    path.reverse();
    Some(path)
}

fn swap_layout(layout: &mut [usize], physical_a: usize, physical_b: usize) {
    for logical in layout.iter_mut() {
        if *logical == physical_a {
            *logical = physical_b;
        } else if *logical == physical_b {
            *logical = physical_a;
        }
    }
}

#[pyfunction]
fn native_add(a: i64, b: i64) -> i64 {
    a + b
}

#[pymodule]
fn qos_compiler_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeCircuit>()?;
    m.add_class::<NativeGate>()?;
    m.add_function(wrap_pyfunction!(native_add, m)?)?;
    Ok(())
}
