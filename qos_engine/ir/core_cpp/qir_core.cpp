/**
 * @file qir_core.cpp
 * @brief Quantum Intermediate Representation (QIR) core implementation.
 *
 * Implements the QIR, Refined QIR, and Qernel abstractions as specified in
 * "QOS: A Quantum Operating System" (TUM, 2024), Section 5.
 *
 * Architecture:
 *   - QIR          : Directed Acyclic Graph  G=(V,E). V = gate nodes, E = qubit-level
 *                    scheduling dependencies. Used for gate-level analysis, critical-path
 *                    computation, and parallel layer extraction.
 *   - RefinedQIR   : Undirected Weighted Graph G=(V,E). V = logical qubits, edge weight =
 *                    number of two-qubit gates between that pair. Used for qubit-interaction
 *                    analysis and circuit-cut-point identification.
 *   - Qernel       : Container holding one QIR + one RefinedQIR + static compile-time
 *                    properties + nullable runtime (dynamic) properties.
 *
 * Python bindings are exposed via pybind11 under the module name `qos_ir_core`.
 *
 * C++ Standard : C++17
 * Dependencies  : STL, pybind11
 */

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/functional.h>

namespace py = pybind11;

// ============================================================================
// §0 — Forward declarations
// ============================================================================

class QIR;
class RefinedQIR;
class Qernel;

// ============================================================================
// §1 — GateType Enumeration
// ============================================================================

/**
 * @brief Enumeration of all supported quantum gate types.
 *
 * Covers single-qubit gates, two-qubit gates, three-qubit gates, and
 * special operations (MEASURE, RESET, BARRIER, CUSTOM).
 */
enum class GateType : uint8_t {
    // ── Single-qubit Clifford ──────────────────────────────────────────────
    H    = 0,  ///< Hadamard gate
    X    = 1,  ///< Pauli-X (NOT) gate
    Y    = 2,  ///< Pauli-Y gate
    Z    = 3,  ///< Pauli-Z gate
    S    = 4,  ///< S gate (√Z)
    T    = 5,  ///< T gate (π/8 gate)
    // ── Single-qubit rotation ─────────────────────────────────────────────
    RX   = 6,  ///< Rotation around X-axis: Rx(θ)
    RY   = 7,  ///< Rotation around Y-axis: Ry(θ)
    RZ   = 8,  ///< Rotation around Z-axis: Rz(θ)
    // ── Two-qubit gates ───────────────────────────────────────────────────
    CX   = 9,  ///< Controlled-NOT (CNOT)
    CY   = 10, ///< Controlled-Y
    CZ   = 11, ///< Controlled-Z
    SWAP = 12, ///< SWAP gate
    ISWAP= 13, ///< iSWAP gate
    // ── Three-qubit gates ─────────────────────────────────────────────────
    CCX  = 14, ///< Toffoli (Controlled-Controlled-X)
    // ── Special / control-flow ────────────────────────────────────────────
    MEASURE = 15, ///< Measurement operation
    RESET   = 16, ///< Qubit reset to |0⟩
    BARRIER = 17, ///< Synchronisation barrier (scheduling hint)
    CUSTOM  = 18, ///< User-defined / opaque gate
};

/**
 * @brief Returns true if the gate type is a two-qubit entangling gate.
 *
 * Used by both QIR and Qernel to compute the non-local gate count and
 * entanglement ratio.
 */
[[nodiscard]] static bool is_non_local(GateType t) noexcept {
    switch (t) {
        case GateType::CX:
        case GateType::CY:
        case GateType::CZ:
        case GateType::SWAP:
        case GateType::ISWAP:
        case GateType::CCX:
            return true;
        default:
            return false;
    }
}

/**
 * @brief Human-readable string representation for a GateType.
 */
[[nodiscard]] static std::string gate_type_name(GateType t) {
    switch (t) {
        case GateType::H:       return "H";
        case GateType::X:       return "X";
        case GateType::Y:       return "Y";
        case GateType::Z:       return "Z";
        case GateType::S:       return "S";
        case GateType::T:       return "T";
        case GateType::RX:      return "RX";
        case GateType::RY:      return "RY";
        case GateType::RZ:      return "RZ";
        case GateType::CX:      return "CX";
        case GateType::CY:      return "CY";
        case GateType::CZ:      return "CZ";
        case GateType::SWAP:    return "SWAP";
        case GateType::ISWAP:   return "ISWAP";
        case GateType::CCX:     return "CCX";
        case GateType::MEASURE: return "MEASURE";
        case GateType::RESET:   return "RESET";
        case GateType::BARRIER: return "BARRIER";
        case GateType::CUSTOM:  return "CUSTOM";
        default:                return "UNKNOWN";
    }
}

// ============================================================================
// §2 — GateNode
// ============================================================================

/**
 * @brief A node in the QIR directed acyclic graph representing one gate
 *        application.
 *
 * Per Section 5.1 of the QOS paper, each node carries:
 *   - gate_id        : globally unique identifier within this QIR instance
 *   - gate_type      : gate kind (see GateType)
 *   - target_qubits  : the qubits the gate directly acts on
 *   - control_qubits : the qubits that condition the gate (empty for
 *                      unconditional gates)
 *   - label          : optional human-readable label (e.g., "cx_0_1")
 *
 * The degree property (deg(Vi) = number of control-flow paths) is computed
 * dynamically by QIR and is NOT stored here to preserve single source of truth.
 */
struct GateNode {
    uint64_t              gate_id;
    GateType              gate_type;
    std::vector<uint32_t> target_qubits;
    std::vector<uint32_t> control_qubits;
    std::string           label;  ///< Optional descriptive label.

    GateNode() = default;

    GateNode(uint64_t        id,
             GateType        type,
             std::vector<uint32_t> targets,
             std::vector<uint32_t> controls = {},
             std::string     lbl = "")
        : gate_id(id)
        , gate_type(type)
        , target_qubits(std::move(targets))
        , control_qubits(std::move(controls))
        , label(std::move(lbl))
    {
        if (target_qubits.empty()) {
            throw std::invalid_argument(
                "GateNode: target_qubits must not be empty (gate_id="
                + std::to_string(id) + ")");
        }
    }

    /**
     * @brief Returns all qubits (targets ∪ controls) involved in this gate.
     */
    [[nodiscard]] std::vector<uint32_t> all_qubits() const {
        std::vector<uint32_t> result = target_qubits;
        result.insert(result.end(), control_qubits.begin(), control_qubits.end());
        return result;
    }

    [[nodiscard]] bool is_non_local_gate() const noexcept {
        return ::is_non_local(gate_type);
    }

    [[nodiscard]] std::string repr() const {
        std::ostringstream oss;
        oss << "GateNode(id=" << gate_id
            << ", type=" << gate_type_name(gate_type)
            << ", targets=[";
        for (size_t i = 0; i < target_qubits.size(); ++i) {
            if (i) oss << ",";
            oss << target_qubits[i];
        }
        oss << "]";
        if (!control_qubits.empty()) {
            oss << ", controls=[";
            for (size_t i = 0; i < control_qubits.size(); ++i) {
                if (i) oss << ",";
                oss << control_qubits[i];
            }
            oss << "]";
        }
        if (!label.empty()) oss << ", label=\"" << label << "\"";
        oss << ")";
        return oss.str();
    }
};

// ============================================================================
// §3 — QIR (Quantum Intermediate Representation)
// ============================================================================

/**
 * @brief Directed Acyclic Graph representation of a quantum circuit.
 *
 * G = (V, E) where:
 *   - V  : GateNode vertices indexed by gate_id
 *   - E  : directed edges (u → v) meaning gate u must complete before gate v
 *          (scheduling dependency along a shared qubit)
 *
 * The graph is implemented as an adjacency list using std::unordered_map.
 * Both successor and predecessor lists are maintained for efficient
 * topological operations (layer extraction, critical path, in-degree counting).
 *
 * Thread-safety: none (single-threaded use assumed).
 */
class QIR {
public:
    // ── Types ──────────────────────────────────────────────────────────────
    using GateId   = uint64_t;
    using AdjList  = std::unordered_map<GateId, std::unordered_set<GateId>>;

    // ── Construction / Destruction ─────────────────────────────────────────

    QIR() = default;
    QIR(const QIR&) = default;
    QIR(QIR&&) noexcept = default;
    QIR& operator=(const QIR&) = default;
    QIR& operator=(QIR&&) noexcept = default;
    ~QIR() = default;

    // ── Mutation API ───────────────────────────────────────────────────────

    /**
     * @brief Adds a gate node to the QIR.
     *
     * @throws std::invalid_argument if a node with the same gate_id exists.
     * @throws std::invalid_argument if target_qubits is empty.
     */
    void add_gate_node(uint64_t        gate_id,
                       GateType        gate_type,
                       std::vector<uint32_t> target_qubits,
                       std::vector<uint32_t> control_qubits = {},
                       std::string     label = "")
    {
        if (nodes_.count(gate_id)) {
            throw std::invalid_argument(
                "QIR::add_gate_node: gate_id " + std::to_string(gate_id)
                + " already exists");
        }
        nodes_.emplace(gate_id,
                       GateNode(gate_id, gate_type,
                                std::move(target_qubits),
                                std::move(control_qubits),
                                std::move(label)));
        // Ensure adjacency entries exist (even for isolated nodes).
        successors_[gate_id];
        predecessors_[gate_id];
    }

    /**
     * @brief Adds a directed dependency edge (from_id → to_id).
     *
     * Semantics: gate `from_id` must finish before gate `to_id` can start
     * (they share at least one qubit).
     *
     * @throws std::invalid_argument if either node is not found.
     * @throws std::invalid_argument if the edge would introduce a cycle.
     *         (Cycle detection is performed lazily only when the edge is added;
     *          for large circuits this is O(V+E) per call — acceptable for
     *          circuits where edges are added in topological order, as is normal
     *          when converting from a Qiskit DAG.)
     */
    void add_dependency_edge(GateId from_id, GateId to_id) {
        require_node(from_id, "add_dependency_edge (from)");
        require_node(to_id,   "add_dependency_edge (to)");

        if (from_id == to_id) {
            throw std::invalid_argument(
                "QIR::add_dependency_edge: self-loop is not allowed (id="
                + std::to_string(from_id) + ")");
        }

        // Skip duplicate edges silently.
        if (successors_.at(from_id).count(to_id)) return;

        // Cycle check: is `from_id` reachable FROM `to_id`?
        if (is_reachable(to_id, from_id)) {
            throw std::invalid_argument(
                "QIR::add_dependency_edge: adding edge "
                + std::to_string(from_id) + " → " + std::to_string(to_id)
                + " would create a cycle");
        }

        successors_[from_id].insert(to_id);
        predecessors_[to_id].insert(from_id);
    }

    // ── Query API ──────────────────────────────────────────────────────────

    /**
     * @brief Returns the GateNode for a given gate_id.
     * @throws std::out_of_range if not found.
     */
    [[nodiscard]] const GateNode& get_node(GateId id) const {
        auto it = nodes_.find(id);
        if (it == nodes_.end()) {
            throw std::out_of_range(
                "QIR::get_node: gate_id " + std::to_string(id) + " not found");
        }
        return it->second;
    }

    /**
     * @brief Returns all gate nodes.
     */
    [[nodiscard]] std::vector<GateNode> get_all_nodes() const {
        std::vector<GateNode> result;
        result.reserve(nodes_.size());
        for (const auto& [id, node] : nodes_) result.push_back(node);
        return result;
    }

    /**
     * @brief Returns the number of gate nodes.
     */
    [[nodiscard]] size_t node_count() const noexcept { return nodes_.size(); }

    /**
     * @brief Returns the number of dependency edges.
     */
    [[nodiscard]] size_t edge_count() const noexcept {
        size_t total = 0;
        for (const auto& [id, succs] : successors_) total += succs.size();
        return total;
    }

    /**
     * @brief Returns true if the given gate_id exists in this QIR.
     */
    [[nodiscard]] bool has_node(GateId id) const noexcept {
        return nodes_.count(id) > 0;
    }

    /**
     * @brief Returns the successor (dependent) gate IDs of a node.
     */
    [[nodiscard]] std::vector<GateId> get_successors(GateId id) const {
        require_node(id, "get_successors");
        const auto& s = successors_.at(id);
        return {s.begin(), s.end()};
    }

    /**
     * @brief Returns the predecessor (dependency) gate IDs of a node.
     */
    [[nodiscard]] std::vector<GateId> get_predecessors(GateId id) const {
        require_node(id, "get_predecessors");
        const auto& p = predecessors_.at(id);
        return {p.begin(), p.end()};
    }

    /**
     * @brief Returns the degree deg(Vi) = number of control-flow paths
     *        that include gate Vi.
     *
     * Per the QOS paper (Section 5.1), the degree of a gate node is the
     * total number of paths through the DAG that pass through it.  This is
     * equivalent to: deg(Vi) = (paths from any root to Vi) ×
     *                          (paths from Vi to any leaf).
     *
     * Both sub-counts are computed with memoised DFS.
     */
    [[nodiscard]] uint64_t get_degree(GateId id) const {
        require_node(id, "get_degree");
        // Count paths FROM any source (in-degree == 0) TO this node.
        uint64_t from = count_paths_to(id);
        // Count paths FROM this node TO any sink (out-degree == 0).
        uint64_t to   = count_paths_from(id);
        return from * to;
    }

    /**
     * @brief Returns gate IDs whose degree exceeds `threshold`.
     *
     * These are "hotspot gates" — gates that participate in many control-flow
     * paths and are therefore critical to optimise.
     */
    [[nodiscard]] std::vector<GateId> get_hotspot_gates(uint64_t threshold) const {
        std::vector<GateId> result;
        for (const auto& [id, _] : nodes_) {
            if (get_degree(id) > threshold) result.push_back(id);
        }
        // Stable sort descending by degree for deterministic output.
        std::sort(result.begin(), result.end(),
                  [this](GateId a, GateId b) {
                      return get_degree(a) > get_degree(b);
                  });
        return result;
    }

    /**
     * @brief Decomposes the circuit into parallel execution layers.
     *
     * Returns a list of layers L0, L1, … where each layer Li is a set of gate
     * IDs that can be executed in parallel (no intra-layer dependencies).
     * This is the standard Kahn's algorithm topological level assignment.
     */
    [[nodiscard]] std::vector<std::vector<GateId>> get_layers() const {
        // Compute in-degree for every node.
        std::unordered_map<GateId, int> in_deg;
        in_deg.reserve(nodes_.size());
        for (const auto& [id, _] : nodes_) in_deg[id] = 0;
        for (const auto& [id, succs] : successors_) {
            for (GateId s : succs) ++in_deg[s];
        }

        std::queue<GateId> frontier;
        for (const auto& [id, deg] : in_deg) {
            if (deg == 0) frontier.push(id);
        }

        std::vector<std::vector<GateId>> layers;
        size_t processed = 0;

        while (!frontier.empty()) {
            std::vector<GateId> layer;
            // Drain the current frontier into a layer.
            size_t layer_size = frontier.size();
            while (layer_size--) {
                GateId cur = frontier.front(); frontier.pop();
                layer.push_back(cur);
                ++processed;
                for (GateId s : successors_.at(cur)) {
                    if (--in_deg[s] == 0) frontier.push(s);
                }
            }
            std::sort(layer.begin(), layer.end()); // deterministic order
            layers.push_back(std::move(layer));
        }

        if (processed != nodes_.size()) {
            // This should never happen given cycle detection in add_dependency_edge.
            throw std::logic_error(
                "QIR::get_layers: graph contains a cycle (internal error)");
        }
        return layers;
    }

    /**
     * @brief Computes the critical path of the DAG.
     *
     * The critical path is the longest dependency chain (in terms of gate
     * count) from any source node to any sink node.  Returns the ordered
     * sequence of gate IDs along that path.
     *
     * Algorithm: forward DP on topological order, then backtrack.
     */
    [[nodiscard]] std::vector<GateId> get_critical_path() const {
        if (nodes_.empty()) return {};

        // Topological order via Kahn's.
        auto topo = topological_order();

        // dist[v] = length of longest path ending at v (gate count, 1-based).
        std::unordered_map<GateId, uint64_t> dist;
        std::unordered_map<GateId, GateId>   prev;
        dist.reserve(topo.size());

        for (GateId v : topo) {
            dist[v] = 1; // gate itself counts as 1
            prev[v] = std::numeric_limits<GateId>::max(); // sentinel: no predecessor
        }

        for (GateId u : topo) {
            for (GateId v : successors_.at(u)) {
                if (dist[u] + 1 > dist[v]) {
                    dist[v] = dist[u] + 1;
                    prev[v] = u;
                }
            }
        }

        // Find the sink with maximum distance.
        GateId end_node = std::numeric_limits<GateId>::max();
        uint64_t max_dist = 0;
        for (const auto& [id, d] : dist) {
            if (d > max_dist) { max_dist = d; end_node = id; }
        }

        if (end_node == std::numeric_limits<GateId>::max()) return {};

        // Backtrack from end_node.
        std::vector<GateId> path;
        GateId cur = end_node;
        const GateId sentinel = std::numeric_limits<GateId>::max();
        while (cur != sentinel) {
            path.push_back(cur);
            cur = prev.count(cur) ? prev.at(cur) : sentinel;
        }
        std::reverse(path.begin(), path.end());
        return path;
    }

    /**
     * @brief Returns the depth of the circuit (number of parallel layers).
     */
    [[nodiscard]] size_t depth() const {
        return get_layers().size();
    }

    /**
     * @brief Returns the length of the critical path (number of gates).
     */
    [[nodiscard]] size_t critical_path_length() const {
        return get_critical_path().size();
    }

    /**
     * @brief Returns the count of non-local (two-/three-qubit) gates.
     */
    [[nodiscard]] size_t non_local_gate_count() const noexcept {
        size_t count = 0;
        for (const auto& [id, node] : nodes_) {
            if (node.is_non_local_gate()) ++count;
        }
        return count;
    }

    /**
     * @brief Returns the ratio of non-local gates to total gates.
     *
     * Returns 0.0 when the circuit is empty.
     */
    [[nodiscard]] double entanglement_ratio() const noexcept {
        if (nodes_.empty()) return 0.0;
        return static_cast<double>(non_local_gate_count())
             / static_cast<double>(nodes_.size());
    }

    /**
     * @brief Returns the number of distinct logical qubits referenced.
     */
    [[nodiscard]] size_t qubit_count() const noexcept {
        std::unordered_set<uint32_t> qubits;
        for (const auto& [id, node] : nodes_) {
            for (uint32_t q : node.target_qubits)  qubits.insert(q);
            for (uint32_t q : node.control_qubits) qubits.insert(q);
        }
        return qubits.size();
    }

    /**
     * @brief Returns the set of root gate IDs (no predecessors).
     */
    [[nodiscard]] std::vector<GateId> get_roots() const {
        std::vector<GateId> roots;
        for (const auto& [id, preds] : predecessors_) {
            if (preds.empty()) roots.push_back(id);
        }
        return roots;
    }

    /**
     * @brief Returns the set of leaf gate IDs (no successors).
     */
    [[nodiscard]] std::vector<GateId> get_leaves() const {
        std::vector<GateId> leaves;
        for (const auto& [id, succs] : successors_) {
            if (succs.empty()) leaves.push_back(id);
        }
        return leaves;
    }

    /**
     * @brief Returns a DOT-format string of the DAG (for debugging / visualisation).
     */
    [[nodiscard]] std::string to_dot() const {
        std::ostringstream oss;
        oss << "digraph QIR {\n";
        for (const auto& [id, node] : nodes_) {
            oss << "  " << id
                << " [label=\"" << gate_type_name(node.gate_type)
                << "\\n[" << id << "]\"];\n";
        }
        for (const auto& [from, succs] : successors_) {
            for (GateId to : succs) {
                oss << "  " << from << " -> " << to << ";\n";
            }
        }
        oss << "}\n";
        return oss.str();
    }

private:
    // ── Internal storage ───────────────────────────────────────────────────
    std::unordered_map<GateId, GateNode>                    nodes_;
    AdjList                                                  successors_;
    AdjList                                                  predecessors_;

    // ── Internal helpers ───────────────────────────────────────────────────

    void require_node(GateId id, const std::string& ctx) const {
        if (!nodes_.count(id)) {
            throw std::out_of_range(
                "QIR::" + ctx + ": gate_id " + std::to_string(id) + " not found");
        }
    }

    /**
     * @brief BFS reachability check: can we reach `target` starting from `source`?
     */
    [[nodiscard]] bool is_reachable(GateId source, GateId target) const {
        if (source == target) return true;
        std::unordered_set<GateId> visited;
        std::queue<GateId> q;
        q.push(source);
        visited.insert(source);
        while (!q.empty()) {
            GateId cur = q.front(); q.pop();
            for (GateId s : successors_.at(cur)) {
                if (s == target) return true;
                if (!visited.count(s)) {
                    visited.insert(s);
                    q.push(s);
                }
            }
        }
        return false;
    }

    /**
     * @brief Returns gates in topological order (Kahn's algorithm).
     */
    [[nodiscard]] std::vector<GateId> topological_order() const {
        std::unordered_map<GateId, int> in_deg;
        for (const auto& [id, _] : nodes_) in_deg[id] = 0;
        for (const auto& [id, succs] : successors_) {
            for (GateId s : succs) ++in_deg[s];
        }

        std::queue<GateId> q;
        for (const auto& [id, deg] : in_deg) {
            if (deg == 0) q.push(id);
        }

        std::vector<GateId> order;
        order.reserve(nodes_.size());
        while (!q.empty()) {
            GateId cur = q.front(); q.pop();
            order.push_back(cur);
            for (GateId s : successors_.at(cur)) {
                if (--in_deg[s] == 0) q.push(s);
            }
        }
        return order;
    }

    /**
     * @brief Counts the number of paths from any source (root) TO node `id`.
     *
     * Uses memoised forward DP on topological order.
     */
    [[nodiscard]] uint64_t count_paths_to(GateId target) const {
        auto topo = topological_order();
        std::unordered_map<GateId, uint64_t> cnt;
        for (const auto& [id, _] : nodes_) cnt[id] = 0;

        // Sources (root nodes) have one path to themselves.
        for (GateId v : topo) {
            if (predecessors_.at(v).empty()) cnt[v] = 1;
        }
        for (GateId v : topo) {
            for (GateId s : successors_.at(v)) {
                cnt[s] += cnt[v];
            }
            if (v == target) break; // early exit
        }
        return (cnt.count(target) ? cnt.at(target) : 0ULL);
    }

    /**
     * @brief Counts the number of paths FROM node `id` to any sink (leaf).
     *
     * Uses memoised backward DP (reversed topological order).
     */
    [[nodiscard]] uint64_t count_paths_from(GateId source) const {
        auto topo = topological_order();
        std::unordered_map<GateId, uint64_t> cnt;
        for (const auto& [id, _] : nodes_) cnt[id] = 0;

        // Sinks (leaf nodes) have one path from themselves.
        for (GateId v : topo) {
            if (successors_.at(v).empty()) cnt[v] = 1;
        }
        // Traverse in reverse topological order.
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            GateId v = *it;
            for (GateId s : successors_.at(v)) {
                cnt[v] += cnt[s];
            }
            // Ensure leaf nodes keep their count of 1.
            if (successors_.at(v).empty()) cnt[v] = 1;
        }
        return (cnt.count(source) ? cnt.at(source) : 0ULL);
    }
};

// ============================================================================
// §4 — RefinedQIR (Qubit-Interaction Graph)
// ============================================================================

/**
 * @brief Undirected weighted qubit-interaction graph.
 *
 * G = (V, E) where:
 *   - V : logical qubit IDs
 *   - E : undirected edges; weight(Vi, Vj) = number of two-qubit gates
 *         sharing qubits Vi and Vj
 *
 * As described in Section 5.1 of the QOS paper:
 *   - Hotspot qubits: qubits with high weighted degree (sum of edge weights).
 *   - Cut candidates: edges with weight == 1 (a single two-qubit gate connects
 *     the pair; removing it disconnects the interaction graph).
 */
class RefinedQIR {
public:
    using QubitId   = uint32_t;
    using Weight    = uint32_t;
    // Edge: (min_qubit, max_qubit) → weight  (canonical ordering for undirected)
    using EdgeKey   = std::pair<QubitId, QubitId>;

    struct EdgeKeyHash {
        size_t operator()(const EdgeKey& k) const noexcept {
            size_t h1 = std::hash<QubitId>{}(k.first);
            size_t h2 = std::hash<QubitId>{}(k.second);
            return h1 ^ (h2 << 32) ^ (h2 >> 32);
        }
    };

    RefinedQIR() = default;
    RefinedQIR(const RefinedQIR&) = default;
    RefinedQIR(RefinedQIR&&) noexcept = default;
    RefinedQIR& operator=(const RefinedQIR&) = default;
    RefinedQIR& operator=(RefinedQIR&&) noexcept = default;
    ~RefinedQIR() = default;

    // ── Population API ─────────────────────────────────────────────────────

    /**
     * @brief Builds this RefinedQIR from a fully-constructed QIR.
     *
     * Iterates every gate in the QIR.  For each gate involving 2+ qubits
     * (i.e., is_non_local_gate()), increments the edge weight for every
     * pair of qubits.
     *
     * After this call any previous state is cleared.
     */
    void build_from_qir(const QIR& qir) {
        qubits_.clear();
        adj_.clear();

        for (const GateNode& node : qir.get_all_nodes()) {
            if (!node.is_non_local_gate()) continue;

            auto all_q = node.all_qubits();
            // Register all qubits.
            for (QubitId q : all_q) qubits_.insert(q);

            // Increment weight for all pairs.
            for (size_t i = 0; i < all_q.size(); ++i) {
                for (size_t j = i + 1; j < all_q.size(); ++j) {
                    QubitId a = all_q[i], b = all_q[j];
                    if (a > b) std::swap(a, b);
                    EdgeKey key{a, b};
                    adj_[key]++;
                }
            }
        }
        // Ensure isolated qubits (those with only single-qubit gates) appear.
        for (const GateNode& node : qir.get_all_nodes()) {
            for (QubitId q : node.all_qubits()) qubits_.insert(q);
        }
    }

    /**
     * @brief Manually registers a qubit in this graph (e.g. if building
     *        without a QIR).
     */
    void add_qubit(QubitId q) {
        qubits_.insert(q);
    }

    /**
     * @brief Manually increments the interaction weight between two qubits.
     *
     * @throws std::invalid_argument if q1 == q2.
     */
    void add_interaction(QubitId q1, QubitId q2, Weight delta = 1) {
        if (q1 == q2) {
            throw std::invalid_argument(
                "RefinedQIR::add_interaction: self-interaction not allowed (q="
                + std::to_string(q1) + ")");
        }
        qubits_.insert(q1);
        qubits_.insert(q2);
        if (q1 > q2) std::swap(q1, q2);
        adj_[{q1, q2}] += delta;
    }

    // ── Query API ──────────────────────────────────────────────────────────

    /**
     * @brief Returns the weight of the edge (q1, q2), or 0 if none.
     */
    [[nodiscard]] Weight edge_weight(QubitId q1, QubitId q2) const noexcept {
        if (q1 > q2) std::swap(q1, q2);
        auto it = adj_.find({q1, q2});
        return (it != adj_.end()) ? it->second : 0;
    }

    /**
     * @brief Returns the weighted degree of qubit q:
     *        wdeg(q) = Σ weight(q, v) for all neighbours v.
     */
    [[nodiscard]] uint64_t get_qubit_degree(QubitId q) const {
        if (!qubits_.count(q)) {
            throw std::out_of_range(
                "RefinedQIR::get_qubit_degree: qubit " + std::to_string(q)
                + " not found");
        }
        uint64_t total = 0;
        for (const auto& [key, w] : adj_) {
            if (key.first == q || key.second == q) total += w;
        }
        return total;
    }

    /**
     * @brief Returns qubit IDs whose weighted degree exceeds `threshold`.
     *
     * Hotspot qubits are candidates for physical mapping optimisation or
     * virtualisation.
     */
    [[nodiscard]] std::vector<QubitId> get_hotspot_qubits(uint64_t threshold) const {
        std::vector<QubitId> result;
        for (QubitId q : qubits_) {
            if (get_qubit_degree(q) > threshold) result.push_back(q);
        }
        std::sort(result.begin(), result.end(),
                  [this](QubitId a, QubitId b) {
                      return get_qubit_degree(a) > get_qubit_degree(b);
                  });
        return result;
    }

    /**
     * @brief Returns edges that are circuit-cut candidates.
     *
     * Per Section 5.1: an edge with weight == 1 between Vi and Vj means there
     * is exactly one two-qubit gate connecting them.  Cutting at this gate
     * (virtualising it) would partition the circuit into two independent
     * sub-circuits.
     *
     * Returns vector of (q1, q2, weight) tuples.
     */
    [[nodiscard]] std::vector<std::tuple<QubitId, QubitId, Weight>>
    get_cut_candidates() const {
        std::vector<std::tuple<QubitId, QubitId, Weight>> result;
        for (const auto& [key, w] : adj_) {
            if (w == 1) result.emplace_back(key.first, key.second, w);
        }
        // Sort for deterministic output: by (q1, q2).
        std::sort(result.begin(), result.end());
        return result;
    }

    /**
     * @brief Returns all edges as (q1, q2, weight) triples.
     */
    [[nodiscard]] std::vector<std::tuple<QubitId, QubitId, Weight>>
    get_all_edges() const {
        std::vector<std::tuple<QubitId, QubitId, Weight>> result;
        result.reserve(adj_.size());
        for (const auto& [key, w] : adj_) {
            result.emplace_back(key.first, key.second, w);
        }
        std::sort(result.begin(), result.end());
        return result;
    }

    /**
     * @brief Returns all qubit IDs registered in this graph.
     */
    [[nodiscard]] std::vector<QubitId> get_qubits() const {
        std::vector<QubitId> result(qubits_.begin(), qubits_.end());
        std::sort(result.begin(), result.end());
        return result;
    }

    /**
     * @brief Returns the total number of unique qubit-pair interactions.
     */
    [[nodiscard]] size_t edge_count() const noexcept { return adj_.size(); }

    /**
     * @brief Returns the number of qubits in the graph.
     */
    [[nodiscard]] size_t qubit_count() const noexcept { return qubits_.size(); }

private:
    std::unordered_set<QubitId>                           qubits_;
    std::unordered_map<EdgeKey, Weight, EdgeKeyHash>      adj_;
};

// ============================================================================
// §5 — Qernel
// ============================================================================

/**
 * @brief Container aggregating a QIR, Refined QIR, and circuit properties.
 *
 * Follows the definition in Section 5 of the QOS paper:
 *
 *   Qernel = {QIR, RefinedQIR, StaticProps, DynamicProps}
 *
 * Static properties are computed at compile / submission time.
 * Dynamic properties are set at runtime by the QOS scheduler / executor and
 * are represented as std::optional to distinguish "not yet set" from a zero.
 *
 * Property access is unified via get_property() / set_dynamic_property() /
 * get_static_property() using string-keyed dispatch to remain extensible.
 */
class Qernel {
public:
    // ── Static Properties ──────────────────────────────────────────────────

    struct StaticProperties {
        size_t   size               = 0;   ///< Number of logical qubits
        size_t   depth              = 0;   ///< Number of parallel gate layers
        size_t   non_local_gate_count = 0; ///< Count of 2-/3-qubit gates
        double   entanglement_ratio = 0.0; ///< non_local / total gates
        size_t   critical_path_length = 0; ///< Gates on the critical path
        size_t   total_gate_count   = 0;   ///< Total number of gates

        [[nodiscard]] std::string repr() const {
            std::ostringstream oss;
            oss << "StaticProperties{"
                << "size=" << size
                << ", depth=" << depth
                << ", total_gates=" << total_gate_count
                << ", non_local_gates=" << non_local_gate_count
                << ", entanglement_ratio=" << entanglement_ratio
                << ", critical_path_length=" << critical_path_length
                << "}";
            return oss.str();
        }
    };

    // ── Dynamic Properties ─────────────────────────────────────────────────

    /**
     * @brief Layout: a map from logical qubit index to physical qubit index.
     */
    using QubitLayout = std::unordered_map<uint32_t, uint32_t>;

    struct DynamicProperties {
        std::optional<double>     fidelity_estimation;  ///< [0,1] estimated circuit fidelity
        std::optional<uint64_t>   execution_time_ns;    ///< Estimated execution time in ns
        std::optional<uint32_t>   qpu_assignment_id;    ///< ID of the assigned QPU
        std::optional<QubitLayout> layout;               ///< Logical → physical qubit map

        [[nodiscard]] std::string repr() const {
            std::ostringstream oss;
            oss << "DynamicProperties{";
            oss << "fidelity=" << (fidelity_estimation.has_value()
                    ? std::to_string(*fidelity_estimation) : "null");
            oss << ", exec_time_ns=" << (execution_time_ns.has_value()
                    ? std::to_string(*execution_time_ns) : "null");
            oss << ", qpu_id=" << (qpu_assignment_id.has_value()
                    ? std::to_string(*qpu_assignment_id) : "null");
            oss << ", layout=" << (layout.has_value() ? "<set>" : "null");
            oss << "}";
            return oss.str();
        }
    };

    // ── Construction ───────────────────────────────────────────────────────

    Qernel() = default;
    Qernel(const Qernel&) = default;
    Qernel(Qernel&&) noexcept = default;
    Qernel& operator=(const Qernel&) = default;
    Qernel& operator=(Qernel&&) noexcept = default;
    ~Qernel() = default;

    // ── QIR / RefinedQIR access ────────────────────────────────────────────

    /**
     * @brief Returns a mutable reference to the embedded QIR.
     */
    [[nodiscard]] QIR& get_qir() noexcept { return qir_; }

    /**
     * @brief Returns a const reference to the embedded QIR.
     */
    [[nodiscard]] const QIR& get_qir() const noexcept { return qir_; }

    /**
     * @brief Returns a mutable reference to the embedded RefinedQIR.
     */
    [[nodiscard]] RefinedQIR& get_refined_qir() noexcept { return refined_qir_; }

    /**
     * @brief Returns a const reference to the embedded RefinedQIR.
     */
    [[nodiscard]] const RefinedQIR& get_refined_qir() const noexcept {
        return refined_qir_;
    }

    // ── Static property computation ────────────────────────────────────────

    /**
     * @brief (Re-)computes all static properties from the current QIR state.
     *
     * Should be called after the QIR is fully populated (all gates and edges
     * added) and again whenever the circuit is mutated.
     *
     * Also rebuilds the RefinedQIR from the current QIR.
     */
    void compute_static_properties() {
        static_props_.size = qir_.qubit_count();
        static_props_.total_gate_count = qir_.node_count();
        static_props_.depth = qir_.depth();
        static_props_.non_local_gate_count = qir_.non_local_gate_count();
        static_props_.entanglement_ratio = qir_.entanglement_ratio();
        static_props_.critical_path_length = qir_.critical_path_length();

        // Rebuild RefinedQIR.
        refined_qir_.build_from_qir(qir_);

        static_computed_ = true;
    }

    /**
     * @brief Returns const ref to the static properties.
     *
     * @throws std::logic_error if compute_static_properties() has not been called.
     */
    [[nodiscard]] const StaticProperties& static_properties() const {
        if (!static_computed_) {
            throw std::logic_error(
                "Qernel::static_properties: call compute_static_properties() first");
        }
        return static_props_;
    }

    /**
     * @brief Returns ref to the dynamic properties (always valid, fields may be null).
     */
    [[nodiscard]] DynamicProperties& dynamic_properties() noexcept {
        return dynamic_props_;
    }

    [[nodiscard]] const DynamicProperties& dynamic_properties() const noexcept {
        return dynamic_props_;
    }

    // ── Unified property access ────────────────────────────────────────────

    /**
     * @brief Sets a dynamic property by name.
     *
     * Supported keys:
     *   "fidelity_estimation"  → double
     *   "execution_time_ns"    → uint64_t
     *   "qpu_assignment_id"    → uint32_t
     *   "layout"               → std::unordered_map<uint32_t,uint32_t>
     *
     * The value is passed as a py::object and converted.  Throws py::cast_error
     * on type mismatch.
     */
    void set_dynamic_property(const std::string& key, const py::object& value) {
        if (key == "fidelity_estimation") {
            dynamic_props_.fidelity_estimation = value.cast<double>();
        } else if (key == "execution_time_ns") {
            dynamic_props_.execution_time_ns = value.cast<uint64_t>();
        } else if (key == "qpu_assignment_id") {
            dynamic_props_.qpu_assignment_id = value.cast<uint32_t>();
        } else if (key == "layout") {
            dynamic_props_.layout = value.cast<QubitLayout>();
        } else {
            throw std::invalid_argument(
                "Qernel::set_dynamic_property: unknown key '" + key + "'. "
                "Valid keys: fidelity_estimation, execution_time_ns, "
                "qpu_assignment_id, layout");
        }
    }

    /**
     * @brief Gets a property by name (static or dynamic).
     *
     * Returns py::none() for dynamic properties that have not been set.
     *
     * Static property keys:
     *   "size", "depth", "total_gate_count", "non_local_gate_count",
     *   "entanglement_ratio", "critical_path_length"
     *
     * Dynamic property keys:
     *   "fidelity_estimation", "execution_time_ns", "qpu_assignment_id", "layout"
     *
     * @throws std::logic_error   if a static key is requested before compute_static_properties().
     * @throws std::invalid_argument if the key is unknown.
     */
    [[nodiscard]] py::object get_property(const std::string& key) const {
        // ── Static properties ──────────────────────────────────────────────
        if (key == "size") {
            check_static(key);
            return py::cast(static_props_.size);
        }
        if (key == "depth") {
            check_static(key);
            return py::cast(static_props_.depth);
        }
        if (key == "total_gate_count") {
            check_static(key);
            return py::cast(static_props_.total_gate_count);
        }
        if (key == "non_local_gate_count") {
            check_static(key);
            return py::cast(static_props_.non_local_gate_count);
        }
        if (key == "entanglement_ratio") {
            check_static(key);
            return py::cast(static_props_.entanglement_ratio);
        }
        if (key == "critical_path_length") {
            check_static(key);
            return py::cast(static_props_.critical_path_length);
        }
        // ── Dynamic properties ─────────────────────────────────────────────
        if (key == "fidelity_estimation") {
            if (dynamic_props_.fidelity_estimation.has_value())
                return py::cast(*dynamic_props_.fidelity_estimation);
            return py::none();
        }
        if (key == "execution_time_ns") {
            if (dynamic_props_.execution_time_ns.has_value())
                return py::cast(*dynamic_props_.execution_time_ns);
            return py::none();
        }
        if (key == "qpu_assignment_id") {
            if (dynamic_props_.qpu_assignment_id.has_value())
                return py::cast(*dynamic_props_.qpu_assignment_id);
            return py::none();
        }
        if (key == "layout") {
            if (dynamic_props_.layout.has_value())
                return py::cast(*dynamic_props_.layout);
            return py::none();
        }

        throw std::invalid_argument(
            "Qernel::get_property: unknown key '" + key + "'");
    }

    /**
     * @brief Returns true if compute_static_properties() has been called at
     *        least once.
     */
    [[nodiscard]] bool is_static_computed() const noexcept {
        return static_computed_;
    }

    [[nodiscard]] std::string repr() const {
        std::ostringstream oss;
        oss << "Qernel{gates=" << qir_.node_count()
            << ", edges=" << qir_.edge_count();
        if (static_computed_) {
            oss << ", " << static_props_.repr();
        } else {
            oss << ", static_props=<not computed>";
        }
        oss << ", " << dynamic_props_.repr() << "}";
        return oss.str();
    }

private:
    QIR                qir_;
    RefinedQIR         refined_qir_;
    StaticProperties   static_props_;
    DynamicProperties  dynamic_props_;
    bool               static_computed_ = false;

    void check_static(const std::string& key) const {
        if (!static_computed_) {
            throw std::logic_error(
                "Qernel::get_property('" + key + "'): call "
                "compute_static_properties() first");
        }
    }
};

// ============================================================================
// §6 — pybind11 Module
// ============================================================================

PYBIND11_MODULE(qos_ir_core, m) {
    m.doc() = R"doc(
        qos_ir_core — Quantum Intermediate Representation core module.

        Implements the QIR, RefinedQIR, and Qernel abstractions from
        "QOS: A Quantum Operating System" (TUM, 2024), Section 5.

        Classes:
            GateType    — Enum of supported quantum gate types.
            GateNode    — A gate in the QIR DAG.
            QIR         — Directed Acyclic Graph of gate nodes and scheduling
                          dependencies.
            RefinedQIR  — Undirected weighted qubit-interaction graph.
            Qernel      — Top-level container: QIR + RefinedQIR + properties.
    )doc";

    // ── GateType ────────────────────────────────────────────────────────────
    py::enum_<GateType>(m, "GateType",
        "Enumeration of all supported quantum gate types.")
        .value("H",       GateType::H,       "Hadamard gate")
        .value("X",       GateType::X,       "Pauli-X (NOT)")
        .value("Y",       GateType::Y,       "Pauli-Y")
        .value("Z",       GateType::Z,       "Pauli-Z")
        .value("S",       GateType::S,       "S gate (√Z)")
        .value("T",       GateType::T,       "T gate (π/8)")
        .value("RX",      GateType::RX,      "Rotation around X-axis")
        .value("RY",      GateType::RY,      "Rotation around Y-axis")
        .value("RZ",      GateType::RZ,      "Rotation around Z-axis")
        .value("CX",      GateType::CX,      "Controlled-NOT")
        .value("CY",      GateType::CY,      "Controlled-Y")
        .value("CZ",      GateType::CZ,      "Controlled-Z")
        .value("SWAP",    GateType::SWAP,    "SWAP")
        .value("ISWAP",   GateType::ISWAP,   "iSWAP")
        .value("CCX",     GateType::CCX,     "Toffoli (CCX)")
        .value("MEASURE", GateType::MEASURE, "Measurement")
        .value("RESET",   GateType::RESET,   "Qubit reset")
        .value("BARRIER", GateType::BARRIER, "Scheduling barrier")
        .value("CUSTOM",  GateType::CUSTOM,  "User-defined opaque gate")
        .export_values();

    // ── GateNode ────────────────────────────────────────────────────────────
    py::class_<GateNode>(m, "GateNode",
        R"doc(
        A gate node in the QIR DAG.

        Attributes:
            gate_id        (int)       : Unique identifier within a QIR.
            gate_type      (GateType)  : Type of the gate.
            target_qubits  (List[int]) : Qubits the gate directly acts on.
            control_qubits (List[int]) : Qubits conditioning the gate.
            label          (str)       : Optional human-readable label.
        )doc")
        .def(py::init<uint64_t,
                      GateType,
                      std::vector<uint32_t>,
                      std::vector<uint32_t>,
                      std::string>(),
             py::arg("gate_id"),
             py::arg("gate_type"),
             py::arg("target_qubits"),
             py::arg("control_qubits") = std::vector<uint32_t>{},
             py::arg("label") = std::string{},
             "Construct a GateNode.")
        .def_readwrite("gate_id",        &GateNode::gate_id)
        .def_readwrite("gate_type",      &GateNode::gate_type)
        .def_readwrite("target_qubits",  &GateNode::target_qubits)
        .def_readwrite("control_qubits", &GateNode::control_qubits)
        .def_readwrite("label",          &GateNode::label)
        .def("all_qubits",         &GateNode::all_qubits,
             "Returns all qubits (targets ∪ controls) involved in this gate.")
        .def("is_non_local_gate",  &GateNode::is_non_local_gate,
             "Returns True if this is a multi-qubit entangling gate.")
        .def("__repr__",           &GateNode::repr);

    // ── QIR ────────────────────────────────────────────────────────────────
    py::class_<QIR>(m, "QIR",
        R"doc(
        Quantum Intermediate Representation: a Directed Acyclic Graph (DAG).

        G = (V, E) where V = gate nodes, E = scheduling dependency edges
        (u → v means gate u must complete before gate v).

        Per QOS paper Section 5.1.
        )doc")
        .def(py::init<>(), "Construct an empty QIR.")
        // ── Mutation ──────────────────────────────────────────────────────
        .def("add_gate_node",
             &QIR::add_gate_node,
             py::arg("gate_id"),
             py::arg("gate_type"),
             py::arg("target_qubits"),
             py::arg("control_qubits") = std::vector<uint32_t>{},
             py::arg("label") = std::string{},
             "Add a gate node to the QIR. Raises ValueError if gate_id already exists.")
        .def("add_dependency_edge",
             &QIR::add_dependency_edge,
             py::arg("from_id"),
             py::arg("to_id"),
             "Add a directed scheduling dependency from_id → to_id. "
             "Raises ValueError on cycles or missing nodes.")
        // ── Query ─────────────────────────────────────────────────────────
        .def("get_node",        &QIR::get_node,     py::arg("gate_id"),
             "Returns the GateNode for the given gate_id.")
        .def("get_all_nodes",   &QIR::get_all_nodes,
             "Returns all gate nodes.")
        .def("has_node",        &QIR::has_node,     py::arg("gate_id"),
             "Returns True if gate_id exists.")
        .def("node_count",      &QIR::node_count,
             "Number of gate nodes.")
        .def("edge_count",      &QIR::edge_count,
             "Number of dependency edges.")
        .def("get_successors",  &QIR::get_successors,  py::arg("gate_id"),
             "Returns gate IDs that depend on the given gate.")
        .def("get_predecessors",&QIR::get_predecessors, py::arg("gate_id"),
             "Returns gate IDs that the given gate depends on.")
        .def("get_roots",       &QIR::get_roots,
             "Returns gate IDs with no predecessors.")
        .def("get_leaves",      &QIR::get_leaves,
             "Returns gate IDs with no successors.")
        // ── Analysis ──────────────────────────────────────────────────────
        .def("get_degree",
             &QIR::get_degree,
             py::arg("gate_id"),
             "Returns deg(Vi) = number of control-flow paths through gate Vi.")
        .def("get_hotspot_gates",
             &QIR::get_hotspot_gates,
             py::arg("threshold"),
             "Returns gate IDs whose degree exceeds threshold, sorted descending.")
        .def("get_layers",
             &QIR::get_layers,
             "Returns parallel execution layers [[gate_id, ...], ...] "
             "(Kahn's topological levelling).")
        .def("get_critical_path",
             &QIR::get_critical_path,
             "Returns the longest gate-count path through the DAG as [gate_id, ...].")
        .def("depth",                &QIR::depth,
             "Number of parallel execution layers.")
        .def("critical_path_length", &QIR::critical_path_length,
             "Number of gates on the critical path.")
        .def("non_local_gate_count", &QIR::non_local_gate_count,
             "Count of 2-/3-qubit entangling gates.")
        .def("entanglement_ratio",   &QIR::entanglement_ratio,
             "Ratio of non-local gates to total gates.")
        .def("qubit_count",          &QIR::qubit_count,
             "Number of distinct logical qubits referenced.")
        .def("to_dot",               &QIR::to_dot,
             "Returns a DOT-format string of the DAG for visualisation.");

    // ── RefinedQIR ──────────────────────────────────────────────────────────
    py::class_<RefinedQIR>(m, "RefinedQIR",
        R"doc(
        Undirected weighted qubit-interaction graph.

        G = (V, E) where V = logical qubits and edge weight(Vi, Vj) =
        number of two-qubit gates between Vi and Vj.

        Per QOS paper Section 5.1: used to identify hotspot qubits and
        circuit cut candidates.
        )doc")
        .def(py::init<>(), "Construct an empty RefinedQIR.")
        // ── Population ────────────────────────────────────────────────────
        .def("build_from_qir",
             &RefinedQIR::build_from_qir,
             py::arg("qir"),
             "Build the qubit-interaction graph from a QIR instance. "
             "Clears any previous state.")
        .def("add_qubit",
             &RefinedQIR::add_qubit,
             py::arg("qubit_id"),
             "Manually register a qubit.")
        .def("add_interaction",
             &RefinedQIR::add_interaction,
             py::arg("q1"),
             py::arg("q2"),
             py::arg("delta") = 1,
             "Increment the interaction weight between q1 and q2 by delta.")
        // ── Query ─────────────────────────────────────────────────────────
        .def("edge_weight",
             &RefinedQIR::edge_weight,
             py::arg("q1"),
             py::arg("q2"),
             "Returns the interaction weight between q1 and q2 (0 if no edge).")
        .def("get_qubit_degree",
             &RefinedQIR::get_qubit_degree,
             py::arg("qubit_id"),
             "Returns the weighted degree of qubit (sum of its edge weights).")
        .def("get_hotspot_qubits",
             &RefinedQIR::get_hotspot_qubits,
             py::arg("threshold"),
             "Returns qubit IDs whose weighted degree exceeds threshold, "
             "sorted descending by degree.")
        .def("get_cut_candidates",
             &RefinedQIR::get_cut_candidates,
             "Returns edges with weight==1 as [(q1, q2, weight)] — "
             "circuit-cut point candidates per QOS paper Section 5.1.")
        .def("get_all_edges",
             &RefinedQIR::get_all_edges,
             "Returns all edges as [(q1, q2, weight)].")
        .def("get_qubits",
             &RefinedQIR::get_qubits,
             "Returns all registered qubit IDs.")
        .def("edge_count",  &RefinedQIR::edge_count,
             "Number of qubit-pair interaction edges.")
        .def("qubit_count", &RefinedQIR::qubit_count,
             "Number of qubits in the graph.");

    // ── Qernel::StaticProperties ────────────────────────────────────────────
    py::class_<Qernel::StaticProperties>(m, "StaticProperties",
        "Compile-time properties of a Qernel.")
        .def(py::init<>())
        .def_readwrite("size",
                       &Qernel::StaticProperties::size,
                       "Number of logical qubits.")
        .def_readwrite("depth",
                       &Qernel::StaticProperties::depth,
                       "Number of parallel gate layers (circuit depth).")
        .def_readwrite("total_gate_count",
                       &Qernel::StaticProperties::total_gate_count,
                       "Total number of gates.")
        .def_readwrite("non_local_gate_count",
                       &Qernel::StaticProperties::non_local_gate_count,
                       "Count of 2-/3-qubit entangling gates.")
        .def_readwrite("entanglement_ratio",
                       &Qernel::StaticProperties::entanglement_ratio,
                       "Ratio of non-local to total gates ∈ [0.0, 1.0].")
        .def_readwrite("critical_path_length",
                       &Qernel::StaticProperties::critical_path_length,
                       "Number of gates on the critical path.")
        .def("__repr__", &Qernel::StaticProperties::repr);

    // ── Qernel::DynamicProperties ───────────────────────────────────────────
    py::class_<Qernel::DynamicProperties>(m, "DynamicProperties",
        "Runtime properties of a Qernel (initially None/null).")
        .def(py::init<>())
        .def_property(
            "fidelity_estimation",
            [](const Qernel::DynamicProperties& self) -> py::object {
                if (self.fidelity_estimation.has_value())
                    return py::cast(*self.fidelity_estimation);
                return py::none();
            },
            [](Qernel::DynamicProperties& self, py::object v) {
                if (v.is_none()) self.fidelity_estimation.reset();
                else self.fidelity_estimation = v.cast<double>();
            },
            "Estimated circuit fidelity ∈ [0,1], or None.")
        .def_property(
            "execution_time_ns",
            [](const Qernel::DynamicProperties& self) -> py::object {
                if (self.execution_time_ns.has_value())
                    return py::cast(*self.execution_time_ns);
                return py::none();
            },
            [](Qernel::DynamicProperties& self, py::object v) {
                if (v.is_none()) self.execution_time_ns.reset();
                else self.execution_time_ns = v.cast<uint64_t>();
            },
            "Estimated execution time in nanoseconds, or None.")
        .def_property(
            "qpu_assignment_id",
            [](const Qernel::DynamicProperties& self) -> py::object {
                if (self.qpu_assignment_id.has_value())
                    return py::cast(*self.qpu_assignment_id);
                return py::none();
            },
            [](Qernel::DynamicProperties& self, py::object v) {
                if (v.is_none()) self.qpu_assignment_id.reset();
                else self.qpu_assignment_id = v.cast<uint32_t>();
            },
            "ID of the QPU assigned to execute this Qernel, or None.")
        .def_property(
            "layout",
            [](const Qernel::DynamicProperties& self) -> py::object {
                if (self.layout.has_value()) return py::cast(*self.layout);
                return py::none();
            },
            [](Qernel::DynamicProperties& self, py::object v) {
                if (v.is_none()) self.layout.reset();
                else self.layout = v.cast<Qernel::QubitLayout>();
            },
            "Logical qubit → physical qubit mapping (dict[int, int]), or None.")
        .def("__repr__", &Qernel::DynamicProperties::repr);

    // ── Qernel ─────────────────────────────────────────────────────────────
    py::class_<Qernel>(m, "Qernel",
        R"doc(
        A Qernel is the central abstraction in the QOS system.

        It holds:
            qir         (QIR)              : Gate-level DAG representation.
            refined_qir (RefinedQIR)       : Qubit-interaction graph.
            static_props (StaticProperties): Compile-time metrics.
            dynamic_props (DynamicProperties): Runtime-assigned metrics.

        Workflow:
            1. Populate the QIR via qernel.qir.add_gate_node() / .add_dependency_edge().
            2. Call qernel.compute_static_properties() to derive all static metrics
               and rebuild the RefinedQIR.
            3. At runtime, set dynamic properties via qernel.set_dynamic_property().
            4. Read any property via qernel.get_property(key).

        Per QOS paper Section 5.
        )doc")
        .def(py::init<>(), "Construct an empty Qernel.")
        // ── QIR / RefinedQIR access ───────────────────────────────────────
        .def_property_readonly("qir",
             py::overload_cast<>(&Qernel::get_qir),
             py::return_value_policy::reference_internal,
             "The embedded QIR (mutable).")
        .def_property_readonly("refined_qir",
             py::overload_cast<>(&Qernel::get_refined_qir),
             py::return_value_policy::reference_internal,
             "The embedded RefinedQIR (rebuilt by compute_static_properties).")
        // ── Properties ───────────────────────────────────────────────────
        .def("compute_static_properties",
             &Qernel::compute_static_properties,
             "Computes all static properties from the current QIR and rebuilds "
             "the RefinedQIR.  Must be called before accessing static properties.")
        .def_property_readonly("static_properties",
             &Qernel::static_properties,
             "Returns the StaticProperties struct (call compute_static_properties first).")
        .def_property_readonly("dynamic_properties",
             py::overload_cast<>(&Qernel::dynamic_properties),
             py::return_value_policy::reference_internal,
             "Returns the DynamicProperties struct (always accessible; fields may be None).")
        .def("is_static_computed",
             &Qernel::is_static_computed,
             "Returns True if compute_static_properties() has been called.")
        // ── Unified property API ──────────────────────────────────────────
        .def("set_dynamic_property",
             &Qernel::set_dynamic_property,
             py::arg("key"),
             py::arg("value"),
             R"doc(
             Set a dynamic (runtime) property by name.

             Keys and expected Python types:
                 "fidelity_estimation"  : float
                 "execution_time_ns"    : int
                 "qpu_assignment_id"    : int
                 "layout"               : dict[int, int]
             )doc")
        .def("get_property",
             &Qernel::get_property,
             py::arg("key"),
             R"doc(
             Get a property by name (static or dynamic).

             Static keys (require compute_static_properties() first):
                 "size", "depth", "total_gate_count", "non_local_gate_count",
                 "entanglement_ratio", "critical_path_length"

             Dynamic keys (return None if not yet set):
                 "fidelity_estimation", "execution_time_ns",
                 "qpu_assignment_id", "layout"
             )doc")
        .def("__repr__", &Qernel::repr);

    // ── Module-level helpers ────────────────────────────────────────────────
    m.def("is_non_local_gate",
          &is_non_local,
          py::arg("gate_type"),
          "Returns True if the gate type is a two-/three-qubit entangling gate.");

    m.def("gate_type_name",
          &gate_type_name,
          py::arg("gate_type"),
          "Returns the human-readable name of a GateType.");
}
