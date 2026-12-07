/**
 * bundler.cpp
 *
 * Multi-Programmer (Section 8.2 — QOS, TUM 2024)
 * ================================================
 * Implements spatial multiplexing of multiple Qernels onto a single QPU by
 * partitioning the physical qubit space into disjoint regions and assigning
 * compatible Qernel pairs to those regions.
 *
 * Design goals
 * ------------
 *  - C++17, STL-only data structures (no external graph library).
 *  - BFS-based connected-subgraph enumeration and disjoint-placement search.
 *  - Pybind11 bindings exposing the full public API to Python.
 *
 * Reference
 * ---------
 *  QOS: A Quantum Operating System (TUM 2024), §8.2 Multi-Programmer.
 *
 * Compatibility formula (paper §8.2.1)
 * --------------------------------------
 *  qc = alpha * u_eff + beta * ER_b + gamma * PA_b
 *
 *  where
 *    u_eff           = (|Q_a| + |Q_b|) / |Q_hw|        (utilisation)
 *    ER_b            = entanglement_ratio of Qernel b
 *    PA_b            = parallelism of Qernel b
 *    alpha, beta, gamma are empirically tuned weights (default 0.4 / 0.3 / 0.3)
 */

// ---------------------------------------------------------------------------
// Standard library includes
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// Pybind11
// ---------------------------------------------------------------------------
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Forward declarations
// ---------------------------------------------------------------------------
struct HardwareTopology;
struct QernelDescriptor;
class  CompatibilityScorer;
class  MultiProgrammer;

// ===========================================================================
// HardwareTopology
// ===========================================================================

/**
 * @brief Describes the physical QPU that Qernels are mapped onto.
 *
 * Holds connectivity, error characteristics, and decoherence times that the
 * Multi-Programmer uses when selecting disjoint qubit regions for co-located
 * Qernels.
 */
struct HardwareTopology {
    // -----------------------------------------------------------------------
    // Data members
    // -----------------------------------------------------------------------

    /** Total number of physical qubits on the QPU. */
    int num_qubits{0};

    /**
     * Coupling map as an undirected edge list.
     * Each pair (u, v) means qubit u and qubit v can directly interact.
     */
    std::vector<std::pair<int, int>> coupling_map;

    /** Per-qubit readout (measurement) error rate in [0, 1]. */
    std::vector<double> readout_errors;

    /** Per-qubit two-qubit gate error rate in [0, 1]. */
    std::vector<double> gate_errors;

    /** Per-qubit T2 decoherence time in microseconds. */
    std::vector<double> t2_times_us;

    /** Canonical backend identifier string (e.g. "ibm_brisbane"). */
    std::string backend_name;

    // -----------------------------------------------------------------------
    // Internal adjacency list (built lazily on first use)
    // -----------------------------------------------------------------------
private:
    mutable std::vector<std::vector<int>> adj_;
    mutable bool adj_built_{false};

    void build_adj() const {
        adj_.assign(static_cast<std::size_t>(num_qubits), {});
        for (auto& [u, v] : coupling_map) {
            if (u < 0 || u >= num_qubits || v < 0 || v >= num_qubits) {
                throw std::out_of_range(
                    "HardwareTopology: coupling_map contains qubit index out of range");
            }
            adj_[static_cast<std::size_t>(u)].push_back(v);
            adj_[static_cast<std::size_t>(v)].push_back(u);
        }
        adj_built_ = true;
    }

public:
    /** Read-only adjacency list (built on first access). */
    const std::vector<std::vector<int>>& adjacency() const {
        if (!adj_built_) build_adj();
        return adj_;
    }

    /**
     * @brief Enumerate all connected subgraphs of exactly @p size qubits.
     *
     * Uses a BFS-based expansion strategy:
     *  1. For every qubit as seed, grow a connected set of exactly @p size
     *     qubits by iteratively expanding the BFS frontier.
     *  2. Canonicalise each set (sorted vector) and insert into a dedup set.
     *
     * Complexity: O(n * 2^n) worst-case for large QPUs, but in practice
     * coupling maps are sparse and @p size << n, so this is tractable.
     *
     * @param size  Desired subgraph size (number of qubits).
     * @return      Deduplicated list of connected subgraphs, each given as a
     *              sorted vector of physical qubit indices.
     */
    std::vector<std::vector<int>> get_connected_subgraphs(int size) const {
        if (!adj_built_) build_adj();

        if (size <= 0 || size > num_qubits) {
            throw std::invalid_argument(
                "get_connected_subgraphs: size must be in [1, num_qubits]");
        }

        // Store unique subgraphs as sorted vectors inside a set<vector<int>>.
        std::set<std::vector<int>> unique_sets;

        // Each BFS state: current connected set + frontier of neighbours.
        // We represent the state as (sorted members, frontier set).
        // To avoid exponential blowup we prune: only expand qubits whose
        // index is greater than the seed, AND that are neighbours of the
        // current set (connected growth).
        struct State {
            std::vector<int> members;        // sorted
            std::vector<int> frontier;       // candidates (sorted, > members[0])
        };

        for (int seed = 0; seed < num_qubits; ++seed) {
            // Seed the BFS queue
            std::queue<State> bfs;
            {
                State s0;
                s0.members = {seed};
                // Frontier: all neighbours of seed with index >= seed
                for (int nb : adj_[static_cast<std::size_t>(seed)]) {
                    if (nb > seed) s0.frontier.push_back(nb);
                }
                std::sort(s0.frontier.begin(), s0.frontier.end());
                bfs.push(std::move(s0));
            }

            while (!bfs.empty()) {
                State st = std::move(bfs.front());
                bfs.pop();

                if (static_cast<int>(st.members.size()) == size) {
                    unique_sets.insert(st.members);
                    continue;
                }

                // Expand: try adding each frontier qubit in turn
                for (std::size_t fi = 0; fi < st.frontier.size(); ++fi) {
                    int q = st.frontier[fi];

                    State ns;
                    ns.members = st.members;
                    ns.members.push_back(q);
                    std::sort(ns.members.begin(), ns.members.end());

                    // Build new frontier: neighbours of q that are:
                    //   (a) not already in members
                    //   (b) > seed   (canonical pruning to avoid duplicates)
                    //   (c) not already in the current frontier before fi
                    std::unordered_set<int> member_set(ns.members.begin(), ns.members.end());
                    std::unordered_set<int> new_front_set(
                        st.frontier.begin() + static_cast<std::ptrdiff_t>(fi) + 1,
                        st.frontier.end());

                    for (int nb : adj_[static_cast<std::size_t>(q)]) {
                        if (nb > seed && member_set.find(nb) == member_set.end()) {
                            new_front_set.insert(nb);
                        }
                    }

                    ns.frontier.assign(new_front_set.begin(), new_front_set.end());
                    std::sort(ns.frontier.begin(), ns.frontier.end());

                    if (static_cast<int>(ns.members.size()) +
                            static_cast<int>(ns.frontier.size()) >= size - static_cast<int>(ns.members.size()) + static_cast<int>(ns.members.size()) ||
                        static_cast<int>(ns.frontier.size()) + static_cast<int>(ns.members.size()) >= size) {
                        bfs.push(std::move(ns));
                    }
                }
            }
        }

        return std::vector<std::vector<int>>(unique_sets.begin(), unique_sets.end());
    }

    // -----------------------------------------------------------------------
    // Validation helper
    // -----------------------------------------------------------------------

    /**
     * @brief Validate internal consistency of the topology.
     * @throws std::invalid_argument on inconsistency.
     */
    void validate() const {
        if (num_qubits <= 0) {
            throw std::invalid_argument("HardwareTopology: num_qubits must be positive");
        }
        auto check_vec = [&](const std::vector<double>& v, const char* name) {
            if (!v.empty() && static_cast<int>(v.size()) != num_qubits) {
                std::ostringstream oss;
                oss << "HardwareTopology: " << name
                    << " length (" << v.size()
                    << ") does not match num_qubits (" << num_qubits << ")";
                throw std::invalid_argument(oss.str());
            }
        };
        check_vec(readout_errors, "readout_errors");
        check_vec(gate_errors,    "gate_errors");
        check_vec(t2_times_us,    "t2_times_us");
    }
};

// ===========================================================================
// QernelDescriptor
// ===========================================================================

/**
 * @brief Lightweight descriptor of a Qernel (quantum kernel) passed from
 *        the Python runtime.
 *
 * Contains the static resource requirements and the physical layout already
 * assigned by the mapper (if any).
 */
struct QernelDescriptor {
    /** Unique identifier (matches Python-side Qernel.id). */
    std::string id;

    /** Number of logical qubits required. */
    int num_qubits{0};

    /**
     * Estimated circuit depth (normalised or absolute, as provided by the
     * Python profiler).
     */
    double depth{0.0};

    /**
     * Entanglement ratio: fraction of two-qubit gates relative to total gates.
     * In [0, 1].
     */
    double entanglement_ratio{0.0};

    /**
     * Parallelism metric: average number of gates executable in parallel per
     * layer, normalised to [0, 1].
     */
    double parallelism{0.0};

    /**
     * Physical qubit indices currently assigned by the mapper.
     * Empty if not yet placed.
     */
    std::vector<int> physical_layout;

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    /** @return true iff the Qernel has already been assigned a physical layout. */
    [[nodiscard]] bool is_placed() const noexcept {
        return !physical_layout.empty();
    }

    /** @return Sorted copy of physical_layout for overlap checking. */
    [[nodiscard]] std::vector<int> sorted_layout() const {
        auto sl = physical_layout;
        std::sort(sl.begin(), sl.end());
        return sl;
    }

    /**
     * @brief Validate the descriptor.
     * @throws std::invalid_argument on invalid fields.
     */
    void validate() const {
        if (id.empty()) {
            throw std::invalid_argument("QernelDescriptor: id must not be empty");
        }
        if (num_qubits <= 0) {
            throw std::invalid_argument("QernelDescriptor: num_qubits must be positive");
        }
        if (entanglement_ratio < 0.0 || entanglement_ratio > 1.0) {
            throw std::invalid_argument(
                "QernelDescriptor: entanglement_ratio must be in [0, 1]");
        }
        if (parallelism < 0.0 || parallelism > 1.0) {
            throw std::invalid_argument(
                "QernelDescriptor: parallelism must be in [0, 1]");
        }
        if (!physical_layout.empty() &&
            static_cast<int>(physical_layout.size()) != num_qubits) {
            throw std::invalid_argument(
                "QernelDescriptor: physical_layout size does not match num_qubits");
        }
    }
};

// ===========================================================================
// CompatibilityScorer
// ===========================================================================

/**
 * @brief Computes pairwise compatibility scores between Qernels.
 *
 * Implements the formula from QOS §8.2.1:
 *
 *   qc = alpha * u_eff + beta * ER_b + gamma * PA_b
 *
 * where Qernel b is the one being considered for co-scheduling alongside a.
 *
 * Default weights: alpha = 0.4, beta = 0.3, gamma = 0.3 (sum = 1.0).
 */
class CompatibilityScorer {
public:
    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------

    /**
     * @param alpha  Weight for effective utilisation term.
     * @param beta   Weight for entanglement-ratio term.
     * @param gamma  Weight for parallelism term.
     */
    explicit CompatibilityScorer(double alpha = 0.4,
                                 double beta  = 0.3,
                                 double gamma = 0.3)
        : alpha_(alpha), beta_(beta), gamma_(gamma)
    {
        constexpr double eps = 1e-9;
        if (alpha_ < 0.0 || beta_ < 0.0 || gamma_ < 0.0) {
            throw std::invalid_argument(
                "CompatibilityScorer: weights must be non-negative");
        }
        double total = alpha_ + beta_ + gamma_;
        if (std::abs(total - 1.0) > eps) {
            // Auto-normalise rather than hard-error; document the behaviour.
            alpha_ /= total;
            beta_  /= total;
            gamma_ /= total;
        }
    }

    // -----------------------------------------------------------------------
    // Public API
    // -----------------------------------------------------------------------

    /**
     * @brief Compute the compatibility score qc for placing @p b alongside @p a.
     *
     * @param a   Primary Qernel (already in the bundle or being considered).
     * @param b   Candidate Qernel to add.
     * @param hw  Target hardware topology.
     * @return    Scalar score in [0, ~1]; higher is more compatible.
     */
    double score(const QernelDescriptor& a,
                 const QernelDescriptor& b,
                 const HardwareTopology& hw) const
    {
        if (hw.num_qubits <= 0) {
            throw std::invalid_argument(
                "CompatibilityScorer::score: hw.num_qubits must be positive");
        }

        const double u   = compute_u_eff(a, b, hw);
        const double er  = b.entanglement_ratio;
        const double pa  = b.parallelism;

        return alpha_ * u + beta_ * er + gamma_ * pa;
    }

    /**
     * @brief Check whether two Qernels share any physical qubit.
     *
     * Both Qernels must have non-empty physical_layout vectors.
     *
     * @return true  iff the layouts share at least one qubit index.
     */
    [[nodiscard]] bool layouts_overlap(const QernelDescriptor& a,
                                       const QernelDescriptor& b) const noexcept
    {
        if (a.physical_layout.empty() || b.physical_layout.empty()) {
            return false;  // undefined layout → assume no overlap
        }

        // O(n log n) via sorted intersection
        auto sa = a.sorted_layout();
        auto sb = b.sorted_layout();

        std::vector<int> intersection;
        std::set_intersection(sa.begin(), sa.end(),
                              sb.begin(), sb.end(),
                              std::back_inserter(intersection));
        return !intersection.empty();
    }

    /**
     * @brief Effective QPU utilisation when placing @p a and @p b together.
     *
     *   u_eff = (|Q_a| + |Q_b|) / |Q_hw|
     *
     * Clamped to [0, 1] even if the combined size exceeds the QPU (this
     * indicates infeasibility, caught separately by MultiProgrammer::can_fit).
     */
    [[nodiscard]] double compute_u_eff(const QernelDescriptor& a,
                                       const QernelDescriptor& b,
                                       const HardwareTopology& hw) const noexcept
    {
        const double combined = static_cast<double>(a.num_qubits + b.num_qubits);
        const double capacity = static_cast<double>(hw.num_qubits);
        return std::min(1.0, combined / capacity);
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    [[nodiscard]] double alpha() const noexcept { return alpha_; }
    [[nodiscard]] double beta()  const noexcept { return beta_;  }
    [[nodiscard]] double gamma() const noexcept { return gamma_; }

private:
    double alpha_;
    double beta_;
    double gamma_;
};

// ===========================================================================
// MultiProgrammer
// ===========================================================================

/**
 * @brief Core engine implementing QOS §8.2 spatial multiplexing.
 *
 * The bundler groups pending Qernels into *bundles* — sets of Qernels that
 * can execute simultaneously on disjoint qubit regions of the same QPU.
 *
 * Algorithm overview (bundle())
 * -----------------------------
 *  1. Sort pending Qernels by descending num_qubits (larger Qernels placed
 *     first to reduce fragmentation).
 *  2. Greedy pair selection: for each unscheduled Qernel a, find the
 *     unscheduled Qernel b with the highest compatibility score.
 *  3. Feasibility checks:
 *       (a) Combined qubit count ≤ hw.num_qubits.
 *       (b) Compatibility score ≥ compat_threshold_.
 *       (c) No physical-layout overlap (restrict policy).
 *  4. If no compatible partner is found, the Qernel forms a singleton bundle.
 *  5. Return the list of bundles (each bundle is a list of Qernel IDs).
 */
class MultiProgrammer {
public:
    // -----------------------------------------------------------------------
    // Construction
    // -----------------------------------------------------------------------

    /**
     * @param hw                 Target hardware topology.
     * @param compat_threshold   Minimum compatibility score to allow bundling.
     * @param fidelity_epsilon   Maximum tolerated fidelity loss from bundling
     *                           (reserved for future policy integration).
     */
    explicit MultiProgrammer(HardwareTopology    hw,
                             double              compat_threshold = 0.6,
                             double              fidelity_epsilon = 0.05)
        : hw_(std::move(hw))
        , compat_threshold_(compat_threshold)
        , fidelity_epsilon_(fidelity_epsilon)
        , scorer_()
    {
        hw_.validate();

        if (compat_threshold_ < 0.0 || compat_threshold_ > 1.0) {
            throw std::invalid_argument(
                "MultiProgrammer: compat_threshold must be in [0, 1]");
        }
        if (fidelity_epsilon_ < 0.0 || fidelity_epsilon_ > 1.0) {
            throw std::invalid_argument(
                "MultiProgrammer: fidelity_epsilon must be in [0, 1]");
        }
    }

    // -----------------------------------------------------------------------
    // Public API
    // -----------------------------------------------------------------------

    /**
     * @brief Main bundling algorithm.
     *
     * Takes a list of pending QernelDescriptors and groups them into bundles
     * suitable for simultaneous execution on the QPU.
     *
     * @param pending  Qernels awaiting scheduling (may have or lack layouts).
     * @return         List of bundles; each bundle is a list of Qernel IDs.
     *                 Singleton bundles contain exactly one ID.
     */
    std::vector<std::vector<std::string>> bundle(
        std::vector<QernelDescriptor> pending)
    {
        // Validate inputs
        for (auto& q : pending) q.validate();

        // Step 1: Sort by descending num_qubits (largest first → less fragmentation)
        std::stable_sort(pending.begin(), pending.end(),
            [](const QernelDescriptor& x, const QernelDescriptor& y) {
                return x.num_qubits > y.num_qubits;
            });

        // Bookkeeping
        std::vector<bool>                    bundled(pending.size(), false);
        std::vector<std::vector<std::string>> result;

        for (std::size_t i = 0; i < pending.size(); ++i) {
            if (bundled[i]) continue;

            QernelDescriptor& a = pending[i];

            // Step 2: Find best compatible partner
            double      best_score = -std::numeric_limits<double>::infinity();
            std::size_t best_j     = pending.size();  // sentinel: no partner

            for (std::size_t j = i + 1; j < pending.size(); ++j) {
                if (bundled[j]) continue;

                QernelDescriptor& b = pending[j];

                // Step 3a: Capacity check
                if (!can_fit_pair(a, b)) continue;

                // Step 3b: Compatibility score check
                double sc = scorer_.score(a, b, hw_);
                if (sc < compat_threshold_) continue;

                // Step 3c: Overlap / placement policy
                if (a.is_placed() && b.is_placed()) {
                    // Both already have physical layouts: apply restrict policy
                    if (scorer_.layouts_overlap(a, b)) {
                        // Re-evaluation policy: try to find disjoint placements
                        auto placement_opt = find_disjoint_placements(a, b, hw_);
                        if (placement_opt.first.empty() || placement_opt.second.empty()) {
                            // Cannot resolve overlap → skip this pair
                            continue;
                        }
                        // Update layouts to the disjoint placements
                        b.physical_layout = placement_opt.second;
                        // (a's layout preserved; a was placed first)
                    }
                } else if (!a.is_placed() && !b.is_placed()) {
                    // Neither placed: find disjoint placements for both
                    auto [la, lb] = find_disjoint_placements(a, b, hw_);
                    if (la.empty() || lb.empty()) continue;
                    a.physical_layout = std::move(la);
                    b.physical_layout = std::move(lb);
                } else {
                    // One placed, one not: place the unplaced one in remaining space
                    bool placed = try_place_around_existing(a, b);
                    if (!placed) continue;
                }

                if (sc > best_score) {
                    best_score = sc;
                    best_j     = j;
                }
            }

            // Step 4: Form bundle
            if (best_j < pending.size()) {
                bundled[i]      = true;
                bundled[best_j] = true;
                result.push_back({a.id, pending[best_j].id});
            } else {
                // Singleton bundle
                bundled[i] = true;
                result.push_back({a.id});
            }
        }

        return result;
    }

    /**
     * @brief Check whether the total qubit demand of a bundle fits on the QPU.
     *
     * @param bundle_qernels  Qernels forming the proposed bundle.
     * @param hw              Target hardware topology.
     * @return                true iff sum of num_qubits ≤ hw.num_qubits.
     */
    [[nodiscard]] bool can_fit(const std::vector<QernelDescriptor>& bundle_qernels,
                               const HardwareTopology&              hw) const noexcept
    {
        int total = 0;
        for (const auto& q : bundle_qernels) total += q.num_qubits;
        return total <= hw.num_qubits;
    }

    /**
     * @brief BFS/DFS search for two disjoint connected subgraphs on the
     *        coupling map that can host Qernel @p a and Qernel @p b.
     *
     * Strategy
     * --------
     *  1. Enumerate connected subgraphs of size a.num_qubits.
     *  2. For each such subgraph S_a, enumerate connected subgraphs of size
     *     b.num_qubits in the graph induced by V \ S_a.
     *  3. Return the first pair found (greedy; optimisation for quality
     *     metrics such as T2 or gate error is left to the mapper layer).
     *
     * @return Pair of physical qubit index lists (for a, for b).
     *         Both vectors are empty if no disjoint placement exists.
     */
    [[nodiscard]] std::pair<std::vector<int>, std::vector<int>>
    find_disjoint_placements(const QernelDescriptor& a,
                             const QernelDescriptor& b,
                             const HardwareTopology& hw) const
    {
        const auto& adj = hw.adjacency();

        // BFS to grow a connected subgraph of a given size within an allowed set.
        auto bfs_subgraph = [&](int size,
                                const std::unordered_set<int>& allowed,
                                int seed) -> std::vector<int>
        {
            if (allowed.find(seed) == allowed.end()) return {};

            std::vector<int> component;
            std::unordered_set<int> visited;
            std::queue<int> q;

            q.push(seed);
            visited.insert(seed);

            while (!q.empty() && static_cast<int>(component.size()) < size) {
                int cur = q.front(); q.pop();
                component.push_back(cur);
                if (static_cast<int>(component.size()) == size) break;

                for (int nb : adj[static_cast<std::size_t>(cur)]) {
                    if (allowed.count(nb) && !visited.count(nb)) {
                        visited.insert(nb);
                        q.push(nb);
                    }
                }
            }

            if (static_cast<int>(component.size()) == size) return component;
            return {};
        };

        // All qubit indices
        std::unordered_set<int> all_qubits;
        all_qubits.reserve(static_cast<std::size_t>(hw.num_qubits));
        for (int q = 0; q < hw.num_qubits; ++q) all_qubits.insert(q);

        // Try each seed for the first Qernel
        for (int seed_a = 0; seed_a < hw.num_qubits; ++seed_a) {
            std::vector<int> la = bfs_subgraph(a.num_qubits, all_qubits, seed_a);
            if (la.empty()) continue;

            // Remaining qubits after placing a
            std::unordered_set<int> remaining = all_qubits;
            for (int q : la) remaining.erase(q);

            // Try each seed for the second Qernel in the remaining graph
            for (int seed_b = 0; seed_b < hw.num_qubits; ++seed_b) {
                if (!remaining.count(seed_b)) continue;
                std::vector<int> lb = bfs_subgraph(b.num_qubits, remaining, seed_b);
                if (!lb.empty()) {
                    return {la, lb};
                }
            }
        }

        return {{}, {}};  // No disjoint placement found
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    [[nodiscard]] const HardwareTopology&   hardware()           const noexcept { return hw_; }
    [[nodiscard]] double                    compat_threshold()   const noexcept { return compat_threshold_; }
    [[nodiscard]] double                    fidelity_epsilon()   const noexcept { return fidelity_epsilon_; }
    [[nodiscard]] const CompatibilityScorer& scorer()            const noexcept { return scorer_; }

private:
    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    /** Quick pair-level capacity check (avoids constructing a vector). */
    [[nodiscard]] bool can_fit_pair(const QernelDescriptor& a,
                                    const QernelDescriptor& b) const noexcept
    {
        return (a.num_qubits + b.num_qubits) <= hw_.num_qubits;
    }

    /**
     * @brief Attempt to place the unplaced Qernel in the qubit region not
     *        occupied by the already-placed one.
     *
     * Modifies the unplaced Qernel's physical_layout in-place.
     *
     * @return true iff a valid non-overlapping placement was found.
     */
    bool try_place_around_existing(QernelDescriptor& a,
                                   QernelDescriptor& b) const
    {
        // Identify which one is placed and which is not
        QernelDescriptor* placed   = a.is_placed() ? &a : &b;
        QernelDescriptor* unplaced = a.is_placed() ? &b : &a;

        const auto& adj = hw_.adjacency();

        // Build the set of occupied qubits
        std::unordered_set<int> occupied(placed->physical_layout.begin(),
                                          placed->physical_layout.end());

        // Remaining allowed qubits
        std::unordered_set<int> allowed;
        allowed.reserve(static_cast<std::size_t>(hw_.num_qubits - static_cast<int>(occupied.size())));
        for (int q = 0; q < hw_.num_qubits; ++q) {
            if (!occupied.count(q)) allowed.insert(q);
        }

        // BFS to find a connected region of the required size in `allowed`
        for (int seed = 0; seed < hw_.num_qubits; ++seed) {
            if (!allowed.count(seed)) continue;

            std::vector<int> component;
            std::unordered_set<int> visited;
            std::queue<int> bfs_q;
            bfs_q.push(seed);
            visited.insert(seed);

            while (!bfs_q.empty() &&
                   static_cast<int>(component.size()) < unplaced->num_qubits) {
                int cur = bfs_q.front(); bfs_q.pop();
                component.push_back(cur);
                if (static_cast<int>(component.size()) == unplaced->num_qubits) break;

                for (int nb : adj[static_cast<std::size_t>(cur)]) {
                    if (allowed.count(nb) && !visited.count(nb)) {
                        visited.insert(nb);
                        bfs_q.push(nb);
                    }
                }
            }

            if (static_cast<int>(component.size()) == unplaced->num_qubits) {
                unplaced->physical_layout = std::move(component);
                return true;
            }
        }

        return false;
    }

    // -----------------------------------------------------------------------
    // Member variables
    // -----------------------------------------------------------------------

    HardwareTopology    hw_;
    double              compat_threshold_;
    double              fidelity_epsilon_;
    CompatibilityScorer scorer_;
};

// ===========================================================================
// Pybind11 bindings
// ===========================================================================

PYBIND11_MODULE(qos_mp_core, m) {
    m.doc() = R"doc(
        qos_mp_core — Multi-Programmer core (C++17)
        ============================================
        Implements QOS §8.2 spatial multiplexing: bundling multiple Qernels
        onto the same QPU simultaneously via disjoint qubit-region assignment.

        Classes
        -------
        HardwareTopology
            Physical QPU descriptor: qubit count, coupling map, error vectors.

        QernelDescriptor
            Lightweight Qernel resource summary passed from the Python runtime.

        CompatibilityScorer
            Computes pairwise Qernel compatibility scores (paper formula §8.2.1).

        MultiProgrammer
            Core bundling engine; groups Qernels into co-schedulable bundles.
    )doc";

    // -----------------------------------------------------------------------
    // HardwareTopology
    // -----------------------------------------------------------------------
    py::class_<HardwareTopology>(m, "HardwareTopology",
        R"doc(
        Describes the physical QPU targeted by the Multi-Programmer.

        Attributes
        ----------
        num_qubits : int
            Total physical qubit count.
        coupling_map : list[tuple[int, int]]
            Undirected qubit-connectivity edges.
        readout_errors : list[float]
            Per-qubit readout error rates.
        gate_errors : list[float]
            Per-qubit two-qubit gate error rates.
        t2_times_us : list[float]
            Per-qubit T2 decoherence times (µs).
        backend_name : str
            Canonical backend identifier.
        )doc")
        .def(py::init<>())
        .def_readwrite("num_qubits",    &HardwareTopology::num_qubits)
        .def_readwrite("coupling_map",  &HardwareTopology::coupling_map)
        .def_readwrite("readout_errors",&HardwareTopology::readout_errors)
        .def_readwrite("gate_errors",   &HardwareTopology::gate_errors)
        .def_readwrite("t2_times_us",   &HardwareTopology::t2_times_us)
        .def_readwrite("backend_name",  &HardwareTopology::backend_name)
        .def("validate",               &HardwareTopology::validate,
             "Validate internal consistency; raises ValueError on failure.")
        .def("get_connected_subgraphs", &HardwareTopology::get_connected_subgraphs,
             py::arg("size"),
             R"doc(
             Return all connected subgraphs of exactly *size* qubits.

             Parameters
             ----------
             size : int
                 Desired subgraph size.

             Returns
             -------
             list[list[int]]
                 Deduplicated connected subgraphs, each given as sorted qubit indices.
             )doc")
        .def("__repr__", [](const HardwareTopology& h) {
            std::ostringstream oss;
            oss << "HardwareTopology(backend='" << h.backend_name
                << "', num_qubits=" << h.num_qubits
                << ", edges=" << h.coupling_map.size() << ")";
            return oss.str();
        });

    // -----------------------------------------------------------------------
    // QernelDescriptor
    // -----------------------------------------------------------------------
    py::class_<QernelDescriptor>(m, "QernelDescriptor",
        R"doc(
        Lightweight descriptor of a Qernel (quantum kernel).

        Attributes
        ----------
        id : str
            Unique Qernel identifier.
        num_qubits : int
            Number of logical qubits required.
        depth : float
            Estimated circuit depth.
        entanglement_ratio : float
            Fraction of two-qubit gates; in [0, 1].
        parallelism : float
            Average gate-layer parallelism; in [0, 1].
        physical_layout : list[int]
            Physical qubit indices assigned by the mapper (empty = not placed).
        )doc")
        .def(py::init<>())
        .def_readwrite("id",                  &QernelDescriptor::id)
        .def_readwrite("num_qubits",          &QernelDescriptor::num_qubits)
        .def_readwrite("depth",               &QernelDescriptor::depth)
        .def_readwrite("entanglement_ratio",  &QernelDescriptor::entanglement_ratio)
        .def_readwrite("parallelism",         &QernelDescriptor::parallelism)
        .def_readwrite("physical_layout",     &QernelDescriptor::physical_layout)
        .def("is_placed",  &QernelDescriptor::is_placed,
             "Return True iff the Qernel has a physical layout assigned.")
        .def("validate",   &QernelDescriptor::validate,
             "Validate field constraints; raises ValueError on failure.")
        .def("__repr__", [](const QernelDescriptor& q) {
            std::ostringstream oss;
            oss << "QernelDescriptor(id='" << q.id
                << "', num_qubits=" << q.num_qubits
                << ", placed=" << (q.is_placed() ? "True" : "False") << ")";
            return oss.str();
        });

    // -----------------------------------------------------------------------
    // CompatibilityScorer
    // -----------------------------------------------------------------------
    py::class_<CompatibilityScorer>(m, "CompatibilityScorer",
        R"doc(
        Computes pairwise Qernel compatibility scores.

        Formula (QOS §8.2.1)
        --------------------
        qc = alpha * u_eff + beta * ER_b + gamma * PA_b

        where u_eff = (|Q_a| + |Q_b|) / |Q_hw|, ER_b is Qernel b's
        entanglement ratio, and PA_b is Qernel b's parallelism.

        Weights are auto-normalised to sum to 1.
        )doc")
        .def(py::init<double, double, double>(),
             py::arg("alpha") = 0.4,
             py::arg("beta")  = 0.3,
             py::arg("gamma") = 0.3)
        .def("score",           &CompatibilityScorer::score,
             py::arg("a"), py::arg("b"), py::arg("hw"),
             "Compute compatibility score for placing b alongside a.")
        .def("layouts_overlap", &CompatibilityScorer::layouts_overlap,
             py::arg("a"), py::arg("b"),
             "Return True iff the physical layouts of a and b share a qubit.")
        .def("compute_u_eff",   &CompatibilityScorer::compute_u_eff,
             py::arg("a"), py::arg("b"), py::arg("hw"),
             "Compute effective QPU utilisation u_eff for the pair (a, b).")
        .def_property_readonly("alpha", &CompatibilityScorer::alpha)
        .def_property_readonly("beta",  &CompatibilityScorer::beta)
        .def_property_readonly("gamma", &CompatibilityScorer::gamma)
        .def("__repr__", [](const CompatibilityScorer& s) {
            std::ostringstream oss;
            oss << "CompatibilityScorer(alpha=" << s.alpha()
                << ", beta=" << s.beta()
                << ", gamma=" << s.gamma() << ")";
            return oss.str();
        });

    // -----------------------------------------------------------------------
    // MultiProgrammer
    // -----------------------------------------------------------------------
    py::class_<MultiProgrammer>(m, "MultiProgrammer",
        R"doc(
        Core QOS Multi-Programmer engine (§8.2).

        Bundles multiple Qernels into groups for simultaneous spatial
        multiplexing on a shared QPU by assigning disjoint qubit regions.

        Parameters
        ----------
        hw : HardwareTopology
            Target QPU descriptor.
        compat_threshold : float, optional
            Minimum compatibility score to allow co-scheduling (default 0.6).
        fidelity_epsilon : float, optional
            Maximum tolerated fidelity loss from bundling (default 0.05).
        )doc")
        .def(py::init<HardwareTopology, double, double>(),
             py::arg("hw"),
             py::arg("compat_threshold") = 0.6,
             py::arg("fidelity_epsilon") = 0.05)
        .def("bundle",
             &MultiProgrammer::bundle,
             py::arg("pending"),
             R"doc(
             Group pending Qernels into co-schedulable bundles.

             Parameters
             ----------
             pending : list[QernelDescriptor]
                 Qernels awaiting scheduling.

             Returns
             -------
             list[list[str]]
                 Each inner list is a bundle of Qernel IDs that can execute
                 simultaneously. Singleton inner lists represent Qernels that
                 could not be paired.
             )doc")
        .def("can_fit",
             &MultiProgrammer::can_fit,
             py::arg("bundle"), py::arg("hw"),
             R"doc(
             Check whether the combined qubit demand of *bundle* fits on *hw*.

             Parameters
             ----------
             bundle : list[QernelDescriptor]
             hw     : HardwareTopology

             Returns
             -------
             bool
             )doc")
        .def("find_disjoint_placements",
             &MultiProgrammer::find_disjoint_placements,
             py::arg("a"), py::arg("b"), py::arg("hw"),
             R"doc(
             Find two disjoint connected subgraphs for placing Qernels a and b.

             Uses BFS over the coupling map. Returns empty lists if no valid
             disjoint placement exists.

             Returns
             -------
             tuple[list[int], list[int]]
                 Physical qubit indices for a and b respectively.
             )doc")
        .def_property_readonly("hardware",         &MultiProgrammer::hardware)
        .def_property_readonly("compat_threshold", &MultiProgrammer::compat_threshold)
        .def_property_readonly("fidelity_epsilon", &MultiProgrammer::fidelity_epsilon)
        .def_property_readonly("scorer",           &MultiProgrammer::scorer)
        .def("__repr__", [](const MultiProgrammer& mp) {
            const auto& h = mp.hardware();
            std::ostringstream oss;
            oss << "MultiProgrammer(backend='" << h.backend_name
                << "', num_qubits=" << h.num_qubits
                << ", compat_threshold=" << mp.compat_threshold()
                << ", fidelity_epsilon=" << mp.fidelity_epsilon() << ")";
            return oss.str();
        });
}
