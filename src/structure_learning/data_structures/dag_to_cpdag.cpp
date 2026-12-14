#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <vector>
#include <array>
#include <utility>
#include <cstdint>
#include <stdexcept>
#include <iostream>
#include <algorithm>

namespace py = pybind11;

using Matrix = std::vector<uint8_t>;
using Edge = std::pair<int, int>;
using Triple = std::array<int, 3>;

constexpr uint8_t NOT_PROTECTED = 0;
constexpr uint8_t UNDECIDED = 1;
constexpr uint8_t PROTECTED = 2;

py::array_t<bool> to_cpdag(
    py::array_t<bool, py::array::c_style | py::array::forcecast> incidence,
    const std::vector<Edge>& edges,
    const std::vector<Triple>& vstructures,
    py::object blocklist_obj = py::none(),
    bool verbose = false
) {
    auto input = incidence.unchecked<2>();

    const int n = static_cast<int>(input.shape(0));

    if (input.shape(1) != n)
        throw std::runtime_error("incidence must be square");

    const size_t nn = static_cast<size_t>(n) * n;

    auto idx = [n](int i, int j) -> size_t {
        return static_cast<size_t>(i) * n + j;
    };

    auto check_node = [n](int i) {
        if (i < 0 || i >= n)
            throw std::runtime_error("Node index out of range");
    };

    Matrix original(nn, 0);
    Matrix working(nn, 0);
    Matrix blocked(nn, 0);
    Matrix vstruct(nn, 0);
    Matrix flags(nn, NOT_PROTECTED);

    std::vector<std::vector<int>> parents(n);

    // --------------------------------------------------
    // Original incidence and parent lists
    // --------------------------------------------------

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {

            original[idx(i,j)] = input(i,j);

            if (input(i,j))
                parents[j].push_back(i);
        }
    }

    // --------------------------------------------------
    // V-structures
    // --------------------------------------------------

    for (const auto& t : vstructures) {

        int i = t[0];
        int j = t[1];
        int k = t[2];

        check_node(i);
        check_node(j);
        check_node(k);

        vstruct[idx(i,j)] = 1;
        vstruct[idx(k,j)] = 1;

        flags[idx(i,j)] = PROTECTED;
        flags[idx(k,j)] = PROTECTED;
    }

    // --------------------------------------------------
    // Blocklist
    // --------------------------------------------------

    if (!blocklist_obj.is_none()) {

        auto blocklist = blocklist_obj.cast<
            py::array_t<bool,
                py::array::c_style |
                py::array::forcecast>
        >();

        auto b = blocklist.unchecked<2>();

        if (b.shape(0) != n || b.shape(1) != n)
            throw std::runtime_error("blocklist shape mismatch");

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {

                if (!b(i,j))
                    continue;

                // Original Python:
                // blocked_edges = {(r,c) if incidence[c,r]}
                if (original[idx(j,i)]) {

                    blocked[idx(i,j)] = 1;

                    flags[idx(j,i)] = PROTECTED;
                }
            }
        }
    }

    // --------------------------------------------------
    // Initialise working incidence
    // --------------------------------------------------

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {

            working[idx(i,j)] =
                original[idx(i,j)] ||
                original[idx(j,i)];
        }
    }

    // Orient v-structures.
    for (const auto& t : vstructures) {

        int i = t[0];
        int j = t[1];
        int k = t[2];

        working[idx(j,i)] = 0;
        working[idx(j,k)] = 0;
    }

    // Remove every direction prohibited by blocklist.
    if (!blocklist_obj.is_none()) {

        auto blocklist = blocklist_obj.cast<
            py::array_t<bool,
                py::array::c_style |
                py::array::forcecast>
        >();

        auto b = blocklist.unchecked<2>();

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {

                if (b(i,j))
                    working[idx(i,j)] = 0;
            }
        }
    }

    // --------------------------------------------------
    // Initialise undecided arcs
    // --------------------------------------------------

    std::vector<Edge> undecided;
    Matrix is_undecided(nn, 0);

    for (const auto& e : edges) {

        int i = e.first;
        int j = e.second;

        check_node(i);
        check_node(j);

        bool is_vstructure =
            vstruct[idx(i,j)] ||
            vstruct[idx(j,i)];

        bool is_blocked =
            blocked[idx(i,j)] ||
            blocked[idx(j,i)];

        if (is_vstructure || is_blocked)
            continue;

        if (!is_undecided[idx(i,j)]) {
            undecided.emplace_back(i,j);
            is_undecided[idx(i,j)] = 1;
        }

        if (!is_undecided[idx(j,i)]) {
            undecided.emplace_back(j,i);
            is_undecided[idx(j,i)] = 1;
        }

        flags[idx(i,j)] = UNDECIDED;
        flags[idx(j,i)] = UNDECIDED;
    }

    // --------------------------------------------------
    // Edge lookup
    // --------------------------------------------------

    auto has_edge = [&](int i, int j, bool undirected) {
        if (undirected)
            return bool(
                working[idx(i,j)] ||
                working[idx(j,i)]
            );

        return bool(working[idx(i,j)]);
    };

    if (verbose) {
        std::cout << "Initial undecided arcs: "
                  << undecided.size() << "\n";
        std::cout.flush();
    }

    // --------------------------------------------------
    // Main algorithm
    // --------------------------------------------------

    {
        py::gil_scoped_release release;

        while (!undecided.empty()) {

            bool all_not_protected = true;

            for (const auto& arc : undecided) {

                int i = arc.first;
                int j = arc.second;

                uint8_t flag = NOT_PROTECTED;

                // --------------------------------------
                // Configuration (a): causal chain
                // --------------------------------------

                for (int k : parents[i]) {

                    if (!has_edge(k,j,true)) {

                        if (flags[idx(k,i)] == PROTECTED) {

                            flag = PROTECTED;
                            break;

                        } else {

                            flag = UNDECIDED;
                        }
                    }
                }

                // --------------------------------------
                // Configuration (b): acyclicity
                // --------------------------------------

                if (flag != PROTECTED) {

                    for (int k : parents[j]) {

                        if (original[idx(i,k)]) {

                            if (
                                flags[idx(i,k)] == PROTECTED &&
                                flags[idx(k,j)] == PROTECTED
                            ) {

                                flag = PROTECTED;
                                break;

                            } else {

                                flag = UNDECIDED;
                            }
                        }
                    }
                }

                // --------------------------------------
                // Configuration (d)
                // --------------------------------------

                if (flag != PROTECTED) {

                    const auto& pj = parents[j];

                    for (size_t a = 0; a < pj.size(); ++a) {

                        if (flag == PROTECTED)
                            break;

                        int k1 = pj[a];

                        for (
                            size_t b = a + 1;
                            b < pj.size();
                            ++b
                        ) {

                            int k2 = pj[b];

                            if (
                                has_edge(i,k1,false) &&
                                has_edge(i,k2,false) &&
                                !has_edge(k1,k2,true)
                            ) {

                                if (
                                    flags[idx(k1,j)] == PROTECTED &&
                                    flags[idx(k2,j)] == PROTECTED
                                ) {

                                    flag = PROTECTED;
                                    break;

                                } else {

                                    flag = UNDECIDED;
                                }
                            }
                        }
                    }
                }

                flags[idx(i,j)] = flag;

                if (flag != NOT_PROTECTED)
                    all_not_protected = false;
            }

            if (all_not_protected)
                break;

            // ------------------------------------------
            // Orient protected arcs
            // ------------------------------------------

            Matrix removed(nn, 0);
            bool changed = false;

            for (const auto& arc : undecided) {

                int i = arc.first;
                int j = arc.second;

                if (removed[idx(i,j)])
                    continue;

                if (flags[idx(i,j)] == PROTECTED) {

                    removed[idx(i,j)] = 1;
                    removed[idx(j,i)] = 1;

                    working[idx(i,j)] = original[idx(i,j)];
                    working[idx(j,i)] = original[idx(j,i)];

                    changed = true;

                    if (verbose) {
                        std::cout
                            << "Orienting ("
                            << i << "," << j
                            << ")\n";
                    }
                }
            }

            if (!changed)
                break;

            std::vector<Edge> remaining;
            remaining.reserve(undecided.size());

            for (const auto& arc : undecided) {

                if (!removed[idx(arc.first,arc.second)])
                    remaining.push_back(arc);
            }

            undecided.swap(remaining);
        }
    }

    // --------------------------------------------------
    // Return NumPy incidence matrix
    // --------------------------------------------------

    py::array_t<bool> result({n,n});
    auto output = result.mutable_unchecked<2>();

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {

            output(i,j) = working[idx(i,j)];
        }
    }

    return result;
}

PYBIND11_MODULE(dag_to_cpdag, m) {

    m.doc() = "C++ DAG to CPDAG conversion";

    m.def(
        "to_cpdag",
        &to_cpdag,
        py::arg("incidence"),
        py::arg("edges"),
        py::arg("vstructures"),
        py::arg("blocklist") = py::none(),
        py::arg("verbose") = false
    );
}
