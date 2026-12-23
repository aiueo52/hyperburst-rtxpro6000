#include "scheduler.hpp"

#include <cstring>
#include <filesystem>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
#ifdef HBM5_DIAGNOSTICS
namespace hbm5::native { void register_diagnostics(py::module_&); }
#endif

namespace hbm5::native {
namespace {
HistoryPolicy parse_history(const std::string& name) {
    if (name=="off") return HistoryPolicy::Off;
    if (name=="vote4") return HistoryPolicy::Vote4;
    if (name=="switch8") return HistoryPolicy::Switch8;
    throw std::invalid_argument("history_policy must be off, vote4 or switch8");
}
const char* history_name(const Delta& d) {
    if (d.history_policy==HistoryPolicy::Switch8) return "switch8";
    if (d.history_policy==HistoryPolicy::Vote4) return "vote4";
    return "off";
}
} // namespace
} // namespace hbm5::native

PYBIND11_MODULE(libhyperburst_mistral5_sm120, m) {
    using namespace hbm5::native;
    using Release = py::call_guard<py::gil_scoped_release>;
    m.doc() = "hyperburst (Mistral 5 Nano) SM120a native continuous batching engine";
    py::register_exception<Cancelled>(m, "Cancelled", PyExc_RuntimeError);
    py::register_exception<Overloaded>(m, "Overloaded", PyExc_RuntimeError);
    py::class_<Delta>(m, "Delta")
        .def_readonly("tokens", &Delta::tokens)
        .def_readonly("finished", &Delta::finished)
        .def_readonly("rounds", &Delta::rounds)
        .def_readonly("verification", &Delta::verification)
        .def_readonly("proposed", &Delta::proposed)
        .def_readonly("accepted", &Delta::accepted)
        .def_readonly("tree_hits", &Delta::tree_hits)
        .def_readonly("tree8_rounds", &Delta::tree8_rounds)
        .def_readonly("tree16_rounds", &Delta::tree16_rounds)
        .def_readonly("linear6_rounds", &Delta::linear6_rounds)
        .def_readonly("draft_stops", &Delta::draft_stops)
        .def_readonly("ngram_hits", &Delta::ngram_hits)
        .def_readonly("ngram_proposals", &Delta::ngram_proposals)
        .def_property_readonly("history_policy", &history_name)
        .def_property_readonly("history_counts", [](const Delta& d) { return d.history.values(); });
    py::class_<Ticket, std::shared_ptr<Ticket>>(m, "Ticket")
        .def("next", &Ticket::next, py::arg("timeout_ms") = -1, py::kw_only(),
             py::arg("disconnect_fd") = -1, Release())
        .def("collect", &Ticket::collect, py::kw_only(), py::arg("disconnect_fd") = -1, Release())
        .def("cancel", &Ticket::cancel, Release());
    py::class_<Scheduler>(m, "Engine", py::release_gil_before_calling_cpp_dtor())
        .def(py::init([](int capacity, int page_count, int prefix_snapshots,
                         int prefill_chunk, int rounds, int tree_width, bool trace_verification,
                         const std::string& precision, const std::string& spec_mode,
                         const std::string& draft_shortlist, const std::string& history_policy,
                         const std::string& drafter_overlay, std::string drafter_topology,
                         const std::string& drafter_path, const std::string& drafter_mode,
                         const std::string& verifier, std::optional<float> draft_min_gap, float draft_gamma, bool draft_fp4,
                         int root, std::optional<int> spec_k_opt, std::optional<float> mass_opt, std::optional<float> tau_opt, int steps, int tail,
                         const std::string& overlay, const std::string& reuse,
                         std::optional<int> early_opt,int early_spec,std::optional<float> beta_opt,std::optional<int> planes_opt,int min_depth,std::optional<int> l2_mib_opt,std::optional<float> think_gap) {
            if (drafter_overlay.find('\0')!=std::string::npos ||
                drafter_path.find('\0')!=std::string::npos ||
                overlay.find('\0')!=std::string::npos)
                throw std::invalid_argument("overlay path must not contain NUL bytes");
            if (!verifier.empty() && !spec_mode.empty() && spec_mode!="linear3" && verifier!=spec_mode)
                throw std::invalid_argument("conflicting verifier and spec_mode");
            std::string spec=verifier.empty()?spec_mode:verifier;
            auto select=[](const std::string& s) {
                return s=="stock"?0:s=="d6"?1:s=="litetree"?2:s=="d8"?3:s=="litetree_v2"?4:-1;
            };
            const bool legacy=select(drafter_overlay)>=0;
            if (!legacy && (!drafter_path.empty() || drafter_overlay.empty()))
                throw std::invalid_argument("expected one overlay directory");
            std::string path=legacy?drafter_path:drafter_overlay;
            std::string choice=drafter_mode;
            if (legacy && drafter_overlay!="stock") {
                if (choice!="auto" && choice!=drafter_overlay)
                    throw std::invalid_argument("conflicting drafter modes");
                choice=drafter_overlay;
            }
            py::gil_scoped_release release;
            if (choice=="auto") choice=path.empty()?"stock":
                std::filesystem::exists(std::filesystem::path(path)/"m5_d8_step_adapters.safetensors")?"d8":"d6";
            int mode=select(choice);
            if (mode<0) throw std::invalid_argument("unsupported G4 drafter mode");
            if (mode>=3 && path.empty()) throw std::invalid_argument("v2 drafter requires an overlay directory");
            if (mode && path.empty()) path=Options::resolve_default_drafter_path();
            if (!mode && !path.empty()) throw std::invalid_argument("stock mode requires no overlay");
            // Omitted verifier opts into the measured desktop configuration.
            // Explicit linear3, full-depth tree8 and release DP remain selectable.
            const int spec_k=spec_k_opt.value_or(precision=="hyper"?5:4);
            const float mass=mass_opt.value_or(precision=="hyper"?0.9f:0.86f);
            const float tau=tau_opt.value_or(precision=="hyper"?0.07f:0.1f);
            const int early=early_opt.value_or(precision=="hyper"?4:0);
            const float beta=beta_opt.value_or(precision=="hyper"?0.5f:1.f);
            const int planes=planes_opt.value_or(precision=="hyper"?32:1);
            const int l2_mib=l2_mib_opt.value_or(precision=="hyper"?64:80);
            const bool automatic=spec.empty() && mode==3;
            if (spec.empty()) spec=automatic?"tree8":"linear3";
            if (drafter_topology=="auto")
                drafter_topology=precision=="hyper" && mode==3 &&
                    (spec=="tree8" || spec=="tree16") ? "span_hybrid":"chain";
            if (spec=="linear8") {
                if (mode!=3 || drafter_topology!="chain")
                    throw std::invalid_argument("linear8 requires D8 and chain topology");
                spec="tree8";  // root plus seven model proposals, one tile
            }
            const bool span=drafter_topology=="span_hybrid";
            if (span && draft_min_gap.value_or(spec=="tree8" ? 1.f:0.f)>0) {
                if (!min_depth) min_depth=5;
                if (!draft_min_gap) draft_min_gap=1.f;
            }
            const bool hybrid=span || drafter_topology=="dp_hybrid";
            const float fallback=hybrid ? 0.f : automatic && drafter_topology=="chain" ? 4.f :
                                 (spec=="tree16" && mode ? 0.5f:0.f);
            float gap=draft_min_gap.value_or(fallback);
            if (!hybrid && drafter_topology!="dp" && drafter_topology!="chain")
                throw std::invalid_argument("drafter_topology must be chain, dp, dp_hybrid or span_hybrid");
            return std::make_unique<Scheduler>(
                Options{capacity, page_count, prefix_snapshots, prefill_chunk, rounds, tree_width,
                        trace_verification,precision,spec,draft_shortlist,parse_history(history_policy),
                        mode,hybrid || drafter_topology=="dp",path,gap,draft_gamma,draft_fp4,
                        hybrid,root,spec_k,mass,tau,steps,tail,overlay,reuse,early,early_spec,beta,planes,min_depth,l2_mib,span,think_gap.value_or(steps==2?1.25f:1.5f)});
        }), py::arg("capacity") = 8, py::arg("page_count") = 16384, py::arg("prefix_snapshots") = 64,
            py::arg("prefill_chunk") = 256, py::arg("rounds") = 4, py::arg("tree_width") = 1,
            py::kw_only(), py::arg("trace_verification") = false,
            py::arg("precision") = "normal", py::arg("spec_mode") = "",
            py::arg("draft_shortlist") = "model", py::arg("history_policy") = "off",
            py::arg("drafter_overlay") = "stock", py::arg("drafter_topology") = "auto",
            py::arg("drafter_path") = "", py::arg("drafter_mode") = "auto",
            py::arg("verifier") = "", py::arg("draft_min_gap") = py::none(),
            py::arg("draft_gamma") = 1.f, py::arg("draft_fp4") = false,
            py::arg("submoe_k_root")=6, py::arg("submoe_k_spec")=py::none(),
            py::arg("submoe_mass")=py::none(), py::arg("submoe_tau_cold")=py::none(),
            py::arg("loop_steps")=1, py::arg("loop_tail")=8,
            py::arg("loop_overlay")="", py::arg("loop_reuse_experts")="auto",
            py::arg("submoe_early_layers")=py::none(),py::arg("submoe_early_spec")=8,
            py::arg("submoe_beta")=py::none(),py::arg("gdp_fp8_layers")=py::none(),py::arg("draft_min_depth")=0,
            py::arg("hyper_l2_mib")=py::none(),py::arg("draft_think_gap")=py::none())
        .def("submit", [](Scheduler& self, std::vector<int32_t> prompt, int max_new_tokens,
                          int eos_token, uint64_t seed, float temperature, float top_p, float min_p,
                          std::vector<int32_t> positions, const py::bytes& image, int top_k) {
            // Keep a strong reference to immutable Python bytes until the native copy completes.
            char* bytes = nullptr;
            Py_ssize_t size = 0;
            if (PyBytes_AsStringAndSize(image.ptr(), &bytes, &size) < 0) throw py::error_already_set();
            py::gil_scoped_release release;
            if (size_t(size) != positions.size() * 3072 * sizeof(uint16_t))
                throw std::invalid_argument("expected row-major BF16 image bytes");
            Request request{std::move(prompt), std::move(positions), {},
                            max_new_tokens, eos_token, seed, temperature, top_p, min_p, top_k};
            if (size) {
                request.image_bf16.resize(size_t(size) / sizeof(uint16_t));
                std::memcpy(request.image_bf16.data(), bytes, size_t(size));
            }
            return self.submit(std::move(request));
        }, py::arg("prompt"), py::kw_only(), py::arg("max_new_tokens") = 256,
           py::arg("eos_token") = 2, py::arg("seed") = 0,
           py::arg("temperature") = 1.f, py::arg("top_p") = 1.f, py::arg("min_p") = 0.005f,
           py::arg("image_positions") = std::vector<int32_t>{}, py::arg("image_bf16") = py::bytes(""),
           py::arg("top_k") = 0)
        .def_property_readonly("max_context_tokens", &Scheduler::max_context_tokens)
        .def("stats", &Scheduler::stats, Release())
        .def("close", &Scheduler::close, Release());
#ifdef HBM5_DIAGNOSTICS
    hbm5::native::register_diagnostics(m);
#endif
}
