#include "common.h"
#include "llama.h"

#include <array>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr std::array<int32_t, 4> k_contexts = { 1024, 16384, 65536, 131072 };
constexpr std::array<const char *, 4> k_labels = { "1K", "16K", "64K", "128K" };

struct arguments {
    std::string model;
    std::string output;
    std::string contexts;
    std::string cache_mode;
    int32_t n_gpu_layers = 99;
    bool flash_attn = false;
};

bool next_value(int argc, char ** argv, int & index, std::string & value) {
    if (++index >= argc) return false;
    value = argv[index];
    return true;
}

bool parse_int(const std::string & text, int32_t & value) {
    char * end = nullptr;
    errno = 0;
    const long parsed = std::strtol(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0' || parsed < INT32_MIN || parsed > INT32_MAX) {
        return false;
    }
    value = (int32_t) parsed;
    return true;
}

bool parse_arguments(int argc, char ** argv, arguments & args) {
    for (int index = 1; index < argc; ++index) {
        const std::string key = argv[index];
        std::string value;
        if (key == "--model") {
            if (!next_value(argc, argv, index, args.model)) return false;
        } else if (key == "--output") {
            if (!next_value(argc, argv, index, args.output)) return false;
        } else if (key == "--contexts") {
            if (!next_value(argc, argv, index, args.contexts)) return false;
        } else if (key == "--n-gpu-layers") {
            if (!next_value(argc, argv, index, value) || !parse_int(value, args.n_gpu_layers)) return false;
        } else if (key == "--flash-attn") {
            if (!next_value(argc, argv, index, value) || value != "on") return false;
            args.flash_attn = true;
        } else if (key == "--cache-mode") {
            if (!next_value(argc, argv, index, args.cache_mode) ||
                (args.cache_mode != "standard_f16" && args.cache_mode != "int4_canvas256")) return false;
        } else {
            return false;
        }
    }
    return !args.model.empty() && !args.output.empty() && !args.cache_mode.empty() && args.flash_attn;
}

bool parse_contexts(const std::string & text) {
    std::stringstream stream(text);
    std::string value;
    size_t index = 0;
    while (std::getline(stream, value, ',')) {
        int32_t parsed = 0;
        if (index >= k_contexts.size() || !parse_int(value, parsed) || parsed != k_contexts[index]) {
            return false;
        }
        ++index;
    }
    return index == k_contexts.size();
}

void usage() {
    std::cerr << "usage: llama-dgkv-memory --model MODEL --output FILE --contexts 1024,16384,65536,131072 "
                 "--flash-attn on --cache-mode standard_f16|int4_canvas256 --n-gpu-layers 99\n";
}

} // namespace

int main(int argc, char ** argv) {
    arguments args;
    if (!parse_arguments(argc, argv, args) || !parse_contexts(args.contexts)) {
        usage();
        return 2;
    }
    common_init();
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = args.n_gpu_layers;
    llama_model * model = llama_model_load_from_file(args.model.c_str(), model_params);
    if (!model || !llama_model_is_diffusion(model)) {
        std::cerr << "failed to load a DiffusionGemma model\n";
        if (model) llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::array<llama_diffusion_pkv_info, 4> infos = {};
    bool ok = true;
    const bool int4 = args.cache_mode == "int4_canvas256";
    for (size_t index = 0; index < k_contexts.size(); ++index) {
        const auto mode = int4 ? LLAMA_DIFFUSION_PKV_INT4_CANVAS256 : LLAMA_DIFFUSION_PKV_STANDARD_F16;
        if (!llama_diffusion_pkv_reserve_mode(model, k_contexts[index], mode, 256)) {
            ok = false;
            break;
        }
        if (!llama_diffusion_pkv_get_info(model, &infos[index]) ||
            infos[index].storage_type != (int4 ? LLAMA_DIFFUSION_PKV_STORAGE_INT4_CANVAS256
                                               : LLAMA_DIFFUSION_PKV_STORAGE_F16) ||
            infos[index].capacity_tokens != k_contexts[index]) {
            ok = false;
            break;
        }
    }

    if (ok) {
        std::filesystem::create_directories(std::filesystem::path(args.output).parent_path());
        std::ofstream output(args.output, std::ios::trunc);
        if (!output) {
            ok = false;
        } else {
            output << "{\n"
                   << "  \"schema_version\": " << (int4 ? 2 : 1) << ",\n"
                   << "  \"cache_mode\": \"" << args.cache_mode << "\",\n"
                   << "  \"model_path\": \"" << args.model << "\",\n"
                   << "  \"weights_bytes\": " << llama_model_size(model) << ",\n"
                   << "  \"weights_source\": \"llama_model_size\",\n"
                   << "  \"contexts\": [\n";
            for (size_t index = 0; index < k_contexts.size(); ++index) {
                output << "    {\"label\": \"" << k_labels[index] << "\", \"context_tokens\": "
                       << k_contexts[index];
                if (int4) {
                    output << ", \"payload_int4_bytes\": " << infos[index].payload_bytes
                           << ", \"k_scales_bytes\": " << infos[index].k_scale_bytes
                           << ", \"v_scales_bytes\": " << infos[index].v_scale_bytes
                           << ", \"metadata_bytes\": " << infos[index].metadata_bytes
                           << ", \"kv_cache_bytes\": " << infos[index].tensor_bytes
                           << ", \"model_state_bytes\": " << (llama_model_size(model) + infos[index].tensor_bytes)
                           << ", \"kv_cache_source\": \"ggml_nbytes\", \"kv_cache_dtype\": \"INT4_CANVAS256\""
                           << ", \"group_size\": 256, \"group_capacity\": "
                           << ((k_contexts[index] + 255) / 256) << "}";
                } else {
                    output << ", \"kv_cache_bytes\": " << infos[index].tensor_bytes
                           << ", \"model_state_bytes\": " << (llama_model_size(model) + infos[index].tensor_bytes)
                           << ", \"kv_cache_source\": \"ggml_nbytes\", \"kv_cache_dtype\": \"F16\"}";
                }
                output << (index + 1 == k_contexts.size() ? "\n" : ",\n");
            }
            output << "  ]\n}\n";
            ok = output.good();
        }
    }

    llama_model_free(model);
    llama_backend_free();
    if (!ok) {
        std::cerr << "real tensor memory inspection failed\n";
        return 1;
    }
    std::cout << "DGKV memory report written to " << args.output << "\n";
    return 0;
}
