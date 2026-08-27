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
        } else {
            return false;
        }
    }
    return !args.model.empty() && !args.output.empty() && args.flash_attn;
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
                 "--flash-attn on --n-gpu-layers 99\n";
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

    std::array<uint64_t, 4> kv_bytes = {};
    bool ok = true;
    for (size_t index = 0; index < k_contexts.size(); ++index) {
        if (!llama_diffusion_pkv_reserve(model, k_contexts[index], true)) {
            ok = false;
            break;
        }
        llama_diffusion_pkv_info info {};
        if (!llama_diffusion_pkv_get_info(model, &info) ||
            info.storage_type != LLAMA_DIFFUSION_PKV_STORAGE_F16 ||
            info.capacity_tokens != k_contexts[index]) {
            ok = false;
            break;
        }
        kv_bytes[index] = info.tensor_bytes;
    }

    if (ok) {
        std::filesystem::create_directories(std::filesystem::path(args.output).parent_path());
        std::ofstream output(args.output, std::ios::trunc);
        if (!output) {
            ok = false;
        } else {
            output << "{\n"
                   << "  \"schema_version\": 1,\n"
                   << "  \"model_path\": \"" << args.model << "\",\n"
                   << "  \"weights_bytes\": " << llama_model_size(model) << ",\n"
                   << "  \"weights_source\": \"llama_model_size\",\n"
                   << "  \"contexts\": [\n";
            for (size_t index = 0; index < k_contexts.size(); ++index) {
                output << "    {\"label\": \"" << k_labels[index] << "\", \"context_tokens\": "
                       << k_contexts[index] << ", \"kv_cache_bytes\": " << kv_bytes[index]
                       << ", \"kv_cache_source\": \"ggml_nbytes\", \"kv_cache_dtype\": \"F16\"}";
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
