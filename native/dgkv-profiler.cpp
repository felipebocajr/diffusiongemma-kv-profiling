#include "chat.h"
#include "common.h"
#include "diffusion.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int32_t k_canvas_length = 256;
constexpr int32_t k_canvas_count  = 4;
constexpr std::array<int32_t, 2> k_layers = { 14, 29 };

struct arguments {
    std::string model;
    std::string prompt_file;
    std::string output_dir;
    std::string result_file;
    std::string run_id = "profile";
    std::string run_kind = "profile";
    std::string cache_mode = "standard_f16";
    int32_t     seed = 42;
    int32_t     canvas_count = k_canvas_count;
    int32_t     canvas_length = k_canvas_length;
    int32_t     max_denoising_steps = 48;
    int32_t     n_gpu_layers = 99;
    bool        flash_attn = false;
    bool        kv_cache = false;
    bool        attention_probe = false;
};

bool require_value(int argc, char ** argv, int & index, std::string & out) {
    if (++index >= argc) {
        return false;
    }
    out = argv[index];
    return true;
}

bool parse_int(const std::string & value, int32_t & out) {
    char * end = nullptr;
    errno = 0;
    const long parsed = std::strtol(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0' || parsed < INT32_MIN || parsed > INT32_MAX) {
        return false;
    }
    out = (int32_t) parsed;
    return true;
}

bool parse_arguments(int argc, char ** argv, arguments & args) {
    for (int index = 1; index < argc; ++index) {
        const std::string key = argv[index];
        std::string value;
        if (key == "--model") {
            if (!require_value(argc, argv, index, args.model)) return false;
        } else if (key == "--prompt-file") {
            if (!require_value(argc, argv, index, args.prompt_file)) return false;
        } else if (key == "--output-dir") {
            if (!require_value(argc, argv, index, args.output_dir)) return false;
        } else if (key == "--result-file") {
            if (!require_value(argc, argv, index, args.result_file)) return false;
        } else if (key == "--run-id") {
            if (!require_value(argc, argv, index, args.run_id)) return false;
        } else if (key == "--run-kind") {
            if (!require_value(argc, argv, index, args.run_kind) ||
                (args.run_kind != "profile" && args.run_kind != "warmup" && args.run_kind != "measurement")) return false;
        } else if (key == "--cache-mode") {
            if (!require_value(argc, argv, index, args.cache_mode) ||
                (args.cache_mode != "standard_f16" && args.cache_mode != "int4_canvas256")) return false;
        } else if (key == "--seed") {
            if (!require_value(argc, argv, index, value) || !parse_int(value, args.seed)) return false;
        } else if (key == "--canvas-count") {
            if (!require_value(argc, argv, index, value) || !parse_int(value, args.canvas_count)) return false;
        } else if (key == "--canvas-length") {
            if (!require_value(argc, argv, index, value) || !parse_int(value, args.canvas_length)) return false;
        } else if (key == "--max-denoising-steps") {
            if (!require_value(argc, argv, index, value) || !parse_int(value, args.max_denoising_steps)) return false;
        } else if (key == "--n-gpu-layers") {
            if (!require_value(argc, argv, index, value) || !parse_int(value, args.n_gpu_layers)) return false;
        } else if (key == "--flash-attn") {
            if (!require_value(argc, argv, index, value) || value != "on") return false;
            args.flash_attn = true;
        } else if (key == "--kv-cache") {
            if (!require_value(argc, argv, index, value) || value != "on") return false;
            args.kv_cache = true;
        } else if (key == "--attention-probe") {
            if (!require_value(argc, argv, index, value) || value != "on") return false;
            args.attention_probe = true;
        } else {
            return false;
        }
    }
    return !args.model.empty() && !args.prompt_file.empty() && !args.output_dir.empty() && args.flash_attn &&
           args.kv_cache && args.canvas_count == k_canvas_count && args.canvas_length == k_canvas_length &&
           args.max_denoising_steps == 48 && args.seed == 42;
}

void usage() {
    std::cerr << "usage: llama-dgkv-profiler --model MODEL --prompt-file FILE --output-dir DIR --seed 42 "
                 "--canvas-count 4 --canvas-length 256 --flash-attn on --kv-cache on "
                 "--max-denoising-steps 48 --n-gpu-layers 99 "
                 "[--cache-mode standard_f16|int4_canvas256 --result-file FILE --run-id ID "
                 "--run-kind warmup|measurement]\n";
}

std::string read_text(const std::string & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return {};
    }
    return { std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>() };
}

std::string json_escape(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const char ch : value) {
        if (ch == '\\' || ch == '"') {
            out.push_back('\\');
            out.push_back(ch);
        } else if (ch == '\n') {
            out += "\\n";
        } else if (ch == '\r') {
            out += "\\r";
        } else if (ch == '\t') {
            out += "\\t";
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

bool ensure_fresh_raw_root(const std::filesystem::path & raw_root) {
    if (!std::filesystem::exists(raw_root)) {
        return std::filesystem::create_directories(raw_root);
    }
    if (!std::filesystem::is_directory(raw_root)) {
        return false;
    }
    for (const auto & entry : std::filesystem::directory_iterator(raw_root)) {
        // The Python launcher writes the immutable prompt here before starting the native process.
        if (entry.path().filename() != "fixed_prompt.txt") {
            return false;
        }
    }
    return true;
}

bool write_npy_f32(const std::filesystem::path & path, const float * data, int32_t rows, int32_t columns) {
    if (!data || rows <= 0 || columns <= 0) {
        return false;
    }
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                         std::to_string(columns) + "), }\n";
    while ((10 + header.size()) % 16 != 0) {
        header.insert(header.size() - 1, 1, ' ');
    }
    if (header.size() > UINT16_MAX) {
        return false;
    }
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    const unsigned char magic[] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0 };
    const uint16_t length = (uint16_t) header.size();
    const unsigned char length_bytes[] = { (unsigned char) (length & 0xff), (unsigned char) (length >> 8) };
    output.write(reinterpret_cast<const char *>(magic), sizeof(magic));
    output.write(reinterpret_cast<const char *>(length_bytes), sizeof(length_bytes));
    output.write(header.data(), (std::streamsize) header.size());
    output.write(reinterpret_cast<const char *>(data), (std::streamsize) rows * columns * sizeof(float));
    return output.good();
}

struct attention_capture {
    std::filesystem::path output_dir;
    std::set<std::string> captured;
};

bool attention_probe_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto * capture = static_cast<attention_capture *>(user_data);
    const std::string name = tensor ? tensor->name : "";
    if (name.rfind("dgkv_", 0) != 0 || capture->captured.find(name) != capture->captured.end()) return false;
    if (ask) return true;
    if (tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
        (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16)) return true;
    const size_t elements = ggml_nelements(tensor);
    std::vector<float> values(elements);
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, values.data(), 0, elements * sizeof(float));
    } else {
        std::vector<ggml_fp16_t> fp16(elements);
        ggml_backend_tensor_get(tensor, fp16.data(), 0, elements * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(fp16.data(), values.data(), (int64_t) elements);
    }
    std::filesystem::create_directories(capture->output_dir);
    if (!write_npy_f32(capture->output_dir / (name + ".npy"), values.data(),
                       (int32_t) tensor->ne[1], (int32_t) tensor->ne[0])) return false;
    capture->captured.insert(name);
    return true;
}

size_t trim_canvas(const llama_vocab * vocab, const llama_token * canvas, size_t n) {
    size_t cut = n;
    for (size_t i = 0; i < n; ++i) {
        if (llama_vocab_is_eog(vocab, canvas[i])) {
            cut = i;
            break;
        }
    }
    for (size_t i = 0; i + 1 < cut; ++i) {
        bool loop = false;
        for (size_t stride = 1; stride <= 2 && !loop; ++stride) {
            size_t repeats = 0;
            for (size_t j = i; j + stride < cut && canvas[j] == canvas[j + stride]; j += stride) {
                ++repeats;
            }
            loop = repeats >= 6;
        }
        if (loop) {
            cut = i;
            break;
        }
    }
    return cut;
}

bool append_quant_error_rows(std::ofstream & output, std::ofstream * scale_output,
                             llama_model * model, int32_t group_id, int32_t start, int32_t length) {
    for (int32_t layer = 0; layer < llama_model_n_layer(model); ++layer) {
        llama_diffusion_pkv_tensor_info info {};
        if (!llama_diffusion_pkv_get_tensor_info(model, layer, &info)) return false;
        for (int32_t head = 0; head < info.n_kv_heads; ++head) {
            for (const auto kind : { LLAMA_DIFFUSION_PKV_KEY, LLAMA_DIFFUSION_PKV_VALUE }) {
                std::vector<float> reference((size_t) length * info.n_channels);
                std::vector<float> observed(reference.size());
                if (!llama_diffusion_pkv_copy_head_reference_f32(
                        model, layer, kind, head, start, length, reference.data(), reference.size()) ||
                    !llama_diffusion_pkv_copy_head_f32(
                        model, layer, kind, head, start, length, observed.data(), observed.size())) return false;
                double sum_abs = 0.0;
                double sum_sq = 0.0;
                double max_abs = 0.0;
                for (size_t i = 0; i < reference.size(); ++i) {
                    const double error = (double) observed[i] - reference[i];
                    const double absolute = std::fabs(error);
                    sum_abs += absolute;
                    sum_sq += error * error;
                    max_abs = std::max(max_abs, absolute);
                }
                output << group_id << ',' << start << ',' << length << ',' << layer << ',' << head << ','
                       << (kind == LLAMA_DIFFUSION_PKV_KEY ? "K" : "V") << ','
                       << (sum_sq / reference.size()) << ',' << (sum_abs / reference.size()) << ','
                       << max_abs << '\n';
                if (scale_output) {
                    std::vector<float> scales((size_t) info.n_channels);
                    if (!llama_diffusion_pkv_copy_group_scales_f32(
                            model, layer, kind, group_id, head, scales.data(), scales.size())) return false;
                    for (int32_t channel = 0; channel < info.n_channels; ++channel) {
                        *scale_output << group_id << ',' << start << ',' << length << ',' << layer << ','
                                      << head << ','
                                      << (kind == LLAMA_DIFFUSION_PKV_KEY ? "K" : "V") << ','
                                      << channel << ',' << scales[(size_t) channel] << '\n';
                    }
                }
            }
        }
    }
    return output.good() && (!scale_output || scale_output->good());
}

bool causal_append(llama_context * ctx, llama_model * model, const std::vector<llama_token> & tokens,
                   int32_t start_token, int32_t capacity, int64_t & quantization_us,
                   std::ofstream * quant_error, std::ofstream * scale_output, int32_t & group_id) {
    if (tokens.empty() || start_token < 0) {
        return false;
    }
    llama_set_causal_attn(ctx, false);
    llama_diffusion_set_sc(model, nullptr, 0.0f, 1.0f, false);
    const int32_t ubatch = std::max(1, (int32_t) llama_n_ubatch(ctx));
    llama_batch batch = llama_batch_init(std::min<int32_t>(ubatch, (int32_t) tokens.size()), 0, 1);
    bool ok = true;
    for (int32_t offset = 0; offset < (int32_t) tokens.size() && ok; offset += ubatch) {
        const int32_t count = std::min<int32_t>(ubatch, (int32_t) tokens.size() - offset);
        llama_diffusion_set_phase(model, /* PKV_PREFILL */ 1, capacity, start_token + offset);
        batch.n_tokens = count;
        for (int32_t i = 0; i < count; ++i) {
            batch.token[i]     = tokens[offset + i];
            batch.pos[i]       = start_token + offset + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 0;
        }
        if (llama_decode(ctx, batch) != 0) {
            ok = false;
            break;
        }
        llama_synchronize(ctx);
        if (!llama_diffusion_pkv_commit(model, start_token + offset + count)) {
            ok = false;
        }
        if (ok) {
            quantization_us += llama_diffusion_pkv_last_commit_us(model);
            if (quant_error && !append_quant_error_rows(
                    *quant_error, scale_output, model, group_id, start_token + offset, count)) ok = false;
            ++group_id;
        }
    }
    llama_batch_free(batch);
    return ok;
}

bool write_metadata(const std::filesystem::path & path, const std::string & segment, int32_t segment_order,
                    int32_t canvas_id, int32_t start, int32_t end, int32_t seed, const std::string & model_path,
                    const std::string & cache_mode) {
    std::ofstream output(path, std::ios::trunc);
    if (!output) {
        return false;
    }
    output << "{\n"
           << "  \"batch_index\": 0,\n"
           << "  \"cache_storage_dtype\": \""
           << (cache_mode == "int4_canvas256" ? "INT4_CANVAS256" : "F16") << "\",\n"
           << "  \"cache_valid_after\": " << end << ",\n"
           << "  \"canvas_ids\": [";
    if (canvas_id > 0) {
        output << canvas_id;
    }
    output << "],\n"
           << "  \"entropy_bound_sampler\": {\"confidence_threshold\": 0.005, \"entropy_bound\": 0.1, "
              "\"gpu_sample_reduce\": false, \"gpu_sampling\": false, \"max_denoising_steps\": 48, "
              "\"seed\": " << seed << ", \"stability_threshold\": 1, \"t_max\": 0.8, \"t_min\": 0.4},\n"
           << "  \"event\": \"" << (canvas_id == 0 ? "causal_prefill_commit" : "causal_canvas_commit") << "\",\n"
           << "  \"kv_head_index\": 0,\n"
           << "  \"model_path\": \"" << json_escape(model_path) << "\",\n"
           << "  \"phase\": \"causal_prefill_append\",\n"
           << "  \"segment\": \"" << segment << "\",\n"
           << "  \"segment_order\": " << segment_order << ",\n"
           << "  \"start_token\": " << start << ",\n"
           << "  \"end_token_exclusive\": " << end << ",\n"
           << "  \"token_position_ids\": [";
    for (int32_t position = start; position < end; ++position) {
        if (position != start) output << ", ";
        output << position;
    }
    output << "]\n}\n";
    return output.good();
}

bool capture_segment(llama_model * model, const std::filesystem::path & root, const std::string & segment,
                     int32_t order, int32_t canvas_id, int32_t start, int32_t end, int32_t seed,
                     const std::string & model_path, const std::string & cache_mode) {
    llama_diffusion_pkv_info store {};
    const int32_t expected_storage = cache_mode == "int4_canvas256"
        ? LLAMA_DIFFUSION_PKV_STORAGE_INT4_CANVAS256 : LLAMA_DIFFUSION_PKV_STORAGE_F16;
    if (!llama_diffusion_pkv_get_info(model, &store) || store.storage_type != expected_storage ||
        store.valid_tokens != end) {
        return false;
    }
    const int32_t count = end - start;
    const auto directory = root / segment;
    std::filesystem::create_directories(directory);
    for (const int32_t layer : k_layers) {
        llama_diffusion_pkv_tensor_info tensor {};
        const int32_t expected_channels = layer == 14 ? 256 : 512;
        const int32_t expected_heads = layer == 14 ? 8 : 2;
        if (!llama_diffusion_pkv_get_tensor_info(model, layer, &tensor) ||
            tensor.storage_type != expected_storage || tensor.n_channels != expected_channels ||
            tensor.n_kv_heads != expected_heads) {
            return false;
        }
        for (const auto kind : { LLAMA_DIFFUSION_PKV_KEY, LLAMA_DIFFUSION_PKV_VALUE }) {
            std::vector<float> values((size_t) count * tensor.n_channels);
            if (!llama_diffusion_pkv_copy_head_f32(model, layer, kind, 0, start, count, values.data(), values.size())) {
                return false;
            }
            const char * suffix = kind == LLAMA_DIFFUSION_PKV_KEY ? "key" : "value";
            const auto filename = directory / ("layer_" + std::to_string(layer) + "_" + suffix + ".npy");
            if (!write_npy_f32(filename, values.data(), count, tensor.n_channels)) {
                return false;
            }
        }
    }
    return write_metadata(directory / "metadata.json", segment, order, canvas_id, start, end, seed,
                          model_path, cache_mode);
}

double seconds_since(const std::chrono::steady_clock::time_point & start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

bool write_run_summary(const arguments & args, const llama_model * model,
                       const std::vector<llama_token> & generated,
                       const std::string & text, double prefill_seconds, double generation_seconds,
                       int64_t quantization_us) {
    if (args.result_file.empty()) return true;
    std::filesystem::create_directories(std::filesystem::path(args.result_file).parent_path());
    std::ofstream output(args.result_file, std::ios::trunc);
    if (!output) return false;
    llama_diffusion_pkv_info cache_info {};
    if (!llama_diffusion_pkv_get_info(model, &cache_info)) return false;
    output << "{\n"
           << "  \"schema_version\": 1,\n"
           << "  \"run_id\": \"" << json_escape(args.run_id) << "\",\n"
           << "  \"run_kind\": \"" << args.run_kind << "\",\n"
           << "  \"cache_mode\": \"" << args.cache_mode << "\",\n"
           << "  \"group_size\": 256,\n"
           << "  \"attention_probe\": " << (args.attention_probe ? "true" : "false") << ",\n"
           << "  \"committed_tokens\": " << cache_info.valid_tokens << ",\n"
           << "  \"committed_groups\": " << cache_info.group_count << ",\n"
           << "  \"cache_geometry\": [\n";
    for (int32_t layer = 0; layer < llama_model_n_layer(model); ++layer) {
        llama_diffusion_pkv_tensor_info tensor {};
        if (!llama_diffusion_pkv_get_tensor_info(model, layer, &tensor)) return false;
        output << "    {\"layer_index\": " << layer
               << ", \"kv_heads\": " << tensor.n_kv_heads
               << ", \"channels\": " << tensor.n_channels << "}"
               << (layer + 1 == llama_model_n_layer(model) ? "\n" : ",\n");
    }
    output << "  ],\n"
           << "  \"generated_tokens\": " << generated.size() << ",\n"
           << "  \"generated_token_ids\": [";
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i) output << ", ";
        output << generated[i];
    }
    output << "],\n"
           << "  \"generated_text\": \"" << json_escape(text) << "\",\n"
           << "  \"timings_seconds\": {\n"
           << "    \"prefill\": " << prefill_seconds << ",\n"
           << "    \"refinement_and_commits\": " << generation_seconds << ",\n"
           << "    \"quantization\": " << ((double) quantization_us / 1e6) << ",\n"
           << "    \"total\": " << (prefill_seconds + generation_seconds) << "\n"
           << "  }\n"
           << "}\n";
    return output.good();
}

std::string format_prompt(const llama_model * model, const std::string & prompt) {
    auto templates = common_chat_templates_init(model, "");
    if (!templates) {
        return {};
    }
    common_chat_msg message;
    message.role = "user";
    message.content = prompt;
    common_chat_templates_inputs inputs;
    inputs.messages = { message };
    inputs.add_generation_prompt = true;
    return common_chat_templates_apply(templates.get(), inputs).prompt;
}

} // namespace

int main(int argc, char ** argv) {
    arguments args;
    if (!parse_arguments(argc, argv, args)) {
        usage();
        return 2;
    }
    const std::string prompt = read_text(args.prompt_file);
    if (prompt.empty()) {
        std::cerr << "failed to read a non-empty prompt file\n";
        return 2;
    }
    const std::filesystem::path raw_root(args.output_dir);
    if (!ensure_fresh_raw_root(raw_root)) {
        std::cerr << "output directory must be empty except for fixed_prompt.txt: " << raw_root << "\n";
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

    char canvas_text[32] = {};
    const bool canvas_ok = llama_model_meta_val_str(model, "diffusion.canvas_length", canvas_text, sizeof(canvas_text)) >= 0 &&
                           std::strtol(canvas_text, nullptr, 10) == k_canvas_length;
    const std::string formatted = format_prompt(model, prompt);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> prefix = formatted.empty() ? std::vector<llama_token>() :
        common_tokenize(vocab, formatted, /* add_special */ true, /* parse_special */ true);
    const int32_t capacity = (int32_t) prefix.size() + k_canvas_count * k_canvas_length;
    if (!canvas_ok || prefix.empty() || capacity <= k_canvas_length) {
        std::cerr << "invalid canvas metadata or formatted prompt\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Reserve self-conditioning before context creation. The profiler itself later disables it for causal append.
    llama_diffusion_set_sc(model, nullptr, 0.0f, 1.0f, true);
    llama_diffusion_set_attention_probe(model, args.attention_probe);
    attention_capture probe_capture { raw_root.parent_path() / "attention", {} };
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = capacity;
    context_params.n_batch = k_canvas_length;
    context_params.n_ubatch = k_canvas_length;
    context_params.n_outputs_max = k_canvas_length;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (args.attention_probe) {
        context_params.cb_eval = attention_probe_callback;
        context_params.cb_eval_user_data = &probe_capture;
    }
    llama_context * context = llama_init_from_model(model, context_params);
    if (!context) {
        std::cerr << "failed to create a Flash Attention context\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const auto cache_mode = args.cache_mode == "int4_canvas256"
        ? LLAMA_DIFFUSION_PKV_INT4_CANVAS256 : LLAMA_DIFFUSION_PKV_STANDARD_F16;
    llama_diffusion_pkv_set_correctness_capture(
        model, cache_mode == LLAMA_DIFFUSION_PKV_INT4_CANVAS256 && args.run_kind == "warmup");
    bool ok = llama_diffusion_pkv_reserve_mode(model, capacity, cache_mode, 256) &&
              llama_diffusion_pkv_reset(model);
    int64_t quantization_us = 0;
    int32_t group_id = 0;
    std::ofstream quant_error;
    std::ofstream scale_stats;
    if (ok && cache_mode == LLAMA_DIFFUSION_PKV_INT4_CANVAS256 && args.run_kind == "warmup") {
        const auto error_path = raw_root.parent_path() / "quant_error.csv";
        std::filesystem::create_directories(error_path.parent_path());
        quant_error.open(error_path, std::ios::trunc);
        quant_error << "group_id,start_offset,valid_length,layer_index,kv_head,tensor,mse,mae,max_abs_error\n";
        const auto scale_path = raw_root.parent_path() / "scale_stats.csv";
        scale_stats.open(scale_path, std::ios::trunc);
        scale_stats << "group_id,start_offset,valid_length,layer_index,kv_head,tensor,channel,scale\n";
        ok = quant_error.good() && scale_stats.good();
    }
    double prefill_seconds = 0.0;
    double generation_seconds = 0.0;
    std::vector<llama_token> generated_tokens;
    if (ok) {
        llama_synchronize(context);
        const auto started = std::chrono::steady_clock::now();
        ok = causal_append(context, model, prefix, 0, capacity, quantization_us,
                           quant_error.is_open() ? &quant_error : nullptr,
                           scale_stats.is_open() ? &scale_stats : nullptr, group_id);
        llama_synchronize(context);
        prefill_seconds = seconds_since(started);
    }
    if (ok) {
        ok = capture_segment(model, raw_root, "prompt", 0, 0, 0, (int32_t) prefix.size(),
                             args.seed, args.model, args.cache_mode);
    }

    for (int32_t canvas_index = 1; ok && canvas_index <= k_canvas_count; ++canvas_index) {
        llama_synchronize(context);
        const auto generation_started = std::chrono::steady_clock::now();
        const int32_t start = (int32_t) prefix.size();
        std::vector<llama_token> output((size_t) start + k_canvas_length);
        diffusion_eb_params eb {};
        eb.max_denoising_steps = 48;
        eb.t_min = 0.4f;
        eb.t_max = 0.8f;
        eb.entropy_bound = 0.1f;
        eb.stability_threshold = 1;
        eb.confidence_threshold = 0.005f;
        eb.seed = args.seed;
        eb.max_length = start + k_canvas_length;
        eb.kv_cache = true;
        eb.kv_cache_prepared = true;
        eb.gpu_sampling = false;
        eb.gpu_sample_reduce = false;
        int32_t generated = 0;
        diffusion_generate_entropy_bound(context, prefix.data(), output.data(), start, eb, generated);
        const llama_token * canvas = output.data() + start;
        if (generated != start + k_canvas_length || trim_canvas(vocab, canvas, k_canvas_length) != k_canvas_length) {
            std::cerr << "canvas " << canvas_index << " terminated before 256 finalized tokens; refusing to append it\n";
            ok = false;
            break;
        }
        std::vector<llama_token> finalized(canvas, canvas + k_canvas_length);
        if (!causal_append(context, model, finalized, start, capacity, quantization_us,
                           quant_error.is_open() ? &quant_error : nullptr,
                           scale_stats.is_open() ? &scale_stats : nullptr, group_id)) {
            ok = false;
            break;
        }
        llama_synchronize(context);
        generation_seconds += seconds_since(generation_started);
        const std::string segment = canvas_index == 4 ? "remaining_canvases" : "canvas_" + std::to_string(canvas_index);
        if (!capture_segment(model, raw_root, segment, canvas_index, canvas_index, start,
                             start + k_canvas_length, args.seed, args.model, args.cache_mode)) {
            ok = false;
            break;
        }
        generated_tokens.insert(generated_tokens.end(), finalized.begin(), finalized.end());
        prefix.insert(prefix.end(), finalized.begin(), finalized.end());
        std::cout << "DGKV finalized and captured " << segment << " (cache valid=" << prefix.size() << ")\n";
    }

    if (quant_error.is_open()) quant_error.close();
    if (scale_stats.is_open()) scale_stats.close();
    const std::string generated_text = common_detokenize(vocab, generated_tokens, /* special */ false);
    if (ok) {
        ok = write_run_summary(args, model, generated_tokens, generated_text, prefill_seconds,
                               generation_seconds, quantization_us);
    }
    llama_diffusion_set_phase(model, /* PKV_UNIFIED */ 0, 0, 0);
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    if (!ok) {
        std::cerr << "persistent-KV profiling failed; no incomplete canvas is considered valid\n";
        return 1;
    }
    std::cout << "DGKV profiling complete: " << raw_root << "\n";
    return 0;
}
