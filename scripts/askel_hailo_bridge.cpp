// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin
//
// Dynamic runtime C-ABI shim for HailoRT 5.x C++ InferModel (Hailo-10H / Hailo-8)
// and Hailo-10H GenAI LLM (on-HAT 8 GB LPDDR4X). Loaded via dlopen() at runtime by
// Askel so the main `askel` binary retains 0 compile-time GPU/NPU shared library links.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "hailo/hailort.h"
#include "hailo/hailort.hpp"
#include "hailo/infer_model.hpp"
#include "hailo/vdevice.hpp"
#include "hailo/genai/llm/llm.hpp"

namespace {

void write_err(char *buf, size_t cap, const char *prefix, hailo_status st) {
    if (!buf || cap == 0) {
        return;
    }
    const char *msg = hailo_get_status_message(st);
    std::snprintf(buf, cap, "%s: %s (status=%d)", prefix, msg ? msg : "hailo_error", static_cast<int>(st));
}

void write_err_msg(char *buf, size_t cap, const char *msg) {
    if (!buf || cap == 0) {
        return;
    }
    std::snprintf(buf, cap, "%s", msg ? msg : "unknown error");
}

size_t align_page_up(size_t n, size_t page_sz) {
    size_t p = page_sz > 0 ? page_sz : 16384;
    size_t rem = n % p;
    return rem == 0 ? (n > 0 ? n : p) : (n + (p - rem));
}

std::string json_escape_str(const char *s) {
    std::string out;
    if (!s) {
        return out;
    }
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(s); *p; ++p) {
        unsigned char c = *p;
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned int>(c));
                    out += hex;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

struct AskelHailoInferCtx {
    std::unique_ptr<hailort::VDevice> vdevice;
    std::shared_ptr<hailort::InferModel> model;
    hailort::ConfiguredInferModel configured;
    std::string in_name;
    std::string out_name;
    size_t in_bytes = 0;
    size_t out_bytes = 0;
    size_t in_alloc = 0;
    size_t out_alloc = 0;
    uint8_t *in_buf = nullptr;
    uint8_t *out_buf = nullptr;

    ~AskelHailoInferCtx() {
        if (in_buf) {
            std::free(in_buf);
            in_buf = nullptr;
        }
        if (out_buf) {
            std::free(out_buf);
            out_buf = nullptr;
        }
    }
};

struct AskelHailoLlmCtx {
    std::shared_ptr<hailort::VDevice> vdevice;
    std::unique_ptr<hailort::genai::LLM> llm;
    size_t max_ctx = 0;
};

} // namespace

extern "C" {

int32_t askel_hailo_bridge_abi_version(void) {
    return 1;
}

int32_t askel_hailo_infer_open(
    const char *hef_path,
    size_t *in_bytes_out,
    size_t *out_bytes_out,
    void **handle_out,
    char *err_buf,
    size_t err_cap
) {
    if (!hef_path || !handle_out) {
        write_err_msg(err_buf, err_cap, "null hef_path or handle_out");
        return -1;
    }
    *handle_out = nullptr;
    try {
        auto vdev_exp = hailort::VDevice::create();
        if (!vdev_exp) {
            write_err(err_buf, err_cap, "VDevice::create", vdev_exp.status());
            return -2;
        }
        auto vdev = vdev_exp.release();
        auto model_exp = vdev->create_infer_model(std::string(hef_path));
        if (!model_exp) {
            write_err(err_buf, err_cap, "create_infer_model", model_exp.status());
            return -3;
        }
        auto model = model_exp.release();
        const auto &inputs = model->inputs();
        const auto &outputs = model->outputs();
        const auto &in_names = model->get_input_names();
        const auto &out_names = model->get_output_names();
        if (inputs.empty() || outputs.empty() || in_names.empty() || out_names.empty()) {
            write_err_msg(err_buf, err_cap, "HEF model has empty inputs or outputs");
            return -4;
        }
        size_t in_sz = inputs[0].get_frame_size();
        size_t out_sz = outputs[0].get_frame_size();

        auto cfg_exp = model->configure();
        if (!cfg_exp) {
            write_err(err_buf, err_cap, "InferModel::configure", cfg_exp.status());
            return -5;
        }

        long raw_pg = ::sysconf(_SC_PAGESIZE);
        size_t page_sz = raw_pg > 0 ? static_cast<size_t>(raw_pg) : 16384;
        size_t in_alloc = align_page_up(in_sz, page_sz);
        size_t out_alloc = align_page_up(out_sz, page_sz);

        void *in_mem = nullptr;
        void *out_mem = nullptr;
        if (::posix_memalign(&in_mem, page_sz, in_alloc) != 0 || !in_mem) {
            write_err_msg(err_buf, err_cap, "posix_memalign input failed");
            return -6;
        }
        if (::posix_memalign(&out_mem, page_sz, out_alloc) != 0 || !out_mem) {
            std::free(in_mem);
            write_err_msg(err_buf, err_cap, "posix_memalign output failed");
            return -7;
        }
        std::memset(in_mem, 0, in_alloc);
        std::memset(out_mem, 0, out_alloc);

        auto ctx = std::make_unique<AskelHailoInferCtx>();
        ctx->vdevice = std::move(vdev);
        ctx->model = std::move(model);
        ctx->configured = cfg_exp.release();
        ctx->in_name = in_names[0];
        ctx->out_name = out_names[0];
        ctx->in_bytes = in_sz;
        ctx->out_bytes = out_sz;
        ctx->in_alloc = in_alloc;
        ctx->out_alloc = out_alloc;
        ctx->in_buf = static_cast<uint8_t *>(in_mem);
        ctx->out_buf = static_cast<uint8_t *>(out_mem);

        if (in_bytes_out) {
            *in_bytes_out = in_sz;
        }
        if (out_bytes_out) {
            *out_bytes_out = out_sz;
        }
        *handle_out = ctx.release();
        return 0;
    } catch (const std::exception &ex) {
        write_err_msg(err_buf, err_cap, ex.what());
        return -99;
    }
}

int32_t askel_hailo_infer_run(
    void *handle,
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t out_cap,
    uint64_t *hw_us_out,
    char *err_buf,
    size_t err_cap
) {
    if (!handle) {
        write_err_msg(err_buf, err_cap, "null infer handle");
        return -1;
    }
    auto *ctx = static_cast<AskelHailoInferCtx *>(handle);
    try {
        size_t copy_in = in_len < ctx->in_bytes ? in_len : ctx->in_bytes;
        if (in_ptr && copy_in > 0) {
            std::memcpy(ctx->in_buf, in_ptr, copy_in);
        }
        if (copy_in < ctx->in_bytes) {
            std::memset(ctx->in_buf + copy_in, 0, ctx->in_bytes - copy_in);
        }

        auto bind_exp = ctx->configured.create_bindings();
        if (!bind_exp) {
            write_err(err_buf, err_cap, "create_bindings", bind_exp.status());
            return -2;
        }
        auto bindings = bind_exp.release();

        auto in_stream = bindings.input(ctx->in_name);
        if (!in_stream) {
            write_err(err_buf, err_cap, "bindings.input", in_stream.status());
            return -3;
        }
        hailo_status st = in_stream->set_buffer(hailort::MemoryView(ctx->in_buf, ctx->in_bytes));
        if (st != HAILO_SUCCESS) {
            write_err(err_buf, err_cap, "input.set_buffer", st);
            return -4;
        }

        auto out_stream = bindings.output(ctx->out_name);
        if (!out_stream) {
            write_err(err_buf, err_cap, "bindings.output", out_stream.status());
            return -5;
        }
        st = out_stream->set_buffer(hailort::MemoryView(ctx->out_buf, ctx->out_bytes));
        if (st != HAILO_SUCCESS) {
            write_err(err_buf, err_cap, "output.set_buffer", st);
            return -6;
        }

        auto t0 = std::chrono::steady_clock::now();
        st = ctx->configured.run(bindings, std::chrono::milliseconds(10000));
        auto t1 = std::chrono::steady_clock::now();
        if (st != HAILO_SUCCESS) {
            write_err(err_buf, err_cap, "ConfiguredInferModel::run", st);
            return -7;
        }

        uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()
        );
        if (hw_us_out) {
            *hw_us_out = us;
        }
        if (out_ptr && out_cap > 0) {
            size_t copy_out = out_cap < ctx->out_bytes ? out_cap : ctx->out_bytes;
            std::memcpy(out_ptr, ctx->out_buf, copy_out);
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err_msg(err_buf, err_cap, ex.what());
        return -99;
    }
}

void askel_hailo_infer_close(void *handle) {
    if (handle) {
        delete static_cast<AskelHailoInferCtx *>(handle);
    }
}

int32_t askel_hailo_llm_open(
    const char *hef_path,
    size_t *max_ctx_out,
    void **handle_out,
    char *err_buf,
    size_t err_cap
) {
    if (!hef_path || !handle_out) {
        write_err_msg(err_buf, err_cap, "null hef_path or handle_out");
        return -1;
    }
    *handle_out = nullptr;
    try {
        auto vdev_exp = hailort::VDevice::create_shared();
        if (!vdev_exp) {
            write_err(err_buf, err_cap, "VDevice::create_shared", vdev_exp.status());
            return -2;
        }
        auto vdev = vdev_exp.release();
        hailort::genai::LLMParams params(std::string(hef_path), "", false);
        auto llm_exp = hailort::genai::LLM::create(vdev, params);
        if (!llm_exp) {
            write_err(err_buf, err_cap, "genai::LLM::create", llm_exp.status());
            return -3;
        }
        auto llm_obj = std::make_unique<hailort::genai::LLM>(llm_exp.release());
        size_t max_c = 0;
        auto cap_exp = llm_obj->max_context_capacity();
        if (cap_exp) {
            max_c = cap_exp.release();
        }
        auto ctx = std::make_unique<AskelHailoLlmCtx>();
        ctx->vdevice = std::move(vdev);
        ctx->llm = std::move(llm_obj);
        ctx->max_ctx = max_c;
        if (max_ctx_out) {
            *max_ctx_out = max_c;
        }
        *handle_out = ctx.release();
        return 0;
    } catch (const std::exception &ex) {
        write_err_msg(err_buf, err_cap, ex.what());
        return -99;
    }
}

int32_t askel_hailo_llm_ask(
    void *handle,
    const char *system_prompt,
    const char *user_prompt,
    uint32_t max_tokens,
    float temperature,
    int32_t clear_ctx,
    void (*on_token)(const char *utf8_ptr, size_t utf8_len, void *userdata),
    void *userdata,
    uint64_t *ttft_us_out,
    uint64_t *total_us_out,
    uint32_t *tokens_out,
    size_t *ctx_used_out,
    char *err_buf,
    size_t err_cap
) {
    if (!handle || !user_prompt) {
        write_err_msg(err_buf, err_cap, "null llm handle or user_prompt");
        return -1;
    }
    auto *ctx = static_cast<AskelHailoLlmCtx *>(handle);
    try {
        if (clear_ctx != 0) {
            hailo_status cst = ctx->llm->clear_context();
            if (cst != HAILO_SUCCESS) {
                write_err(err_buf, err_cap, "LLM::clear_context", cst);
                return -2;
            }
        }

        auto gp_exp = ctx->llm->create_generator_params();
        if (!gp_exp) {
            write_err(err_buf, err_cap, "create_generator_params", gp_exp.status());
            return -3;
        }
        auto gp = gp_exp.release();
        if (max_tokens > 0) {
            gp.set_max_generated_tokens(max_tokens);
        }
        if (temperature <= 0.001f) {
            gp.set_do_sample(false);
        } else {
            gp.set_do_sample(true);
            gp.set_temperature(temperature);
        }

        std::vector<std::string> msgs;
        if (system_prompt && system_prompt[0] != '\0') {
            msgs.push_back(
                std::string("{\"role\":\"system\",\"content\":\"")
                + json_escape_str(system_prompt)
                + "\"}"
            );
        }
        msgs.push_back(
            std::string("{\"role\":\"user\",\"content\":\"")
            + json_escape_str(user_prompt)
            + "\"}"
        );

        auto t0 = std::chrono::steady_clock::now();
        auto comp_exp = ctx->llm->generate(gp, msgs);
        if (!comp_exp) {
            write_err(err_buf, err_cap, "LLM::generate", comp_exp.status());
            return -4;
        }
        auto comp = comp_exp.release();

        uint32_t tok_chunks = 0;
        uint64_t ttft_us = 0;
        while (comp.generation_status() == hailort::genai::LLMGeneratorCompletion::Status::GENERATING) {
            auto piece_exp = comp.read(std::chrono::milliseconds(60000));
            if (!piece_exp) {
                write_err(err_buf, err_cap, "LLMGeneratorCompletion::read", piece_exp.status());
                return -5;
            }
            std::string piece = piece_exp.release();
            if (tok_chunks == 0) {
                auto tf = std::chrono::steady_clock::now();
                ttft_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(tf - t0).count()
                );
            }
            if (!piece.empty()) {
                tok_chunks += 1;
                if (on_token) {
                    on_token(piece.data(), piece.size(), userdata);
                }
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        uint64_t total_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()
        );
        if (tok_chunks == 0) {
            ttft_us = total_us;
        }
        if (ttft_us_out) {
            *ttft_us_out = ttft_us;
        }
        if (total_us_out) {
            *total_us_out = total_us;
        }
        if (tokens_out) {
            *tokens_out = tok_chunks;
        }
        if (ctx_used_out) {
            auto cu = ctx->llm->get_context_usage_size();
            *ctx_used_out = cu ? cu.release() : 0;
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err_msg(err_buf, err_cap, ex.what());
        return -99;
    }
}

void askel_hailo_llm_close(void *handle) {
    if (handle) {
        delete static_cast<AskelHailoLlmCtx *>(handle);
    }
}

} // extern "C"
