#include "bidir_linear.hpp"

namespace cv84x6::backend {

bool emit_bidir_linear(MultiCoreCmdBuffer& cmd, BufferContext* wbuf, uint8_t tag_w,
                       BufferContext* bbuf, uint8_t tag_b, BareRuntime& rt, const ggml_tensor* w,
                       const ggml_tensor* b, uint32_t M, uint8_t tag_in, uint64_t off_in, uint8_t tag_out,
                       uint64_t off_out, uint16_t& msg, bool emit_end_barrier) {
    if (!w || !wbuf) return false;
    const uint32_t K = static_cast<uint32_t>(w->ne[0]);
    const uint32_t N = static_cast<uint32_t>(w->ne[1]);

    RepackedTensorInfo rmeta{};
    BufferContext* wb = nullptr;
    if (resolve_weight_meta(w, wb, rmeta) && wb == wbuf) {
        Dq2MatMulConfig mm;
        mm.M = M;
        mm.K = K;
        mm.N = N;
        mm.group_size = rmeta.group_size;
        mm.weight_bits = rmeta.weight_bits;
        mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
        mm.tag_input = tag_in;
        mm.tag_output = tag_out;
        mm.tag_weight = tag_w;
        mm.tag_scale_zp = tag_w;
        mm.offset_input = off_in;
        mm.offset_output = off_out;
        mm.offset_weight = rmeta.w_offset;
        mm.offset_scale_zp = rmeta.q_offset;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
    } else if (w->type == GGML_TYPE_BF16 && find_buffer(w->buffer) == wbuf) {
        Bf16MatMulConfig mm;
        mm.M = M;
        mm.K = K;
        mm.N = N;
        mm.tag_input = tag_in;
        mm.tag_output = tag_out;
        mm.tag_weight = tag_w;
        mm.offset_input = off_in;
        mm.offset_output = off_out;
        mm.offset_weight = wbuf->offset_of(w);
        if (b && bbuf && find_buffer(b->buffer) == bbuf) {
            mm.has_bias = true;
            mm.tag_bias = tag_b;
            mm.offset_bias = bbuf->offset_of(b);
            b = nullptr; // fused in Bf16MatMul!
        }
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
    } else {
        (void)rt;
        return false;
    }

    if (b != nullptr) {
        if (!bbuf || find_buffer(b->buffer) != bbuf) return false;
        cmd.emit_all_cores_barrier(msg++);
        BiasAddConfig bc;
        bc.M = M;
        bc.N = N;
        bc.tag_input = tag_out;
        bc.tag_bias = tag_b;
        bc.tag_output = tag_out;
        bc.offset_input = off_out;
        bc.offset_bias = bbuf->offset_of(b);
        bc.offset_output = off_out;
        bc.emit_end_barrier = emit_end_barrier;
        bc.barrier_msg_id = msg++;
        emit_bias_add_4core(cmd, bc);
    } else if (emit_end_barrier) {
        cmd.emit_all_cores_barrier(msg++);
    }
    return true;
}

bool emit_bidir_linear(MultiCoreCmdBuffer& cmd, BufferContext* wbuf0, BareRuntime& rt, const ggml_tensor* w,
                       const ggml_tensor* b, uint32_t M, uint8_t tag_in, uint64_t off_in, uint8_t tag_out,
                       uint64_t off_out, uint8_t tag_w, uint16_t& msg, bool emit_end_barrier) {
    return emit_bidir_linear(cmd, wbuf0, tag_w, wbuf0, tag_w, rt, w, b, M,
                             tag_in, off_in, tag_out, off_out, msg, emit_end_barrier);
}

} // namespace cv84x6::backend
