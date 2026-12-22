#include "sd_plan_internal.hpp"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace cv84x6::backend::sd_exec {

namespace {

// Resolve pe_src to a contiguous [2, 2, half_d, S_pe] F32 tensor (graph leaf OR computed node,
// optionally wrapped in VIEW + CONT token-range slice).
bool extract_pe_tensor(const ggml_tensor* pe_src, uint32_t half_d, uint32_t S,
                       const ggml_tensor*& out_pe, uint32_t& out_tok_off) {
    if (!pe_src || pe_src->type != GGML_TYPE_F32) return false;
    const ggml_tensor* cur = pe_src;
    if (cur->op == GGML_OP_CONT && cur->src[0]) cur = cur->src[0];
    uint64_t byte_off = 0;
    if (cur->op == GGML_OP_VIEW && cur->src[0] &&
        cur->src[0]->ne[0] == 2 && cur->src[0]->ne[1] == 2 &&
        cur->src[0]->ne[2] == static_cast<int64_t>(half_d)) {
        byte_off = cur->view_offs;
        cur = cur->src[0];
    }
    if (cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur)) return false;
    if (cur->ne[0] != 2 || cur->ne[1] != 2 || cur->ne[2] != static_cast<int64_t>(half_d)) return false;
    const uint64_t tok_bytes = static_cast<uint64_t>(4u) * half_d * sizeof(float);
    if ((byte_off % tok_bytes) != 0) return false;
    const uint32_t tok_off = static_cast<uint32_t>(byte_off / tok_bytes);
    if (tok_off + S > static_cast<uint32_t>(cur->ne[3])) return false;
    out_pe = cur;
    out_tok_off = tok_off;
    return true;
}

// Trace a single-branch Q or K input to FLASH_ATTN_EXT back to either:
//   - a strided slice of a packed QKV tensor [H_total*D, S, 1, 1] (with optional QK-RMSNorm + 3D PE RoPE), or
//   - a head-interleaved packed QKV tensor [3*D, H, S, B] (with optional unweighted QK-RMSNorm + partial NeoX RoPE), or
//   - a token-major [H*D, S, B, 1] tensor wrapped in RESHAPE -> PERMUTE(0,2,1) -> CONT/CPY.
struct AttnBranchTrace {
    const ggml_tensor* src_tensor = nullptr;
    bool direct_token_major = false;
    uint32_t batch = 1;
    uint32_t n_heads = 0;
    uint32_t seq = 0;
    uint32_t head_dim = 0;
    uint32_t row_stride = 0;
    uint32_t head_stride = 0;
    uint32_t col_offset = 0;
    float absorbed_scale = 1.0f;
    bool has_norm = false;
    bool has_norm_weight = true;
    float norm_eps = 1e-6f;
    const ggml_tensor* norm_w = nullptr;
    bool has_rope = false;
    bool rope_interleaved = true;
    uint32_t rot_dim = 0;
    const ggml_tensor* pe_leaf = nullptr;
    uint32_t pe_tok_offset = 0;
    std::vector<int> owned;
};

} // namespace

bool SegmentPlanner::try_match_pe_rope(const ggml_tensor* root, PeRopeMatch& out) const {
    if (!root || root->type != GGML_TYPE_F32 || root->ne[3] != 1) return false;
    int r_idx = -1;
    if (!is_unclaimed_node(root, r_idx)) return false;

    const uint32_t D = static_cast<uint32_t>(root->ne[0]);
    const uint32_t S = static_cast<uint32_t>(root->ne[1]);
    const uint32_t H = static_cast<uint32_t>(root->ne[2]);
    if (D < 16u || (D % 8u) != 0 || S == 0 || H == 0) return false;

    // ------------------------------------------------------------------------
    // Pattern A: Interleaved full PE RoPE -> RESHAPE([D, S, H, 1])
    //   x [D, S, H, 1] -> RESHAPE([2, D/2, S, H]) -> PERMUTE(3,0,1,2) -> CONT
    //     -> even = REPEAT(RESHAPE(VIEW(0))) * pe_col0
    //     -> odd  = REPEAT(RESHAPE(VIEW(1))) * pe_col1
    //   ADD(mul0, mul1) -> RESHAPE([D, S, H, 1])
    // ------------------------------------------------------------------------
    if (root->op == GGML_OP_RESHAPE) {
        const uint32_t half_d = D / 2u;
        const ggml_tensor* add_n = root->src[0];
        int add_idx = -1;
        if (!add_n || add_n->op != GGML_OP_ADD || !is_unclaimed_node(add_n, add_idx) || use_count(add_n) != 1) {
            return false;
        }
        if (add_n->ne[0] != 2 || add_n->ne[1] != static_cast<int64_t>(half_d) ||
            add_n->ne[2] != static_cast<int64_t>(S) || add_n->ne[3] != static_cast<int64_t>(H)) {
            return false;
        }

        const ggml_tensor* mul0 = add_n->src[0];
        const ggml_tensor* mul1 = add_n->src[1];
        int mul0_idx = -1, mul1_idx = -1;
        if (!mul0 || !mul1 || mul0->op != GGML_OP_MUL || mul1->op != GGML_OP_MUL ||
            !is_unclaimed_node(mul0, mul0_idx) || !is_unclaimed_node(mul1, mul1_idx) ||
            use_count(mul0) != 1 || use_count(mul1) != 1) {
            return false;
        }

        auto parse_x_half = [&](const ggml_tensor* rep, const ggml_tensor*& x_cont_out,
                                uint64_t& view_off_out, std::vector<int>& nodes) -> bool {
            int rep_i = -1, rsh_i = -1, vw_i = -1;
            if (!rep || rep->op != GGML_OP_REPEAT || !is_unclaimed_node(rep, rep_i) || use_count(rep) != 1) return false;
            const ggml_tensor* rsh = rep->src[0];
            if (!rsh || rsh->op != GGML_OP_RESHAPE || !is_unclaimed_node(rsh, rsh_i) || use_count(rsh) != 1) return false;
            const ggml_tensor* vw = rsh->src[0];
            if (!vw || vw->op != GGML_OP_VIEW || !is_unclaimed_node(vw, vw_i) || use_count(vw) != 1) return false;
            x_cont_out = vw->src[0];
            view_off_out = vw->view_offs;
            nodes.push_back(rep_i);
            nodes.push_back(rsh_i);
            nodes.push_back(vw_i);
            return x_cont_out != nullptr;
        };

        const ggml_tensor* x_cont0 = nullptr;
        const ggml_tensor* x_cont1 = nullptr;
        uint64_t x_off0 = 0, x_off1 = 0;
        std::vector<int> owned{r_idx, add_idx, mul0_idx, mul1_idx};
        if (!parse_x_half(mul0->src[0], x_cont0, x_off0, owned) ||
            !parse_x_half(mul1->src[0], x_cont1, x_off1, owned) ||
            x_cont0 != x_cont1) {
            return false;
        }
        const uint64_t expected_x_half_bytes = static_cast<uint64_t>(half_d) * S * H * sizeof(float);
        if (x_off0 != 0 || x_off1 != expected_x_half_bytes) return false;

        int xc_i = -1, xp_i = -1, xr_i = -1;
        if (!is_unclaimed_node(x_cont0, xc_i) || x_cont0->op != GGML_OP_CONT || use_count(x_cont0) != 2) return false;
        const ggml_tensor* x_perm = x_cont0->src[0];
        if (!x_perm || x_perm->op != GGML_OP_PERMUTE || !is_unclaimed_node(x_perm, xp_i) || use_count(x_perm) != 1) return false;
        if (op_param_i32(x_perm, 0) != 3 || op_param_i32(x_perm, 1) != 0 ||
            op_param_i32(x_perm, 2) != 1 || op_param_i32(x_perm, 3) != 2) {
            return false;
        }
        const ggml_tensor* x_rsh = x_perm->src[0];
        if (!x_rsh || x_rsh->op != GGML_OP_RESHAPE || !is_unclaimed_node(x_rsh, xr_i) || use_count(x_rsh) != 1) return false;
        if (!x_rsh->src[0] || x_rsh->src[0]->ne[0] != static_cast<int64_t>(D) ||
            x_rsh->src[0]->ne[1] != static_cast<int64_t>(S) ||
            x_rsh->src[0]->ne[2] != static_cast<int64_t>(H) ||
            x_rsh->src[0]->ne[3] != 1) {
            return false;
        }
        owned.push_back(xc_i);
        owned.push_back(xp_i);
        owned.push_back(xr_i);

        const ggml_tensor* pe_v0 = mul0->src[1];
        const ggml_tensor* pe_v1 = mul1->src[1];
        int pv0_i = -1, pv1_i = -1;
        if (!pe_v0 || !pe_v1 || pe_v0->op != GGML_OP_VIEW || pe_v1->op != GGML_OP_VIEW ||
            pe_v0->src[0] != pe_v1->src[0] || !pe_v0->src[0]) {
            return false;
        }
        const uint64_t expected_pe_half_bytes = static_cast<uint64_t>(2u) * half_d * S * sizeof(float);
        if (pe_v0->view_offs != 0 || pe_v1->view_offs != expected_pe_half_bytes) return false;
        const ggml_tensor* pe_cont = pe_v0->src[0];
        if (pe_cont->op != GGML_OP_CONT || !pe_cont->src[0]) return false;
        const ggml_tensor* pe_perm = pe_cont->src[0];
        if (pe_perm->op != GGML_OP_PERMUTE || !pe_perm->src[0] ||
            op_param_i32(pe_perm, 0) != 3 || op_param_i32(pe_perm, 1) != 0 ||
            op_param_i32(pe_perm, 2) != 1 || op_param_i32(pe_perm, 3) != 2) {
            return false;
        }
        const ggml_tensor* pe_leaf = nullptr;
        uint32_t pe_tok_off = 0;
        if (!extract_pe_tensor(pe_perm->src[0], half_d, S, pe_leaf, pe_tok_off)) return false;

        if (is_unclaimed_node(pe_v0, pv0_i) && use_count(pe_v0) == 1) owned.push_back(pv0_i);
        if (is_unclaimed_node(pe_v1, pv1_i) && use_count(pe_v1) == 1) owned.push_back(pv1_i);
        int pc_i = -1, pp_i = -1;
        if (is_unclaimed_node(pe_cont, pc_i) && use_count(pe_cont) == 2) {
            owned.push_back(pc_i);
            if (is_unclaimed_node(pe_perm, pp_i) && use_count(pe_perm) == 1) owned.push_back(pp_i);
        }

        out.input = x_rsh->src[0];
        out.pe_leaf = pe_leaf;
        out.pe_tok_offset = pe_tok_off;
        out.D = D;
        out.rot_dim = D;
        out.S = S;
        out.H = H;
        out.interleaved = true;
        out.input_is_token_major = false;
        out.owned = std::move(owned);
        return true;
    }

    if (root->op != GGML_OP_CONCAT || op_param_i32(root, 0) != 0 || !root->src[0] || !root->src[1]) {
        return false;
    }

    // ------------------------------------------------------------------------
    // Pattern B: NeoX half-split full PE RoPE -> CONCAT(part_0, part_1, dim=0)
    //   part_0 = SUB(MUL(x_0, cos), MUL(x_1, sin))
    //   part_1 = ADD(MUL(x_0, sin), MUL(x_1, cos))
    //   x_0 = VIEW(x, [D/2, S, H], off=0), x_1 = VIEW(x, [D/2, S, H], off=(D/2)*4)
    //   pe_2 = CONT(PERMUTE(pe, 2, 3, 0, 1))
    //   cos = VIEW(pe_2, [D/2, S], off=0), sin = VIEW(pe_2, [D/2, S], off=pe_2->nb[3])
    // ------------------------------------------------------------------------
    const ggml_tensor* p0 = root->src[0];
    const ggml_tensor* p1 = root->src[1];
    if (p0->op == GGML_OP_SUB && p1->op == GGML_OP_ADD &&
        p0->ne[0] == static_cast<int64_t>(D / 2u) && p1->ne[0] == static_cast<int64_t>(D / 2u)) {
        const uint32_t half_d = D / 2u;
        int p0_i = -1, p1_i = -1;
        if (!is_unclaimed_node(p0, p0_i) || !is_unclaimed_node(p1, p1_i) ||
            use_count(p0) != 1 || use_count(p1) != 1) {
            return false;
        }
        const ggml_tensor* m00 = p0->src[0];
        const ggml_tensor* m01 = p0->src[1];
        const ggml_tensor* m10 = p1->src[0];
        const ggml_tensor* m11 = p1->src[1];
        int m00_i = -1, m01_i = -1, m10_i = -1, m11_i = -1;
        if (!m00 || !m01 || !m10 || !m11 ||
            m00->op != GGML_OP_MUL || m01->op != GGML_OP_MUL ||
            m10->op != GGML_OP_MUL || m11->op != GGML_OP_MUL ||
            !is_unclaimed_node(m00, m00_i) || !is_unclaimed_node(m01, m01_i) ||
            !is_unclaimed_node(m10, m10_i) || !is_unclaimed_node(m11, m11_i) ||
            use_count(m00) != 1 || use_count(m01) != 1 || use_count(m10) != 1 || use_count(m11) != 1) {
            return false;
        }
        const ggml_tensor* x0 = m00->src[0];
        const ggml_tensor* cos_t = m00->src[1];
        const ggml_tensor* x1 = m01->src[0];
        const ggml_tensor* sin_t = m01->src[1];
        // part_1 = x_0 * sin + x_1 * cos (accept either operand order on ADD)
        const bool p1_ok = ((m10->src[0] == x0 && m10->src[1] == sin_t && m11->src[0] == x1 && m11->src[1] == cos_t) ||
                            (m10->src[0] == x1 && m10->src[1] == cos_t && m11->src[0] == x0 && m11->src[1] == sin_t));
        if (!p1_ok || !x0 || !x1 || !cos_t || !sin_t) return false;
        int x0_i = -1, x1_i = -1;
        if (x0->op != GGML_OP_VIEW || x1->op != GGML_OP_VIEW ||
            x0->src[0] != x1->src[0] || !x0->src[0] ||
            !is_unclaimed_node(x0, x0_i) || !is_unclaimed_node(x1, x1_i) ||
            use_count(x0) != 2 || use_count(x1) != 2) {
            return false;
        }
        const ggml_tensor* x_src = x0->src[0];
        if (x_src->ne[0] != static_cast<int64_t>(D) || x_src->ne[1] != static_cast<int64_t>(S) ||
            x_src->ne[2] != static_cast<int64_t>(H) || x_src->ne[3] != 1 ||
            x0->view_offs != 0 || x1->view_offs != static_cast<uint64_t>(half_d) * sizeof(float)) {
            return false;
        }
        if (cos_t->op != GGML_OP_VIEW || sin_t->op != GGML_OP_VIEW ||
            cos_t->src[0] != sin_t->src[0] || !cos_t->src[0]) {
            return false;
        }
        const ggml_tensor* pe2 = cos_t->src[0];
        if (pe2->op != GGML_OP_CONT || !pe2->src[0] ||
            cos_t->view_offs != 0 || sin_t->view_offs != pe2->nb[3]) {
            return false;
        }
        const ggml_tensor* pe_perm = pe2->src[0];
        if (pe_perm->op != GGML_OP_PERMUTE || !pe_perm->src[0] ||
            op_param_i32(pe_perm, 0) != 2 || op_param_i32(pe_perm, 1) != 3 ||
            op_param_i32(pe_perm, 2) != 0 || op_param_i32(pe_perm, 3) != 1) {
            return false;
        }
        const ggml_tensor* pe_leaf = nullptr;
        uint32_t pe_tok_off = 0;
        if (!extract_pe_tensor(pe_perm->src[0], half_d, S, pe_leaf, pe_tok_off)) return false;

        std::vector<int> owned{r_idx, p0_i, p1_i, m00_i, m01_i, m10_i, m11_i, x0_i, x1_i};
        int ci = -1, si = -1, pe2_i = -1, pp_i = -1;
        if (is_unclaimed_node(cos_t, ci) && use_count(cos_t) == 2) owned.push_back(ci);
        if (is_unclaimed_node(sin_t, si) && use_count(sin_t) == 2) owned.push_back(si);
        if (is_unclaimed_node(pe2, pe2_i) && use_count(pe2) == 2) {
            owned.push_back(pe2_i);
            if (is_unclaimed_node(pe_perm, pp_i) && use_count(pe_perm) == 1) owned.push_back(pp_i);
        }

        out.input = x_src;
        out.pe_leaf = pe_leaf;
        out.pe_tok_offset = pe_tok_off;
        out.D = D;
        out.rot_dim = D;
        out.S = S;
        out.H = H;
        out.interleaved = false;
        out.input_is_token_major = false;
        out.owned = std::move(owned);
        return true;
    }

    // ------------------------------------------------------------------------
    // Pattern C: Partial PE RoPE wrapper -> CONCAT(rotated, tail, dim=0)
    //   rotated = Pattern A or B on CONT(PERMUTE(slice_rot, 0,2,1,3))
    //   tail    = RESHAPE(CONT(PERMUTE(slice_tail, 0,2,1,3)))
    //   slice_rot  = [CONT(]VIEW(x_in, [R, H, S, 1], off=0)[)]
    //   slice_tail = [CONT(]VIEW(x_in, [D-R, H, S, 1], off=R*4)[)]
    // ------------------------------------------------------------------------
    if (p0->ne[0] < static_cast<int64_t>(D) && (p0->ne[0] % 8) == 0 && p0->ne[0] >= 16 &&
        use_count(p0) == 1 && use_count(p1) == 1) {
        PeRopeMatch sub;
        if (!try_match_pe_rope(p0, sub) || sub.input_is_token_major) return false;
        const uint32_t R = sub.rot_dim;
        if (R != static_cast<uint32_t>(p0->ne[0]) || sub.S != S || sub.H != H) return false;

        std::vector<int> extra{r_idx};
        auto unwrap_perm_slice = [&](const ggml_tensor* hm, uint32_t expected_w, uint64_t expected_off,
                                     int expected_cont_uses, const ggml_tensor*& out_x_in) -> bool {
            const ggml_tensor* cur = hm;
            int idx = -1;
            if (cur && cur->op == GGML_OP_RESHAPE && cur->src[0] &&
                is_unclaimed_node(cur, idx) && use_count(cur) == 1) {
                extra.push_back(idx);
                cur = cur->src[0];
            }
            if (!cur || cur->op != GGML_OP_CONT || !cur->src[0] ||
                !is_unclaimed_node(cur, idx) || use_count(cur) != expected_cont_uses) {
                return false;
            }
            extra.push_back(idx);
            const ggml_tensor* pm = cur->src[0];
            if (!pm || pm->op != GGML_OP_PERMUTE || !pm->src[0] ||
                !is_unclaimed_node(pm, idx) || use_count(pm) != 1 ||
                op_param_i32(pm, 0) != 0 || op_param_i32(pm, 1) != 2 ||
                op_param_i32(pm, 2) != 1 || op_param_i32(pm, 3) != 3) {
                return false;
            }
            extra.push_back(idx);
            const ggml_tensor* sl = pm->src[0];
            if (sl && sl->op == GGML_OP_CONT && sl->src[0] &&
                is_unclaimed_node(sl, idx) && use_count(sl) == 1) {
                extra.push_back(idx);
                sl = sl->src[0];
            }
            if (!sl || sl->op != GGML_OP_VIEW || !sl->src[0] ||
                !is_unclaimed_node(sl, idx) || use_count(sl) != 1 ||
                sl->ne[0] != static_cast<int64_t>(expected_w) ||
                sl->ne[1] != static_cast<int64_t>(H) ||
                sl->ne[2] != static_cast<int64_t>(S) ||
                sl->ne[3] != 1 ||
                sl->view_offs != expected_off) {
                return false;
            }
            extra.push_back(idx);
            out_x_in = sl->src[0];
            return out_x_in != nullptr;
        };

        const ggml_tensor* x_rot_in = nullptr;
        const ggml_tensor* x_tail_in = nullptr;
        const int rot_cont_uses = sub.interleaved ? 1 : 2;
        if (!unwrap_perm_slice(sub.input, R, 0ULL, rot_cont_uses, x_rot_in) ||
            !unwrap_perm_slice(p1, D - R, static_cast<uint64_t>(R) * sizeof(float), 1, x_tail_in) ||
            x_rot_in != x_tail_in ||
            x_rot_in->ne[0] != static_cast<int64_t>(D) ||
            x_rot_in->ne[1] != static_cast<int64_t>(H) ||
            x_rot_in->ne[2] != static_cast<int64_t>(S) ||
            x_rot_in->ne[3] != 1) {
            return false;
        }

        out.input = x_rot_in;
        out.pe_leaf = sub.pe_leaf;
        out.pe_tok_offset = sub.pe_tok_offset;
        out.D = D;
        out.rot_dim = R;
        out.S = S;
        out.H = H;
        out.interleaved = sub.interleaved;
        out.input_is_token_major = true;
        out.owned = std::move(sub.owned);
        out.owned.insert(out.owned.end(), extra.begin(), extra.end());
        return true;
    }

    return false;
}

void SegmentPlanner::match_standalone_rope(int i, const ggml_tensor* n) {
    (void)i;
    PeRopeMatch rm;
    if (!try_match_pe_rope(n, rm)) return;
    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::MultiAxisRope;
    seg.input = rm.input;
    seg.output = n;
    seg.rope_pe = rm.pe_leaf;
    seg.rope_pe_tok_offset = rm.pe_tok_offset;
    seg.rope_n_heads = rm.H;
    seg.rope_head_dim = rm.D;
    seg.rope_rot_dim = rm.rot_dim;
    seg.rope_seq = rm.S;
    seg.rope_interleaved = rm.interleaved;
    seg.rope_head_major = !rm.input_is_token_major;
    claim(seg, rm.owned);
}

void SegmentPlanner::match_attention_fused(int i, const ggml_tensor* n) {
    if (n->op != GGML_OP_FLASH_ATTN_EXT || !n->src[0] || !n->src[1] || !n->src[2] ||
        n->src[4] != nullptr || n->src[5] != nullptr ||
        n->src[0]->ne[0] != n->src[1]->ne[0] || n->src[0]->ne[0] != n->src[2]->ne[0] ||
        n->src[0]->ne[0] > 512 || (n->src[0]->ne[0] % 8) != 0 ||
        n->src[0]->ne[1] < 1 || n->src[1]->ne[1] < 1 || n->src[0]->ne[2] < 1) {
        return;
    }

    const uint32_t D = static_cast<uint32_t>(n->src[0]->ne[0]);
    const uint32_t S_q = static_cast<uint32_t>(n->src[0]->ne[1]);
    const uint32_t H_q_raw = static_cast<uint32_t>(n->src[0]->ne[2]);
    const uint32_t B_raw = static_cast<uint32_t>(n->src[0]->ne[3]);
    const uint32_t S_kv = static_cast<uint32_t>(n->src[1]->ne[1]);
    const uint32_t H_kv_raw = static_cast<uint32_t>(n->src[1]->ne[2]);
    float raw_scale = op_param_f32(n, 0);
    if (raw_scale == 0.0f) raw_scale = 1.0f / std::sqrt(static_cast<float>(D));

    // Helper: trace a Q/K/V branch backwards through optional CPY/RESHAPE/SCALE/PE-RoPE/PERMUTE/QK-Norm/QKV-VIEW
    auto trace_branch = [&](const ggml_tensor* root, bool allow_scale, bool allow_rope_norm,
                            AttnBranchTrace& tr) {
        tr.src_tensor = root;
        tr.batch = B_raw;
        tr.n_heads = static_cast<uint32_t>(root->ne[2]);
        tr.seq = static_cast<uint32_t>(root->ne[1]);
        tr.head_dim = D;

        const ggml_tensor* cur = root;
        std::vector<int> owned;
        auto take_if_exclusive = [&](const ggml_tensor* t) -> bool {
            int ti = -1;
            if (!is_unclaimed_node(t, ti) || uses[t] != 1) return false;
            owned.push_back(ti);
            return true;
        };

        // 1. Optional F16 CPY / RESHAPE / anti-overflow SCALE wrappers at FA input boundary
        //    Orders seen across diffusion/DiT models:
        //      K: RESHAPE -> CPY(f16),  SCALE -> CPY(f16),  or  RESHAPE -> SCALE -> CPY(f16)
        //      V: PERMUTE -> CPY(f16) -> RESHAPE
        int guard = 0;
        while (cur && guard++ < 6) {
            if (cur->op == GGML_OP_CPY && cur->src[0] && take_if_exclusive(cur)) {
                cur = cur->src[0];
            } else if (allow_scale && tr.absorbed_scale == 1.0f && cur->op == GGML_OP_SCALE && cur->src[0] &&
                       op_param_f32(cur, 1) == 0.0f && take_if_exclusive(cur)) {
                tr.absorbed_scale = op_param_f32(cur, 0);
                cur = cur->src[0];
            } else if (cur->op == GGML_OP_RESHAPE && cur->src[0] &&
                       cur->src[0]->ne[0] == static_cast<int64_t>(D) &&
                       cur->src[0]->ne[1] == cur->ne[1] &&
                       cur->src[0]->ne[2] * cur->src[0]->ne[3] == cur->ne[2] * cur->ne[3] &&
                       take_if_exclusive(cur)) {
                cur = cur->src[0];
            } else {
                break;
            }
        }

        // 3. Optional expanded 2x2 PE RoPE subgraph (interleaved, NeoX half-split, or partial)
        bool rope_unwrapped_to_token_major = false;
        if (allow_rope_norm && cur && (cur->op == GGML_OP_RESHAPE || cur->op == GGML_OP_CONCAT)) {
            PeRopeMatch rm;
            if (uses[cur] == 1 && try_match_pe_rope(cur, rm)) {
                tr.has_rope = true;
                tr.rope_interleaved = rm.interleaved;
                tr.rot_dim = rm.rot_dim;
                tr.pe_leaf = rm.pe_leaf;
                tr.pe_tok_offset = rm.pe_tok_offset;
                rope_unwrapped_to_token_major = rm.input_is_token_major;
                owned.insert(owned.end(), rm.owned.begin(), rm.owned.end());
                cur = rm.input;
            }
        }

        // 4. Optional CONT <- PERMUTE(0, 2, 1, 3) (turning [D, H, S, B] token-major into [D, S, H, B] head-major)
        const ggml_tensor* pre_perm = rope_unwrapped_to_token_major ? cur : nullptr;
        if (!pre_perm && cur && cur->op == GGML_OP_CONT && cur->src[0] && cur->src[0]->op == GGML_OP_PERMUTE) {
            const ggml_tensor* pm = cur->src[0];
            if (op_param_i32(pm, 0) == 0 && op_param_i32(pm, 1) == 2 &&
                op_param_i32(pm, 2) == 1 && op_param_i32(pm, 3) == 3 &&
                pm->src[0] && uses[cur] == 1 && uses[pm] == 1) {
                int ci = -1, pi = -1;
                if (is_unclaimed_node(cur, ci) && is_unclaimed_node(pm, pi)) {
                    owned.push_back(ci);
                    owned.push_back(pi);
                    pre_perm = pm->src[0];
                }
            }
        } else if (!pre_perm && cur && cur->op == GGML_OP_PERMUTE &&
                   op_param_i32(cur, 0) == 0 && op_param_i32(cur, 1) == 2 &&
                   op_param_i32(cur, 2) == 1 && op_param_i32(cur, 3) == 3 &&
                   cur->src[0] && uses[cur] == 1) {
            int pi = -1;
            if (is_unclaimed_node(cur, pi)) {
                owned.push_back(pi);
                pre_perm = cur->src[0];
            }
        }

        if (!pre_perm) return; // Keep raw head-major fallback!

        // Optional anti-overflow SCALE right before PERMUTE (V branch in Z-Image: CONT -> SCALE(1/128) -> PERMUTE)
        if (allow_scale && tr.absorbed_scale == 1.0f && pre_perm->op == GGML_OP_SCALE && pre_perm->src[0] &&
            op_param_f32(pre_perm, 1) == 0.0f && take_if_exclusive(pre_perm)) {
            tr.absorbed_scale = op_param_f32(pre_perm, 0);
            pre_perm = pre_perm->src[0];
        }

        // 5. Optional per-head QK-RMSNorm: weighted (RMS_NORM -> MUL(w [D])) OR unweighted (RMS_NORM)
        // Note: partial PE RoPE slices pre_perm into two exclusive views (rot + tail), so its use count is 2.
        const int expected_pre_perm_uses = rope_unwrapped_to_token_major ? 2 : 1;
        if (allow_rope_norm && pre_perm->op == GGML_OP_MUL && pre_perm->src[0] && pre_perm->src[1] &&
            pre_perm->src[0]->op == GGML_OP_RMS_NORM && pre_perm->src[0]->src[0] &&
            pre_perm->src[1]->ne[0] == static_cast<int64_t>(D) && ggml_nrows(pre_perm->src[1]) == 1 &&
            pre_perm->src[1]->type == GGML_TYPE_F32) {
            int mi = -1, ni = -1;
            if (is_unclaimed_node(pre_perm, mi) && is_unclaimed_node(pre_perm->src[0], ni) &&
                uses[pre_perm] == expected_pre_perm_uses && uses[pre_perm->src[0]] == 1) {
                owned.push_back(mi);
                owned.push_back(ni);
                tr.has_norm = true;
                tr.has_norm_weight = true;
                tr.norm_eps = op_param_f32(pre_perm->src[0], 0);
                if (tr.norm_eps <= 0.0f) tr.norm_eps = 1e-6f;
                tr.norm_w = pre_perm->src[1];
                pre_perm = pre_perm->src[0]->src[0];
            }
        } else if (allow_rope_norm && pre_perm->op == GGML_OP_RMS_NORM && pre_perm->src[0]) {
            int ni = -1;
            if (is_unclaimed_node(pre_perm, ni) && uses[pre_perm] == expected_pre_perm_uses) {
                owned.push_back(ni);
                tr.has_norm = true;
                tr.has_norm_weight = false;
                tr.norm_eps = op_param_f32(pre_perm, 0);
                if (tr.norm_eps <= 0.0f) tr.norm_eps = 1e-6f;
                tr.norm_w = nullptr;
                pre_perm = pre_perm->src[0];
            }
        }

        // 6. Optional CONT after strided QKV VIEW (V branch in Z-Image: VIEW([128,30,S]) -> CONT)
        const int expected_src_uses = (!tr.has_norm && rope_unwrapped_to_token_major) ? 2 : 1;
        if (pre_perm->op == GGML_OP_CONT && pre_perm->src[0] && pre_perm->src[0]->op == GGML_OP_VIEW) {
            int ci = -1;
            if (is_unclaimed_node(pre_perm, ci) && uses[pre_perm] == expected_src_uses) {
                owned.push_back(ci);
                pre_perm = pre_perm->src[0];
            }
        }

        // 7a. Strided slice VIEW([D, H, S, B], off) of packed QKV (contiguous-per-part OR head-interleaved [3*D, H, S, B])
        if (pre_perm->op == GGML_OP_VIEW && pre_perm->src[0] &&
            (pre_perm->ne[3] == 1 || pre_perm->nb[3] == static_cast<size_t>(pre_perm->ne[2]) * pre_perm->nb[2]) &&
            pre_perm->nb[0] == sizeof(float) &&
            (pre_perm->nb[1] % sizeof(float)) == 0 && pre_perm->nb[1] >= static_cast<size_t>(D) * sizeof(float) &&
            (pre_perm->nb[2] % sizeof(float)) == 0 && (pre_perm->view_offs % sizeof(float)) == 0) {
            const ggml_tensor* qkv_base = pre_perm->src[0];
            const ggml_tensor* qkv_src = (qkv_base->op == GGML_OP_RESHAPE && qkv_base->src[0]) ? qkv_base->src[0] : qkv_base;
            if (qkv_src->type == GGML_TYPE_F32 && ggml_is_contiguous(qkv_src)) {
                int vi = -1;
                if (is_unclaimed_node(pre_perm, vi) && uses[pre_perm] == expected_src_uses) owned.push_back(vi);
                tr.src_tensor = qkv_src;
                tr.direct_token_major = true;
                tr.batch = static_cast<uint32_t>(pre_perm->ne[3]);
                tr.n_heads = static_cast<uint32_t>(pre_perm->ne[1]);
                tr.seq = static_cast<uint32_t>(pre_perm->ne[2]);
                tr.row_stride = static_cast<uint32_t>(pre_perm->nb[2] / sizeof(float));
                tr.head_stride = static_cast<uint32_t>(pre_perm->nb[1] / sizeof(float));
                tr.col_offset = static_cast<uint32_t>(pre_perm->view_offs / sizeof(float));
                tr.owned = std::move(owned);
                return;
            }
        }

        // 7b. Contiguous RESHAPE([D, H, S, B]) of token-major [H*D, S, B, 1] (SD 1.5 Self/Cross-Attn!)
        if (pre_perm->op == GGML_OP_RESHAPE && pre_perm->src[0] &&
            pre_perm->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(pre_perm->src[0]) &&
            pre_perm->ne[0] == static_cast<int64_t>(D) &&
            pre_perm->ne[1] * pre_perm->ne[3] == static_cast<int64_t>(root->ne[2]) * root->ne[3]) {
            int ri = -1;
            if (is_unclaimed_node(pre_perm, ri) && uses[pre_perm] == expected_src_uses) owned.push_back(ri);
            tr.src_tensor = pre_perm->src[0];
            tr.direct_token_major = true;
            tr.batch = static_cast<uint32_t>(pre_perm->ne[3]);
            tr.n_heads = static_cast<uint32_t>(pre_perm->ne[1]);
            tr.seq = static_cast<uint32_t>(pre_perm->ne[2]);
            tr.row_stride = tr.n_heads * D;
            tr.col_offset = 0u;
            tr.owned = std::move(owned);
            return;
        }
    };

    AttnBranchTrace tq, tk, tv;
    trace_branch(n->src[0], /*allow_scale=*/false, /*allow_rope_norm=*/true, tq);
    trace_branch(n->src[1], /*allow_scale=*/true, /*allow_rope_norm=*/true, tk);
    trace_branch(n->src[2], /*allow_scale=*/true, /*allow_rope_norm=*/false, tv);

    // Check optional post-FA SCALE(s_out) and output un-interleave VIEW->CONT->RESHAPE
    const ggml_tensor* out_cur = n;
    int out_idx = i;
    std::vector<int> post_owned;
    float post_scale = 1.0f;

    int next_i = find_single_consumer(out_cur, out_idx);
    if (next_i >= 0) {
        const ggml_tensor* sn = ggml_graph_node(cgraph, next_i);
        if (sn->op == GGML_OP_SCALE && sn->src[0] == out_cur && op_param_f32(sn, 1) == 0.0f) {
            post_scale = op_param_f32(sn, 0);
            post_owned.push_back(next_i);
            out_cur = sn;
            out_idx = next_i;
            next_i = find_single_consumer(out_cur, out_idx);
        }
    }

    // Verify full direct-token-major compatibility across Q, K, V, and Output!
    bool direct_ok = tq.direct_token_major && tk.direct_token_major && tv.direct_token_major &&
                     tq.batch == tk.batch && tq.batch == tv.batch &&
                     tq.has_norm == tk.has_norm &&
                     tq.has_norm_weight == tk.has_norm_weight &&
                     tq.has_rope == tk.has_rope &&
                     (!tq.has_rope || (tq.pe_leaf == tk.pe_leaf && tq.pe_tok_offset == tk.pe_tok_offset &&
                                       tq.rot_dim == tk.rot_dim && tq.rope_interleaved == tk.rope_interleaved)) &&
                     (tq.n_heads % tk.n_heads) == 0 && tk.n_heads == tv.n_heads &&
                     std::fabs(tv.absorbed_scale * post_scale - 1.0f) < 1e-4f;

    // When B > 1 (SD 1.5 CFG batching), output MUST be un-interleaved via VIEW([D, H, S, B]) -> CONT -> RESHAPE([H*D, S, B])
    // so our direct token-major B-loop writes the exact memory layout expected by downstream Linear2D!
    if (direct_ok && tq.batch > 1u) {
        bool out_unwrapped = false;
        if (next_i >= 0) {
            const ggml_tensor* vw = ggml_graph_node(cgraph, next_i);
            if (vw->op == GGML_OP_VIEW && vw->src[0] == out_cur &&
                vw->ne[0] == static_cast<int64_t>(D) && vw->ne[1] == static_cast<int64_t>(tq.n_heads) &&
                vw->ne[2] == static_cast<int64_t>(S_q) && vw->ne[3] == static_cast<int64_t>(tq.batch) &&
                vw->view_offs == 0 &&
                vw->nb[0] == sizeof(float) &&
                vw->nb[1] == static_cast<size_t>(D) * sizeof(float) &&
                vw->nb[2] == static_cast<size_t>(tq.n_heads * tq.batch * D) * sizeof(float) &&
                vw->nb[3] == static_cast<size_t>(tq.n_heads * D) * sizeof(float)) {
                int cont_i = find_single_consumer(vw, next_i);
                if (cont_i >= 0 && ggml_graph_node(cgraph, cont_i)->op == GGML_OP_CONT) {
                    const ggml_tensor* cnt = ggml_graph_node(cgraph, cont_i);
                    post_owned.push_back(next_i);
                    post_owned.push_back(cont_i);
                    out_cur = cnt;
                    out_idx = cont_i;
                    int rsh_i = find_single_consumer(cnt, cont_i);
                    if (rsh_i >= 0 && ggml_graph_node(cgraph, rsh_i)->op == GGML_OP_RESHAPE) {
                        const ggml_tensor* rsh = ggml_graph_node(cgraph, rsh_i);
                        if (rsh->ne[0] == static_cast<int64_t>(tq.n_heads * D) &&
                            rsh->ne[1] == static_cast<int64_t>(S_q) &&
                            rsh->ne[2] == static_cast<int64_t>(tq.batch)) {
                            post_owned.push_back(rsh_i);
                            out_cur = rsh;
                            out_idx = rsh_i;
                        }
                    }
                    out_unwrapped = true;
                }
            }
        }
        if (!out_unwrapped) direct_ok = false;
    } else if (direct_ok && tq.batch == 1u) {
        // Absorb trivial contiguous VIEW([D, H, S, 1]) -> RESHAPE([H*D, S, 1, 1]) after FA/SCALE
        if (next_i >= 0) {
            const ggml_tensor* vw = ggml_graph_node(cgraph, next_i);
            if (vw->op == GGML_OP_VIEW && vw->src[0] == out_cur && ggml_is_contiguous(vw) &&
                vw->view_offs == 0 && ggml_nelements(vw) == ggml_nelements(out_cur)) {
                post_owned.push_back(next_i);
                out_cur = vw;
                out_idx = next_i;
                int rsh_i = find_single_consumer(vw, next_i);
                if (rsh_i >= 0 && ggml_graph_node(cgraph, rsh_i)->op == GGML_OP_RESHAPE &&
                    ggml_nelements(ggml_graph_node(cgraph, rsh_i)) == ggml_nelements(out_cur)) {
                    post_owned.push_back(rsh_i);
                    out_cur = ggml_graph_node(cgraph, rsh_i);
                    out_idx = rsh_i;
                }
            }
        }
    }

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::JointAttention;
    seg.attn_mask = n->src[3];
    if (direct_ok) {
        std::vector<int> owned{i};
        owned.insert(owned.end(), tq.owned.begin(), tq.owned.end());
        owned.insert(owned.end(), tk.owned.begin(), tk.owned.end());
        owned.insert(owned.end(), tv.owned.begin(), tv.owned.end());
        owned.insert(owned.end(), post_owned.begin(), post_owned.end());
        // If Q, K, V all came from the same packed QKV RESHAPE([D, H_total, S, 1]), claim that RESHAPE too if exclusive
        if (tq.src_tensor == tk.src_tensor && tq.src_tensor == tv.src_tensor &&
            n->src[0] && tq.row_stride > tq.n_heads * D) {
            // Find the shared RESHAPE node if present
            for (int oi : owned) {
                const ggml_tensor* on = ggml_graph_node(cgraph, oi);
                if (on->op == GGML_OP_VIEW && on->src[0] && on->src[0]->op == GGML_OP_RESHAPE &&
                    on->src[0]->src[0] == tq.src_tensor) {
                    int rsh_i = -1;
                    if (is_unclaimed_node(on->src[0], rsh_i) && uses[on->src[0]] == 3) {
                        owned.push_back(rsh_i);
                    }
                    break;
                }
            }
        }
        // Also claim shared PE VIEW->CONT / PERMUTE->CONT->VIEW if all its uses are inside owned!
        if (tq.has_rope && tq.pe_leaf) {
            const uint32_t half_r = (tq.rot_dim ? tq.rot_dim : D) / 2u;
            std::unordered_set<int> own_set(owned.begin(), owned.end());
            for (int pass = 0; pass < 3; ++pass) {
                for (int j = 0; j < n_nodes; ++j) {
                    if (own_set.count(j) || claimed[static_cast<size_t>(j)]) continue;
                    const ggml_tensor* cand = ggml_graph_node(cgraph, j);
                    const bool is_pe_helper =
                        ((cand->op == GGML_OP_CONT || cand->op == GGML_OP_VIEW || cand->op == GGML_OP_PERMUTE) &&
                         ((cand->ne[0] == 2 && cand->ne[1] == 2 && cand->ne[2] == static_cast<int64_t>(half_r)) ||
                          (cand->ne[0] == static_cast<int64_t>(half_r) && cand->ne[1] == static_cast<int64_t>(S_q)) ||
                          cand->src[0] == tq.pe_leaf));
                    if (!is_pe_helper || cand == tq.pe_leaf) continue;
                    int total_u = uses[cand];
                    int inside_u = 0;
                    for (int oi : owned) {
                        const ggml_tensor* on = ggml_graph_node(cgraph, oi);
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (on->src[s] == cand) inside_u++;
                        }
                    }
                    if (total_u > 0 && inside_u == total_u) {
                        owned.push_back(j);
                        own_set.insert(j);
                    }
                }
            }
        }

        seg.output = out_cur;
        seg.attn_q = tq.src_tensor;
        seg.attn_k = tk.src_tensor;
        seg.attn_v = tv.src_tensor;
        seg.attn_scale = raw_scale * tk.absorbed_scale;
        seg.attn_direct_token_major = true;
        seg.attn_batch = tq.batch;
        seg.attn_n_heads = tq.n_heads;
        seg.attn_n_kv_heads = tk.n_heads;
        seg.attn_head_dim = D;
        seg.attn_s_q = S_q;
        seg.attn_s_kv = S_kv;
        seg.attn_q_row_stride = tq.row_stride;
        seg.attn_k_row_stride = tk.row_stride;
        seg.attn_v_row_stride = tv.row_stride;
        seg.attn_q_head_stride = tq.head_stride;
        seg.attn_k_head_stride = tk.head_stride;
        seg.attn_v_head_stride = tv.head_stride;
        seg.attn_q_col_offset = tq.col_offset;
        seg.attn_k_col_offset = tk.col_offset;
        seg.attn_v_col_offset = tv.col_offset;
        seg.attn_has_qk_norm = tq.has_norm;
        seg.attn_has_qk_norm_weight = tq.has_norm_weight;
        seg.attn_qk_norm_eps = tq.norm_eps;
        seg.attn_q_norm_w = tq.norm_w;
        seg.attn_k_norm_w = tk.norm_w;
        seg.attn_apply_rope = tq.has_rope;
        seg.attn_rope_interleaved = tq.rope_interleaved;
        seg.attn_rot_dim = tq.rot_dim;
        seg.attn_pe = tq.pe_leaf;
        seg.attn_pe_tok_offset = tq.pe_tok_offset;
        claim(seg, owned);
    } else {
        // Generic raw head-major FLASH_ATTN_EXT (e.g. VAE AttnBlock or standalone test)
        seg.output = n;
        seg.attn_q = n->src[0];
        seg.attn_k = n->src[1];
        seg.attn_v = n->src[2];
        seg.attn_scale = raw_scale;
        seg.attn_direct_token_major = false;
        seg.attn_batch = B_raw;
        seg.attn_n_heads = H_q_raw;
        seg.attn_n_kv_heads = H_kv_raw;
        seg.attn_head_dim = D;
        seg.attn_s_q = S_q;
        seg.attn_s_kv = S_kv;
        std::vector<int> owned{i};
        claim(seg, owned);
    }
}

bool SegmentPlanner::merge_all(std::vector<SdGraphSegment>& out) {
    std::unordered_map<const ggml_tensor*, size_t> seg_by_out;
    for (size_t s = 0; s < raw_segs.size(); ++s) {
        seg_by_out[raw_segs[s].output] = s;
    }
    std::vector<uint8_t> merged(raw_segs.size(), 0u);

    auto append_owned_sorted = [](std::vector<int>& dst, const std::vector<int>& src) {
        dst.insert(dst.end(), src.begin(), src.end());
    };
    auto finalize_owned = [](SdGraphSegment& seg) {
        std::sort(seg.owned_nodes.begin(), seg.owned_nodes.end());
        seg.owned_nodes.erase(std::unique(seg.owned_nodes.begin(), seg.owned_nodes.end()), seg.owned_nodes.end());
        seg.last_node_idx = seg.owned_nodes.back();
    };
    // Verify that deferring all nodes in `cand_owned` to `cand_owned.back()` is safe against
    // any intervening unowned node `k` (both topological consumer inversions and ggml_gallocr
    // buffer reuse clobbering an external input before the merged segment executes).
    auto is_merge_safe = [&](const std::vector<int>& cand_owned, const ggml_tensor* seg_out) -> bool {
        if (cand_owned.size() <= 1) return true;
        std::vector<int> sorted = cand_owned;
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        const int first = sorted.front();
        const int last = sorted.back();
        if (last - first + 1 == static_cast<int>(sorted.size())) return true; // Contiguous: zero intervening nodes

        std::unordered_set<int> own_set(sorted.begin(), sorted.end());
        std::unordered_set<const ggml_tensor*> own_ptrs;
        struct ExtInput {
            const ggml_tensor* tensor;
            const ggml_tensor* base;
            int prod_idx;
        };
        std::vector<ExtInput> ext_inputs;
        own_ptrs.reserve(sorted.size() * 2u);
        for (int oi : sorted) own_ptrs.insert(ggml_graph_node(cgraph, oi));
        for (int oi : sorted) {
            const ggml_tensor* on = ggml_graph_node(cgraph, oi);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor* src = on->src[s];
                if (!src || own_ptrs.count(src)) continue;
                if (src->buffer && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) continue;
                const ggml_tensor* base = src;
                while (base->view_src) base = base->view_src;
                int pidx = std::max(node_index(src), node_index(base));
                ext_inputs.push_back({src, base, pidx});
            }
        }

        for (int k = first + 1; k < last; ++k) {
            if (own_set.count(k)) continue;
            const ggml_tensor* kn = ggml_graph_node(cgraph, k);
            // 1. No intervening node may read an internal (non-output) node of the merged segment.
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor* src = kn->src[s];
                if (src && src != seg_out && own_ptrs.count(src)) return false;
            }
            // 2. Skip pure metadata views that do not write memory.
            if (kn->op == GGML_OP_NONE || kn->op == GGML_OP_VIEW || kn->op == GGML_OP_RESHAPE ||
                kn->op == GGML_OP_PERMUTE || kn->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            // 3. No intervening compute node executing AFTER an external input's producer may
            //    overwrite that external input's GGML buffer.
            if (!kn->data) continue;
            const uintptr_t k_lo = reinterpret_cast<uintptr_t>(kn->data);
            const uintptr_t k_hi = k_lo + ggml_nbytes(kn);
            for (const auto& ext : ext_inputs) {
                if (kn == ext.tensor || kn == ext.base || k <= ext.prod_idx) continue;
                const ggml_tensor* inp = ext.tensor;
                if (!inp->data) continue;
                if (kn->buffer && inp->buffer && kn->buffer != inp->buffer) continue;
                const uintptr_t i_lo = reinterpret_cast<uintptr_t>(inp->data);
                const uintptr_t i_hi = i_lo + ggml_nbytes(inp);
                if (k_lo < i_hi && i_lo < k_hi) return false;
            }
        }
        return true;
    };

    // 1. Merge FusedResNet2D (GN1+SiLU -> Conv1 [+temb] -> GN2+SiLU -> Conv2 + skip/shortcut)
    for (size_t s2 = 0; s2 < raw_segs.size(); ++s2) {
        if (merged[s2] || raw_segs[s2].kind != SdGraphSegment::Kind::FusedConv2D) continue;
        const auto& c2 = raw_segs[s2];
        if (c2.act != DiffusionActKind::None || c2.sh != 1 || c2.sw != 1 || c2.ph != 1 || c2.pw != 1 ||
            c2.dh != 1 || c2.dw != 1 || c2.weight->ne[0] != 3 || c2.weight->ne[1] != 3 ||
            c2.input->ne[3] < 1) continue;
        const int64_t batch_n = c2.input->ne[3];

        auto it_gn2 = seg_by_out.find(c2.input);
        if (it_gn2 == seg_by_out.end() || merged[it_gn2->second]) continue;
        const size_t s_gn2 = it_gn2->second;
        const auto& gn2 = raw_segs[s_gn2];
        if (gn2.kind != SdGraphSegment::Kind::FusedGroupNorm2D || gn2.act != DiffusionActKind::Silu ||
            uses[gn2.output] != 1) continue;

        const ggml_tensor* c1_out = gn2.input;
        const ggml_tensor* temb_t = nullptr;
        int temb_add_idx = -1;
        if (gn2.input->op == GGML_OP_ADD && uses[gn2.input] == 1) {
            auto ait = idx_of.find(gn2.input);
            if (ait != idx_of.end() && !claimed[static_cast<size_t>(ait->second)]) {
                const ggml_tensor* a0 = gn2.input->src[0];
                const ggml_tensor* a1 = gn2.input->src[1];
                if (seg_by_out.count(a0) && is_temb_channel_broadcast(a1, c2.weight->ne[3], batch_n)) {
                    c1_out = a0;
                    temb_t = peel_reshape_view(a1);
                    temb_add_idx = ait->second;
                } else if (seg_by_out.count(a1) && is_temb_channel_broadcast(a0, c2.weight->ne[3], batch_n)) {
                    c1_out = a1;
                    temb_t = peel_reshape_view(a0);
                    temb_add_idx = ait->second;
                }
            }
        }

        auto it_c1 = seg_by_out.find(c1_out);
        if (it_c1 == seg_by_out.end() || merged[it_c1->second]) continue;
        const size_t s_c1 = it_c1->second;
        const auto& c1 = raw_segs[s_c1];
        if (c1.kind != SdGraphSegment::Kind::FusedConv2D || c1.act != DiffusionActKind::None ||
            c1.sh != 1 || c1.sw != 1 || c1.ph != 1 || c1.pw != 1 || c1.dh != 1 || c1.dw != 1 ||
            c1.weight->ne[0] != 3 || c1.weight->ne[1] != 3 || c1.input->ne[3] != batch_n ||
            uses[c1.output] != 1) continue;

        auto it_gn1 = seg_by_out.find(c1.input);
        if (it_gn1 == seg_by_out.end() || merged[it_gn1->second]) continue;
        const size_t s_gn1 = it_gn1->second;
        const auto& gn1 = raw_segs[s_gn1];
        if (gn1.kind != SdGraphSegment::Kind::FusedGroupNorm2D || gn1.act != DiffusionActKind::Silu ||
            gn1.input->ne[3] != batch_n || uses[gn1.output] != 1) continue;

        const uint32_t IC = static_cast<uint32_t>(gn1.input->ne[2]);
        const uint32_t OC = static_cast<uint32_t>(c2.weight->ne[3]);
        if ((IC % 16u) != 0 || (OC % 16u) != 0) continue;

        // Note: Elementwise2D may have claimed the residual ADD; allow matching either an unclaimed
        // ADD node or a standalone Elementwise2D(Add) segment!
        const ggml_tensor* res_add = nullptr;
        int res_add_idx = -1;
        size_t s_res_add = raw_segs.size();
        for (size_t sr = 0; sr < raw_segs.size(); ++sr) {
            if (!merged[sr] && raw_segs[sr].kind == SdGraphSegment::Kind::Elementwise2D &&
                raw_segs[sr].elem_kind == SdGraphSegment::ElemKind::Add &&
                (raw_segs[sr].input == c2.output || raw_segs[sr].elem_b == c2.output)) {
                s_res_add = sr;
                res_add = raw_segs[sr].output;
                break;
            }
        }
        if (!res_add) {
            res_add_idx = find_single_consumer(c2.output, c2.last_node_idx);
            if (res_add_idx < 0 || claimed[static_cast<size_t>(res_add_idx)]) continue;
            res_add = ggml_graph_node(cgraph, res_add_idx);
            if (res_add->op != GGML_OP_ADD) continue;
        }
        const ggml_tensor* skip_in = (res_add->src[0] == c2.output) ? res_add->src[1] : res_add->src[0];

        const ggml_tensor* sc_w = nullptr;
        const ggml_tensor* sc_b = nullptr;
        size_t s_sc = raw_segs.size();
        if (skip_in == gn1.input) {
            if (IC != OC) continue;
        } else {
            auto it_sc = seg_by_out.find(skip_in);
            if (it_sc == seg_by_out.end() || merged[it_sc->second]) continue;
            const auto& sc = raw_segs[it_sc->second];
            if (sc.kind != SdGraphSegment::Kind::FusedConv2D || sc.input != gn1.input ||
                sc.act != DiffusionActKind::None || sc.weight->ne[0] != 1 || sc.weight->ne[1] != 1 ||
                sc.sh != 1 || sc.sw != 1 || sc.ph != 0 || sc.pw != 0 || uses[sc.output] != 1) {
                continue;
            }
            s_sc = it_sc->second;
            sc_w = sc.weight;
            sc_b = sc.bias;
        }

        SdGraphSegment rn;
        rn.kind = SdGraphSegment::Kind::FusedResNet2D;
        rn.input = gn1.input;
        rn.output = res_add;
        rn.rn_gn1_w = gn1.gn_gamma;
        rn.rn_gn1_b = gn1.gn_beta;
        rn.rn_gn1_groups = gn1.num_groups;
        rn.rn_gn1_eps = gn1.eps;
        rn.rn_c1_w = c1.weight;
        rn.rn_c1_b = c1.bias;
        rn.rn_temb = temb_t;
        rn.rn_gn2_w = gn2.gn_gamma;
        rn.rn_gn2_b = gn2.gn_beta;
        rn.rn_gn2_groups = gn2.num_groups;
        rn.rn_gn2_eps = gn2.eps;
        rn.rn_c2_w = c2.weight;
        rn.rn_c2_b = c2.bias;
        rn.rn_sc_w = sc_w;
        rn.rn_sc_b = sc_b;

        append_owned_sorted(rn.owned_nodes, gn1.owned_nodes);
        append_owned_sorted(rn.owned_nodes, c1.owned_nodes);
        if (temb_add_idx >= 0) rn.owned_nodes.push_back(temb_add_idx);
        append_owned_sorted(rn.owned_nodes, gn2.owned_nodes);
        append_owned_sorted(rn.owned_nodes, c2.owned_nodes);
        if (s_sc < raw_segs.size()) append_owned_sorted(rn.owned_nodes, raw_segs[s_sc].owned_nodes);
        if (s_res_add < raw_segs.size()) {
            append_owned_sorted(rn.owned_nodes, raw_segs[s_res_add].owned_nodes);
        } else {
            rn.owned_nodes.push_back(res_add_idx);
        }
        if (!is_merge_safe(rn.owned_nodes, rn.output)) continue;
        finalize_owned(rn);

        if (s_res_add < raw_segs.size()) merged[s_res_add] = 1u;
        merged[s_gn1] = merged[s_c1] = merged[s_gn2] = merged[s2] = 1u;
        if (s_sc < raw_segs.size()) merged[s_sc] = 1u;
        out.push_back(std::move(rn));
    }

    // 2. Merge Transformer/DiT block-level composites:
    //    2a. [AdaLNZero +] Dual DQ2 Linear(W1, W3) + Glu2D (SwiGLU/GeGLU) -> 1 launch, in-LMEM!
    for (size_t sg = 0; sg < raw_segs.size(); ++sg) {
        if (merged[sg] || raw_segs[sg].kind != SdGraphSegment::Kind::Glu2D) continue;
        const auto& glu = raw_segs[sg];
        if (glu.glu_up_input) {
            auto it_g = seg_by_out.find(glu.input);
            auto it_u = seg_by_out.find(glu.glu_up_input);
            if (it_g != seg_by_out.end() && it_u != seg_by_out.end() &&
                !merged[it_g->second] && !merged[it_u->second] && it_g->second != it_u->second) {
                const auto& lg = raw_segs[it_g->second];
                const auto& lu = raw_segs[it_u->second];
                if (lg.kind == SdGraphSegment::Kind::Linear2D && lu.kind == SdGraphSegment::Kind::Linear2D &&
                    lg.input == lu.input && !lg.bias && !lu.bias &&
                    uses[lg.output] == 1 && uses[lu.output] == 1 &&
                    is_repackable_weight(lg.weight) && is_repackable_weight(lu.weight) &&
                    lg.weight->ne[0] == lu.weight->ne[0] && lg.weight->ne[1] == lu.weight->ne[1] &&
                    (lg.weight->ne[1] % 64) == 0) {
                    SdGraphSegment f;
                    f.kind = SdGraphSegment::Kind::FusedDualLinearGlu;
                    f.input = lg.input;
                    f.output = glu.output;
                    f.weight = lg.weight;
                    f.weight2 = lu.weight;
                    f.glu_act = glu.glu_act;
                    append_owned_sorted(f.owned_nodes, lg.owned_nodes);
                    append_owned_sorted(f.owned_nodes, lu.owned_nodes);
                    append_owned_sorted(f.owned_nodes, glu.owned_nodes);
                    if (!is_merge_safe(f.owned_nodes, f.output)) continue;
                    merged[it_g->second] = merged[it_u->second] = merged[sg] = 1u;

                    // Also absorb feeding AdaLNZero if its ONLY 2 consumers are lg and lu!
                    auto it_a = seg_by_out.find(lg.input);
                    if (it_a != seg_by_out.end() && !merged[it_a->second] &&
                        raw_segs[it_a->second].kind == SdGraphSegment::Kind::AdaLNZero &&
                        uses[raw_segs[it_a->second].output] == 2) {
                        const auto& ad = raw_segs[it_a->second];
                        std::vector<int> cand_owned = f.owned_nodes;
                        append_owned_sorted(cand_owned, ad.owned_nodes);
                        if (is_merge_safe(cand_owned, f.output)) {
                            f.kind = SdGraphSegment::Kind::FusedAdaLnDualLinearGlu;
                            f.input = ad.input;
                            f.adaln_rms = ad.adaln_rms;
                            f.eps = ad.eps;
                            f.adaln_norm_w = ad.adaln_norm_w;
                            f.adaln_norm_b = ad.adaln_norm_b;
                            f.adaln_scale = ad.adaln_scale;
                            f.adaln_shift = ad.adaln_shift;
                            f.owned_nodes = std::move(cand_owned);
                            merged[it_a->second] = 1u;
                        }
                    }
                    finalize_owned(f);
                    out.push_back(std::move(f));
                    continue;
                }
            }
        } else {
            // 2b. Linear2D (+bias) + Split-GLU (SD 1.5 FFN GEGLU) -> 1 launch!
            auto it_l = seg_by_out.find(glu.input);
            if (it_l != seg_by_out.end() && !merged[it_l->second] &&
                raw_segs[it_l->second].kind == SdGraphSegment::Kind::Linear2D &&
                uses[raw_segs[it_l->second].output] == 1) {
                const auto& lin = raw_segs[it_l->second];
                SdGraphSegment f;
                f.kind = SdGraphSegment::Kind::FusedLinearGlu;
                f.input = lin.input;
                f.output = glu.output;
                f.weight = lin.weight;
                f.bias = lin.bias;
                f.glu_act = glu.glu_act;
                f.glu_swapped = glu.glu_swapped;
                append_owned_sorted(f.owned_nodes, lin.owned_nodes);
                append_owned_sorted(f.owned_nodes, glu.owned_nodes);
                if (!is_merge_safe(f.owned_nodes, f.output)) continue;
                finalize_owned(f);
                merged[it_l->second] = merged[sg] = 1u;
                out.push_back(std::move(f));
            }
        }
    }

    // 2c. Linear2D + Norm2D(RMS) + GatedResidual (Z-Image Out/W2 post-norm + tanh gate) -> 1 launch!
    for (size_t sgr = 0; sgr < raw_segs.size(); ++sgr) {
        if (merged[sgr] || raw_segs[sgr].kind != SdGraphSegment::Kind::GatedResidual) continue;
        const auto& gr = raw_segs[sgr];
        auto it_n = seg_by_out.find(gr.input);
        if (it_n == seg_by_out.end() || merged[it_n->second]) continue;
        const auto& nm = raw_segs[it_n->second];
        if (nm.kind != SdGraphSegment::Kind::Norm2D || !nm.norm_rms || uses[nm.output] != 1) continue;
        auto it_l = seg_by_out.find(nm.input);
        if (it_l == seg_by_out.end() || merged[it_l->second]) continue;
        const auto& lin = raw_segs[it_l->second];
        if (lin.kind != SdGraphSegment::Kind::Linear2D || uses[lin.output] != 1) continue;

        SdGraphSegment f;
        f.kind = SdGraphSegment::Kind::FusedLinearNormGatedRes;
        f.input = lin.input;
        f.output = gr.output;
        f.weight = lin.weight;
        f.bias = lin.bias;
        f.norm_rms = true;
        f.eps = nm.eps;
        f.norm_w = nm.norm_w;
        f.gres_residual = gr.gres_residual;
        f.gres_gate = gr.gres_gate;
        f.gres_tanh = gr.gres_tanh;
        append_owned_sorted(f.owned_nodes, lin.owned_nodes);
        append_owned_sorted(f.owned_nodes, nm.owned_nodes);
        append_owned_sorted(f.owned_nodes, gr.owned_nodes);
        if (!is_merge_safe(f.owned_nodes, f.output)) continue;
        finalize_owned(f);
        merged[it_l->second] = merged[it_n->second] = merged[sgr] = 1u;
        out.push_back(std::move(f));
    }

    // 2d. AdaLNZero + Linear2D (Z-Image AdaLN + QKV) -> 1 launch!
    for (size_t sl = 0; sl < raw_segs.size(); ++sl) {
        if (merged[sl] || raw_segs[sl].kind != SdGraphSegment::Kind::Linear2D) continue;
        const auto& lin = raw_segs[sl];
        auto it_a = seg_by_out.find(lin.input);
        if (it_a == seg_by_out.end() || merged[it_a->second]) continue;
        const auto& ad = raw_segs[it_a->second];
        if (ad.kind != SdGraphSegment::Kind::AdaLNZero || uses[ad.output] != 1) continue;

        SdGraphSegment f;
        f.kind = SdGraphSegment::Kind::FusedAdaLnLinear;
        f.input = ad.input;
        f.output = lin.output;
        f.weight = lin.weight;
        f.bias = lin.bias;
        f.adaln_rms = ad.adaln_rms;
        f.eps = ad.eps;
        f.adaln_norm_w = ad.adaln_norm_w;
        f.adaln_norm_b = ad.adaln_norm_b;
        f.adaln_scale = ad.adaln_scale;
        f.adaln_shift = ad.adaln_shift;
        append_owned_sorted(f.owned_nodes, ad.owned_nodes);
        append_owned_sorted(f.owned_nodes, lin.owned_nodes);
        if (!is_merge_safe(f.owned_nodes, f.output)) continue;
        finalize_owned(f);
        merged[it_a->second] = merged[sl] = 1u;
        out.push_back(std::move(f));
    }

    // 2e. Linear2D (+bias) + same-shape Elementwise2D(Add) -> 1 launch!
    for (size_t se = 0; se < raw_segs.size(); ++se) {
        if (merged[se] || raw_segs[se].kind != SdGraphSegment::Kind::Elementwise2D ||
            raw_segs[se].elem_kind != SdGraphSegment::ElemKind::Add ||
            !ggml_are_same_shape(raw_segs[se].input, raw_segs[se].elem_b)) {
            continue;
        }
        const auto& add = raw_segs[se];
        size_t s_lin = raw_segs.size();
        const ggml_tensor* res_t = nullptr;
        auto try_side = [&](const ggml_tensor* cand, const ggml_tensor* other) {
            auto it = seg_by_out.find(cand);
            if (it != seg_by_out.end() && !merged[it->second] &&
                raw_segs[it->second].kind == SdGraphSegment::Kind::Linear2D &&
                uses[raw_segs[it->second].output] == 1) {
                s_lin = it->second;
                res_t = other;
            }
        };
        try_side(add.input, add.elem_b);
        if (s_lin == raw_segs.size()) try_side(add.elem_b, add.input);
        if (s_lin == raw_segs.size()) continue;

        const auto& lin = raw_segs[s_lin];
        SdGraphSegment f;
        f.kind = SdGraphSegment::Kind::FusedLinearResidual;
        f.input = lin.input;
        f.output = add.output;
        f.weight = lin.weight;
        f.bias = lin.bias;
        f.lin_residual = res_t;
        append_owned_sorted(f.owned_nodes, lin.owned_nodes);
        append_owned_sorted(f.owned_nodes, add.owned_nodes);
        if (!is_merge_safe(f.owned_nodes, f.output)) continue;
        finalize_owned(f);
        merged[s_lin] = merged[se] = 1u;
        out.push_back(std::move(f));
    }

    for (size_t s = 0; s < raw_segs.size(); ++s) {
        if (!merged[s]) out.push_back(std::move(raw_segs[s]));
    }
    return !out.empty();
}

} // namespace cv84x6::backend::sd_exec
