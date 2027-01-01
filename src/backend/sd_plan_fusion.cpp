#include "sd_plan_internal.hpp"
#include "tensor.hpp"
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

bool SegmentPlanner::try_match_pe_rope(const ggml_tensor* root, PeRopeMatch& out,
                                       bool allow_absorb_tok_major) const {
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

        const ggml_tensor* rope_in = x_rsh->src[0];
        bool input_tok_major = false;
        // Optionally absorb feeding token-major -> head-major CONT(PERMUTE(x_tok, 0, 2, 1, 3))
        // so MultiAxisRope reads token-major resident BF16 directly without a CPU CONT round-trip!
        if (allow_absorb_tok_major) {
            int ci = -1, pi = -1;
            if (rope_in && rope_in->op == GGML_OP_CONT && is_unclaimed_node(rope_in, ci) &&
                use_count(rope_in) == 1 && rope_in->src[0] &&
                rope_in->src[0]->op == GGML_OP_PERMUTE && is_unclaimed_node(rope_in->src[0], pi) &&
                use_count(rope_in->src[0]) == 1) {
                const ggml_tensor* pm = rope_in->src[0];
                if (op_param_i32(pm, 0) == 0 && op_param_i32(pm, 1) == 2 &&
                    op_param_i32(pm, 2) == 1 && op_param_i32(pm, 3) == 3 &&
                    pm->src[0] && pm->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(pm->src[0]) &&
                    pm->src[0]->ne[0] == static_cast<int64_t>(D) &&
                    pm->src[0]->ne[1] == static_cast<int64_t>(H) &&
                    pm->src[0]->ne[2] == static_cast<int64_t>(S) &&
                    pm->src[0]->ne[3] == 1) {
                    owned.push_back(ci);
                    owned.push_back(pi);
                    rope_in = pm->src[0];
                    input_tok_major = true;
                }
            }
        }

        out.input = rope_in;
        out.pe_leaf = pe_leaf;
        out.pe_tok_offset = pe_tok_off;
        out.D = D;
        out.rot_dim = D;
        out.S = S;
        out.H = H;
        out.interleaved = true;
        out.input_is_token_major = input_tok_major;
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

        const ggml_tensor* rope_in = x_src;
        bool input_tok_major = false;
        // Optionally absorb feeding token-major -> head-major CONT(PERMUTE(x_tok, 0, 2, 1, 3))
        // so MultiAxisRope reads token-major resident BF16 directly without a CPU CONT round-trip!
        if (allow_absorb_tok_major) {
            int xc_i = -1, xp_i = -1;
            if (rope_in && rope_in->op == GGML_OP_CONT && is_unclaimed_node(rope_in, xc_i) &&
                use_count(rope_in) == 2 && rope_in->src[0] &&
                rope_in->src[0]->op == GGML_OP_PERMUTE && is_unclaimed_node(rope_in->src[0], xp_i) &&
                use_count(rope_in->src[0]) == 1) {
                const ggml_tensor* pm = rope_in->src[0];
                if (op_param_i32(pm, 0) == 0 && op_param_i32(pm, 1) == 2 &&
                    op_param_i32(pm, 2) == 1 && op_param_i32(pm, 3) == 3 &&
                    pm->src[0] && pm->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(pm->src[0]) &&
                    pm->src[0]->ne[0] == static_cast<int64_t>(D) &&
                    pm->src[0]->ne[1] == static_cast<int64_t>(H) &&
                    pm->src[0]->ne[2] == static_cast<int64_t>(S) &&
                    pm->src[0]->ne[3] == 1) {
                    owned.push_back(xc_i);
                    owned.push_back(xp_i);
                    rope_in = pm->src[0];
                    input_tok_major = true;
                }
            }
        }

        out.input = rope_in;
        out.pe_leaf = pe_leaf;
        out.pe_tok_offset = pe_tok_off;
        out.D = D;
        out.rot_dim = D;
        out.S = S;
        out.H = H;
        out.interleaved = false;
        out.input_is_token_major = input_tok_major;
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
        if (!try_match_pe_rope(p0, sub, /*allow_absorb_tok_major=*/false) || sub.input_is_token_major) return false;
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
    if (n->op == GGML_OP_ROPE) {
        if (!n->src[0] || !n->src[1] || n->type != GGML_TYPE_F32 ||
            n->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(n->src[0]) ||
            n->ne[3] != 1 || n->ne[0] < 16 || (n->ne[0] % 8) != 0 ||
            n->ne[1] < 1 || n->ne[2] < 1) {
            return;
        }
        const int32_t n_dims = op_param_i32(n, 1);
        const int32_t mode = op_param_i32(n, 2);
        const int32_t n_offs = op_param_i32(n, 15);
        if (n_offs != 0) return;
        const uint32_t D = static_cast<uint32_t>(n->ne[0]);
        const uint32_t H = static_cast<uint32_t>(n->ne[1]);
        const uint32_t S = static_cast<uint32_t>(n->ne[2]);
        const uint32_t rot_dim = (mode == GGML_ROPE_TYPE_VISION)
                                     ? D
                                     : ((n_dims > 0) ? static_cast<uint32_t>(n_dims) : D);
        if (rot_dim == 0 || rot_dim > D || (rot_dim % 2u) != 0) return;
        const bool is_multi_pos = (mode & (GGML_ROPE_TYPE_MROPE | GGML_ROPE_TYPE_VISION)) != 0;
        const size_t need_pos = is_multi_pos ? (4u * static_cast<size_t>(S)) : static_cast<size_t>(S);
        if (static_cast<size_t>(ggml_nelements(n->src[1])) < need_pos) return;
        const bool is_neox = (mode & (GGML_ROPE_TYPE_NEOX | GGML_ROPE_TYPE_MROPE | GGML_ROPE_TYPE_VISION)) != 0;
        SdGraphSegment seg;
        seg.kind = SdGraphSegment::Kind::MultiAxisRope;
        seg.input = n->src[0];
        seg.output = n;
        seg.rope_is_ggml_op = true;
        seg.rope_node = n;
        seg.rope_n_heads = H;
        seg.rope_head_dim = D;
        seg.rope_rot_dim = rot_dim;
        seg.rope_seq = S;
        seg.rope_interleaved = !is_neox;
        seg.rope_head_major = false;
        std::vector<int> owned{i};
        claim(seg, owned);
        return;
    }
    // Direct cos/sin interleaved RoPE (e.g. ONNX/GGML expanded RoPE for S>=1):
    //   cat = CONCAT(dim=1, [1, 2, (D/2)*H*S, 1],
    //                RESHAPE(SUB(MUL(x_e, cos), MUL(x_o, sin))),
    //                RESHAPE(ADD(MUL(x_o, cos), MUL(x_e, sin))))
    //   [-> optional RESHAPE([D, H, S, 1])]
    //   where x_e/x_o = RESHAPE([D/2, H, S, 1]) <- CONT <- VIEW(rel_off=0/4) <- RESHAPE([1, 2, (D/2)*H*S, 1])
    //                   <- RESHAPE([2, D/2, H, S]) <- x ([D, H, S, 1])
    if (n->op == GGML_OP_CONCAT && n->type == GGML_TYPE_F32 &&
        op_param_i32(n, 0) == 1 && n->ne[0] == 1 && n->ne[1] == 2 &&
        n->ne[2] >= 8 && n->ne[3] == 1 && n->src[0] && n->src[1]) {
        const ggml_tensor* cat = n;
        int r_even_i = -1, r_odd_i = -1, sub_i = -1, add_i = -1;
        const ggml_tensor* r_even = cat->src[0];
        const ggml_tensor* r_odd  = cat->src[1];
        if (is_unclaimed_node(r_even, r_even_i) && r_even->op == GGML_OP_RESHAPE && use_count(r_even) == 1 &&
            is_unclaimed_node(r_odd, r_odd_i) && r_odd->op == GGML_OP_RESHAPE && use_count(r_odd) == 1 &&
            r_even->src[0] && r_odd->src[0] &&
            is_unclaimed_node(r_even->src[0], sub_i) && r_even->src[0]->op == GGML_OP_SUB && use_count(r_even->src[0]) == 1 &&
            is_unclaimed_node(r_odd->src[0], add_i) && r_odd->src[0]->op == GGML_OP_ADD && use_count(r_odd->src[0]) == 1) {
            const ggml_tensor* sub_n = r_even->src[0];
            const ggml_tensor* add_n = r_odd->src[0];
            int m0_i = -1, m1_i = -1, m2_i = -1, m3_i = -1;
            if (sub_n->src[0] && sub_n->src[1] && add_n->src[0] && add_n->src[1] &&
                is_unclaimed_node(sub_n->src[0], m0_i) && sub_n->src[0]->op == GGML_OP_MUL && use_count(sub_n->src[0]) == 1 &&
                is_unclaimed_node(sub_n->src[1], m1_i) && sub_n->src[1]->op == GGML_OP_MUL && use_count(sub_n->src[1]) == 1 &&
                is_unclaimed_node(add_n->src[0], m2_i) && add_n->src[0]->op == GGML_OP_MUL && use_count(add_n->src[0]) == 1 &&
                is_unclaimed_node(add_n->src[1], m3_i) && add_n->src[1]->op == GGML_OP_MUL && use_count(add_n->src[1]) == 1) {
                const ggml_tensor* m0 = sub_n->src[0]; // x_e * cos
                const ggml_tensor* m1 = sub_n->src[1]; // x_o * sin
                const ggml_tensor* m2 = add_n->src[0]; // x_e * sin OR x_o * cos
                const ggml_tensor* m3 = add_n->src[1]; // x_o * cos OR x_e * sin
                const uint32_t half_D = static_cast<uint32_t>(sub_n->ne[0]);
                const uint32_t H = static_cast<uint32_t>(sub_n->ne[1]);
                const uint32_t S = static_cast<uint32_t>(sub_n->ne[2]);
                const uint32_t D = 2u * half_D;
                if (D >= 16u && (D % 8u) == 0 && H >= 1u && S >= 1u && sub_n->ne[3] == 1 &&
                    cat->ne[2] == static_cast<int64_t>(half_D) * H * S) {
                    auto is_cs_shape = [&](const ggml_tensor* t) {
                        return t && t->type == GGML_TYPE_F32 && t->ne[0] == static_cast<int64_t>(half_D) &&
                               (static_cast<uint32_t>(ggml_nrows(t)) == S || (S == 1u && ggml_nrows(t) == 1));
                    };
                    const ggml_tensor* x_e = nullptr;
                    const ggml_tensor* cos_t = nullptr;
                    const ggml_tensor* x_o = nullptr;
                    const ggml_tensor* sin_t = nullptr;
                    if (is_cs_shape(m0->src[1]) && m0->src[0]->ne[0] == static_cast<int64_t>(half_D)) { x_e = m0->src[0]; cos_t = m0->src[1]; }
                    else if (is_cs_shape(m0->src[0]) && m0->src[1]->ne[0] == static_cast<int64_t>(half_D)) { x_e = m0->src[1]; cos_t = m0->src[0]; }
                    if (is_cs_shape(m1->src[1]) && m1->src[0]->ne[0] == static_cast<int64_t>(half_D)) { x_o = m1->src[0]; sin_t = m1->src[1]; }
                    else if (is_cs_shape(m1->src[0]) && m1->src[1]->ne[0] == static_cast<int64_t>(half_D)) { x_o = m1->src[1]; sin_t = m1->src[0]; }

                    auto match_pair = [](const ggml_tensor* m, const ggml_tensor* a, const ggml_tensor* b) {
                        return (m->src[0] == a && m->src[1] == b) || (m->src[0] == b && m->src[1] == a);
                    };
                    const bool odd_ok = x_e && x_o && cos_t && sin_t && x_e != x_o &&
                        ((match_pair(m2, x_e, sin_t) && match_pair(m3, x_o, cos_t)) ||
                         (match_pair(m2, x_o, cos_t) && match_pair(m3, x_e, sin_t)));
                    if (odd_ok) {
                        auto unwrap_half = [&](const ggml_tensor* ht, size_t expect_off,
                                               std::vector<int>& chain, const ggml_tensor*& out_r2) -> bool {
                            int ri = -1, ci = -1, vi = -1, r1i = -1;
                            if (!is_unclaimed_node(ht, ri) || ht->op != GGML_OP_RESHAPE || use_count(ht) != 2 || !ht->src[0]) return false;
                            const ggml_tensor* ct = ht->src[0];
                            if (!is_unclaimed_node(ct, ci) || ct->op != GGML_OP_CONT || use_count(ct) != 1 || !ct->src[0]) return false;
                            const ggml_tensor* vw = ct->src[0];
                            if (!is_unclaimed_node(vw, vi) || vw->op != GGML_OP_VIEW || use_count(vw) != 1 ||
                                !vw->src[0] || vw->ne[0] != 1 || vw->ne[1] != 1) return false;
                            const ggml_tensor* r1 = vw->src[0];
                            if (!is_unclaimed_node(r1, r1i) || r1->op != GGML_OP_RESHAPE || !r1->src[0] ||
                                r1->ne[0] != 1 || r1->ne[1] != 2) return false;
                            size_t rel_off = 0;
                            std::memcpy(&rel_off, vw->op_params, sizeof(rel_off));
                            if (rel_off != expect_off) return false;
                            chain.push_back(ri); chain.push_back(ci); chain.push_back(vi); chain.push_back(r1i);
                            out_r2 = r1->src[0];
                            return true;
                        };
                        std::vector<int> owned{i, r_even_i, r_odd_i, sub_i, add_i, m0_i, m1_i, m2_i, m3_i};
                        const ggml_tensor* r2_e = nullptr;
                        const ggml_tensor* r2_o = nullptr;
                        if (unwrap_half(x_e, 0u, owned, r2_e) && unwrap_half(x_o, sizeof(float), owned, r2_o) &&
                            r2_e && r2_e == r2_o && r2_e->op == GGML_OP_RESHAPE && r2_e->src[0]) {
                            int r2i = -1;
                            if (is_unclaimed_node(r2_e, r2i) && use_count(r2_e) == 2 &&
                                r2_e->ne[0] == 2 && r2_e->ne[1] == static_cast<int64_t>(half_D)) {
                                owned.push_back(r2i);
                                const ggml_tensor* x_in = r2_e->src[0];
                                if (x_in->type == GGML_TYPE_F32 && ggml_is_contiguous(x_in) &&
                                    ggml_nelements(x_in) == static_cast<int64_t>(D) * H * S) {
                                    const ggml_tensor* rope_out = cat;
                                    const int post_r = find_single_consumer(cat, i);
                                    if (post_r >= 0) {
                                        const ggml_tensor* pr = ggml_graph_node(cgraph, post_r);
                                        if (pr->op == GGML_OP_RESHAPE &&
                                            pr->ne[0] == static_cast<int64_t>(D) &&
                                            pr->ne[1] == static_cast<int64_t>(H) &&
                                            pr->ne[2] == static_cast<int64_t>(S) && pr->ne[3] == 1) {
                                            owned.push_back(post_r);
                                            rope_out = pr;
                                        }
                                    }
                                    std::sort(owned.begin(), owned.end());
                                    owned.erase(std::unique(owned.begin(), owned.end()), owned.end());
                                    SdGraphSegment seg;
                                    seg.kind = SdGraphSegment::Kind::MultiAxisRope;
                                    seg.input = x_in;
                                    seg.output = rope_out;
                                    seg.rope_cos = cos_t;
                                    seg.rope_sin = sin_t;
                                    seg.rope_n_heads = H;
                                    seg.rope_head_dim = D;
                                    seg.rope_rot_dim = D;
                                    seg.rope_seq = S;
                                    seg.rope_interleaved = true;
                                    seg.rope_head_major = false;
                                    claim(seg, owned);
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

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
    const float max_bias = op_param_f32(n, 1);
    const float logit_softcap = op_param_f32(n, 2);
    // Reject fusion when unsupported FLASH_ATTN_EXT parameters (ALiBi max_bias or
    // tanh logit_softcap) are active so execution falls back to exact CPU semantics.
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return;
    }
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

        auto is_disposable_cpy_dst = [&](const ggml_tensor* cpy) -> bool {
            if (!cpy || cpy->op != GGML_OP_CPY || !cpy->src[1]) return false;
            const ggml_tensor* dst = cpy->src[1];
            if ((cpy->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
            if ((dst->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT)) != 0) return false;
            if (dst->buffer && dst->buffer->usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
            auto uit = uses.find(dst);
            if (uit != uses.end() && uit->second != 1) return false;
            return true;
        };

        // 1. Optional F16 CPY / RESHAPE / anti-overflow SCALE wrappers at FA input boundary
        //    Orders seen across diffusion/DiT models:
        //      K: RESHAPE -> CPY(f16),  SCALE -> CPY(f16),  or  RESHAPE -> SCALE -> CPY(f16)
        //      V: PERMUTE -> CPY(f16) -> RESHAPE
        int guard = 0;
        while (cur && guard++ < 6) {
            if (cur->op == GGML_OP_CPY && cur->src[0] && is_disposable_cpy_dst(cur) && take_if_exclusive(cur)) {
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
        // Note: NeoX half-split PE RoPE (Pattern B) reads its input via two VIEWs (x0, x1) already
        // owned by `rm.owned`, so `cur` has use count 2 in that case.
        const int expected_cont_uses = (tr.has_rope && !tr.rope_interleaved && !rope_unwrapped_to_token_major) ? 2 : 1;
        const ggml_tensor* pre_perm = rope_unwrapped_to_token_major ? cur : nullptr;
        if (!pre_perm && cur && cur->op == GGML_OP_CONT && cur->src[0] && cur->src[0]->op == GGML_OP_PERMUTE) {
            const ggml_tensor* pm = cur->src[0];
            if (op_param_i32(pm, 0) == 0 && op_param_i32(pm, 1) == 2 &&
                op_param_i32(pm, 2) == 1 && op_param_i32(pm, 3) == 3 &&
                pm->src[0] && uses[cur] == expected_cont_uses && uses[pm] == 1) {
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
                   cur->src[0] && uses[cur] == expected_cont_uses) {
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
            const ggml_tensor* tok_src = pre_perm->src[0];
            // Absorb pre-RESHAPE exclusive SCALE on K/V (e.g. T5 k = scale(k, sqrt(d_head))).
            if (allow_scale && tr.absorbed_scale == 1.0f && tok_src->op == GGML_OP_SCALE &&
                tok_src->src[0] && tok_src->src[0]->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(tok_src->src[0]) && op_param_f32(tok_src, 1) == 0.0f &&
                take_if_exclusive(tok_src)) {
                tr.absorbed_scale = op_param_f32(tok_src, 0);
                tok_src = tok_src->src[0];
            }
            tr.src_tensor = tok_src;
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
                std::vector<int> newly_added;
                for (int oi : owned) {
                    const ggml_tensor* on = ggml_graph_node(cgraph, oi);
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        const ggml_tensor* cand = on->src[s];
                        if (!cand || cand == tq.pe_leaf) continue;
                        int j = node_index(cand);
                        if (j < 0 || own_set.count(j) || claimed[static_cast<size_t>(j)]) continue;
                        const bool is_pe_helper =
                            ((cand->op == GGML_OP_CONT || cand->op == GGML_OP_VIEW || cand->op == GGML_OP_PERMUTE) &&
                             ((cand->ne[0] == 2 && cand->ne[1] == 2 && cand->ne[2] == static_cast<int64_t>(half_r)) ||
                              (cand->ne[0] == static_cast<int64_t>(half_r) && cand->ne[1] == static_cast<int64_t>(S_q)) ||
                              cand->src[0] == tq.pe_leaf));
                        if (!is_pe_helper) continue;
                        int total_u = uses[cand];
                        int inside_u = 0;
                        auto cit = consumers.find(cand);
                        if (cit != consumers.end()) {
                            for (int cj : cit->second) {
                                if (!own_set.count(cj)) continue;
                                const ggml_tensor* cn = ggml_graph_node(cgraph, cj);
                                for (int cs = 0; cs < GGML_MAX_SRC; ++cs) {
                                    if (cn->src[cs] == cand) inside_u++;
                                }
                            }
                        }
                        if (total_u > 0 && inside_u == total_u) {
                            newly_added.push_back(j);
                            own_set.insert(j);
                        }
                    }
                }
                if (newly_added.empty()) break;
                owned.insert(owned.end(), newly_added.begin(), newly_added.end());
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
        if (claim(seg, owned)) return;
        // Direct token-major claim rejected by deferral hazard; fall through to raw head-major FA.
        seg = SdGraphSegment{};
        seg.kind = SdGraphSegment::Kind::JointAttention;
        seg.attn_mask = n->src[3];
    }
    {
        // Generic raw head-major FLASH_ATTN_EXT (e.g. VAE AttnBlock, prefix-cached DiT, or standalone test).
        // Peel exclusive F32->F16/BF16 CPY wrappers on K/V (e.g. flash-attn cache cast) so NPU reads
        // resident BF16 K/V directly without a CPU sync + cast round-trip.
        std::vector<int> owned{i};
        auto is_disposable_kv_cpy = [&](const ggml_tensor* t, int& ci) -> bool {
            if (!t || t->op != GGML_OP_CPY || !is_unclaimed_node(t, ci) || uses[t] != 1 ||
                !t->src[0] || !t->src[1] || t->src[0]->type != GGML_TYPE_F32 ||
                (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16)) {
                return false;
            }
            const ggml_tensor* dst = t->src[1];
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) return false;
            if ((dst->flags & (GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_INPUT)) != 0) return false;
            if (dst->buffer && dst->buffer->usage != GGML_BACKEND_BUFFER_USAGE_COMPUTE) return false;
            auto uit = uses.find(dst);
            if (uit != uses.end() && uit->second != 1) return false;
            return true;
        };
        auto peel_k_cpy = [&](const ggml_tensor* t) -> const ggml_tensor* {
            int ci = -1;
            if (is_disposable_kv_cpy(t, ci) && ggml_is_contiguous(t->src[0]) &&
                ggml_are_same_shape(t, t->src[0])) {
                owned.push_back(ci);
                return t->src[0];
            }
            return t;
        };
        bool v_tok_major = false;
        auto peel_v_cpy = [&](const ggml_tensor* t) -> const ggml_tensor* {
            const ggml_tensor* cur = t;
            std::vector<int> extra;
            int ri = -1;
            if (cur && cur->op == GGML_OP_RESHAPE && is_unclaimed_node(cur, ri) && uses[cur] == 1 &&
                cur->src[0] && ggml_are_same_shape(cur, cur->src[0])) {
                extra.push_back(ri);
                cur = cur->src[0];
            }
            int ci = -1;
            if (!is_disposable_kv_cpy(cur, ci)) return t;
            extra.push_back(ci);
            const ggml_tensor* csrc = cur->src[0];
            if (ggml_is_contiguous(csrc) && ggml_are_same_shape(cur, csrc)) {
                owned.insert(owned.end(), extra.begin(), extra.end());
                return csrc;
            }
            // Also peel PERMUTE(0, 2, 1, 3) on contiguous token-major [D, H_kv, S_kv, B] V!
            int pi = -1;
            if (csrc->op == GGML_OP_PERMUTE && is_unclaimed_node(csrc, pi) && uses[csrc] == 1 &&
                op_param_i32(csrc, 0) == 0 && op_param_i32(csrc, 1) == 2 &&
                op_param_i32(csrc, 2) == 1 && op_param_i32(csrc, 3) == 3 &&
                csrc->src[0] && csrc->src[0]->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(csrc->src[0]) &&
                csrc->src[0]->ne[0] == static_cast<int64_t>(D) &&
                csrc->src[0]->ne[1] == static_cast<int64_t>(H_kv_raw) &&
                csrc->src[0]->ne[2] == static_cast<int64_t>(S_kv) &&
                csrc->src[0]->ne[3] == static_cast<int64_t>(B_raw)) {
                extra.push_back(pi);
                owned.insert(owned.end(), extra.begin(), extra.end());
                v_tok_major = true;
                return csrc->src[0];
            }
            return t;
        };
        seg.output = n;
        seg.attn_q = n->src[0];
        seg.attn_k = peel_k_cpy(n->src[1]);
        seg.attn_v = peel_v_cpy(n->src[2]);
        seg.attn_scale = raw_scale;
        seg.attn_direct_token_major = false;
        seg.attn_v_is_token_major = v_tok_major;
        seg.attn_batch = B_raw;
        seg.attn_n_heads = H_q_raw;
        seg.attn_n_kv_heads = H_kv_raw;
        seg.attn_head_dim = D;
        seg.attn_s_q = S_q;
        seg.attn_s_kv = S_kv;
        if (!claim(seg, owned)) {
            // Even if K/V CPY peel has a deferral hazard, the single-node FA itself has zero deferral.
            seg.attn_k = n->src[1];
            seg.attn_v = n->src[2];
            seg.attn_v_is_token_major = false;
            std::vector<int> single{i};
            claim(seg, single);
        }
    }
}

void SegmentPlanner::match_relpos_attention_fused(int i, const ggml_tensor* n) {
    // Pure topological matcher for Transformer-XL / Conformer relative-position self-attention:
    //   matrix_ac = MUL_MAT(k_flat, q_u_flat)   where q_u = q_heads + pos_bias_u
    //   matrix_bd = rel_shift(MUL_MAT(p_flat, q_v_flat))   where q_v = q_heads + pos_bias_v
    //   scores = SCALE(ADD(matrix_ac, matrix_bd), 1/sqrt(D))
    //   probs = SOFT_MAX(scores [+ valid_mask_add]) [* valid_mask]
    //   out = MERGE_HEADS(MUL_MAT(v_flat, probs))
    if (n->op != GGML_OP_SOFT_MAX || !n->src[0] || n->src[1] != nullptr ||
        n->type != GGML_TYPE_F32 || n->src[0]->type != GGML_TYPE_F32 ||
        op_param_f32(n, 0) != 1.0f || op_param_f32(n, 1) != 0.0f) {
        return;
    }

    std::vector<int> owned = {i};
    auto take_excl = [&](const ggml_tensor* t, int& out_idx) -> bool {
        if (!t || !is_unclaimed_node(t, out_idx) || uses[t] != 1) return false;
        owned.push_back(out_idx);
        return true;
    };
    auto take_if_excl = [&](const ggml_tensor* t) {
        int idx = -1;
        if (t && is_unclaimed_node(t, idx) && uses[t] == 1) owned.push_back(idx);
    };

    // 1. Optional valid-mask wrapper around SOFT_MAX:
    //    scores_masked = ADD(scores_bh, SCALE(ADD(NEG(valid_bh), REPEAT(ARANGE(1))), -1e9))
    //    probs = MUL(SOFT_MAX(scores_masked), valid_bh)
    const ggml_tensor* scores_bh = n->src[0];
    const ggml_tensor* probs = n;
    int probs_idx = i;
    const ggml_tensor* mask_leaf = nullptr;

    if (scores_bh->op == GGML_OP_ADD && scores_bh->src[0] && scores_bh->src[1]) {
        int sm_idx = -1;
        if (!take_excl(scores_bh, sm_idx)) return;
        const ggml_tensor* s_cand = scores_bh->src[0];
        const ggml_tensor* m_add = scores_bh->src[1];
        if (m_add->op != GGML_OP_SCALE && s_cand->op == GGML_OP_SCALE) std::swap(s_cand, m_add);
        int ma_idx = -1, mb_idx = -1, nv_idx = -1, or_idx = -1, of_idx = -1, mul_idx = -1;
        if (!take_excl(m_add, ma_idx) || m_add->op != GGML_OP_SCALE || !m_add->src[0] ||
            op_param_f32(m_add, 0) > -1e4f) return;
        const ggml_tensor* m_bh = m_add->src[0];
        if (!take_excl(m_bh, mb_idx) || m_bh->op != GGML_OP_ADD || !m_bh->src[0] || !m_bh->src[1]) return;
        const ggml_tensor* neg_v = m_bh->src[0];
        const ggml_tensor* one_r = m_bh->src[1];
        if (neg_v->op != GGML_OP_UNARY && one_r->op == GGML_OP_UNARY) std::swap(neg_v, one_r);
        if (!take_excl(neg_v, nv_idx) || neg_v->op != GGML_OP_UNARY ||
            ggml_get_unary_op(neg_v) != GGML_UNARY_OP_NEG || !neg_v->src[0]) return;
        if (!take_excl(one_r, or_idx) || one_r->op != GGML_OP_REPEAT || !one_r->src[0]) return;
        if (!take_excl(one_r->src[0], of_idx) || one_r->src[0]->op != GGML_OP_ARANGE) return;
        const ggml_tensor* valid_bh = neg_v->src[0];

        // Optional trailing probs = MUL(SOFT_MAX, valid_bh)
        mul_idx = find_single_consumer(n, i);
        if (mul_idx < 0) return;
        const ggml_tensor* mn = ggml_graph_node(cgraph, mul_idx);
        if (mn->op != GGML_OP_MUL ||
            !((mn->src[0] == n && mn->src[1] == valid_bh) ||
              (mn->src[1] == n && mn->src[0] == valid_bh))) {
            return;
        }
        owned.push_back(mul_idx);
        probs = mn;
        probs_idx = mul_idx;
        scores_bh = s_cand;

        // Unwrap valid_bh -> mask_leaf ([T, 1, 1] or [T, 1] per-key valid mask), claiming exclusive chain
        std::vector<int> m_owned;
        bool can_claim_m = true;
        auto peel_m = [&](const ggml_tensor* t, bool expect_uses2 = false) {
            int mi = -1;
            const int need = expect_uses2 ? 2 : 1;
            if (can_claim_m && t && is_unclaimed_node(t, mi) && uses[t] == need) {
                m_owned.push_back(mi);
            } else {
                can_claim_m = false;
            }
        };
        const ggml_tensor* mp = valid_bh;
        if (mp->op == GGML_OP_RESHAPE && mp->src[0]) { peel_m(mp, /*expect_uses2=*/true); mp = mp->src[0]; }
        if (mp && mp->op == GGML_OP_CONT && mp->src[0]) { peel_m(mp); mp = mp->src[0]; }
        if (mp && mp->op == GGML_OP_REPEAT && mp->src[0]) { peel_m(mp); mp = mp->src[0]; }
        if (mp && mp->op == GGML_OP_RESHAPE && mp->src[0]) { peel_m(mp); mp = mp->src[0]; }
        if (mp && mp->op == GGML_OP_REPEAT && mp->src[0]) { peel_m(mp); mp = mp->src[0]; }
        if (mp && mp->op == GGML_OP_RESHAPE && mp->src[0] && mp->ne[1] == 1 && mp->ne[2] == 1) {
            peel_m(mp); mp = mp->src[0];
        }
        if (mp && mp->op == GGML_OP_VIEW && mp->src[0] && mp->ne[1] == 1 && mp->ne[2] == 1) {
            peel_m(mp); mp = mp->src[0];
        }
        if (!mp || mp->ne[2] != 1 || mp->ne[3] != 1 ||
            (mp->ne[1] != 1 && mp->ne[1] != scores_bh->ne[1]) ||
            mp->ne[0] < scores_bh->ne[0]) {
            return;
        }
        owned.insert(owned.end(), m_owned.begin(), m_owned.end());
        mask_leaf = mp;
    }

    // 2. Trace scores_bh backward to SCALE(ADD(matrix_ac, matrix_bd), attn_scale)
    const ggml_tensor* cur = scores_bh;
    int idx = -1;
    if (cur->op == GGML_OP_RESHAPE && cur->src[0]) { if (!take_excl(cur, idx)) return; cur = cur->src[0]; }
    if (cur->op == GGML_OP_CONT && cur->src[0])    { if (!take_excl(cur, idx)) return; cur = cur->src[0]; }
    if (cur->op != GGML_OP_RESHAPE || !cur->src[0] || cur->ne[3] != 1) return;
    const uint32_t S_kv = static_cast<uint32_t>(cur->ne[0]);
    const uint32_t S_q = static_cast<uint32_t>(cur->ne[1]);
    const uint32_t H_q = static_cast<uint32_t>(cur->ne[2]);
    if (S_q == 0 || S_kv == 0 || S_q > S_kv || H_q == 0 || cur->ne[3] != 1) return;
    if (!take_excl(cur, idx)) return;
    cur = cur->src[0];

    float attn_scale = 1.0f;
    if (cur->op == GGML_OP_SCALE && cur->src[0] && op_param_f32(cur, 1) == 0.0f) {
        if (!take_excl(cur, idx)) return;
        attn_scale = op_param_f32(cur, 0);
        cur = cur->src[0];
    }
    if (cur->op != GGML_OP_ADD || !cur->src[0] || !cur->src[1]) return;
    if (!take_excl(cur, idx)) return;

    const ggml_tensor* ac_n = cur->src[0];
    const ggml_tensor* bd_n = cur->src[1];
    if (ac_n->op != GGML_OP_MUL_MAT && bd_n->op == GGML_OP_MUL_MAT) std::swap(ac_n, bd_n);
    if (ac_n->op != GGML_OP_MUL_MAT || !ac_n->src[0] || !ac_n->src[1]) return;
    if (!take_excl(ac_n, idx)) return;

    // 3. Unwrap optional rel_shift chain on bd_n -> bd_raw = MUL_MAT(p_flat, q_v_flat)
    //    Case A (direct streaming): bd_n is directly MUL_MAT(p_flat, q_v_flat) with Tp == S_kv (no rel_shift).
    //    Case B (rel_shift): RESHAPE_3D <- CONT <- VIEW_4D <- RESHAPE_4D <- CONT <- VIEW_4D <- RESHAPE_4D <- CONT <- CONCAT(REPEAT(ARANGE), RESHAPE_4D(bd_raw)) with Tp == 2*S_kv - 1.
    const ggml_tensor* bd_raw = nullptr;
    bool apply_rel_shift = false;
    if (bd_n->op == GGML_OP_MUL_MAT && bd_n->src[0] && bd_n->src[1]) {
        if (!take_excl(bd_n, idx)) return;
        bd_raw = bd_n;
        apply_rel_shift = false;
    } else {
        const ggml_tensor* bcur = bd_n;
        if (bcur->op == GGML_OP_RESHAPE && bcur->src[0]) {
            if (!take_excl(bcur, idx)) return;
            bcur = bcur->src[0];
        }
        if (bcur->op == GGML_OP_CONT && bcur->src[0]) {
            if (!take_excl(bcur, idx)) return;
            bcur = bcur->src[0];
        }
        if (bcur->op != GGML_OP_VIEW || !bcur->src[0] || bcur->view_offs != 0) return;
        if (!take_excl(bcur, idx)) return;
        bcur = bcur->src[0];
        if (bcur->op != GGML_OP_RESHAPE || !bcur->src[0]) return;
        if (!take_excl(bcur, idx)) return;
        bcur = bcur->src[0];
        if (bcur->op != GGML_OP_CONT || !bcur->src[0]) return;
        if (!take_excl(bcur, idx)) return;
        bcur = bcur->src[0];
        if (bcur->op != GGML_OP_VIEW || !bcur->src[0] || bcur->view_offs == 0) return;
        if (!take_excl(bcur, idx)) return;
        bcur = bcur->src[0];
        if (bcur->op != GGML_OP_RESHAPE || !bcur->src[0]) return;
        if (!take_excl(bcur, idx)) return;
        bcur = bcur->src[0];
        if (bcur->op != GGML_OP_CONT || !bcur->src[0]) return;
        if (!take_excl(bcur, idx)) return;
        bcur = bcur->src[0];
        if (bcur->op != GGML_OP_CONCAT || op_param_i32(bcur, 0) != 0 || !bcur->src[0] || !bcur->src[1]) return;
        if (!take_excl(bcur, idx)) return;
        const ggml_tensor* zpad = bcur->src[0];
        if (!take_excl(zpad, idx) || zpad->op != GGML_OP_REPEAT || !zpad->src[0]) return;
        if (!take_excl(zpad->src[0], idx) || zpad->src[0]->op != GGML_OP_ARANGE) return;
        const ggml_tensor* bd4 = bcur->src[1];
        if (!take_excl(bd4, idx) || bd4->op != GGML_OP_RESHAPE || !bd4->src[0]) return;
        bd_raw = bd4->src[0];
        if (!take_excl(bd_raw, idx) || bd_raw->op != GGML_OP_MUL_MAT || !bd_raw->src[0] || !bd_raw->src[1]) return;
        apply_rel_shift = true;
    }

    const uint32_t Tp = static_cast<uint32_t>(bd_raw->ne[0]);
    if (apply_rel_shift ? (Tp != 2u * S_kv - 1u) : (Tp != S_kv)) return;

    // Helper: unwrap flatten_heads_qk(x_heads_4d): RESHAPE_3D(D, T, H) <- CONT <- PERMUTE(0,2,1,3) <- x_heads_4d
    auto unwrap_flat_qk = [&](const ggml_tensor* t, uint32_t expect_T) -> const ggml_tensor* {
        const ggml_tensor* p = t;
        int ti = -1;
        if (!p || p->op != GGML_OP_RESHAPE || !p->src[0] || p->ne[1] != static_cast<int64_t>(expect_T) ||
            p->ne[2] != static_cast<int64_t>(H_q) || p->ne[3] != 1) return nullptr;
        if (!take_excl(p, ti)) return nullptr;
        p = p->src[0];
        if (!p || p->op != GGML_OP_CONT || !p->src[0]) return nullptr;
        if (!take_excl(p, ti)) return nullptr;
        p = p->src[0];
        if (!p || p->op != GGML_OP_PERMUTE || !p->src[0] ||
            op_param_i32(p, 0) != 0 || op_param_i32(p, 1) != 2 ||
            op_param_i32(p, 2) != 1 || op_param_i32(p, 3) != 3) return nullptr;
        if (!take_excl(p, ti)) return nullptr;
        p = p->src[0];
        return p;
    };

    const ggml_tensor* k_heads = unwrap_flat_qk(ac_n->src[0], S_kv);
    const ggml_tensor* q_u = unwrap_flat_qk(ac_n->src[1], S_q);
    const ggml_tensor* p_heads = unwrap_flat_qk(bd_raw->src[0], Tp);
    const ggml_tensor* q_v = unwrap_flat_qk(bd_raw->src[1], S_q);
    if (!k_heads || !q_u || !p_heads || !q_v) return;

    // If ac_n and bd_n were both direct MUL_MATs (no rel_shift), check whether they were swapped
    // (k_heads is token-major K, p_heads is RESHAPE(p_tok) where p_tok is linear_pos output).
    // Both have the exact same shapes when Tp == S_kv; distinguish via q_u vs q_v pos_bias order if needed:
    // ac_n always uses pos_bias_u, bd_n uses pos_bias_v — both are symmetric in ADD(matrix_ac, matrix_bd) anyway!
    const uint32_t D = static_cast<uint32_t>(k_heads->ne[0]);
    if (D == 0 || (D % 8u) != 0 || k_heads->ne[1] != static_cast<int64_t>(H_q) ||
        k_heads->ne[2] != static_cast<int64_t>(S_kv) || k_heads->ne[3] != 1) return;

    // Unwrap k_heads -> k_tok (either RESHAPE from [H*D, S_kv] or contiguous [D, H_q, S_kv, 1] CONCAT), p_heads -> p_tok
    const ggml_tensor* k_tok = nullptr;
    if (k_heads->op == GGML_OP_RESHAPE && k_heads->src[0] && ggml_is_contiguous(k_heads->src[0])) {
        take_if_excl(k_heads);
        k_tok = k_heads->src[0];
    } else if (ggml_is_contiguous(k_heads)) {
        k_tok = k_heads;
    } else {
        return;
    }
    const ggml_tensor* p_tok = nullptr;
    if (p_heads->op == GGML_OP_RESHAPE && p_heads->src[0] && ggml_is_contiguous(p_heads->src[0])) {
        if (!take_excl(p_heads, idx)) return;
        p_tok = p_heads->src[0];
    } else if (ggml_is_contiguous(p_heads)) {
        p_tok = p_heads;
    } else {
        return;
    }

    // Unwrap q_u = ADD(q_heads, REPEAT(RESHAPE_4D(pos_bias_u))), q_v = ADD(q_heads, REPEAT(RESHAPE_4D(pos_bias_v)))
    auto unwrap_q_bias = [&](const ggml_tensor* qx, const ggml_tensor*& out_qh, const ggml_tensor*& out_bias) -> bool {
        int qi = -1;
        if (!take_excl(qx, qi) || qx->op != GGML_OP_ADD || !qx->src[0] || !qx->src[1]) return false;
        const ggml_tensor* a = qx->src[0];
        const ggml_tensor* b = qx->src[1];
        if (a->op == GGML_OP_REPEAT && b->op != GGML_OP_REPEAT) std::swap(a, b);
        if (b->op != GGML_OP_REPEAT || !b->src[0]) return false;
        if (!take_excl(b, qi)) return false;
        const ggml_tensor* br = b->src[0];
        if (br->op != GGML_OP_RESHAPE || !br->src[0]) return false;
        if (!take_excl(br, qi)) return false;
        const ggml_tensor* bl = br->src[0];
        if (bl->op != GGML_OP_NONE || !is_static_weight_buf(bl->buffer) ||
            ggml_nelements(bl) != static_cast<int64_t>(H_q) * D) return false;
        out_qh = a;
        out_bias = bl;
        return true;
    };
    const ggml_tensor *qh_u = nullptr, *qh_v = nullptr, *pos_u = nullptr, *pos_v = nullptr;
    if (!unwrap_q_bias(q_u, qh_u, pos_u) || !unwrap_q_bias(q_v, qh_v, pos_v) || qh_u != qh_v) return;
    if (qh_u->op != GGML_OP_RESHAPE || !qh_u->src[0]) return;
    {
        int qi = -1;
        if (is_unclaimed_node(qh_u, qi) && uses[qh_u] == 2) owned.push_back(qi);
    }
    const ggml_tensor* q_tok = qh_u->src[0];

    // 4. Forward from probs -> context = MUL_MAT(v_flat, probs) -> merged = RESHAPE_3D(CONT(PERMUTE(0,2,1,3, RESHAPE_4D(context))))
    const int ctx_idx = find_single_consumer(probs, probs_idx);
    if (ctx_idx < 0) return;
    const ggml_tensor* ctx_n = ggml_graph_node(cgraph, ctx_idx);
    if (ctx_n->op != GGML_OP_MUL_MAT || ctx_n->src[1] != probs || !ctx_n->src[0]) return;
    owned.push_back(ctx_idx);

    // Unwrap v_flat: RESHAPE_3D(S, D, H) <- CONT <- PERMUTE(1,0,2,3) <- flatten_heads_qk(v_heads)
    const ggml_tensor* vf = ctx_n->src[0];
    if (!take_excl(vf, idx) || vf->op != GGML_OP_RESHAPE || !vf->src[0]) return;
    vf = vf->src[0];
    if (!take_excl(vf, idx) || vf->op != GGML_OP_CONT || !vf->src[0]) return;
    vf = vf->src[0];
    if (!take_excl(vf, idx) || vf->op != GGML_OP_PERMUTE || !vf->src[0] ||
        op_param_i32(vf, 0) != 1 || op_param_i32(vf, 1) != 0 ||
        op_param_i32(vf, 2) != 2 || op_param_i32(vf, 3) != 3) return;
    const ggml_tensor* v_heads = unwrap_flat_qk(vf->src[0], S_kv);
    if (!v_heads) return;
    const ggml_tensor* v_tok = nullptr;
    if (v_heads->op == GGML_OP_RESHAPE && v_heads->src[0] && ggml_is_contiguous(v_heads->src[0])) {
        take_if_excl(v_heads);
        v_tok = v_heads->src[0];
    } else if (ggml_is_contiguous(v_heads)) {
        v_tok = v_heads;
    } else {
        return;
    }

    // Forward merge_heads_to_channels: RESHAPE_4D -> PERMUTE(0,2,1,3) -> CONT -> RESHAPE_3D(H_q*D, S_q, 1)
    const ggml_tensor* out_cur = ctx_n;
    int out_idx = ctx_idx;
    int r4_i = find_single_consumer(out_cur, out_idx);
    if (r4_i < 0) return;
    const ggml_tensor* r4 = ggml_graph_node(cgraph, r4_i);
    if (r4->op != GGML_OP_RESHAPE || r4->src[0] != out_cur) return;
    owned.push_back(r4_i); out_cur = r4; out_idx = r4_i;
    int p_i = find_single_consumer(out_cur, out_idx);
    if (p_i < 0) return;
    const ggml_tensor* pn = ggml_graph_node(cgraph, p_i);
    if (pn->op != GGML_OP_PERMUTE || pn->src[0] != out_cur ||
        op_param_i32(pn, 0) != 0 || op_param_i32(pn, 1) != 2 ||
        op_param_i32(pn, 2) != 1 || op_param_i32(pn, 3) != 3) return;
    owned.push_back(p_i); out_cur = pn; out_idx = p_i;
    int c_i = find_single_consumer(out_cur, out_idx);
    if (c_i < 0) return;
    const ggml_tensor* cn = ggml_graph_node(cgraph, c_i);
    if (cn->op != GGML_OP_CONT || cn->src[0] != out_cur) return;
    owned.push_back(c_i); out_cur = cn; out_idx = c_i;
    int r3_i = find_single_consumer(out_cur, out_idx);
    if (r3_i < 0) return;
    const ggml_tensor* r3 = ggml_graph_node(cgraph, r3_i);
    if (r3->op != GGML_OP_RESHAPE || r3->src[0] != out_cur ||
        r3->ne[0] != static_cast<int64_t>(H_q * D) || r3->ne[1] != static_cast<int64_t>(S_q) || r3->ne[2] != 1) {
        return;
    }
    owned.push_back(r3_i); out_cur = r3;

    if (ggml_nelements(q_tok) != static_cast<int64_t>(H_q * D) * S_q ||
        ggml_nelements(k_tok) != static_cast<int64_t>(H_q * D) * S_kv ||
        ggml_nelements(v_tok) != static_cast<int64_t>(H_q * D) * S_kv ||
        ggml_nelements(p_tok) != static_cast<int64_t>(H_q * D) * Tp) {
        return;
    }

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::RelPosSelfAttn;
    seg.input = q_tok;
    seg.output = out_cur;
    seg.attn_q = q_tok;
    seg.attn_k = k_tok;
    seg.attn_v = v_tok;
    seg.attn_p_rel = p_tok;
    seg.attn_pos_u = pos_u;
    seg.attn_pos_v = pos_v;
    seg.attn_relpos_shift = apply_rel_shift;
    seg.attn_mask = mask_leaf;
    seg.attn_scale = attn_scale;
    seg.attn_batch = 1u;
    seg.attn_n_heads = H_q;
    seg.attn_n_kv_heads = H_q;
    seg.attn_head_dim = D;
    seg.attn_s_q = S_q;
    seg.attn_s_kv = S_kv;
    claim(seg, owned);
}

void SegmentPlanner::match_manual_attention_fused(int i, const ggml_tensor* n) {
    // Pure topological matcher for standard manual multi-head/GQA scaled dot-product attention:
    //   kq = MUL_MAT(k_head, q_head) -> [SCALE(scale) | DIV(scalar)] -> [ADD(mask / T5 rel_pos_bias)] -> SOFT_MAX
    //   kqv = MUL_MAT(v_head, kq) -> [RESHAPE_4D(D, S_q, H_q, B)] -> PERMUTE(0, 2, 1, 3) -> [CONT] -> [RESHAPE(H_q*D, S_q, B)]
    // Supports:
    //   - 3D flattened [D, S, H*B, 1] and 4D [D, S, H, B] manual attention (SD, ViT, VAE, BERT, ONNX)
    //   - Optional 2D/3D PE RoPE, QK-RMSNorm, and packed QKV strided VIEW_4D slices
    //   - Optional CONT skip when H_q==1 or S_q==1 (already contiguous after PERMUTE)
    //   - Raw head-major fallback when K/V are head-major dynamic tensors (e.g. KV-cache CONCAT)
    if (n->op != GGML_OP_SOFT_MAX || !n->src[0] ||
        n->type != GGML_TYPE_F32 || n->src[0]->type != GGML_TYPE_F32 ||
        op_param_f32(n, 0) <= 0.0f || op_param_f32(n, 1) != 0.0f) {
        return;
    }
    if (n->src[1] != nullptr && n->src[1]->type != GGML_TYPE_F32 && n->src[1]->type != GGML_TYPE_F16) {
        return;
    }

    std::vector<int> owned{i};
    auto take_excl = [&](const ggml_tensor* t, int& idx_out) -> bool {
        if (!is_unclaimed_node(t, idx_out) || uses[t] != 1) return false;
        owned.push_back(idx_out);
        return true;
    };

    // 1. Trace backward from SOFT_MAX through optional ADD(mask) and optional SCALE/DIV to MUL_MAT(k, q)
    const ggml_tensor* cur = n->src[0];
    const ggml_tensor* raw_mask = n->src[1];
    float attn_scale = op_param_f32(n, 0);

    if (!raw_mask && cur->op == GGML_OP_ADD && cur->src[0] && cur->src[1] && cur->type == GGML_TYPE_F32) {
        int add_i = -1;
        if (!take_excl(cur, add_i)) return;
        const bool s0_kq = (cur->src[0]->op == GGML_OP_SCALE || cur->src[0]->op == GGML_OP_DIV ||
                            cur->src[0]->op == GGML_OP_MUL_MAT);
        const bool s1_kq = (cur->src[1]->op == GGML_OP_SCALE || cur->src[1]->op == GGML_OP_DIV ||
                            cur->src[1]->op == GGML_OP_MUL_MAT);
        if (s0_kq && !s1_kq) {
            raw_mask = cur->src[1];
            cur = cur->src[0];
        } else if (s1_kq && !s0_kq) {
            raw_mask = cur->src[0];
            cur = cur->src[1];
        } else {
            raw_mask = cur->src[1];
            cur = cur->src[0];
        }
    }

    if (cur->op == GGML_OP_SCALE && cur->src[0] && op_param_f32(cur, 1) == 0.0f) {
        int sc_i = -1;
        if (!take_excl(cur, sc_i)) return;
        attn_scale *= op_param_f32(cur, 0);
        cur = cur->src[0];
    } else if (cur->op == GGML_OP_DIV && cur->src[0] && cur->src[1]) {
        const ggml_tensor* denom = cur->src[1];
        int rep_i = -1;
        bool claim_rep = false;
        if (denom->op == GGML_OP_REPEAT && denom->src[0] && ggml_nelements(denom->src[0]) == 1) {
            if (is_unclaimed_node(denom, rep_i) && uses[denom] == 1) claim_rep = true;
            denom = denom->src[0];
        }
        if (denom && denom->op == GGML_OP_NONE && ggml_nelements(denom) == 1 && denom->data != nullptr &&
            (denom->type == GGML_TYPE_F32 || denom->type == GGML_TYPE_F16 || denom->type == GGML_TYPE_BF16)) {
            auto dv = fetch_tensor_as_f32_flat(denom);
            if (dv.size() == 1 && std::isfinite(dv[0]) && dv[0] > 0.0f) {
                int div_i = -1;
                if (!take_excl(cur, div_i)) return;
                if (claim_rep) owned.push_back(rep_i);
                attn_scale /= dv[0];
                cur = cur->src[0];
            }
        }
    }

    if (cur->op != GGML_OP_MUL_MAT || !cur->src[0] || !cur->src[1]) return;
    int kq_i = -1;
    if (!take_excl(cur, kq_i)) return;
    const ggml_tensor* k_head = cur->src[0];
    const ggml_tensor* q_head = cur->src[1];
    const bool kv_is_f16 = (k_head->type == GGML_TYPE_F16);
    if ((!kv_is_f16 && k_head->type != GGML_TYPE_F32) || q_head->type != GGML_TYPE_F32 ||
        k_head->ne[0] != q_head->ne[0] || k_head->ne[3] != q_head->ne[3] || q_head->ne[3] < 1) {
        return;
    }
    const uint32_t D = static_cast<uint32_t>(q_head->ne[0]);
    const uint32_t S_q = static_cast<uint32_t>(q_head->ne[1]);
    const uint32_t S_kv = static_cast<uint32_t>(k_head->ne[1]);
    const uint32_t B_in = static_cast<uint32_t>(q_head->ne[3]);
    const uint32_t H_q_in = static_cast<uint32_t>(q_head->ne[2]);
    const uint32_t H_kv_in = static_cast<uint32_t>(k_head->ne[2]);
    const uint32_t H_q_N = H_q_in * B_in;
    const uint32_t H_kv_N = H_kv_in * B_in;
    if (D == 0 || D > 512u || (D % 8u) != 0 || S_q == 0 || S_kv == 0 ||
        H_q_in == 0 || H_kv_in == 0 || (H_q_in % H_kv_in) != 0) {
        return;
    }

    // 2. Trace forward from SOFT_MAX -> MUL_MAT(v_head, kq) -> [RESHAPE_4D] -> PERMUTE(0,2,1,3) -> [CONT] -> [RESHAPE]
    const int kqv_i = find_single_consumer(n, i);
    if (kqv_i < 0) return;
    const ggml_tensor* kqv_mm = ggml_graph_node(cgraph, kqv_i);
    if (kqv_mm->op != GGML_OP_MUL_MAT || kqv_mm->src[1] != n || !kqv_mm->src[0] ||
        kqv_mm->type != GGML_TYPE_F32) {
        return;
    }
    const ggml_tensor* v_head = kqv_mm->src[0];
    if ((kv_is_f16 ? (v_head->type != GGML_TYPE_F16) : (v_head->type != GGML_TYPE_F32)) ||
        v_head->ne[0] != static_cast<int64_t>(S_kv) ||
        v_head->ne[1] != static_cast<int64_t>(D) || v_head->ne[2] != static_cast<int64_t>(H_kv_in) ||
        v_head->ne[3] != static_cast<int64_t>(B_in)) {
        return;
    }
    owned.push_back(kqv_i);

    const ggml_tensor* post_mm = kqv_mm;
    int post_mm_i = kqv_i;
    uint32_t H_q = H_q_in;
    uint32_t B = B_in;

    const int next1_i = find_single_consumer(kqv_mm, kqv_i);
    if (next1_i < 0) return;
    const ggml_tensor* next1 = ggml_graph_node(cgraph, next1_i);
    if (next1->op == GGML_OP_RESHAPE && next1->ne[0] == static_cast<int64_t>(D) &&
        next1->ne[1] == static_cast<int64_t>(S_q) &&
        next1->ne[2] * next1->ne[3] == static_cast<int64_t>(H_q_N)) {
        H_q = static_cast<uint32_t>(next1->ne[2]);
        B = static_cast<uint32_t>(next1->ne[3]);
        if (B == 0 || H_q == 0 || (H_kv_N % B) != 0) return;
        owned.push_back(next1_i);
        post_mm = next1;
        post_mm_i = next1_i;
    }
    const uint32_t H_kv = H_kv_N / B;
    if (H_kv == 0 || (H_q % H_kv) != 0) return;

    const int perm_i = (post_mm == kqv_mm) ? next1_i : find_single_consumer(post_mm, post_mm_i);
    if (perm_i < 0) return;
    const ggml_tensor* perm = ggml_graph_node(cgraph, perm_i);
    if (perm->op != GGML_OP_PERMUTE ||
        op_param_i32(perm, 0) != 0 || op_param_i32(perm, 1) != 2 ||
        op_param_i32(perm, 2) != 1 || op_param_i32(perm, 3) != 3) {
        return;
    }
    owned.push_back(perm_i);

    const ggml_tensor* out_cur = perm;
    int out_cur_i = perm_i;
    const int after_perm_i = find_single_consumer(perm, perm_i);
    if (after_perm_i >= 0 && ggml_graph_node(cgraph, after_perm_i)->op == GGML_OP_CONT) {
        owned.push_back(after_perm_i);
        out_cur = ggml_graph_node(cgraph, after_perm_i);
        out_cur_i = after_perm_i;
    } else if (!ggml_is_contiguous(perm)) {
        return;
    }

    const int r3_i = find_single_consumer(out_cur, out_cur_i);
    if (r3_i >= 0) {
        const ggml_tensor* r3 = ggml_graph_node(cgraph, r3_i);
        if (r3->op == GGML_OP_RESHAPE && r3->ne[0] == static_cast<int64_t>(H_q * D) &&
            r3->ne[1] == static_cast<int64_t>(S_q) && r3->ne[2] == static_cast<int64_t>(B) &&
            r3->ne[3] == 1) {
            owned.push_back(r3_i);
            out_cur = r3;
        }
    }

    // 3. Trace Q, K, V back from head-major views to contiguous token-major [H*D, S, B] tensors
    //    (supporting optional 2D/3D PE RoPE, QK-RMSNorm, and packed QKV strided VIEW_4D slices).
    auto trace_qk_tok = [&](const ggml_tensor* head_t, uint32_t expect_h, uint32_t expect_s,
                            bool allow_scale, AttnBranchTrace& tr, std::vector<int>& tr_owned) -> bool {
        tr = AttnBranchTrace{};
        tr.batch = B;
        tr.n_heads = expect_h;
        tr.seq = expect_s;
        tr.head_dim = D;
        const ggml_tensor* p = head_t;
        int idx = -1;
        auto loc_take = [&](const ggml_tensor* t) -> bool {
            if (!is_unclaimed_node(t, idx) || uses[t] != 1) return false;
            tr_owned.push_back(idx);
            return true;
        };

        if (p->op == GGML_OP_RESHAPE && p->src[0]) {
            if (!loc_take(p)) return false;
            p = p->src[0];
        }

        // Optional 2D/3D PE RoPE subgraph (interleaved, NeoX half-split, or partial)
        bool rope_unwrapped_to_tok = false;
        if (p && (p->op == GGML_OP_RESHAPE || p->op == GGML_OP_CONCAT)) {
            PeRopeMatch rm;
            if (uses[p] == 1 && try_match_pe_rope(p, rm)) {
                tr.has_rope = true;
                tr.rope_interleaved = rm.interleaved;
                tr.rot_dim = rm.rot_dim;
                tr.pe_leaf = rm.pe_leaf;
                tr.pe_tok_offset = rm.pe_tok_offset;
                rope_unwrapped_to_tok = rm.input_is_token_major;
                tr_owned.insert(tr_owned.end(), rm.owned.begin(), rm.owned.end());
                p = rm.input;
            }
        }

        const int expected_cont_uses = (tr.has_rope && !tr.rope_interleaved && !rope_unwrapped_to_tok) ? 2 : 1;
        if (!rope_unwrapped_to_tok) {
            auto unwrap_qk_permute = [&](const ggml_tensor* pm, int expect_uses) -> const ggml_tensor* {
                if (!pm || pm->op != GGML_OP_PERMUTE || !pm->src[0]) return nullptr;
                // Pattern 1: direct PERMUTE(0, 2, 1, 3): [D, H, S, B] -> [D, S, H, B]
                if (op_param_i32(pm, 0) == 0 && op_param_i32(pm, 1) == 2 &&
                    op_param_i32(pm, 2) == 1 && op_param_i32(pm, 3) == 3) {
                    if (!is_unclaimed_node(pm, idx) || uses[pm] != expect_uses) return nullptr;
                    tr_owned.push_back(idx);
                    return pm->src[0];
                }
                // Pattern 2: double-permute PERMUTE(1, 0, 2, 3) <- PERMUTE(1, 2, 0, 3):
                //   [D, H, S, B] -> [S, D, H, B] -> [D, S, H, B] (net identical to PERMUTE(0,2,1,3);
                //   emitted by ONNX exporters that transpose K then matmul transposes last 2 axes).
                if (op_param_i32(pm, 0) == 1 && op_param_i32(pm, 1) == 0 &&
                    op_param_i32(pm, 2) == 2 && op_param_i32(pm, 3) == 3 &&
                    pm->src[0]->op == GGML_OP_PERMUTE && pm->src[0]->src[0] &&
                    op_param_i32(pm->src[0], 0) == 1 && op_param_i32(pm->src[0], 1) == 2 &&
                    op_param_i32(pm->src[0], 2) == 0 && op_param_i32(pm->src[0], 3) == 3) {
                    int p2_i = -1;
                    if (!is_unclaimed_node(pm, idx) || uses[pm] != expect_uses) return nullptr;
                    if (!is_unclaimed_node(pm->src[0], p2_i) || uses[pm->src[0]] != 1) return nullptr;
                    tr_owned.push_back(idx);
                    tr_owned.push_back(p2_i);
                    return pm->src[0]->src[0];
                }
                return nullptr;
            };
            if (p->op == GGML_OP_CONT && p->src[0]) {
                if (!is_unclaimed_node(p, idx) || uses[p] != expected_cont_uses) return false;
                tr_owned.push_back(idx);
                p = unwrap_qk_permute(p->src[0], 1);
                if (!p) return false;
            } else {
                p = unwrap_qk_permute(p, expected_cont_uses);
                if (!p) return false;
            }
        }

        // Optional per-head QK-RMSNorm (weighted or unweighted)
        const int expected_pre_perm_uses = rope_unwrapped_to_tok ? 2 : 1;
        if (p->op == GGML_OP_MUL && p->src[0] && p->src[1] &&
            p->src[0]->op == GGML_OP_RMS_NORM && p->src[0]->src[0] &&
            p->src[1]->ne[0] == static_cast<int64_t>(D) && ggml_nrows(p->src[1]) == 1 &&
            p->src[1]->type == GGML_TYPE_F32) {
            int mi = -1, ni = -1;
            if (is_unclaimed_node(p, mi) && is_unclaimed_node(p->src[0], ni) &&
                uses[p] == expected_pre_perm_uses && uses[p->src[0]] == 1) {
                tr_owned.push_back(mi);
                tr_owned.push_back(ni);
                tr.has_norm = true;
                tr.has_norm_weight = true;
                tr.norm_eps = op_param_f32(p->src[0], 0);
                if (tr.norm_eps <= 0.0f) tr.norm_eps = 1e-6f;
                tr.norm_w = p->src[1];
                p = p->src[0]->src[0];
            }
        } else if (p->op == GGML_OP_RMS_NORM && p->src[0]) {
            int ni = -1;
            if (is_unclaimed_node(p, ni) && uses[p] == expected_pre_perm_uses) {
                tr_owned.push_back(ni);
                tr.has_norm = true;
                tr.has_norm_weight = false;
                tr.norm_eps = op_param_f32(p, 0);
                if (tr.norm_eps <= 0.0f) tr.norm_eps = 1e-6f;
                tr.norm_w = nullptr;
                p = p->src[0];
            }
        }

        const int expected_src_uses = (!tr.has_norm && rope_unwrapped_to_tok) ? 2 : 1;
        if (p->op == GGML_OP_CONT && p->src[0] && p->src[0]->op == GGML_OP_VIEW) {
            if (is_unclaimed_node(p, idx) && uses[p] == expected_src_uses) {
                tr_owned.push_back(idx);
                p = p->src[0];
            }
        }

        // Case A: Strided VIEW_4D([D, expect_h, expect_s, B]) of packed QKV
        if (p->op == GGML_OP_VIEW && p->src[0] &&
            p->ne[0] == static_cast<int64_t>(D) &&
            p->ne[1] == static_cast<int64_t>(expect_h) &&
            p->ne[2] == static_cast<int64_t>(expect_s) &&
            p->ne[3] == static_cast<int64_t>(B) &&
            (p->ne[3] == 1 || p->nb[3] == static_cast<size_t>(p->ne[2]) * p->nb[2]) &&
            p->nb[0] == sizeof(float) &&
            (p->nb[1] % sizeof(float)) == 0 && p->nb[1] >= static_cast<size_t>(D) * sizeof(float) &&
            (p->nb[2] % sizeof(float)) == 0 && (p->view_offs % sizeof(float)) == 0) {
            const ggml_tensor* qkv_base = p->src[0];
            const ggml_tensor* qkv_src = (qkv_base->op == GGML_OP_RESHAPE && qkv_base->src[0]) ? qkv_base->src[0] : qkv_base;
            if (qkv_src->type == GGML_TYPE_F32 && ggml_is_contiguous(qkv_src)) {
                if (is_unclaimed_node(p, idx) && uses[p] == expected_src_uses) tr_owned.push_back(idx);
                tr.src_tensor = qkv_src;
                tr.direct_token_major = true;
                tr.row_stride = static_cast<uint32_t>(p->nb[2] / sizeof(float));
                tr.head_stride = static_cast<uint32_t>(p->nb[1] / sizeof(float));
                tr.col_offset = static_cast<uint32_t>(p->view_offs / sizeof(float));
                return true;
            }
        }

        // Case B: Contiguous [D, expect_h, expect_s, B] (optionally RESHAPE of [expect_h*D, expect_s, B])
        if (p->ne[0] == static_cast<int64_t>(D) &&
            p->ne[1] == static_cast<int64_t>(expect_h) &&
            p->ne[2] == static_cast<int64_t>(expect_s) &&
            p->ne[3] == static_cast<int64_t>(B)) {
            if (p->op == GGML_OP_RESHAPE && p->src[0] && is_unclaimed_node(p, idx) && uses[p] == expected_src_uses) {
                tr_owned.push_back(idx);
                p = p->src[0];
            }
        } else {
            return false;
        }
        if (allow_scale && p->op == GGML_OP_SCALE && p->src[0] &&
            p->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(p->src[0]) &&
            op_param_f32(p, 1) == 0.0f && loc_take(p)) {
            tr.absorbed_scale = op_param_f32(p, 0);
            p = p->src[0];
        }
        if (!p || p->type != GGML_TYPE_F32 || !ggml_is_contiguous(p) ||
            ggml_nelements(p) != static_cast<int64_t>(B) * expect_s * expect_h * D) {
            return false;
        }
        tr.src_tensor = p;
        tr.direct_token_major = true;
        tr.row_stride = expect_h * D;
        tr.head_stride = D;
        tr.col_offset = 0u;
        return true;
    };

    auto trace_v_tok = [&](const ggml_tensor* head_t, AttnBranchTrace& tr, std::vector<int>& tr_owned) -> bool {
        tr = AttnBranchTrace{};
        tr.batch = B;
        tr.n_heads = H_kv;
        tr.seq = S_kv;
        tr.head_dim = D;
        const ggml_tensor* p = head_t;
        int idx = -1;
        auto loc_take = [&](const ggml_tensor* t) -> bool {
            if (!is_unclaimed_node(t, idx) || uses[t] != 1) return false;
            tr_owned.push_back(idx);
            return true;
        };
        if (p->op == GGML_OP_RESHAPE && p->src[0]) {
            if (!loc_take(p)) return false;
            p = p->src[0];
        }
        if (p->op == GGML_OP_CONT && p->src[0]) {
            if (!loc_take(p)) return false;
            p = p->src[0];
        }
        if (p->op == GGML_OP_PERMUTE && p->src[0] &&
            op_param_i32(p, 0) == 1 && op_param_i32(p, 1) == 0 &&
            op_param_i32(p, 2) == 2 && op_param_i32(p, 3) == 3) {
            // Two-step V flatten: [D, H, S, B] -> permute(0,2,1,3) -> [cont] -> [reshape(D, S, H*B)]
            // -> permute(1,0,2,3) -> cont -> [reshape(S, D, H*B)]
            if (!loc_take(p)) return false;
            p = p->src[0];
            if (p->op == GGML_OP_RESHAPE && p->src[0]) {
                if (!loc_take(p)) return false;
                p = p->src[0];
            }
            if (p->op == GGML_OP_CONT && p->src[0]) {
                if (!loc_take(p)) return false;
                p = p->src[0];
            }
            if (p->op != GGML_OP_PERMUTE || !p->src[0] ||
                op_param_i32(p, 0) != 0 || op_param_i32(p, 1) != 2 ||
                op_param_i32(p, 2) != 1 || op_param_i32(p, 3) != 3) {
                return false;
            }
            if (!loc_take(p)) return false;
            p = p->src[0];
        } else if (p->op == GGML_OP_PERMUTE && p->src[0] &&
                   op_param_i32(p, 0) == 1 && op_param_i32(p, 1) == 2 &&
                   op_param_i32(p, 2) == 0 && op_param_i32(p, 3) == 3) {
            if (!loc_take(p)) return false;
            p = p->src[0];
        } else {
            return false;
        }
        // Case A: Strided VIEW_4D([D, H_kv, S_kv, B]) of packed QKV
        if (p->op == GGML_OP_VIEW && p->src[0] &&
            p->ne[0] == static_cast<int64_t>(D) &&
            p->ne[1] == static_cast<int64_t>(H_kv) &&
            p->ne[2] == static_cast<int64_t>(S_kv) &&
            p->ne[3] == static_cast<int64_t>(B) &&
            (p->ne[3] == 1 || p->nb[3] == static_cast<size_t>(p->ne[2]) * p->nb[2]) &&
            p->nb[0] == sizeof(float) &&
            (p->nb[1] % sizeof(float)) == 0 && p->nb[1] >= static_cast<size_t>(D) * sizeof(float) &&
            (p->nb[2] % sizeof(float)) == 0 && (p->view_offs % sizeof(float)) == 0) {
            const ggml_tensor* qkv_base = p->src[0];
            const ggml_tensor* qkv_src = (qkv_base->op == GGML_OP_RESHAPE && qkv_base->src[0]) ? qkv_base->src[0] : qkv_base;
            if (qkv_src->type == GGML_TYPE_F32 && ggml_is_contiguous(qkv_src)) {
                if (is_unclaimed_node(p, idx) && uses[p] == 1) tr_owned.push_back(idx);
                tr.src_tensor = qkv_src;
                tr.direct_token_major = true;
                tr.row_stride = static_cast<uint32_t>(p->nb[2] / sizeof(float));
                tr.head_stride = static_cast<uint32_t>(p->nb[1] / sizeof(float));
                tr.col_offset = static_cast<uint32_t>(p->view_offs / sizeof(float));
                return true;
            }
        }
        // Case B: Contiguous [D, H_kv, S_kv, B]
        if (p->ne[0] == static_cast<int64_t>(D) &&
            p->ne[1] == static_cast<int64_t>(H_kv) &&
            p->ne[2] == static_cast<int64_t>(S_kv) &&
            p->ne[3] == static_cast<int64_t>(B)) {
            if (p->op == GGML_OP_RESHAPE && p->src[0] && is_unclaimed_node(p, idx) && uses[p] == 1) {
                tr_owned.push_back(idx);
                p = p->src[0];
            }
        } else {
            return false;
        }
        if (!p || p->type != GGML_TYPE_F32 || !ggml_is_contiguous(p) ||
            ggml_nelements(p) != static_cast<int64_t>(B) * S_kv * H_kv * D) {
            return false;
        }
        tr.src_tensor = p;
        tr.direct_token_major = true;
        tr.row_stride = H_kv * D;
        tr.head_stride = D;
        tr.col_offset = 0u;
        return true;
    };

    AttnBranchTrace qtr, ktr, vtr;
    std::vector<int> q_owned, k_owned, v_owned;
    const ggml_tensor* kv_k_cache = nullptr;
    const ggml_tensor* kv_v_cache = nullptr;
    uint32_t kv_write_pos = 0;
    uint32_t kv_max_tokens = 0;
    bool use_direct = false;
    bool v_is_tok_major = false;
    const ggml_tensor* final_q = nullptr;
    const ggml_tensor* final_k = nullptr;
    const ggml_tensor* final_v = nullptr;

    if (kv_is_f16) {
        // Pure-topological F16 KV-cache append + self-attention (streaming audio/encoder KV cache):
        //   K_view = VIEW_3D(k_cache [max_T*H], D, S_kv, H_q, nb1=2*H, nb2=2*D, off=0)
        //   V_view = VIEW_3D(v_cache [max_T, H], S_kv, D, H_q, nb1=2*max_T, nb2=2*D*max_T, off=0)
        //   k_cpy  = CPY(Kcur, VIEW_1D(k_cache, S_q*H, 2*H*t_write))
        //   v_cpy  = CPY(TRANSPOSE(RESHAPE_2D(Vcur)), VIEW_2D(v_cache, S_q, H, 2*max_T, 2*t_write))
        if (B != 1u || H_kv != H_q || raw_mask != nullptr) return;
        if (!trace_qk_tok(q_head, H_q, S_q, /*allow_scale=*/false, qtr, q_owned) ||
            qtr.has_norm || qtr.has_rope || qtr.col_offset != 0 ||
            qtr.row_stride != H_q * D || qtr.head_stride != D) {
            return;
        }
        const uint32_t H_dim = H_q * D;
        const size_t f16_sz = sizeof(uint16_t);
        int kh_i = -1, vh_i = -1;
        if (k_head->op == GGML_OP_VIEW && v_head->op == GGML_OP_VIEW &&
            k_head->src[0] && v_head->src[0] &&
            k_head->view_offs == 0 && v_head->view_offs == 0 &&
            k_head->src[0]->op == GGML_OP_NONE && v_head->src[0]->op == GGML_OP_NONE &&
            k_head->src[0]->type == GGML_TYPE_F16 && v_head->src[0]->type == GGML_TYPE_F16 &&
            is_unclaimed_node(k_head, kh_i) && uses[k_head] == 1 &&
            is_unclaimed_node(v_head, vh_i) && uses[v_head] == 1 &&
            k_head->nb[1] == static_cast<size_t>(H_dim) * f16_sz &&
            k_head->nb[2] == static_cast<size_t>(D) * f16_sz &&
            v_head->src[0]->ne[1] == static_cast<int64_t>(H_dim) &&
            v_head->src[0]->ne[0] >= static_cast<int64_t>(S_kv) &&
            v_head->nb[1] == static_cast<size_t>(v_head->src[0]->ne[0]) * f16_sz &&
            v_head->nb[2] == static_cast<size_t>(D) * v_head->nb[1] &&
            ggml_nelements(k_head->src[0]) == static_cast<int64_t>(v_head->src[0]->ne[0]) * H_dim) {
            const ggml_tensor* kc = k_head->src[0];
            const ggml_tensor* vc = v_head->src[0];
            const uint32_t max_t = static_cast<uint32_t>(vc->ne[0]);
            std::vector<int> kv_extra{kh_i, vh_i};
            // Find matching K cache CPY and V cache CPY among consumers of kc and vc
            const ggml_tensor* k_cur_t = nullptr;
            const ggml_tensor* v_cur_t = nullptr;
            uint32_t k_t_write = 0, v_t_write = 0;
            bool found_kc = false, found_vc = false;
            auto it_kc = consumers.find(kc);
            if (it_kc != consumers.end()) {
                for (int vi : it_kc->second) {
                    if (vi == kh_i || vi >= i || claimed[static_cast<size_t>(vi)]) continue;
                    const ggml_tensor* kv = ggml_graph_node(cgraph, vi);
                    if (kv->op != GGML_OP_VIEW || kv->src[0] != kc || uses[kv] != 1) continue;
                    if (ggml_nelements(kv) != static_cast<int64_t>(S_q) * H_dim) continue;
                    const size_t row_b = static_cast<size_t>(H_dim) * f16_sz;
                    if ((kv->view_offs % row_b) != 0) continue;
                    const int ci = find_single_consumer(kv, vi);
                    if (ci < 0 || ci >= i) continue;
                    const ggml_tensor* cp = ggml_graph_node(cgraph, ci);
                    if (cp->op != GGML_OP_CPY || cp->src[1] != kv || !cp->src[0] || uses[cp] != 0) continue;
                    const ggml_tensor* ks = cp->src[0];
                    std::vector<int> loc{vi, ci};
                    int guard = 0;
                    while (ks && guard++ < 4 && ks->op == GGML_OP_RESHAPE && ks->src[0]) {
                        int ri = -1;
                        if (is_unclaimed_node(ks, ri) && uses[ks] == 1) loc.push_back(ri);
                        ks = ks->src[0];
                    }
                    if (!ks || ks->type != GGML_TYPE_F32 || !ggml_is_contiguous(ks) ||
                        ggml_nelements(ks) != static_cast<int64_t>(S_q) * H_dim) continue;
                    k_cur_t = ks;
                    k_t_write = static_cast<uint32_t>(kv->view_offs / row_b);
                    kv_extra.insert(kv_extra.end(), loc.begin(), loc.end());
                    found_kc = true;
                    break;
                }
            }
            auto it_vc = consumers.find(vc);
            if (found_kc && it_vc != consumers.end()) {
                for (int vi : it_vc->second) {
                    if (vi == vh_i || vi >= i || claimed[static_cast<size_t>(vi)]) continue;
                    const ggml_tensor* vv = ggml_graph_node(cgraph, vi);
                    if (vv->op != GGML_OP_VIEW || vv->src[0] != vc || uses[vv] != 1) continue;
                    if (vv->ne[0] != static_cast<int64_t>(S_q) || vv->ne[1] != static_cast<int64_t>(H_dim) ||
                        vv->nb[1] != static_cast<size_t>(max_t) * f16_sz || (vv->view_offs % f16_sz) != 0) continue;
                    const int ci = find_single_consumer(vv, vi);
                    if (ci < 0 || ci >= i) continue;
                    const ggml_tensor* cp = ggml_graph_node(cgraph, ci);
                    if (cp->op != GGML_OP_CPY || cp->src[1] != vv || !cp->src[0] || uses[cp] != 0) continue;
                    const ggml_tensor* vs = cp->src[0];
                    std::vector<int> loc{vi, ci};
                    if (vs->op == GGML_OP_TRANSPOSE ||
                        (vs->op == GGML_OP_PERMUTE && op_param_i32(vs, 0) == 1 && op_param_i32(vs, 1) == 0)) {
                        int ti = -1;
                        if (!is_unclaimed_node(vs, ti) || uses[vs] != 1) continue;
                        loc.push_back(ti);
                        vs = vs->src[0];
                    } else {
                        continue;
                    }
                    int guard = 0;
                    while (vs && guard++ < 4 && vs->op == GGML_OP_RESHAPE && vs->src[0]) {
                        int ri = -1;
                        if (is_unclaimed_node(vs, ri) && uses[vs] == 1) loc.push_back(ri);
                        vs = vs->src[0];
                    }
                    if (!vs || vs->type != GGML_TYPE_F32 || !ggml_is_contiguous(vs) ||
                        ggml_nelements(vs) != static_cast<int64_t>(S_q) * H_dim) continue;
                    v_cur_t = vs;
                    v_t_write = static_cast<uint32_t>(vv->view_offs / f16_sz);
                    kv_extra.insert(kv_extra.end(), loc.begin(), loc.end());
                    found_vc = true;
                    break;
                }
            }
            if (!found_kc || !found_vc || k_t_write != v_t_write ||
                k_t_write + S_q > max_t || S_kv > max_t) {
                return;
            }
            use_direct = true;
            final_q = qtr.src_tensor;
            final_k = k_cur_t;
            final_v = v_cur_t;
            kv_k_cache = kc;
            kv_v_cache = vc;
            kv_write_pos = k_t_write;
            kv_max_tokens = max_t;
            owned.insert(owned.end(), q_owned.begin(), q_owned.end());
            owned.insert(owned.end(), kv_extra.begin(), kv_extra.end());
        } else {
            return;
        }
    } else {
    bool direct_ok = trace_qk_tok(q_head, H_q, S_q, /*allow_scale=*/true, qtr, q_owned) &&
                     trace_qk_tok(k_head, H_kv, S_kv, /*allow_scale=*/true, ktr, k_owned) &&
                     trace_v_tok(v_head, vtr, v_owned);
    if (direct_ok) {
        if (qtr.has_norm != ktr.has_norm || qtr.has_norm_weight != ktr.has_norm_weight ||
            qtr.has_rope != ktr.has_rope) {
            direct_ok = false;
        }
        if (qtr.has_rope && (qtr.pe_leaf != ktr.pe_leaf || qtr.rope_interleaved != ktr.rope_interleaved ||
                             qtr.rot_dim != ktr.rot_dim || qtr.pe_tok_offset != ktr.pe_tok_offset ||
                             S_q != S_kv || B != 1u)) {
            direct_ok = false;
        }
    }

    if (direct_ok) {
        use_direct = true;
        final_q = qtr.src_tensor;
        final_k = ktr.src_tensor;
        final_v = vtr.src_tensor;
        owned.insert(owned.end(), q_owned.begin(), q_owned.end());
        owned.insert(owned.end(), k_owned.begin(), k_owned.end());
        owned.insert(owned.end(), v_owned.begin(), v_owned.end());
    } else {
        // Fallback: raw head-major Q/K ([D, S, H, B]), accepting EITHER:
        //   (a) token-major V unwrapped via trace_v_tok (e.g. streaming DiT v_total = CONCAT(..., dim=2)), OR
        //   (b) head-major V unwrapped via CONT(PERMUTE(v_hm, 1,0,2,3)) (e.g. ONNX dynamic KV-cache).
        // Also unwrap double-permute identity on K (RESHAPE <- PERMUTE(0,2,1,3) <- PERMUTE(0,2,1,3) <- keys)
        // so resident_ion hits zero-copy directly on `keys`!
        const ggml_tensor* kh_eff = k_head;
        std::vector<int> k_hm_owned;
        if (kh_eff->op == GGML_OP_RESHAPE && kh_eff->src[0] &&
            kh_eff->src[0]->op == GGML_OP_PERMUTE && kh_eff->src[0]->src[0] &&
            op_param_i32(kh_eff->src[0], 0) == 0 && op_param_i32(kh_eff->src[0], 1) == 2 &&
            op_param_i32(kh_eff->src[0], 2) == 1 && op_param_i32(kh_eff->src[0], 3) == 3 &&
            kh_eff->src[0]->src[0]->op == GGML_OP_PERMUTE && kh_eff->src[0]->src[0]->src[0] &&
            op_param_i32(kh_eff->src[0]->src[0], 0) == 0 && op_param_i32(kh_eff->src[0]->src[0], 1) == 2 &&
            op_param_i32(kh_eff->src[0]->src[0], 2) == 1 && op_param_i32(kh_eff->src[0]->src[0], 3) == 3) {
            const ggml_tensor* orig_k = kh_eff->src[0]->src[0]->src[0];
            if (orig_k && orig_k->type == GGML_TYPE_F32 && ggml_is_contiguous(orig_k) &&
                orig_k->ne[0] == static_cast<int64_t>(D) && orig_k->ne[1] == static_cast<int64_t>(S_kv) &&
                orig_k->ne[2] * orig_k->ne[3] == static_cast<int64_t>(H_kv_N)) {
                int ri = -1, p1i = -1, p2i = -1;
                if (is_unclaimed_node(kh_eff, ri) && uses[kh_eff] == 1 &&
                    is_unclaimed_node(kh_eff->src[0], p1i) && uses[kh_eff->src[0]] == 1) {
                    k_hm_owned.push_back(ri);
                    k_hm_owned.push_back(p1i);
                    if (is_unclaimed_node(kh_eff->src[0]->src[0], p2i) && uses[kh_eff->src[0]->src[0]] == 1) {
                        k_hm_owned.push_back(p2i);
                    }
                    kh_eff = orig_k;
                }
            }
        }

        if (!ggml_is_contiguous(q_head) || !ggml_is_contiguous(kh_eff)) return;

        AttnBranchTrace vtr_fb;
        std::vector<int> v_fb_owned;
        if (trace_v_tok(v_head, vtr_fb, v_fb_owned) && vtr_fb.col_offset == 0 &&
            vtr_fb.row_stride == H_kv * D && vtr_fb.head_stride == D) {
            final_q = q_head;
            final_k = kh_eff;
            final_v = vtr_fb.src_tensor;
            v_is_tok_major = true;
            owned.insert(owned.end(), k_hm_owned.begin(), k_hm_owned.end());
            owned.insert(owned.end(), v_fb_owned.begin(), v_fb_owned.end());
        } else {
            std::vector<int> v_hm_owned;
            const ggml_tensor* vp = v_head;
            int vidx = -1;
            bool v_hm_ok = true;
            if (vp->op == GGML_OP_RESHAPE && vp->src[0]) {
                if (is_unclaimed_node(vp, vidx) && uses[vp] == 1) { v_hm_owned.push_back(vidx); vp = vp->src[0]; }
                else v_hm_ok = false;
            }
            if (v_hm_ok && vp->op == GGML_OP_CONT && vp->src[0]) {
                if (is_unclaimed_node(vp, vidx) && uses[vp] == 1) { v_hm_owned.push_back(vidx); vp = vp->src[0]; }
                else v_hm_ok = false;
            }
            if (v_hm_ok && vp->op == GGML_OP_PERMUTE && vp->src[0] &&
                op_param_i32(vp, 0) == 1 && op_param_i32(vp, 1) == 0 &&
                op_param_i32(vp, 2) == 2 && op_param_i32(vp, 3) == 3 &&
                is_unclaimed_node(vp, vidx) && uses[vp] == 1) {
                v_hm_owned.push_back(vidx);
                vp = vp->src[0];
            } else {
                v_hm_ok = false;
            }
            if (!v_hm_ok || !vp || vp->type != GGML_TYPE_F32 || !ggml_is_contiguous(vp) ||
                vp->ne[0] != static_cast<int64_t>(D) || vp->ne[1] != static_cast<int64_t>(S_kv) ||
                vp->ne[2] * vp->ne[3] != static_cast<int64_t>(H_kv_N)) {
                return;
            }
            final_q = q_head;
            final_k = kh_eff;
            final_v = vp;
            owned.insert(owned.end(), k_hm_owned.begin(), k_hm_owned.end());
            owned.insert(owned.end(), v_hm_owned.begin(), v_hm_owned.end());
        }
    }
    } // end else (!kv_is_f16)

    // 4. Optional T5/UMT5 per-head relative position bias subgraph:
    //    bias = CONT(PERMUTE(GET_ROWS(rel_bias_w [H_q, n_bkt], buckets [S_kv, S_q]), 2, 0, 1, 3))
    //    mask = bias  OR  ADD(REPEAT(pad_mask, bias), bias)  OR  ADD(pad_mask, bias)
    const ggml_tensor* base_mask = raw_mask;
    const ggml_tensor* rel_table = nullptr;
    const ggml_tensor* rel_buckets = nullptr;
    auto try_match_bias_chain = [&](const ggml_tensor* m, std::vector<int>& chain_owned,
                                    const ggml_tensor*& tbl_out, const ggml_tensor*& bkt_out) -> bool {
        if (!m || m->op != GGML_OP_CONT || !m->src[0] || m->src[0]->op != GGML_OP_PERMUTE) return false;
        int ci = -1, pi = -1, gi = -1;
        if (!is_unclaimed_node(m, ci) || uses[m] != 1) return false;
        const ggml_tensor* pm = m->src[0];
        if (!is_unclaimed_node(pm, pi) || uses[pm] != 1) return false;
        if (op_param_i32(pm, 0) != 2 || op_param_i32(pm, 1) != 0 ||
            op_param_i32(pm, 2) != 1 || op_param_i32(pm, 3) != 3) {
            return false;
        }
        const ggml_tensor* gr = pm->src[0];
        std::vector<int> local_owned{ci, pi};
        // Unwrap optional RESHAPE_3D([H_q, S_kv, S_q]) emitted by ggml_ext_embedding after GET_ROWS
        if (gr && gr->op == GGML_OP_RESHAPE && gr->src[0] &&
            gr->ne[0] == static_cast<int64_t>(H_q) &&
            gr->ne[1] == static_cast<int64_t>(S_kv) &&
            gr->ne[2] == static_cast<int64_t>(S_q) && gr->ne[3] == 1) {
            int ri = -1;
            if (!is_unclaimed_node(gr, ri) || uses[gr] != 1) return false;
            local_owned.push_back(ri);
            gr = gr->src[0];
        }
        if (!gr || gr->op != GGML_OP_GET_ROWS || !gr->src[0] || !gr->src[1]) return false;
        if (!is_unclaimed_node(gr, gi) || uses[gr] != 1) return false;
        local_owned.push_back(gi);
        const ggml_tensor* tbl = gr->src[0];
        const ggml_tensor* bkt = gr->src[1];
        // Unwrap optional RESHAPE_3D/RESHAPE_1D chain on bucket indices (shared across layers -> don't force-claim if uses > 1)
        int rguard = 0;
        while (bkt && bkt->op == GGML_OP_RESHAPE && bkt->src[0] && rguard++ < 4) {
            int bi = -1;
            if (is_unclaimed_node(bkt, bi) && uses[bkt] == 1) {
                local_owned.push_back(bi);
            }
            bkt = bkt->src[0];
        }
        if (tbl->ne[0] != static_cast<int64_t>(H_q) || tbl->ne[1] < 1 ||
            tbl->ne[2] != 1 || tbl->ne[3] != 1 ||
            !bkt || bkt->type != GGML_TYPE_I32 ||
            ggml_nelements(bkt) != static_cast<int64_t>(S_kv) * S_q) {
            return false;
        }
        chain_owned.insert(chain_owned.end(), local_owned.begin(), local_owned.end());
        tbl_out = tbl;
        bkt_out = bkt;
        return true;
    };

    if (raw_mask) {
        std::vector<int> bias_owned;
        if (try_match_bias_chain(raw_mask, bias_owned, rel_table, rel_buckets)) {
            owned.insert(owned.end(), bias_owned.begin(), bias_owned.end());
            base_mask = nullptr;
        } else if (raw_mask->op == GGML_OP_ADD && raw_mask->src[0] && raw_mask->src[1]) {
            int ai = -1;
            if (is_unclaimed_node(raw_mask, ai) && uses[raw_mask] == 1) {
                const ggml_tensor* other = nullptr;
                if (try_match_bias_chain(raw_mask->src[1], bias_owned, rel_table, rel_buckets)) {
                    other = raw_mask->src[0];
                } else if (try_match_bias_chain(raw_mask->src[0], bias_owned, rel_table, rel_buckets)) {
                    other = raw_mask->src[1];
                }
                if (other && rel_table && rel_buckets) {
                    bias_owned.push_back(ai);
                    int ri = -1;
                    if (other->op == GGML_OP_REPEAT && other->src[0] &&
                        is_unclaimed_node(other, ri) && uses[other] == 1) {
                        bias_owned.push_back(ri);
                        other = other->src[0];
                    }
                    owned.insert(owned.end(), bias_owned.begin(), bias_owned.end());
                    base_mask = other;
                }
            }
        }
    }

    // Unwrap broadcast-per-head attention mask (exclusive OR shared across layers):
    //   RESHAPE_3D(T_k, T_q, B*H) <- CONT <- REPEAT([T_k, T_q, H, B]) <- [RESHAPE_4D] <- mask
    bool mask_per_batch = false;
    if (base_mask && !rel_table && base_mask->ne[2] == static_cast<int64_t>(B * H_q) && base_mask->ne[3] == 1) {
        std::vector<int> m_owned;
        const ggml_tensor* mp = base_mask;
        int mi = -1;
        bool ok = true;
        bool can_claim_chain = true;
        auto try_claim_mask_node = [&](const ggml_tensor* node) {
            if (can_claim_chain && is_unclaimed_node(node, mi) && uses[node] == 1) {
                m_owned.push_back(mi);
            } else {
                can_claim_chain = false;
            }
        };
        if (mp->op == GGML_OP_RESHAPE && mp->src[0]) {
            try_claim_mask_node(mp);
            mp = mp->src[0];
        }
        if (mp && mp->op == GGML_OP_CONT && mp->src[0]) {
            try_claim_mask_node(mp);
            mp = mp->src[0];
        }
        if (mp && mp->op == GGML_OP_REPEAT && mp->src[0] &&
            mp->ne[2] == static_cast<int64_t>(H_q) && mp->ne[3] == static_cast<int64_t>(B)) {
            try_claim_mask_node(mp);
            mp = mp->src[0];
            if (mp && mp->op == GGML_OP_RESHAPE && mp->src[0] &&
                mp->ne[2] == 1 && mp->ne[3] == static_cast<int64_t>(B)) {
                try_claim_mask_node(mp);
                mp = mp->src[0];
            }
            const bool mask_3d_ok = (mp && mp->ne[0] == static_cast<int64_t>(S_kv) &&
                                     mp->ne[1] == static_cast<int64_t>(S_q) &&
                                     (mp->ne[2] == 1 || mp->ne[2] == static_cast<int64_t>(B)) &&
                                     mp->ne[3] == 1);
            const bool mask_4d_ok = (mp && mp->ne[0] == static_cast<int64_t>(S_kv) &&
                                     mp->ne[1] == static_cast<int64_t>(S_q) &&
                                     mp->ne[2] == 1 && mp->ne[3] == static_cast<int64_t>(B));
            if (mask_3d_ok || mask_4d_ok) {
                owned.insert(owned.end(), m_owned.begin(), m_owned.end());
                base_mask = mp;
                mask_per_batch = (B > 1u && (mask_4d_ok || mp->ne[2] == static_cast<int64_t>(B)));
            } else {
                ok = false;
            }
        } else {
            ok = false;
        }
        if (!ok) return;
    }

    // Validate base_mask dimensions if present (2D broadcast, 3D per-head [S_kv, S_q, H_q, 1],
    // or per-batch [S_kv, S_q, B, 1] / [S_kv, S_q, 1, B])
    if (base_mask && !mask_per_batch &&
        (base_mask->ne[2] != 1 && base_mask->ne[2] != static_cast<int64_t>(H_q))) {
        return;
    }
    if (base_mask && !mask_per_batch && base_mask->ne[3] != 1) return;

    SdGraphSegment seg;
    seg.kind = SdGraphSegment::Kind::JointAttention;
    seg.output = out_cur;
    seg.attn_q = final_q;
    seg.attn_k = final_k;
    seg.attn_v = final_v;
    seg.attn_mask = base_mask;
    seg.attn_mask_per_batch = mask_per_batch;
    seg.attn_rel_bias_table = rel_table;
    seg.attn_rel_bias_buckets = rel_buckets;
    seg.attn_scale = attn_scale * (use_direct ? (qtr.absorbed_scale * ktr.absorbed_scale) : 1.0f);
    seg.attn_direct_token_major = use_direct;
    seg.attn_v_is_token_major = v_is_tok_major;
    seg.attn_kv_k_cache = kv_k_cache;
    seg.attn_kv_v_cache = kv_v_cache;
    seg.attn_kv_write_pos = kv_write_pos;
    seg.attn_kv_max_tokens = kv_max_tokens;
    seg.attn_batch = B;
    seg.attn_n_heads = H_q;
    seg.attn_n_kv_heads = H_kv;
    seg.attn_head_dim = D;
    seg.attn_s_q = S_q;
    seg.attn_s_kv = S_kv;
    if (use_direct) {
        seg.attn_q_row_stride = qtr.row_stride;
        seg.attn_k_row_stride = ktr.row_stride;
        seg.attn_v_row_stride = vtr.row_stride;
        seg.attn_q_head_stride = qtr.head_stride;
        seg.attn_k_head_stride = ktr.head_stride;
        seg.attn_v_head_stride = vtr.head_stride;
        seg.attn_q_col_offset = qtr.col_offset;
        seg.attn_k_col_offset = ktr.col_offset;
        seg.attn_v_col_offset = vtr.col_offset;
        seg.attn_has_qk_norm = qtr.has_norm;
        seg.attn_has_qk_norm_weight = qtr.has_norm_weight;
        seg.attn_qk_norm_eps = qtr.norm_eps;
        seg.attn_q_norm_w = qtr.norm_w;
        seg.attn_k_norm_w = ktr.norm_w;
        seg.attn_apply_rope = qtr.has_rope;
        seg.attn_rope_interleaved = qtr.rope_interleaved;
        seg.attn_rot_dim = qtr.rot_dim;
        seg.attn_pe = qtr.pe_leaf;
        seg.attn_pe_tok_offset = qtr.pe_tok_offset;
    }
    claim(seg, owned);
}

bool SegmentPlanner::merge_all(std::vector<SdGraphSegment>& out) {
    // Exact fixpoint verification of deferral hazards against actual claimed NPU producers:
    // any optimistic NPU-resident input that was NOT actually produced by a surviving NPU
    // segment (or a contiguous alias of one) is not resident in ResidentBf16Pool and must
    // be protected from intervening GGML-buffer overwrites.
    {
        std::vector<uint8_t> alive(raw_segs.size(), 1u);
        bool changed = true;
        while (changed) {
            changed = false;
            std::unordered_set<const ggml_tensor*> resident_outs;
            resident_outs.reserve(raw_segs.size() * 2u);
            for (size_t s = 0; s < raw_segs.size(); ++s) {
                if (!alive[s] || !raw_segs[s].output) continue;
                const ggml_tensor* o = raw_segs[s].output;
                if (o->type == GGML_TYPE_F32 && ggml_is_contiguous(o)) {
                    resident_outs.insert(o);
                }
            }
            // Propagate through contiguous metadata aliases (matching ResidentBf16Pool::try_propagate_alias)
            for (int k = 0; k < n_nodes; ++k) {
                const ggml_tensor* kn = ggml_graph_node(cgraph, k);
                if (!kn || !kn->src[0]) continue;
                if ((kn->op == GGML_OP_RESHAPE || kn->op == GGML_OP_VIEW ||
                     kn->op == GGML_OP_PERMUTE || kn->op == GGML_OP_TRANSPOSE) &&
                    kn->type == GGML_TYPE_F32 && ggml_is_contiguous(kn) &&
                    resident_outs.count(kn->src[0]) > 0) {
                    resident_outs.insert(kn);
                }
            }
            for (size_t s = 0; s < raw_segs.size(); ++s) {
                if (!alive[s] || raw_segs[s].owned_nodes.size() < 2u) continue;
                const auto& seg = raw_segs[s];
                const ggml_tensor* safe_inputs[20];
                size_t n_safe_inputs = 0;
                auto add_if_res = [&](const ggml_tensor* t) {
                    if (t && resident_outs.count(t) > 0 && n_safe_inputs < 20u) safe_inputs[n_safe_inputs++] = t;
                };
                auto add_uncond = [&](const ggml_tensor* t) {
                    if (t && n_safe_inputs < 20u) safe_inputs[n_safe_inputs++] = t;
                };
                add_if_res(seg.input);
                add_if_res(seg.attn_q);
                add_if_res(seg.attn_k);
                add_if_res(seg.attn_v);
                add_if_res(seg.attn_p_rel);
                add_if_res(seg.elem_b);
                add_if_res(seg.concat_b);
                add_if_res(seg.glu_up_input);
                add_if_res(seg.lin_residual);
                add_if_res(seg.gres_residual);
                add_if_res(seg.adaln_scale);
                add_if_res(seg.adaln_scale1);
                add_if_res(seg.adaln_shift);
                add_if_res(seg.adaln_shift1);
                add_if_res(seg.gres_gate);
                add_if_res(seg.gres_gate1);
                // NPU dual-mask kernels read adaln_mask/gres_mask directly and never read the absorbed REPEAT_4D node.
                add_uncond(seg.adaln_mask_rep);
                add_uncond(seg.gres_mask_rep);
                if (has_deferral_hazard(seg.owned_nodes, safe_inputs, n_safe_inputs)) {
                    // Downgrade multi-node JointAttention to single-node raw FLASH_ATTN_EXT (0 deferral)
                    bool downgraded = false;
                    if (seg.kind == SdGraphSegment::Kind::JointAttention) {
                        for (int oi : seg.owned_nodes) {
                            const ggml_tensor* on = ggml_graph_node(cgraph, oi);
                            if (on && on->op == GGML_OP_FLASH_ATTN_EXT) {
                                SdGraphSegment raw;
                                raw.kind = SdGraphSegment::Kind::JointAttention;
                                raw.output = on;
                                raw.attn_q = on->src[0];
                                raw.attn_k = on->src[1];
                                raw.attn_v = on->src[2];
                                raw.attn_mask = on->src[3];
                                float rs = op_param_f32(on, 0);
                                if (rs == 0.0f) rs = 1.0f / std::sqrt(static_cast<float>(on->src[0]->ne[0]));
                                raw.attn_scale = rs;
                                raw.attn_direct_token_major = false;
                                raw.attn_batch = static_cast<uint32_t>(on->src[0]->ne[3]);
                                raw.attn_n_heads = static_cast<uint32_t>(on->src[0]->ne[2]);
                                raw.attn_n_kv_heads = static_cast<uint32_t>(on->src[1]->ne[2]);
                                raw.attn_head_dim = static_cast<uint32_t>(on->src[0]->ne[0]);
                                raw.attn_s_q = static_cast<uint32_t>(on->src[0]->ne[1]);
                                raw.attn_s_kv = static_cast<uint32_t>(on->src[1]->ne[1]);
                                raw.owned_nodes = {oi};
                                raw.last_node_idx = oi;
                                raw_segs[s] = std::move(raw);
                                downgraded = true;
                                break;
                            }
                        }
                    }
                    if (!downgraded) alive[s] = 0u;
                    changed = true;
                }
            }
        }
        std::vector<SdGraphSegment> kept;
        kept.reserve(raw_segs.size());
        for (size_t s = 0; s < raw_segs.size(); ++s) {
            if (alive[s]) kept.push_back(std::move(raw_segs[s]));
        }
        raw_segs = std::move(kept);
    }

    // Build final resident-safe tensor set (outputs of surviving raw_segs + contiguous metadata aliases)
    // and absorbed dual-mask REPEAT_4D set so is_merge_safe_multi recognizes resident_ion-backed
    // external inputs (immune to ggml_gallocr buffer reuse) during composite fusion.
    std::unordered_set<const ggml_tensor*> merge_resident_safe;
    merge_resident_safe.reserve(raw_segs.size() * 2u);
    for (const auto& s : raw_segs) {
        if (s.output && s.output->type == GGML_TYPE_F32 && ggml_is_contiguous(s.output)) {
            merge_resident_safe.insert(s.output);
        }
        if (s.adaln_mask_rep) merge_resident_safe.insert(s.adaln_mask_rep);
        if (s.gres_mask_rep) merge_resident_safe.insert(s.gres_mask_rep);
    }
    for (int k = 0; k < n_nodes; ++k) {
        const ggml_tensor* kn = ggml_graph_node(cgraph, k);
        if (!kn || !kn->src[0]) continue;
        if ((kn->op == GGML_OP_RESHAPE || kn->op == GGML_OP_VIEW ||
             kn->op == GGML_OP_PERMUTE || kn->op == GGML_OP_TRANSPOSE) &&
            kn->type == GGML_TYPE_F32 && ggml_is_contiguous(kn) &&
            merge_resident_safe.count(kn->src[0]) > 0) {
            merge_resident_safe.insert(kn);
        }
    }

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
    // Precompute per-node memory ranges once for O(1)-stamp merge safety verification.
    struct NodeMemRange {
        const void* buf = nullptr;
        uintptr_t lo = 0;
        uintptr_t hi = 0;
        bool writes = false;
    };
    std::vector<NodeMemRange> node_mem(static_cast<size_t>(n_nodes));
    std::vector<int> write_nodes;
    write_nodes.reserve(static_cast<size_t>(n_nodes));
    for (int ni = 0; ni < n_nodes; ++ni) {
        const ggml_tensor* nd = ggml_graph_node(cgraph, ni);
        auto& nm = node_mem[static_cast<size_t>(ni)];
        if (nd && nd->data &&
            nd->op != GGML_OP_NONE && nd->op != GGML_OP_VIEW && nd->op != GGML_OP_RESHAPE &&
            nd->op != GGML_OP_PERMUTE && nd->op != GGML_OP_TRANSPOSE) {
            nm.buf = nd->buffer;
            nm.lo = reinterpret_cast<uintptr_t>(nd->data);
            nm.hi = nm.lo + ggml_nbytes(nd);
            nm.writes = true;
            write_nodes.push_back(ni);
        }
    }
    std::vector<uint32_t> own_stamp(static_cast<size_t>(n_nodes), 0u);
    uint32_t cur_own_stamp = 0u;

    // Verify that deferring all nodes in `cand_owned` to `cand_owned.back()` is safe against
    // any intervening unowned node `k` (both topological consumer inversions and ggml_gallocr
    // buffer reuse clobbering an external input before the merged segment executes).
    auto is_merge_safe_multi = [&](const std::vector<int>& cand_owned,
                                   const std::vector<const ggml_tensor*>& seg_outs) -> bool {
        (void)seg_outs;
        if (cand_owned.size() <= 1) return true;
        std::vector<int> sorted = cand_owned;
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        const int first = sorted.front();
        const int last = sorted.back();
        if (last - first + 1 == static_cast<int>(sorted.size())) return true; // Contiguous: zero intervening nodes

        if (++cur_own_stamp == 0u) {
            std::fill(own_stamp.begin(), own_stamp.end(), 0u);
            cur_own_stamp = 1u;
        }
        for (int oi : sorted) {
            if (oi >= 0 && oi < n_nodes) own_stamp[static_cast<size_t>(oi)] = cur_own_stamp;
        }

        // 1. O(owned) check: no intervening unowned node may consume any owned node.
        for (int oi : sorted) {
            const ggml_tensor* on = ggml_graph_node(cgraph, oi);
            auto cit = consumers.find(on);
            if (cit == consumers.end()) continue;
            for (int cj : cit->second) {
                if (cj > first && cj < last && own_stamp[static_cast<size_t>(cj)] != cur_own_stamp) {
                    return false;
                }
            }
        }

        // 2. Collect unique external non-weight inputs that may be overwritten by intervening nodes.
        struct ExtInput {
            const ggml_tensor* tensor;
            const ggml_tensor* base;
            const void* buf;
            uintptr_t lo;
            uintptr_t hi;
            int prod_idx;
        };
        std::vector<ExtInput> ext_inputs;
        ext_inputs.reserve(sorted.size());
        for (int oi : sorted) {
            const ggml_tensor* on = ggml_graph_node(cgraph, oi);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor* src = on->src[s];
                if (!src || !src->data) continue;
                const int sidx = node_index(src);
                if (sidx >= 0 && own_stamp[static_cast<size_t>(sidx)] == cur_own_stamp) continue;
                if (merge_resident_safe.count(src) > 0) continue;
                if (src->buffer && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) continue;
                const ggml_tensor* base = src;
                while (base->view_src) base = base->view_src;
                const int pidx = std::max(sidx, node_index(base));
                if (pidx >= last - 1) continue;
                const uintptr_t i_lo = reinterpret_cast<uintptr_t>(src->data);
                const uintptr_t i_hi = i_lo + ggml_nbytes(src);
                bool dup = false;
                for (auto& ex : ext_inputs) {
                    if (ex.tensor == src) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) ext_inputs.push_back({src, base, src->buffer, i_lo, i_hi, pidx});
            }
        }
        if (ext_inputs.empty()) return true;

        // 3. Scan only compute-writing nodes in (first, last).
        auto it_w = std::upper_bound(write_nodes.begin(), write_nodes.end(), first);
        for (; it_w != write_nodes.end() && *it_w < last; ++it_w) {
            const int k = *it_w;
            if (own_stamp[static_cast<size_t>(k)] == cur_own_stamp) continue;
            const ggml_tensor* kn = ggml_graph_node(cgraph, k);
            const auto& nm = node_mem[static_cast<size_t>(k)];
            for (const auto& ext : ext_inputs) {
                if (kn == ext.tensor || kn == ext.base || k <= ext.prod_idx) continue;
                if (nm.buf && ext.buf && nm.buf != ext.buf) continue;
                if (nm.lo < ext.hi && ext.lo < nm.hi) return false;
            }
        }
        return true;
    };
    auto is_merge_safe = [&](const std::vector<int>& cand_owned, const ggml_tensor* seg_out) -> bool {
        return is_merge_safe_multi(cand_owned, {seg_out});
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

    // 2. Merge Transformer/DiT/ViT block-level composites into stage1:
    std::vector<SdGraphSegment> stage1;
    stage1.reserve(raw_segs.size());
    for (auto& rn : out) stage1.push_back(std::move(rn));
    out.clear();

    //    2a. [AdaLNZero +] Dual DQ2 Linear(W1, W3) + Glu2D (SwiGLU/GeGLU) -> 1 launch, in-LMEM!
    //    2b. [AdaLNZero/Norm2D +] Linear2D (+bias) + Split-GLU -> 1 launch!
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
                        raw_segs[it_a->second].adaln_mod_frames == 1u &&
                        !raw_segs[it_a->second].adaln_mask &&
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
                            f.adaln_mod_row_stride = ad.adaln_mod_row_stride;
                            f.adaln_scale_elem_off = ad.adaln_scale_elem_off;
                            f.adaln_shift_elem_off = ad.adaln_shift_elem_off;
                            f.owned_nodes = std::move(cand_owned);
                            merged[it_a->second] = 1u;
                        }
                    }
                    finalize_owned(f);
                    stage1.push_back(std::move(f));
                    continue;
                }
            }
        } else {
            // 2b. [AdaLNZero/Norm2D +] Linear2D (+bias) + Split-GLU -> 1 launch!
            auto it_l = seg_by_out.find(glu.input);
            if (it_l != seg_by_out.end() && !merged[it_l->second] &&
                raw_segs[it_l->second].kind == SdGraphSegment::Kind::Linear2D &&
                uses[raw_segs[it_l->second].output] == 1) {
                const auto& lin = raw_segs[it_l->second];
                if ((lin.weight->ne[0] % 16) != 0 || (lin.weight->ne[1] % 16) != 0) continue;
                SdGraphSegment f;
                f.kind = SdGraphSegment::Kind::FusedLinearGlu;
                f.input = lin.input;
                f.output = glu.output;
                f.weight = lin.weight;
                f.bias = lin.bias;
                f.has_glu = true;
                f.glu_act = glu.glu_act;
                f.glu_swapped = glu.glu_swapped;
                append_owned_sorted(f.owned_nodes, lin.owned_nodes);
                append_owned_sorted(f.owned_nodes, glu.owned_nodes);
                if (!is_merge_safe(f.owned_nodes, f.output)) continue;
                merged[it_l->second] = merged[sg] = 1u;

                // Absorb feeding AdaLNZero or Norm2D if single consumer!
                auto it_pre = seg_by_out.find(lin.input);
                if (it_pre != seg_by_out.end() && !merged[it_pre->second] &&
                    uses[raw_segs[it_pre->second].output] == 1) {
                    const auto& pre = raw_segs[it_pre->second];
                    if (pre.kind == SdGraphSegment::Kind::AdaLNZero && pre.adaln_mod_frames == 1u &&
                        !pre.adaln_mask) {
                        std::vector<int> cand_owned = f.owned_nodes;
                        append_owned_sorted(cand_owned, pre.owned_nodes);
                        if (is_merge_safe(cand_owned, f.output)) {
                            f.kind = SdGraphSegment::Kind::FusedAdaLnLinearGlu;
                            f.input = pre.input;
                            f.adaln_rms = pre.adaln_rms;
                            f.eps = pre.eps;
                            f.adaln_norm_w = pre.adaln_norm_w;
                            f.adaln_norm_b = pre.adaln_norm_b;
                            f.adaln_scale = pre.adaln_scale;
                            f.adaln_shift = pre.adaln_shift;
                            f.adaln_mod_row_stride = pre.adaln_mod_row_stride;
                            f.adaln_scale_elem_off = pre.adaln_scale_elem_off;
                            f.adaln_shift_elem_off = pre.adaln_shift_elem_off;
                            f.owned_nodes = std::move(cand_owned);
                            merged[it_pre->second] = 1u;
                        }
                    } else if (pre.kind == SdGraphSegment::Kind::Norm2D) {
                        std::vector<int> cand_owned = f.owned_nodes;
                        append_owned_sorted(cand_owned, pre.owned_nodes);
                        if (is_merge_safe(cand_owned, f.output)) {
                            f.kind = SdGraphSegment::Kind::FusedNormLinearGlu;
                            f.input = pre.input;
                            f.norm_rms = pre.norm_rms;
                            f.eps = pre.eps;
                            f.norm_w = pre.norm_w;
                            f.norm_b = pre.norm_b;
                            f.owned_nodes = std::move(cand_owned);
                            merged[it_pre->second] = 1u;
                        }
                    }
                }
                finalize_owned(f);
                stage1.push_back(std::move(f));
            }
        }
    }

    // 2c. Linear2D + Norm2D(RMS) + GatedResidual (Z-Image Out/W2 post-norm + tanh gate) -> 1 launch!
    for (size_t sgr = 0; sgr < raw_segs.size(); ++sgr) {
        if (merged[sgr] || raw_segs[sgr].kind != SdGraphSegment::Kind::GatedResidual ||
            raw_segs[sgr].gres_mod_frames != 1u || raw_segs[sgr].gres_mask != nullptr) continue;
        const auto& gr = raw_segs[sgr];
        auto it_n = seg_by_out.find(gr.input);
        if (it_n == seg_by_out.end() || merged[it_n->second]) continue;
        const auto& nm = raw_segs[it_n->second];
        if (nm.kind != SdGraphSegment::Kind::Norm2D || !nm.norm_rms || uses[nm.output] != 1) continue;
        auto it_l = seg_by_out.find(nm.input);
        if (it_l == seg_by_out.end() || merged[it_l->second]) continue;
        const auto& lin = raw_segs[it_l->second];
        if (lin.kind != SdGraphSegment::Kind::Linear2D || uses[lin.output] != 1 ||
            (lin.weight->ne[0] % 16) != 0 || (lin.weight->ne[1] % 16) != 0) continue;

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
        f.gres_gate_row_stride = gr.gres_gate_row_stride;
        f.gres_gate_elem_off = gr.gres_gate_elem_off;
        append_owned_sorted(f.owned_nodes, lin.owned_nodes);
        append_owned_sorted(f.owned_nodes, nm.owned_nodes);
        append_owned_sorted(f.owned_nodes, gr.owned_nodes);
        if (!is_merge_safe(f.owned_nodes, f.output)) continue;
        finalize_owned(f);
        merged[it_l->second] = merged[it_n->second] = merged[sgr] = 1u;
        stage1.push_back(std::move(f));
    }

    // 2d. Linear2D (+bias) + GatedResidual (ViT VAE to_out/w2 + scale1/scale2, DiT fc2 + gate) -> 1 launch!
    for (size_t sgr = 0; sgr < raw_segs.size(); ++sgr) {
        if (merged[sgr] || raw_segs[sgr].kind != SdGraphSegment::Kind::GatedResidual ||
            raw_segs[sgr].gres_mod_frames != 1u) continue;
        const auto& gr = raw_segs[sgr];
        auto it_l = seg_by_out.find(gr.input);
        if (it_l == seg_by_out.end() || merged[it_l->second]) continue;
        const auto& lin = raw_segs[it_l->second];
        if (lin.kind != SdGraphSegment::Kind::Linear2D || uses[lin.output] != 1 ||
            (lin.weight->ne[0] % 16) != 0 || (lin.weight->ne[1] % 16) != 0) continue;

        SdGraphSegment f;
        f.kind = SdGraphSegment::Kind::FusedLinearGatedRes;
        f.input = lin.input;
        f.output = gr.output;
        f.weight = lin.weight;
        f.bias = lin.bias;
        f.gres_residual = gr.gres_residual;
        f.gres_gate = gr.gres_gate;
        f.gres_gate1 = gr.gres_gate1;
        f.gres_mask = gr.gres_mask;
        f.gres_mask_rep = gr.gres_mask_rep;
        f.gres_tanh = gr.gres_tanh;
        f.gres_gate_row_stride = gr.gres_gate_row_stride;
        f.gres_gate_elem_off = gr.gres_gate_elem_off;
        append_owned_sorted(f.owned_nodes, lin.owned_nodes);
        append_owned_sorted(f.owned_nodes, gr.owned_nodes);
        if (!is_merge_safe(f.owned_nodes, f.output)) continue;
        finalize_owned(f);
        merged[it_l->second] = merged[sgr] = 1u;
        stage1.push_back(std::move(f));
    }

    // 2e. AdaLNZero / Norm2D + Linear2D (DiT AdaLN+QKV, ViT VAE norm1+to_qkv) -> 1 launch!
    for (size_t sl = 0; sl < raw_segs.size(); ++sl) {
        if (merged[sl] || raw_segs[sl].kind != SdGraphSegment::Kind::Linear2D) continue;
        const auto& lin = raw_segs[sl];
        auto it_pre = seg_by_out.find(lin.input);
        if (it_pre == seg_by_out.end() || merged[it_pre->second]) continue;
        const auto& pre = raw_segs[it_pre->second];
        if (uses[pre.output] != 1) continue;

        if (pre.kind == SdGraphSegment::Kind::AdaLNZero && pre.adaln_mod_frames == 1u) {
            if ((lin.weight->ne[0] % 16) != 0 || (lin.weight->ne[1] % 16) != 0) continue;
            SdGraphSegment f;
            f.kind = SdGraphSegment::Kind::FusedAdaLnLinear;
            f.input = pre.input;
            f.output = lin.output;
            f.weight = lin.weight;
            f.bias = lin.bias;
            f.adaln_rms = pre.adaln_rms;
            f.eps = pre.eps;
            f.adaln_norm_w = pre.adaln_norm_w;
            f.adaln_norm_b = pre.adaln_norm_b;
            f.adaln_scale = pre.adaln_scale;
            f.adaln_shift = pre.adaln_shift;
            f.adaln_scale1 = pre.adaln_scale1;
            f.adaln_shift1 = pre.adaln_shift1;
            f.adaln_mask = pre.adaln_mask;
            f.adaln_mask_rep = pre.adaln_mask_rep;
            f.adaln_mod_row_stride = pre.adaln_mod_row_stride;
            f.adaln_scale_elem_off = pre.adaln_scale_elem_off;
            f.adaln_shift_elem_off = pre.adaln_shift_elem_off;
            append_owned_sorted(f.owned_nodes, pre.owned_nodes);
            append_owned_sorted(f.owned_nodes, lin.owned_nodes);
            if (!is_merge_safe(f.owned_nodes, f.output)) continue;
            finalize_owned(f);
            merged[it_pre->second] = merged[sl] = 1u;
            stage1.push_back(std::move(f));
        } else if (pre.kind == SdGraphSegment::Kind::Norm2D) {
            if ((lin.weight->ne[0] % 16) != 0 || (lin.weight->ne[1] % 16) != 0) continue;
            SdGraphSegment f;
            f.kind = SdGraphSegment::Kind::FusedNormLinear;
            f.input = pre.input;
            f.output = lin.output;
            f.weight = lin.weight;
            f.bias = lin.bias;
            f.norm_rms = pre.norm_rms;
            f.eps = pre.eps;
            f.norm_w = pre.norm_w;
            f.norm_b = pre.norm_b;
            append_owned_sorted(f.owned_nodes, pre.owned_nodes);
            append_owned_sorted(f.owned_nodes, lin.owned_nodes);
            if (!is_merge_safe(f.owned_nodes, f.output)) continue;
            finalize_owned(f);
            merged[it_pre->second] = merged[sl] = 1u;
            stage1.push_back(std::move(f));
        }
    }

    // 2f. [Snake1D ->] AudioConv1D [-> Elementwise2D(Add | Elu | LeakyRelu | Relu)] -> 1 launch!
    std::unordered_map<const ggml_tensor*, size_t> raw_elem_consumer;
    raw_elem_consumer.reserve(raw_segs.size());
    for (size_t s = 0; s < raw_segs.size(); ++s) {
        if (merged[s] || raw_segs[s].kind != SdGraphSegment::Kind::Elementwise2D) continue;
        const auto& e = raw_segs[s];
        if (e.elem_kind == SdGraphSegment::ElemKind::Add &&
            e.input && e.elem_b && !e.elem_b_col_bcast && !e.elem_b_scalar_bcast &&
            e.elem_m > 0 && e.elem_n > 0) {
            if (e.elem_a_stride == 0 && e.input) raw_elem_consumer.emplace(e.input, s);
            if (e.elem_b_stride == 0 && e.elem_b) raw_elem_consumer.emplace(e.elem_b, s);
        } else if ((e.elem_kind == SdGraphSegment::ElemKind::Elu ||
                    e.elem_kind == SdGraphSegment::ElemKind::LeakyRelu ||
                    e.elem_kind == SdGraphSegment::ElemKind::Relu) &&
                   e.input) {
            raw_elem_consumer.emplace(e.input, s);
        }
    }
    for (size_t se = 0; se < raw_segs.size(); ++se) {
        if (merged[se] || raw_segs[se].kind != SdGraphSegment::Kind::AudioConv1D) continue;
        auto& cv = raw_segs[se];
        bool fused_any = false;
        SdGraphSegment f = cv;
        std::vector<int> cand_owned = cv.owned_nodes;
        size_t s_sn = raw_segs.size();
        size_t s_post = raw_segs.size();

        // Optional upstream Snake1D -> AudioConv1D
        if (!cv.conv1d_input_nlc && !cv.copy_src_4d.valid) {
            auto it_sn = seg_by_out.find(cv.input);
            if (it_sn != seg_by_out.end() && !merged[it_sn->second]) {
                const auto& sn = raw_segs[it_sn->second];
                if (sn.kind == SdGraphSegment::Kind::Snake1D && uses[sn.output] == 1) {
                    std::vector<int> test_owned;
                    append_owned_sorted(test_owned, sn.owned_nodes);
                    append_owned_sorted(test_owned, cand_owned);
                    if (is_merge_safe(test_owned, cv.output)) {
                        f.input = sn.input;
                        f.copy_src_4d = sn.copy_src_4d;
                        f.conv1d_pre_snake = true;
                        f.snake_alpha = sn.snake_alpha;
                        f.snake_beta = sn.snake_beta;
                        f.snake_exp_params = sn.snake_exp_params;
                        f.snake_inv_beta = sn.snake_inv_beta;
                        f.snake_eps = sn.snake_eps;
                        cand_owned = std::move(test_owned);
                        s_sn = it_sn->second;
                        fused_any = true;
                    }
                }
            }
        }

        // Optional downstream Elementwise2D(Add | Elu | LeakyRelu | Relu)
        if (!cv.conv1d_output_nlc && !cv.conv1d_clamp && uses[cv.output] == 1) {
            auto it_pe = raw_elem_consumer.find(cv.output);
            if (it_pe != raw_elem_consumer.end() && !merged[it_pe->second]) {
                const auto& pe = raw_segs[it_pe->second];
                if (pe.elem_kind == SdGraphSegment::ElemKind::Add) {
                    const bool cv_is_a = (pe.input == cv.output && pe.elem_a_stride == 0);
                    const bool cv_is_b = (!cv_is_a && pe.elem_b == cv.output && pe.elem_b_stride == 0);
                    const ggml_tensor* res_t = cv_is_a ? pe.elem_b : (cv_is_b ? pe.input : nullptr);
                    const uint32_t res_st = cv_is_a ? pe.elem_b_stride : pe.elem_a_stride;
                    const uint64_t res_off = cv_is_a ? pe.elem_b_elem_off : pe.elem_a_elem_off;
                    if (res_t && res_t != cv.output &&
                        static_cast<uint64_t>(pe.elem_m) * pe.elem_n ==
                            static_cast<uint64_t>(ggml_nelements(cv.output))) {
                        std::vector<int> test_owned = cand_owned;
                        append_owned_sorted(test_owned, pe.owned_nodes);
                        if (is_merge_safe(test_owned, pe.output)) {
                            f.output = pe.output;
                            f.conv1d_residual = res_t;
                            if (res_st > 0) {
                                SdGraphSegment::Strided4dViewSpec vr;
                                vr.base = res_t;
                                vr.ne[0] = pe.elem_n;
                                vr.ne[1] = pe.elem_m;
                                vr.ne[2] = 1u;
                                vr.ne[3] = 1u;
                                vr.stride[0] = 1u;
                                vr.stride[1] = res_st;
                                vr.stride[2] = pe.elem_m * res_st;
                                vr.stride[3] = pe.elem_m * res_st;
                                vr.elem_off = res_off;
                                vr.valid = true;
                                f.conv1d_res_4d = vr;
                            }
                            cand_owned = std::move(test_owned);
                            s_post = it_pe->second;
                            fused_any = true;
                        }
                    }
                } else if (pe.input == cv.output &&
                           (pe.elem_kind == SdGraphSegment::ElemKind::Elu ||
                            pe.elem_kind == SdGraphSegment::ElemKind::LeakyRelu ||
                            pe.elem_kind == SdGraphSegment::ElemKind::Relu)) {
                    std::vector<int> test_owned = cand_owned;
                    append_owned_sorted(test_owned, pe.owned_nodes);
                    if (is_merge_safe(test_owned, pe.output)) {
                        f.output = pe.output;
                        f.conv1d_has_post_elem = true;
                        f.conv1d_post_elem = pe.elem_kind;
                        f.conv1d_post_elem_param = pe.elem_scale;
                        cand_owned = std::move(test_owned);
                        s_post = it_pe->second;
                        fused_any = true;
                    }
                }
            }
        }

        if (fused_any) {
            f.owned_nodes = std::move(cand_owned);
            finalize_owned(f);
            if (s_sn < raw_segs.size()) merged[s_sn] = 1u;
            if (s_post < raw_segs.size()) merged[s_post] = 1u;
            merged[se] = 1u;
            stage1.push_back(std::move(f));
        }
    }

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
        if ((lin.weight->ne[1] % 16) != 0) continue;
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
        stage1.push_back(std::move(f));
    }

    for (size_t s = 0; s < raw_segs.size(); ++s) {
        if (!merged[s]) stage1.push_back(std::move(raw_segs[s]));
    }

    // Sort stage1 in topological execution order (by last_node_idx) for Pass 3 multi-branch batching!
    std::sort(stage1.begin(), stage1.end(),
              [](const SdGraphSegment& a, const SdGraphSegment& b) { return a.last_node_idx < b.last_node_idx; });

    std::unordered_map<const ggml_tensor*, size_t> s1_by_out;
    s1_by_out.reserve(stage1.size() * 2u);
    for (size_t i = 0; i < stage1.size(); ++i) s1_by_out[stage1[i].output] = i;
    std::vector<uint8_t> s1_merged(stage1.size(), 0u);

    // Helper: check if `branch_outs[0..k-1]` are exclusively consumed by a Concat2D(dim=1) chain
    // in exact order: c1 = concat(o0, o1), c2 = concat(c1, o2), ...
    std::unordered_map<const ggml_tensor*, std::vector<size_t>> concat_dim1_by_in;
    for (size_t s = 0; s < stage1.size(); ++s) {
        if (stage1[s].kind == SdGraphSegment::Kind::Concat2D && stage1[s].concat_dim == 1 && stage1[s].input) {
            concat_dim1_by_in[stage1[s].input].push_back(s);
        }
    }
    auto find_concat_dim1_chain = [&](const std::vector<const ggml_tensor*>& branch_outs,
                                      std::vector<size_t>& out_cat_segs,
                                      const ggml_tensor*& out_final) -> bool {
        if (branch_outs.size() < 2) return false;
        out_cat_segs.clear();
        const ggml_tensor* cur = branch_outs[0];
        if (use_count(cur) != 1) return false;
        for (size_t b = 1; b < branch_outs.size(); ++b) {
            if (use_count(branch_outs[b]) != 1) return false;
            size_t found = stage1.size();
            auto cit = concat_dim1_by_in.find(cur);
            if (cit != concat_dim1_by_in.end()) {
                for (size_t s : cit->second) {
                    if (!s1_merged[s] && stage1[s].concat_b == branch_outs[b]) {
                        found = s;
                        break;
                    }
                }
            }
            if (found == stage1.size()) return false;
            if (b + 1 < branch_outs.size() && use_count(stage1[found].output) != 1) return false;
            out_cat_segs.push_back(found);
            cur = stage1[found].output;
        }
        out_final = cur;
        return true;
    };

    // Pass 3a: Pure-Topological Multi-Branch BatchedMlpBlock:
    //   k >= 2 independent branches of:
    //     [FusedLinearGatedRes(W0) OR GatedResidual] (pre_gres)
    //     -> FusedAdaLnLinearGlu (W1, bias1, act, swapped)
    //     -> FusedLinearGatedRes (W2, bias2)
    //   sharing identical (W0, bias0, W1, bias1, act, swapped, W2, bias2, adaln_rms, adaln_norm_w, adaln_norm_b, eps),
    //   optionally terminated by a Concat2D(dim=1) chain!
    //   Eliminates 2x-3x redundant W_out, W_fc1 & W_fc2 DDR weight reads and merges all branches into 1 launch!
    struct MlpBranchCand {
        size_t s_pre_gres;
        size_t s_fc1;
        size_t s_fc2;
        bool pre_has_linear = false;
    };
    std::vector<MlpBranchCand> mlp_cands;
    for (size_t i = 0; i < stage1.size(); ++i) {
        if (s1_merged[i] || stage1[i].kind != SdGraphSegment::Kind::FusedLinearGatedRes ||
            stage1[i].gres_mask != nullptr) continue;
        const auto& fc2 = stage1[i];
        auto it1 = s1_by_out.find(fc2.input);
        if (it1 == s1_by_out.end() || s1_merged[it1->second]) continue;
        const auto& fc1 = stage1[it1->second];
        if (fc1.kind != SdGraphSegment::Kind::FusedAdaLnLinearGlu || fc1.adaln_mask != nullptr ||
            use_count(fc1.output) != 1) continue;
        auto it0 = s1_by_out.find(fc1.input);
        if (it0 == s1_by_out.end() || s1_merged[it0->second]) continue;
        const auto& pre = stage1[it0->second];
        const bool is_pre_lin_gr = (pre.kind == SdGraphSegment::Kind::FusedLinearGatedRes);
        const bool is_pre_gr = (pre.kind == SdGraphSegment::Kind::GatedResidual);
        if ((!is_pre_lin_gr && !is_pre_gr) || pre.gres_mask != nullptr ||
            fc2.gres_residual != pre.output || use_count(pre.output) != 2) {
            continue;
        }
        mlp_cands.push_back(MlpBranchCand{it0->second, it1->second, i, is_pre_lin_gr});
    }
    for (size_t a = 0; a < mlp_cands.size(); ++a) {
        const auto& ca = mlp_cands[a];
        if (s1_merged[ca.s_fc2] || s1_merged[ca.s_fc1] || s1_merged[ca.s_pre_gres]) continue;
        const auto& prea = stage1[ca.s_pre_gres];
        const auto& fc1a = stage1[ca.s_fc1];
        const auto& fc2a = stage1[ca.s_fc2];
        std::vector<MlpBranchCand> grp{ca};
        for (size_t b = a + 1; b < mlp_cands.size(); ++b) {
            const auto& cb = mlp_cands[b];
            if (s1_merged[cb.s_fc2] || s1_merged[cb.s_fc1] || s1_merged[cb.s_pre_gres]) continue;
            if (cb.pre_has_linear != ca.pre_has_linear) continue;
            const auto& preb = stage1[cb.s_pre_gres];
            const auto& fc1b = stage1[cb.s_fc1];
            const auto& fc2b = stage1[cb.s_fc2];
            if (ca.pre_has_linear && (preb.weight != prea.weight || preb.bias != prea.bias)) continue;
            if (fc1b.weight == fc1a.weight && fc1b.bias == fc1a.bias &&
                fc1b.glu_act == fc1a.glu_act && fc1b.glu_swapped == fc1a.glu_swapped &&
                fc2b.weight == fc2a.weight && fc2b.bias == fc2a.bias &&
                fc1b.adaln_rms == fc1a.adaln_rms && fc1b.adaln_norm_w == fc1a.adaln_norm_w &&
                fc1b.adaln_norm_b == fc1a.adaln_norm_b && fc1b.eps == fc1a.eps) {
                grp.push_back(cb);
            }
        }
        if (grp.size() < 2u || grp.size() > 8u) continue;

        std::vector<const ggml_tensor*> b_outs;
        std::vector<int> combined_owned;
        for (const auto& m : grp) {
            b_outs.push_back(stage1[m.s_fc2].output);
            append_owned_sorted(combined_owned, stage1[m.s_pre_gres].owned_nodes);
            append_owned_sorted(combined_owned, stage1[m.s_fc1].owned_nodes);
            append_owned_sorted(combined_owned, stage1[m.s_fc2].owned_nodes);
        }
        std::vector<size_t> cat_segs;
        const ggml_tensor* cat_out = nullptr;
        bool has_cat = find_concat_dim1_chain(b_outs, cat_segs, cat_out);
        std::vector<int> test_owned = combined_owned;
        if (has_cat) {
            for (size_t cs : cat_segs) append_owned_sorted(test_owned, stage1[cs].owned_nodes);
            if (!is_merge_safe(test_owned, cat_out)) {
                has_cat = false;
                cat_segs.clear();
                cat_out = nullptr;
            }
        }
        if (!has_cat && !is_merge_safe_multi(combined_owned, b_outs)) continue;

        SdGraphSegment bm;
        bm.kind = SdGraphSegment::Kind::BatchedMlpBlock;
        bm.input = stage1[grp[0].s_pre_gres].input;
        bm.output = has_cat ? cat_out : b_outs.back();
        bm.weight0 = ca.pre_has_linear ? prea.weight : nullptr;
        bm.bias0 = ca.pre_has_linear ? prea.bias : nullptr;
        bm.weight = fc1a.weight;
        bm.bias = fc1a.bias;
        bm.weight2 = fc2a.weight;
        bm.bias2 = fc2a.bias;
        bm.has_glu = true;
        bm.glu_act = fc1a.glu_act;
        bm.glu_swapped = fc1a.glu_swapped;
        bm.adaln_rms = fc1a.adaln_rms;
        bm.eps = fc1a.eps;
        bm.adaln_norm_w = fc1a.adaln_norm_w;
        bm.adaln_norm_b = fc1a.adaln_norm_b;
        bm.batch_concat_out = has_cat;
        for (const auto& m : grp) {
            const auto& pre = stage1[m.s_pre_gres];
            const auto& f1 = stage1[m.s_fc1];
            const auto& f2 = stage1[m.s_fc2];
            SdGraphSegment::BatchBranchSpec sp;
            sp.input = pre.input;
            sp.output = f2.output;
            sp.has_pre_gres = true;
            sp.pre_gres_residual = pre.gres_residual;
            sp.pre_gres_gate = pre.gres_gate;
            sp.pre_gres_tanh = pre.gres_tanh;
            sp.pre_gres_gate_row_stride = pre.gres_gate_row_stride;
            sp.pre_gres_gate_elem_off = pre.gres_gate_elem_off;
            sp.has_adaln = true;
            sp.adaln_rms = f1.adaln_rms;
            sp.adaln_eps = f1.eps;
            sp.adaln_norm_w = f1.adaln_norm_w;
            sp.adaln_norm_b = f1.adaln_norm_b;
            sp.adaln_scale = f1.adaln_scale;
            sp.adaln_shift = f1.adaln_shift;
            sp.adaln_mod_row_stride = f1.adaln_mod_row_stride;
            sp.adaln_scale_elem_off = f1.adaln_scale_elem_off;
            sp.adaln_shift_elem_off = f1.adaln_shift_elem_off;
            sp.has_post_gres = true;
            sp.post_gres_residual = pre.output;
            sp.post_gres_gate = f2.gres_gate;
            sp.post_gres_tanh = f2.gres_tanh;
            sp.post_gres_gate_row_stride = f2.gres_gate_row_stride;
            sp.post_gres_gate_elem_off = f2.gres_gate_elem_off;
            bm.batch_items.push_back(sp);
            s1_merged[m.s_pre_gres] = s1_merged[m.s_fc1] = s1_merged[m.s_fc2] = 1u;
        }
        if (has_cat) {
            for (size_t cs : cat_segs) s1_merged[cs] = 1u;
            bm.owned_nodes = std::move(test_owned);
        } else {
            bm.owned_nodes = std::move(combined_owned);
        }
        finalize_owned(bm);
        out.push_back(std::move(bm));
    }

    // Pass 3b: Pure-Topological Multi-Branch Same-Weight BatchedLinear2D:
    //   Merges k >= 2 independent Linear2D / FusedAdaLnLinear / FusedLinearGlu /
    //   FusedAdaLnLinearGlu / FusedLinearGatedRes segments sharing identical (weight, bias, glu, post_gres)
    //   — including mixed (Linear2D + FusedAdaLnLinear) when a graph cut splits an upstream norm! —
    //   (+ optional trailing Concat2D(dim=1) chain) into ONE batched GEMM launch!
    auto is_batchable_linear = [](SdGraphSegment::Kind k) noexcept {
        return k == SdGraphSegment::Kind::Linear2D ||
               k == SdGraphSegment::Kind::FusedAdaLnLinear ||
               k == SdGraphSegment::Kind::FusedLinearGlu ||
               k == SdGraphSegment::Kind::FusedAdaLnLinearGlu ||
               k == SdGraphSegment::Kind::FusedLinearGatedRes;
    };
    auto seg_has_adaln = [](SdGraphSegment::Kind k) noexcept {
        return k == SdGraphSegment::Kind::FusedAdaLnLinear ||
               k == SdGraphSegment::Kind::FusedAdaLnLinearGlu;
    };
    auto seg_has_glu = [](SdGraphSegment::Kind k) noexcept {
        return k == SdGraphSegment::Kind::FusedLinearGlu ||
               k == SdGraphSegment::Kind::FusedAdaLnLinearGlu;
    };
    auto seg_has_post_gres = [](SdGraphSegment::Kind k) noexcept {
        return k == SdGraphSegment::Kind::FusedLinearGatedRes;
    };
    std::unordered_map<const ggml_tensor*, std::vector<size_t>> lin_by_weight;
    lin_by_weight.reserve(stage1.size());
    for (size_t a = 0; a < stage1.size(); ++a) {
        if (!s1_merged[a] && is_batchable_linear(stage1[a].kind) && stage1[a].weight &&
            !stage1[a].adaln_mask && !stage1[a].gres_mask &&
            (stage1[a].weight->ne[0] % 16) == 0 && (stage1[a].weight->ne[1] % 16) == 0) {
            lin_by_weight[stage1[a].weight].push_back(a);
        }
    }
    for (size_t a = 0; a < stage1.size(); ++a) {
        if (s1_merged[a] || !is_batchable_linear(stage1[a].kind) || !stage1[a].weight ||
            stage1[a].adaln_mask || stage1[a].gres_mask ||
            (stage1[a].weight->ne[0] % 16) != 0 || (stage1[a].weight->ne[1] % 16) != 0) continue;
        const auto& sa = stage1[a];
        const auto& w_cands = lin_by_weight[sa.weight];
        if (w_cands.size() < 2u) continue;
        const bool a_glu = seg_has_glu(sa.kind);
        const bool a_pgr = seg_has_post_gres(sa.kind);
        const SdGraphSegment* adaln_ref = seg_has_adaln(sa.kind) ? &sa : nullptr;
        std::vector<size_t> grp{a};
        for (size_t b : w_cands) {
            if (b <= a || s1_merged[b]) continue;
            const auto& sb = stage1[b];
            if (sb.bias != sa.bias) continue;
            if (seg_has_glu(sb.kind) != a_glu || seg_has_post_gres(sb.kind) != a_pgr) continue;
            if (a_glu && (sb.glu_act != sa.glu_act || sb.glu_swapped != sa.glu_swapped)) continue;
            if (seg_has_adaln(sb.kind)) {
                if (adaln_ref && (sb.adaln_rms != adaln_ref->adaln_rms ||
                                  sb.adaln_norm_w != adaln_ref->adaln_norm_w ||
                                  sb.adaln_norm_b != adaln_ref->adaln_norm_b ||
                                  sb.eps != adaln_ref->eps)) {
                    continue;
                }
                if (!adaln_ref) adaln_ref = &sb;
            }
            grp.push_back(b);
        }
        if (grp.size() < 2u || grp.size() > 8u) continue;

        std::vector<const ggml_tensor*> b_outs;
        std::vector<int> combined_owned;
        for (size_t idx : grp) {
            b_outs.push_back(stage1[idx].output);
            append_owned_sorted(combined_owned, stage1[idx].owned_nodes);
        }
        std::vector<size_t> cat_segs;
        const ggml_tensor* cat_out = nullptr;
        bool has_cat = find_concat_dim1_chain(b_outs, cat_segs, cat_out);
        std::vector<int> test_owned = combined_owned;
        if (has_cat) {
            for (size_t cs : cat_segs) append_owned_sorted(test_owned, stage1[cs].owned_nodes);
            if (!is_merge_safe(test_owned, cat_out)) {
                has_cat = false;
                cat_segs.clear();
                cat_out = nullptr;
            }
        }
        if (!has_cat && !is_merge_safe_multi(combined_owned, b_outs)) continue;

        SdGraphSegment bl;
        bl.kind = SdGraphSegment::Kind::BatchedLinear2D;
        bl.input = sa.input;
        bl.output = has_cat ? cat_out : b_outs.back();
        bl.weight = sa.weight;
        bl.bias = sa.bias;
        bl.has_glu = a_glu;
        bl.glu_act = sa.glu_act;
        bl.glu_swapped = sa.glu_swapped;
        if (adaln_ref) {
            bl.adaln_rms = adaln_ref->adaln_rms;
            bl.eps = adaln_ref->eps;
            bl.adaln_norm_w = adaln_ref->adaln_norm_w;
            bl.adaln_norm_b = adaln_ref->adaln_norm_b;
        }
        bl.batch_concat_out = has_cat;
        for (size_t idx : grp) {
            const auto& s = stage1[idx];
            SdGraphSegment::BatchBranchSpec sp;
            sp.input = s.input;
            sp.output = s.output;
            sp.has_adaln = seg_has_adaln(s.kind);
            if (sp.has_adaln) {
                sp.adaln_rms = s.adaln_rms;
                sp.adaln_eps = s.eps;
                sp.adaln_norm_w = s.adaln_norm_w;
                sp.adaln_norm_b = s.adaln_norm_b;
                sp.adaln_scale = s.adaln_scale;
                sp.adaln_shift = s.adaln_shift;
                sp.adaln_mod_row_stride = s.adaln_mod_row_stride;
                sp.adaln_scale_elem_off = s.adaln_scale_elem_off;
                sp.adaln_shift_elem_off = s.adaln_shift_elem_off;
            }
            sp.has_post_gres = a_pgr;
            if (a_pgr) {
                sp.post_gres_residual = s.gres_residual;
                sp.post_gres_gate = s.gres_gate;
                sp.post_gres_tanh = s.gres_tanh;
                sp.post_gres_gate_row_stride = s.gres_gate_row_stride;
                sp.post_gres_gate_elem_off = s.gres_gate_elem_off;
            }
            bl.batch_items.push_back(sp);
            s1_merged[idx] = 1u;
        }
        if (has_cat) {
            for (size_t cs : cat_segs) s1_merged[cs] = 1u;
            bl.owned_nodes = std::move(test_owned);
        } else {
            bl.owned_nodes = std::move(combined_owned);
        }
        finalize_owned(bl);
        out.push_back(std::move(bl));
    }

    // Pass 3c: Pure-Topological Full ViT Transformer Block Fusion (`FusedViTBlock`):
    //   FusedNormLinear(W_qkv) -> JointAttention(self, direct_token_major, B=1, mask=null)
    //   -> (FusedLinearGatedRes | FusedLinearResidual)(W_out, residual=x_in)
    //   -> (FusedNormLinearGlu(W_fc1) | FusedNormLinear(W_fc1) -> UnaryAct(Gelu/Silu/Relu))
    //   -> (FusedLinearGatedRes | FusedLinearResidual)(W_fc2, residual=x_mid)
    //   Collapses all 5-6 launches per ViT layer into 1 launch (reusing 1 cached StaticProgram across all layers!).
    auto is_bf16_linear_w = [](const ggml_tensor* w) noexcept {
        return w != nullptr && !is_repackable_weight(w) &&
               (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32);
    };
    auto is_static_chan_gate = [](const ggml_tensor* g, int64_t H) noexcept {
        return g != nullptr && g->op == GGML_OP_NONE && g->ne[0] == H && ggml_nrows(g) == 1;
    };
    for (size_t s_fc2 = 0; s_fc2 < stage1.size(); ++s_fc2) {
        if (s1_merged[s_fc2]) continue;
        const auto& fc2 = stage1[s_fc2];
        const bool fc2_gres = (fc2.kind == SdGraphSegment::Kind::FusedLinearGatedRes && !fc2.gres_mask);
        const bool fc2_res = (fc2.kind == SdGraphSegment::Kind::FusedLinearResidual);
        if ((!fc2_gres && !fc2_res) || !is_bf16_linear_w(fc2.weight) ||
            (fc2.weight->ne[0] % 16) != 0 || (fc2.weight->ne[1] % 16) != 0) continue;

        bool mlp_use_glu = true;
        size_t s_fc1 = stage1.size();
        size_t s_act = stage1.size();
        UnaryActKind mlp_unary = UnaryActKind::GeluTanh;

        auto it_pre_fc2 = s1_by_out.find(fc2.input);
        if (it_pre_fc2 == s1_by_out.end() || s1_merged[it_pre_fc2->second]) continue;
        const auto& pre_fc2 = stage1[it_pre_fc2->second];
        if (pre_fc2.kind == SdGraphSegment::Kind::FusedNormLinearGlu &&
            is_bf16_linear_w(pre_fc2.weight) && use_count(pre_fc2.output) == 1) {
            mlp_use_glu = true;
            s_fc1 = it_pre_fc2->second;
        } else if (pre_fc2.kind == SdGraphSegment::Kind::Elementwise2D &&
                   pre_fc2.elem_kind == SdGraphSegment::ElemKind::Unary &&
                   (pre_fc2.elem_unary == UnaryActKind::GeluTanh ||
                    pre_fc2.elem_unary == UnaryActKind::GeluErf ||
                    pre_fc2.elem_unary == UnaryActKind::Silu ||
                    pre_fc2.elem_unary == UnaryActKind::Relu) &&
                   use_count(pre_fc2.output) == 1) {
            auto it_l1 = s1_by_out.find(pre_fc2.input);
            if (it_l1 == s1_by_out.end() || s1_merged[it_l1->second]) continue;
            const auto& l1 = stage1[it_l1->second];
            if (l1.kind != SdGraphSegment::Kind::FusedNormLinear || !is_bf16_linear_w(l1.weight) ||
                use_count(l1.output) != 1) {
                continue;
            }
            mlp_use_glu = false;
            s_act = it_pre_fc2->second;
            s_fc1 = it_l1->second;
            mlp_unary = pre_fc2.elem_unary;
        } else {
            continue;
        }
        const auto& fc1 = stage1[s_fc1];

        const ggml_tensor* x_mid = fc2_gres ? fc2.gres_residual : fc2.lin_residual;
        if (fc1.input != x_mid) continue;
        auto it_out = s1_by_out.find(x_mid);
        if (it_out == s1_by_out.end() || s1_merged[it_out->second]) continue;
        const size_t s_out = it_out->second;
        const auto& out_proj = stage1[s_out];
        const bool out_gres = (out_proj.kind == SdGraphSegment::Kind::FusedLinearGatedRes);
        const bool out_res = (out_proj.kind == SdGraphSegment::Kind::FusedLinearResidual);
        if ((!out_gres && !out_res) || !is_bf16_linear_w(out_proj.weight) || use_count(x_mid) != 2) continue;

        auto it_attn = s1_by_out.find(out_proj.input);
        if (it_attn == s1_by_out.end() || s1_merged[it_attn->second]) continue;
        const size_t s_attn = it_attn->second;
        const auto& attn = stage1[s_attn];
        if (attn.kind != SdGraphSegment::Kind::JointAttention ||
            !attn.attn_direct_token_major || attn.attn_batch != 1u || attn.attn_mask != nullptr ||
            attn.attn_q != attn.attn_k || attn.attn_q != attn.attn_v ||
            use_count(attn.output) != 1) {
            continue;
        }

        auto it_qkv = s1_by_out.find(attn.attn_q);
        if (it_qkv == s1_by_out.end() || s1_merged[it_qkv->second]) continue;
        const size_t s_qkv = it_qkv->second;
        const auto& qkv = stage1[s_qkv];
        if (qkv.kind != SdGraphSegment::Kind::FusedNormLinear || !is_bf16_linear_w(qkv.weight)) continue;

        const ggml_tensor* x_in = out_gres ? out_proj.gres_residual : out_proj.lin_residual;
        if (qkv.input != x_in) continue;

        // Verify all consumers of qkv.output live strictly inside attn.owned_nodes
        std::unordered_set<int> attn_own(attn.owned_nodes.begin(), attn.owned_nodes.end());
        int qkv_in_attn = 0;
        auto qit = consumers.find(qkv.output);
        if (qit != consumers.end()) {
            for (int cj : qit->second) {
                if (!attn_own.count(cj)) continue;
                const ggml_tensor* cn = ggml_graph_node(cgraph, cj);
                for (int cs = 0; cs < GGML_MAX_SRC; ++cs) {
                    if (cn->src[cs] == qkv.output) qkv_in_attn++;
                }
            }
        }
        if (qkv_in_attn == 0 || qkv_in_attn != use_count(qkv.output)) continue;

        const uint32_t M = static_cast<uint32_t>(ggml_nrows(x_in));
        const uint32_t H = static_cast<uint32_t>(x_in->ne[0]);
        const uint32_t N_qkv = static_cast<uint32_t>(qkv.weight->ne[1]);
        const uint32_t D = attn.attn_head_dim;
        const uint32_t H_q = attn.attn_n_heads;
        const uint32_t H_kv = attn.attn_n_kv_heads;
        const uint32_t N_fc1 = static_cast<uint32_t>(fc1.weight->ne[1]);
        const uint32_t FFN = mlp_use_glu ? (N_fc1 / 2u) : N_fc1;
        if (M == 0 || H == 0 || (H % 16u) != 0 || N_qkv == 0 || (N_qkv % 16u) != 0 ||
            D == 0 || (D % 8u) != 0 || H_q == 0 || H_kv == 0 || (H_q % H_kv) != 0 ||
            attn.attn_s_q != M || attn.attn_s_kv != M ||
            qkv.weight->ne[0] != static_cast<int64_t>(H) ||
            out_proj.weight->ne[0] != static_cast<int64_t>(H_q * D) ||
            out_proj.weight->ne[1] != static_cast<int64_t>(H) ||
            fc1.weight->ne[0] != static_cast<int64_t>(H) ||
            (mlp_use_glu ? ((N_fc1 % 2u) != 0 || (FFN % 64u) != 0) : ((FFN % 16u) != 0)) ||
            fc2.weight->ne[0] != static_cast<int64_t>(FFN) ||
            fc2.weight->ne[1] != static_cast<int64_t>(H)) {
            continue;
        }
        if (out_gres && !is_static_chan_gate(out_proj.gres_gate, H)) continue;
        if (fc2_gres && !is_static_chan_gate(fc2.gres_gate, H)) continue;

        // Keep single-launch attention command buffer cleanly bounded even on 1-core mode.
        const uint64_t qt = (M + 63u) / 64u;
        if (qt * qt * H_q > 12288ULL) continue;

        std::vector<int> combined_owned;
        append_owned_sorted(combined_owned, qkv.owned_nodes);
        append_owned_sorted(combined_owned, attn.owned_nodes);
        append_owned_sorted(combined_owned, out_proj.owned_nodes);
        append_owned_sorted(combined_owned, fc1.owned_nodes);
        if (!mlp_use_glu) append_owned_sorted(combined_owned, stage1[s_act].owned_nodes);
        append_owned_sorted(combined_owned, fc2.owned_nodes);
        if (!is_merge_safe(combined_owned, fc2.output)) continue;

        SdGraphSegment vb;
        vb.kind = SdGraphSegment::Kind::FusedViTBlock;
        vb.input = x_in;
        vb.output = fc2.output;
        // Norm1 + W_qkv
        vb.norm_rms = qkv.norm_rms;
        vb.eps = qkv.eps;
        vb.norm_w = qkv.norm_w;
        vb.norm_b = qkv.norm_b;
        vb.weight = qkv.weight;
        vb.bias = qkv.bias;
        // JointAttention
        vb.attn_scale = attn.attn_scale;
        vb.attn_direct_token_major = true;
        vb.attn_batch = 1u;
        vb.attn_n_heads = H_q;
        vb.attn_n_kv_heads = H_kv;
        vb.attn_head_dim = D;
        vb.attn_s_q = M;
        vb.attn_s_kv = M;
        vb.attn_q_row_stride = attn.attn_q_row_stride;
        vb.attn_k_row_stride = attn.attn_k_row_stride;
        vb.attn_v_row_stride = attn.attn_v_row_stride;
        vb.attn_q_head_stride = attn.attn_q_head_stride;
        vb.attn_k_head_stride = attn.attn_k_head_stride;
        vb.attn_v_head_stride = attn.attn_v_head_stride;
        vb.attn_q_col_offset = attn.attn_q_col_offset;
        vb.attn_k_col_offset = attn.attn_k_col_offset;
        vb.attn_v_col_offset = attn.attn_v_col_offset;
        vb.attn_has_qk_norm = attn.attn_has_qk_norm;
        vb.attn_has_qk_norm_weight = attn.attn_has_qk_norm_weight;
        vb.attn_qk_norm_eps = attn.attn_qk_norm_eps;
        vb.attn_q_norm_w = attn.attn_q_norm_w;
        vb.attn_k_norm_w = attn.attn_k_norm_w;
        vb.attn_apply_rope = attn.attn_apply_rope;
        vb.attn_rope_interleaved = attn.attn_rope_interleaved;
        vb.attn_rot_dim = attn.attn_rot_dim;
        vb.attn_pe = attn.attn_pe;
        vb.attn_pe_tok_offset = attn.attn_pe_tok_offset;
        // OutProj + Res1/Gres1
        vb.weight0 = out_proj.weight;
        vb.bias0 = out_proj.bias;
        vb.vit_gate1 = out_gres ? out_proj.gres_gate : nullptr;
        vb.vit_gate1_tanh = out_gres ? out_proj.gres_tanh : false;
        // Norm2 + FC1 + (Split-GLU | UnaryAct)
        vb.vit_norm2_rms = fc1.norm_rms;
        vb.vit_norm2_eps = fc1.eps;
        vb.vit_norm2_w = fc1.norm_w;
        vb.vit_norm2_b = fc1.norm_b;
        vb.weight2 = fc1.weight;
        vb.bias2 = fc1.bias;
        vb.has_glu = mlp_use_glu;
        vb.glu_act = fc1.glu_act;
        vb.glu_swapped = fc1.glu_swapped;
        vb.elem_unary = mlp_unary;
        // FC2 + Res2/Gres2
        vb.vit_fc2_w = fc2.weight;
        vb.vit_fc2_b = fc2.bias;
        vb.vit_gate2 = fc2_gres ? fc2.gres_gate : nullptr;
        vb.vit_gate2_tanh = fc2_gres ? fc2.gres_tanh : false;

        vb.owned_nodes = std::move(combined_owned);
        finalize_owned(vb);
        s1_merged[s_qkv] = s1_merged[s_attn] = s1_merged[s_out] = s1_merged[s_fc1] = s1_merged[s_fc2] = 1u;
        if (!mlp_use_glu) s1_merged[s_act] = 1u;
        out.push_back(std::move(vb));
    }

    // Pass 3d: Pure-Topological Multi-Batch AdaLN-Zero DiT Block Fusion (`FusedCfgDitBlock`):
    //   c_silu -> ada_lin([H, 9*H]) -> 9 modulation views
    //   Sub-block 1: AdaLN(B) -> Q/K/V (+ optional per-head QK-Norm) -> JointAttn(B, mask?) -> OutProj -> GatedRes(B)
    //   Sub-block 2 (optional): AdaLN(B) -> CausalConv1D -> Norm -> Mish -> CausalConv1D -> GatedRes(B)
    //   Sub-block 3: AdaLN(B) -> FC1 -> Unary(Gelu/Silu) -> FC2 -> GatedRes(B)
    //   Collapses all ~22 segments (23 launches) per block into ONE launch sharing ONE cached StaticProgram!
    auto peel_shape_views_collect = [&](const ggml_tensor* t, std::vector<int>& extra_nodes) -> const ggml_tensor* {
        const ggml_tensor* cur = t;
        int guard = 0;
        while (cur && guard++ < 8 && (cur->op == GGML_OP_RESHAPE || cur->op == GGML_OP_VIEW) &&
               cur->view_offs == 0 && cur->src[0] && ggml_nelements(cur) == ggml_nelements(cur->src[0])) {
            auto it = idx_of.find(cur);
            if (it != idx_of.end()) extra_nodes.push_back(it->second);
            cur = cur->src[0];
        }
        return cur;
    };
    auto extract_ada_slice = [&](const ggml_tensor* t, uint32_t H, uint32_t B,
                                 const ggml_tensor*& out_ada, uint32_t& out_chunk,
                                 std::vector<int>& extra_nodes) -> bool {
        if (!t || t->op != GGML_OP_VIEW || !t->src[0]) return false;
        const ggml_tensor* base = t->src[0];
        if (t->ne[0] != static_cast<int64_t>(H) || t->ne[1] != 1 || t->ne[2] != static_cast<int64_t>(B)) return false;
        const uint64_t chunk_bytes = static_cast<uint64_t>(H) * ggml_type_size(base->type);
        if (chunk_bytes == 0 || (t->view_offs % chunk_bytes) != 0) return false;
        const uint64_t idx = t->view_offs / chunk_bytes;
        if (idx >= 9u) return false;
        auto it = idx_of.find(t);
        if (it != idx_of.end()) extra_nodes.push_back(it->second);
        out_ada = base;
        out_chunk = static_cast<uint32_t>(idx);
        return true;
    };
    // Pre-index Concat2D, DirectCopy4D(cpy), and memory-reading nodes by root base tensor
    // so Pass 3d runs in O(N) rather than O(N^2) on 10k-node graphs.
    std::unordered_map<const ggml_tensor*, std::vector<size_t>> concat_by_a_base;
    std::unordered_map<const ggml_tensor*, std::vector<size_t>> cpy_by_src_base;
    for (size_t si = 0; si < stage1.size(); ++si) {
        if (s1_merged[si]) continue;
        const auto& sg = stage1[si];
        if (sg.kind == SdGraphSegment::Kind::Concat2D) {
            const ggml_tensor* kb = sg.concat_a_4d.valid ? sg.concat_a_4d.base : sg.input;
            if (kb) concat_by_a_base[kb].push_back(si);
        } else if (sg.kind == SdGraphSegment::Kind::DirectCopy4D && sg.copy_is_cpy && sg.copy_src_4d.valid) {
            if (sg.copy_src_4d.base) cpy_by_src_base[sg.copy_src_4d.base].push_back(si);
        }
    }
    struct BaseReader { int node_idx; const ggml_tensor* src; };
    std::unordered_map<const ggml_tensor*, std::vector<BaseReader>> readers_by_base;
    if (!cpy_by_src_base.empty()) {
        for (int ni = 0; ni < n_nodes; ++ni) {
            const ggml_tensor* nd = ggml_graph_node(cgraph, ni);
            if (nd->op == GGML_OP_VIEW || nd->op == GGML_OP_RESHAPE ||
                nd->op == GGML_OP_PERMUTE || nd->op == GGML_OP_NONE) continue;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (!nd->src[s]) continue;
                const ggml_tensor* rb = nd->src[s];
                while (rb->view_src) rb = rb->view_src;
                if (rb->buffer && !ggml_backend_buffer_is_host(rb->buffer) &&
                    !is_static_weight_buf(rb->buffer)) {
                    readers_by_base[rb].push_back(BaseReader{ni, nd->src[s]});
                }
            }
        }
    }
    std::vector<uint32_t> ao_stamp(static_cast<size_t>(n_nodes), 0u);
    uint32_t cur_ao_stamp = 0u;
    for (size_t s_gr_mlp = 0; s_gr_mlp < stage1.size(); ++s_gr_mlp) {
        if (s1_merged[s_gr_mlp]) continue;
        const auto& gr_mlp = stage1[s_gr_mlp];
        if (gr_mlp.kind != SdGraphSegment::Kind::GatedResidual || gr_mlp.gres_mod_frames == 0) continue;
        const uint32_t B = gr_mlp.gres_mod_frames;
        if (B > 4u || !gr_mlp.input || !gr_mlp.gres_residual || !gr_mlp.gres_gate) continue;
        const uint32_t H = static_cast<uint32_t>(gr_mlp.input->ne[0]);
        const uint32_t M_tot = static_cast<uint32_t>(ggml_nrows(gr_mlp.input));
        if (H == 0 || (H % 16u) != 0 || M_tot == 0 || (M_tot % B) != 0) continue;
        const uint32_t T = M_tot / B;

        std::vector<size_t> seg_ids;
        std::vector<int> bridge_nodes;
        seg_ids.push_back(s_gr_mlp);

        // Sub-block 3: AdaLN -> FC1 -> Unary(Gelu/Silu) -> FC2 -> gr_mlp
        auto it_fc2 = s1_by_out.find(gr_mlp.input);
        if (it_fc2 == s1_by_out.end() || s1_merged[it_fc2->second]) continue;
        const size_t s_fc2 = it_fc2->second;
        const auto& fc2 = stage1[s_fc2];
        if (fc2.kind != SdGraphSegment::Kind::Linear2D || !is_bf16_linear_w(fc2.weight) ||
            use_count(fc2.output) != 1) continue;
        seg_ids.push_back(s_fc2);

        auto it_act = s1_by_out.find(fc2.input);
        if (it_act == s1_by_out.end() || s1_merged[it_act->second]) continue;
        const size_t s_act = it_act->second;
        const auto& act = stage1[s_act];
        if (act.kind != SdGraphSegment::Kind::Elementwise2D ||
            act.elem_kind != SdGraphSegment::ElemKind::Unary ||
            (act.elem_unary != UnaryActKind::GeluTanh && act.elem_unary != UnaryActKind::GeluErf &&
             act.elem_unary != UnaryActKind::Silu) ||
            use_count(act.output) != 1) continue;
        seg_ids.push_back(s_act);

        auto it_fc1 = s1_by_out.find(act.input);
        if (it_fc1 == s1_by_out.end() || s1_merged[it_fc1->second]) continue;
        const size_t s_fc1 = it_fc1->second;
        const auto& fc1 = stage1[s_fc1];
        if (fc1.kind != SdGraphSegment::Kind::Linear2D || !is_bf16_linear_w(fc1.weight) ||
            use_count(fc1.output) != 1) continue;
        const uint32_t FFN = static_cast<uint32_t>(fc1.weight->ne[1]);
        if (FFN == 0 || (FFN % 16u) != 0 ||
            fc1.weight->ne[0] != static_cast<int64_t>(H) ||
            fc2.weight->ne[0] != static_cast<int64_t>(FFN) ||
            fc2.weight->ne[1] != static_cast<int64_t>(H)) continue;
        seg_ids.push_back(s_fc1);

        auto it_ad_mlp = s1_by_out.find(fc1.input);
        if (it_ad_mlp == s1_by_out.end() || s1_merged[it_ad_mlp->second]) continue;
        const size_t s_ad_mlp = it_ad_mlp->second;
        const auto& ad_mlp = stage1[s_ad_mlp];
        if (ad_mlp.kind != SdGraphSegment::Kind::AdaLNZero || ad_mlp.adaln_mod_frames != B ||
            ad_mlp.input != gr_mlp.gres_residual || !ad_mlp.adaln_shift || !ad_mlp.adaln_scale ||
            use_count(ad_mlp.output) != 1) continue;
        seg_ids.push_back(s_ad_mlp);

        const ggml_tensor* x_2 = gr_mlp.gres_residual;
        const ggml_tensor* x_1 = x_2;

        // Sub-block 2 (optional): AdaLN -> [Concat(cache1)] -> AudioConv1D -> Norm2D -> Mish -> [Concat(cache2)] -> AudioConv1D -> GatedRes
        bool has_conv = false;
        bool has_cnn_cache = false;
        uint32_t cnn_pad = 0;
        SdGraphSegment::Strided4dViewSpec cnn_c1_in, cnn_c2_in, cnn_dst;
        bool has_cnn_write = false;
        size_t s_gr_conv = stage1.size(), s_c2 = stage1.size(), s_mish = stage1.size();
        size_t s_cln = stage1.size(), s_c1 = stage1.size(), s_ad_conv = stage1.size();
        size_t s_j1 = stage1.size(), s_j2 = stage1.size();
        std::vector<size_t> trailing_seg_ids;
        auto is_dev_ion_f32 = [](const ggml_tensor* t) -> bool {
            return t && t->type == GGML_TYPE_F32 && t->buffer && !ggml_backend_buffer_is_host(t->buffer);
        };
        auto it_x2 = s1_by_out.find(x_2);
        if (it_x2 != s1_by_out.end() && !s1_merged[it_x2->second] &&
            stage1[it_x2->second].kind == SdGraphSegment::Kind::GatedResidual &&
            stage1[it_x2->second].gres_mod_frames == B && use_count(x_2) == 2) {
            const auto& gr_c = stage1[it_x2->second];
            auto it_c2 = s1_by_out.find(gr_c.input);
            if (it_c2 != s1_by_out.end() && !s1_merged[it_c2->second] &&
                stage1[it_c2->second].kind == SdGraphSegment::Kind::AudioConv1D &&
                use_count(stage1[it_c2->second].output) == 1) {
                const auto& c2 = stage1[it_c2->second];
                const ggml_tensor* c2_act_in = c2.input;
                size_t cand_j2 = stage1.size();
                SdGraphSegment::Strided4dViewSpec cand_c2_in;
                if (auto it_j2 = s1_by_out.find(c2.input);
                    it_j2 != s1_by_out.end() && !s1_merged[it_j2->second] &&
                    stage1[it_j2->second].kind == SdGraphSegment::Kind::Concat2D &&
                    stage1[it_j2->second].concat_dim == 1 &&
                    stage1[it_j2->second].concat_a_4d.valid && stage1[it_j2->second].concat_b_4d.valid &&
                    is_dev_ion_f32(stage1[it_j2->second].concat_a_4d.base) &&
                    stage1[it_j2->second].concat_a_4d.ne[0] == H &&
                    stage1[it_j2->second].concat_a_4d.ne[2] == B &&
                    stage1[it_j2->second].concat_a_4d.ne[3] == 1 &&
                    stage1[it_j2->second].concat_b_4d.elem_off == 0 &&
                    stage1[it_j2->second].concat_b_4d.ne[0] == H &&
                    stage1[it_j2->second].concat_b_4d.ne[1] == T &&
                    stage1[it_j2->second].concat_b_4d.ne[2] == B) {
                    cand_j2 = it_j2->second;
                    cand_c2_in = stage1[cand_j2].concat_a_4d;
                    c2_act_in = stage1[cand_j2].concat_b_4d.base;
                }
                auto it_mi = s1_by_out.find(c2_act_in);
                if (it_mi != s1_by_out.end() && !s1_merged[it_mi->second] &&
                    stage1[it_mi->second].kind == SdGraphSegment::Kind::Elementwise2D &&
                    stage1[it_mi->second].elem_kind == SdGraphSegment::ElemKind::Mish &&
                    use_count(stage1[it_mi->second].output) == 1) {
                    const auto& mi = stage1[it_mi->second];
                    auto it_cln = s1_by_out.find(mi.input);
                    if (it_cln != s1_by_out.end() && !s1_merged[it_cln->second] &&
                        stage1[it_cln->second].kind == SdGraphSegment::Kind::Norm2D &&
                        use_count(stage1[it_cln->second].output) == 1 &&
                        (stage1[it_cln->second].output->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                        const auto& cln = stage1[it_cln->second];
                        auto it_c1 = s1_by_out.find(cln.input);
                        if (it_c1 != s1_by_out.end() && !s1_merged[it_c1->second] &&
                            stage1[it_c1->second].kind == SdGraphSegment::Kind::AudioConv1D &&
                            use_count(stage1[it_c1->second].output) == 1) {
                            const auto& c1 = stage1[it_c1->second];
                            const ggml_tensor* c1_act_in = c1.input;
                            size_t cand_j1 = stage1.size();
                            SdGraphSegment::Strided4dViewSpec cand_c1_in;
                            if (cand_j2 < stage1.size()) {
                                if (auto it_j1 = s1_by_out.find(c1.input);
                                    it_j1 != s1_by_out.end() && !s1_merged[it_j1->second] &&
                                    stage1[it_j1->second].kind == SdGraphSegment::Kind::Concat2D &&
                                    stage1[it_j1->second].concat_dim == 1 &&
                                    stage1[it_j1->second].concat_a_4d.valid && stage1[it_j1->second].concat_b_4d.valid &&
                                    is_dev_ion_f32(stage1[it_j1->second].concat_a_4d.base) &&
                                    stage1[it_j1->second].concat_a_4d.ne[0] == H &&
                                    stage1[it_j1->second].concat_a_4d.ne[1] == cand_c2_in.ne[1] &&
                                    stage1[it_j1->second].concat_a_4d.ne[2] == B &&
                                    stage1[it_j1->second].concat_a_4d.ne[3] == 1 &&
                                    stage1[it_j1->second].concat_b_4d.elem_off == 0 &&
                                    stage1[it_j1->second].concat_b_4d.ne[0] == H &&
                                    stage1[it_j1->second].concat_b_4d.ne[1] == T &&
                                    stage1[it_j1->second].concat_b_4d.ne[2] == B) {
                                    cand_j1 = it_j1->second;
                                    cand_c1_in = stage1[cand_j1].concat_a_4d;
                                    c1_act_in = stage1[cand_j1].concat_b_4d.base;
                                }
                            }
                            const bool conv_stream_ok =
                                (cand_j1 < stage1.size() && cand_j2 < stage1.size() &&
                                 cand_c1_in.ne[1] == static_cast<uint32_t>(c1.weight->ne[0] - 1) &&
                                 c1.pw == 0 && c2.pw == 0 && !c1.conv1d_has_pad_right && !c2.conv1d_has_pad_right);
                            const bool conv_nonstream_ok = (cand_j1 == stage1.size() && cand_j2 == stage1.size());
                            auto it_adc = s1_by_out.find(c1_act_in);
                            if ((conv_stream_ok || conv_nonstream_ok) &&
                                it_adc != s1_by_out.end() && !s1_merged[it_adc->second] &&
                                stage1[it_adc->second].kind == SdGraphSegment::Kind::AdaLNZero &&
                                stage1[it_adc->second].adaln_mod_frames == B &&
                                stage1[it_adc->second].input == gr_c.gres_residual &&
                                stage1[it_adc->second].adaln_shift && stage1[it_adc->second].adaln_scale &&
                                use_count(stage1[it_adc->second].output) == 1 &&
                                c1.conv1d_input_nlc && c1.conv1d_output_nlc &&
                                c2.conv1d_input_nlc && c2.conv1d_output_nlc &&
                                c1.sw == 1 && c1.dw == 1 && c2.sw == 1 && c2.dw == 1 &&
                                !c1.conv1d_clamp && !c2.conv1d_clamp &&
                                c1.weight->ne[0] == c2.weight->ne[0] &&
                                c1.weight->ne[1] == static_cast<int64_t>(H) &&
                                c1.weight->ne[2] == static_cast<int64_t>(H) &&
                                c2.weight->ne[1] == static_cast<int64_t>(H) &&
                                c2.weight->ne[2] == static_cast<int64_t>(H) &&
                                c1.pw == c2.pw &&
                                (c1.conv1d_has_pad_right ? c1.conv1d_pad_right : c1.pw) ==
                                    (c2.conv1d_has_pad_right ? c2.conv1d_pad_right : c2.pw)) {
                                bool cnn_ok = true;
                                if (conv_stream_ok) {
                                    // Find the merged_cache = CONCAT(tail(j1), tail(j2), dim=0) -> CPY(dst_cnn)
                                    const ggml_tensor* j1_out = stage1[cand_j1].output;
                                    const ggml_tensor* j2_out = stage1[cand_j2].output;
                                    size_t found_m = stage1.size(), found_cpy = stage1.size();
                                    if (auto cit = concat_by_a_base.find(j1_out); cit != concat_by_a_base.end()) {
                                        for (size_t si : cit->second) {
                                            if (s1_merged[si]) continue;
                                            const auto& sg = stage1[si];
                                            if (sg.concat_dim == 0 &&
                                                ((sg.concat_a_4d.valid && sg.concat_b_4d.valid &&
                                                  sg.concat_a_4d.base == j1_out && sg.concat_b_4d.base == j2_out &&
                                                  sg.concat_a_4d.elem_off == static_cast<uint64_t>(T) * H &&
                                                  sg.concat_b_4d.elem_off == static_cast<uint64_t>(T) * H) ||
                                                 (!sg.concat_a_4d.valid && sg.input == j1_out && sg.concat_b == j2_out &&
                                                  sg.concat_a_elem_off == static_cast<uint64_t>(T) * H &&
                                                  sg.concat_b_elem_off == static_cast<uint64_t>(T) * H))) {
                                                found_m = si;
                                                break;
                                            }
                                        }
                                    }
                                    if (found_m < stage1.size()) {
                                        const ggml_tensor* m_out = stage1[found_m].output;
                                        if (auto cpit = cpy_by_src_base.find(m_out); cpit != cpy_by_src_base.end()) {
                                            for (size_t si : cpit->second) {
                                                if (s1_merged[si]) continue;
                                                const auto& sg = stage1[si];
                                                if (sg.copy_src_4d.elem_off == 0 &&
                                                    use_count(sg.output) == 0 && is_dev_ion_f32(sg.copy_dst_4d.base) &&
                                                    sg.copy_dst_4d.ne[0] == 2u * H && sg.copy_dst_4d.ne[1] == cand_c1_in.ne[1] &&
                                                    sg.copy_dst_4d.ne[2] == B && sg.copy_dst_4d.ne[3] == 1) {
                                                    found_cpy = si;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    if (found_m < stage1.size() && found_cpy < stage1.size() &&
                                        use_count(j1_out) == 2 && use_count(j2_out) == 2 &&
                                        use_count(stage1[found_m].output) == 1) {
                                        has_cnn_cache = true;
                                        cnn_pad = cand_c1_in.ne[1];
                                        cnn_c1_in = cand_c1_in;
                                        cnn_c2_in = cand_c2_in;
                                        has_cnn_write = true;
                                        cnn_dst = stage1[found_cpy].copy_dst_4d;
                                        s_j1 = cand_j1;
                                        s_j2 = cand_j2;
                                        trailing_seg_ids.push_back(found_m);
                                        trailing_seg_ids.push_back(found_cpy);
                                    } else {
                                        cnn_ok = false;
                                    }
                                }
                                if (cnn_ok) {
                                    has_conv = true;
                                    s_gr_conv = it_x2->second;
                                    s_c2 = it_c2->second;
                                    s_mish = it_mi->second;
                                    s_cln = it_cln->second;
                                    s_c1 = it_c1->second;
                                    s_ad_conv = it_adc->second;
                                    x_1 = gr_c.gres_residual;
                                    seg_ids.push_back(s_gr_conv);
                                    seg_ids.push_back(s_c2);
                                    seg_ids.push_back(s_mish);
                                    seg_ids.push_back(s_cln);
                                    seg_ids.push_back(s_c1);
                                    seg_ids.push_back(s_ad_conv);
                                    if (s_j1 < stage1.size()) seg_ids.push_back(s_j1);
                                    if (s_j2 < stage1.size()) seg_ids.push_back(s_j2);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Sub-block 1: AdaLN -> Q/K/V (separate or fused QKV) (+ optional QK-Norm) (+ optional streaming att_cache) -> JointAttn(B) -> OutProj -> GatedRes(B)
        auto it_gr_msa = s1_by_out.find(x_1);
        if (it_gr_msa == s1_by_out.end() || s1_merged[it_gr_msa->second]) continue;
        const size_t s_gr_msa = it_gr_msa->second;
        const auto& gr_msa = stage1[s_gr_msa];
        if (gr_msa.kind != SdGraphSegment::Kind::GatedResidual || gr_msa.gres_mod_frames != B ||
            use_count(x_1) != 2 || !gr_msa.gres_residual || !gr_msa.gres_gate) continue;
        seg_ids.push_back(s_gr_msa);

        auto it_proj = s1_by_out.find(gr_msa.input);
        if (it_proj == s1_by_out.end() || s1_merged[it_proj->second]) continue;
        const size_t s_proj = it_proj->second;
        const auto& proj = stage1[s_proj];
        if (proj.kind != SdGraphSegment::Kind::Linear2D || !is_bf16_linear_w(proj.weight) ||
            proj.weight->ne[0] != static_cast<int64_t>(H) || proj.weight->ne[1] != static_cast<int64_t>(H) ||
            use_count(proj.output) != 1) continue;
        seg_ids.push_back(s_proj);

        auto it_attn = s1_by_out.find(proj.input);
        if (it_attn == s1_by_out.end() || s1_merged[it_attn->second]) continue;
        const size_t s_attn = it_attn->second;
        const auto& attn = stage1[s_attn];
        const bool attn_nonstream = (attn.attn_direct_token_major && attn.attn_s_q == T && attn.attn_s_kv == T && T <= 512u);
        const bool attn_stream = (!attn.attn_direct_token_major && attn.attn_v_is_token_major &&
                                  attn.attn_s_q == T && attn.attn_s_kv > T && attn.attn_s_kv <= 2048u && T <= 512u);
        if (attn.kind != SdGraphSegment::Kind::JointAttention ||
            (!attn_nonstream && !attn_stream) || attn.attn_batch != B ||
            attn.attn_apply_rope || attn.attn_has_qk_norm ||
            attn.attn_rel_bias_table != nullptr ||
            attn.attn_n_heads != attn.attn_n_kv_heads ||
            attn.attn_n_heads * attn.attn_head_dim != H ||
            (attn.attn_head_dim % 8u) != 0 ||
            use_count(attn.output) != 1) continue;
        seg_ids.push_back(s_attn);

        const uint32_t H_q = attn.attn_n_heads;
        const uint32_t D = attn.attn_head_dim;
        const uint32_t S_kv = attn.attn_s_kv;

        bool has_qkn = false;
        size_t s_qn = stage1.size(), s_kn = stage1.size();
        const ggml_tensor* msa_lin_in = nullptr;
        const ggml_tensor *w_qkv = nullptr, *b_qkv = nullptr;
        const ggml_tensor *w_q = nullptr, *b_q = nullptr, *w_k = nullptr, *b_k = nullptr, *w_v = nullptr, *b_v = nullptr;
        bool has_att_cache = false;
        uint32_t att_t_cache = 0;
        SdGraphSegment::Strided4dViewSpec att_k_in, att_v_in;
        std::vector<SdGraphSegment::CfgDitSpec::AttCacheWrite> att_writes;
        int expected_ad_msa_uses = 3;

        if (attn_nonstream) {
            const ggml_tensor* q_src = attn.attn_q;
            const ggml_tensor* k_src = attn.attn_k;
            const ggml_tensor* v_src = peel_shape_views_collect(attn.attn_v, bridge_nodes);
            auto it_qn = s1_by_out.find(q_src);
            auto it_kn = s1_by_out.find(k_src);
            if (it_qn != s1_by_out.end() && it_kn != s1_by_out.end() &&
                !s1_merged[it_qn->second] && !s1_merged[it_kn->second] &&
                stage1[it_qn->second].kind == SdGraphSegment::Kind::Norm2D &&
                stage1[it_kn->second].kind == SdGraphSegment::Kind::Norm2D &&
                stage1[it_qn->second].norm_rms == stage1[it_kn->second].norm_rms &&
                stage1[it_qn->second].eps == stage1[it_kn->second].eps &&
                use_count(q_src) == 1 && use_count(k_src) == 1 &&
                q_src->ne[0] == static_cast<int64_t>(D) && k_src->ne[0] == static_cast<int64_t>(D)) {
                has_qkn = true;
                s_qn = it_qn->second;
                s_kn = it_kn->second;
                q_src = peel_shape_views_collect(stage1[s_qn].input, bridge_nodes);
                k_src = peel_shape_views_collect(stage1[s_kn].input, bridge_nodes);
                seg_ids.push_back(s_qn);
                seg_ids.push_back(s_kn);
            } else {
                q_src = peel_shape_views_collect(q_src, bridge_nodes);
                k_src = peel_shape_views_collect(k_src, bridge_nodes);
            }
            auto it_ql = s1_by_out.find(q_src);
            auto it_kl = s1_by_out.find(k_src);
            auto it_vl = s1_by_out.find(v_src);
            if (it_ql == s1_by_out.end() || it_kl == s1_by_out.end() || it_vl == s1_by_out.end() ||
                s1_merged[it_ql->second] || s1_merged[it_kl->second] || s1_merged[it_vl->second]) continue;
            const auto& ql = stage1[it_ql->second];
            const auto& kl = stage1[it_kl->second];
            const auto& vl = stage1[it_vl->second];
            if (ql.kind != SdGraphSegment::Kind::Linear2D || kl.kind != SdGraphSegment::Kind::Linear2D ||
                vl.kind != SdGraphSegment::Kind::Linear2D ||
                !is_bf16_linear_w(ql.weight) || !is_bf16_linear_w(kl.weight) || !is_bf16_linear_w(vl.weight) ||
                ql.weight->ne[0] != static_cast<int64_t>(H) || ql.weight->ne[1] != static_cast<int64_t>(H) ||
                kl.weight->ne[0] != static_cast<int64_t>(H) || kl.weight->ne[1] != static_cast<int64_t>(H) ||
                vl.weight->ne[0] != static_cast<int64_t>(H) || vl.weight->ne[1] != static_cast<int64_t>(H) ||
                use_count(ql.output) != 1 || use_count(kl.output) != 1 || use_count(vl.output) != 1 ||
                ql.input != kl.input || ql.input != vl.input) continue;
            w_q = ql.weight; b_q = ql.bias;
            w_k = kl.weight; b_k = kl.bias;
            w_v = vl.weight; b_v = vl.bias;
            msa_lin_in = ql.input;
            seg_ids.push_back(it_ql->second);
            seg_ids.push_back(it_kl->second);
            seg_ids.push_back(it_vl->second);
        } else {
            // Streaming fused-QKV + QK-Norm + external ION att_cache branch:
            //   attn.attn_q <- q_flat (DirectCopy4D CONT(PERMUTE(qn))) <- qn (Norm2D strided on qkv col 0)
            //   attn.attn_k <- [PERMUTE(PERMUTE(]keys[))] (Concat2D dim=1 of PERMUTE(kn) + k_cache_slice) <- kn (Norm2D strided on qkv col H)
            //   attn.attn_v <- v_total (Concat2D dim=2 of qkv col 2*H + PERMUTE(v_cache_slice))
            auto peel_k_views = [&](const ggml_tensor* t) -> const ggml_tensor* {
                const ggml_tensor* cur = peel_shape_views_collect(t, bridge_nodes);
                int guard = 0;
                while (cur && guard++ < 4 && cur->op == GGML_OP_PERMUTE && cur->src[0]) {
                    auto it = idx_of.find(cur);
                    if (it != idx_of.end()) bridge_nodes.push_back(it->second);
                    cur = cur->src[0];
                    cur = peel_shape_views_collect(cur, bridge_nodes);
                }
                return cur;
            };
            auto it_qf = s1_by_out.find(peel_shape_views_collect(attn.attn_q, bridge_nodes));
            auto it_keys = s1_by_out.find(peel_k_views(attn.attn_k));
            auto it_vtot = s1_by_out.find(peel_shape_views_collect(attn.attn_v, bridge_nodes));
            if (it_qf == s1_by_out.end() || it_keys == s1_by_out.end() || it_vtot == s1_by_out.end() ||
                s1_merged[it_qf->second] || s1_merged[it_keys->second] || s1_merged[it_vtot->second]) continue;
            const auto& qf = stage1[it_qf->second];
            const auto& keys_s = stage1[it_keys->second];
            const auto& vtot_s = stage1[it_vtot->second];
            if (qf.kind != SdGraphSegment::Kind::DirectCopy4D || qf.copy_is_cpy || !qf.copy_src_4d.valid ||
                qf.copy_src_4d.ne[0] != D || qf.copy_src_4d.ne[1] != T ||
                qf.copy_src_4d.ne[2] != H_q || qf.copy_src_4d.ne[3] != B ||
                qf.copy_src_4d.stride[1] != H || qf.copy_src_4d.stride[2] != D ||
                qf.copy_src_4d.elem_off != 0) continue;
            const uint32_t t_cache = S_kv - T;
            if (keys_s.kind != SdGraphSegment::Kind::Concat2D || keys_s.concat_dim != 1 ||
                !keys_s.concat_a_4d.valid || !keys_s.concat_b_4d.valid ||
                keys_s.concat_a_4d.ne[0] != D || keys_s.concat_a_4d.ne[1] != T ||
                keys_s.concat_a_4d.ne[2] != H_q || keys_s.concat_a_4d.ne[3] != B ||
                keys_s.concat_a_4d.stride[1] != H || keys_s.concat_a_4d.stride[2] != D ||
                keys_s.concat_a_4d.elem_off != 0 ||
                !is_dev_ion_f32(keys_s.concat_b_4d.base) ||
                keys_s.concat_b_4d.ne[0] != D || keys_s.concat_b_4d.ne[1] != t_cache ||
                keys_s.concat_b_4d.ne[2] != H_q || keys_s.concat_b_4d.ne[3] != B) continue;
            if (vtot_s.kind != SdGraphSegment::Kind::Concat2D || vtot_s.concat_dim != 2 ||
                !vtot_s.concat_a_4d.valid || !vtot_s.concat_b_4d.valid ||
                vtot_s.concat_a_4d.ne[0] != D || vtot_s.concat_a_4d.ne[1] != H_q ||
                vtot_s.concat_a_4d.ne[2] != T || vtot_s.concat_a_4d.ne[3] != B ||
                vtot_s.concat_a_4d.stride[1] != D || vtot_s.concat_a_4d.stride[2] != 3u * H ||
                vtot_s.concat_a_4d.elem_off != 2u * H ||
                !is_dev_ion_f32(vtot_s.concat_b_4d.base) ||
                vtot_s.concat_b_4d.ne[0] != D || vtot_s.concat_b_4d.ne[1] != H_q ||
                vtot_s.concat_b_4d.ne[2] != t_cache || vtot_s.concat_b_4d.ne[3] != B) continue;
            auto it_qn = s1_by_out.find(qf.copy_src_4d.base);
            auto it_kn = s1_by_out.find(keys_s.concat_a_4d.base);
            if (it_qn == s1_by_out.end() || it_kn == s1_by_out.end() ||
                s1_merged[it_qn->second] || s1_merged[it_kn->second]) continue;
            const auto& qn = stage1[it_qn->second];
            const auto& kn = stage1[it_kn->second];
            if (qn.kind != SdGraphSegment::Kind::Norm2D || kn.kind != SdGraphSegment::Kind::Norm2D ||
                qn.norm_rms != kn.norm_rms || qn.eps != kn.eps ||
                !qn.copy_src_4d.valid || !kn.copy_src_4d.valid ||
                qn.copy_src_4d.base != kn.copy_src_4d.base ||
                qn.copy_src_4d.base != vtot_s.concat_a_4d.base ||
                qn.copy_src_4d.elem_off != 0 || kn.copy_src_4d.elem_off != H ||
                qn.copy_src_4d.stride[2] != 3u * H || kn.copy_src_4d.stride[2] != 3u * H ||
                qn.output->ne[0] != static_cast<int64_t>(D) || kn.output->ne[0] != static_cast<int64_t>(D)) continue;
            auto it_qkv = s1_by_out.find(qn.copy_src_4d.base);
            if (it_qkv == s1_by_out.end() || s1_merged[it_qkv->second]) continue;
            const auto& qkv_lin = stage1[it_qkv->second];
            if (qkv_lin.kind != SdGraphSegment::Kind::Linear2D || !is_bf16_linear_w(qkv_lin.weight) ||
                qkv_lin.weight->ne[0] != static_cast<int64_t>(H) ||
                qkv_lin.weight->ne[1] != static_cast<int64_t>(3u * H)) continue;

            // Collect trailing external ION att_cache CPY writebacks (o5_write_estimator_cache_layer)
            const ggml_tensor* qkv_out = qkv_lin.output;
            const ggml_tensor* kn_out = kn.output;
            const ggml_tensor* keys_out = keys_s.output;
            const ggml_tensor* vtot_out = vtot_s.output;
            bool att_writes_ok = true;
            std::vector<size_t> att_trail_ids;
            const ggml_tensor* att_srcs[4] = {kn_out, qkv_out, keys_out, vtot_out};
            for (const ggml_tensor* src_key : att_srcs) {
                auto cpit = cpy_by_src_base.find(src_key);
                if (cpit == cpy_by_src_base.end()) continue;
                for (size_t si : cpit->second) {
                    if (s1_merged[si]) continue;
                    const auto& sg = stage1[si];
                    const auto& vs = sg.copy_src_4d;
                    const auto& vd = sg.copy_dst_4d;
                    if (!vd.valid || !is_dev_ion_f32(vd.base)) continue;
                    if (vs.base == kn_out && vs.ne[0] == D && vs.ne[2] == H_q && vs.ne[3] == B &&
                        vs.stride[1] == H && vs.stride[2] == D && (vs.elem_off % H) == 0) {
                        if (use_count(sg.output) != 0) { att_writes_ok = false; break; }
                        att_writes.push_back({false, static_cast<uint32_t>(vs.elem_off / H), vs.ne[1], vd});
                        att_trail_ids.push_back(si);
                    } else if (vs.base == qkv_out && vs.ne[0] == D && vs.ne[2] == H_q && vs.ne[3] == B &&
                               vs.stride[1] == 3u * H && vs.stride[2] == D &&
                               vs.elem_off >= 2u * H && ((vs.elem_off - 2u * H) % (3u * H)) == 0) {
                        if (use_count(sg.output) != 0) { att_writes_ok = false; break; }
                        att_writes.push_back({true, static_cast<uint32_t>((vs.elem_off - 2u * H) / (3u * H)), vs.ne[1], vd});
                        att_trail_ids.push_back(si);
                    } else if (vs.base == keys_out && vs.ne[0] == D && vs.ne[2] == H_q && vs.ne[3] == B &&
                               vs.stride[1] == D && (vs.elem_off % D) == 0) {
                        if (use_count(sg.output) != 0) { att_writes_ok = false; break; }
                        att_writes.push_back({false, static_cast<uint32_t>(vs.elem_off / D), vs.ne[1], vd});
                        att_trail_ids.push_back(si);
                    } else if (vs.base == vtot_out && vs.ne[0] == D && vs.ne[2] == H_q && vs.ne[3] == B &&
                               vs.stride[1] == H && vs.stride[2] == D && (vs.elem_off % H) == 0) {
                        if (use_count(sg.output) != 0) { att_writes_ok = false; break; }
                        att_writes.push_back({true, static_cast<uint32_t>(vs.elem_off / H), vs.ne[1], vd});
                        att_trail_ids.push_back(si);
                    }
                }
                if (!att_writes_ok) break;
            }
            // Also check for non-shared_end prepend path: packed=CONCAT(k_perm, v_perm, 0) -> full=CONCAT(packed, prev, 1) -> CPY
            if (att_writes_ok && att_trail_ids.empty()) {
                size_t found_pk = stage1.size(), found_full = stage1.size();
                if (auto cit = concat_by_a_base.find(kn_out); cit != concat_by_a_base.end()) {
                    for (size_t si : cit->second) {
                        if (s1_merged[si]) continue;
                        const auto& sg = stage1[si];
                        if (sg.concat_dim == 0 && sg.concat_a_4d.valid && sg.concat_b_4d.valid &&
                            sg.concat_a_4d.base == kn_out && sg.concat_b_4d.base == qkv_out &&
                            sg.concat_b_4d.elem_off == 2u * H) {
                            found_pk = si;
                            break;
                        }
                    }
                }
                if (found_pk < stage1.size()) {
                    if (auto cit = concat_by_a_base.find(stage1[found_pk].output); cit != concat_by_a_base.end()) {
                        for (size_t si : cit->second) {
                            if (s1_merged[si]) continue;
                            const auto& sg = stage1[si];
                            if (sg.concat_dim == 1 && sg.concat_a_4d.valid && sg.concat_b_4d.valid &&
                                sg.concat_b_4d.base == keys_s.concat_b_4d.base) {
                                found_full = si;
                                break;
                            }
                        }
                    }
                }
                if (found_full < stage1.size()) {
                    const ggml_tensor* f_out = stage1[found_full].output;
                    att_trail_ids.push_back(found_pk);
                    att_trail_ids.push_back(found_full);
                    if (auto cpit = cpy_by_src_base.find(f_out); cpit != cpy_by_src_base.end()) {
                        for (size_t si : cpit->second) {
                            if (s1_merged[si]) continue;
                            const auto& sg = stage1[si];
                            if (sg.copy_src_4d.ne[0] == 2u * D &&
                                sg.copy_src_4d.ne[2] == H_q && sg.copy_src_4d.ne[3] == B &&
                                (sg.copy_src_4d.elem_off % (2u * D)) == 0 &&
                                use_count(sg.output) == 0 && is_dev_ion_f32(sg.copy_dst_4d.base)) {
                                const uint32_t t0 = static_cast<uint32_t>(sg.copy_src_4d.elem_off / (2u * D));
                                SdGraphSegment::Strided4dViewSpec dk = sg.copy_dst_4d;
                                dk.ne[0] = D;
                                SdGraphSegment::Strided4dViewSpec dv = dk;
                                dv.elem_off += D;
                                att_writes.push_back({false, t0, sg.copy_src_4d.ne[1], dk});
                                att_writes.push_back({true, t0, sg.copy_src_4d.ne[1], dv});
                                att_trail_ids.push_back(si);
                            }
                        }
                    }
                }
            }
            if (!att_writes_ok || att_writes.empty()) continue;

            has_qkn = true;
            s_qn = it_qn->second;
            s_kn = it_kn->second;
            w_qkv = qkv_lin.weight;
            b_qkv = qkv_lin.bias;
            msa_lin_in = qkv_lin.input;
            expected_ad_msa_uses = 1;
            has_att_cache = true;
            att_t_cache = t_cache;
            att_k_in = keys_s.concat_b_4d;
            att_v_in = vtot_s.concat_b_4d;
            seg_ids.push_back(it_qf->second);
            seg_ids.push_back(it_keys->second);
            seg_ids.push_back(it_vtot->second);
            seg_ids.push_back(s_qn);
            seg_ids.push_back(s_kn);
            seg_ids.push_back(it_qkv->second);
            trailing_seg_ids.insert(trailing_seg_ids.end(), att_trail_ids.begin(), att_trail_ids.end());
        }

        auto it_ad_msa = s1_by_out.find(msa_lin_in);
        if (it_ad_msa == s1_by_out.end() || s1_merged[it_ad_msa->second]) continue;
        const size_t s_ad_msa = it_ad_msa->second;
        const auto& ad_msa = stage1[s_ad_msa];
        if (ad_msa.kind != SdGraphSegment::Kind::AdaLNZero || ad_msa.adaln_mod_frames != B ||
            ad_msa.input != gr_msa.gres_residual || !ad_msa.adaln_shift || !ad_msa.adaln_scale ||
            use_count(ad_msa.output) != expected_ad_msa_uses) continue;
        seg_ids.push_back(s_ad_msa);

        // Verify all modulation slices (6 without conv, 9 with conv) come from the same ada_base!
        const ggml_tensor* ada_base = nullptr;
        uint32_t msa_sh = 0, msa_sc = 0, msa_gt = 0;
        uint32_t mlp_sh = 0, mlp_sc = 0, mlp_gt = 0;
        uint32_t cnv_sh = 0, cnv_sc = 0, cnv_gt = 0;
        const ggml_tensor *a0 = nullptr, *a1 = nullptr, *a2 = nullptr;
        const ggml_tensor *a3 = nullptr, *a4 = nullptr, *a5 = nullptr;
        if (!extract_ada_slice(ad_msa.adaln_shift, H, B, a0, msa_sh, bridge_nodes) ||
            !extract_ada_slice(ad_msa.adaln_scale, H, B, a1, msa_sc, bridge_nodes) ||
            !extract_ada_slice(gr_msa.gres_gate, H, B, a2, msa_gt, bridge_nodes) ||
            !extract_ada_slice(ad_mlp.adaln_shift, H, B, a3, mlp_sh, bridge_nodes) ||
            !extract_ada_slice(ad_mlp.adaln_scale, H, B, a4, mlp_sc, bridge_nodes) ||
            !extract_ada_slice(gr_mlp.gres_gate, H, B, a5, mlp_gt, bridge_nodes)) {
            continue;
        }
        ada_base = a0;
        if (a1 != ada_base || a2 != ada_base || a3 != ada_base || a4 != ada_base || a5 != ada_base) continue;
        if (has_conv) {
            const ggml_tensor *a6 = nullptr, *a7 = nullptr, *a8 = nullptr;
            if (!extract_ada_slice(stage1[s_ad_conv].adaln_shift, H, B, a6, cnv_sh, bridge_nodes) ||
                !extract_ada_slice(stage1[s_ad_conv].adaln_scale, H, B, a7, cnv_sc, bridge_nodes) ||
                !extract_ada_slice(stage1[s_gr_conv].gres_gate, H, B, a8, cnv_gt, bridge_nodes) ||
                a6 != ada_base || a7 != ada_base || a8 != ada_base) {
                continue;
            }
        }
        const uint32_t expected_ada_chunks = has_conv ? 9u : 6u;
        const ggml_tensor* ada_cond_in = nullptr;
        const ggml_tensor* ada_w = nullptr;
        const ggml_tensor* ada_b = nullptr;
        const ggml_tensor* ada_precomp = nullptr;
        auto it_ada = s1_by_out.find(ada_base);
        if (it_ada != s1_by_out.end() && !s1_merged[it_ada->second]) {
            const size_t s_ada = it_ada->second;
            const auto& ada_seg = stage1[s_ada];
            if (ada_seg.kind == SdGraphSegment::Kind::Linear2D && is_bf16_linear_w(ada_seg.weight) &&
                ada_seg.weight->ne[0] == static_cast<int64_t>(H) &&
                ada_seg.weight->ne[1] == static_cast<int64_t>(expected_ada_chunks * H) &&
                use_count(ada_seg.output) == static_cast<int>(expected_ada_chunks)) {
                auto it_cs = s1_by_out.find(ada_seg.input);
                if (it_cs == s1_by_out.end() || s1_merged[it_cs->second]) continue;
                const size_t s_cs = it_cs->second;
                const auto& c_silu = stage1[s_cs];
                if (c_silu.kind != SdGraphSegment::Kind::Elementwise2D ||
                    c_silu.elem_kind != SdGraphSegment::ElemKind::Unary ||
                    c_silu.elem_unary != UnaryActKind::Silu ||
                    use_count(c_silu.output) != 1 ||
                    !c_silu.input || c_silu.input->ne[0] != static_cast<int64_t>(H) ||
                    static_cast<uint32_t>(ggml_nrows(c_silu.input)) != B) continue;
                ada_cond_in = c_silu.input;
                ada_w = ada_seg.weight;
                ada_b = ada_seg.bias;
                seg_ids.push_back(s_ada);
                seg_ids.push_back(s_cs);
            } else if (ada_seg.kind == SdGraphSegment::Kind::Elementwise2D &&
                       ada_seg.elem_kind == SdGraphSegment::ElemKind::Add &&
                       use_count(ada_seg.output) == static_cast<int>(expected_ada_chunks)) {
                auto is_precomp_proj = [&](const ggml_tensor* t) -> bool {
                    return t && !(t->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                           t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                           t->ne[0] == static_cast<int64_t>(expected_ada_chunks * H) &&
                           static_cast<uint32_t>(ggml_nrows(t)) == B;
                };
                auto is_ada_bias_vec = [&](const ggml_tensor* t) -> bool {
                    return t && t->op == GGML_OP_NONE && ggml_is_contiguous(t) &&
                           ggml_nelements(t) == static_cast<int64_t>(expected_ada_chunks * H);
                };
                if (is_precomp_proj(ada_seg.input) && is_ada_bias_vec(ada_seg.elem_b)) {
                    ada_precomp = ada_seg.input;
                    ada_b = ada_seg.elem_b;
                    seg_ids.push_back(s_ada);
                } else if (is_precomp_proj(ada_seg.elem_b) && is_ada_bias_vec(ada_seg.input)) {
                    ada_precomp = ada_seg.elem_b;
                    ada_b = ada_seg.input;
                    seg_ids.push_back(s_ada);
                } else {
                    continue;
                }
            } else {
                continue;
            }
        } else if (ada_base && !(ada_base->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                   ada_base->type == GGML_TYPE_F32 && ggml_is_contiguous(ada_base) &&
                   ada_base->ne[0] == static_cast<int64_t>(expected_ada_chunks * H) &&
                   static_cast<uint32_t>(ggml_nrows(ada_base)) == B) {
            ada_precomp = ada_base;
        } else {
            continue;
        }

        // Validate safety of core block AND absorbed trailing cache writebacks!
        std::vector<int> core_owned = bridge_nodes;
        for (size_t sid : seg_ids) append_owned_sorted(core_owned, stage1[sid].owned_nodes);
        std::sort(core_owned.begin(), core_owned.end());
        core_owned.erase(std::unique(core_owned.begin(), core_owned.end()), core_owned.end());

        std::vector<int> all_owned = core_owned;
        for (size_t sid : trailing_seg_ids) append_owned_sorted(all_owned, stage1[sid].owned_nodes);
        // Iteratively absorb any internal zero-op VIEW/PERMUTE/RESHAPE bridge nodes whose consumers
        // all live inside `all_owned` (e.g., shared `v_heads` feeding both `v_total` and trailing `att_cache` CPY).
        if (++cur_ao_stamp == 0u) {
            std::fill(ao_stamp.begin(), ao_stamp.end(), 0u);
            cur_ao_stamp = 1u;
        }
        const uint32_t ao_mark = cur_ao_stamp;
        {
            for (int oi : all_owned) ao_stamp[static_cast<size_t>(oi)] = ao_mark;
            const int out_idx = idx_of[gr_mlp.output];
            std::function<bool(int, int, std::vector<int>&)> can_absorb = [&](int ni, int depth, std::vector<int>& chain) -> bool {
                if (ao_stamp[static_cast<size_t>(ni)] == ao_mark) return true;
                if (depth > 8) return false;
                const ggml_tensor* nd = ggml_graph_node(cgraph, ni);
                if (nd->op != GGML_OP_VIEW && nd->op != GGML_OP_PERMUTE && nd->op != GGML_OP_RESHAPE) return false;
                auto ccit = consumers.find(nd);
                if (ccit == consumers.end() || ccit->second.empty()) return false;
                for (int cci : ccit->second) {
                    if (!can_absorb(cci, depth + 1, chain)) return false;
                }
                chain.push_back(ni);
                return true;
            };
            for (int iter = 0; iter < 6; ++iter) {
                bool added = false;
                const size_t cur_n = all_owned.size();
                for (size_t k = 0; k < cur_n; ++k) {
                    const int oi = all_owned[k];
                    if (oi == out_idx) continue;
                    const ggml_tensor* on = ggml_graph_node(cgraph, oi);
                    auto cit = consumers.find(on);
                    if (cit == consumers.end()) continue;
                    for (int ci : cit->second) {
                        if (ao_stamp[static_cast<size_t>(ci)] == ao_mark) continue;
                        std::vector<int> chain;
                        if (can_absorb(ci, 0, chain)) {
                            for (int x : chain) {
                                if (ao_stamp[static_cast<size_t>(x)] != ao_mark) {
                                    ao_stamp[static_cast<size_t>(x)] = ao_mark;
                                    all_owned.push_back(x);
                                    added = true;
                                }
                            }
                        }
                    }
                }
                if (!added) break;
            }
            std::sort(all_owned.begin(), all_owned.end());
            all_owned.erase(std::unique(all_owned.begin(), all_owned.end()), all_owned.end());

            // Ensure no external consumer outside `all_owned` reads any interior node other than gr_mlp.output
            bool leaks = false;
            for (int oi : all_owned) {
                if (oi == out_idx) continue;
                const ggml_tensor* on = ggml_graph_node(cgraph, oi);
                if (auto cit = consumers.find(on); cit != consumers.end()) {
                    for (int ci : cit->second) {
                        if (ao_stamp[static_cast<size_t>(ci)] != ao_mark) { leaks = true; break; }
                    }
                }
                if (leaks) break;
            }
            if (leaks) continue;
        }
        // Check deferral hazard ONLY on core_owned (trailing CPYs are side-effect sinks executed at gr_mlp.last_node_idx!)
        if (has_deferral_hazard(core_owned)) continue;
        // Also ensure no node between gr_mlp.last_node_idx and trailing CPY reads the destination ION slice!
        const int exec_idx = gr_mlp.last_node_idx;
        if (!trailing_seg_ids.empty()) {
            std::vector<const ggml_tensor*> written_bases;
            written_bases.reserve(att_writes.size() + 1u);
            auto add_wb = [&](const ggml_tensor* b) {
                if (b && std::find(written_bases.begin(), written_bases.end(), b) == written_bases.end()) {
                    written_bases.push_back(b);
                }
            };
            for (const auto& aw : att_writes) add_wb(aw.dst.base);
            if (has_cnn_write) add_wb(cnn_dst.base);
            bool dst_hazard = false;
            int max_trail_idx = exec_idx;
            for (size_t sid : trailing_seg_ids) {
                if (stage1[sid].last_node_idx > max_trail_idx) max_trail_idx = stage1[sid].last_node_idx;
            }
            // Check exact per-(n, c) 2D plane byte range overlap on written_bases in (exec_idx, max_trail_idx)
            // (4D/3D strided views across batches span interleaved layers, so a single [min, max] span false-positives!)
            auto check_dst_overlap = [&](const SdGraphSegment::Strided4dViewSpec& dst, const ggml_tensor* t) -> bool {
                if (!t || !dst.base) return false;
                const ggml_tensor* rb = t;
                uint64_t toff = 0;
                int g = 0;
                while (rb && rb->view_src && g++ < 16) { toff += static_cast<uint64_t>(rb->view_offs); rb = rb->view_src; }
                if (rb != dst.base) return false;
                const uint64_t t_es = static_cast<uint64_t>(ggml_type_size(t->type));
                const uint64_t d_plane_span =
                    (static_cast<uint64_t>(dst.ne[0] - 1u) +
                     static_cast<uint64_t>(dst.ne[1] - 1u) * dst.stride[1] + 1ULL) * sizeof(float);
                const uint64_t t_plane_span =
                    static_cast<uint64_t>(std::max<int64_t>(t->ne[0] - 1, 0)) * static_cast<uint64_t>(t->nb[0]) +
                    static_cast<uint64_t>(std::max<int64_t>(t->ne[1] - 1, 0)) * static_cast<uint64_t>(t->nb[1]) + t_es;
                const uint32_t tn3 = static_cast<uint32_t>(std::max<int64_t>(t->ne[3], 1));
                const uint32_t tn2 = static_cast<uint32_t>(std::max<int64_t>(t->ne[2], 1));
                // If t has huge outer dim count, fall back conservatively to batch-level intervals
                if (static_cast<uint64_t>(tn3) * tn2 > 64ULL) {
                    for (uint32_t dn = 0; dn < dst.ne[3]; ++dn) {
                        for (uint32_t dc = 0; dc < dst.ne[2]; ++dc) {
                            const uint64_t dlo = (dst.elem_off + static_cast<uint64_t>(dn) * dst.stride[3] +
                                                  static_cast<uint64_t>(dc) * dst.stride[2]) * sizeof(float);
                            const uint64_t dhi = dlo + d_plane_span;
                            for (uint32_t i3 = 0; i3 < tn3; ++i3) {
                                const uint64_t tlo = toff + static_cast<uint64_t>(i3) * static_cast<uint64_t>(t->nb[3]);
                                const uint64_t thi = tlo + static_cast<uint64_t>(tn2 - 1u) * static_cast<uint64_t>(t->nb[2]) + t_plane_span;
                                if (dlo < thi && tlo < dhi) return true;
                            }
                        }
                    }
                    return false;
                }
                for (uint32_t dn = 0; dn < dst.ne[3]; ++dn) {
                    for (uint32_t dc = 0; dc < dst.ne[2]; ++dc) {
                        const uint64_t dlo = (dst.elem_off + static_cast<uint64_t>(dn) * dst.stride[3] +
                                              static_cast<uint64_t>(dc) * dst.stride[2]) * sizeof(float);
                        const uint64_t dhi = dlo + d_plane_span;
                        for (uint32_t i3 = 0; i3 < tn3; ++i3) {
                            for (uint32_t i2 = 0; i2 < tn2; ++i2) {
                                const uint64_t tlo = toff + static_cast<uint64_t>(i3) * static_cast<uint64_t>(t->nb[3]) +
                                                     static_cast<uint64_t>(i2) * static_cast<uint64_t>(t->nb[2]);
                                const uint64_t thi = tlo + t_plane_span;
                                if (dlo < thi && tlo < dhi) return true;
                            }
                        }
                    }
                }
                return false;
            };
            for (const ggml_tensor* wb : written_bases) {
                auto rit = readers_by_base.find(wb);
                if (rit == readers_by_base.end()) continue;
                const auto& rlist = rit->second;
                auto it = std::upper_bound(rlist.begin(), rlist.end(), exec_idx,
                                           [](int v, const BaseReader& r) { return v < r.node_idx; });
                for (; it != rlist.end() && it->node_idx < max_trail_idx && !dst_hazard; ++it) {
                    if (ao_stamp[static_cast<size_t>(it->node_idx)] == ao_mark) continue;
                    for (const auto& aw : att_writes) {
                        if (aw.dst.base == wb && check_dst_overlap(aw.dst, it->src)) { dst_hazard = true; break; }
                    }
                    if (!dst_hazard && has_cnn_write && cnn_dst.base == wb &&
                        check_dst_overlap(cnn_dst, it->src)) {
                        dst_hazard = true;
                    }
                }
                if (dst_hazard) break;
            }
            if (dst_hazard) continue;
        }

        SdGraphSegment db;
        db.kind = SdGraphSegment::Kind::FusedCfgDitBlock;
        db.input = gr_msa.gres_residual;
        db.output = gr_mlp.output;
        db.attn_scale = attn.attn_scale;
        db.attn_direct_token_major = true;
        db.attn_batch = B;
        db.attn_n_heads = H_q;
        db.attn_n_kv_heads = H_q;
        db.attn_head_dim = D;
        db.attn_s_q = T;
        db.attn_s_kv = S_kv;
        db.attn_mask = attn.attn_mask;
        db.attn_mask_per_batch = attn.attn_mask_per_batch;

        auto sp = std::make_shared<SdGraphSegment::CfgDitSpec>();
        sp->cond_in = ada_cond_in;
        sp->ada_w = ada_w;
        sp->ada_b = ada_b;
        sp->ada_precomputed = ada_precomp;
        sp->norm1_rms = ad_msa.adaln_rms; sp->norm1_eps = ad_msa.eps;
        sp->norm1_w = ad_msa.adaln_norm_w; sp->norm1_b = ad_msa.adaln_norm_b;
        sp->norm2_rms = ad_mlp.adaln_rms; sp->norm2_eps = ad_mlp.eps;
        sp->norm2_w = ad_mlp.adaln_norm_w; sp->norm2_b = ad_mlp.adaln_norm_b;
        sp->msa_shift_idx = msa_sh; sp->msa_scale_idx = msa_sc; sp->msa_gate_idx = msa_gt;
        sp->mlp_shift_idx = mlp_sh; sp->mlp_scale_idx = mlp_sc; sp->mlp_gate_idx = mlp_gt;
        sp->msa_gate_tanh = gr_msa.gres_tanh;
        sp->mlp_gate_tanh = gr_mlp.gres_tanh;
        sp->w_qkv = w_qkv; sp->b_qkv = b_qkv;
        sp->w_q = w_q; sp->b_q = b_q;
        sp->w_k = w_k; sp->b_k = b_k;
        sp->w_v = w_v; sp->b_v = b_v;
        if (has_qkn) {
            sp->has_qk_norm = true;
            sp->qk_norm_rms = stage1[s_qn].norm_rms;
            sp->qk_norm_eps = stage1[s_qn].eps;
            sp->q_norm_w = stage1[s_qn].norm_w; sp->q_norm_b = stage1[s_qn].norm_b;
            sp->k_norm_w = stage1[s_kn].norm_w; sp->k_norm_b = stage1[s_kn].norm_b;
        }
        sp->w_proj = proj.weight; sp->b_proj = proj.bias;
        if (has_att_cache) {
            sp->has_att_cache = true;
            sp->att_t_cache = att_t_cache;
            sp->att_k_in = att_k_in;
            sp->att_v_in = att_v_in;
            sp->att_writes = std::move(att_writes);
        }
        if (has_conv) {
            const auto& adc = stage1[s_ad_conv];
            const auto& grc = stage1[s_gr_conv];
            const auto& c1 = stage1[s_c1];
            const auto& c2 = stage1[s_c2];
            const auto& cln = stage1[s_cln];
            sp->has_conv = true;
            sp->norm3_rms = adc.adaln_rms; sp->norm3_eps = adc.eps;
            sp->norm3_w = adc.adaln_norm_w; sp->norm3_b = adc.adaln_norm_b;
            sp->conv_shift_idx = cnv_sh; sp->conv_scale_idx = cnv_sc; sp->conv_gate_idx = cnv_gt;
            sp->conv_gate_tanh = grc.gres_tanh;
            sp->conv_k = static_cast<uint32_t>(c1.weight->ne[0]);
            sp->conv_pad_l = c1.pw;
            sp->conv_pad_r = c1.conv1d_has_pad_right ? c1.conv1d_pad_right : c1.pw;
            sp->conv1_w = c1.weight; sp->conv1_b = c1.bias;
            sp->conv_norm_rms = cln.norm_rms; sp->conv_norm_eps = cln.eps;
            sp->conv_norm_w = cln.norm_w; sp->conv_norm_b = cln.norm_b;
            sp->conv2_w = c2.weight; sp->conv2_b = c2.bias;
            if (has_cnn_cache) {
                sp->has_cnn_cache = true;
                sp->cnn_pad = cnn_pad;
                sp->cnn_c1_in = cnn_c1_in;
                sp->cnn_c2_in = cnn_c2_in;
                sp->has_cnn_write = has_cnn_write;
                sp->cnn_dst = cnn_dst;
            }
        }
        sp->fc1_w = fc1.weight; sp->fc1_b = fc1.bias;
        sp->mlp_act = act.elem_unary;
        sp->fc2_w = fc2.weight; sp->fc2_b = fc2.bias;
        db.cfg_dit = std::move(sp);

        db.owned_nodes = std::move(all_owned);
        db.last_node_idx = exec_idx;
        for (size_t sid : seg_ids) s1_merged[sid] = 1u;
        for (size_t sid : trailing_seg_ids) s1_merged[sid] = 1u;
        out.push_back(std::move(db));
    }

    // Pass 3d2: Pure-Topological Post-LN Transformer Encoder Block (`FusedPostLnEncoderBlock`):
    //   x_in -> {Q,K,V Linear2D} -> JointAttention(optional mask) -> FusedLinearResidual(Wo, res=x_in) -> Norm2D(LN1) -> h1
    //   h1   -> Linear2D(Wfc1) -> UnaryAct(GeluErf/GeluTanh/Silu/Relu) -> FusedLinearResidual(Wfc2, res=h1) -> Norm2D(LN2) -> out
    //   Collapses 10 segments into ONE NPU launch with ONE shared StaticProgram across all encoder layers!
    for (size_t s_ln2 = 0; s_ln2 < stage1.size(); ++s_ln2) {
        if (s1_merged[s_ln2]) continue;
        const auto& ln2 = stage1[s_ln2];
        if (ln2.kind != SdGraphSegment::Kind::Norm2D || !ln2.input) continue;
        auto it_fc2 = s1_by_out.find(ln2.input);
        if (it_fc2 == s1_by_out.end() || s1_merged[it_fc2->second]) continue;
        const size_t s_fc2 = it_fc2->second;
        const auto& fc2 = stage1[s_fc2];
        if (fc2.kind != SdGraphSegment::Kind::FusedLinearResidual || !is_bf16_linear_w(fc2.weight) ||
            use_count(fc2.output) != 1) continue;
        auto it_act = s1_by_out.find(fc2.input);
        if (it_act == s1_by_out.end() || s1_merged[it_act->second]) continue;
        const size_t s_act = it_act->second;
        const auto& act = stage1[s_act];
        if (act.kind != SdGraphSegment::Kind::Elementwise2D ||
            act.elem_kind != SdGraphSegment::ElemKind::Unary ||
            (act.elem_unary != UnaryActKind::GeluErf && act.elem_unary != UnaryActKind::GeluTanh &&
             act.elem_unary != UnaryActKind::Silu && act.elem_unary != UnaryActKind::Relu) ||
            use_count(act.output) != 1) continue;
        auto it_fc1 = s1_by_out.find(act.input);
        if (it_fc1 == s1_by_out.end() || s1_merged[it_fc1->second]) continue;
        const size_t s_fc1 = it_fc1->second;
        const auto& fc1 = stage1[s_fc1];
        if (fc1.kind != SdGraphSegment::Kind::Linear2D || !is_bf16_linear_w(fc1.weight) ||
            fc1.input != fc2.lin_residual || use_count(fc1.output) != 1) continue;
        auto it_ln1 = s1_by_out.find(fc1.input);
        if (it_ln1 == s1_by_out.end() || s1_merged[it_ln1->second]) continue;
        const size_t s_ln1 = it_ln1->second;
        const auto& ln1 = stage1[s_ln1];
        if (ln1.kind != SdGraphSegment::Kind::Norm2D || use_count(ln1.output) != 2) continue;
        auto it_proj = s1_by_out.find(ln1.input);
        if (it_proj == s1_by_out.end() || s1_merged[it_proj->second]) continue;
        const size_t s_proj = it_proj->second;
        const auto& proj = stage1[s_proj];
        if (proj.kind != SdGraphSegment::Kind::FusedLinearResidual || !is_bf16_linear_w(proj.weight) ||
            use_count(proj.output) != 1 || !proj.lin_residual) continue;
        auto it_attn = s1_by_out.find(proj.input);
        if (it_attn == s1_by_out.end() || s1_merged[it_attn->second]) continue;
        const size_t s_attn = it_attn->second;
        const auto& attn = stage1[s_attn];
        if (attn.kind != SdGraphSegment::Kind::JointAttention ||
            !attn.attn_direct_token_major || attn.attn_apply_rope ||
            attn.attn_has_qk_norm ||
            attn.attn_s_q != attn.attn_s_kv || attn.attn_n_heads != attn.attn_n_kv_heads ||
            attn.attn_batch < 1u || attn.attn_batch > 4u ||
            use_count(attn.output) != 1) continue;

        auto it_q = s1_by_out.find(attn.attn_q);
        auto it_k = s1_by_out.find(attn.attn_k);
        auto it_v = s1_by_out.find(attn.attn_v);
        if (it_q == s1_by_out.end() || it_k == s1_by_out.end() || it_v == s1_by_out.end()) continue;
        const size_t s_q = it_q->second, s_k = it_k->second, s_v = it_v->second;
        if (s1_merged[s_q] || s1_merged[s_k] || s1_merged[s_v] ||
            s_q == s_k || s_q == s_v || s_k == s_v) continue;
        const auto& ql = stage1[s_q];
        const auto& kl = stage1[s_k];
        const auto& vl = stage1[s_v];
        if (ql.kind != SdGraphSegment::Kind::Linear2D || kl.kind != SdGraphSegment::Kind::Linear2D ||
            vl.kind != SdGraphSegment::Kind::Linear2D ||
            !is_bf16_linear_w(ql.weight) || !is_bf16_linear_w(kl.weight) || !is_bf16_linear_w(vl.weight) ||
            use_count(ql.output) != 1 || use_count(kl.output) != 1 || use_count(vl.output) != 1) continue;

        const ggml_tensor* x_in = proj.lin_residual;
        if (ql.input != x_in || kl.input != x_in || vl.input != x_in) continue;

        const uint32_t H = static_cast<uint32_t>(x_in->ne[0]);
        const uint32_t FFN = static_cast<uint32_t>(fc1.weight->ne[1]);
        const uint32_t B = attn.attn_batch;
        const uint32_t T = attn.attn_s_q;
        if (H == 0 || (H % 16u) != 0 || FFN == 0 || (FFN % 16u) != 0 ||
            attn.attn_n_heads * attn.attn_head_dim != H ||
            ql.weight->ne[0] != static_cast<int64_t>(H) || ql.weight->ne[1] != static_cast<int64_t>(H) ||
            kl.weight->ne[0] != static_cast<int64_t>(H) || kl.weight->ne[1] != static_cast<int64_t>(H) ||
            vl.weight->ne[0] != static_cast<int64_t>(H) || vl.weight->ne[1] != static_cast<int64_t>(H) ||
            proj.weight->ne[0] != static_cast<int64_t>(H) || proj.weight->ne[1] != static_cast<int64_t>(H) ||
            fc1.weight->ne[0] != static_cast<int64_t>(H) ||
            fc2.weight->ne[0] != static_cast<int64_t>(FFN) || fc2.weight->ne[1] != static_cast<int64_t>(H) ||
            static_cast<uint32_t>(ggml_nrows(x_in)) != B * T) continue;

        const size_t seg_ids[] = {s_q, s_k, s_v, s_attn, s_proj, s_ln1, s_fc1, s_act, s_fc2, s_ln2};
        std::vector<int> combined_owned;
        for (size_t sid : seg_ids) append_owned_sorted(combined_owned, stage1[sid].owned_nodes);
        if (!is_merge_safe(combined_owned, ln2.output)) continue;

        SdGraphSegment eb;
        eb.kind = SdGraphSegment::Kind::FusedPostLnEncoderBlock;
        eb.input = x_in;
        eb.output = ln2.output;
        eb.attn_scale = attn.attn_scale;
        eb.attn_direct_token_major = true;
        eb.attn_batch = B;
        eb.attn_n_heads = attn.attn_n_heads;
        eb.attn_n_kv_heads = attn.attn_n_kv_heads;
        eb.attn_head_dim = attn.attn_head_dim;
        eb.attn_s_q = T;
        eb.attn_s_kv = T;
        eb.attn_mask = attn.attn_mask;
        eb.attn_mask_per_batch = attn.attn_mask_per_batch;

        auto sp = std::make_shared<SdGraphSegment::PostLnEncSpec>();
        sp->w_q = ql.weight; sp->b_q = ql.bias;
        sp->w_k = kl.weight; sp->b_k = kl.bias;
        sp->w_v = vl.weight; sp->b_v = vl.bias;
        sp->w_proj = proj.weight; sp->b_proj = proj.bias;
        sp->norm1_rms = ln1.norm_rms; sp->norm1_eps = ln1.eps;
        sp->norm1_w = ln1.norm_w; sp->norm1_b = ln1.norm_b;
        sp->fc1_w = fc1.weight; sp->fc1_b = fc1.bias;
        sp->mlp_act = act.elem_unary;
        sp->fc2_w = fc2.weight; sp->fc2_b = fc2.bias;
        sp->norm2_rms = ln2.norm_rms; sp->norm2_eps = ln2.eps;
        sp->norm2_w = ln2.norm_w; sp->norm2_b = ln2.norm_b;
        eb.post_ln_enc = std::move(sp);

        eb.owned_nodes = std::move(combined_owned);
        finalize_owned(eb);
        for (size_t sid : seg_ids) s1_merged[sid] = 1u;
        out.push_back(std::move(eb));
    }

    // Pass 3d3: Pure-Topological Chained AdaLN-Zero MLP ResBlock Stack (`FusedAdaLnMlpStack`):
    //   Each block:
    //     cond_in -> Linear2D(W_ada, [3*H, H]) -> 3 VIEW slices (shift, scale, gate)
    //     x_in -> Norm2D -> MUL(norm, ADD(scale, 1.0)) -> ADD(mul, shift)
    //          -> Linear2D(W_fc1) -> UNARY(SiLU/GeLU/ReLU) -> Linear2D(W_fc2) -> MUL(gate, fc2) -> ADD(x_in, mul) -> x_out
    //   Then greedily chains consecutive blocks sharing cond_in into ONE launch!
    {
        struct MatchedBlock {
            const ggml_tensor* x_in = nullptr;
            const ggml_tensor* x_out = nullptr;
            const ggml_tensor* cond_in = nullptr;
            uint32_t M = 0, H = 0, FFN = 0;
            SdGraphSegment::AdaLnMlpLayer layer;
            std::vector<size_t> s1_ids;
            std::vector<int> owned;
        };
        std::vector<MatchedBlock> blocks;

        auto is_const_one = [&](const ggml_tensor* t) -> bool {
            const ggml_tensor* leaf = peel_reshape_view(t);
            if (!leaf || leaf->op != GGML_OP_NONE || leaf->type != GGML_TYPE_F32 ||
                ggml_nelements(leaf) != 1 || !leaf->buffer || !is_static_weight_buf(leaf->buffer)) {
                return false;
            }
            float v = 0.0f;
            ggml_backend_tensor_get(leaf, &v, 0, sizeof(float));
            return std::fabs(v - 1.0f) < 1e-5f;
        };

        auto is_unclaimed_by_any = [&](const ggml_tensor* t, int& idx) -> bool {
            idx = node_index(t);
            return idx >= 0 && idx < n_nodes && !claimed[static_cast<size_t>(idx)];
        };

        for (size_t s_fc2 = 0; s_fc2 < stage1.size(); ++s_fc2) {
            if (s1_merged[s_fc2]) continue;
            const auto& fc2 = stage1[s_fc2];
            if (fc2.kind != SdGraphSegment::Kind::Linear2D || !is_bf16_linear_w(fc2.weight) ||
                !fc2.input || !fc2.output || use_count(fc2.output) != 1) continue;
            const uint32_t H = static_cast<uint32_t>(fc2.weight->ne[1]);
            const uint32_t FFN = static_cast<uint32_t>(fc2.weight->ne[0]);
            const uint32_t M = static_cast<uint32_t>(ggml_nrows(fc2.output));
            if (M == 0 || M > 16u || H == 0 || (H % 16u) != 0 || FFN == 0 || (FFN % 16u) != 0) continue;

            // fc2.input <- UNARY(act) <- fc1.output
            int act_i = -1;
            const ggml_tensor* act_n = fc2.input;
            if (!is_unclaimed_by_any(act_n, act_i) || act_n->op != GGML_OP_UNARY ||
                use_count(act_n) != 1 || !act_n->src[0]) continue;
            const auto uop = ggml_get_unary_op(act_n);
            UnaryActKind uk = UnaryActKind::Silu;
            if (uop == GGML_UNARY_OP_SILU) uk = UnaryActKind::Silu;
            else if (uop == GGML_UNARY_OP_GELU) uk = UnaryActKind::GeluTanh;
            else if (uop == GGML_UNARY_OP_GELU_ERF) uk = UnaryActKind::GeluErf;
            else if (uop == GGML_UNARY_OP_RELU) uk = UnaryActKind::Relu;
            else continue;

            auto it_fc1 = s1_by_out.find(act_n->src[0]);
            if (it_fc1 == s1_by_out.end() || s1_merged[it_fc1->second]) continue;
            const size_t s_fc1 = it_fc1->second;
            const auto& fc1 = stage1[s_fc1];
            if (fc1.kind != SdGraphSegment::Kind::Linear2D || !is_bf16_linear_w(fc1.weight) ||
                fc1.weight->ne[0] != static_cast<int64_t>(H) ||
                fc1.weight->ne[1] != static_cast<int64_t>(FFN) ||
                use_count(fc1.output) != 1 || !fc1.input) continue;

            // fc1.input <- ADD(MUL(ln.output, ADD(scale_v, 1.0)), shift_v)
            int sh_add_i = -1;
            const ggml_tensor* sh_add = fc1.input;
            if (!is_unclaimed_by_any(sh_add, sh_add_i) || sh_add->op != GGML_OP_ADD ||
                use_count(sh_add) != 1 || !sh_add->src[0] || !sh_add->src[1]) continue;

            const ggml_tensor* sc_mul = nullptr;
            const ggml_tensor* shift_v = nullptr;
            int sc_mul_i = -1;
            if (is_unclaimed_by_any(sh_add->src[0], sc_mul_i) && sh_add->src[0]->op == GGML_OP_MUL &&
                use_count(sh_add->src[0]) == 1) {
                sc_mul = sh_add->src[0]; shift_v = sh_add->src[1];
            } else if (is_unclaimed_by_any(sh_add->src[1], sc_mul_i) && sh_add->src[1]->op == GGML_OP_MUL &&
                       use_count(sh_add->src[1]) == 1) {
                sc_mul = sh_add->src[1]; shift_v = sh_add->src[0];
            } else continue;

            if (!sc_mul->src[0] || !sc_mul->src[1]) continue;
            auto it_ln0 = s1_by_out.find(sc_mul->src[0]);
            auto it_ln1 = s1_by_out.find(sc_mul->src[1]);
            size_t s_ln = stage1.size();
            const ggml_tensor* sc_p1 = nullptr;
            if (it_ln0 != s1_by_out.end() && !s1_merged[it_ln0->second] &&
                stage1[it_ln0->second].kind == SdGraphSegment::Kind::Norm2D) {
                s_ln = it_ln0->second; sc_p1 = sc_mul->src[1];
            } else if (it_ln1 != s1_by_out.end() && !s1_merged[it_ln1->second] &&
                       stage1[it_ln1->second].kind == SdGraphSegment::Kind::Norm2D) {
                s_ln = it_ln1->second; sc_p1 = sc_mul->src[0];
            } else continue;

            const auto& ln = stage1[s_ln];
            if (!ln.input || use_count(ln.output) != 1 ||
                !ggml_is_contiguous(ln.input) ||
                ln.input->ne[0] != static_cast<int64_t>(H) ||
                static_cast<uint32_t>(ggml_nrows(ln.input)) != M) continue;
            const ggml_tensor* x_in = ln.input;

            // sc_p1 <- ADD(scale_v, const_1.0)
            int sc_p1_i = -1;
            if (!is_unclaimed_by_any(sc_p1, sc_p1_i) || sc_p1->op != GGML_OP_ADD ||
                use_count(sc_p1) != 1 || !sc_p1->src[0] || !sc_p1->src[1]) continue;
            const ggml_tensor* scale_v = nullptr;
            if (is_const_one(sc_p1->src[1])) scale_v = sc_p1->src[0];
            else if (is_const_one(sc_p1->src[0])) scale_v = sc_p1->src[1];
            else continue;

            // Post-fc2: fc2.output -> MUL(gate_v, fc2.output) -> ADD(x_in, gmul) -> x_out
            auto cit_fc2 = consumers.find(fc2.output);
            if (cit_fc2 == consumers.end() || cit_fc2->second.size() != 1u) continue;
            const int gmul_i = cit_fc2->second[0];
            const ggml_tensor* gmul = ggml_graph_node(cgraph, gmul_i);
            if (claimed[static_cast<size_t>(gmul_i)] || gmul->op != GGML_OP_MUL ||
                use_count(gmul) != 1 || !gmul->src[0] || !gmul->src[1]) continue;
            const ggml_tensor* gate_v = (gmul->src[0] == fc2.output) ? gmul->src[1] : gmul->src[0];

            auto cit_gmul = consumers.find(gmul);
            if (cit_gmul == consumers.end() || cit_gmul->second.size() != 1u) continue;
            const int radd_i = cit_gmul->second[0];
            const ggml_tensor* radd = ggml_graph_node(cgraph, radd_i);
            if (claimed[static_cast<size_t>(radd_i)] || radd->op != GGML_OP_ADD ||
                !ggml_is_contiguous(radd) ||
                radd->ne[0] != x_in->ne[0] || radd->ne[1] != x_in->ne[1] ||
                radd->ne[2] != x_in->ne[2] || radd->ne[3] != x_in->ne[3] ||
                !((radd->src[0] == x_in && radd->src[1] == gmul) ||
                  (radd->src[1] == x_in && radd->src[0] == gmul))) continue;

            // Extract shift_v, scale_v, gate_v as 3 exclusive VIEW slices of one Linear2D(3*H, H).
            // Verify contiguous [3*H, ...] base layout, exact 3*H row stride across outer dims,
            // and chunk-aligned offsets so multi-row AdaLN/GatedResidual matches view semantics.
            auto extract_view_chunk = [&](const ggml_tensor* vt, const ggml_tensor*& out_base,
                                          uint32_t& out_idx, int& out_vi) -> bool {
                if (!is_unclaimed_by_any(vt, out_vi) || vt->op != GGML_OP_VIEW ||
                    use_count(vt) != 1 || !vt->src[0] || vt->type != GGML_TYPE_F32 ||
                    vt->ne[0] != static_cast<int64_t>(H) ||
                    static_cast<uint32_t>(ggml_nrows(vt)) != M ||
                    vt->nb[0] != sizeof(float)) return false;
                const ggml_tensor* base = vt->src[0];
                if (base->type != GGML_TYPE_F32 || !ggml_is_contiguous(base) ||
                    base->ne[0] != static_cast<int64_t>(3u * H) ||
                    static_cast<uint32_t>(ggml_nrows(base)) != M ||
                    vt->ne[1] != base->ne[1] || vt->ne[2] != base->ne[2] || vt->ne[3] != base->ne[3] ||
                    base->ne[1] != x_in->ne[1] || base->ne[2] != x_in->ne[2] || base->ne[3] != x_in->ne[3]) {
                    return false;
                }
                const ggml_tensor* expected_root = base->view_src ? base->view_src : base;
                const size_t base_off = base->view_src ? base->view_offs : 0u;
                if (vt->view_src != expected_root || vt->view_offs < base_off) return false;
                const size_t row_bytes = static_cast<size_t>(3u * H) * sizeof(float);
                if (vt->ne[1] > 1 && vt->nb[1] != row_bytes) return false;
                if (vt->ne[2] > 1 && vt->nb[2] != static_cast<size_t>(vt->ne[1]) * row_bytes) return false;
                if (vt->ne[3] > 1 &&
                    vt->nb[3] != static_cast<size_t>(vt->ne[2]) * static_cast<size_t>(vt->ne[1]) * row_bytes) {
                    return false;
                }
                const size_t rel = vt->view_offs - base_off;
                const size_t chunk_bytes = static_cast<size_t>(H) * sizeof(float);
                if ((rel % chunk_bytes) != 0) return false;
                const uint32_t ci = static_cast<uint32_t>(rel / chunk_bytes);
                if (ci >= 3u) return false;
                out_base = base;
                out_idx = ci;
                return true;
            };
            const ggml_tensor *b0 = nullptr, *b1 = nullptr, *b2 = nullptr;
            uint32_t sh_idx = 0, sc_idx = 0, gt_idx = 0;
            int vi_sh = -1, vi_sc = -1, vi_gt = -1;
            if (!extract_view_chunk(shift_v, b0, sh_idx, vi_sh) ||
                !extract_view_chunk(scale_v, b1, sc_idx, vi_sc) ||
                !extract_view_chunk(gate_v,  b2, gt_idx, vi_gt) ||
                b0 != b1 || b0 != b2) continue;

            auto it_ada = s1_by_out.find(b0);
            if (it_ada == s1_by_out.end() || s1_merged[it_ada->second]) continue;
            const size_t s_ada = it_ada->second;
            const auto& ada = stage1[s_ada];
            if (ada.kind != SdGraphSegment::Kind::Linear2D || !is_bf16_linear_w(ada.weight) ||
                ada.weight->ne[0] != static_cast<int64_t>(H) ||
                ada.weight->ne[1] != static_cast<int64_t>(3u * H) ||
                use_count(ada.output) != 3 || !ada.input ||
                !ggml_is_contiguous(ada.input) ||
                ada.input->ne[0] != static_cast<int64_t>(H) ||
                static_cast<uint32_t>(ggml_nrows(ada.input)) != M) continue;

            std::vector<int> owned = {act_i, sh_add_i, sc_mul_i, sc_p1_i, gmul_i, radd_i, vi_sh, vi_sc, vi_gt};
            const size_t sids[] = {s_ada, s_ln, s_fc1, s_fc2};
            for (size_t sid : sids) append_owned_sorted(owned, stage1[sid].owned_nodes);
            std::sort(owned.begin(), owned.end());
            owned.erase(std::unique(owned.begin(), owned.end()), owned.end());
            if (!is_merge_safe(owned, radd)) continue;

            MatchedBlock mb;
            mb.x_in = x_in;
            mb.x_out = radd;
            mb.cond_in = ada.input;
            mb.M = M; mb.H = H; mb.FFN = FFN;
            mb.layer.ada_w = ada.weight; mb.layer.ada_b = ada.bias;
            mb.layer.shift_idx = sh_idx; mb.layer.scale_idx = sc_idx; mb.layer.gate_idx = gt_idx;
            mb.layer.norm_rms = ln.norm_rms; mb.layer.norm_eps = ln.eps;
            mb.layer.norm_w = ln.norm_w; mb.layer.norm_b = ln.norm_b;
            mb.layer.fc1_w = fc1.weight; mb.layer.fc1_b = fc1.bias;
            mb.layer.mlp_act = uk;
            mb.layer.fc2_w = fc2.weight; mb.layer.fc2_b = fc2.bias;
            mb.s1_ids.assign(sids, sids + 4);
            mb.owned = std::move(owned);
            blocks.push_back(std::move(mb));
        }

        // Chain consecutive MatchedBlocks (b[k].x_out == b[k+1].x_in && same cond_in, M, H) into 1 launch!
        std::vector<uint8_t> blk_used(blocks.size(), 0u);
        std::unordered_map<const ggml_tensor*, size_t> blk_by_in;
        for (size_t i = 0; i < blocks.size(); ++i) blk_by_in[blocks[i].x_in] = i;

        for (size_t i = 0; i < blocks.size(); ++i) {
            if (blk_used[i]) continue;
            // Only start a chain at a head block (whose x_in is not another unused block's x_out with same cond)
            bool has_pred = false;
            for (size_t j = 0; j < blocks.size(); ++j) {
                if (!blk_used[j] && blocks[j].x_out == blocks[i].x_in &&
                    blocks[j].cond_in == blocks[i].cond_in &&
                    blocks[j].M == blocks[i].M && blocks[j].H == blocks[i].H &&
                    use_count(blocks[j].x_out) == 2) {
                    has_pred = true;
                    break;
                }
            }
            if (has_pred) continue;

            std::vector<size_t> chain{i};
            blk_used[i] = 1u;
            while (chain.size() < 16u) {
                const auto& last = blocks[chain.back()];
                // Intermediate x_out must ONLY be consumed by next block (norm + residual add = 2 uses!)
                if (use_count(last.x_out) != 2) break;
                auto it_nxt = blk_by_in.find(last.x_out);
                if (it_nxt == blk_by_in.end() || blk_used[it_nxt->second]) break;
                const auto& nxt = blocks[it_nxt->second];
                if (nxt.cond_in != last.cond_in || nxt.M != last.M || nxt.H != last.H) break;
                chain.push_back(it_nxt->second);
                blk_used[it_nxt->second] = 1u;
            }

            std::vector<int> combined_owned;
            bool conflict = false;
            for (size_t bi : chain) {
                for (size_t sid : blocks[bi].s1_ids) {
                    if (s1_merged[sid]) { conflict = true; break; }
                }
                if (conflict) break;
                append_owned_sorted(combined_owned, blocks[bi].owned);
            }
            if (conflict) continue;
            std::sort(combined_owned.begin(), combined_owned.end());
            combined_owned.erase(std::unique(combined_owned.begin(), combined_owned.end()), combined_owned.end());
            const ggml_tensor* final_out = blocks[chain.back()].x_out;
            if (!is_merge_safe(combined_owned, final_out)) continue;

            SdGraphSegment st_seg;
            st_seg.kind = SdGraphSegment::Kind::FusedAdaLnMlpStack;
            st_seg.input = blocks[chain.front()].x_in;
            st_seg.output = final_out;
            auto spec = std::make_shared<SdGraphSegment::AdaLnMlpStackSpec>();
            spec->cond_in = blocks[chain.front()].cond_in;
            spec->layers.reserve(chain.size());
            for (size_t bi : chain) {
                spec->layers.push_back(blocks[bi].layer);
                for (size_t sid : blocks[bi].s1_ids) s1_merged[sid] = 1u;
            }
            st_seg.adaln_mlp_stack = std::move(spec);
            st_seg.owned_nodes = std::move(combined_owned);
            finalize_owned(st_seg);
            out.push_back(std::move(st_seg));
        }
    }

    // Pass 3e: Pure-Topological FusedNormMlpRes:
    //   FusedNormLinear(W1, +b1) -> Elementwise2D(Unary: GeluTanh/GeluErf/Silu/Relu) -> FusedLinearResidual(W2, +b2, res=in)
    //   Collapses 3 segments (5 ops) into ONE launch with fused in-LMEM MatMulPostAct!
    for (size_t s_fc2 = 0; s_fc2 < stage1.size(); ++s_fc2) {
        if (s1_merged[s_fc2]) continue;
        const auto& fc2 = stage1[s_fc2];
        if (fc2.kind != SdGraphSegment::Kind::FusedLinearResidual || !is_bf16_linear_w(fc2.weight)) continue;
        auto it_act = s1_by_out.find(fc2.input);
        if (it_act == s1_by_out.end() || s1_merged[it_act->second]) continue;
        const size_t s_act = it_act->second;
        const auto& act = stage1[s_act];
        if (act.kind != SdGraphSegment::Kind::Elementwise2D ||
            act.elem_kind != SdGraphSegment::ElemKind::Unary ||
            (act.elem_unary != UnaryActKind::GeluTanh && act.elem_unary != UnaryActKind::GeluErf &&
             act.elem_unary != UnaryActKind::Silu && act.elem_unary != UnaryActKind::Relu) ||
            use_count(act.output) != 1) continue;
        auto it_fc1 = s1_by_out.find(act.input);
        if (it_fc1 == s1_by_out.end() || s1_merged[it_fc1->second]) continue;
        const size_t s_fc1 = it_fc1->second;
        const auto& fc1 = stage1[s_fc1];
        if (fc1.kind != SdGraphSegment::Kind::FusedNormLinear || !is_bf16_linear_w(fc1.weight) ||
            fc1.input != fc2.lin_residual || use_count(fc1.output) != 1) continue;
        const uint32_t H = static_cast<uint32_t>(fc1.input->ne[0]);
        const uint32_t FFN = static_cast<uint32_t>(fc1.weight->ne[1]);
        if (H == 0 || (H % 16u) != 0 || FFN == 0 || (FFN % 16u) != 0 ||
            fc1.weight->ne[0] != static_cast<int64_t>(H) ||
            fc2.weight->ne[0] != static_cast<int64_t>(FFN) ||
            fc2.weight->ne[1] != static_cast<int64_t>(H)) continue;

        std::vector<int> combined_owned;
        append_owned_sorted(combined_owned, fc1.owned_nodes);
        append_owned_sorted(combined_owned, act.owned_nodes);
        append_owned_sorted(combined_owned, fc2.owned_nodes);
        if (!is_merge_safe(combined_owned, fc2.output)) continue;

        SdGraphSegment nm;
        nm.kind = SdGraphSegment::Kind::FusedNormMlpRes;
        nm.input = fc1.input;
        nm.output = fc2.output;
        nm.norm_rms = fc1.norm_rms;
        nm.eps = fc1.eps;
        nm.norm_w = fc1.norm_w;
        nm.norm_b = fc1.norm_b;
        nm.weight = fc1.weight;
        nm.bias = fc1.bias;
        nm.elem_unary = act.elem_unary;
        nm.weight2 = fc2.weight;
        nm.bias2 = fc2.bias;
        nm.owned_nodes = std::move(combined_owned);
        finalize_owned(nm);
        s1_merged[s_fc1] = s1_merged[s_act] = s1_merged[s_fc2] = 1u;
        out.push_back(std::move(nm));
    }

    for (size_t s = 0; s < stage1.size(); ++s) {
        if (!s1_merged[s]) out.push_back(std::move(stage1[s]));
    }

    // Attach dead shared REPEAT_4D(RESHAPE_3D(mask_1d)) nodes to the first surviving segment in `out`
    // that references them, ONLY when 100% of their consumers remain owned in `out`.
    if (!masked_mod_repeats.empty() && !out.empty()) {
        std::vector<uint8_t> final_owned(static_cast<size_t>(n_nodes), 0u);
        for (const auto& s : out) {
            for (int oi : s.owned_nodes) {
                if (oi >= 0 && oi < n_nodes) final_owned[static_cast<size_t>(oi)] = 1u;
            }
        }
        std::unordered_set<int> attached_reps;
        for (const auto& pr : masked_mod_repeats) {
            const int rep_i = pr.first;
            const int rsh_i = pr.second;
            if (rep_i < 0 || rep_i >= n_nodes || !attached_reps.insert(rep_i).second) continue;
            if (final_owned[static_cast<size_t>(rep_i)]) continue;
            const ggml_tensor* rn = ggml_graph_node(cgraph, rep_i);
            if (!rn || (rn->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
            auto cit = consumers.find(rn);
            if (cit == consumers.end() || cit->second.empty()) continue;
            // `rn` is dead ONLY if 100% of its consumers are absorbed inside surviving
            // dual-mask segments that bypass `rn` (reading `mask_1d` directly). Any consumer
            // owned by an ordinary Elementwise2D/etc. segment still reads `rn`!
            std::vector<uint8_t> absorbed_by_rn(static_cast<size_t>(n_nodes), 0u);
            for (const auto& s : out) {
                if (s.adaln_mask_rep == rn || s.gres_mask_rep == rn) {
                    for (int oi : s.owned_nodes) {
                        if (oi >= 0 && oi < n_nodes) absorbed_by_rn[static_cast<size_t>(oi)] = 1u;
                    }
                }
            }
            bool all_absorbed = true;
            for (int cj : cit->second) {
                if (cj < 0 || cj >= n_nodes || !absorbed_by_rn[static_cast<size_t>(cj)]) {
                    all_absorbed = false;
                    break;
                }
            }
            if (!all_absorbed) continue;
            // Find the earliest surviving segment in `out` whose mask_rep matches `rn`.
            size_t best_s = out.size();
            int best_last = INT32_MAX;
            for (size_t s = 0; s < out.size(); ++s) {
                if ((out[s].adaln_mask_rep == rn || out[s].gres_mask_rep == rn) &&
                    out[s].last_node_idx > rep_i && out[s].last_node_idx < best_last) {
                    best_last = out[s].last_node_idx;
                    best_s = s;
                }
            }
            if (best_s < out.size()) {
                out[best_s].owned_nodes.push_back(rep_i);
                final_owned[static_cast<size_t>(rep_i)] = 1u;
                if (rsh_i >= 0 && rsh_i < n_nodes && !final_owned[static_cast<size_t>(rsh_i)]) {
                    const ggml_tensor* rsh_n = ggml_graph_node(cgraph, rsh_i);
                    if (rsh_n && !(rsh_n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        out[best_s].owned_nodes.push_back(rsh_i);
                        final_owned[static_cast<size_t>(rsh_i)] = 1u;
                    }
                }
                finalize_owned(out[best_s]);
            }
        }
    }

    return !out.empty();
}

} // namespace cv84x6::backend::sd_exec
