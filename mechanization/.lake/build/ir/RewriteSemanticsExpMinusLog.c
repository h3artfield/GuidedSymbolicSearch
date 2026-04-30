// Lean compiler output
// Module: RewriteSemanticsExpMinusLog
// Imports: public import Init public meta import Init public import Std
#include <lean/lean.h>
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-label"
#elif defined(__GNUC__) && !defined(__CLANG__)
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-label"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#ifdef __cplusplus
extern "C" {
#endif
lean_object* lean_int_add(lean_object*, lean_object*);
lean_object* lean_nat_to_int(lean_object*);
lean_object* lean_int_sub(lean_object*, lean_object*);
lean_object* l_Nat_reprFast(lean_object*);
lean_object* l_Repr_addAppParen(lean_object*, lean_object*);
uint8_t lean_nat_dec_le(lean_object*, lean_object*);
uint8_t lean_nat_dec_eq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorIdx(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorIdx___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_var_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_var_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_exp_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_exp_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_log_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_log_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_sub_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_sub_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_div_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_div_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_p_elim___redArg(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_p_elim(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr_decEq(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr_decEq___boxed(lean_object*, lean_object*);
LEAN_EXPORT uint8_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr___boxed(lean_object*, lean_object*);
static const lean_string_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "BroadLaw.RewriteSemantics.Expr.var"};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__0 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__0_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__0_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__1 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__1_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__1_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__2 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__2_value;
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3;
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4;
static const lean_string_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "BroadLaw.RewriteSemantics.Expr.exp"};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__5 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__5_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__5_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__6 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__6_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__6_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__7 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__7_value;
static const lean_string_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__8_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "BroadLaw.RewriteSemantics.Expr.log"};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__8 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__8_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__9_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__8_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__9 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__9_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__10_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__9_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__10 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__10_value;
static const lean_string_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__11_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "BroadLaw.RewriteSemantics.Expr.sub"};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__11 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__11_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__12_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__11_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__12 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__12_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__13_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__12_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__13 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__13_value;
static const lean_string_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__14_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 35, .m_capacity = 35, .m_length = 34, .m_data = "BroadLaw.RewriteSemantics.Expr.div"};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__14 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__14_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__15_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__14_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__15 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__15_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__16_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__15_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__16 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__16_value;
static const lean_string_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__17_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 33, .m_capacity = 33, .m_length = 32, .m_data = "BroadLaw.RewriteSemantics.Expr.p"};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__17 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__17_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__18_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 3}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__17_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__18 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__18_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__19_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__18_value),((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__19 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__19_value;
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___boxed(lean_object*, lean_object*);
static const lean_closure_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_closure_object) + sizeof(void*)*0, .m_other = 0, .m_tag = 245}, .m_fun = (void*)lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___boxed, .m_arity = 2, .m_num_fixed = 0, .m_objs = {} };
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr___closed__0 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr___closed__0_value;
LEAN_EXPORT const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr___closed__0_value;
LEAN_EXPORT uint8_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_isPRoot(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_isPRoot___boxed(lean_object*);
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___closed__0;
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_addPair(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_addPair___boxed(lean_object*, lean_object*);
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned___closed__0_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned___closed__0;
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(uint8_t, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_posLogCount(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_posLogCount___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_negLogCount(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_negLogCount___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_totalLogCount(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_totalLogCount___boxed(lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaHeadCountP(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaHeadCountP___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaPosLogCount(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaPosLogCount___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaNegLogCount(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaNegLogCount___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaTotalLogCount(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaTotalLogCount___boxed(lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_isPRoot_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_isPRoot_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_instReprExpr_repr_match__1_splitter___redArg(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_instReprExpr_repr_match__1_splitter(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter___redArg(uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter___redArg___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter(lean_object*, uint8_t, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter___boxed(lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*, lean_object*);
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(10) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__0 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__0_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(0) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__1 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__1_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(1) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__2 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__2_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__3_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 2}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__2_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__3 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__3_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__4_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__1_value),((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__3_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__4 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__4_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__5_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 0}, .m_objs = {((lean_object*)(((size_t)(2) << 1) | 1))}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__5 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__5_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__6_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__4_value),((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__5_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__6 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__6_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__7_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__0_value),((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__6_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__7 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__7_value;
LEAN_EXPORT const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__7_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 4}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__1_value),((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__5_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__0 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__0_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 3}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__0_value),((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__3_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__1 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__1_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__2_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*2 + 0, .m_other = 2, .m_tag = 5}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpSrc___closed__0_value),((lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__1_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__2 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__2_value;
LEAN_EXPORT const lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_fpDst___closed__2_value;
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorIdx(lean_object* v_x_1_){
_start:
{
switch(lean_obj_tag(v_x_1_))
{
case 0:
{
lean_object* v___x_2_; 
v___x_2_ = lean_unsigned_to_nat(0u);
return v___x_2_;
}
case 1:
{
lean_object* v___x_3_; 
v___x_3_ = lean_unsigned_to_nat(1u);
return v___x_3_;
}
case 2:
{
lean_object* v___x_4_; 
v___x_4_ = lean_unsigned_to_nat(2u);
return v___x_4_;
}
case 3:
{
lean_object* v___x_5_; 
v___x_5_ = lean_unsigned_to_nat(3u);
return v___x_5_;
}
case 4:
{
lean_object* v___x_6_; 
v___x_6_ = lean_unsigned_to_nat(4u);
return v___x_6_;
}
default: 
{
lean_object* v___x_7_; 
v___x_7_ = lean_unsigned_to_nat(5u);
return v___x_7_;
}
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorIdx___boxed(lean_object* v_x_8_){
_start:
{
lean_object* v_res_9_; 
v_res_9_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorIdx(v_x_8_);
lean_dec_ref(v_x_8_);
return v_res_9_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(lean_object* v_t_10_, lean_object* v_k_11_){
_start:
{
switch(lean_obj_tag(v_t_10_))
{
case 0:
{
lean_object* v_a_12_; lean_object* v___x_13_; 
v_a_12_ = lean_ctor_get(v_t_10_, 0);
lean_inc(v_a_12_);
lean_dec_ref(v_t_10_);
v___x_13_ = lean_apply_1(v_k_11_, v_a_12_);
return v___x_13_;
}
case 1:
{
lean_object* v_a_14_; lean_object* v___x_15_; 
v_a_14_ = lean_ctor_get(v_t_10_, 0);
lean_inc_ref(v_a_14_);
lean_dec_ref(v_t_10_);
v___x_15_ = lean_apply_1(v_k_11_, v_a_14_);
return v___x_15_;
}
case 2:
{
lean_object* v_a_16_; lean_object* v___x_17_; 
v_a_16_ = lean_ctor_get(v_t_10_, 0);
lean_inc_ref(v_a_16_);
lean_dec_ref(v_t_10_);
v___x_17_ = lean_apply_1(v_k_11_, v_a_16_);
return v___x_17_;
}
default: 
{
lean_object* v_a_18_; lean_object* v_a_19_; lean_object* v___x_20_; 
v_a_18_ = lean_ctor_get(v_t_10_, 0);
lean_inc_ref(v_a_18_);
v_a_19_ = lean_ctor_get(v_t_10_, 1);
lean_inc_ref(v_a_19_);
lean_dec_ref(v_t_10_);
v___x_20_ = lean_apply_2(v_k_11_, v_a_18_, v_a_19_);
return v___x_20_;
}
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim(lean_object* v_motive_21_, lean_object* v_ctorIdx_22_, lean_object* v_t_23_, lean_object* v_h_24_, lean_object* v_k_25_){
_start:
{
lean_object* v___x_26_; 
v___x_26_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_23_, v_k_25_);
return v___x_26_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___boxed(lean_object* v_motive_27_, lean_object* v_ctorIdx_28_, lean_object* v_t_29_, lean_object* v_h_30_, lean_object* v_k_31_){
_start:
{
lean_object* v_res_32_; 
v_res_32_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim(v_motive_27_, v_ctorIdx_28_, v_t_29_, v_h_30_, v_k_31_);
lean_dec(v_ctorIdx_28_);
return v_res_32_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_var_elim___redArg(lean_object* v_t_33_, lean_object* v_var_34_){
_start:
{
lean_object* v___x_35_; 
v___x_35_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_33_, v_var_34_);
return v___x_35_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_var_elim(lean_object* v_motive_36_, lean_object* v_t_37_, lean_object* v_h_38_, lean_object* v_var_39_){
_start:
{
lean_object* v___x_40_; 
v___x_40_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_37_, v_var_39_);
return v___x_40_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_exp_elim___redArg(lean_object* v_t_41_, lean_object* v_exp_42_){
_start:
{
lean_object* v___x_43_; 
v___x_43_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_41_, v_exp_42_);
return v___x_43_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_exp_elim(lean_object* v_motive_44_, lean_object* v_t_45_, lean_object* v_h_46_, lean_object* v_exp_47_){
_start:
{
lean_object* v___x_48_; 
v___x_48_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_45_, v_exp_47_);
return v___x_48_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_log_elim___redArg(lean_object* v_t_49_, lean_object* v_log_50_){
_start:
{
lean_object* v___x_51_; 
v___x_51_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_49_, v_log_50_);
return v___x_51_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_log_elim(lean_object* v_motive_52_, lean_object* v_t_53_, lean_object* v_h_54_, lean_object* v_log_55_){
_start:
{
lean_object* v___x_56_; 
v___x_56_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_53_, v_log_55_);
return v___x_56_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_sub_elim___redArg(lean_object* v_t_57_, lean_object* v_sub_58_){
_start:
{
lean_object* v___x_59_; 
v___x_59_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_57_, v_sub_58_);
return v___x_59_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_sub_elim(lean_object* v_motive_60_, lean_object* v_t_61_, lean_object* v_h_62_, lean_object* v_sub_63_){
_start:
{
lean_object* v___x_64_; 
v___x_64_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_61_, v_sub_63_);
return v___x_64_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_div_elim___redArg(lean_object* v_t_65_, lean_object* v_div_66_){
_start:
{
lean_object* v___x_67_; 
v___x_67_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_65_, v_div_66_);
return v___x_67_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_div_elim(lean_object* v_motive_68_, lean_object* v_t_69_, lean_object* v_h_70_, lean_object* v_div_71_){
_start:
{
lean_object* v___x_72_; 
v___x_72_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_69_, v_div_71_);
return v___x_72_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_p_elim___redArg(lean_object* v_t_73_, lean_object* v_p_74_){
_start:
{
lean_object* v___x_75_; 
v___x_75_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_73_, v_p_74_);
return v___x_75_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_p_elim(lean_object* v_motive_76_, lean_object* v_t_77_, lean_object* v_h_78_, lean_object* v_p_79_){
_start:
{
lean_object* v___x_80_; 
v___x_80_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_Expr_ctorElim___redArg(v_t_77_, v_p_79_);
return v___x_80_;
}
}
LEAN_EXPORT uint8_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr_decEq(lean_object* v_x_81_, lean_object* v_x_82_){
_start:
{
switch(lean_obj_tag(v_x_81_))
{
case 0:
{
if (lean_obj_tag(v_x_82_) == 0)
{
lean_object* v_a_83_; lean_object* v_a_84_; uint8_t v___x_85_; 
v_a_83_ = lean_ctor_get(v_x_81_, 0);
v_a_84_ = lean_ctor_get(v_x_82_, 0);
v___x_85_ = lean_nat_dec_eq(v_a_83_, v_a_84_);
return v___x_85_;
}
else
{
uint8_t v___x_86_; 
v___x_86_ = 0;
return v___x_86_;
}
}
case 1:
{
if (lean_obj_tag(v_x_82_) == 1)
{
lean_object* v_a_87_; lean_object* v_a_88_; 
v_a_87_ = lean_ctor_get(v_x_81_, 0);
v_a_88_ = lean_ctor_get(v_x_82_, 0);
v_x_81_ = v_a_87_;
v_x_82_ = v_a_88_;
goto _start;
}
else
{
uint8_t v___x_90_; 
v___x_90_ = 0;
return v___x_90_;
}
}
case 2:
{
if (lean_obj_tag(v_x_82_) == 2)
{
lean_object* v_a_91_; lean_object* v_a_92_; 
v_a_91_ = lean_ctor_get(v_x_81_, 0);
v_a_92_ = lean_ctor_get(v_x_82_, 0);
v_x_81_ = v_a_91_;
v_x_82_ = v_a_92_;
goto _start;
}
else
{
uint8_t v___x_94_; 
v___x_94_ = 0;
return v___x_94_;
}
}
case 3:
{
if (lean_obj_tag(v_x_82_) == 3)
{
lean_object* v_a_95_; lean_object* v_a_96_; lean_object* v_a_97_; lean_object* v_a_98_; uint8_t v_inst_99_; 
v_a_95_ = lean_ctor_get(v_x_81_, 0);
v_a_96_ = lean_ctor_get(v_x_81_, 1);
v_a_97_ = lean_ctor_get(v_x_82_, 0);
v_a_98_ = lean_ctor_get(v_x_82_, 1);
v_inst_99_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr_decEq(v_a_95_, v_a_97_);
if (v_inst_99_ == 0)
{
return v_inst_99_;
}
else
{
v_x_81_ = v_a_96_;
v_x_82_ = v_a_98_;
goto _start;
}
}
else
{
uint8_t v___x_101_; 
v___x_101_ = 0;
return v___x_101_;
}
}
case 4:
{
if (lean_obj_tag(v_x_82_) == 4)
{
lean_object* v_a_102_; lean_object* v_a_103_; lean_object* v_a_104_; lean_object* v_a_105_; uint8_t v_inst_106_; 
v_a_102_ = lean_ctor_get(v_x_81_, 0);
v_a_103_ = lean_ctor_get(v_x_81_, 1);
v_a_104_ = lean_ctor_get(v_x_82_, 0);
v_a_105_ = lean_ctor_get(v_x_82_, 1);
v_inst_106_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr_decEq(v_a_102_, v_a_104_);
if (v_inst_106_ == 0)
{
return v_inst_106_;
}
else
{
v_x_81_ = v_a_103_;
v_x_82_ = v_a_105_;
goto _start;
}
}
else
{
uint8_t v___x_108_; 
v___x_108_ = 0;
return v___x_108_;
}
}
default: 
{
if (lean_obj_tag(v_x_82_) == 5)
{
lean_object* v_a_109_; lean_object* v_a_110_; lean_object* v_a_111_; lean_object* v_a_112_; uint8_t v_inst_113_; 
v_a_109_ = lean_ctor_get(v_x_81_, 0);
v_a_110_ = lean_ctor_get(v_x_81_, 1);
v_a_111_ = lean_ctor_get(v_x_82_, 0);
v_a_112_ = lean_ctor_get(v_x_82_, 1);
v_inst_113_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr_decEq(v_a_109_, v_a_111_);
if (v_inst_113_ == 0)
{
return v_inst_113_;
}
else
{
v_x_81_ = v_a_110_;
v_x_82_ = v_a_112_;
goto _start;
}
}
else
{
uint8_t v___x_115_; 
v___x_115_ = 0;
return v___x_115_;
}
}
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr_decEq___boxed(lean_object* v_x_116_, lean_object* v_x_117_){
_start:
{
uint8_t v_res_118_; lean_object* v_r_119_; 
v_res_118_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr_decEq(v_x_116_, v_x_117_);
lean_dec_ref(v_x_117_);
lean_dec_ref(v_x_116_);
v_r_119_ = lean_box(v_res_118_);
return v_r_119_;
}
}
LEAN_EXPORT uint8_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr(lean_object* v_x_120_, lean_object* v_x_121_){
_start:
{
uint8_t v___x_122_; 
v___x_122_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr_decEq(v_x_120_, v_x_121_);
return v___x_122_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr___boxed(lean_object* v_x_123_, lean_object* v_x_124_){
_start:
{
uint8_t v_res_125_; lean_object* v_r_126_; 
v_res_125_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instDecidableEqExpr(v_x_123_, v_x_124_);
lean_dec_ref(v_x_124_);
lean_dec_ref(v_x_123_);
v_r_126_ = lean_box(v_res_125_);
return v_r_126_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3(void){
_start:
{
lean_object* v___x_133_; lean_object* v___x_134_; 
v___x_133_ = lean_unsigned_to_nat(2u);
v___x_134_ = lean_nat_to_int(v___x_133_);
return v___x_134_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4(void){
_start:
{
lean_object* v___x_135_; lean_object* v___x_136_; 
v___x_135_ = lean_unsigned_to_nat(1u);
v___x_136_ = lean_nat_to_int(v___x_135_);
return v___x_136_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(lean_object* v_x_167_, lean_object* v_prec_168_){
_start:
{
switch(lean_obj_tag(v_x_167_))
{
case 0:
{
lean_object* v_a_169_; lean_object* v___x_171_; uint8_t v_isShared_172_; uint8_t v_isSharedCheck_189_; 
v_a_169_ = lean_ctor_get(v_x_167_, 0);
v_isSharedCheck_189_ = !lean_is_exclusive(v_x_167_);
if (v_isSharedCheck_189_ == 0)
{
v___x_171_ = v_x_167_;
v_isShared_172_ = v_isSharedCheck_189_;
goto v_resetjp_170_;
}
else
{
lean_inc(v_a_169_);
lean_dec(v_x_167_);
v___x_171_ = lean_box(0);
v_isShared_172_ = v_isSharedCheck_189_;
goto v_resetjp_170_;
}
v_resetjp_170_:
{
lean_object* v___y_174_; lean_object* v___x_185_; uint8_t v___x_186_; 
v___x_185_ = lean_unsigned_to_nat(1024u);
v___x_186_ = lean_nat_dec_le(v___x_185_, v_prec_168_);
if (v___x_186_ == 0)
{
lean_object* v___x_187_; 
v___x_187_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3);
v___y_174_ = v___x_187_;
goto v___jp_173_;
}
else
{
lean_object* v___x_188_; 
v___x_188_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4);
v___y_174_ = v___x_188_;
goto v___jp_173_;
}
v___jp_173_:
{
lean_object* v___x_175_; lean_object* v___x_176_; lean_object* v___x_178_; 
v___x_175_ = ((lean_object*)(lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__2));
v___x_176_ = l_Nat_reprFast(v_a_169_);
if (v_isShared_172_ == 0)
{
lean_ctor_set_tag(v___x_171_, 3);
lean_ctor_set(v___x_171_, 0, v___x_176_);
v___x_178_ = v___x_171_;
goto v_reusejp_177_;
}
else
{
lean_object* v_reuseFailAlloc_184_; 
v_reuseFailAlloc_184_ = lean_alloc_ctor(3, 1, 0);
lean_ctor_set(v_reuseFailAlloc_184_, 0, v___x_176_);
v___x_178_ = v_reuseFailAlloc_184_;
goto v_reusejp_177_;
}
v_reusejp_177_:
{
lean_object* v___x_179_; lean_object* v___x_180_; uint8_t v___x_181_; lean_object* v___x_182_; lean_object* v___x_183_; 
v___x_179_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_179_, 0, v___x_175_);
lean_ctor_set(v___x_179_, 1, v___x_178_);
lean_inc(v___y_174_);
v___x_180_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_180_, 0, v___y_174_);
lean_ctor_set(v___x_180_, 1, v___x_179_);
v___x_181_ = 0;
v___x_182_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_182_, 0, v___x_180_);
lean_ctor_set_uint8(v___x_182_, sizeof(void*)*1, v___x_181_);
v___x_183_ = l_Repr_addAppParen(v___x_182_, v_prec_168_);
return v___x_183_;
}
}
}
}
case 1:
{
lean_object* v_a_190_; lean_object* v___x_191_; lean_object* v___y_193_; uint8_t v___x_201_; 
v_a_190_ = lean_ctor_get(v_x_167_, 0);
lean_inc_ref(v_a_190_);
lean_dec_ref(v_x_167_);
v___x_191_ = lean_unsigned_to_nat(1024u);
v___x_201_ = lean_nat_dec_le(v___x_191_, v_prec_168_);
if (v___x_201_ == 0)
{
lean_object* v___x_202_; 
v___x_202_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3);
v___y_193_ = v___x_202_;
goto v___jp_192_;
}
else
{
lean_object* v___x_203_; 
v___x_203_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4);
v___y_193_ = v___x_203_;
goto v___jp_192_;
}
v___jp_192_:
{
lean_object* v___x_194_; lean_object* v___x_195_; lean_object* v___x_196_; lean_object* v___x_197_; uint8_t v___x_198_; lean_object* v___x_199_; lean_object* v___x_200_; 
v___x_194_ = ((lean_object*)(lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__7));
v___x_195_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(v_a_190_, v___x_191_);
v___x_196_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_196_, 0, v___x_194_);
lean_ctor_set(v___x_196_, 1, v___x_195_);
lean_inc(v___y_193_);
v___x_197_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_197_, 0, v___y_193_);
lean_ctor_set(v___x_197_, 1, v___x_196_);
v___x_198_ = 0;
v___x_199_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_199_, 0, v___x_197_);
lean_ctor_set_uint8(v___x_199_, sizeof(void*)*1, v___x_198_);
v___x_200_ = l_Repr_addAppParen(v___x_199_, v_prec_168_);
return v___x_200_;
}
}
case 2:
{
lean_object* v_a_204_; lean_object* v___x_205_; lean_object* v___y_207_; uint8_t v___x_215_; 
v_a_204_ = lean_ctor_get(v_x_167_, 0);
lean_inc_ref(v_a_204_);
lean_dec_ref(v_x_167_);
v___x_205_ = lean_unsigned_to_nat(1024u);
v___x_215_ = lean_nat_dec_le(v___x_205_, v_prec_168_);
if (v___x_215_ == 0)
{
lean_object* v___x_216_; 
v___x_216_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3);
v___y_207_ = v___x_216_;
goto v___jp_206_;
}
else
{
lean_object* v___x_217_; 
v___x_217_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4);
v___y_207_ = v___x_217_;
goto v___jp_206_;
}
v___jp_206_:
{
lean_object* v___x_208_; lean_object* v___x_209_; lean_object* v___x_210_; lean_object* v___x_211_; uint8_t v___x_212_; lean_object* v___x_213_; lean_object* v___x_214_; 
v___x_208_ = ((lean_object*)(lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__10));
v___x_209_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(v_a_204_, v___x_205_);
v___x_210_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_210_, 0, v___x_208_);
lean_ctor_set(v___x_210_, 1, v___x_209_);
lean_inc(v___y_207_);
v___x_211_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_211_, 0, v___y_207_);
lean_ctor_set(v___x_211_, 1, v___x_210_);
v___x_212_ = 0;
v___x_213_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_213_, 0, v___x_211_);
lean_ctor_set_uint8(v___x_213_, sizeof(void*)*1, v___x_212_);
v___x_214_ = l_Repr_addAppParen(v___x_213_, v_prec_168_);
return v___x_214_;
}
}
case 3:
{
lean_object* v_a_218_; lean_object* v_a_219_; lean_object* v___x_221_; uint8_t v_isShared_222_; uint8_t v_isSharedCheck_242_; 
v_a_218_ = lean_ctor_get(v_x_167_, 0);
v_a_219_ = lean_ctor_get(v_x_167_, 1);
v_isSharedCheck_242_ = !lean_is_exclusive(v_x_167_);
if (v_isSharedCheck_242_ == 0)
{
v___x_221_ = v_x_167_;
v_isShared_222_ = v_isSharedCheck_242_;
goto v_resetjp_220_;
}
else
{
lean_inc(v_a_219_);
lean_inc(v_a_218_);
lean_dec(v_x_167_);
v___x_221_ = lean_box(0);
v_isShared_222_ = v_isSharedCheck_242_;
goto v_resetjp_220_;
}
v_resetjp_220_:
{
lean_object* v___x_223_; lean_object* v___y_225_; uint8_t v___x_239_; 
v___x_223_ = lean_unsigned_to_nat(1024u);
v___x_239_ = lean_nat_dec_le(v___x_223_, v_prec_168_);
if (v___x_239_ == 0)
{
lean_object* v___x_240_; 
v___x_240_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3);
v___y_225_ = v___x_240_;
goto v___jp_224_;
}
else
{
lean_object* v___x_241_; 
v___x_241_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4);
v___y_225_ = v___x_241_;
goto v___jp_224_;
}
v___jp_224_:
{
lean_object* v___x_226_; lean_object* v___x_227_; lean_object* v___x_228_; lean_object* v___x_230_; 
v___x_226_ = lean_box(1);
v___x_227_ = ((lean_object*)(lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__13));
v___x_228_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(v_a_218_, v___x_223_);
if (v_isShared_222_ == 0)
{
lean_ctor_set_tag(v___x_221_, 5);
lean_ctor_set(v___x_221_, 1, v___x_228_);
lean_ctor_set(v___x_221_, 0, v___x_227_);
v___x_230_ = v___x_221_;
goto v_reusejp_229_;
}
else
{
lean_object* v_reuseFailAlloc_238_; 
v_reuseFailAlloc_238_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_238_, 0, v___x_227_);
lean_ctor_set(v_reuseFailAlloc_238_, 1, v___x_228_);
v___x_230_ = v_reuseFailAlloc_238_;
goto v_reusejp_229_;
}
v_reusejp_229_:
{
lean_object* v___x_231_; lean_object* v___x_232_; lean_object* v___x_233_; lean_object* v___x_234_; uint8_t v___x_235_; lean_object* v___x_236_; lean_object* v___x_237_; 
v___x_231_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_231_, 0, v___x_230_);
lean_ctor_set(v___x_231_, 1, v___x_226_);
v___x_232_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(v_a_219_, v___x_223_);
v___x_233_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_233_, 0, v___x_231_);
lean_ctor_set(v___x_233_, 1, v___x_232_);
lean_inc(v___y_225_);
v___x_234_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_234_, 0, v___y_225_);
lean_ctor_set(v___x_234_, 1, v___x_233_);
v___x_235_ = 0;
v___x_236_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_236_, 0, v___x_234_);
lean_ctor_set_uint8(v___x_236_, sizeof(void*)*1, v___x_235_);
v___x_237_ = l_Repr_addAppParen(v___x_236_, v_prec_168_);
return v___x_237_;
}
}
}
}
case 4:
{
lean_object* v_a_243_; lean_object* v_a_244_; lean_object* v___x_246_; uint8_t v_isShared_247_; uint8_t v_isSharedCheck_267_; 
v_a_243_ = lean_ctor_get(v_x_167_, 0);
v_a_244_ = lean_ctor_get(v_x_167_, 1);
v_isSharedCheck_267_ = !lean_is_exclusive(v_x_167_);
if (v_isSharedCheck_267_ == 0)
{
v___x_246_ = v_x_167_;
v_isShared_247_ = v_isSharedCheck_267_;
goto v_resetjp_245_;
}
else
{
lean_inc(v_a_244_);
lean_inc(v_a_243_);
lean_dec(v_x_167_);
v___x_246_ = lean_box(0);
v_isShared_247_ = v_isSharedCheck_267_;
goto v_resetjp_245_;
}
v_resetjp_245_:
{
lean_object* v___x_248_; lean_object* v___y_250_; uint8_t v___x_264_; 
v___x_248_ = lean_unsigned_to_nat(1024u);
v___x_264_ = lean_nat_dec_le(v___x_248_, v_prec_168_);
if (v___x_264_ == 0)
{
lean_object* v___x_265_; 
v___x_265_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3);
v___y_250_ = v___x_265_;
goto v___jp_249_;
}
else
{
lean_object* v___x_266_; 
v___x_266_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4);
v___y_250_ = v___x_266_;
goto v___jp_249_;
}
v___jp_249_:
{
lean_object* v___x_251_; lean_object* v___x_252_; lean_object* v___x_253_; lean_object* v___x_255_; 
v___x_251_ = lean_box(1);
v___x_252_ = ((lean_object*)(lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__16));
v___x_253_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(v_a_243_, v___x_248_);
if (v_isShared_247_ == 0)
{
lean_ctor_set_tag(v___x_246_, 5);
lean_ctor_set(v___x_246_, 1, v___x_253_);
lean_ctor_set(v___x_246_, 0, v___x_252_);
v___x_255_ = v___x_246_;
goto v_reusejp_254_;
}
else
{
lean_object* v_reuseFailAlloc_263_; 
v_reuseFailAlloc_263_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_263_, 0, v___x_252_);
lean_ctor_set(v_reuseFailAlloc_263_, 1, v___x_253_);
v___x_255_ = v_reuseFailAlloc_263_;
goto v_reusejp_254_;
}
v_reusejp_254_:
{
lean_object* v___x_256_; lean_object* v___x_257_; lean_object* v___x_258_; lean_object* v___x_259_; uint8_t v___x_260_; lean_object* v___x_261_; lean_object* v___x_262_; 
v___x_256_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_256_, 0, v___x_255_);
lean_ctor_set(v___x_256_, 1, v___x_251_);
v___x_257_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(v_a_244_, v___x_248_);
v___x_258_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_258_, 0, v___x_256_);
lean_ctor_set(v___x_258_, 1, v___x_257_);
lean_inc(v___y_250_);
v___x_259_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_259_, 0, v___y_250_);
lean_ctor_set(v___x_259_, 1, v___x_258_);
v___x_260_ = 0;
v___x_261_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_261_, 0, v___x_259_);
lean_ctor_set_uint8(v___x_261_, sizeof(void*)*1, v___x_260_);
v___x_262_ = l_Repr_addAppParen(v___x_261_, v_prec_168_);
return v___x_262_;
}
}
}
}
default: 
{
lean_object* v_a_268_; lean_object* v_a_269_; lean_object* v___x_271_; uint8_t v_isShared_272_; uint8_t v_isSharedCheck_292_; 
v_a_268_ = lean_ctor_get(v_x_167_, 0);
v_a_269_ = lean_ctor_get(v_x_167_, 1);
v_isSharedCheck_292_ = !lean_is_exclusive(v_x_167_);
if (v_isSharedCheck_292_ == 0)
{
v___x_271_ = v_x_167_;
v_isShared_272_ = v_isSharedCheck_292_;
goto v_resetjp_270_;
}
else
{
lean_inc(v_a_269_);
lean_inc(v_a_268_);
lean_dec(v_x_167_);
v___x_271_ = lean_box(0);
v_isShared_272_ = v_isSharedCheck_292_;
goto v_resetjp_270_;
}
v_resetjp_270_:
{
lean_object* v___x_273_; lean_object* v___y_275_; uint8_t v___x_289_; 
v___x_273_ = lean_unsigned_to_nat(1024u);
v___x_289_ = lean_nat_dec_le(v___x_273_, v_prec_168_);
if (v___x_289_ == 0)
{
lean_object* v___x_290_; 
v___x_290_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__3);
v___y_275_ = v___x_290_;
goto v___jp_274_;
}
else
{
lean_object* v___x_291_; 
v___x_291_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4);
v___y_275_ = v___x_291_;
goto v___jp_274_;
}
v___jp_274_:
{
lean_object* v___x_276_; lean_object* v___x_277_; lean_object* v___x_278_; lean_object* v___x_280_; 
v___x_276_ = lean_box(1);
v___x_277_ = ((lean_object*)(lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__19));
v___x_278_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(v_a_268_, v___x_273_);
if (v_isShared_272_ == 0)
{
lean_ctor_set(v___x_271_, 1, v___x_278_);
lean_ctor_set(v___x_271_, 0, v___x_277_);
v___x_280_ = v___x_271_;
goto v_reusejp_279_;
}
else
{
lean_object* v_reuseFailAlloc_288_; 
v_reuseFailAlloc_288_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v_reuseFailAlloc_288_, 0, v___x_277_);
lean_ctor_set(v_reuseFailAlloc_288_, 1, v___x_278_);
v___x_280_ = v_reuseFailAlloc_288_;
goto v_reusejp_279_;
}
v_reusejp_279_:
{
lean_object* v___x_281_; lean_object* v___x_282_; lean_object* v___x_283_; lean_object* v___x_284_; uint8_t v___x_285_; lean_object* v___x_286_; lean_object* v___x_287_; 
v___x_281_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_281_, 0, v___x_280_);
lean_ctor_set(v___x_281_, 1, v___x_276_);
v___x_282_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(v_a_269_, v___x_273_);
v___x_283_ = lean_alloc_ctor(5, 2, 0);
lean_ctor_set(v___x_283_, 0, v___x_281_);
lean_ctor_set(v___x_283_, 1, v___x_282_);
lean_inc(v___y_275_);
v___x_284_ = lean_alloc_ctor(4, 2, 0);
lean_ctor_set(v___x_284_, 0, v___y_275_);
lean_ctor_set(v___x_284_, 1, v___x_283_);
v___x_285_ = 0;
v___x_286_ = lean_alloc_ctor(6, 1, 1);
lean_ctor_set(v___x_286_, 0, v___x_284_);
lean_ctor_set_uint8(v___x_286_, sizeof(void*)*1, v___x_285_);
v___x_287_ = l_Repr_addAppParen(v___x_286_, v_prec_168_);
return v___x_287_;
}
}
}
}
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___boxed(lean_object* v_x_293_, lean_object* v_prec_294_){
_start:
{
lean_object* v_res_295_; 
v_res_295_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr(v_x_293_, v_prec_294_);
lean_dec(v_prec_294_);
return v_res_295_;
}
}
LEAN_EXPORT uint8_t lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_isPRoot(lean_object* v_x_298_){
_start:
{
if (lean_obj_tag(v_x_298_) == 5)
{
uint8_t v___x_299_; 
v___x_299_ = 1;
return v___x_299_;
}
else
{
uint8_t v___x_300_; 
v___x_300_ = 0;
return v___x_300_;
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_isPRoot___boxed(lean_object* v_x_301_){
_start:
{
uint8_t v_res_302_; lean_object* v_r_303_; 
v_res_302_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_isPRoot(v_x_301_);
lean_dec_ref(v_x_301_);
v_r_303_ = lean_box(v_res_302_);
return v_r_303_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___closed__0(void){
_start:
{
lean_object* v___x_304_; lean_object* v___x_305_; 
v___x_304_ = lean_unsigned_to_nat(0u);
v___x_305_ = lean_nat_to_int(v___x_304_);
return v___x_305_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP(lean_object* v_x_306_){
_start:
{
lean_object* v_a_308_; lean_object* v_b_309_; 
switch(lean_obj_tag(v_x_306_))
{
case 0:
{
lean_object* v___x_313_; 
v___x_313_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___closed__0, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___closed__0_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___closed__0);
return v___x_313_;
}
case 3:
{
lean_object* v_a_314_; lean_object* v_a_315_; 
v_a_314_ = lean_ctor_get(v_x_306_, 0);
v_a_315_ = lean_ctor_get(v_x_306_, 1);
v_a_308_ = v_a_314_;
v_b_309_ = v_a_315_;
goto v___jp_307_;
}
case 4:
{
lean_object* v_a_316_; lean_object* v_a_317_; 
v_a_316_ = lean_ctor_get(v_x_306_, 0);
v_a_317_ = lean_ctor_get(v_x_306_, 1);
v_a_308_ = v_a_316_;
v_b_309_ = v_a_317_;
goto v___jp_307_;
}
case 5:
{
lean_object* v_a_318_; lean_object* v_a_319_; lean_object* v___x_320_; lean_object* v___x_321_; lean_object* v___x_322_; lean_object* v___x_323_; lean_object* v___x_324_; 
v_a_318_ = lean_ctor_get(v_x_306_, 0);
v_a_319_ = lean_ctor_get(v_x_306_, 1);
v___x_320_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4);
v___x_321_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP(v_a_318_);
v___x_322_ = lean_int_add(v___x_320_, v___x_321_);
lean_dec(v___x_321_);
v___x_323_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP(v_a_319_);
v___x_324_ = lean_int_add(v___x_322_, v___x_323_);
lean_dec(v___x_323_);
lean_dec(v___x_322_);
return v___x_324_;
}
default: 
{
lean_object* v_a_325_; 
v_a_325_ = lean_ctor_get(v_x_306_, 0);
v_x_306_ = v_a_325_;
goto _start;
}
}
v___jp_307_:
{
lean_object* v___x_310_; lean_object* v___x_311_; lean_object* v___x_312_; 
v___x_310_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP(v_a_308_);
v___x_311_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP(v_b_309_);
v___x_312_ = lean_int_add(v___x_310_, v___x_311_);
lean_dec(v___x_311_);
lean_dec(v___x_310_);
return v___x_312_;
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___boxed(lean_object* v_x_327_){
_start:
{
lean_object* v_res_328_; 
v_res_328_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP(v_x_327_);
lean_dec_ref(v_x_327_);
return v_res_328_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_addPair(lean_object* v_x_329_, lean_object* v_y_330_){
_start:
{
lean_object* v_fst_331_; lean_object* v_snd_332_; lean_object* v_fst_333_; lean_object* v_snd_334_; lean_object* v___x_336_; uint8_t v_isShared_337_; uint8_t v_isSharedCheck_343_; 
v_fst_331_ = lean_ctor_get(v_x_329_, 0);
v_snd_332_ = lean_ctor_get(v_x_329_, 1);
v_fst_333_ = lean_ctor_get(v_y_330_, 0);
v_snd_334_ = lean_ctor_get(v_y_330_, 1);
v_isSharedCheck_343_ = !lean_is_exclusive(v_y_330_);
if (v_isSharedCheck_343_ == 0)
{
v___x_336_ = v_y_330_;
v_isShared_337_ = v_isSharedCheck_343_;
goto v_resetjp_335_;
}
else
{
lean_inc(v_snd_334_);
lean_inc(v_fst_333_);
lean_dec(v_y_330_);
v___x_336_ = lean_box(0);
v_isShared_337_ = v_isSharedCheck_343_;
goto v_resetjp_335_;
}
v_resetjp_335_:
{
lean_object* v___x_338_; lean_object* v___x_339_; lean_object* v___x_341_; 
v___x_338_ = lean_int_add(v_fst_331_, v_fst_333_);
lean_dec(v_fst_333_);
v___x_339_ = lean_int_add(v_snd_332_, v_snd_334_);
lean_dec(v_snd_334_);
if (v_isShared_337_ == 0)
{
lean_ctor_set(v___x_336_, 1, v___x_339_);
lean_ctor_set(v___x_336_, 0, v___x_338_);
v___x_341_ = v___x_336_;
goto v_reusejp_340_;
}
else
{
lean_object* v_reuseFailAlloc_342_; 
v_reuseFailAlloc_342_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_342_, 0, v___x_338_);
lean_ctor_set(v_reuseFailAlloc_342_, 1, v___x_339_);
v___x_341_ = v_reuseFailAlloc_342_;
goto v_reusejp_340_;
}
v_reusejp_340_:
{
return v___x_341_;
}
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_addPair___boxed(lean_object* v_x_344_, lean_object* v_y_345_){
_start:
{
lean_object* v_res_346_; 
v_res_346_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_addPair(v_x_344_, v_y_345_);
lean_dec_ref(v_x_344_);
return v_res_346_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned___closed__0(void){
_start:
{
lean_object* v___x_347_; lean_object* v___x_348_; 
v___x_347_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___closed__0, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___closed__0_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP___closed__0);
v___x_348_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v___x_348_, 0, v___x_347_);
lean_ctor_set(v___x_348_, 1, v___x_347_);
return v___x_348_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(uint8_t v_x_349_, lean_object* v_x_350_){
_start:
{
uint8_t v_sign_352_; lean_object* v_a_353_; lean_object* v_b_354_; 
switch(lean_obj_tag(v_x_350_))
{
case 0:
{
lean_object* v___x_358_; 
v___x_358_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned___closed__0, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned___closed__0_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned___closed__0);
return v___x_358_;
}
case 1:
{
lean_object* v_a_359_; 
v_a_359_ = lean_ctor_get(v_x_350_, 0);
v_x_350_ = v_a_359_;
goto _start;
}
case 2:
{
lean_object* v_a_361_; lean_object* v_c_362_; 
v_a_361_ = lean_ctor_get(v_x_350_, 0);
v_c_362_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(v_x_349_, v_a_361_);
if (v_x_349_ == 0)
{
lean_object* v_fst_363_; lean_object* v_snd_364_; lean_object* v___x_366_; uint8_t v_isShared_367_; uint8_t v_isSharedCheck_373_; 
v_fst_363_ = lean_ctor_get(v_c_362_, 0);
v_snd_364_ = lean_ctor_get(v_c_362_, 1);
v_isSharedCheck_373_ = !lean_is_exclusive(v_c_362_);
if (v_isSharedCheck_373_ == 0)
{
v___x_366_ = v_c_362_;
v_isShared_367_ = v_isSharedCheck_373_;
goto v_resetjp_365_;
}
else
{
lean_inc(v_snd_364_);
lean_inc(v_fst_363_);
lean_dec(v_c_362_);
v___x_366_ = lean_box(0);
v_isShared_367_ = v_isSharedCheck_373_;
goto v_resetjp_365_;
}
v_resetjp_365_:
{
lean_object* v___x_368_; lean_object* v___x_369_; lean_object* v___x_371_; 
v___x_368_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4);
v___x_369_ = lean_int_add(v_snd_364_, v___x_368_);
lean_dec(v_snd_364_);
if (v_isShared_367_ == 0)
{
lean_ctor_set(v___x_366_, 1, v___x_369_);
v___x_371_ = v___x_366_;
goto v_reusejp_370_;
}
else
{
lean_object* v_reuseFailAlloc_372_; 
v_reuseFailAlloc_372_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_372_, 0, v_fst_363_);
lean_ctor_set(v_reuseFailAlloc_372_, 1, v___x_369_);
v___x_371_ = v_reuseFailAlloc_372_;
goto v_reusejp_370_;
}
v_reusejp_370_:
{
return v___x_371_;
}
}
}
else
{
lean_object* v_fst_374_; lean_object* v_snd_375_; lean_object* v___x_377_; uint8_t v_isShared_378_; uint8_t v_isSharedCheck_384_; 
v_fst_374_ = lean_ctor_get(v_c_362_, 0);
v_snd_375_ = lean_ctor_get(v_c_362_, 1);
v_isSharedCheck_384_ = !lean_is_exclusive(v_c_362_);
if (v_isSharedCheck_384_ == 0)
{
v___x_377_ = v_c_362_;
v_isShared_378_ = v_isSharedCheck_384_;
goto v_resetjp_376_;
}
else
{
lean_inc(v_snd_375_);
lean_inc(v_fst_374_);
lean_dec(v_c_362_);
v___x_377_ = lean_box(0);
v_isShared_378_ = v_isSharedCheck_384_;
goto v_resetjp_376_;
}
v_resetjp_376_:
{
lean_object* v___x_379_; lean_object* v___x_380_; lean_object* v___x_382_; 
v___x_379_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4, &lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_instReprExpr_repr___closed__4);
v___x_380_ = lean_int_add(v_fst_374_, v___x_379_);
lean_dec(v_fst_374_);
if (v_isShared_378_ == 0)
{
lean_ctor_set(v___x_377_, 0, v___x_380_);
v___x_382_ = v___x_377_;
goto v_reusejp_381_;
}
else
{
lean_object* v_reuseFailAlloc_383_; 
v_reuseFailAlloc_383_ = lean_alloc_ctor(0, 2, 0);
lean_ctor_set(v_reuseFailAlloc_383_, 0, v___x_380_);
lean_ctor_set(v_reuseFailAlloc_383_, 1, v_snd_375_);
v___x_382_ = v_reuseFailAlloc_383_;
goto v_reusejp_381_;
}
v_reusejp_381_:
{
return v___x_382_;
}
}
}
}
case 3:
{
lean_object* v_a_385_; lean_object* v_a_386_; lean_object* v___x_387_; uint8_t v___y_389_; 
v_a_385_ = lean_ctor_get(v_x_350_, 0);
v_a_386_ = lean_ctor_get(v_x_350_, 1);
v___x_387_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(v_x_349_, v_a_385_);
if (v_x_349_ == 0)
{
uint8_t v___x_392_; 
v___x_392_ = 1;
v___y_389_ = v___x_392_;
goto v___jp_388_;
}
else
{
uint8_t v___x_393_; 
v___x_393_ = 0;
v___y_389_ = v___x_393_;
goto v___jp_388_;
}
v___jp_388_:
{
lean_object* v___x_390_; lean_object* v___x_391_; 
v___x_390_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(v___y_389_, v_a_386_);
v___x_391_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_addPair(v___x_387_, v___x_390_);
lean_dec_ref(v___x_387_);
return v___x_391_;
}
}
default: 
{
lean_object* v_a_394_; lean_object* v_a_395_; 
v_a_394_ = lean_ctor_get(v_x_350_, 0);
v_a_395_ = lean_ctor_get(v_x_350_, 1);
v_sign_352_ = v_x_349_;
v_a_353_ = v_a_394_;
v_b_354_ = v_a_395_;
goto v___jp_351_;
}
}
v___jp_351_:
{
lean_object* v___x_355_; lean_object* v___x_356_; lean_object* v___x_357_; 
v___x_355_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(v_sign_352_, v_a_353_);
v___x_356_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(v_sign_352_, v_b_354_);
v___x_357_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_addPair(v___x_355_, v___x_356_);
lean_dec_ref(v___x_355_);
return v___x_357_;
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned___boxed(lean_object* v_x_396_, lean_object* v_x_397_){
_start:
{
uint8_t v_x_175__boxed_398_; lean_object* v_res_399_; 
v_x_175__boxed_398_ = lean_unbox(v_x_396_);
v_res_399_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(v_x_175__boxed_398_, v_x_397_);
lean_dec_ref(v_x_397_);
return v_res_399_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_posLogCount(lean_object* v_e_400_){
_start:
{
uint8_t v___x_401_; lean_object* v___x_402_; lean_object* v_fst_403_; 
v___x_401_ = 1;
v___x_402_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(v___x_401_, v_e_400_);
v_fst_403_ = lean_ctor_get(v___x_402_, 0);
lean_inc(v_fst_403_);
lean_dec_ref(v___x_402_);
return v_fst_403_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_posLogCount___boxed(lean_object* v_e_404_){
_start:
{
lean_object* v_res_405_; 
v_res_405_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_posLogCount(v_e_404_);
lean_dec_ref(v_e_404_);
return v_res_405_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_negLogCount(lean_object* v_e_406_){
_start:
{
uint8_t v___x_407_; lean_object* v___x_408_; lean_object* v_snd_409_; 
v___x_407_ = 1;
v___x_408_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_countLogsSigned(v___x_407_, v_e_406_);
v_snd_409_ = lean_ctor_get(v___x_408_, 1);
lean_inc(v_snd_409_);
lean_dec_ref(v___x_408_);
return v_snd_409_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_negLogCount___boxed(lean_object* v_e_410_){
_start:
{
lean_object* v_res_411_; 
v_res_411_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_negLogCount(v_e_410_);
lean_dec_ref(v_e_410_);
return v_res_411_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_totalLogCount(lean_object* v_e_412_){
_start:
{
lean_object* v___x_413_; lean_object* v___x_414_; lean_object* v___x_415_; 
v___x_413_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_posLogCount(v_e_412_);
v___x_414_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_negLogCount(v_e_412_);
v___x_415_ = lean_int_add(v___x_413_, v___x_414_);
lean_dec(v___x_414_);
lean_dec(v___x_413_);
return v___x_415_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_totalLogCount___boxed(lean_object* v_e_416_){
_start:
{
lean_object* v_res_417_; 
v_res_417_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_totalLogCount(v_e_416_);
lean_dec_ref(v_e_416_);
return v_res_417_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaHeadCountP(lean_object* v_src_418_, lean_object* v_dst_419_){
_start:
{
lean_object* v___x_420_; lean_object* v___x_421_; lean_object* v___x_422_; 
v___x_420_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP(v_dst_419_);
v___x_421_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_headCountP(v_src_418_);
v___x_422_ = lean_int_sub(v___x_420_, v___x_421_);
lean_dec(v___x_421_);
lean_dec(v___x_420_);
return v___x_422_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaHeadCountP___boxed(lean_object* v_src_423_, lean_object* v_dst_424_){
_start:
{
lean_object* v_res_425_; 
v_res_425_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaHeadCountP(v_src_423_, v_dst_424_);
lean_dec_ref(v_dst_424_);
lean_dec_ref(v_src_423_);
return v_res_425_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaPosLogCount(lean_object* v_src_426_, lean_object* v_dst_427_){
_start:
{
lean_object* v___x_428_; lean_object* v___x_429_; lean_object* v___x_430_; 
v___x_428_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_posLogCount(v_dst_427_);
v___x_429_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_posLogCount(v_src_426_);
v___x_430_ = lean_int_sub(v___x_428_, v___x_429_);
lean_dec(v___x_429_);
lean_dec(v___x_428_);
return v___x_430_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaPosLogCount___boxed(lean_object* v_src_431_, lean_object* v_dst_432_){
_start:
{
lean_object* v_res_433_; 
v_res_433_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaPosLogCount(v_src_431_, v_dst_432_);
lean_dec_ref(v_dst_432_);
lean_dec_ref(v_src_431_);
return v_res_433_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaNegLogCount(lean_object* v_src_434_, lean_object* v_dst_435_){
_start:
{
lean_object* v___x_436_; lean_object* v___x_437_; lean_object* v___x_438_; 
v___x_436_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_negLogCount(v_dst_435_);
v___x_437_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_negLogCount(v_src_434_);
v___x_438_ = lean_int_sub(v___x_436_, v___x_437_);
lean_dec(v___x_437_);
lean_dec(v___x_436_);
return v___x_438_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaNegLogCount___boxed(lean_object* v_src_439_, lean_object* v_dst_440_){
_start:
{
lean_object* v_res_441_; 
v_res_441_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaNegLogCount(v_src_439_, v_dst_440_);
lean_dec_ref(v_dst_440_);
lean_dec_ref(v_src_439_);
return v_res_441_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaTotalLogCount(lean_object* v_src_442_, lean_object* v_dst_443_){
_start:
{
lean_object* v___x_444_; lean_object* v___x_445_; lean_object* v___x_446_; 
v___x_444_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_totalLogCount(v_dst_443_);
v___x_445_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_totalLogCount(v_src_442_);
v___x_446_ = lean_int_sub(v___x_444_, v___x_445_);
lean_dec(v___x_445_);
lean_dec(v___x_444_);
return v___x_446_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaTotalLogCount___boxed(lean_object* v_src_447_, lean_object* v_dst_448_){
_start:
{
lean_object* v_res_449_; 
v_res_449_ = lp_broadlaw__mechanization_BroadLaw_RewriteSemantics_deltaTotalLogCount(v_src_447_, v_dst_448_);
lean_dec_ref(v_dst_448_);
lean_dec_ref(v_src_447_);
return v_res_449_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_isPRoot_match__1_splitter___redArg(lean_object* v_x_450_, lean_object* v_h__1_451_, lean_object* v_h__2_452_){
_start:
{
if (lean_obj_tag(v_x_450_) == 5)
{
lean_object* v_a_453_; lean_object* v_a_454_; lean_object* v___x_455_; 
lean_dec(v_h__2_452_);
v_a_453_ = lean_ctor_get(v_x_450_, 0);
lean_inc_ref(v_a_453_);
v_a_454_ = lean_ctor_get(v_x_450_, 1);
lean_inc_ref(v_a_454_);
lean_dec_ref(v_x_450_);
v___x_455_ = lean_apply_2(v_h__1_451_, v_a_453_, v_a_454_);
return v___x_455_;
}
else
{
lean_object* v___x_456_; 
lean_dec(v_h__1_451_);
v___x_456_ = lean_apply_2(v_h__2_452_, v_x_450_, lean_box(0));
return v___x_456_;
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_isPRoot_match__1_splitter(lean_object* v_motive_457_, lean_object* v_x_458_, lean_object* v_h__1_459_, lean_object* v_h__2_460_){
_start:
{
if (lean_obj_tag(v_x_458_) == 5)
{
lean_object* v_a_461_; lean_object* v_a_462_; lean_object* v___x_463_; 
lean_dec(v_h__2_460_);
v_a_461_ = lean_ctor_get(v_x_458_, 0);
lean_inc_ref(v_a_461_);
v_a_462_ = lean_ctor_get(v_x_458_, 1);
lean_inc_ref(v_a_462_);
lean_dec_ref(v_x_458_);
v___x_463_ = lean_apply_2(v_h__1_459_, v_a_461_, v_a_462_);
return v___x_463_;
}
else
{
lean_object* v___x_464_; 
lean_dec(v_h__1_459_);
v___x_464_ = lean_apply_2(v_h__2_460_, v_x_458_, lean_box(0));
return v___x_464_;
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_instReprExpr_repr_match__1_splitter___redArg(lean_object* v_x_465_, lean_object* v_h__1_466_, lean_object* v_h__2_467_, lean_object* v_h__3_468_, lean_object* v_h__4_469_, lean_object* v_h__5_470_, lean_object* v_h__6_471_){
_start:
{
switch(lean_obj_tag(v_x_465_))
{
case 0:
{
lean_object* v_a_472_; lean_object* v___x_473_; 
lean_dec(v_h__6_471_);
lean_dec(v_h__5_470_);
lean_dec(v_h__4_469_);
lean_dec(v_h__3_468_);
lean_dec(v_h__2_467_);
v_a_472_ = lean_ctor_get(v_x_465_, 0);
lean_inc(v_a_472_);
lean_dec_ref(v_x_465_);
v___x_473_ = lean_apply_1(v_h__1_466_, v_a_472_);
return v___x_473_;
}
case 1:
{
lean_object* v_a_474_; lean_object* v___x_475_; 
lean_dec(v_h__6_471_);
lean_dec(v_h__5_470_);
lean_dec(v_h__4_469_);
lean_dec(v_h__3_468_);
lean_dec(v_h__1_466_);
v_a_474_ = lean_ctor_get(v_x_465_, 0);
lean_inc_ref(v_a_474_);
lean_dec_ref(v_x_465_);
v___x_475_ = lean_apply_1(v_h__2_467_, v_a_474_);
return v___x_475_;
}
case 2:
{
lean_object* v_a_476_; lean_object* v___x_477_; 
lean_dec(v_h__6_471_);
lean_dec(v_h__5_470_);
lean_dec(v_h__4_469_);
lean_dec(v_h__2_467_);
lean_dec(v_h__1_466_);
v_a_476_ = lean_ctor_get(v_x_465_, 0);
lean_inc_ref(v_a_476_);
lean_dec_ref(v_x_465_);
v___x_477_ = lean_apply_1(v_h__3_468_, v_a_476_);
return v___x_477_;
}
case 3:
{
lean_object* v_a_478_; lean_object* v_a_479_; lean_object* v___x_480_; 
lean_dec(v_h__6_471_);
lean_dec(v_h__5_470_);
lean_dec(v_h__3_468_);
lean_dec(v_h__2_467_);
lean_dec(v_h__1_466_);
v_a_478_ = lean_ctor_get(v_x_465_, 0);
lean_inc_ref(v_a_478_);
v_a_479_ = lean_ctor_get(v_x_465_, 1);
lean_inc_ref(v_a_479_);
lean_dec_ref(v_x_465_);
v___x_480_ = lean_apply_2(v_h__4_469_, v_a_478_, v_a_479_);
return v___x_480_;
}
case 4:
{
lean_object* v_a_481_; lean_object* v_a_482_; lean_object* v___x_483_; 
lean_dec(v_h__6_471_);
lean_dec(v_h__4_469_);
lean_dec(v_h__3_468_);
lean_dec(v_h__2_467_);
lean_dec(v_h__1_466_);
v_a_481_ = lean_ctor_get(v_x_465_, 0);
lean_inc_ref(v_a_481_);
v_a_482_ = lean_ctor_get(v_x_465_, 1);
lean_inc_ref(v_a_482_);
lean_dec_ref(v_x_465_);
v___x_483_ = lean_apply_2(v_h__5_470_, v_a_481_, v_a_482_);
return v___x_483_;
}
default: 
{
lean_object* v_a_484_; lean_object* v_a_485_; lean_object* v___x_486_; 
lean_dec(v_h__5_470_);
lean_dec(v_h__4_469_);
lean_dec(v_h__3_468_);
lean_dec(v_h__2_467_);
lean_dec(v_h__1_466_);
v_a_484_ = lean_ctor_get(v_x_465_, 0);
lean_inc_ref(v_a_484_);
v_a_485_ = lean_ctor_get(v_x_465_, 1);
lean_inc_ref(v_a_485_);
lean_dec_ref(v_x_465_);
v___x_486_ = lean_apply_2(v_h__6_471_, v_a_484_, v_a_485_);
return v___x_486_;
}
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_instReprExpr_repr_match__1_splitter(lean_object* v_motive_487_, lean_object* v_x_488_, lean_object* v_h__1_489_, lean_object* v_h__2_490_, lean_object* v_h__3_491_, lean_object* v_h__4_492_, lean_object* v_h__5_493_, lean_object* v_h__6_494_){
_start:
{
switch(lean_obj_tag(v_x_488_))
{
case 0:
{
lean_object* v_a_495_; lean_object* v___x_496_; 
lean_dec(v_h__6_494_);
lean_dec(v_h__5_493_);
lean_dec(v_h__4_492_);
lean_dec(v_h__3_491_);
lean_dec(v_h__2_490_);
v_a_495_ = lean_ctor_get(v_x_488_, 0);
lean_inc(v_a_495_);
lean_dec_ref(v_x_488_);
v___x_496_ = lean_apply_1(v_h__1_489_, v_a_495_);
return v___x_496_;
}
case 1:
{
lean_object* v_a_497_; lean_object* v___x_498_; 
lean_dec(v_h__6_494_);
lean_dec(v_h__5_493_);
lean_dec(v_h__4_492_);
lean_dec(v_h__3_491_);
lean_dec(v_h__1_489_);
v_a_497_ = lean_ctor_get(v_x_488_, 0);
lean_inc_ref(v_a_497_);
lean_dec_ref(v_x_488_);
v___x_498_ = lean_apply_1(v_h__2_490_, v_a_497_);
return v___x_498_;
}
case 2:
{
lean_object* v_a_499_; lean_object* v___x_500_; 
lean_dec(v_h__6_494_);
lean_dec(v_h__5_493_);
lean_dec(v_h__4_492_);
lean_dec(v_h__2_490_);
lean_dec(v_h__1_489_);
v_a_499_ = lean_ctor_get(v_x_488_, 0);
lean_inc_ref(v_a_499_);
lean_dec_ref(v_x_488_);
v___x_500_ = lean_apply_1(v_h__3_491_, v_a_499_);
return v___x_500_;
}
case 3:
{
lean_object* v_a_501_; lean_object* v_a_502_; lean_object* v___x_503_; 
lean_dec(v_h__6_494_);
lean_dec(v_h__5_493_);
lean_dec(v_h__3_491_);
lean_dec(v_h__2_490_);
lean_dec(v_h__1_489_);
v_a_501_ = lean_ctor_get(v_x_488_, 0);
lean_inc_ref(v_a_501_);
v_a_502_ = lean_ctor_get(v_x_488_, 1);
lean_inc_ref(v_a_502_);
lean_dec_ref(v_x_488_);
v___x_503_ = lean_apply_2(v_h__4_492_, v_a_501_, v_a_502_);
return v___x_503_;
}
case 4:
{
lean_object* v_a_504_; lean_object* v_a_505_; lean_object* v___x_506_; 
lean_dec(v_h__6_494_);
lean_dec(v_h__4_492_);
lean_dec(v_h__3_491_);
lean_dec(v_h__2_490_);
lean_dec(v_h__1_489_);
v_a_504_ = lean_ctor_get(v_x_488_, 0);
lean_inc_ref(v_a_504_);
v_a_505_ = lean_ctor_get(v_x_488_, 1);
lean_inc_ref(v_a_505_);
lean_dec_ref(v_x_488_);
v___x_506_ = lean_apply_2(v_h__5_493_, v_a_504_, v_a_505_);
return v___x_506_;
}
default: 
{
lean_object* v_a_507_; lean_object* v_a_508_; lean_object* v___x_509_; 
lean_dec(v_h__5_493_);
lean_dec(v_h__4_492_);
lean_dec(v_h__3_491_);
lean_dec(v_h__2_490_);
lean_dec(v_h__1_489_);
v_a_507_ = lean_ctor_get(v_x_488_, 0);
lean_inc_ref(v_a_507_);
v_a_508_ = lean_ctor_get(v_x_488_, 1);
lean_inc_ref(v_a_508_);
lean_dec_ref(v_x_488_);
v___x_509_ = lean_apply_2(v_h__6_494_, v_a_507_, v_a_508_);
return v___x_509_;
}
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter___redArg(uint8_t v_x_510_, lean_object* v_x_511_, lean_object* v_h__1_512_, lean_object* v_h__2_513_, lean_object* v_h__3_514_, lean_object* v_h__4_515_, lean_object* v_h__5_516_, lean_object* v_h__6_517_){
_start:
{
switch(lean_obj_tag(v_x_511_))
{
case 0:
{
lean_object* v_a_518_; lean_object* v___x_519_; lean_object* v___x_520_; 
lean_dec(v_h__6_517_);
lean_dec(v_h__5_516_);
lean_dec(v_h__4_515_);
lean_dec(v_h__3_514_);
lean_dec(v_h__2_513_);
v_a_518_ = lean_ctor_get(v_x_511_, 0);
lean_inc(v_a_518_);
lean_dec_ref(v_x_511_);
v___x_519_ = lean_box(v_x_510_);
v___x_520_ = lean_apply_2(v_h__1_512_, v___x_519_, v_a_518_);
return v___x_520_;
}
case 1:
{
lean_object* v_a_521_; lean_object* v___x_522_; lean_object* v___x_523_; 
lean_dec(v_h__6_517_);
lean_dec(v_h__5_516_);
lean_dec(v_h__4_515_);
lean_dec(v_h__3_514_);
lean_dec(v_h__1_512_);
v_a_521_ = lean_ctor_get(v_x_511_, 0);
lean_inc_ref(v_a_521_);
lean_dec_ref(v_x_511_);
v___x_522_ = lean_box(v_x_510_);
v___x_523_ = lean_apply_2(v_h__2_513_, v___x_522_, v_a_521_);
return v___x_523_;
}
case 2:
{
lean_object* v_a_524_; lean_object* v___x_525_; lean_object* v___x_526_; 
lean_dec(v_h__6_517_);
lean_dec(v_h__5_516_);
lean_dec(v_h__4_515_);
lean_dec(v_h__2_513_);
lean_dec(v_h__1_512_);
v_a_524_ = lean_ctor_get(v_x_511_, 0);
lean_inc_ref(v_a_524_);
lean_dec_ref(v_x_511_);
v___x_525_ = lean_box(v_x_510_);
v___x_526_ = lean_apply_2(v_h__3_514_, v___x_525_, v_a_524_);
return v___x_526_;
}
case 3:
{
lean_object* v_a_527_; lean_object* v_a_528_; lean_object* v___x_529_; lean_object* v___x_530_; 
lean_dec(v_h__6_517_);
lean_dec(v_h__5_516_);
lean_dec(v_h__3_514_);
lean_dec(v_h__2_513_);
lean_dec(v_h__1_512_);
v_a_527_ = lean_ctor_get(v_x_511_, 0);
lean_inc_ref(v_a_527_);
v_a_528_ = lean_ctor_get(v_x_511_, 1);
lean_inc_ref(v_a_528_);
lean_dec_ref(v_x_511_);
v___x_529_ = lean_box(v_x_510_);
v___x_530_ = lean_apply_3(v_h__4_515_, v___x_529_, v_a_527_, v_a_528_);
return v___x_530_;
}
case 4:
{
lean_object* v_a_531_; lean_object* v_a_532_; lean_object* v___x_533_; lean_object* v___x_534_; 
lean_dec(v_h__6_517_);
lean_dec(v_h__4_515_);
lean_dec(v_h__3_514_);
lean_dec(v_h__2_513_);
lean_dec(v_h__1_512_);
v_a_531_ = lean_ctor_get(v_x_511_, 0);
lean_inc_ref(v_a_531_);
v_a_532_ = lean_ctor_get(v_x_511_, 1);
lean_inc_ref(v_a_532_);
lean_dec_ref(v_x_511_);
v___x_533_ = lean_box(v_x_510_);
v___x_534_ = lean_apply_3(v_h__5_516_, v___x_533_, v_a_531_, v_a_532_);
return v___x_534_;
}
default: 
{
lean_object* v_a_535_; lean_object* v_a_536_; lean_object* v___x_537_; lean_object* v___x_538_; 
lean_dec(v_h__5_516_);
lean_dec(v_h__4_515_);
lean_dec(v_h__3_514_);
lean_dec(v_h__2_513_);
lean_dec(v_h__1_512_);
v_a_535_ = lean_ctor_get(v_x_511_, 0);
lean_inc_ref(v_a_535_);
v_a_536_ = lean_ctor_get(v_x_511_, 1);
lean_inc_ref(v_a_536_);
lean_dec_ref(v_x_511_);
v___x_537_ = lean_box(v_x_510_);
v___x_538_ = lean_apply_3(v_h__6_517_, v___x_537_, v_a_535_, v_a_536_);
return v___x_538_;
}
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter___redArg___boxed(lean_object* v_x_539_, lean_object* v_x_540_, lean_object* v_h__1_541_, lean_object* v_h__2_542_, lean_object* v_h__3_543_, lean_object* v_h__4_544_, lean_object* v_h__5_545_, lean_object* v_h__6_546_){
_start:
{
uint8_t v_x_64__boxed_547_; lean_object* v_res_548_; 
v_x_64__boxed_547_ = lean_unbox(v_x_539_);
v_res_548_ = lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter___redArg(v_x_64__boxed_547_, v_x_540_, v_h__1_541_, v_h__2_542_, v_h__3_543_, v_h__4_544_, v_h__5_545_, v_h__6_546_);
return v_res_548_;
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter(lean_object* v_motive_549_, uint8_t v_x_550_, lean_object* v_x_551_, lean_object* v_h__1_552_, lean_object* v_h__2_553_, lean_object* v_h__3_554_, lean_object* v_h__4_555_, lean_object* v_h__5_556_, lean_object* v_h__6_557_){
_start:
{
switch(lean_obj_tag(v_x_551_))
{
case 0:
{
lean_object* v_a_558_; lean_object* v___x_559_; lean_object* v___x_560_; 
lean_dec(v_h__6_557_);
lean_dec(v_h__5_556_);
lean_dec(v_h__4_555_);
lean_dec(v_h__3_554_);
lean_dec(v_h__2_553_);
v_a_558_ = lean_ctor_get(v_x_551_, 0);
lean_inc(v_a_558_);
lean_dec_ref(v_x_551_);
v___x_559_ = lean_box(v_x_550_);
v___x_560_ = lean_apply_2(v_h__1_552_, v___x_559_, v_a_558_);
return v___x_560_;
}
case 1:
{
lean_object* v_a_561_; lean_object* v___x_562_; lean_object* v___x_563_; 
lean_dec(v_h__6_557_);
lean_dec(v_h__5_556_);
lean_dec(v_h__4_555_);
lean_dec(v_h__3_554_);
lean_dec(v_h__1_552_);
v_a_561_ = lean_ctor_get(v_x_551_, 0);
lean_inc_ref(v_a_561_);
lean_dec_ref(v_x_551_);
v___x_562_ = lean_box(v_x_550_);
v___x_563_ = lean_apply_2(v_h__2_553_, v___x_562_, v_a_561_);
return v___x_563_;
}
case 2:
{
lean_object* v_a_564_; lean_object* v___x_565_; lean_object* v___x_566_; 
lean_dec(v_h__6_557_);
lean_dec(v_h__5_556_);
lean_dec(v_h__4_555_);
lean_dec(v_h__2_553_);
lean_dec(v_h__1_552_);
v_a_564_ = lean_ctor_get(v_x_551_, 0);
lean_inc_ref(v_a_564_);
lean_dec_ref(v_x_551_);
v___x_565_ = lean_box(v_x_550_);
v___x_566_ = lean_apply_2(v_h__3_554_, v___x_565_, v_a_564_);
return v___x_566_;
}
case 3:
{
lean_object* v_a_567_; lean_object* v_a_568_; lean_object* v___x_569_; lean_object* v___x_570_; 
lean_dec(v_h__6_557_);
lean_dec(v_h__5_556_);
lean_dec(v_h__3_554_);
lean_dec(v_h__2_553_);
lean_dec(v_h__1_552_);
v_a_567_ = lean_ctor_get(v_x_551_, 0);
lean_inc_ref(v_a_567_);
v_a_568_ = lean_ctor_get(v_x_551_, 1);
lean_inc_ref(v_a_568_);
lean_dec_ref(v_x_551_);
v___x_569_ = lean_box(v_x_550_);
v___x_570_ = lean_apply_3(v_h__4_555_, v___x_569_, v_a_567_, v_a_568_);
return v___x_570_;
}
case 4:
{
lean_object* v_a_571_; lean_object* v_a_572_; lean_object* v___x_573_; lean_object* v___x_574_; 
lean_dec(v_h__6_557_);
lean_dec(v_h__4_555_);
lean_dec(v_h__3_554_);
lean_dec(v_h__2_553_);
lean_dec(v_h__1_552_);
v_a_571_ = lean_ctor_get(v_x_551_, 0);
lean_inc_ref(v_a_571_);
v_a_572_ = lean_ctor_get(v_x_551_, 1);
lean_inc_ref(v_a_572_);
lean_dec_ref(v_x_551_);
v___x_573_ = lean_box(v_x_550_);
v___x_574_ = lean_apply_3(v_h__5_556_, v___x_573_, v_a_571_, v_a_572_);
return v___x_574_;
}
default: 
{
lean_object* v_a_575_; lean_object* v_a_576_; lean_object* v___x_577_; lean_object* v___x_578_; 
lean_dec(v_h__5_556_);
lean_dec(v_h__4_555_);
lean_dec(v_h__3_554_);
lean_dec(v_h__2_553_);
lean_dec(v_h__1_552_);
v_a_575_ = lean_ctor_get(v_x_551_, 0);
lean_inc_ref(v_a_575_);
v_a_576_ = lean_ctor_get(v_x_551_, 1);
lean_inc_ref(v_a_576_);
lean_dec_ref(v_x_551_);
v___x_577_ = lean_box(v_x_550_);
v___x_578_ = lean_apply_3(v_h__6_557_, v___x_577_, v_a_575_, v_a_576_);
return v___x_578_;
}
}
}
}
LEAN_EXPORT lean_object* lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter___boxed(lean_object* v_motive_579_, lean_object* v_x_580_, lean_object* v_x_581_, lean_object* v_h__1_582_, lean_object* v_h__2_583_, lean_object* v_h__3_584_, lean_object* v_h__4_585_, lean_object* v_h__5_586_, lean_object* v_h__6_587_){
_start:
{
uint8_t v_x_112__boxed_588_; lean_object* v_res_589_; 
v_x_112__boxed_588_ = lean_unbox(v_x_580_);
v_res_589_ = lp_broadlaw__mechanization___private_RewriteSemanticsExpMinusLog_0__BroadLaw_RewriteSemantics_countLogsSigned_match__1_splitter(v_motive_579_, v_x_112__boxed_588_, v_x_581_, v_h__1_582_, v_h__2_583_, v_h__3_584_, v_h__4_585_, v_h__5_586_, v_h__6_587_);
return v_res_589_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Std(uint8_t builtin);
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_broadlaw__mechanization_RewriteSemanticsExpMinusLog(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Std(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
