// Lean compiler output
// Module: CertificateConsistency
// Imports: public import Init public meta import Init public import BroadLawKernel public import EmpiricalCertificateData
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
lean_object* lean_nat_to_int(lean_object*);
lean_object* lean_int_neg(lean_object*);
static const lean_string_object lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 18, .m_capacity = 18, .m_length = 17, .m_data = "synthetic_no_root"};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__0 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__0_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__0_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__1 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__1_value;
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__2;
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__3;
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__4_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__4;
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__5_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__5;
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__6_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__6;
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness;
static const lean_string_object lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__0_value = {.m_header = {.m_rc = 0, .m_cs_sz = 0, .m_other = 0, .m_tag = 249}, .m_size = 19, .m_capacity = 19, .m_length = 18, .m_data = "synthetic_no_layer"};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__0 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__0_value;
static const lean_ctor_object lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__1_value = {.m_header = {.m_rc = 0, .m_cs_sz = sizeof(lean_ctor_object) + sizeof(void*)*1 + 0, .m_other = 1, .m_tag = 1}, .m_objs = {((lean_object*)&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__0_value)}};
static const lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__1 = (const lean_object*)&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__1_value;
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__2_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__2;
static lean_once_cell_t lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__3_once = LEAN_ONCE_CELL_INITIALIZER;
static lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__3;
LEAN_EXPORT lean_object* lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness;
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__2(void){
_start:
{
lean_object* v___x_4_; lean_object* v___x_5_; 
v___x_4_ = lean_unsigned_to_nat(1u);
v___x_5_ = lean_nat_to_int(v___x_4_);
return v___x_5_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__3(void){
_start:
{
lean_object* v___x_6_; lean_object* v___x_7_; 
v___x_6_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__2, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__2_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__2);
v___x_7_ = lean_int_neg(v___x_6_);
return v___x_7_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__4(void){
_start:
{
lean_object* v___x_8_; lean_object* v___x_9_; 
v___x_8_ = lean_unsigned_to_nat(0u);
v___x_9_ = lean_nat_to_int(v___x_8_);
return v___x_9_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__5(void){
_start:
{
lean_object* v___x_10_; lean_object* v___x_11_; lean_object* v___x_12_; 
v___x_10_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__4, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__4);
v___x_11_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__3, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__3_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__3);
v___x_12_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_12_, 0, v___x_11_);
lean_ctor_set(v___x_12_, 1, v___x_10_);
lean_ctor_set(v___x_12_, 2, v___x_10_);
lean_ctor_set(v___x_12_, 3, v___x_10_);
lean_ctor_set(v___x_12_, 4, v___x_10_);
return v___x_12_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__6(void){
_start:
{
lean_object* v___x_13_; lean_object* v___x_14_; uint8_t v___x_15_; lean_object* v___x_16_; 
v___x_13_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__5, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__5_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__5);
v___x_14_ = ((lean_object*)(lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__1));
v___x_15_ = 0;
v___x_16_ = lean_alloc_ctor(0, 2, 2);
lean_ctor_set(v___x_16_, 0, v___x_14_);
lean_ctor_set(v___x_16_, 1, v___x_13_);
lean_ctor_set_uint8(v___x_16_, sizeof(void*)*2, v___x_15_);
lean_ctor_set_uint8(v___x_16_, sizeof(void*)*2 + 1, v___x_15_);
return v___x_16_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness(void){
_start:
{
lean_object* v___x_17_; 
v___x_17_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__6, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__6_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__6);
return v___x_17_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__2(void){
_start:
{
lean_object* v___x_21_; lean_object* v___x_22_; lean_object* v___x_23_; lean_object* v___x_24_; 
v___x_21_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__2, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__2_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__2);
v___x_22_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__4, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__4_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__4);
v___x_23_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__3, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__3_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness___closed__3);
v___x_24_ = lean_alloc_ctor(0, 5, 0);
lean_ctor_set(v___x_24_, 0, v___x_23_);
lean_ctor_set(v___x_24_, 1, v___x_22_);
lean_ctor_set(v___x_24_, 2, v___x_22_);
lean_ctor_set(v___x_24_, 3, v___x_22_);
lean_ctor_set(v___x_24_, 4, v___x_21_);
return v___x_24_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__3(void){
_start:
{
lean_object* v___x_25_; lean_object* v___x_26_; uint8_t v___x_27_; lean_object* v___x_28_; 
v___x_25_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__2, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__2_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__2);
v___x_26_ = ((lean_object*)(lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__1));
v___x_27_ = 1;
v___x_28_ = lean_alloc_ctor(0, 2, 2);
lean_ctor_set(v___x_28_, 0, v___x_26_);
lean_ctor_set(v___x_28_, 1, v___x_25_);
lean_ctor_set_uint8(v___x_28_, sizeof(void*)*2, v___x_27_);
lean_ctor_set_uint8(v___x_28_, sizeof(void*)*2 + 1, v___x_27_);
return v___x_28_;
}
}
static lean_object* _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness(void){
_start:
{
lean_object* v___x_29_; 
v___x_29_ = lean_obj_once(&lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__3, &lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__3_once, _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness___closed__3);
return v___x_29_;
}
}
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_Init(uint8_t builtin);
lean_object* initialize_broadlaw__mechanization_BroadLawKernel(uint8_t builtin);
lean_object* initialize_broadlaw__mechanization_EmpiricalCertificateData(uint8_t builtin);
static bool _G_initialized = false;
LEAN_EXPORT lean_object* initialize_broadlaw__mechanization_CertificateConsistency(uint8_t builtin) {
lean_object * res;
if (_G_initialized) return lean_io_result_mk_ok(lean_box(0));
_G_initialized = true;
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_Init(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_broadlaw__mechanization_BroadLawKernel(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
res = initialize_broadlaw__mechanization_EmpiricalCertificateData(builtin);
if (lean_io_result_is_error(res)) return res;
lean_dec_ref(res);
lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness = _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness();
lean_mark_persistent(lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoRootWitness);
lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness = _init_lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness();
lean_mark_persistent(lp_broadlaw__mechanization_BroadLaw_CertificateConsistency_coreNoLayerWitness);
return lean_io_result_mk_ok(lean_box(0));
}
#ifdef __cplusplus
}
#endif
