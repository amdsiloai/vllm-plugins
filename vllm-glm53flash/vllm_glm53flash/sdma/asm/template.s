// Kernel harness template for raw gfx950 asm kernels. Filled in by harness.py.
//
// Register contract
//   s[0:1]    kernarg ptr            s2   workgroup id x     s3 harness scratch
//   s[4:69]   free for PRE/BODY/POST
//   s[70:71]  out (record buffer)    s[72:79] buf0..buf3 (s[72:73], s[74:75], ...)
//   s[80:83]  param0..param3 (u32)   s84  wave index in WG  s85 global record index
//   s[86:99]  harness-owned: timestamps, hwregs. s99 = "user" dword, stored in the record.
//   v0        workitem id x on entry. All VGPRs/AGPRs are free for the body;
//             the harness clobbers v[0:16] after POST.
//
// Record layout, 16 dwords per wave, indexed by wg*WAVES + wave:
//   0-1 t0 memtime   2-3 t1 memtime   4-5 rt0 memrealtime   6-7 rt1 memrealtime
//   8 HW_ID  9 XCC_ID  10 GPR_ALLOC  11 LDS_ALLOC  12 IB_STS(after body)
//   13 wg id  14 wave in wg  15 user (s99)

.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl {{NAME}}
.p2align 8
.type {{NAME}},@function
{{NAME}}:
  s_load_dwordx2 s[70:71], s[0:1], 0x0
  s_load_dwordx8 s[72:79], s[0:1], 0x8
  s_load_dwordx4 s[80:83], s[0:1], 0x28
  v_readfirstlane_b32 s84, v0
  s_lshr_b32 s84, s84, 6
  s_mul_i32 s85, s2, {{WAVES}}
  s_add_u32 s85, s85, s84
  s_getreg_b32 s94, hwreg(HW_REG_HW_ID)
  s_getreg_b32 s95, hwreg(HW_REG_XCC_ID)
  s_getreg_b32 s96, hwreg(HW_REG_GPR_ALLOC)
  s_getreg_b32 s97, hwreg(HW_REG_LDS_ALLOC)
  s_mov_b32 s99, 0
  s_waitcnt lgkmcnt(0)

// ---- PRE (untimed) ----
{{PRE}}
// ---- end PRE ----

  s_memrealtime s[90:91]
  s_memtime s[86:87]
  s_waitcnt lgkmcnt(0)

// ---- BODY (timed) ----
{{BODY}}
// ---- end BODY ----

  s_memtime s[88:89]
  s_memrealtime s[92:93]
  s_getreg_b32 s98, hwreg(HW_REG_IB_STS)
  s_waitcnt lgkmcnt(0)

// ---- POST (untimed) ----
{{POST}}
// ---- end POST ----

  s_mov_b64 exec, 1
  s_lshl_b32 s3, s85, 6
  v_mov_b32 v16, s3
  v_mov_b32 v0, s86
  v_mov_b32 v1, s87
  v_mov_b32 v2, s88
  v_mov_b32 v3, s89
  v_mov_b32 v4, s90
  v_mov_b32 v5, s91
  v_mov_b32 v6, s92
  v_mov_b32 v7, s93
  v_mov_b32 v8, s94
  v_mov_b32 v9, s95
  v_mov_b32 v10, s96
  v_mov_b32 v11, s97
  v_mov_b32 v12, s98
  v_mov_b32 v13, s2
  v_mov_b32 v14, s84
  v_mov_b32 v15, s99
  global_store_dwordx4 v16, v[0:3], s[70:71] offset:0
  global_store_dwordx4 v16, v[4:7], s[70:71] offset:16
  global_store_dwordx4 v16, v[8:11], s[70:71] offset:32
  global_store_dwordx4 v16, v[12:15], s[70:71] offset:48
  s_waitcnt vmcnt(0)
  s_endpgm
.Lfunc_end:
.size {{NAME}}, .Lfunc_end-{{NAME}}

.rodata
.p2align 6
.amdhsa_kernel {{NAME}}
  .amdhsa_group_segment_fixed_size {{LDS}}
  .amdhsa_kernarg_size 64
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_next_free_vgpr {{NEXT_FREE_VGPR}}
  .amdhsa_accum_offset {{ACCUM_OFFSET}}
  .amdhsa_next_free_sgpr 100
  .amdhsa_reserve_vcc 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name: {{NAME}}
    .symbol: {{NAME}}.kd
    .kernarg_segment_size: 64
    .kernarg_segment_align: 8
    .group_segment_fixed_size: {{LDS}}
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: 102
    .vgpr_count: {{NEXT_FREE_VGPR}}
    .agpr_count: {{AGPRS}}
    .max_flat_workgroup_size: 1024
    .args:
      - { .name: out,    .size: 8, .offset: 0,  .value_kind: global_buffer, .address_space: global }
      - { .name: buf0,   .size: 8, .offset: 8,  .value_kind: global_buffer, .address_space: global }
      - { .name: buf1,   .size: 8, .offset: 16, .value_kind: global_buffer, .address_space: global }
      - { .name: buf2,   .size: 8, .offset: 24, .value_kind: global_buffer, .address_space: global }
      - { .name: buf3,   .size: 8, .offset: 32, .value_kind: global_buffer, .address_space: global }
      - { .name: param0, .size: 4, .offset: 40, .value_kind: by_value }
      - { .name: param1, .size: 4, .offset: 44, .value_kind: by_value }
      - { .name: param2, .size: 4, .offset: 48, .value_kind: by_value }
      - { .name: param3, .size: 4, .offset: 52, .value_kind: by_value }
...
.end_amdgpu_metadata
