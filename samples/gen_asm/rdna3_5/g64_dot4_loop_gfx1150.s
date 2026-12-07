.text
.Lbegin:
.globl g64_dot4_loop_gfx1150
.p2align 8
.type g64_dot4_loop_gfx1150,@function
.file	0 "/mnt/d/ops/superassembler/SuperAssembler/superasm" "kernel.py"
.loc	0 47 8
  g64_dot4_loop_gfx1150:// /mnt/d/ops/superassembler/SuperAssembler/superasm/kernel.py:47
.file	1 "/mnt/d/ops/superassembler/SuperAssembler/samples/rdna3_5" "g64_dot4_fragment.py"
.loc	1 189 4
  s_load_dwordx4 s[4:7], s[0:1], 0x0
.loc	1 190 4
  s_load_dwordx4 s[8:11], s[0:1], 0x10
.loc	1 192 8
  s_load_dwordx4 s[12:15], s[0:1], 0x20
.loc	1 201 4
  s_mul_i32 s3, s2, 0x800
.loc	1 203 8
  s_mul_i32 s16, s2, 0x80
.loc	1 204 4
  v_lshlrev_b32_e64 v1, 6, v0
.loc	1 205 4
  v_lshlrev_b32_e64 v2, 2, v0
.loc	1 206 4
  v_mov_b32_e64 v3, 0
.loc	1 208 4
  s_waitcnt lgkmcnt(0)
.loc	1 97 4
  buffer_load_b128 v[4:7], v1, s[4:7], s3 offen offset:0
.loc	1 97 4
  buffer_load_b128 v[20:23], v1, s[8:11], s3 offen offset:0
.loc	1 97 4
  buffer_load_b128 v[8:11], v1, s[4:7], s3 offen offset:16
.loc	1 97 4
  buffer_load_b128 v[24:27], v1, s[8:11], s3 offen offset:16
.loc	1 97 4
  buffer_load_b128 v[12:15], v1, s[4:7], s3 offen offset:32
.loc	1 97 4
  buffer_load_b128 v[28:31], v1, s[8:11], s3 offen offset:32
.loc	1 97 4
  buffer_load_b128 v[16:19], v1, s[4:7], s3 offen offset:48
.loc	1 97 4
  buffer_load_b128 v[32:35], v1, s[8:11], s3 offen offset:48
.loc	1 233 12
  s_waitcnt vmcnt(6)
.loc	1 235 16
  v_dot4_i32_i8 v3, v4, v20, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v5, v21, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v6, v22, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v7, v23, v3
.loc	1 233 12
  s_waitcnt vmcnt(4)
.loc	1 235 16
  v_dot4_i32_i8 v3, v8, v24, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v9, v25, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v10, v26, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v11, v27, v3
.loc	1 233 12
  s_waitcnt vmcnt(2)
.loc	1 235 16
  v_dot4_i32_i8 v3, v12, v28, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v13, v29, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v14, v30, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v15, v31, v3
.loc	1 233 12
  s_waitcnt vmcnt(0)
.loc	1 235 16
  v_dot4_i32_i8 v3, v16, v32, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v17, v33, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v18, v34, v3
.loc	1 235 16
  v_dot4_i32_i8 v3, v19, v35, v3
.loc	1 238 4
  ds_store_b32 v2, v3 offset:0
.loc	1 239 4
  s_waitcnt lgkmcnt(0)
.loc	1 240 4
  s_barrier
.loc	1 245 12
  ds_load_b32 v0, v2 offset:0
.loc	1 246 12
  s_waitcnt lgkmcnt(0)
.loc	1 128 4
  buffer_store_b32 v0, v2, s[12:15], s16 offen glc slc dlc
.loc	1 260 4
  s_endpgm
.Lfunc_end_g64_dot4_loop_gfx1150:
.size g64_dot4_loop_gfx1150, .Lfunc_end_g64_dot4_loop_gfx1150 - g64_dot4_loop_gfx1150
.Lend:
.rodata
.p2align 6
.amdhsa_kernel g64_dot4_loop_gfx1150
  .amdhsa_next_free_sgpr 17
  .amdhsa_next_free_vgpr 36
  .amdhsa_group_segment_fixed_size 128
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 0
  .amdhsa_system_sgpr_workgroup_id_z 0
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_wavefront_size32 1
.end_amdhsa_kernel
.rodata
.p2align 6
.amdgpu_metadata
amdhsa.version:
- 1
- 0
amdhsa.kernels:
- .name: 'g64_dot4_loop_gfx1150'
  .symbol: g64_dot4_loop_gfx1150.kd
  .kernarg_segment_size: 48
  .group_segment_fixed_size: 128
  .private_segment_fixed_size: 0
  .kernarg_segment_align: 4
  .wavefront_size: 32
  .sgpr_count: 17
  .vgpr_count: 36
  .agpr_count: 0
  .max_flat_workgroup_size: 32
  .args:
  - .name: 'a'
    .size: 16
    .value_kind: by_value
    .offset: 0
  - .name: 'b'
    .size: 16
    .value_kind: by_value
    .offset: 16
  - .name: 'c'
    .size: 16
    .value_kind: by_value
    .offset: 32
.end_amdgpu_metadata
.section .debug_abbrev,"",@progbits
.byte  1
.byte  17
.byte  1
.byte  16
.byte  23
.byte  17
.byte  27
.byte  18
.byte  6
.byte  115
.byte  23
.byte  3
.byte  8
.byte  27
.byte  8
.byte  37
.byte  8
.byte  19
.byte  11
.byte  0
.byte  0
.byte  2
.byte  46
.byte  0
.byte  3
.byte  8
.byte  17
.byte  1
.byte  18
.byte  6
.byte  0
.byte  0
.byte  0
.section .debug_info,"",@progbits
.long  .Ldebug_info_end-.Ldebug_info_start
.Ldebug_info_start:
  .short 5
  .byte  1
  .byte  8
  .long  .debug_abbrev
  .byte  1
  .long  .Lline_table_start
  .byte  0
  .long  .Lend-.Lbegin
  .long  .Laddr_table_base
  .asciz "g64_dot4_fragment.py"
  .asciz "/mnt/d/ops/superassembler/SuperAssembler/samples/rdna3_5"
  .asciz "ROCmSuperAssembler"
  .byte  20
  .byte  2
  .asciz "g64_dot4_loop_gfx1150"
  .quad g64_dot4_loop_gfx1150
  .long .Lfunc_end_g64_dot4_loop_gfx1150 - g64_dot4_loop_gfx1150
  .byte  0
.Ldebug_info_end:
.section .debug_addr,"",@progbits
.long  .Ldebug_addr_end-.Ldebug_addr_start
.Ldebug_addr_start:
  .short  5
  .byte  8
  .byte  0
.Laddr_table_base:
  .quad .Lbegin
.Ldebug_addr_end:
.section .debug_line,"",@progbits
.Lline_table_start:
