# Runs not included in the master table

The only criterion for leaving a run out is that it has no final evaluation (`final.json`). Nothing else is filtered: pilots, smoke tests, LR searches and superseded cells are all in `runs_master.md` with their role.

| family | name | reason | last step | last k_cur | last periodic k* |
|---|---|---|---|---|---|
| p_cont5 | A5_direct_Qwen3-0.6B-Base_pretrained_k128_s0_bf16 | no final.json (running or stopped unfinished) | 15500 | 72 | 48 |
| p_main | A5_direct_Qwen3-1.7B-Base_pretrained_k128_s0_bf16 | crashed (failed.json) | 3000 | 5 | 3 |
| p_pythia | A5_direct_pythia-410m@step36000_pretrained_k128_s1_bf16_lr0.0001 | no final.json (running or stopped unfinished) |  |  |  |
| p_pythia | A5_direct_pythia-410m@step8000_pretrained_k128_s1_bf16_lr0.0001 | no final.json (running or stopped unfinished) | 500 | 2 | 2 |
| probe_retest | echo_s0_k1015 | no final.json (running or stopped unfinished) |  |  |  |
| probe_retest | echo_s0_k84 | no final.json (running or stopped unfinished) |  |  |  |
| probe_retest | echo_s2_k148 | no final.json (running or stopped unfinished) |  |  |  |
| probe_retest | echo_s2_k34 | no final.json (running or stopped unfinished) |  |  |  |
| probe_retest | echo_s2_k38 | no final.json (running or stopped unfinished) |  |  |  |
| probe_retest | echo_s2_k60 | no final.json (running or stopped unfinished) |  |  |  |
| probe_retest | k2048_s1 | no final.json (running or stopped unfinished) |  |  |  |
| blend | s0_Z60+A5_direct_tag_d0_L2d64_h2x32_k8_s0 | defined in configs/strand_b/blend/stage0.yaml, no run directory on disk |  |  |  |
| blend | s0_Z60+A5_direct_notag_d0_L2d64_h2x32_k8_s0 | defined in configs/strand_b/blend/stage0.yaml, no run directory on disk |  |  |  |
| blend | s0_Z60+A5_direct_notag_d2_L2d64_h2x32_k8_s0 | defined in configs/strand_b/blend/stage0.yaml, no run directory on disk |  |  |  |
| blend | s0_Z60+A5_cot_tag_d0_L2d64_h2x32_k8_s0 | defined in configs/strand_b/blend/stage0.yaml, no run directory on disk |  |  |  |
| blend | s0_Z60+A5_cot_echo_tag_d0_L2d64_h2x32_k8_s0 | defined in configs/strand_b/blend/stage0.yaml, no run directory on disk |  |  |  |
| blend | s0_Z60+A5_routed_tag_d0_L2d64_h2x32_k8_s0 | defined in configs/strand_b/blend/stage0.yaml, no run directory on disk |  |  |  |
| blend | s0_Z60+A5_routed_notag_d2_L2d64_h2x32_k8_s0 | defined in configs/strand_b/blend/stage0.yaml, no run directory on disk |  |  |  |
| blend | s0_Z60+S4+A5+PSL27_routed_notag_d2_L2d64_h2x32_k8_s0 | defined in configs/strand_b/blend/stage0.yaml, no run directory on disk |  |  |  |
| blend | s1_blend_L4d128_h2x64_k192_s0 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_blend_L8d128_h2x64_k192_s0 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_blend_L16d128_h2x64_k192_s0 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_single_Z60_L8d128_h2x64_k192_s0 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_blend_L4d128_h2x64_k192_s1 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_blend_L8d128_h2x64_k192_s1 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_blend_L16d128_h2x64_k192_s1 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_single_A5_L8d128_h2x64_k192_s1 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_single_Z60_L8d128_h2x64_k192_s1 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_blend_L4d128_h2x64_k192_s2 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_blend_L8d128_h2x64_k192_s2 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_blend_L16d128_h2x64_k192_s2 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_single_A5_L8d128_h2x64_k192_s2 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s1_single_Z60_L8d128_h2x64_k192_s2 | defined in configs/strand_b/blend/stage1.yaml, no run directory on disk |  |  |  |
| blend | s2_icl_routed_L4d128_h2x64_k128_s0 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_cot_all_L4d128_h2x64_k128_s0 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_icl_routed_L8d128_h2x64_k128_s0 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_cot_all_L8d128_h2x64_k128_s0 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_tagged_routed_L8d128_h2x64_k128_s0 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_ambig_direct_L8d128_h2x64_k128_s0 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_icl_routed_L4d128_h2x64_k128_s1 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_cot_all_L4d128_h2x64_k128_s1 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_icl_routed_L8d128_h2x64_k128_s1 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_cot_all_L8d128_h2x64_k128_s1 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_icl_routed_L4d128_h2x64_k128_s2 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_cot_all_L4d128_h2x64_k128_s2 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_icl_routed_L8d128_h2x64_k128_s2 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s2_cot_all_L8d128_h2x64_k128_s2 | defined in configs/strand_b/blend/stage2.yaml, no run directory on disk |  |  |  |
| blend | s3_blend_init_L8d128_h2x64_k128_s0 | defined in configs/strand_b/blend/stage3.yaml, no run directory on disk |  |  |  |
| blend | s3_z60_init_L8d128_h2x64_k128_s0 | defined in configs/strand_b/blend/stage3.yaml, no run directory on disk |  |  |  |
| blend | s3_a5_init_L8d128_h2x64_k128_s0 | defined in configs/strand_b/blend/stage3.yaml, no run directory on disk |  |  |  |
| blend | s3_blend_init_L8d128_h2x64_k128_s1 | defined in configs/strand_b/blend/stage3.yaml, no run directory on disk |  |  |  |
| blend | s3_z60_init_L8d128_h2x64_k128_s1 | defined in configs/strand_b/blend/stage3.yaml, no run directory on disk |  |  |  |
| blend | s3_a5_init_L8d128_h2x64_k128_s1 | defined in configs/strand_b/blend/stage3.yaml, no run directory on disk |  |  |  |
| blend | s3_blend_init_L8d128_h2x64_k128_s2 | defined in configs/strand_b/blend/stage3.yaml, no run directory on disk |  |  |  |
| blend | s3_z60_init_L8d128_h2x64_k128_s2 | defined in configs/strand_b/blend/stage3.yaml, no run directory on disk |  |  |  |
| blend | s3_a5_init_L8d128_h2x64_k128_s2 | defined in configs/strand_b/blend/stage3.yaml, no run directory on disk |  |  |  |
| p_swap | A5_direct_pythia-410m@step143000_rand_embed_k128_s0_bf16_lr3e-05 | defined in configs/strand_b/r3/pod_swap.yaml, no run directory on disk |  |  |  |
| p_swap | A5_direct_pythia-410m@step143000_rand_blocks_k128_s0_bf16_lr3e-05 | defined in configs/strand_b/r3/pod_swap.yaml, no run directory on disk |  |  |  |
| p_swap | A5_direct_pythia-410m@step143000_rand_embed_k128_s1_bf16_lr3e-05 | defined in configs/strand_b/r3/pod_swap.yaml, no run directory on disk |  |  |  |
| p_swap | A5_direct_pythia-410m@step143000_rand_blocks_k128_s1_bf16_lr3e-05 | defined in configs/strand_b/r3/pod_swap.yaml, no run directory on disk |  |  |  |
| b1_depth_form | A5_direct_L48_d128_rope_k512_s0 | defined in configs/strand_b/remote/b1_depth_form.yaml, not launched: E3 ran as re-planned 28 Nov (lr 1e-3, L8-32, complete 30 Nov); the lr 3e-4 / L48 cells of remote/b1_depth_form.yaml share run names with it |  |  |  |
| b1_depth_form | A5_direct_L48_d128_rope_k512_s1 | defined in configs/strand_b/remote/b1_depth_form.yaml, not launched: E3 ran as re-planned 28 Nov (lr 1e-3, L8-32, complete 30 Nov); the lr 3e-4 / L48 cells of remote/b1_depth_form.yaml share run names with it |  |  |  |
| b1_depth_form | A5_direct_L48_d128_rope_k512_s2 | defined in configs/strand_b/remote/b1_depth_form.yaml, not launched: E3 ran as re-planned 28 Nov (lr 1e-3, L8-32, complete 30 Nov); the lr 3e-4 / L48 cells of remote/b1_depth_form.yaml share run names with it |  |  |  |
| b1_patience4 | PSL27_direct_L2_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L2_d128_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L4_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L4_d128_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L16_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L2_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L2_d128_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L4_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L4_d128_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L8_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L16_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L2_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L2_d128_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L4_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L4_d128_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L8_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L16_d64_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L2_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L2_d128_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L4_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L4_d128_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L16_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L2_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L2_d128_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L4_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L4_d128_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L8_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L16_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L2_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L2_d128_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L4_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L4_d128_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L8_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L16_d64_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L2_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L2_d128_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L4_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L4_d128_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | PSL27_direct_L16_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L2_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L2_d128_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L4_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L4_d128_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L8_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | A5_direct_L16_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L2_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L2_d128_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L4_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L4_d128_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L8_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_patience4 | S4_direct_L16_d64_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_patience4.yaml, not run: the trimmed E5 grid (remote/b1_patience4_trim.yaml) was run instead |  |  |  |
| b1_shapes | A5_direct_L4_d128_h1x128_rope_k128_s0 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h2x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_rope_k128_s0 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h2x128_rope_k128_s0 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h4x32_rope_k128_s0 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h4x64_rope_k128_s0 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h8x16_rope_k128_s0 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h1x128_rope_k128_s1 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h2x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_rope_k128_s1 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h2x128_rope_k128_s1 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h4x32_rope_k128_s1 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h4x64_rope_k128_s1 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h8x16_rope_k128_s1 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h1x128_rope_k128_s2 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h2x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_rope_k128_s2 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h2x128_rope_k128_s2 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h4x32_rope_k128_s2 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h4x64_rope_k128_s2 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |
| b1_shapes | A5_direct_L4_d128_h8x16_rope_k128_s2 | defined in configs/strand_b/remote/b1_shapes.yaml, not run: E1 trimmed to L8 (experiments_plan.md E1, L4 rows cut first) |  |  |  |

**Notes.**

- `p_main/A5_direct_Qwen3-1.7B-Base_pretrained_k128_s0_bf16`: lr 3e-5 (from a near-tied pilot) stalled at k* 3, then crashed on a full volume; superseded by the lr 1e-4 rerun `..._lr0.0001` (configs/strand_b/remote/p_main_b2.yaml)
- `p_cont5/A5_direct_Qwen3-0.6B-Base_pretrained_k128_s0_bf16`: leg 6 of Qwen s0, stopped unfinished on 30 Nov; not used
- `p_pythia/A5_direct_pythia-410m@step8000_pretrained_k128_s1_bf16_lr0.0001`: Pythia seed 1, stopped unfinished on 30 Nov; not used
- `p_pythia/A5_direct_pythia-410m@step36000_pretrained_k128_s1_bf16_lr0.0001`: Pythia seed 1, stopped unfinished on 30 Nov before its first evaluation; not used

## Config audit

Every cell of every grid config under `configs/strand_b` (1332 cells in 118 configs; some configs are splits of others and share cells) was checked for a `final.json`. Cells without one: 125. Stitching and smoke runs are launched by scripts, not grid configs, and are all in the master table.

| config | experiment | cells | without final.json |
|---|---|---|---|
| configs/strand_b/b1_depth_form_local.yaml | b1_depth_form | 2 |  |
| configs/strand_b/b1_depth_form_local_fill.yaml | b1_depth_form | 2 |  |
| configs/strand_b/b1_depth_form_s2_local.yaml | b1_depth_form | 2 |  |
| configs/strand_b/b1_depth_form_s3_local.yaml | b1_depth_form | 1 |  |
| configs/strand_b/b1_dint.yaml | b1_dint | 18 |  |
| configs/strand_b/b1_dint_controls.yaml | b1_dint_controls | 12 |  |
| configs/strand_b/b1_heads.yaml | b1_heads | 18 |  |
| configs/strand_b/b1_loop.yaml | b1_loop | 15 |  |
| configs/strand_b/b1_main.yaml | b1_main | 168 |  |
| configs/strand_b/b1_pilot.yaml | b1_pilot | 12 |  |
| configs/strand_b/b1_pilot_echo.yaml | b1_pilot_echo | 4 |  |
| configs/strand_b/b1_pilot_v2.yaml | b1_pilot_v2 | 8 |  |
| configs/strand_b/b1_pilot_v3.yaml | b1_pilot_v3 | 8 |  |
| configs/strand_b/b1_shapes_l8.yaml | b1_shapes | 14 |  |
| configs/strand_b/b1_size.yaml | b1_size | 17 |  |
| configs/strand_b/b2_seeds_p1.yaml | b2_seeds_p1 | 4 |  |
| configs/strand_b/b2_seeds_p4.yaml | b2_seeds_p4 | 4 |  |
| configs/strand_b/bc6_pilot.yaml | bc6_pilot | 6 |  |
| configs/strand_b/bc6a_strategy_t3.yaml | bc6a_strategy | 21 |  |
| configs/strand_b/blend/stage0.yaml | blend | 8 | s0_Z60+A5_direct_tag_d0_L2d64_h2x32_k8_s0, s0_Z60+A5_direct_notag_d0_L2d64_h2x32_k8_s0, s0_Z60+A5_direct_notag_d2_L2d64_h2x32_k8_s0, s0_Z60+A5_cot_tag_d0_L2d64_h2x32_k8_s0, s0_Z60+A5_cot_echo_tag_d0_L2d64_h2x32_k8_s0, s0_Z60+A5_routed_tag_d0_L2d64_h2x32_k8_s0, s0_Z60+A5_routed_notag_d2_L2d64_h2x32_k8_s0, s0_Z60+S4+A5+PSL27_routed_notag_d2_L2d64_h2x32_k8_s0 |
| configs/strand_b/blend/stage1.yaml | blend | 15 | s1_blend_L4d128_h2x64_k192_s0, s1_blend_L8d128_h2x64_k192_s0, s1_blend_L16d128_h2x64_k192_s0, s1_single_Z60_L8d128_h2x64_k192_s0, s1_blend_L4d128_h2x64_k192_s1, s1_blend_L8d128_h2x64_k192_s1, s1_blend_L16d128_h2x64_k192_s1, s1_single_A5_L8d128_h2x64_k192_s1, s1_single_Z60_L8d128_h2x64_k192_s1, s1_blend_L4d128_h2x64_k192_s2, s1_blend_L8d128_h2x64_k192_s2, s1_blend_L16d128_h2x64_k192_s2, s1_single_A5_L8d128_h2x64_k192_s2, s1_single_Z60_L8d128_h2x64_k192_s2 |
| configs/strand_b/blend/stage2.yaml | blend | 14 | s2_icl_routed_L4d128_h2x64_k128_s0, s2_cot_all_L4d128_h2x64_k128_s0, s2_icl_routed_L8d128_h2x64_k128_s0, s2_cot_all_L8d128_h2x64_k128_s0, s2_tagged_routed_L8d128_h2x64_k128_s0, s2_ambig_direct_L8d128_h2x64_k128_s0, s2_icl_routed_L4d128_h2x64_k128_s1, s2_cot_all_L4d128_h2x64_k128_s1, s2_icl_routed_L8d128_h2x64_k128_s1, s2_cot_all_L8d128_h2x64_k128_s1, s2_icl_routed_L4d128_h2x64_k128_s2, s2_cot_all_L4d128_h2x64_k128_s2, s2_icl_routed_L8d128_h2x64_k128_s2, s2_cot_all_L8d128_h2x64_k128_s2 |
| configs/strand_b/blend/stage3.yaml | blend | 9 | s3_blend_init_L8d128_h2x64_k128_s0, s3_z60_init_L8d128_h2x64_k128_s0, s3_a5_init_L8d128_h2x64_k128_s0, s3_blend_init_L8d128_h2x64_k128_s1, s3_z60_init_L8d128_h2x64_k128_s1, s3_a5_init_L8d128_h2x64_k128_s1, s3_blend_init_L8d128_h2x64_k128_s2, s3_z60_init_L8d128_h2x64_k128_s2, s3_a5_init_L8d128_h2x64_k128_s2 |
| configs/strand_b/format_controls/core_both.yaml | b3_both | 3 |  |
| configs/strand_b/format_controls/core_direct8k.yaml | b3_direct8k | 3 |  |
| configs/strand_b/format_controls/core_formats.yaml | b3_formats | 15 |  |
| configs/strand_b/format_controls/l4_both.yaml | b3_both | 3 |  |
| configs/strand_b/format_controls/l4_nope_formats.yaml | b3_formats | 9 |  |
| configs/strand_b/format_controls/l4_rope_formats.yaml | b3_formats | 9 |  |
| configs/strand_b/format_controls/p4_both.yaml | b3_both_p4 | 3 |  |
| configs/strand_b/format_controls/p4_formats.yaml | b3_formats_p4 | 9 |  |
| configs/strand_b/m1/b2_d64_heads.yaml | b2_d64_heads | 9 |  |
| configs/strand_b/m1/b2_dense_p4.yaml | b2_dense_p4 | 3 |  |
| configs/strand_b/m1/b2_seeds_p1.yaml | b2_seeds_p1 | 4 |  |
| configs/strand_b/m1/b2_seeds_p4.yaml | b2_seeds_p4 | 4 |  |
| configs/strand_b/m1/b3_d64_heads.yaml | b3_d64_heads | 18 |  |
| configs/strand_b/m1/b3_dsweep_s5.yaml | b3_dsweep | 21 |  |
| configs/strand_b/m1/b3_s5_d64_1x.yaml | b3_opsize_s5 | 6 |  |
| configs/strand_b/m1/bc6a_t4_patience4_nope.yaml | bc6a_t4_patience4 | 9 |  |
| configs/strand_b/m1/bc6a_t4_patience4_rope.yaml | bc6a_t4_patience4 | 12 |  |
| configs/strand_b/m1/blend_parity.yaml | blend | 1 |  |
| configs/strand_b/m1/crosstrain.yaml | blend | 6 |  |
| configs/strand_b/r3/dsweep_m4.yaml | b3_dsweep | 42 |  |
| configs/strand_b/r3/dsweep_s4_m4.yaml | b3_dsweep | 21 |  |
| configs/strand_b/r3/l4_copy_rope.yaml | b3_formats_m4 | 6 |  |
| configs/strand_b/r3/loop_variants.yaml | b3_loop | 9 |  |
| configs/strand_b/r3/pod_pythia.yaml | p_pythia | 2 | A5_direct_pythia-410m@step8000_pretrained_k128_s1_bf16_lr0.0001, A5_direct_pythia-410m@step36000_pretrained_k128_s1_bf16_lr0.0001 |
| configs/strand_b/r3/pod_swap.yaml | p_swap | 4 | A5_direct_pythia-410m@step143000_rand_embed_k128_s0_bf16_lr3e-05, A5_direct_pythia-410m@step143000_rand_blocks_k128_s0_bf16_lr3e-05, A5_direct_pythia-410m@step143000_rand_embed_k128_s1_bf16_lr3e-05, A5_direct_pythia-410m@step143000_rand_blocks_k128_s1_bf16_lr3e-05 |
| configs/strand_b/r3/t6_short.yaml | b3_t6_short | 21 |  |
| configs/strand_b/r3/t6_short_pilot.yaml | b3_t6_short | 1 |  |
| configs/strand_b/remote/b1_aspect.yaml | b1_aspect | 8 |  |
| configs/strand_b/remote/b1_cap512_s4.yaml | b1_cap512_s4 | 6 |  |
| configs/strand_b/remote/b1_cot_scaling.yaml | b1_cot_scaling | 18 |  |
| configs/strand_b/remote/b1_cot_scaling_a.yaml | b1_cot_scaling | 9 |  |
| configs/strand_b/remote/b1_cot_scaling_b.yaml | b1_cot_scaling | 9 |  |
| configs/strand_b/remote/b1_cot_scaling_c.yaml | b1_cot_scaling | 3 |  |
| configs/strand_b/remote/b1_cot_scaling_cont.yaml | b1_cot_scaling_cont | 1 |  |
| configs/strand_b/remote/b1_cot_scaling_cont_s2.yaml | b1_cot_scaling_cont | 1 |  |
| configs/strand_b/remote/b1_cot_scaling_nope.yaml | b1_cot_scaling_nope | 6 |  |
| configs/strand_b/remote/b1_cot_uncensored.yaml | b1_cot_uncensored | 6 |  |
| configs/strand_b/remote/b1_dense.yaml | b1_dense | 45 |  |
| configs/strand_b/remote/b1_dense_d512.yaml | b1_dense | 22 |  |
| configs/strand_b/remote/b1_depth.yaml | b1_depth | 6 |  |
| configs/strand_b/remote/b1_depth_form.yaml | b1_depth_form | 9 | A5_direct_L48_d128_rope_k512_s0, A5_direct_L48_d128_rope_k512_s1, A5_direct_L48_d128_rope_k512_s2 |
| configs/strand_b/remote/b1_depth_form_s0_L24_mv.yaml | b1_depth_form | 1 |  |
| configs/strand_b/remote/b1_depth_form_s0_L32_mv.yaml | b1_depth_form | 1 |  |
| configs/strand_b/remote/b1_depth_form_s1_a.yaml | b1_depth_form | 2 |  |
| configs/strand_b/remote/b1_depth_form_s1_b.yaml | b1_depth_form | 2 |  |
| configs/strand_b/remote/b1_depth_form_s1_mv.yaml | b1_depth_form | 1 |  |
| configs/strand_b/remote/b1_groups.yaml | b1_groups | 72 |  |
| configs/strand_b/remote/b1_groups_a5.yaml | b1_groups_a5 | 21 |  |
| configs/strand_b/remote/b1_groups_dint.yaml | b1_groups_dint | 6 |  |
| configs/strand_b/remote/b1_opsize.yaml | b1_opsize | 33 |  |
| configs/strand_b/remote/b1_patience4.yaml | b1_patience4 | 75 | PSL27_direct_L2_d64_h2x32_rope_k128_s0, PSL27_direct_L2_d128_rope_k128_s0, PSL27_direct_L4_d64_h2x32_rope_k128_s0, PSL27_direct_L4_d128_rope_k128_s0, PSL27_direct_L16_d64_h2x32_rope_k128_s0, A5_direct_L2_d64_h2x32_rope_k128_s0, A5_direct_L2_d128_rope_k128_s0, A5_direct_L4_d64_h2x32_rope_k128_s0, A5_direct_L4_d128_rope_k128_s0, A5_direct_L8_d64_h2x32_rope_k128_s0, A5_direct_L16_d64_h2x32_rope_k128_s0, S4_direct_L2_d64_h2x32_rope_k128_s0, S4_direct_L2_d128_rope_k128_s0, S4_direct_L4_d64_h2x32_rope_k128_s0, S4_direct_L4_d128_rope_k128_s0, S4_direct_L8_d64_h2x32_rope_k128_s0, S4_direct_L16_d64_h2x32_rope_k128_s0, PSL27_direct_L2_d64_h2x32_rope_k128_s1, PSL27_direct_L2_d128_rope_k128_s1, PSL27_direct_L4_d64_h2x32_rope_k128_s1, PSL27_direct_L4_d128_rope_k128_s1, PSL27_direct_L16_d64_h2x32_rope_k128_s1, A5_direct_L2_d64_h2x32_rope_k128_s1, A5_direct_L2_d128_rope_k128_s1, A5_direct_L4_d64_h2x32_rope_k128_s1, A5_direct_L4_d128_rope_k128_s1, A5_direct_L8_d64_h2x32_rope_k128_s1, A5_direct_L16_d64_h2x32_rope_k128_s1, S4_direct_L2_d64_h2x32_rope_k128_s1, S4_direct_L2_d128_rope_k128_s1, S4_direct_L4_d64_h2x32_rope_k128_s1, S4_direct_L4_d128_rope_k128_s1, S4_direct_L8_d64_h2x32_rope_k128_s1, S4_direct_L16_d64_h2x32_rope_k128_s1, PSL27_direct_L2_d64_h2x32_rope_k128_s2, PSL27_direct_L2_d128_rope_k128_s2, PSL27_direct_L4_d64_h2x32_rope_k128_s2, PSL27_direct_L4_d128_rope_k128_s2, PSL27_direct_L16_d64_h2x32_rope_k128_s2, A5_direct_L2_d64_h2x32_rope_k128_s2, A5_direct_L2_d128_rope_k128_s2, A5_direct_L4_d64_h2x32_rope_k128_s2, A5_direct_L4_d128_rope_k128_s2, A5_direct_L8_d64_h2x32_rope_k128_s2, A5_direct_L16_d64_h2x32_rope_k128_s2, S4_direct_L2_d64_h2x32_rope_k128_s2, S4_direct_L2_d128_rope_k128_s2, S4_direct_L4_d64_h2x32_rope_k128_s2, S4_direct_L4_d128_rope_k128_s2, S4_direct_L8_d64_h2x32_rope_k128_s2, S4_direct_L16_d64_h2x32_rope_k128_s2 |
| configs/strand_b/remote/b1_patience4_a5_l24.yaml | b1_patience4 | 2 |  |
| configs/strand_b/remote/b1_patience4_rest.yaml | b1_patience4 | 12 |  |
| configs/strand_b/remote/b1_patience4_trim.yaml | b1_patience4 | 24 |  |
| configs/strand_b/remote/b1_precision.yaml | b1_precision | 6 |  |
| configs/strand_b/remote/b1_shapes.yaml | b1_shapes | 63 | A5_direct_L4_d128_h1x128_rope_k128_s0, A5_direct_L4_d128_h2x32_rope_k128_s0, A5_direct_L4_d128_rope_k128_s0, A5_direct_L4_d128_h2x128_rope_k128_s0, A5_direct_L4_d128_h4x32_rope_k128_s0, A5_direct_L4_d128_h4x64_rope_k128_s0, A5_direct_L4_d128_h8x16_rope_k128_s0, A5_direct_L4_d128_h1x128_rope_k128_s1, A5_direct_L4_d128_h2x32_rope_k128_s1, A5_direct_L4_d128_rope_k128_s1, A5_direct_L4_d128_h2x128_rope_k128_s1, A5_direct_L4_d128_h4x32_rope_k128_s1, A5_direct_L4_d128_h4x64_rope_k128_s1, A5_direct_L4_d128_h8x16_rope_k128_s1, A5_direct_L4_d128_h1x128_rope_k128_s2, A5_direct_L4_d128_h2x32_rope_k128_s2, A5_direct_L4_d128_rope_k128_s2, A5_direct_L4_d128_h2x128_rope_k128_s2, A5_direct_L4_d128_h4x32_rope_k128_s2, A5_direct_L4_d128_h4x64_rope_k128_s2, A5_direct_L4_d128_h8x16_rope_k128_s2 |
| configs/strand_b/remote/b1_shapes_l8_s01.yaml | b1_shapes | 28 |  |
| configs/strand_b/remote/b1_shapes_l8_s2.yaml | b1_shapes | 14 |  |
| configs/strand_b/remote/b1_shapes_p4_a.yaml | b1_shapes_p4 | 8 |  |
| configs/strand_b/remote/b1_shapes_p4_b.yaml | b1_shapes_p4 | 4 |  |
| configs/strand_b/remote/bc6a_strategy.yaml | bc6a_strategy | 42 |  |
| configs/strand_b/remote/bc6a_t4_patience4_a.yaml | bc6a_t4_patience4 | 6 |  |
| configs/strand_b/remote/bc6a_t4_patience4_b.yaml | bc6a_t4_patience4 | 6 |  |
| configs/strand_b/remote/bc6c_t6.yaml | bc6c_t6 | 21 |  |
| configs/strand_b/remote/m_dint.yaml | m_dint | 2 |  |
| configs/strand_b/remote/m_shapes.yaml | m_shapes | 6 |  |
| configs/strand_b/remote/p_cont.yaml | p_cont | 1 |  |
| configs/strand_b/remote/p_cont2_s0.yaml | p_cont2 | 1 |  |
| configs/strand_b/remote/p_cont2_s1.yaml | p_cont2 | 1 |  |
| configs/strand_b/remote/p_cont3_s0.yaml | p_cont3 | 1 |  |
| configs/strand_b/remote/p_cont3_s1.yaml | p_cont3 | 1 |  |
| configs/strand_b/remote/p_cont4_s0.yaml | p_cont4 | 1 |  |
| configs/strand_b/remote/p_cont4_s1.yaml | p_cont4 | 1 |  |
| configs/strand_b/remote/p_cont5_s0.yaml | p_cont5 | 1 | A5_direct_Qwen3-0.6B-Base_pretrained_k128_s0_bf16 |
| configs/strand_b/remote/p_cont5_s1.yaml | p_cont5 | 1 |  |
| configs/strand_b/remote/p_cont_s1.yaml | p_cont | 1 |  |
| configs/strand_b/remote/p_dint.yaml | p_dint | 1 |  |
| configs/strand_b/remote/p_lowlr.yaml | p_lowlr | 2 |  |
| configs/strand_b/remote/p_lr_pilot.yaml | p_lr_pilot | 12 |  |
| configs/strand_b/remote/p_lr_pilot_a.yaml | p_lr_pilot | 6 |  |
| configs/strand_b/remote/p_lr_pilot_b.yaml | p_lr_pilot | 6 |  |
| configs/strand_b/remote/p_main.yaml | p_main | 6 | A5_direct_Qwen3-1.7B-Base_pretrained_k128_s0_bf16 |
| configs/strand_b/remote/p_main_a.yaml | p_main | 4 |  |
| configs/strand_b/remote/p_main_b.yaml | p_main | 2 | A5_direct_Qwen3-1.7B-Base_pretrained_k128_s0_bf16 |
| configs/strand_b/remote/p_main_b2.yaml | p_main | 1 |  |
| configs/strand_b/remote/p_main_s1.yaml | p_main | 1 |  |
| configs/strand_b/remote/p_pythia.yaml | p_pythia | 15 |  |
| configs/strand_b/remote/p_pythia_a.yaml | p_pythia | 7 |  |
| configs/strand_b/remote/p_pythia_b.yaml | p_pythia | 8 |  |
| configs/strand_b/remote/p_pythia_end.yaml | p_pythia | 1 |  |
| configs/strand_b/remote/p_pythia_end2.yaml | p_pythia | 1 |  |
| configs/strand_b/remote/p_pythia_s1_a.yaml | p_pythia | 3 | A5_direct_pythia-410m@step8000_pretrained_k128_s1_bf16_lr0.0001 |
| configs/strand_b/remote/p_pythia_s1_b.yaml | p_pythia | 2 | A5_direct_pythia-410m@step36000_pretrained_k128_s1_bf16_lr0.0001 |
| configs/strand_b/remote/p_rand.yaml | p_rand | 1 |  |
| configs/strand_b/remote/p_rand_s1.yaml | p_rand | 1 |  |
