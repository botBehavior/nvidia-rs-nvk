# SPDX-License-Identifier: MIT
CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra
VK_CFLAGS ?=
VK_LDFLAGS ?= -lvulkan
GLSLANG ?= glslangValidator

DRM_BINS := nvk_async_sched_test nvk_sparse_vmbind_test nvk_prime_probe nvk_v050_torture nvk_bind_overlap_test nvk_bind_cost_bench nvk_compute_preempt_test
VK_BINS  := nvk_vulkan_smoke nvk_sparse_unbind_test nvk_irq_lat_bench nvk_p2p_shader_test nvk_p2p_bw_bench
SPVS     := shaders/p2p_write.spv shaders/p2p_read.spv shaders/p2p_bw.spv

.PHONY: all drm vulkan shaders clean

all: drm vulkan shaders

drm: $(DRM_BINS)

vulkan: $(VK_BINS)

shaders: $(SPVS)

nvk_async_sched_test: nvk_async_sched_test.c
	$(CC) $(CFLAGS) $< -o $@

nvk_sparse_vmbind_test: nvk_sparse_vmbind_test.c
	$(CC) $(CFLAGS) $< -o $@

nvk_prime_probe: nvk_prime_probe.c
	$(CC) $(CFLAGS) $< -o $@

nvk_v050_torture: nvk_v050_torture.c
	$(CC) $(CFLAGS) $< -o $@

nvk_bind_overlap_test: nvk_bind_overlap_test.c
	$(CC) $(CFLAGS) $< -lpthread -o $@

nvk_bind_cost_bench: nvk_bind_cost_bench.c
	$(CC) $(CFLAGS) $< -o $@

nvk_compute_preempt_test: nvk_compute_preempt_test.c
	$(CC) $(CFLAGS) $< -o $@

nvk_vulkan_smoke: nvk_vulkan_smoke.c
	$(CC) $(CFLAGS) $(VK_CFLAGS) $< -ldl -lm -o $@

nvk_sparse_unbind_test: nvk_sparse_unbind_test.c
	$(CC) $(CFLAGS) $(VK_CFLAGS) $< $(VK_LDFLAGS) -o $@

nvk_irq_lat_bench: nvk_irq_lat_bench.c
	$(CC) $(CFLAGS) $(VK_CFLAGS) $< $(VK_LDFLAGS) -o $@

nvk_p2p_shader_test: nvk_p2p_shader_test.c
	$(CC) $(CFLAGS) $(VK_CFLAGS) $< $(VK_LDFLAGS) -o $@

nvk_p2p_bw_bench: nvk_p2p_bw_bench.c
	$(CC) $(CFLAGS) $(VK_CFLAGS) $< $(VK_LDFLAGS) -o $@

shaders/%.spv: shaders/%.comp
	$(GLSLANG) -V $< -o $@

clean:
	rm -f $(DRM_BINS) $(VK_BINS) $(SPVS)
