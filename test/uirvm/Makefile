# The UIR interpreter's testbench. UIRVM_DIR: the uirvm.c (and pacops.c) under test, e.g. an
# optimised copy: make UIRVM_DIR=/path/to/c. CFLAGS may be changed; PACFLAGS may not (the values are
# compared bit for bit, so no contracted multiply-adds). ASM=1: the VM with uir_rows in x86-64 assembly
# (UIR_ASM, uirvm_x64.s; experimental, Linux x86-64). ASM=avx2|avx512, PACKED=4|8: the packed VM (below).
# Clean the build when changing them.

UIRVM_DIR ?= ../../pacrunner/c
CC ?= cc
CFLAGS ?= -O2 -g
PACFLAGS = -std=c99 -ffp-contract=off -Wall -Wextra -Wno-unused-function -I$(UIRVM_DIR) -I.
ASM ?=
PACKED ?=
# MIXED=1: the GPU's mixed precision on the CPU (PAC_MIXED: float planes; plans/uirvm-asm/SPLIT.md)
MIXED ?=
ifeq ($(MIXED),1)
PACFLAGS += -DPAC_MIXED -DPAC_MIXED_CPU
endif
# ARCH: this machine's (uname -m) unless given (a cross build: make ARCH=aarch64 CC=aarch64-linux-gnu-gcc)
ARCH ?= $(shell uname -m)
AARCH64 = $(filter aarch64 arm64,$(ARCH))
# FCMLA=1: the complex product as AArch64's FCMLA computes it (PAC_FCMLA, pacops.h): the C reference of the
# aarch64 assembly VM (branch a64, plans/uirvm-asm/AARCH64.md), which ASM=1 on aarch64 builds with it
FCMLA ?=
ifeq ($(ASM),1)
PACFLAGS += -DUIR_ASM
ifneq ($(AARCH64),)
FCMLA = 1
ASM_OBJ = uirvm_a64.o
else
ASM_OBJ = uirvm_x64.o
endif
endif
ifeq ($(FCMLA),1)
PACFLAGS += -DPAC_FCMLA
endif
# FUSED=1 (with FCMLA): the fused rows (PAC_FUSED, pacops.h: the sums of products as fmla/fmls chains); with
# ASM=neon the packed VM's fused build, its reference PACKED=2 FCMLA=1 FUSED=1 (the scalar VM in C then)
FUSED ?=
ifeq ($(FUSED),1)
PACFLAGS += -DPAC_FUSED
endif
# the packed VM (experimental): ASM=avx2 (4 lanes) or avx512 (8), uirvm_x64_packed.S beside uirvm_x64.s;
# PACKED=4 or 8 alone: the same lanes' path in C (uir_run_lanes on each lane: the reference for --lanes)
# aarch64 (branch a64, AARCH64.md): ASM=neon the packed VM (uirvm_a64_packed.S, 2 lanes, with PAC_FCMLA; its
# reference: PACKED=2 FCMLA=1), MIXED=1 ASM=neon the mixed packed VM (uirvm_a64_mixed.S, 4 lanes; PACKED=4 MIXED=1)
ifeq ($(ASM),neon)
ifeq ($(MIXED),1)
PACKED = 4
ASM_OBJ = uirvm_a64_mixed.o
else
PACKED = 2
FCMLA = 1
PACFLAGS += -DPAC_FCMLA
ASM_OBJ = uirvm_a64.o uirvm_a64_packed.o
endif
PACFLAGS += -DUIR_ASM
endif
ifeq ($(MIXED),1)
# MIXED=1 ASM=avx2|avx512: the mixed packed VM (uirvm_x64_mixed.S), blocks of 8 or 16 points; PACKED=8|16 alone
# its reference in C
ifeq ($(ASM),avx2)
PACKED = 8
endif
ifeq ($(ASM),avx512)
PACKED = 16
endif
else
ifeq ($(ASM),avx2)
PACKED = 4
endif
ifeq ($(ASM),avx512)
PACKED = 8
endif
endif
ifneq ($(PACKED),)
PACFLAGS += -DPAC_UIR_PACKED=$(PACKED)
endif
ifneq ($(filter avx2 avx512,$(ASM)),)
PACFLAGS += -DUIR_ASM
ifeq ($(MIXED),1)
ASM_OBJ = uirvm_x64_mixed.o
else
ASM_OBJ = uirvm_x64.o uirvm_x64_packed.o
endif
endif

all: uirvm_test

vm_unit.o: vm_unit.c tb.h $(UIRVM_DIR)/uirvm.c $(UIRVM_DIR)/uirvm.h $(UIRVM_DIR)/pacops.h
	$(CC) $(CFLAGS) $(PACFLAGS) -c -o $@ vm_unit.c

pacops.o: $(UIRVM_DIR)/pacops.c $(UIRVM_DIR)/pacops.h
	$(CC) $(CFLAGS) $(PACFLAGS) -c -o $@ $(UIRVM_DIR)/pacops.c

uirvm_test.o: uirvm_test.c tb.h $(UIRVM_DIR)/uirvm.h $(UIRVM_DIR)/pacops.h
	$(CC) $(CFLAGS) $(PACFLAGS) -c -o $@ uirvm_test.c

uirvm_x64.o: $(UIRVM_DIR)/uirvm_x64.s
	$(CC) -c -o $@ $<

uirvm_a64.o: $(UIRVM_DIR)/uirvm_a64.S
	$(CC) -c -o $@ $<

# aarch64: PAC_FCMLA's product against fcmla (where the CPU has FCMA) and the fallback without it
fcmla_probe: fcmla_probe.c $(UIRVM_DIR)/pacops.h
	$(CC) $(CFLAGS) $(PACFLAGS) $(if $(filter aarch64,$(ARCH)),-march=armv8.3-a) -o $@ fcmla_probe.c -lm

uirvm_a64_packed.o: $(UIRVM_DIR)/uirvm_a64_packed.S
	$(CC) $(PACFLAGS) -c -o $@ $<

uirvm_a64_mixed.o: $(UIRVM_DIR)/uirvm_a64_mixed.S
	$(CC) -c -o $@ $<

uirvm_x64_packed.o: $(UIRVM_DIR)/uirvm_x64_packed.S
	$(CC) -DLANES=$(PACKED) -c -o $@ $<

uirvm_x64_mixed.o: $(UIRVM_DIR)/uirvm_x64_mixed.S
	$(CC) -DLANES=$(PACKED) -c -o $@ $<

uirvm_test: uirvm_test.o vm_unit.o pacops.o $(ASM_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ -lm

test: uirvm_test
	./uirvm_test

bench: uirvm_test
	./uirvm_test --bench

clean:
	rm -f *.o uirvm_test fcmla_probe

.PHONY: all test bench clean
