# The UIR interpreter's testbench. UIRVM_DIR: the uirvm.c (and pacops.c) under test, e.g. an
# optimised copy: make UIRVM_DIR=/path/to/c. CFLAGS may be changed; PACFLAGS may not (the values are
# compared bit for bit, so no contracted multiply-adds). ASM=1: the VM with uir_rows in x86-64 assembly
# (UIR_ASM, uirvm_x64.s; experimental, Linux x86-64).

UIRVM_DIR ?= ../../pacrunner/c
CC ?= cc
CFLAGS ?= -O2 -g
PACFLAGS = -std=c99 -ffp-contract=off -Wall -Wextra -Wno-unused-function -I$(UIRVM_DIR) -I.
ASM ?=
ifeq ($(ASM),1)
PACFLAGS += -DUIR_ASM
ASM_OBJ = uirvm_x64.o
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

uirvm_test: uirvm_test.o vm_unit.o pacops.o $(ASM_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ -lm

test: uirvm_test
	./uirvm_test

bench: uirvm_test
	./uirvm_test --bench

clean:
	rm -f *.o uirvm_test

.PHONY: all test bench clean
