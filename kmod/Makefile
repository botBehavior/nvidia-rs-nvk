# SPDX-License-Identifier: MIT OR GPL-2.0-only
KVER ?= $(shell uname -r)
KDIR ?= /lib/modules/$(KVER)/build
NV_RS_SRC ?=
NV_RS_SYMVERS ?= $(abspath $(NV_RS_SRC)/kernel-open/Module.symvers)

.PHONY: all clean

all:
	@test -n "$(NV_RS_SRC)" || { echo "Usage: make NV_RS_SRC=/path/to/nvdriver [LLVM=1]" >&2; exit 2; }
	@test -f "$(NV_RS_SYMVERS)" || { echo "Missing $(NV_RS_SYMVERS) (build nvidia_rs.ko first)" >&2; exit 2; }
	$(MAKE) -C $(KDIR) M=$(CURDIR) NV_RS_SRC=$(abspath $(NV_RS_SRC)) KBUILD_EXTRA_SYMBOLS=$(NV_RS_SYMVERS) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
