# Choose the version you want to compile using the FILE_V variable:
#   make FILE_V=<n>         builds <benchmark>-v<n>.cu into <benchmark>-v<n>_acc
# Optional variables:
#   ARCH         GPU architecture (default: -arch=sm_53)
#   EXT_CFLAGS   Extra compiler flags
#   EXT_LDFLAGS  Extra linker flags

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

COMMON_DIR = ../../common

BENCHMARK := $(notdir $(CURDIR))
EXE       := $(BENCHMARK)-v$(FILE_V)_acc

SRC     = $(BENCHMARK)-v$(FILE_V).cu $(COMMON_DIR)/polybench.c
HEADERS = $(BENCHMARK).h $(COMMON_DIR)/polybench.h $(COMMON_DIR)/polybenchUtilFuncts.h

# FILE_V is required by every target except clean
ifeq ($(strip $(FILE_V)),)
ifneq ($(filter-out clean,$(or $(MAKECMDGOALS),all)),)
$(error FILE_V is not set: use e.g. "make FILE_V=1")
endif
endif

# ---------------------------------------------------------------------------
# Toolchain and flags
# ---------------------------------------------------------------------------

NVCC = nvcc

ARCH ?= -arch=sm_53

INCPATHS  = -I. -I$(COMMON_DIR)
NVCCFLAGS = -O2 -g -lineinfo -Xcompiler -fopenmp --ptxas-options=-v --use_fast_math $(ARCH) $(EXT_CFLAGS)
LDFLAGS   = -lm -lgomp $(EXT_LDFLAGS)

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

.PHONY: all exe run clean

all: exe

exe: $(EXE)

$(EXE): $(SRC) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $(INCPATHS) $(SRC) -o $@ $(LDFLAGS)

run: $(EXE)
	./$(EXE)

clean:
	-rm -vf $(BENCHMARK)-v*_acc *~