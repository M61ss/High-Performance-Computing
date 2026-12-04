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
METRICS := achieved_occupancy,sm_efficiency,warp_execution_efficiency,ipc,\
gld_transactions_per_request,gst_transactions_per_request,\
tex_cache_hit_rate,l2_read_throughput,l2_write_throughput,\
stall_memory_dependency,stall_exec_dependency,stall_sync,flop_sp_efficiency
REPORT	  := $(BENCHMARK)-v$(FILE_V)_report.txt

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
NVCCFLAGS = -O2 -g -lineinfo --ptxas-options=-v --use_fast_math $(ARCH) $(EXT_CFLAGS)
LDFLAGS   = -lm -lg $(EXT_LDFLAGS)

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

.PHONY: all exe run profile clean

all: exe

exe: $(EXE)

$(EXE): $(SRC) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $(INCPATHS) $(SRC) -o $@ $(LDFLAGS)

run: $(EXE)
	./$(EXE)

memcheck:
	cuda-memcheck ./$(EXE)

profile:
	@echo "\n================== POLYBENCH_TIME ==================\n" > $(REPORT)
	./$(EXE) >> $(REPORT)
	@echo "\n================== NVPROF - SUMMARY ==================\n" >> $(REPORT)
	sudo nvprof ./$(EXE) >> $(REPORT) 2>&1
	@echo "\n================== NVPROF - GPU TRACE ==================\n" >> $(REPORT)
	sudo nvprof --print-gpu-trace ./$(EXE) >> $(REPORT) 2>&1
	@echo "\n================== NVPROF - METRICS ==================\n" >> $(REPORT)
	sudo nvprof --metrics sm_efficiency,achieved_occupancy,ipc,flop_sp_efficiency,gld_efficiency,gst_efficiency,gld_transactions_per_request,gst_transactions_per_request,l2_read_throughput,l2_write_throughput,stall_memory_dependency,stall_sync,stall_exec_dependency ./$(EXE) >> $(REPORT) 2>&1

clean:
	-rm -vf $(BENCHMARK)-v*_acc *~