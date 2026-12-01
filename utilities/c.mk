# Variables to be provided from outside (command line, environment or an including Makefile):
#   COMMON_DIR   Folder containing common files 	(required)
#   GPU_OPT      Offloading flags					(optional)
#   EXT_CFLAGS   Extra compiler flags				(optional)
#   EXT_LDFLAGS  Extra linker flags					(optional)

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

BENCHMARK := $(notdir $(CURDIR))
EXE       := $(BENCHMARK)_acc

SRC     = $(BENCHMARK).c $(COMMON_DIR)/polybench.c
HEADERS = $(BENCHMARK).h $(COMMON_DIR)/polybench.h $(COMMON_DIR)/polybenchUtilFuncts.h

# ---------------------------------------------------------------------------
# Toolchain and flags
# ---------------------------------------------------------------------------

CC       = clang
LD       = ld

OPT      = -O2 -g -fopenmp
INCPATHS = -I. -I$(COMMON_DIR)
CFLAGS   = $(OPT) $(GPU_OPT) $(EXT_CFLAGS)
LDFLAGS  = -lm $(EXT_LDFLAGS)

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

.PHONY: all exe run clean veryclean

all: exe

exe: $(EXE)

# Sources and headers are compiled and linked in a single step
$(EXE): $(SRC) $(HEADERS)
	$(CC) $(CFLAGS) $(INCPATHS) $(SRC) -o $@ $(LDFLAGS)

run: $(EXE)
	./$(EXE)

clean:
	-rm -vf $(EXE) *~
