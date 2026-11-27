# NOTE: the old `CC ?= clang` never fired on its own: GNU make always predefines CC=cc with
# origin "default", and ?= only assigns to *undefined* variables, so every plain `make` was
# silently built with cc. Override by origin instead, keep clang (the tested compiler) when it
# exists, fall back to cc where it does not, and never touch an explicit `make CC=...` / `CC=... make`.
ifeq ($(origin CC),default)
CC := $(shell command -v clang >/dev/null 2>&1 && echo clang || echo cc)
endif
# -Werror: the tree is warning-free, keep it that way.
# -march=native is a local-build default; override it for portable/distributed
# binaries, e.g.  make CFLAGS="-O2 -fopenmp -Wall -Wextra -Werror"
CFLAGS ?= -O2 -march=native -fopenmp -Wall -Wextra -Werror
LDFLAGS ?= -lm

TARGET = qbsolve

all: $(TARGET)

$(TARGET): qbsolve.c
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

test: $(TARGET)
	./$(TARGET) selftest
	./$(TARGET) jsonselftest

clean:
	rm -f $(TARGET)

.PHONY: all test clean
