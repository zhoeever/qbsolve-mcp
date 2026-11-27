CC ?= clang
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
