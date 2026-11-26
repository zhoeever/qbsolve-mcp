CC ?= clang
CFLAGS ?= -O2 -march=native -fopenmp -Wall -Wextra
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
