# Movy C runtime (no cmake needed): make && make test
CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -std=c99
UNAME := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  SHARED := libmovy.dylib
  SHFLAGS := -dynamiclib -install_name @rpath/libmovy.dylib
else
  SHARED := libmovy.so
  SHFLAGS := -shared -Wl,-soname,libmovy.so
endif
DB ?= ../../models/Movy-Moves.gguf

all: libmovy.a $(SHARED) movy_walk

libmovy.a: movy.c movy.h
	$(CC) $(CFLAGS) -fPIC -c movy.c -o movy.o
	ar rcs $@ movy.o

$(SHARED): movy.c movy.h
	$(CC) $(CFLAGS) -fPIC -fvisibility=hidden $(SHFLAGS) movy.c -o $@ -lm

movy_walk: examples/walk.c libmovy.a
	$(CC) $(CFLAGS) -I. examples/walk.c libmovy.a -o $@ -lm

movy_test: tests/test_movy.c movy.c movy.h
	$(CC) $(CFLAGS) tests/test_movy.c movy.c -o $@ -lm

test: movy_test movy_walk
	./movy_test $(DB)
	./movy_walk $(DB) > /dev/null

clean:
	rm -f movy.o libmovy.a libmovy.so libmovy.dylib movy_walk movy_test

.PHONY: all test clean
