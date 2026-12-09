CXX ?= g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fPIC -fno-math-errno

all: libcascade_fast.so

libcascade_fast.so: cascade_fast.cpp
	$(CXX) $(CXXFLAGS) -shared -static-libstdc++ -static-libgcc $< -o $@ -lm

clean:
	rm -f libcascade_fast.so

.PHONY: all clean
