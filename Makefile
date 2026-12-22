CXX      := clang++
CXXFLAGS := -O3 -std=c++20 -fobjc-arc -Wall -Wextra -Wno-unused-parameter
LDFLAGS  := -framework Foundation -framework Metal

SRCS := src/safetensors.cpp src/engine.mm src/dflash2.mm src/speculative.cpp src/main.mm src/vision.mm src/agent_protocol.cpp
TARGET := qwen4_turbo

.PHONY: all clean verify profile bench

all: $(TARGET) ssd_health

$(TARGET): $(SRCS) $(wildcard src/*.hpp src/*.inc)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(SRCS) -o $(TARGET)

verify: $(TARGET)
	./$(TARGET) --verify

profile: $(TARGET)
	./$(TARGET) --profile

bench: $(TARGET)
	./$(TARGET) --bench

clean:
	rm -f $(TARGET) ssd_health

ssd_health: src/ssd_health.c
	clang -O2 -Wall -Wextra -framework IOKit -framework CoreFoundation $< -o $@
