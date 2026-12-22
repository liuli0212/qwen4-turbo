CXX      := clang++
CXXFLAGS := -O3 -std=c++20 -fobjc-arc -Wall -Wextra -Wno-unused-parameter
LDFLAGS  := -framework Foundation -framework Metal

SRCS := src/safetensors.cpp src/engine.mm src/dflash2.mm src/main.mm src/vision.mm
TARGET := qwen4_turbo

.PHONY: all clean verify profile bench

all: $(TARGET) ssd_health

$(TARGET): $(SRCS) src/page_store.hpp src/cold_kv.hpp src/kv_growth.hpp src/slot_policy.hpp src/checkpoint.inc src/slot_memory.inc src/engine.hpp src/vision.hpp src/dflash2.hpp src/tool_draft.hpp src/safetensors.hpp src/json_mini.hpp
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
