# Makefile for test_vp (CMake와 동일 구성)
# OpenCV 4, C11, C++17

CXX       := g++
CC        := gcc
TARGET    := test_vp
BUILD     := build

# OpenCV 4 (pkg-config)
OPENCV_PKG ?= opencv4
CV_CFLAGS  := $(shell pkg-config --cflags $(OPENCV_PKG))
CV_LIBS    := $(shell pkg-config --libs $(OPENCV_PKG))

# 소스 (VPE: ieve_vpe_model.c, 가중치는 ieve_vpe_weights.h에 포함)
C_SRCS    := ieve_vpe_model.c
CXX_SRCS  := test_vp.cpp
OBJS      := $(C_SRCS:%.c=$(BUILD)/%.o) $(CXX_SRCS:%.cpp=$(BUILD)/%.o)

# 플래그
CFLAGS    := -std=c11 -Wall -O2 -I. $(CV_CFLAGS)
CXXFLAGS  := -std=c++17 -Wall -O2 -I. $(CV_CFLAGS)
LDFLAGS   := $(CV_LIBS) -lm

.PHONY: all build clean dirs run

all: build run

build: dirs $(BUILD)/$(TARGET)
	@mkdir -p $(BUILD)/src $(BUILD)/result
	@echo "빌드 완료: $(BUILD)/$(TARGET)"

dirs:
	@mkdir -p $(BUILD)

$(BUILD)/$(TARGET): $(OBJS)
	$(CXX) -o $@ $^ $(LDFLAGS)

$(BUILD)/%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD)/%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

clean:
	rm -rf $(BUILD)

run: build
	./$(BUILD)/$(TARGET)
