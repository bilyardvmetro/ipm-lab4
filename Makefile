CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20 -pthread

TARGET := path_tracer
SOURCES := main.cpp scene.cpp scene_loader.cpp renderer.cpp json_utils.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCES)
	$(CXX) $(CXXFLAGS) $(SOURCES) -o $(TARGET)

clean:
	rm -f $(TARGET)
