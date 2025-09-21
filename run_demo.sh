#!/bin/bash

# Run the multi_stream_inference program with proper library path
echo "Running multi-stream inference demo..."
echo "Commands:"
echo "  1 - Run model 1 inference"
echo "  2 - Run model 2 inference"
echo "  3 - Run model 3 inference"
echo "  q - Quit"
echo ""

# Set library path and run the program
LD_LIBRARY_PATH=./plugin:$LD_LIBRARY_PATH ./bin/multi_stream_inference