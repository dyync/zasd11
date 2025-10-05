#!/bin/bash

# Build the Docker image
docker build -t trellis-app .

# Run the container
docker run -it --gpus all -p 7860:7860 --rm trellis-app