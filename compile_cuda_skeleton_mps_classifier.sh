#!/usr/bin/env bash
ENV=/home/digonto/.local/share/mamba/envs/tn-qml-cu13
CUQ_INC=$ENV/lib/python3.11/site-packages/cuquantum/include
CUQ_LIB=$ENV/lib/python3.11/site-packages/cuquantum/lib
CUTENSOR_LIB=$ENV/lib/python3.11/site-packages/cutensor/lib
CUDA13_LIB=/opt/nvidia/hpc_sdk/Linux_x86_64/25.9/cuda/lib64

nvcc -O2 -std=c++17 mps_cutensornet_classifier.cu \
  -I"$CUQ_INC" \
  -L"$CUQ_LIB" \
  -L"$CUTENSOR_LIB" \
  -L"$CUDA13_LIB" \
  -Xlinker -rpath,"$CUTENSOR_LIB:$CUQ_LIB:$CUDA13_LIB" \
  -l:libcutensornet.so.2 \
  -l:libcutensor.so.2 \
  -l:cublas.so.13 \
  -o mps_cutensornet_classifier

  
env -u LD_LIBRARY_PATH \
  LD_LIBRARY_PATH="$CUTENSOR_LIB:$CUQ_LIB:$CUDA13_LIB" \
  ldd ./mps_cutensornet_classifier | egrep "cutensor|cutensornet|cublas|cudart|cuda|nvJitLink"
  ./mps_cutensornet_classifier