set -x
echo "CUQUANTUM_ROOT=$CUQUANTUM_ROOT"
echo "CUTENSOR_ROOT=$CUTENSOR_ROOT"
echo "CONDA_PREFIX=$CONDA_PREFIX"

find "${CUQUANTUM_ROOT:-/nonexistent}" -name cutensornet.h 2>/dev/null
find "${CONDA_PREFIX:-/nonexistent}" -name cutensornet.h 2>/dev/null
find /usr /opt -name cutensornet.h 2>/dev/null | head -20
find /usr /opt "${CONDA_PREFIX:-/nonexistent}" -name "libcutensornet.so*" 2>/dev/null | head -20
find /usr /opt "${CONDA_PREFIX:-/nonexistent}" -name "libcutensor.so*" 2>/dev/null | head -20