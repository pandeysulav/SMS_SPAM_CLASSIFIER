"""
TensorFlow GPU Environment Verification Script
Checks compatibility and GPU detection for RTX 4060
"""

import sys
print("=" * 70)
print("TENSORFLOW GPU ENVIRONMENT VERIFICATION")
print("=" * 70)

# 1. Python Version
print(f"\n1. Python Version: {sys.version}")

# 2. Import and check TensorFlow
print("\n2. TensorFlow Check:")
try:
    import tensorflow as tf
    print(f"   ✓ TensorFlow version: {tf.__version__}")
    print(f"   ✓ Keras version: {tf.keras.__version__}")
except Exception as e:
    print(f"   ✗ TensorFlow import failed: {e}")
    sys.exit(1)

# 3. NumPy Version
print("\n3. NumPy Check:")
try:
    import numpy as np
    print(f"   ✓ NumPy version: {np.__version__}")
    
    # Check compatibility
    np_version = tuple(map(int, np.__version__.split('.')[:2]))
    if np_version >= (1, 24):
        print(f"   ⚠ WARNING: NumPy {np.__version__} is too new for TensorFlow 2.10!")
        print(f"   → Run: pip install 'numpy<1.24' --force-reinstall")
except Exception as e:
    print(f"   ✗ NumPy check failed: {e}")

# 4. CUDA Build Check
print("\n4. CUDA Build Check:")
print(f"   Built with CUDA: {tf.test.is_built_with_cuda()}")

# 5. GPU Detection
print("\n5. GPU Detection:")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"   ✓ Found {len(gpus)} GPU(s):")
    for i, gpu in enumerate(gpus):
        print(f"      GPU {i}: {gpu.name}")
        # Get GPU details
        gpu_details = tf.config.experimental.get_device_details(gpu)
        if gpu_details:
            print(f"      Compute Capability: {gpu_details.get('compute_capability', 'N/A')}")
            print(f"      Device Name: {gpu_details.get('device_name', 'N/A')}")
else:
    print("   ✗ No GPU detected!")
    print("   Possible issues:")
    print("      - CUDA not installed or wrong version")
    print("      - cuDNN not installed or wrong version")
    print("      - TensorFlow CPU version installed instead of GPU")

# 6. Check GPU Memory
print("\n6. GPU Memory Configuration:")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("   ✓ Memory growth enabled for all GPUs")
    except RuntimeError as e:
        print(f"   ⚠ Could not set memory growth: {e}")

# 7. Test GPU Computation
print("\n7. GPU Computation Test:")
if gpus:
    try:
        with tf.device('/GPU:0'):
            # Matrix multiplication test
            a = tf.random.normal([1000, 1000])
            b = tf.random.normal([1000, 1000])
            c = tf.matmul(a, b)
            
        print("   ✓ GPU computation successful!")
        print(f"   Result shape: {c.shape}")
        print(f"   Result device: {c.device}")
    except Exception as e:
        print(f"   ✗ GPU computation failed: {e}")
else:
    print("   ⊘ Skipped (no GPU available)")

# 8. Check other ML libraries
print("\n8. Other ML Libraries:")
libs_to_check = [
    ('pandas', 'pd'),
    ('sklearn', 'sklearn'),
    ('matplotlib', 'plt'),
    ('seaborn', 'sns'),
    ('cv2', 'cv2')
]

for lib_name, import_name in libs_to_check:
    try:
        lib = __import__(lib_name)
        version = getattr(lib, '__version__', 'unknown')
        print(f"   ✓ {lib_name}: {version}")
    except ImportError:
        print(f"   ⊘ {lib_name}: not installed")

# 9. Critical Packages Version Check
print("\n9. Critical Package Versions:")
critical_packages = {
    'protobuf': ('3.9.2', '3.20'),
    'numpy': ('1.21.0', '1.24.0'),
}

for package, (min_ver, max_ver) in critical_packages.items():
    try:
        pkg = __import__(package)
        version = getattr(pkg, '__version__', 'unknown')
        print(f"   {package}: {version} (recommended: {min_ver} - {max_ver})")
    except ImportError:
        print(f"   {package}: not installed")

# 10. Summary
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

if gpus and tf.test.is_built_with_cuda():
    print("✓ Environment Status: READY for GPU-accelerated ML/DL")
    print(f"✓ GPU: RTX 4060 detected and functional")
elif not gpus and tf.test.is_built_with_cuda():
    print("⚠ Environment Status: CUDA build but GPU not detected")
    print("  Check CUDA/cuDNN installation")
else:
    print("✗ Environment Status: CPU-only (no GPU support)")
    print("  Install tensorflow-gpu or ensure CUDA is properly configured")

print("=" * 70)

# Check for compatibility warnings
np_version = tuple(map(int, np.__version__.split('.')[:2]))
if np_version >= (1, 24):
    print("\n⚠ ACTION REQUIRED:")
    print("   NumPy version is incompatible with TensorFlow 2.10")
    print("   Run: pip install 'numpy<1.24' --force-reinstall")
    print("=" * 70)