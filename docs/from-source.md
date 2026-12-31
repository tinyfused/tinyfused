# Install from source

Clone the repository, then follow the [Python](#python) or [JavaScript](#javascript) steps from its root.

```sh
git clone https://github.com/tinyfused/tinyfused.git
cd tinyfused
```

## Python

Create an environment and choose **one** backend. The install builds its native libraries from `native/` and installs the runtime and Python entry point alongside them.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

### NVIDIA CUDA · Linux

Use Linux with glibc and `g++`. Set the header path explicitly so the isolated build can find the CUDA 12 packages in your environment. Running inference requires a [compatible NVIDIA driver](../packages/tinyfused-cuda/DETAILS.md#build).

```sh
python -m pip install -r native/cuda/requirements.txt
export CUDA_NV_ROOT="$(python -c '
from importlib.metadata import distribution
print(distribution("nvidia-cuda-runtime-cu12").locate_file("nvidia"))
')"
python -m pip install ./runtime ./meta ./packages/tinyfused-cuda
```

### Apple Metal · macOS

Use an arm64 Python on Apple Silicon. Install Xcode or its Command Line Tools with the macOS 26 SDK or newer. The first command prints the SDK version.

```sh
xcrun --sdk macosx --show-sdk-version
python -m pip install ./runtime ./meta ./packages/tinyfused-metal
```

### Check the install

```sh
python -m pip check
python -m tinyfused doctor
```

Check the backend and device in the report. Install your usual model library in the same environment, then add `import tinyfused.auto` before its imports. [Check which calls ran on the GPU](getting-started.md#2-know-when-a-call-is-accelerated).

## JavaScript

Use Node.js 24 and npm. From the repository root, build the loader and the adapter for your app. For Transformers.js run the following commands.

```sh
mkdir -p build
out="$(mktemp -d "$PWD/build/npm.XXXXXXXX")"
(cd packages/tinyfused-js && npm pack --pack-destination "$out")
(cd blocks/transformers-js && npm pack --pack-destination "$out")
```

In the same shell, switch to your app directory and install the archives alongside the original library.

```sh
npm install --save-exact "$out"/tinyfused-[0-9]*.tgz \
  "$out"/tinyfused-transformers-*.tgz @huggingface/transformers@4.4.0
```

Keep these files in place for future installs. Start Node with `node --import tinyfused/auto app.mjs` or [configure your bundler](../packages/tinyfused-js/README.md#setup).

### Other JavaScript packages

For speech, replace `blocks/transformers-js` with `blocks/kokoro-js`, `blocks/parakeet-js` or `blocks/piper-tts-web`. Install the corresponding archive alongside the [original library](../packages/tinyfused-js/README.md).

For ONNX models, build the WebGPU core and the ONNX adapter. Run these commands from the repository root in the same shell.

```sh
(cd packages/tinyfused-webgpu-core && npm pack --pack-destination "$out")
(cd experimental/onnxruntime-web && npm ci --include=dev --ignore-scripts && npm pack --pack-destination "$out")
```

In your app directory, install both packages with a supported version of ONNX Runtime Web.

```sh
npm install --save-exact "$out"/tinyfused-webgpu-core-*.tgz \
  "$out"/tinyfused-onnxruntime-web-*.tgz onnxruntime-web@1.31.1
```

### Kokoro and Transformers.js on Linux

Kokoro uses Transformers.js 3, while the Transformers adapter uses version 4. Their native ONNX Runtime libraries can conflict in one Linux process. If Node reports a missing `VERS_` version in `libonnxruntime.so.1`, run Kokoro and Transformers.js in separate Node processes. This limitation affects native Node imports, independently of browser WebGPU.
