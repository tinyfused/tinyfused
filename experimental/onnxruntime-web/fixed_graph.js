// SPDX-License-Identifier: MIT
import proto from 'onnx-proto';
import * as ort from 'onnxruntime-web';

function checkTensor(metadata, name, dims, model) {
  const [value] = metadata;
  if (metadata.length !== 1 || value.name !== name || !value.isTensor ||
      value.type !== 'float32' || value.shape.join() !== dims.join())
    throw Error('Unexpected ' + model + ' session metadata');
}

function transform(bytes, rewrite) {
  const model = proto.onnx.ModelProto.decode(bytes);
  rewrite(model.graph);
  return proto.onnx.ModelProto.encode(model).finish();
}

function scheduled(session, backend, { shape, accepts, input, Tensor }, checkOutput) {
  let ready = Promise.resolve();
  return {
    input, shape, backend, accepts,
    dispose: () => session.release(),
    run(data) {
      const x = new Tensor('float32', new Float32Array(data), shape);
      const next = ready.then(() => session.run({ [input]: x })).then(checkOutput).finally(() => x.dispose());
      ready = next.then(() => {}, () => {});
      return next;
    },
  };
}

function validBuffer(y, shape) {
  return y.dims.join() === shape.join() &&
    y.data.length === shape.reduce((a, b) => a * b) && y.data.every(Number.isFinite);
}

function outputTensor(result, { resultShape, model, output, Tensor = ort.Tensor }) {
  const y = result?.[output];
  if (!(y instanceof Tensor) || y.type !== 'float32' || y.location !== 'cpu' ||
      Object.keys(result).length !== 1 || !validBuffer(y, resultShape))
    throw Error('Invalid ' + model + ' output');
  if (Tensor === ort.Tensor) return result;
  // A second ORT bundle owns a different Tensor class and memory.
  const copy = new ort.Tensor(y.type, y.data.slice(), y.dims.slice());
  y.dispose();
  return { [output]: copy };
}

function discard(result, Tensor = ort.Tensor) {
  if (!result) return;
  for (const value of new Set(Object.values(result))) {
    if (!(value instanceof Tensor)) continue;
    try {
      value.dispose();
    } catch {
      // Preserve the validation failure and try the remaining tensors.
    }
  }
}

export function validated(result, spec) {
  try {
    return outputTensor(result, spec);
  } catch (error) {
    // Successful results belong to the caller. Rejected outputs never
    // leave the adapter, including extra names that alias the same tensor.
    discard(result, spec.Tensor);
    throw error;
  }
}

// One fixed FP32 input and one FP32 output. Resolve ORT directly so the
// rewritten graph cannot recursively enter the adapter.
export function fixedGraph(config, sdk = ort) {
  const spec = { input: 'x', output: 'y', ...config, Tensor: sdk.Tensor };
  const { model, shape, resultShape, rewrite, input, output } = spec;
  const checkOutput = (result) => validated(result, spec);
  const plan = (session, backend) => scheduled(session, backend, spec, checkOutput);
  async function compile(bytes, session, backend) {
    checkTensor(session.inputMetadata, input, shape, model);
    checkTensor(session.outputMetadata, output, resultShape, model);
    const optimized = await sdk.InferenceSession.create(transform(bytes, rewrite), {
      executionProviders: [backend],
    });
    return plan(optimized, backend);
  }
  return { compile, plan, checkOutput };
}
