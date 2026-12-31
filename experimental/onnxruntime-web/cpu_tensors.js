// SPDX-License-Identifier: MIT
import { Tensor } from 'onnxruntime-web';
import * as data from './tensor_data.js';
export { bounded, validSlot } from './tensor_data.js';
export const read = data.read.bind(null, Tensor);
export const tensor = data.tensor.bind(null, Tensor);
