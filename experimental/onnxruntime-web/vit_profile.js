// SPDX-License-Identifier: MIT
function validPixels(values) {
  for (let i = 0; i < values.length; i++) {
    const x = values[i];
    if (!(x >= -1 && x <= 1)) return false;
  }
  return true;
}

export const vit = {
  family: 'vit', version: '1.31.1',
  size: 346430141,
  digest: '5b483c9bc33ee942d1bd0c7c29ebf11f51c36f8328932298ae7bee1fe94d7199',
  fullPrecision: true,
  weightsDigest: 'b3baba343b9eae37d3d0986a2905b51aa278901c651ded82042b423897592412',
  manifestDigest: '59fab2d5f579b388fba3654f6970b6b3d076043806bb4075d180a59bb4c25807',
  dynamic: {
    shapes: { pixel_values: [3,224,224] }, integer: [],
    accepts: xs => validPixels(xs.pixel_values),
    inputs: (B, xs) => ({ B, H:224, W:224, pixel_values:xs.pixel_values }),
    result: [1000],
  },
};
