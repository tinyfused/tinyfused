// SPDX-License-Identifier: MIT
export const flanSources = {
  family: 't5bart', version: '1.31.1',
  size: 308292091,
  weightsDigest: '969cd717b7f9e650bedfc91e61f4e57f648fb41dbff74e21798f8c915cbc3954',
  manifestDigest: 'd234a6639540658cb39e51ecc234e2cc1325b356d06a5bd8382abb6abde4a094',
};
// The two exports have byte-identical initializers. Only the decoder input
// and logits dimensions differ. Keep graph admission and cache policy separate.
export const flan32 = {
  weightsDigest:'f3a7f8d988746638af3f623f36f5b2c34f318c1d87d2fa56ebb7464855751ddc',
  manifestDigest:'0ff2aef8d816b995c11a48d7537e79dfe208ccf92facefd1cb7d211a690f7dff',
};
export const flanSix = {
  ...flanSources,
  sixFp32:flan32,
  digest: 'b52bce003b179585856e96735217aa09f5d31abec62b8e507f1238c20f687d20',
};
export const flanSixteen = {
  ...flanSources,
  flan32,
  digest: 'beb03c12c14577a58177d8d3627b86da0710be89aeb5547616957b87cbf39f4c',
};
