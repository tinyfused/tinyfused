// SPDX-License-Identifier: MIT
function polynomial(roots) {
  let coefficients = [1];
  for (const root of roots) {
    const next = Array(coefficients.length + 1).fill(0);
    coefficients.forEach((v, i) => {
      next[i] -= root * v;
      next[i + 1] += v;
    });
    coefficients = next;
  }
  return coefficients;
}
export function cookToom(width, outputs, xs) {
  const B = [],
    G = [];
  const A = Array.from({ length: outputs }, (_, i) => [
    ...xs.map((x) => x ** i),
    Number(i === outputs - 1),
  ]);
  for (const x of xs) {
    const rest = xs.filter((t) => t !== x);
    const scale = rest.reduce((v, t) => v * (x - t), 1);
    B.push([...polynomial(rest), 0]);
    G.push(Array.from({ length: width }, (_, j) => x ** j / scale));
  }
  B.push(polynomial(xs));
  G.push([...Array(width - 1).fill(0), 1]);
  return [B, G, A];
}
