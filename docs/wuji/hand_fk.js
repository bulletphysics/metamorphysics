// Wuji-Hand2-Metamorphysics' hand_model.forward_kinematics in JS: each link's world pose from the joint positions
// (deploy order), over assets/hand_model.json's tree. Positions [x, y, z], rotations row-major 3x3, quaternions x y z w.
export function forwardKinematics(tree, q, basePos, baseR) {
  const P = [], R = [];
  for (let i = 0; i < tree.length; i++) {
    const t = tree[i];
    if (t.parent < 0) { P.push([...basePos]); R.push(baseR.map((r) => [...r])); continue; }
    let Rl = t.R.map((r) => [...r]);
    if (t.joint >= 0) {
      const n = Math.hypot(...t.axis), a = t.axis.map((x) => x / n), th = q[t.joint];
      const K = [[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]];
      const KK = matmul(K, K);
      const rot = [0, 1, 2].map((r) => [0, 1, 2].map((c) => (r === c ? 1 : 0) + Math.sin(th) * K[r][c] + (1 - Math.cos(th)) * KK[r][c]));
      Rl = matmul(Rl, rot);
    }
    const Rp = R[t.parent], Pp = P[t.parent];
    P.push([0, 1, 2].map((r) => Pp[r] + Rp[r][0] * t.pos[0] + Rp[r][1] * t.pos[1] + Rp[r][2] * t.pos[2]));
    R.push(matmul(Rp, Rl));
  }
  return { P, R };
}
export function matmul(A, B) { return [0, 1, 2].map((r) => [0, 1, 2].map((c) => A[r][0] * B[0][c] + A[r][1] * B[1][c] + A[r][2] * B[2][c])); }
export function quatWxyzToR([w, x, y, z]) {
  return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
}
// a rotation matrix as a quaternion x y z w
export function rToQuat(R) {
  const t = R[0][0] + R[1][1] + R[2][2];
  let x, y, z, w;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (R[2][1] - R[1][2]) / s; y = (R[0][2] - R[2][0]) / s; z = (R[1][0] - R[0][1]) / s; }
  else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) { const s = Math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2; w = (R[2][1] - R[1][2]) / s; x = s / 4; y = (R[0][1] + R[1][0]) / s; z = (R[0][2] + R[2][0]) / s; }
  else if (R[1][1] > R[2][2]) { const s = Math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2; w = (R[0][2] - R[2][0]) / s; x = (R[0][1] + R[1][0]) / s; y = s / 4; z = (R[1][2] + R[2][1]) / s; }
  else { const s = Math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2; w = (R[1][0] - R[0][1]) / s; x = (R[0][2] + R[2][0]) / s; y = (R[1][2] + R[2][1]) / s; z = s / 4; }
  return [x, y, z, w];
}
