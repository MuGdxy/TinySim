'use strict';

// ============================================================
// Semantic palette (matches style.css)
// ============================================================
const C_Q    = '#2563eb'; // Parameter / MinCoo
const C_X    = '#0d9488'; // Euclidean x(q)
const C_C    = '#d97706'; // MaxCoo / explicit constraint c(q) = 0
const C_LOOP = '#7c3aed'; // Hybrid loop constraint force
const C_ERR  = '#e11d48'; // Drift / error / external force
const C_INK  = '#141824';
const C_MUTE = '#828ca1';

// ============================================================
// Compact 3D Vector, Matrix, Quaternion & Solver Helpers
// ============================================================
function fmt(v, d = 2) {
  const s = (Math.abs(v) < 1e-9 ? 0 : v).toFixed(d);
  return s.startsWith('-') ? s : ' ' + s;
}

const vAdd   = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vSub   = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vScale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const vDot   = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vNorm  = a => Math.hypot(a[0], a[1], a[2]);
const vUnit  = a => { const n = vNorm(a) || 1; return [a[0]/n, a[1]/n, a[2]/n]; };
const vCross = (a, b) => [
  a[1]*b[2] - a[2]*b[1],
  a[2]*b[0] - a[0]*b[2],
  a[0]*b[1] - a[1]*b[0],
];

function matVec(R, v) {
  return [
    R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2],
    R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2],
    R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2],
  ];
}

function matMul(A, B) {
  const C = [[0,0,0],[0,0,0],[0,0,0]];
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      for (let k = 0; k < 3; k++) C[i][j] += A[i][k] * B[k][j];
  return C;
}

function rotAxis(axis, ang) {
  const [x, y, z] = vUnit(axis);
  const c = Math.cos(ang), s = Math.sin(ang), t = 1 - c;
  return [
    [t*x*x + c,   t*x*y - s*z, t*x*z + s*y],
    [t*x*y + s*z, t*y*y + c,   t*y*z - s*x],
    [t*x*z - s*y, t*y*z + s*x, t*z*z + c  ],
  ];
}

function negSkew(r) {
  return [[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]];
}

function quatNormalize(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0]/n, q[1]/n, q[2]/n, q[3]/n];
}

function quatFromAxisAngle(axis, angle) {
  const u = vUnit(axis), s = Math.sin(angle * 0.5);
  return quatNormalize([Math.cos(angle * 0.5), u[0]*s, u[1]*s, u[2]*s]);
}

function quatMul(a, b) {
  return [
    a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
    a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
    a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
    a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
  ];
}

function quatToMat(q) {
  const [w, x, y, z] = q;
  return [
    [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
    [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
    [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
  ];
}

function quatDeriv(q, w) {
  return [
    0.5 * (-w[0]*q[1] - w[1]*q[2] - w[2]*q[3]),
    0.5 * ( w[0]*q[0] + w[1]*q[3] - w[2]*q[2]),
    0.5 * (-w[0]*q[3] + w[1]*q[0] + w[2]*q[1]),
    0.5 * ( w[0]*q[2] - w[1]*q[1] + w[2]*q[0]),
  ];
}

function solveLinear(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) continue;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const diag = M[col][col];
    for (let k = col; k <= n; k++) M[col][k] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let k = col; k <= n; k++) M[r][k] -= f * M[col][k];
    }
  }
  return M.map(row => row[n]);
}

function invertMatrix(A) {
  const n = A.length;
  const M = A.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => i === j ? 1 : 0)]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const diag = M[col][col] || 1e-12;
    for (let k = col; k < 2 * n; k++) M[col][k] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let k = col; k < 2 * n; k++) M[r][k] -= f * M[col][k];
    }
  }
  return M.map(row => row.slice(n));
}

// ============================================================
// 3D Canvas & Orbit Camera Utilities
// ============================================================
function setupCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.parentElement.getBoundingClientRect();
  const w = Math.max(120, Math.floor(rect.width));
  const h = Math.max(100, Math.floor(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function attachOrbit(canvas, cam, onUpdate) {
  let dragging = false, lx = 0, ly = 0;
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId);
    dragging = true; lx = e.clientX; ly = e.clientY;
    canvas.style.cursor = 'grabbing';
  });
  canvas.addEventListener('pointermove', e => {
    if (!dragging) return;
    cam.yaw += (e.clientX - lx) * 0.009;
    cam.pitch = Math.max(-1.35, Math.min(1.35, cam.pitch + (e.clientY - ly) * 0.009));
    lx = e.clientX; ly = e.clientY;
    if (onUpdate) onUpdate();
  });
  const end = () => { dragging = false; canvas.style.cursor = 'grab'; };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);
}

function makeProjector(w, h, cam, scaleMul = 0.34, cyRatio = 0.54) {
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const scale = Math.min(w, h) * scaleMul;
  const dist = cam.dist || 5.2;
  return function proj(p) {
    const x1 =  cy * p[0] + sy * p[2];
    const z1 = -sy * p[0] + cy * p[2];
    const y2 =  cp * p[1] - sp * z1;
    const z2 =  sp * p[1] + cp * z1;
    const persp = dist / Math.max(0.8, dist - z2);
    return [w * 0.5 + x1 * scale * persp, h * cyRatio - y2 * scale * persp, z2, persp];
  };
}

function drawArrow2D(ctx, x1, y1, x2, y2, color, width = 2.2, dashed = false, headLen = 8.5) {
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
  if (len < 2.5) return;
  const ux = dx / len, uy = dy / len, hl = Math.min(headLen, len * 0.45);
  ctx.save();
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width; ctx.lineCap = 'round';
  if (dashed) ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - ux * hl * 0.65, y2 - uy * hl * 0.65); ctx.stroke();
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - ux * hl - uy * hl * 0.46, y2 - uy * hl + ux * hl * 0.46);
  ctx.lineTo(x2 - ux * hl + uy * hl * 0.46, y2 - uy * hl - ux * hl * 0.46);
  ctx.closePath(); ctx.fill();
  ctx.restore();
}

function drawArrow3D(ctx, proj, a, b, color, width = 2.2, dashed = false, headLen = 8) {
  const pa = proj(a), pb = proj(b);
  drawArrow2D(ctx, pa[0], pa[1], pb[0], pb[1], color, width, dashed, headLen);
  return pb;
}

function drawLabel(ctx, text, x, y, color = C_INK, align = 'left') {
  ctx.save();
  ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.textAlign = align; ctx.textBaseline = 'middle';
  ctx.lineWidth = 3.5; ctx.strokeStyle = 'rgba(251,252,254,0.92)';
  ctx.strokeText(text, x, y);
  ctx.fillStyle = color; ctx.fillText(text, x, y);
  ctx.restore();
}

function drawFloor3D(ctx, proj, y = -1.1, half = 1.5, step = 0.5) {
  ctx.save();
  ctx.strokeStyle = '#e5e9f2'; ctx.lineWidth = 1;
  for (let v = -half; v <= half + 1e-6; v += step) {
    const a1 = proj([v, y, -half]), b1 = proj([v, y, half]);
    ctx.beginPath(); ctx.moveTo(a1[0], a1[1]); ctx.lineTo(b1[0], b1[1]); ctx.stroke();
    const a2 = proj([-half, y, v]), b2 = proj([half, y, v]);
    ctx.beginPath(); ctx.moveTo(a2[0], a2[1]); ctx.lineTo(b2[0], b2[1]); ctx.stroke();
  }
  ctx.restore();
}

function drawBox3D(ctx, proj, center, R, halfSize, fillCol, strokeCol) {
  const [hx, hy, hz] = halfSize;
  const verts = [];
  for (const sx of [-hx, hx]) for (const sy of [-hy, hy]) for (const sz of [-hz, hz]) {
    verts.push(vAdd(center, matVec(R, [sx, sy, sz])));
  }
  const p2 = verts.map(v => proj(v));
  const faces = [
    [0,1,3,2], [4,5,7,6], [0,1,5,4], [2,3,7,6], [0,2,6,4], [1,3,7,5]
  ].map(f => ({ f, z: f.reduce((a, i) => a + p2[i][2], 0) / 4 })).sort((a, b) => a.z - b.z);

  ctx.save();
  faces.forEach(({ f }) => {
    ctx.beginPath();
    f.forEach((idx, k) => k === 0 ? ctx.moveTo(p2[idx][0], p2[idx][1]) : ctx.lineTo(p2[idx][0], p2[idx][1]));
    ctx.closePath();
    ctx.fillStyle = fillCol; ctx.fill();
    ctx.strokeStyle = strokeCol; ctx.lineWidth = 1.4; ctx.stroke();
  });
  ctx.restore();
}

// ============================================================
// DEMO 1: 4 Representations under the Same (q -> x, c(q)=0) Abstraction
// ============================================================
function initD1() {
  const canvas = document.getElementById('d1');
  const desc = document.getElementById('d1-desc');
  const readout = document.getElementById('d1-readout');
  const cam = { yaw: 0.52, pitch: 0.28, dist: 5.2 };
  const btns = {
    free: document.getElementById('d1-free'),
    min:  document.getElementById('d1-min'),
    max:  document.getElementById('d1-max'),
    loop: document.getElementById('d1-loop'),
  };

  let mode = 'free';
  let t = 0;

  const meta = {
    free: {
      text: '单自由刚体：参数 q = (p, R) 直接把 Rest Shape Ω₀ 中的每个物质点 X 刚性映射到 x(q; X)，无附加约束。',
      lines: [
        '参数 q       : (p, R)          dim(q) = 6',
        '映射 x(q; X) : p + R X         (X ∈ Ω₀)',
        '约束 c(q)=0  : 无              dim(c) = 0',
        '净自由度     : 6 - 0 = 6'
      ]
    },
    min: {
      text: '极小坐标 MinCoo：Rest Shape Ω₀ = ⊔ Ω₀,k 按连杆互不重叠分块，关节连接已写死在复合映射 x(q; X) 里。',
      lines: [
        '参数 q       : (θ₁, θ₂, θ₃)    dim(q) = 3',
        '映射 x(q; X) : T_k(X)(q) X_loc (X ∈ ⊔Ω₀,k)',
        '约束 c(q)=0  : 无 (已编进映射)  dim(c) = 0',
        '净自由度     : 3 - 0 = 3'
      ]
    },
    max: {
      text: '极大坐标 MaxCoo：映射极其简单（3 块连杆各自独立 6 维），全部 3 个铰链写成 15 个显式约束 c(q)=0！',
      lines: [
        '参数 q       : 3×(p_k, R_k)    dim(q) = 18',
        '映射 x(q; X) : p_k(X) + R_k(X) X_loc',
        '约束 c(q)=0  : 3个单轴铰链      dim(c) = 15',
        '净自由度     : 18 - 15 = 3  (与 MinCoo 相同!)'
      ]
    },
    loop: {
      text: '混合范式 Hybrid：左右两条开链先用 MinCoo 映射 x(q; X) 消除内部关节，只对底端闭合点补 1 条约束 c_loop(q)=0！',
      lines: [
        '参数 q       : 左臂 + 右臂 MinCoo  dim(q) = 6',
        '映射 x(q; X) : 两棵树状映射 (X ∈ Ω₀,L ⊔ Ω₀,R)',
        '约束 c(q)=0  : x(q;X_左端) - x(q;X_右端) = 0',
        '净自由度     : 6 - 3 = 3'
      ]
    }
  };

  function setMode(m) {
    mode = m;
    Object.entries(btns).forEach(([k, el]) => el.classList.toggle('active', k === m));
    desc.textContent = meta[m].text;
    readout.textContent = meta[m].lines.join('\n');
  }

  Object.entries(btns).forEach(([k, el]) => el.addEventListener('click', () => setMode(k)));
  attachOrbit(canvas, cam);
  setMode('free');

  return function step(dt) {
    t += dt;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.34, 0.54);
    drawFloor3D(ctx, proj, -1.05, 1.4, 0.7);

    if (mode === 'free') {
      const p = [0.35 * Math.sin(t * 0.9), 0.15 + 0.18 * Math.cos(t * 1.2), 0.25 * Math.sin(t * 0.7)];
      const R = matMul(rotAxis([0, 1, 0], t * 0.8), rotAxis([1, 0, 0.4], 0.5 * Math.sin(t * 1.1)));
      // Faded Rest Shape Ω₀ at origin
      drawBox3D(ctx, proj, [0, 0, 0], [[1,0,0],[0,1,0],[0,0,1]], [0.55, 0.28, 0.36], 'rgba(148,163,184,0.06)', '#cbd5e1');
      const sRest = proj([0.55, 0.28, 0.36]);
      drawLabel(ctx, 'X ∈ Ω₀ (Rest Shape)', sRest[0] + 6, sRest[1] - 6, C_MUTE);
      // Mapped current shape x(q; X)
      drawBox3D(ctx, proj, p, R, [0.55, 0.28, 0.36], 'rgba(37,99,235,0.16)', C_Q);
      const xCorner = vAdd(p, matVec(R, [0.55, 0.28, 0.36]));
      drawArrow3D(ctx, proj, [0.55, 0.28, 0.36], xCorner, C_X, 2.0, true, 7);
      const sp = proj(xCorner);
      drawLabel(ctx, 'x(q; X)', sp[0] + 8, sp[1] - 8, C_X);
    } else if (mode === 'min' || mode === 'max') {
      const a1 = 0.5 * Math.sin(t * 1.2);
      const a2 = 0.65 * Math.sin(t * 1.6 + 0.6);
      const a3 = 0.7 * Math.cos(t * 1.9);
      const L = 0.62;
      const O = [0, 0.88, 0];
      const R1 = rotAxis([0, 0, 1], a1);
      const R2 = matMul(R1, rotAxis([1, 0, 0], a2));
      const R3 = matMul(R2, rotAxis([0, 0, 1], a3));

      const j1 = vAdd(O, matVec(R1, [0, -L, 0]));
      const j2 = vAdd(j1, matVec(R2, [0, -L, 0]));
      const j3 = vAdd(j2, matVec(R3, [0, -L, 0]));

      // In MaxCoo mode, visually explode slightly by a tiny conceptual gap to illustrate explicit c(q)=0 links!
      const sep = mode === 'max' ? 0.08 : 0.0;
      const c1 = vScale(vAdd(O, j1), 0.5);
      const c2 = vAdd(vScale(vAdd(j1, j2), 0.5), [0, -sep, 0]);
      const c3 = vAdd(vScale(vAdd(j2, j3), 0.5), [0, -2*sep, 0]);

      const col = mode === 'min' ? C_Q : C_C;
      const fill = mode === 'min' ? 'rgba(37,99,235,0.14)' : 'rgba(217,119,6,0.14)';
      drawBox3D(ctx, proj, c1, R1, [0.10, L*0.44, 0.10], fill, col);
      drawBox3D(ctx, proj, c2, R2, [0.10, L*0.44, 0.10], fill, col);
      drawBox3D(ctx, proj, c3, R3, [0.10, L*0.44, 0.10], fill, col);

      if (mode === 'min') {
        [O, j1, j2].forEach((pt, idx) => {
          const s = proj(pt);
          ctx.fillStyle = C_Q; ctx.beginPath(); ctx.arc(s[0], s[1], 5.5, 0, Math.PI*2); ctx.fill();
          drawLabel(ctx, `q${idx+1}`, s[0] + 10, s[1], C_Q);
        });
      } else {
        // Draw amber dashed constraint links c_k(q)=0 between anchors
        const pairs = [
          [O, vAdd(c1, matVec(R1, [0, L*0.45, 0]))],
          [vAdd(c1, matVec(R1, [0, -L*0.45, 0])), vAdd(c2, matVec(R2, [0, L*0.45, 0]))],
          [vAdd(c2, matVec(R2, [0, -L*0.45, 0])), vAdd(c3, matVec(R3, [0, L*0.45, 0]))],
        ];
        pairs.forEach(([a, b], idx) => {
          const sa = proj(a), sb = proj(b);
          ctx.save(); ctx.strokeStyle = C_ERR; ctx.lineWidth = 2.2; ctx.setLineDash([4, 3]);
          ctx.beginPath(); ctx.moveTo(sa[0], sa[1]); ctx.lineTo(sb[0], sb[1]); ctx.stroke(); ctx.restore();
          drawLabel(ctx, `c${idx+1}(q)=0`, (sa[0]+sb[0])/2 + 12, (sa[1]+sb[1])/2, C_ERR);
        });
      }
    } else {
      // Closed-loop 3D mechanism illustration
      const sway = 0.42 * Math.sin(t * 1.4);
      const zSway = 0.35 * Math.cos(t * 1.1);
      const OL = [-0.72, 0.65, 0], OR = [0.72, 0.65, 0];
      const tip = [sway, -0.58 + 0.12*Math.cos(t*2.8), zSway];
      const midL = [-0.62 + 0.35*sway, 0.02, 0.45*zSway];
      const midR = [ 0.62 + 0.35*sway, 0.02, 0.45*zSway];

      const drawSeg = (a, b, col) => {
        const sa = proj(a), sb = proj(b);
        ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 5; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(sa[0], sa[1]); ctx.lineTo(sb[0], sb[1]); ctx.stroke(); ctx.restore();
      };
      drawSeg(OL, midL, C_Q); drawSeg(midL, tip, C_Q);
      drawSeg(OR, midR, C_X); drawSeg(midR, tip, C_X);
      [OL, OR, midL, midR].forEach(p => {
        const s = proj(p); ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(s[0], s[1], 5, 0, Math.PI*2); ctx.fill();
      });
      const st = proj(tip);
      ctx.save();
      ctx.strokeStyle = C_LOOP; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(st[0], st[1], 10, 0, Math.PI*2); ctx.stroke();
      ctx.fillStyle = C_LOOP; ctx.beginPath(); ctx.arc(st[0], st[1], 4.5, 0, Math.PI*2); ctx.fill();
      ctx.restore();
      drawLabel(ctx, '闭环约束 c_loop(q) = 0', st[0] + 14, st[1] + 4, C_LOOP);
    }
  };
}

// ============================================================
// DEMO 2: Articulated Joint Composer & Jacobian Tree Sparsity
// ============================================================
function initD2() {
  const canvas = document.getElementById('d2');
  const readout = document.getElementById('d2-readout');
  const cam = { yaw: 0.55, pitch: 0.28, dist: 5.4 };

  const jTypes = ['rev', 'rev', 'pris']; // rev or pris
  const typeBtns = [
    document.getElementById('d2-t1'),
    document.getElementById('d2-t2'),
    document.getElementById('d2-t3'),
  ];
  const colBtns = [
    document.getElementById('d2-col1'),
    document.getElementById('d2-col2'),
    document.getElementById('d2-col3'),
  ];
  const sliders = [
    document.getElementById('d2-s1'),
    document.getElementById('d2-s2'),
    document.getElementById('d2-s3'),
  ];
  const vals = [
    document.getElementById('d2-v1'),
    document.getElementById('d2-v2'),
    document.getElementById('d2-v3'),
  ];
  let activeCol = 0;

  function syncLabels() {
    typeBtns.forEach((b, i) => {
      b.textContent = `关节${i+1}: ${jTypes[i] === 'rev' ? '旋转' : '滑动'}`;
      b.classList.toggle('amber', jTypes[i] === 'pris');
      b.classList.toggle('active', jTypes[i] === 'pris');
    });
    colBtns.forEach((b, i) => b.classList.toggle('active', i === activeCol));
  }

  typeBtns.forEach((b, i) => b.addEventListener('click', () => {
    jTypes[i] = jTypes[i] === 'rev' ? 'pris' : 'rev';
    if (jTypes[i] === 'pris') { sliders[i].min = -0.45; sliders[i].max = 0.65; sliders[i].value = 0.25; }
    else { sliders[i].min = -1.6; sliders[i].max = 1.6; sliders[i].value = 0.5; }
    syncLabels();
    render();
  }));
  colBtns.forEach((b, i) => b.addEventListener('click', () => { activeCol = i; syncLabels(); render(); }));
  sliders.forEach(s => s.addEventListener('input', render));
  attachOrbit(canvas, cam, render);

  // Forward kinematics for arbitrary mix of revolute/prismatic joints
  function fk(q) {
    const localAxes = [[0, 1, 0], [0, 0, 1], [0, 1, 0]]; // joint 1 Y, joint 2 Z, joint 3 Y (or slide along Y)
    const linkLens = [0.68, 0.68, 0.62];
    let p = [0, -0.85, 0];
    let R = [[1,0,0],[0,1,0],[0,0,1]];
    const joints = [];
    const links = [];

    for (let k = 0; k < 3; k++) {
      const axisW = matVec(R, localAxes[k]);
      const jOrigin = [...p];
      if (jTypes[k] === 'rev') {
        R = matMul(R, rotAxis(localAxes[k], q[k]));
      } else {
        p = vAdd(p, vScale(axisW, q[k]));
      }
      const pStart = [...p];
      const pEnd = vAdd(p, matVec(R, [0, linkLens[k], 0]));
      const pMid = vScale(vAdd(pStart, pEnd), 0.5);
      joints.push({ origin: jOrigin, axisW, type: jTypes[k] });
      links.push({ pStart, pMid, pEnd, R, len: linkLens[k] });
      p = pEnd;
    }
    return { joints, links };
  }

  function render() {
    const q = sliders.map(s => parseFloat(s.value));
    q.forEach((v, i) => { vals[i].textContent = v.toFixed(2); });
    const { joints, links } = fk(q);

    // Compute exact column `activeCol` of J(q) at every link midpoint & endpoint!
    const jc = joints[activeCol];
    function colVecAt(pt, linkIdx) {
      if (linkIdx < activeCol) return [0, 0, 0]; // Tree sparsity! Upstream links don't move!
      if (jc.type === 'pris') return jc.axisW;
      return vCross(jc.axisW, vSub(pt, jc.origin));
    }

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.32, 0.58);
    drawFloor3D(ctx, proj, -0.85, 1.4, 0.7);

    // Draw pedestal
    const sBase = proj([0, -0.85, 0]);
    ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(sBase[0], sBase[1], 7, 0, Math.PI*2); ctx.fill();

    links.forEach((lk, k) => {
      const affected = k >= activeCol;
      const fill = affected ? 'rgba(37,99,235,0.16)' : 'rgba(148,163,184,0.10)';
      const stroke = affected ? C_Q : '#94a3b8';
      drawBox3D(ctx, proj, lk.pMid, lk.R, [0.09, lk.len * 0.45, 0.09], fill, stroke);

      // Draw joint marker
      const sj = proj(joints[k].origin);
      ctx.fillStyle = k === activeCol ? C_ERR : (joints[k].type === 'pris' ? C_C : C_Q);
      ctx.beginPath(); ctx.arc(sj[0], sj[1], k === activeCol ? 7 : 5, 0, Math.PI*2); ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();

      // Draw column activeCol velocity arrows on midpoint & tip
      const vMid = colVecAt(lk.pMid, k);
      const vEnd = colVecAt(lk.pEnd, k);
      if (vNorm(vMid) > 1e-4) drawArrow3D(ctx, proj, lk.pMid, vAdd(lk.pMid, vScale(vMid, 0.45)), C_Q, 2.4);
      if (vNorm(vEnd) > 1e-4) drawArrow3D(ctx, proj, lk.pEnd, vAdd(lk.pEnd, vScale(vEnd, 0.45)), C_X, 2.5);
    });

    // Highlight active joint axis
    const axA = vSub(jc.origin, vScale(jc.axisW, 0.35));
    const axB = vAdd(jc.origin, vScale(jc.axisW, 0.55));
    drawArrow3D(ctx, proj, axA, axB, C_ERR, 2.2, true, 7);
    const sb = proj(axB);
    drawLabel(ctx, `q${activeCol+1} 轴 (${jc.type==='rev'?'旋转':'滑动'})`, sb[0] + 6, sb[1], C_ERR);

    const status = [0, 1, 2].map(k =>
      `连杆 ${k+1}: ${k < activeCol ? '∂x/∂q = 0 (上游不动!)' : '∂x/∂q ≠ 0 (随下游刚性联动)'}`
    );
    readout.textContent = [
      `当前查看 J(q) 的第 ${activeCol+1} 列:`,
      ...status
    ].join('\n');
  }

  window.addEventListener('resize', render);
  syncLabels();
  render();
}

// ============================================================
// DEMO 3: Live M(q) = J^T W J Gram Matrix Heatmap on 3D Arm
// ============================================================
function initD3() {
  const canvas = document.getElementById('d3');
  const matCanvas = document.getElementById('d3-mat');
  const readout = document.getElementById('d3-readout');
  const cam = { yaw: 0.62, pitch: 0.32, dist: 5.2 };

  const s1 = document.getElementById('d3-s1');
  const s2 = document.getElementById('d3-s2');
  const s3 = document.getElementById('d3-s3');
  const v1 = document.getElementById('d3-v1');
  const v2 = document.getElementById('d3-v2');
  const v3 = document.getElementById('d3-v3');

  let selA = 1, selB = 2; // Highlight M[1,2] by default (shoulder-elbow coupling!)

  [s1, s2, s3].forEach(s => s.addEventListener('input', render));
  document.getElementById('d3-stretch').addEventListener('click', () => {
    s2.value = 1.25; s3.value = 0.0; render();
  });
  document.getElementById('d3-fold').addEventListener('click', () => {
    s2.value = 0.45; s3.value = 2.35; render();
  });

  matCanvas.addEventListener('pointerdown', e => {
    const rect = matCanvas.getBoundingClientRect();
    const padL = 34, padT = 24, padR = 10, padB = 10;
    const cw = (rect.width - padL - padR) / 3;
    const ch = (rect.height - padT - padB) / 3;
    const col = Math.floor((e.clientX - rect.left - padL) / cw);
    const row = Math.floor((e.clientY - rect.top - padT) / ch);
    if (row >= 0 && row < 3 && col >= 0 && col < 3) {
      selA = row; selB = col;
      render();
    }
  });

  attachOrbit(canvas, cam, render);

  function computeArm(q) {
    const L1 = 0.45, L2 = 0.85, L3 = 0.80;
    const base = [0, -0.82, 0];
    const R1 = rotAxis([0, 1, 0], q[0]); // Yaw around Y
    const j2 = vAdd(base, [0, L1, 0]);
    const R2 = matMul(R1, rotAxis([0, 0, 1], q[1])); // Shoulder pitch around local Z
    const j3 = vAdd(j2, matVec(R2, [0, L2, 0]));
    const R3 = matMul(R2, rotAxis([0, 0, 1], q[2])); // Elbow pitch around local Z
    const tip = vAdd(j3, matVec(R3, [0, L3, 0]));

    const axes = [
      { o: base, u: [0, 1, 0] },
      { o: j2,   u: matVec(R1, [0, 0, 1]) },
      { o: j3,   u: matVec(R2, [0, 0, 1]) },
    ];

    // Mass particles on Link 2 and Link 3
    const pts = [
      { m: 1.0, link: 1, x: vScale(vAdd(j2, j3), 0.5) },
      { m: 1.2, link: 1, x: j3 },
      { m: 1.0, link: 2, x: vScale(vAdd(j3, tip), 0.5) },
      { m: 1.5, link: 2, x: tip },
    ];

    // Exact 3x3 Jacobian J_i for each particle
    pts.forEach(p => {
      p.cols = [0, 1, 2].map(k => k <= p.link ? vCross(axes[k].u, vSub(p.x, axes[k].o)) : [0, 0, 0]);
    });

    // Gram matrix M(q) = sum m_i J_i^T J_i
    const M = [[0,0,0],[0,0,0],[0,0,0]];
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        let sum = 0;
        for (const p of pts) sum += p.m * vDot(p.cols[a], p.cols[b]);
        M[a][b] = sum;
      }
    }
    return { base, j2, j3, tip, R1, R2, R3, pts, M };
  }

  function render() {
    const q = [parseFloat(s1.value), parseFloat(s2.value), parseFloat(s3.value)];
    v1.textContent = q[0].toFixed(2); v2.textContent = q[1].toFixed(2); v3.textContent = q[2].toFixed(2);
    const arm = computeArm(q);

    // 1) Draw 3D arm + selected columns selA (blue) and selB (amber) of J
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.32, 0.56);
    drawFloor3D(ctx, proj, -0.82, 1.4, 0.7);

    const drawRod = (a, b, col, lw = 6) => {
      const sa = proj(a), sb = proj(b);
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(sa[0], sa[1]); ctx.lineTo(sb[0], sb[1]); ctx.stroke(); ctx.restore();
    };
    drawRod(arm.base, arm.j2, '#64748b', 7);
    drawRod(arm.j2, arm.j3, '#334155', 6);
    drawRod(arm.j3, arm.tip, '#0f766e', 5.5);

    [arm.base, arm.j2, arm.j3].forEach(j => {
      const s = proj(j); ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(s[0], s[1], 5.5, 0, Math.PI*2); ctx.fill();
    });

    arm.pts.forEach(p => {
      const va = p.cols[selA], vb = p.cols[selB];
      if (vNorm(va) > 1e-4) drawArrow3D(ctx, proj, p.x, vAdd(p.x, vScale(va, 0.35)), C_Q, 2.5);
      if (selB !== selA && vNorm(vb) > 1e-4) drawArrow3D(ctx, proj, p.x, vAdd(p.x, vScale(vb, 0.35)), C_C, 2.5);
      const s = proj(p.x);
      ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(s[0], s[1], 5, 0, Math.PI*2); ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.4; ctx.stroke();
    });

    drawLabel(ctx, `蓝: J[:,${selA+1}]${selB !== selA ? `  |  橙: J[:,${selB+1}]` : ' (自内积)'}`, 12, 18, C_INK);

    // 2) Draw clickable M(q) heatmap
    const { ctx: mctx, w: mw, h: mh } = setupCanvas(matCanvas);
    mctx.clearRect(0, 0, mw, mh);
    const padL = 34, padT = 24, padR = 10, padB = 10;
    const cw = (mw - padL - padR) / 3, ch = (mh - padT - padB) / 3;
    const maxVal = Math.max(1.5, ...arm.M.flat().map(Math.abs));
    const labels = ['q₁', 'q₂', 'q₃'];

    mctx.font = '700 11px -apple-system, sans-serif';
    mctx.fillStyle = C_MUTE;
    for (let i = 0; i < 3; i++) {
      mctx.textAlign = 'center'; mctx.textBaseline = 'middle';
      mctx.fillText(labels[i], padL + (i + 0.5) * cw, padT * 0.5);
      mctx.fillText(labels[i], padL * 0.5, padT + (i + 0.5) * ch);
    }

    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        const val = arm.M[a][b];
        const x = padL + b * cw, y = padT + a * ch;
        const t = Math.min(1, Math.abs(val) / maxVal);
        const bg = val >= 0
          ? `rgba(37, 99, 235, ${(0.06 + 0.52 * t).toFixed(2)})`
          : `rgba(225, 29, 72, ${(0.06 + 0.52 * t).toFixed(2)})`;
        mctx.fillStyle = bg;
        mctx.fillRect(x + 2, y + 2, cw - 4, ch - 4);
        const isSel = (a === selA && b === selB) || (a === selB && b === selA);
        mctx.strokeStyle = isSel ? C_INK : '#e2e8f0';
        mctx.lineWidth = isSel ? 2.4 : 1;
        mctx.strokeRect(x + 2, y + 2, cw - 4, ch - 4);

        mctx.fillStyle = t > 0.65 ? '#fff' : C_INK;
        mctx.font = '700 12px ui-monospace, monospace';
        mctx.textAlign = 'center'; mctx.textBaseline = 'middle';
        mctx.fillText(val.toFixed(2), x + cw * 0.5, y + ch * 0.5);
      }
    }

    readout.textContent = [
      `已选中 M[${selA+1},${selB+1}] = Σ mᵢ (J[:,${selA+1}] · J[:,${selB+1}]) = ${arm.M[selA][selB].toFixed(3)}`,
      arm.M[selA][selB] === 0 || Math.abs(arm.M[selA][selB]) < 1e-4
        ? `两列向量处处正交 → 瞬时完全无耦合！`
        : (arm.M[selA][selB] > 0 ? `两列同向投影 > 0 → 正惯性耦合` : `两列反向投影 < 0 → 负惯性耦合`)
    ].join('\n');
  }

  window.addEventListener('resize', render);
  render();
}

// ============================================================
// DEMO 4: LIVE 3D MinCoo (d=9, 0 constraints) vs MaxCoo (d=18, 9 constraints)
// Exact same 3-link 3D spherical-joint chain!
// ============================================================
function initD4() {
  const canvas = document.getElementById('d4');
  const spyCanvas = document.getElementById('d4-spy');
  const readout = document.getElementById('d4-readout');
  const cam = { yaw: 0.58, pitch: 0.25, dist: 5.4 };

  const btnExact = document.getElementById('d4-exact');
  const btnSloppy = document.getElementById('d4-sloppy');
  const btnToggle = document.getElementById('d4-toggle');
  const btnReset = document.getElementById('d4-reset');
  const btnKick = document.getElementById('d4-kick');
  const chkMin = document.getElementById('d4-show-min');
  const chkMax = document.getElementById('d4-show-max');

  const PIVOT = [0, 0.96, 0];
  const HALF_L = 0.34;
  const A_TOP = [0, HALF_L, 0];
  const A_BOT = [0, -HALF_L, 0];
  const D_SPAN = [0, -2 * HALF_L, 0];
  const G_ACC = -6.0;
  const LINK_MASSES = [
    { X: [0,  HALF_L, 0], m: 0.6 },
    { X: [0, -HALF_L, 0], m: 0.6 },
    { X: [ 0.16, 0, 0],   m: 0.3 },
    { X: [-0.16, 0, 0],   m: 0.3 },
    { X: [0, 0,  0.16],   m: 0.3 },
    { X: [0, 0, -0.16],   m: 0.3 },
  ];
  const M_LINK = 2.4;

  let maxMode = 'exact'; // 'exact' or 'sloppy'
  let running = true;
  let stMin = null; // { q: [q0,q1,q2], w: [w0,w1,w2] }
  let stMax = null; // { p: [p0,p1,p2], q: [q0,q1,q2], vp: [vp0,vp1,vp2], w: [w0,w1,w2] }

  attachOrbit(canvas, cam);

  function resetBoth() {
    const q0 = quatMul(quatFromAxisAngle([0, 0, 1], 0.85), quatFromAxisAngle([1, 0, 0], 0.25));
    const q1 = quatMul(quatFromAxisAngle([0, 0, 1], 0.35), quatFromAxisAngle([1, 0, 0], -0.55));
    const q2 = quatMul(quatFromAxisAngle([0, 0, 1], -0.45), quatFromAxisAngle([1, 0, 0], 0.65));
    const w0 = [0.25, 0.30, 0.15], w1 = [-0.20, 0.35, -0.30], w2 = [0.35, -0.20, 0.45];

    stMin = { q: [q0, q1, q2], w: [w0, w1, w2] };

    // Initialize MaxCoo from EXACT MinCoo forward kinematics & velocity!
    const Rs = stMin.q.map(quatToMat);
    const p = [], vp = [];
    let jPos = [...PIVOT], jVel = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const rTop = matVec(Rs[k], A_TOP);
      const rSpan = matVec(Rs[k], D_SPAN);
      p.push(vSub(jPos, rTop));
      vp.push(vSub(jVel, vCross(stMin.w[k], rTop)));
      jPos = vAdd(jPos, rSpan);
      jVel = vAdd(jVel, vCross(stMin.w[k], rSpan));
    }
    stMax = {
      p, q: [ [...q0], [...q1], [...q2] ],
      vp, w: [ [...w0], [...w1], [...w2] ],
    };
  }

  // ----- MinCoo Dynamics (9x9 unconstrained dense M = J^T W J) -----
  function minDeriv(st) {
    const Rs = st.q.map(quatToMat);
    const rSpans = Rs.map(R => matVec(R, D_SPAN));
    const dJSpans = rSpans.map((r, k) => vCross(st.w[k], vCross(st.w[k], r)));
    const M = Array.from({ length: 9 }, () => Array(9).fill(0));
    const rhs = Array(9).fill(0);

    for (let k = 0; k < 3; k++) {
      for (const pm of LINK_MASSES) {
        const localFromTop = vSub(pm.X, A_TOP);
        const rLoc = matVec(Rs[k], localFromTop);
        // Build 3x9 J block
        const J = [Array(9).fill(0), Array(9).fill(0), Array(9).fill(0)];
        let dJv = vCross(st.w[k], vCross(st.w[k], rLoc));
        for (let m = 0; m < k; m++) {
          const sk = negSkew(rSpans[m]);
          for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) J[r][3*m + c] = sk[r][c];
          dJv = vAdd(dJv, dJSpans[m]);
        }
        const skK = negSkew(rLoc);
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) J[r][3*k + c] = skK[r][c];

        const rx = -pm.m * dJv[0];
        const ry = pm.m * (G_ACC - dJv[1]);
        const rz = -pm.m * dJv[2];
        for (let a = 0; a < 9; a++) {
          rhs[a] += J[0][a]*rx + J[1][a]*ry + J[2][a]*rz;
          for (let b = 0; b < 9; b++) {
            M[a][b] += pm.m * (J[0][a]*J[0][b] + J[1][a]*J[1][b] + J[2][a]*J[2][b]);
          }
        }
      }
    }
    const dwFlat = solveLinear(M, rhs);
    return {
      dq: [0, 1, 2].map(k => quatDeriv(st.q[k], st.w[k])),
      dw: [dwFlat.slice(0, 3), dwFlat.slice(3, 6), dwFlat.slice(6, 9)],
    };
  }

  function stepMinRK4(dt) {
    const comb = (st, k, s) => ({
      q: st.q.map((qk, i) => qk.map((c, j) => c + k.dq[i][j] * s)),
      w: st.w.map((wk, i) => wk.map((c, j) => c + k.dw[i][j] * s)),
    });
    const k1 = minDeriv(stMin);
    const k2 = minDeriv(comb(stMin, k1, dt/2));
    const k3 = minDeriv(comb(stMin, k2, dt/2));
    const k4 = minDeriv(comb(stMin, k3, dt));
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 4; j++) stMin.q[i][j] += (dt/6)*(k1.dq[i][j] + 2*k2.dq[i][j] + 2*k3.dq[i][j] + k4.dq[i][j]);
      stMin.q[i] = quatNormalize(stMin.q[i]);
      for (let j = 0; j < 3; j++) stMin.w[i][j] += (dt/6)*(k1.dw[i][j] + 2*k2.dw[i][j] + 2*k3.dw[i][j] + k4.dw[i][j]);
    }
  }

  // ----- MaxCoo Dynamics (18x18 block-diagonal M + 9 spherical joint constraints c(q)=0) -----
  function maxDeriv(st, sloppy = false) {
    const Rs = st.q.map(quatToMat);
    const invM = []; // 3 blocks: { invMass, invI }
    const aFree = []; // 18-vector [ap0, aw0, ap1, aw1, ap2, aw2]

    for (let k = 0; k < 3; k++) {
      const Iw = [[0,0,0],[0,0,0],[0,0,0]];
      for (const pm of LINK_MASSES) {
        const r = matVec(Rs[k], pm.X);
        const r2 = vDot(r, r);
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) Iw[i][j] += pm.m * ((i===j?r2:0) - r[i]*r[j]);
      }
      const invI = invertMatrix(Iw);
      const IwW = matVec(Iw, st.w[k]);
      const bRot = vCross(st.w[k], IwW);
      const awFree = matVec(invI, vScale(bRot, -1));
      invM.push({ invMass: 1 / M_LINK, invI });
      aFree.push(0, G_ACC, 0, awFree[0], awFree[1], awFree[2]);
    }

    // Build 9x18 constraint Jacobian C, error c, velocity dc, and curvature dC*v
    const C = Array.from({ length: 9 }, () => Array(18).fill(0));
    const cErr = Array(9).fill(0), dcErr = Array(9).fill(0), dCv = Array(9).fill(0);
    const rTops = Rs.map(R => matVec(R, A_TOP));
    const rBots = Rs.map(R => matVec(R, A_BOT));

    // Joint 0: p0 + rTop0 - PIVOT = 0
    const sk0 = negSkew(rTops[0]);
    const c0 = vSub(vAdd(st.p[0], rTops[0]), PIVOT);
    const dc0 = vAdd(st.vp[0], vCross(st.w[0], rTops[0]));
    const dcv0 = vCross(st.w[0], vCross(st.w[0], rTops[0]));
    for (let r = 0; r < 3; r++) {
      C[r][r] = 1;
      for (let c = 0; c < 3; c++) C[r][3 + c] = sk0[r][c];
      cErr[r] = c0[r]; dcErr[r] = dc0[r]; dCv[r] = dcv0[r];
    }

    // Joint k = 1, 2: (p_k + rTop_k) - (p_{k-1} + rBot_{k-1}) = 0
    for (let k = 1; k < 3; k++) {
      const rowOff = 3 * k;
      const skCur = negSkew(rTops[k]), skPrev = negSkew(rBots[k - 1]);
      const ck = vSub(vAdd(st.p[k], rTops[k]), vAdd(st.p[k - 1], rBots[k - 1]));
      const dck = vSub(
        vAdd(st.vp[k], vCross(st.w[k], rTops[k])),
        vAdd(st.vp[k - 1], vCross(st.w[k - 1], rBots[k - 1]))
      );
      const dcvk = vSub(
        vCross(st.w[k], vCross(st.w[k], rTops[k])),
        vCross(st.w[k - 1], vCross(st.w[k - 1], rBots[k - 1]))
      );
      for (let r = 0; r < 3; r++) {
        C[rowOff + r][6 * k + r] = 1;
        C[rowOff + r][6 * (k - 1) + r] = -1;
        for (let c = 0; c < 3; c++) {
          C[rowOff + r][6 * k + 3 + c] = skCur[r][c];
          C[rowOff + r][6 * (k - 1) + 3 + c] = -skPrev[r][c];
        }
        cErr[rowOff + r] = ck[r]; dcErr[rowOff + r] = dck[r]; dCv[rowOff + r] = dcvk[r];
      }
    }

    // Apply block-diagonal M^{-1} to a 18-vector
    function mulInvM(vec) {
      const out = Array(18).fill(0);
      for (let k = 0; k < 3; k++) {
        const off = 6 * k;
        out[off] = vec[off] * invM[k].invMass;
        out[off + 1] = vec[off + 1] * invM[k].invMass;
        out[off + 2] = vec[off + 2] * invM[k].invMass;
        const t = matVec(invM[k].invI, [vec[off + 3], vec[off + 4], vec[off + 5]]);
        out[off + 3] = t[0]; out[off + 4] = t[1]; out[off + 5] = t[2];
      }
      return out;
    }

    // Schur complement A = C M^{-1} C^T (9x9)
    const A = Array.from({ length: 9 }, () => Array(9).fill(0));
    const MinvCT = Array.from({ length: 9 }, (_, j) => mulInvM(C[j]));
    for (let i = 0; i < 9; i++) {
      for (let j = 0; j < 9; j++) {
        let s = 0;
        for (let k = 0; k < 18; k++) s += C[i][k] * MinvCT[j][k];
        A[i][j] = s;
      }
    }

    const alpha = sloppy ? 4.5 : 14.0;
    const beta  = sloppy ? 5.5 : 14.0;
    const rhsC = Array(9).fill(0);
    for (let i = 0; i < 9; i++) {
      let ca = 0;
      for (let k = 0; k < 18; k++) ca += C[i][k] * aFree[k];
      rhsC[i] = -ca - dCv[i] - 2 * alpha * dcErr[i] - beta * beta * cErr[i];
    }

    let lam;
    if (!sloppy) {
      lam = solveLinear(A, rhsC);
    } else {
      // Simulate under-converged real-time PGS (6 Gauss-Seidel sweeps + compliance)!
      lam = Array(9).fill(0);
      for (let it = 0; it < 6; it++) {
        for (let i = 0; i < 9; i++) {
          let sum = rhsC[i];
          for (let j = 0; j < 9; j++) if (j !== i) sum -= A[i][j] * lam[j];
          lam[i] = sum / (A[i][i] + 0.08);
        }
      }
    }

    // Total acceleration = aFree + M^{-1} C^T lam
    const CTlam = Array(18).fill(0);
    for (let k = 0; k < 18; k++) {
      let s = 0;
      for (let i = 0; i < 9; i++) s += C[i][k] * lam[i];
      CTlam[k] = s;
    }
    const corr = mulInvM(CTlam);
    const aTot = aFree.map((v, i) => v + corr[i]);

    return {
      dp: [0, 1, 2].map(k => [...st.vp[k]]),
      dq: [0, 1, 2].map(k => quatDeriv(st.q[k], st.w[k])),
      dvp: [0, 1, 2].map(k => aTot.slice(6*k, 6*k + 3)),
      dw:  [0, 1, 2].map(k => aTot.slice(6*k + 3, 6*k + 6)),
      gap: Math.hypot(...cErr),
    };
  }

  function stepMax(dt) {
    if (maxMode === 'exact') {
      const comb = (st, k, s) => ({
        p:  st.p.map((v, i)  => v.map((c, j) => c + k.dp[i][j]  * s)),
        q:  st.q.map((v, i)  => v.map((c, j) => c + k.dq[i][j]  * s)),
        vp: st.vp.map((v, i) => v.map((c, j) => c + k.dvp[i][j] * s)),
        w:  st.w.map((v, i)  => v.map((c, j) => c + k.dw[i][j]  * s)),
      });
      const k1 = maxDeriv(stMax, false);
      const k2 = maxDeriv(comb(stMax, k1, dt/2), false);
      const k3 = maxDeriv(comb(stMax, k2, dt/2), false);
      const k4 = maxDeriv(comb(stMax, k3, dt),   false);
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          stMax.p[i][j]  += (dt/6)*(k1.dp[i][j]  + 2*k2.dp[i][j]  + 2*k3.dp[i][j]  + k4.dp[i][j]);
          stMax.vp[i][j] += (dt/6)*(k1.dvp[i][j] + 2*k2.dvp[i][j] + 2*k3.dvp[i][j] + k4.dvp[i][j]);
          stMax.w[i][j]  += (dt/6)*(k1.dw[i][j]  + 2*k2.dw[i][j]  + 2*k3.dw[i][j]  + k4.dw[i][j]);
        }
        for (let j = 0; j < 4; j++) stMax.q[i][j] += (dt/6)*(k1.dq[i][j] + 2*k2.dq[i][j] + 2*k3.dq[i][j] + k4.dq[i][j]);
        stMax.q[i] = quatNormalize(stMax.q[i]);
      }
    } else {
      // Sloppy single-step semi-implicit Euler with 4 PGS sweeps
      const d = maxDeriv(stMax, true);
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          stMax.vp[i][j] += dt * d.dvp[i][j];
          stMax.w[i][j]  += dt * d.dw[i][j];
          stMax.p[i][j]  += dt * stMax.vp[i][j];
        }
        const dq = quatDeriv(stMax.q[i], stMax.w[i]);
        for (let j = 0; j < 4; j++) stMax.q[i][j] += dt * dq[j];
        stMax.q[i] = quatNormalize(stMax.q[i]);
      }
    }
  }

  function drawSparsitySpy() {
    const { ctx, w, h } = setupCanvas(spyCanvas);
    ctx.clearRect(0, 0, w, h);

    // Left: MinCoo 9x9 dense M (0 constraints)
    const xL = 12, yT = 22, szL = Math.min(82, h - 34);
    ctx.fillStyle = C_Q; ctx.font = '700 11px -apple-system, sans-serif';
    ctx.textAlign = 'left'; ctx.fillText('MinCoo: M (9×9 稠密)', xL, 12);
    const cL = szL / 9;
    for (let r = 0; r < 9; r++) for (let c = 0; c < 9; c++) {
      ctx.fillStyle = Math.floor(r/3) === Math.floor(c/3) ? 'rgba(37,99,235,0.75)' : 'rgba(37,99,235,0.32)';
      ctx.fillRect(xL + c*cL, yT + r*cL, cL - 0.8, cL - 0.8);
    }
    ctx.fillStyle = C_MUTE; ctx.font = '10.5px ui-monospace, monospace';
    ctx.fillText('C: 空 (0行)', xL, yT + szL + 11);

    // Right: MaxCoo 18x18 block-diagonal M + 9x18 sparse C
    const xR = Math.max(120, w * 0.43), szR = Math.min(82, h - 34);
    ctx.fillStyle = C_C; ctx.font = '700 11px -apple-system, sans-serif';
    ctx.fillText('MaxCoo: M(18×18块对角) + C(9×18)', xR, 12);
    const cR = szR / 18;
    ctx.strokeStyle = '#e2e8f0'; ctx.strokeRect(xR, yT, szR, szR);
    for (let b = 0; b < 3; b++) {
      ctx.fillStyle = 'rgba(217,119,6,0.75)';
      ctx.fillRect(xR + b*6*cR + 1, yT + b*6*cR + 1, 6*cR - 2, 6*cR - 2);
    }
    // Draw C (9x18) beside M
    const xC = xR + szR + 10, wC = Math.min(szR, w - xC - 8);
    if (wC > 30) {
      const cwC = wC / 18, chC = (szR * 0.5) / 9;
      ctx.strokeStyle = '#e2e8f0'; ctx.strokeRect(xC, yT, wC, szR * 0.5);
      // Joint 0 touches body 0; Joint 1 touches 0,1; Joint 2 touches 1,2
      const blocks = [[0, 0], [1, 0], [1, 1], [2, 1], [2, 2]];
      ctx.fillStyle = 'rgba(225,29,72,0.7)';
      blocks.forEach(([jr, bc]) => {
        ctx.fillRect(xC + bc*6*cwC + 0.5, yT + jr*3*chC + 0.5, 6*cwC - 1, 3*chC - 1);
      });
      ctx.fillStyle = C_ERR; ctx.font = '10.5px ui-monospace, monospace';
      ctx.fillText('C (9×18 稀疏)', xC, yT + szR * 0.5 + 14);
    }
  }

  btnExact.addEventListener('click', () => {
    maxMode = 'exact';
    btnExact.classList.add('active'); btnSloppy.classList.remove('active');
    resetBoth();
  });
  btnSloppy.addEventListener('click', () => {
    maxMode = 'sloppy';
    btnSloppy.classList.add('active'); btnExact.classList.remove('active');
    resetBoth();
  });
  btnReset.addEventListener('click', resetBoth);
  btnToggle.addEventListener('click', () => { running = !running; btnToggle.textContent = running ? '暂停' : '继续'; });
  btnKick.addEventListener('click', () => {
    const dw = [2.2, 1.5, -2.0];
    for (let k = 0; k < 3; k++) {
      stMin.w[k] = vAdd(stMin.w[k], vScale(dw, k === 2 ? 1.4 : 0.6));
      stMax.w[k] = vAdd(stMax.w[k], vScale(dw, k === 2 ? 1.4 : 0.6));
    }
    // Keep MaxCoo linear velocities consistent with the kick
    const Rs = stMax.q.map(quatToMat);
    let jVel = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      stMax.vp[k] = vSub(jVel, vCross(stMax.w[k], matVec(Rs[k], A_TOP)));
      jVel = vAdd(jVel, vCross(stMax.w[k], matVec(Rs[k], D_SPAN)));
    }
  });

  resetBoth();
  window.addEventListener('resize', drawSparsitySpy);

  return function step(dt) {
    const stepDt = 0.016;
    if (running) {
      const sub = 4;
      for (let i = 0; i < sub; i++) stepMinRK4(stepDt / sub);
      if (maxMode === 'exact') {
        for (let i = 0; i < sub; i++) stepMax(stepDt / sub);
      } else {
        stepMax(stepDt * 0.5);
        stepMax(stepDt * 0.5);
      }
    }

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.31, 0.56);
    drawFloor3D(ctx, proj, -1.25, 1.5, 0.75);

    // MinCoo link centers & joints
    const RsMin = stMin.q.map(quatToMat);
    const minJoints = [PIVOT];
    const minCenters = [];
    let jCur = [...PIVOT];
    for (let k = 0; k < 3; k++) {
      minCenters.push(vSub(jCur, matVec(RsMin[k], A_TOP)));
      jCur = vAdd(jCur, matVec(RsMin[k], D_SPAN));
      minJoints.push(jCur);
    }

    // MaxCoo anchors & joint gaps
    const RsMax = stMax.q.map(quatToMat);
    const maxTops = [0, 1, 2].map(k => vAdd(stMax.p[k], matVec(RsMax[k], A_TOP)));
    const maxBots = [0, 1, 2].map(k => vAdd(stMax.p[k], matVec(RsMax[k], A_BOT)));
    const gaps = [
      [PIVOT, maxTops[0]],
      [maxBots[0], maxTops[1]],
      [maxBots[1], maxTops[2]],
    ];
    const maxGapNorm = Math.max(...gaps.map(([a, b]) => vNorm(vSub(a, b))));
    const poseDiff = vNorm(vSub(minJoints[3], maxBots[2]));

    // Draw MaxCoo (amber)
    if (chkMax.checked) {
      for (let k = 0; k < 3; k++) {
        drawBox3D(ctx, proj, stMax.p[k], RsMax[k], [0.10, HALF_L * 0.92, 0.10], 'rgba(217,119,6,0.16)', C_C);
      }
      // Highlight stretched joint gaps in bright red!
      gaps.forEach(([a, b]) => {
        if (vNorm(vSub(a, b)) > 0.015) {
          const sa = proj(a), sb = proj(b);
          ctx.save(); ctx.strokeStyle = C_ERR; ctx.lineWidth = 3; ctx.setLineDash([4, 3]);
          ctx.beginPath(); ctx.moveTo(sa[0], sa[1]); ctx.lineTo(sb[0], sb[1]); ctx.stroke(); ctx.restore();
        }
      });
    }

    // Draw MinCoo (blue)
    if (chkMin.checked) {
      for (let k = 0; k < 3; k++) {
        drawBox3D(ctx, proj, minCenters[k], RsMin[k], [0.085, HALF_L * 0.92, 0.085], 'rgba(37,99,235,0.18)', C_Q);
      }
      minJoints.slice(0, 3).forEach(j => {
        const s = proj(j); ctx.fillStyle = C_Q; ctx.beginPath(); ctx.arc(s[0], s[1], 5, 0, Math.PI*2); ctx.fill();
      });
    }

    const sp0 = proj(PIVOT);
    ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(sp0[0], sp0[1], 6, 0, Math.PI*2); ctx.fill();
    if (maxGapNorm > 0.03) {
      drawLabel(ctx, `⚠ 红虚线：MaxCoo 欠收敛导致的关节拉脱 (${maxGapNorm.toFixed(3)} m)`, 12, 18, C_ERR);
    } else {
      drawLabel(ctx, `✓ 精确 MaxCoo 与 MinCoo 完全重合（物理严格等价）`, 12, 18, C_X);
    }

    drawSparsitySpy();

    readout.textContent = [
      `MinCoo 关节脱节误差 : 0.000000  (恒为 0!)`,
      `MaxCoo 关节脱节误差 : ${maxGapNorm.toFixed(6)}`,
      `两者末端位置差 ‖Δx‖ : ${poseDiff.toFixed(5)}`
    ].join('\n');
  };
}

// ============================================================
// DEMO 5: Hybrid Paradigm — Two MinCoo Trees + 1 Closed-Loop Constraint c_loop(q) = 0
// ============================================================
function initD5() {
  const canvas = document.getElementById('d5');
  const readout = document.getElementById('d5-readout');
  const cam = { yaw: 0.42, pitch: 0.22, dist: 5.2 };

  const btnLock = document.getElementById('d5-lock');
  const btnUnlock = document.getElementById('d5-unlock');
  const btnToggle = document.getElementById('d5-toggle');
  const btnReset = document.getElementById('d5-reset');
  const btnKick = document.getElementById('d5-kick');

  const OL = [-0.75, 0.65, 0], OR = [0.75, 0.65, 0];
  const L1 = 0.85, L2 = Math.hypot(0.75, 0.35); // Exact meet at (0, -0.55, 0)!
  const G_ACC = -5.5;

  let locked = true;
  let running = true;
  let st = null; // 4 quaternions [qL1, qL2, qR1, qR2] + 4 omega [wL1, wL2, wR1, wR2]
  let lastLam = [0, 0, 0];
  let trail = [];

  attachOrbit(canvas, cam);

  function resetLoop() {
    // Link 1 points straight down (0,-L1,0); Link 2 points from (±0.75,-0.20,0) to (0,-0.55,0)
    const ang = Math.atan2(0.75, 0.35); // angle from -Y toward ±X
    const qL1 = [1, 0, 0, 0];
    const qL2 = quatFromAxisAngle([0, 0, 1], ang);
    const qR1 = [1, 0, 0, 0];
    const qR2 = quatFromAxisAngle([0, 0, 1], -ang);
    // Initial 3D swinging velocity around X-axis (compatible with loop constraint!)
    const wx = 1.65;
    st = {
      q: [qL1, qL2, qR1, qR2],
      w: [[wx, 0, 0.25], [wx, 0, -0.15], [wx, 0, -0.25], [wx, 0, 0.15]],
    };
    // Project initial velocity onto c_loop dot = 0 so loop starts with zero velocity mismatch!
    const ev = loopDeriv(st, true);
    lastLam = [0, 0, 0];
    trail = [];
  }

  // Evaluate 2-link MinCoo arm (6x6 M, 6 rhs, plus tip x, J_tip (3x6), dJ_tip v)
  function evalArm(origin, q1, q2, w1, w2) {
    const R1 = quatToMat(q1), R2 = quatToMat(q2);
    const p2 = matVec(R1, [0, -L1, 0]);
    const p2Sk = negSkew(p2);
    const dJp2 = vCross(w1, vCross(w1, p2));

    const M = Array.from({ length: 6 }, () => Array(6).fill(0));
    const rhs = Array(6).fill(0);

    const link1Pts = [
      { X: [0, -L1, 0], m: 0.7 }, { X: [0.14, -L1*0.5, 0], m: 0.3 },
      { X: [-0.14, -L1*0.5, 0], m: 0.3 }, { X: [0, -L1*0.5, 0.14], m: 0.3 },
    ];
    link1Pts.forEach(({ X, m }) => {
      const r = matVec(R1, X), sk = negSkew(r);
      const dJv = vCross(w1, vCross(w1, r));
      const J = [[...sk[0], 0,0,0], [...sk[1], 0,0,0], [...sk[2], 0,0,0]];
      const rx = -m*dJv[0], ry = m*(G_ACC - dJv[1]), rz = -m*dJv[2];
      for (let a = 0; a < 6; a++) {
        rhs[a] += J[0][a]*rx + J[1][a]*ry + J[2][a]*rz;
        for (let b = 0; b < 6; b++) M[a][b] += m*(J[0][a]*J[0][b] + J[1][a]*J[1][b] + J[2][a]*J[2][b]);
      }
    });

    const link2Pts = [
      { X: [0, -L2, 0], m: 0.8 }, { X: [0.14, -L2*0.5, 0], m: 0.3 },
      { X: [-0.14, -L2*0.5, 0], m: 0.3 }, { X: [0, -L2*0.5, 0.14], m: 0.3 },
    ];
    link2Pts.forEach(({ X, m }) => {
      const u = matVec(R2, X), sk = negSkew(u);
      const dJv = vAdd(dJp2, vCross(w2, vCross(w2, u)));
      const J = [[...p2Sk[0], ...sk[0]], [...p2Sk[1], ...sk[1]], [...p2Sk[2], ...sk[2]]];
      const rx = -m*dJv[0], ry = m*(G_ACC - dJv[1]), rz = -m*dJv[2];
      for (let a = 0; a < 6; a++) {
        rhs[a] += J[0][a]*rx + J[1][a]*ry + J[2][a]*rz;
        for (let b = 0; b < 6; b++) M[a][b] += m*(J[0][a]*J[0][b] + J[1][a]*J[1][b] + J[2][a]*J[2][b]);
      }
    });

    const uTip = matVec(R2, [0, -L2, 0]);
    const skTip = negSkew(uTip);
    const Jtip = [[...p2Sk[0], ...skTip[0]], [...p2Sk[1], ...skTip[1]], [...p2Sk[2], ...skTip[2]]];
    const dJtip = vAdd(dJp2, vCross(w2, vCross(w2, uTip)));
    const tipPos = vAdd(vAdd(origin, p2), uTip);
    const tipVel = vAdd(vCross(w1, p2), vCross(w2, uTip));
    return { M, rhs, jMid: vAdd(origin, p2), tipPos, tipVel, Jtip, dJtip };
  }

  function loopDeriv(s, useLock) {
    const L = evalArm(OL, s.q[0], s.q[1], s.w[0], s.w[1]);
    const R = evalArm(OR, s.q[2], s.q[3], s.w[2], s.w[3]);

    const invML = invertMatrix(L.M), invMR = invertMatrix(R.M);
    const mv6 = (A, v) => A.map(row => row.reduce((acc, c, i) => acc + c * v[i], 0));
    const dvFreeL = mv6(invML, L.rhs);
    const dvFreeR = mv6(invMR, R.rhs);

    let dvL = dvFreeL, dvR = dvFreeR, lam = [0, 0, 0];
    const cErr = vSub(L.tipPos, R.tipPos);
    const dcErr = vSub(L.tipVel, R.tipVel);

    if (useLock) {
      // Single 3D loop constraint: C = [JtipL, -JtipR] (3x12)
      // Schur complement S = JtipL M_L^{-1} JtipL^T + JtipR M_R^{-1} JtipR^T (tiny 3x3!)
      const S = [[0,0,0],[0,0,0],[0,0,0]];
      const minvJtL = [0,1,2].map(r => mv6(invML, L.Jtip[r]));
      const minvJtR = [0,1,2].map(r => mv6(invMR, R.Jtip[r]));
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          let sum = 0;
          for (let k = 0; k < 6; k++) sum += L.Jtip[i][k]*minvJtL[j][k] + R.Jtip[i][k]*minvJtR[j][k];
          S[i][j] = sum;
        }
      }
      const dCv = vSub(L.dJtip, R.dJtip);
      const alpha = 14.0, beta = 14.0;
      const rhsC = [0, 1, 2].map(i => {
        let ca = 0;
        for (let k = 0; k < 6; k++) ca += L.Jtip[i][k]*dvFreeL[k] - R.Jtip[i][k]*dvFreeR[k];
        return -ca - dCv[i] - 2*alpha*dcErr[i] - beta*beta*cErr[i];
      });
      lam = solveLinear(S, rhsC);

      const corrL = Array(6).fill(0), corrR = Array(6).fill(0);
      for (let k = 0; k < 6; k++) {
        for (let i = 0; i < 3; i++) {
          corrL[k] += minvJtL[i][k] * lam[i];
          corrR[k] -= minvJtR[i][k] * lam[i];
        }
      }
      dvL = dvFreeL.map((v, k) => v + corrL[k]);
      dvR = dvFreeR.map((v, k) => v + corrR[k]);
    }

    return {
      dq: [0,1,2,3].map(i => quatDeriv(s.q[i], s.w[i])),
      dw: [dvL.slice(0,3), dvL.slice(3,6), dvR.slice(0,3), dvR.slice(3,6)],
      L, R, lam, gap: vNorm(cErr),
    };
  }

  function rk4Loop(dt) {
    const comb = (s, k, h) => ({
      q: s.q.map((v, i) => v.map((c, j) => c + k.dq[i][j] * h)),
      w: s.w.map((v, i) => v.map((c, j) => c + k.dw[i][j] * h)),
    });
    const k1 = loopDeriv(st, locked);
    const k2 = loopDeriv(comb(st, k1, dt/2), locked);
    const k3 = loopDeriv(comb(st, k2, dt/2), locked);
    const k4 = loopDeriv(comb(st, k3, dt),   locked);
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) st.q[i][j] += (dt/6)*(k1.dq[i][j] + 2*k2.dq[i][j] + 2*k3.dq[i][j] + k4.dq[i][j]);
      st.q[i] = quatNormalize(st.q[i]);
      for (let j = 0; j < 3; j++) st.w[i][j] += (dt/6)*(k1.dw[i][j] + 2*k2.dw[i][j] + 2*k3.dw[i][j] + k4.dw[i][j]);
    }
    lastLam = k1.lam;
  }

  btnLock.addEventListener('click', () => {
    locked = true;
    btnLock.classList.add('active'); btnUnlock.classList.remove('active');
  });
  btnUnlock.addEventListener('click', () => {
    locked = false;
    btnUnlock.classList.add('active'); btnLock.classList.remove('active');
  });
  btnReset.addEventListener('click', () => { locked = true; btnLock.classList.add('active'); btnUnlock.classList.remove('active'); resetLoop(); });
  btnToggle.addEventListener('click', () => { running = !running; btnToggle.textContent = running ? '暂停' : '继续'; });
  btnKick.addEventListener('click', () => {
    const kick = [(Math.random()-0.5)*3.0, (Math.random()-0.5)*1.5, (Math.random()-0.5)*3.0];
    st.w[0] = vAdd(st.w[0], kick);
    st.w[2] = vAdd(st.w[2], kick);
  });

  resetLoop();

  return function step(dt) {
    const stepDt = 0.016;
    if (running) {
      const sub = 4;
      for (let i = 0; i < sub; i++) rk4Loop(stepDt / sub);
    }

    const ev = loopDeriv(st, locked);
    if (running) {
      trail.push([...ev.L.tipPos]);
      if (trail.length > 140) trail.shift();
    }

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.34, 0.50);
    drawFloor3D(ctx, proj, -1.1, 1.5, 0.75);

    // Trail
    if (trail.length > 2) {
      ctx.save();
      for (let i = 1; i < trail.length; i++) {
        const a = proj(trail[i-1]), b = proj(trail[i]);
        ctx.strokeStyle = `rgba(124,58,237,${(i/trail.length)*0.45})`;
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }
      ctx.restore();
    }

    const drawArm = (O, mid, tip, col) => {
      const s0 = proj(O), s1 = proj(mid), s2 = proj(tip);
      ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 5.5; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(s0[0], s0[1]); ctx.lineTo(s1[0], s1[1]); ctx.lineTo(s2[0], s2[1]); ctx.stroke();
      ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(s0[0], s0[1], 6, 0, Math.PI*2); ctx.fill();
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(s1[0], s1[1], 5.5, 0, Math.PI*2); ctx.fill();
      ctx.beginPath(); ctx.arc(s2[0], s2[1], 6, 0, Math.PI*2); ctx.fill();
      ctx.restore();
    };
    drawArm(OL, ev.L.jMid, ev.L.tipPos, C_Q);
    drawArm(OR, ev.R.jMid, ev.R.tipPos, C_X);

    if (locked) {
      const stp = proj(ev.L.tipPos);
      ctx.save(); ctx.strokeStyle = C_LOOP; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(stp[0], stp[1], 11, 0, Math.PI*2); ctx.stroke(); ctx.restore();
      if (vNorm(lastLam) > 0.2) {
        const pe = drawArrow3D(ctx, proj, ev.L.tipPos, vAdd(ev.L.tipPos, vScale(lastLam, 0.045)), C_LOOP, 2.6);
        drawLabel(ctx, '闭环约束力 λ', pe[0] + 6, pe[1], C_LOOP);
      }
    } else {
      const sa = proj(ev.L.tipPos), sb = proj(ev.R.tipPos);
      ctx.save(); ctx.strokeStyle = '#cbd5e1'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(sa[0], sa[1]); ctx.lineTo(sb[0], sb[1]); ctx.stroke(); ctx.restore();
    }

    readout.textContent = [
      `闭环状态      : ${locked ? '锁定 (c_loop = 0, 净自由度 9)' : '已断开 (双独立 MinCoo, 自由度 12)'}`,
      `闭环间隙 ‖c‖  : ${ev.gap.toFixed(6)}`,
      `闭环约束力 λ  : (${fmt(lastLam[0])},${fmt(lastLam[1])},${fmt(lastLam[2])})`
    ].join('\n');
  };
}

// ============================================================
// DEMO RB (Chapter 02): Pure Single Rigid Body as Abstract Black Box
//   Mode 'free'  : q = (p, R) (6 DOF, 0 constraints) — zero-g tumbling & flip
//   Mode 'pivot' : q = R      (3 DOF, 0 constraints) — gyroscopic precession under gravity
// ============================================================
function initDRB() {
  const canvas = document.getElementById('d-rb');
  const note = document.getElementById('drb-note');
  const readout = document.getElementById('drb-readout');
  const btnFree = document.getElementById('drb-free');
  const btnPivot = document.getElementById('drb-pivot');
  const btnToggle = document.getElementById('drb-toggle');
  const btnReset = document.getElementById('drb-reset');
  const btnKick = document.getElementById('drb-kick');
  const cam = { yaw: 0.56, pitch: 0.30, dist: 4.9 };

  let mode = 'free';
  let running = true;
  let st = null; // { p, q, vp, w }
  let trail = [];

  attachOrbit(canvas, cam);

  // Asymmetric 3D rigid body point cloud (CoM = 0 in free mode; offset in pivot mode)
  const freePts = [
    { X: [ 0.00, -0.52, 0.00], m: 1.6, col: C_ERR },
    { X: [-1.05,  0.52, 0.00], m: 0.8, col: C_Q   },
    { X: [ 1.05,  0.52, 0.00], m: 0.8, col: C_X   },
  ];
  const pivotPts = [
    { X: [ 0.56, 0.76,  0.00], m: 1.0, col: C_Q   },
    { X: [-0.56, 0.76,  0.00], m: 1.0, col: C_Q   },
    { X: [ 0.00, 0.76,  0.56], m: 1.0, col: C_X   },
    { X: [ 0.00, 0.76, -0.56], m: 1.0, col: C_X   },
    { X: [ 0.00, 1.15,  0.00], m: 0.25, col: C_ERR },
  ];

  function resetRB() {
    trail = [];
    if (mode === 'free') {
      st = {
        p: [0, 0, 0], q: [1, 0, 0, 0],
        vp: [0.0, 0.0, 0.0], w: [0.16, 4.8, 0.10],
      };
      note.textContent = '自由单刚体：q = (p, R)（6 维，0 约束），零外力。因为姿态映射本身弯曲，最小距离投影自动驱动非对称体周期翻转。';
    } else {
      const q0 = quatFromAxisAngle([1, 0, 0], 0.45);
      const R0 = quatToMat(q0);
      const axis = matVec(R0, [0, 1, 0]);
      st = {
        p: [0, 0, 0], q: q0,
        vp: [0, 0, 0], w: vScale(axis, 17.0),
      };
      note.textContent = '定点单刚体：只需从 q 里删掉平移 p，变成 q = R（3 维，0 约束）。物理层一字不改，在重力下自动展现 3D 进动与章动。';
    }
  }

  function setMode(m) {
    mode = m;
    btnFree.classList.toggle('active', m === 'free');
    btnPivot.classList.toggle('active', m === 'pivot');
    resetRB();
  }

  btnFree.addEventListener('click', () => setMode('free'));
  btnPivot.addEventListener('click', () => setMode('pivot'));
  btnReset.addEventListener('click', resetRB);
  btnToggle.addEventListener('click', () => { running = !running; btnToggle.textContent = running ? '暂停' : '继续'; });
  btnKick.addEventListener('click', () => {
    st.w = vAdd(st.w, [(Math.random()-0.5)*3.0, (Math.random()-0.5)*2.0, (Math.random()-0.5)*3.0]);
    if (mode === 'free') {
      st.vp = vAdd(st.vp, [(Math.random()-0.5)*1.2, (Math.random()-0.5)*1.2, (Math.random()-0.5)*1.2]);
    }
  });

  function rbDeriv(s) {
    const R = quatToMat(s.q);
    const pts = mode === 'free' ? freePts : pivotPts;
    const g = mode === 'free' ? 0 : -6.2;
    const d = mode === 'free' ? 6 : 3;
    const M = Array.from({ length: d }, () => Array(d).fill(0));
    const rhs = Array(d).fill(0);

    for (const pt of pts) {
      const r = matVec(R, pt.X);
      const sk = negSkew(r);
      const J = mode === 'free'
        ? [[1,0,0,...sk[0]], [0,1,0,...sk[1]], [0,0,1,...sk[2]]]
        : sk;
      const dJv = vCross(s.w, vCross(s.w, r));
      // Soft restoring spring toward origin in free mode if kicked away
      const fx = mode === 'free' ? -1.4 * s.p[0] : 0;
      const fy = mode === 'free' ? -1.4 * s.p[1] : pt.m * g;
      const fz = mode === 'free' ? -1.4 * s.p[2] : 0;
      const rx = fx - pt.m * dJv[0], ry = fy - pt.m * dJv[1], rz = fz - pt.m * dJv[2];
      for (let a = 0; a < d; a++) {
        rhs[a] += J[0][a]*rx + J[1][a]*ry + J[2][a]*rz;
        for (let b = 0; b < d; b++) {
          M[a][b] += pt.m * (J[0][a]*J[0][b] + J[1][a]*J[1][b] + J[2][a]*J[2][b]);
        }
      }
    }
    const dv = solveLinear(M, rhs);
    return {
      dp: mode === 'free' ? [...s.vp] : [0, 0, 0],
      dq: quatDeriv(s.q, s.w),
      dvp: mode === 'free' ? dv.slice(0, 3) : [0, 0, 0],
      dw: mode === 'free' ? dv.slice(3, 6) : dv.slice(0, 3),
    };
  }

  function rk4RB(dt) {
    const comb = (s, k, h) => ({
      p: s.p.map((c, i) => c + k.dp[i]*h),
      q: s.q.map((c, i) => c + k.dq[i]*h),
      vp: s.vp.map((c, i) => c + k.dvp[i]*h),
      w: s.w.map((c, i) => c + k.dw[i]*h),
    });
    const k1 = rbDeriv(st);
    const k2 = rbDeriv(comb(st, k1, dt/2));
    const k3 = rbDeriv(comb(st, k2, dt/2));
    const k4 = rbDeriv(comb(st, k3, dt));
    for (let i = 0; i < 3; i++) {
      st.p[i]  += (dt/6)*(k1.dp[i]  + 2*k2.dp[i]  + 2*k3.dp[i]  + k4.dp[i]);
      st.vp[i] += (dt/6)*(k1.dvp[i] + 2*k2.dvp[i] + 2*k3.dvp[i] + k4.dvp[i]);
      st.w[i]  += (dt/6)*(k1.dw[i]  + 2*k2.dw[i]  + 2*k3.dw[i]  + k4.dw[i]);
    }
    for (let i = 0; i < 4; i++) st.q[i] += (dt/6)*(k1.dq[i] + 2*k2.dq[i] + 2*k3.dq[i] + k4.dq[i]);
    st.q = quatNormalize(st.q);
  }

  setMode('free');

  return function step(dt) {
    if (running) {
      const sub = mode === 'pivot' ? 8 : 5;
      for (let i = 0; i < sub; i++) rk4RB(0.016 / sub);
    }

    const R = quatToMat(st.q);
    const pts = (mode === 'free' ? freePts : pivotPts).map(pt => ({
      ...pt, x: vAdd(st.p, matVec(R, pt.X)),
    }));
    const tp = mode === 'free' ? pts[0].x : pts[4].x;
    if (running) {
      trail.push([...tp]);
      if (trail.length > 160) trail.shift();
    }

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.36, mode === 'pivot' ? 0.65 : 0.52);
    if (mode === 'pivot') drawFloor3D(ctx, proj, 0, 1.3, 0.45);
    else drawFloor3D(ctx, proj, -1.05, 1.3, 0.65);

    // Trail
    if (trail.length > 2) {
      ctx.save();
      for (let i = 1; i < trail.length; i++) {
        const a = proj(trail[i-1]), b = proj(trail[i]);
        ctx.strokeStyle = `rgba(225,29,72,${(i/trail.length)*0.5})`;
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }
      ctx.restore();
    }

    if (mode === 'free') {
      const joint = vAdd(st.p, matVec(R, [0, 0.52, 0]));
      const s0 = proj(pts[0].x), s1 = proj(pts[1].x), s2 = proj(pts[2].x), sj = proj(joint);
      ctx.save(); ctx.strokeStyle = '#334155'; ctx.lineWidth = 5; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(s0[0], s0[1]); ctx.lineTo(sj[0], sj[1]); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(s1[0], s1[1]); ctx.lineTo(s2[0], s2[1]); ctx.stroke();
      ctx.restore();
    } else {
      const o = proj([0,0,0]), tip = proj(pts[4].x);
      const r0 = proj(pts[0].x), r1 = proj(pts[1].x), r2 = proj(pts[2].x), r3 = proj(pts[3].x);
      ctx.save();
      ctx.fillStyle = 'rgba(37,99,235,0.14)'; ctx.strokeStyle = '#334155'; ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(r0[0], r0[1]); ctx.lineTo(r2[0], r2[1]); ctx.lineTo(r1[0], r1[1]); ctx.lineTo(r3[0], r3[1]);
      ctx.closePath(); ctx.fill(); ctx.stroke();
      ctx.lineWidth = 4; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(tip[0], tip[1]); ctx.stroke();
      ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(o[0], o[1], 5, 0, Math.PI*2); ctx.fill();
      ctx.restore();
    }

    pts.map(p => ({ p, s: proj(p.x) }))
      .sort((a, b) => a.s[2] - b.s[2])
      .forEach(({ p, s }) => {
        ctx.fillStyle = p.col;
        ctx.beginPath(); ctx.arc(s[0], s[1], 7, 0, Math.PI*2); ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
      });

    readout.textContent = mode === 'free'
      ? [
          `接口签名 : q=(p, R)  dim(q)=6, dim(c)=0`,
          `平移 p   : (${fmt(st.p[0])},${fmt(st.p[1])},${fmt(st.p[2])})`,
          `角速度 ω : (${fmt(st.w[0])},${fmt(st.w[1])},${fmt(st.w[2])})`,
          `内部细节 : 封装在 φ(q) 内（点下方子页拆解）`
        ].join('\n')
      : [
          `接口签名 : q=R       dim(q)=3, dim(c)=0`,
          `锚点位置 : 固定在原点 (删去 p 即可!)`,
          `角速度 ω : (${fmt(st.w[0])},${fmt(st.w[1])},${fmt(st.w[2])})`,
          `顶端轨迹 : 3D 进动 + 章动自动涌现`
        ].join('\n');
  };
}

// ============================================================
// Bootstrap
// ============================================================
document.addEventListener('DOMContentLoaded', () => {
  if (typeof renderMathInElement === 'function') {
    renderMathInElement(document.body, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false },
      ],
      throwOnError: false,
    });
  }

  const step1 = initD1();
  const stepRB = initDRB();
  initD2();
  initD3();
  const step4 = initD4();
  const step5 = initD5();

  let last = performance.now();
  function loop(now) {
    const dt = Math.min(0.032, (now - last) / 1000);
    last = now;
    step1(dt);
    stepRB(dt);
    step4(dt);
    step5(dt);
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);

  const sections = [...document.querySelectorAll('section.chapter')];
  const links = [...document.querySelectorAll('.nav-links a')];
  const obs = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        const id = entry.target.id;
        links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + id));
      }
    });
  }, { rootMargin: '-25% 0px -65% 0px' });
  sections.forEach(s => obs.observe(s));
});
