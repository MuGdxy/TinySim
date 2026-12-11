'use strict';

const C_Q    = '#2563eb';
const C_X    = '#0d9488';
const C_C    = '#d97706';
const C_LOOP = '#7c3aed';
const C_ERR  = '#e11d48';
const C_INK  = '#141824';
const C_MUTE = '#828ca1';

function fmt(v, d = 2) {
  const s = (Math.abs(v) < 1e-9 ? 0 : v).toFixed(d);
  return s.startsWith('-') ? s : ' ' + s;
}

const vAdd   = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const vSub   = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const vScale = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
const vDot   = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const vNorm  = a => Math.hypot(a[0], a[1], a[2]);
const vUnit  = a => { const n = vNorm(a) || 1; return [a[0]/n, a[1]/n, a[2]/n]; };
const vCross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];

const I3 = () => [[1,0,0],[0,1,0],[0,0,1]];
function matVec(R, v) {
  return [
    R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2],
    R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2],
    R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2],
  ];
}
function matMul(A, B) {
  const C = [[0,0,0],[0,0,0],[0,0,0]];
  for (let i=0;i<3;i++) for (let j=0;j<3;j++) for (let k=0;k<3;k++) C[i][j] += A[i][k]*B[k][j];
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
function negSkew(r) { return [[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]]; }

// Rigid transform T = { R, t }, compose T1 * T2
const tfIdentity = () => ({ R: I3(), t: [0,0,0] });
const tfMul = (A, B) => ({ R: matMul(A.R, B.R), t: vAdd(A.t, matVec(A.R, B.t)) });
const tfPoint = (T, p) => vAdd(T.t, matVec(T.R, p));

function quatNormalize(q) { const n = Math.hypot(...q) || 1; return q.map(c => c/n); }
function quatToMat(q) {
  const [w,x,y,z] = q;
  return [
    [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
    [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
    [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)],
  ];
}
function quatDeriv(q, w) {
  return [
    0.5*(-w[0]*q[1]-w[1]*q[2]-w[2]*q[3]),
    0.5*( w[0]*q[0]+w[1]*q[3]-w[2]*q[2]),
    0.5*(-w[0]*q[3]+w[1]*q[0]+w[2]*q[1]),
    0.5*( w[0]*q[2]-w[1]*q[1]+w[2]*q[0]),
  ];
}
function solveLinear(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col=0; col<n; col++) {
    let pivot = col;
    for (let r=col+1; r<n; r++) if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    if (Math.abs(M[pivot][col]) < 1e-12) continue;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const d = M[col][col];
    for (let k=col; k<=n; k++) M[col][k] /= d;
    for (let r=0; r<n; r++) if (r !== col) {
      const f = M[r][col];
      for (let k=col; k<=n; k++) M[r][k] -= f * M[col][k];
    }
  }
  return M.map(row => row[n]);
}

// ============================================================
// 3D Canvas & Drawing Helpers
// ============================================================
function setupCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.parentElement.getBoundingClientRect();
  const w = Math.max(200, Math.floor(rect.width));
  const h = Math.max(200, Math.floor(rect.height));
  if (canvas.width !== w*dpr || canvas.height !== h*dpr) { canvas.width = w*dpr; canvas.height = h*dpr; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}
function attachOrbit(canvas, cam, onUpdate) {
  let dragging = false, lx = 0, ly = 0;
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId); dragging = true; lx = e.clientX; ly = e.clientY; canvas.style.cursor = 'grabbing';
  });
  canvas.addEventListener('pointermove', e => {
    if (!dragging) return;
    cam.yaw += (e.clientX - lx)*0.009;
    cam.pitch = Math.max(-1.35, Math.min(1.35, cam.pitch + (e.clientY - ly)*0.009));
    lx = e.clientX; ly = e.clientY;
    if (onUpdate) onUpdate();
  });
  const end = () => { dragging = false; canvas.style.cursor = 'grab'; };
  canvas.addEventListener('pointerup', end); canvas.addEventListener('pointercancel', end);
}
function makeProjector(w, h, cam, scaleMul = 0.34, cyRatio = 0.54) {
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const scale = Math.min(w, h) * scaleMul, dist = cam.dist || 5.2;
  return function proj(p) {
    const x1 = cy*p[0] + sy*p[2], z1 = -sy*p[0] + cy*p[2];
    const y2 = cp*p[1] - sp*z1,   z2 =  sp*p[1] + cp*z1;
    const persp = dist / Math.max(0.8, dist - z2);
    return [w*0.5 + x1*scale*persp, h*cyRatio - y2*scale*persp, z2];
  };
}
function drawArrow2D(ctx, x1, y1, x2, y2, color, width = 2.2, dashed = false, headLen = 8) {
  const dx = x2-x1, dy = y2-y1, len = Math.hypot(dx, dy);
  if (len < 2.5) return;
  const ux = dx/len, uy = dy/len, hl = Math.min(headLen, len*0.45);
  ctx.save();
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width; ctx.lineCap = 'round';
  if (dashed) ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - ux*hl*0.65, y2 - uy*hl*0.65); ctx.stroke();
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - ux*hl - uy*hl*0.46, y2 - uy*hl + ux*hl*0.46);
  ctx.lineTo(x2 - ux*hl + uy*hl*0.46, y2 - uy*hl - ux*hl*0.46);
  ctx.closePath(); ctx.fill(); ctx.restore();
}
function drawArrow3D(ctx, proj, a, b, color, width = 2.2, dashed = false, headLen = 7.5) {
  const pa = proj(a), pb = proj(b);
  drawArrow2D(ctx, pa[0], pa[1], pb[0], pb[1], color, width, dashed, headLen);
  return pb;
}
function drawLabel(ctx, text, x, y, color = C_INK, align = 'left') {
  ctx.save();
  ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.textAlign = align; ctx.textBaseline = 'middle';
  ctx.lineWidth = 3.5; ctx.strokeStyle = 'rgba(251,252,254,0.92)';
  ctx.strokeText(text, x, y); ctx.fillStyle = color; ctx.fillText(text, x, y); ctx.restore();
}
function drawFloor3D(ctx, proj, y = -0.95, half = 1.4, step = 0.7) {
  ctx.save(); ctx.strokeStyle = '#e5e9f2'; ctx.lineWidth = 1;
  for (let v=-half; v<=half+1e-6; v+=step) {
    const a1=proj([v,y,-half]), b1=proj([v,y,half]), a2=proj([-half,y,v]), b2=proj([half,y,v]);
    ctx.beginPath(); ctx.moveTo(a1[0],a1[1]); ctx.lineTo(b1[0],b1[1]); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(a2[0],a2[1]); ctx.lineTo(b2[0],b2[1]); ctx.stroke();
  }
  ctx.restore();
}
function drawFrame3D(ctx, proj, T, len = 0.42, alpha = 1.0) {
  ctx.save(); ctx.globalAlpha = alpha;
  drawArrow3D(ctx, proj, T.t, tfPoint(T, [len,0,0]), '#ef4444', 1.8, false, 5.5);
  drawArrow3D(ctx, proj, T.t, tfPoint(T, [0,len,0]), '#16a34a', 1.8, false, 5.5);
  drawArrow3D(ctx, proj, T.t, tfPoint(T, [0,0,len]), '#2563eb', 1.8, false, 5.5);
  ctx.restore();
}
function drawBox3D(ctx, proj, center, R, halfSize, fillCol, strokeCol) {
  const [hx, hy, hz] = halfSize;
  const verts = [];
  for (const sx of [-hx, hx]) for (const sy of [-hy, hy]) for (const sz of [-hz, hz]) {
    verts.push(vAdd(center, matVec(R, [sx, sy, sz])));
  }
  const p2 = verts.map(proj);
  const faces = [[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]
    .map(f => ({ f, z: f.reduce((a, i) => a + p2[i][2], 0)/4 })).sort((a,b) => a.z - b.z);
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
// AD1: 4 Atomic Joint Primitives (Fixed, Revolute, Prismatic, Free)
// ============================================================
function initAD1() {
  const canvas = document.getElementById('ad1');
  const readout = document.getElementById('ad1-readout');
  const cam = { yaw: 0.56, pitch: 0.32, dist: 4.8 };
  const btns = {
    fixed: document.getElementById('ad1-fixed'),
    rev:   document.getElementById('ad1-rev'),
    pris:  document.getElementById('ad1-pris'),
    free:  document.getElementById('ad1-free'),
  };
  const r1 = document.getElementById('ad1-r1'), r2 = document.getElementById('ad1-r2'), r3 = document.getElementById('ad1-r3');
  const l1 = document.getElementById('ad1-l1'), l2 = document.getElementById('ad1-l2'), l3 = document.getElementById('ad1-l3');
  const s1 = document.getElementById('ad1-s1'), s2 = document.getElementById('ad1-s2'), s3 = document.getElementById('ad1-s3');
  const v1 = document.getElementById('ad1-v1'), v2 = document.getElementById('ad1-v2'), v3 = document.getElementById('ad1-v3');

  let mode = 'rev';
  function setMode(m) {
    mode = m;
    Object.entries(btns).forEach(([k, b]) => b.classList.toggle('active', k === m));
    if (m === 'fixed') {
      r1.style.display = 'none'; r2.style.display = 'none'; r3.style.display = 'none';
    } else if (m === 'rev') {
      r1.style.display = ''; r2.style.display = 'none'; r3.style.display = 'none';
      l1.textContent = '转角 θ (rad)'; s1.min = -3.14; s1.max = 3.14; s1.value = 0.75;
    } else if (m === 'pris') {
      r1.style.display = ''; r2.style.display = 'none'; r3.style.display = 'none';
      l1.textContent = '滑移量 s'; s1.min = -0.8; s1.max = 0.9; s1.value = 0.45;
    } else {
      r1.style.display = ''; r2.style.display = ''; r3.style.display = '';
      l1.textContent = '平移 p_x'; s1.min = -0.9; s1.max = 0.9; s1.value = 0.40;
      l2.textContent = '平移 p_y'; s2.min = -0.7; s2.max = 0.7; s2.value = 0.30;
      l3.textContent = '三维旋转角'; s3.min = -3.14; s3.max = 3.14; s3.value = 0.65;
    }
    render();
  }

  Object.entries(btns).forEach(([k, b]) => b.addEventListener('click', () => setMode(k)));
  [s1, s2, s3].forEach(s => s.addEventListener('input', render));
  attachOrbit(canvas, cam, render);

  function render() {
    const a1 = parseFloat(s1.value), a2 = parseFloat(s2.value), a3 = parseFloat(s3.value);
    v1.textContent = a1.toFixed(2); v2.textContent = a2.toFixed(2); v3.textContent = a3.toFixed(2);

    let T = tfIdentity(), col = C_X, note = '';
    if (mode === 'fixed') {
      T = { R: rotAxis([0, 0, 1], 0.35), t: [0.55, 0.25, 0] };
      col = C_Q; note = '0 维常量偏置 T_fixed';
    } else if (mode === 'rev') {
      T = { R: rotAxis([0, 1, 0], a1), t: [0, 0, 0] };
      col = C_X; note = '1 维转动副 Rot(Y, θ)';
    } else if (mode === 'pris') {
      T = { R: I3(), t: [a1, 0, 0] };
      col = C_C; note = '1 维移动副 Trans(X, s)';
    } else {
      T = { R: rotAxis([0.4, 0.8, 0.4], a3), t: [a1, a2, 0.2*Math.sin(a3)] };
      col = C_LOOP; note = '6 维自由副 (p, R)';
    }

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.35, 0.55);
    drawFloor3D(ctx, proj, -0.85, 1.3, 0.65);

    // Parent frame at origin (faded)
    drawBox3D(ctx, proj, [0, 0, 0], I3(), [0.16, 0.16, 0.16], 'rgba(148,163,184,0.14)', '#94a3b8');
    drawFrame3D(ctx, proj, tfIdentity(), 0.55, 0.5);

    // Highlight axis for rev/pris
    if (mode === 'rev') {
      const pTop = drawArrow3D(ctx, proj, [0, -0.75, 0], [0, 0.95, 0], C_X, 2.2, true, 7);
      drawLabel(ctx, '转轴 u', pTop[0]+6, pTop[1], C_X);
    } else if (mode === 'pris') {
      const pEnd = drawArrow3D(ctx, proj, [-0.95, 0, 0], [1.1, 0, 0], C_C, 2.2, true, 7);
      drawLabel(ctx, '滑轨 u', pEnd[0]+6, pEnd[1], C_C);
    }

    // Child link body offset along local +X so rotation/translation is super obvious
    const childCenter = tfPoint(T, [0.48, 0, 0]);
    drawBox3D(ctx, proj, childCenter, T.R, [0.42, 0.14, 0.18], col + '26', col);
    drawFrame3D(ctx, proj, T, 0.45, 1.0);
    if (vNorm(T.t) > 0.04) drawArrow3D(ctx, proj, [0,0,0], T.t, col, 2.2, true);

    const R = T.R, t = T.t;
    readout.textContent = [
      `${note} — 4×4 矩阵 T_joint(q):`,
      `[${fmt(R[0][0])} ${fmt(R[0][1])} ${fmt(R[0][2])} | ${fmt(t[0])}]`,
      `[${fmt(R[1][0])} ${fmt(R[1][1])} ${fmt(R[1][2])} | ${fmt(t[1])}]`,
      `[${fmt(R[2][0])} ${fmt(R[2][1])} ${fmt(R[2][2])} | ${fmt(t[2])}]`,
      `[ 0.00  0.00  0.00 |  1.00]`
    ].join('\n');
  }
  window.addEventListener('resize', render);
  setMode('rev');
}

// ============================================================
// AD2: Composite Joints Built by Multiplying 1-DOF Primitives
// ============================================================
function initAD2() {
  const canvas = document.getElementById('ad2');
  const readout = document.getElementById('ad2-readout');
  const cam = { yaw: 0.56, pitch: 0.30, dist: 4.9 };

  const btns = {
    cyl:    document.getElementById('ad2-cyl'),
    planar: document.getElementById('ad2-planar'),
    univ:   document.getElementById('ad2-univ'),
    sph:    document.getElementById('ad2-sph'),
  };
  const s1 = document.getElementById('ad2-s1'), s2 = document.getElementById('ad2-s2'), s3 = document.getElementById('ad2-s3');
  const v1 = document.getElementById('ad2-v1'), v2 = document.getElementById('ad2-v2'), v3 = document.getElementById('ad2-v3');
  const l1 = document.getElementById('ad2-l1'), l2 = document.getElementById('ad2-l2'), l3 = document.getElementById('ad2-l3');
  const r3 = document.getElementById('ad2-r3');

  const specs = {
    cyl:    { name:'圆柱副 (2维)', steps:[['pris',[0,1,0],'移Y'], ['rev',[0,1,0],'转Y']], init:[0.35, 0.9, 0] },
    planar: { name:'平面副 (3维)', steps:[['pris',[1,0,0],'移X'], ['pris',[0,0,1],'移Z'], ['rev',[0,1,0],'转Y']], init:[0.45, 0.35, 0.7] },
    univ:   { name:'万向节 (2维)', steps:[['rev',[1,0,0],'转X'], ['rev',[0,1,0],'转Y']], init:[0.55, 0.75, 0] },
    sph:    { name:'三轴球铰 (3维)', steps:[['rev',[1,0,0],'转X'], ['rev',[0,1,0],'转Y'], ['rev',[0,0,1],'转Z']], init:[0.45, 0.65, 0.50] },
  };
  let mode = 'cyl';

  function setMode(m) {
    mode = m;
    Object.entries(btns).forEach(([k, b]) => b.classList.toggle('active', k === m));
    const sp = specs[m];
    l1.textContent = sp.steps[0][2]; l2.textContent = sp.steps[1][2];
    s1.value = sp.init[0]; s2.value = sp.init[1];
    if (sp.steps.length === 3) {
      r3.style.display = ''; l3.textContent = sp.steps[2][2]; s3.value = sp.init[2];
    } else { r3.style.display = 'none'; }
    render();
  }

  Object.entries(btns).forEach(([k, b]) => b.addEventListener('click', () => setMode(k)));
  [s1, s2, s3].forEach(s => s.addEventListener('input', render));
  attachOrbit(canvas, cam, render);

  function render() {
    const vals = [parseFloat(s1.value), parseFloat(s2.value), parseFloat(s3.value)];
    v1.textContent = vals[0].toFixed(2); v2.textContent = vals[1].toFixed(2); v3.textContent = vals[2].toFixed(2);
    const sp = specs[mode];

    let T = tfIdentity();
    const frames = [T];
    sp.steps.forEach(([kind, ax], idx) => {
      const qk = vals[idx];
      const stepT = kind === 'pris'
        ? { R: I3(), t: vScale(ax, qk * 0.6) }
        : { R: rotAxis(ax, qk), t: [0, 0, 0] };
      T = tfMul(T, stepT);
      frames.push(T);
    });

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.35, 0.55);
    drawFloor3D(ctx, proj, -0.85, 1.3, 0.65);

    // Intermediate frames (faded -> full)
    frames.forEach((F, idx) => {
      const alpha = idx === frames.length - 1 ? 1.0 : 0.32 + 0.2 * idx;
      drawFrame3D(ctx, proj, F, idx === frames.length - 1 ? 0.52 : 0.36, alpha);
      if (idx > 0 && vNorm(vSub(F.t, frames[idx-1].t)) > 0.03) {
        drawArrow3D(ctx, proj, frames[idx-1].t, F.t, C_C, 2.0, true, 6.5);
      }
    });

    // Final attached rigid body
    const bodyCenter = tfPoint(T, [0.46, 0.05, 0]);
    drawBox3D(ctx, proj, bodyCenter, T.R, [0.38, 0.14, 0.22], 'rgba(37,99,235,0.16)', C_Q);

    const chainStr = sp.steps.map(([k, _, lbl], i) => `${lbl}(${vals[i].toFixed(2)})`).join(' · ');
    readout.textContent = [
      `${sp.name} 拆解公式:`,
      `T = ${chainStr}`,
      `完全由 ${sp.steps.length} 个 1 维基本副矩阵相乘得到！`,
      `无需任何特殊关节代码。`
    ].join('\n');
  }
  window.addEventListener('resize', render);
  setMode('cyl');
}

// ============================================================
// AD3: Universal 4-Primitive Tree Engine -> 4 Complex 3D Robots
// ============================================================
function initAD3() {
  const canvas = document.getElementById('ad3');
  const jBtnsBox = document.getElementById('ad3-joint-btns');
  const sl = document.getElementById('ad3-sl');
  const slLbl = document.getElementById('ad3-sl-lbl');
  const slVal = document.getElementById('ad3-sl-val');
  const readout = document.getElementById('ad3-readout');
  const cam = { yaw: 0.62, pitch: 0.30, dist: 5.4 };

  const robotBtns = {
    quad:   document.getElementById('ad3-quad'),
    human:  document.getElementById('ad3-human'),
    gantry: document.getElementById('ad3-gantry'),
    arm:    document.getElementById('ad3-arm'),
  };

  // Every node: { id, name, parent, type: 'free'|'fixed'|'rev'|'pris', axis, off:[x,y,z], box:{c,h}, q }
  function buildTemplates() {
    return {
      quad: {
        title: '浮基四足机器人 (1自由副 + 8转动副 = 14维)',
        totalDof: 14,
        nodes: [
          { id:0, name:'躯干(自由副)', parent:-1, type:'free', axis:[0,1,0], off:[0,0.22,0], box:{c:[0,0,0], h:[0.58,0.12,0.32]}, q:0.15 },
          // 4 legs: Hip (rev Z) -> Shin (rev Z)
          { id:1, name:'前左髋(转)', parent:0, type:'rev', axis:[0,0,1], off:[ 0.42,-0.10, 0.28], box:{c:[0,-0.22,0], h:[0.07,0.22,0.07]}, q: 0.35 },
          { id:2, name:'前左膝(转)', parent:1, type:'rev', axis:[0,0,1], off:[ 0.00,-0.44, 0.00], box:{c:[0,-0.22,0], h:[0.06,0.22,0.06]}, q:-0.65 },
          { id:3, name:'前右髋(转)', parent:0, type:'rev', axis:[0,0,1], off:[ 0.42,-0.10,-0.28], box:{c:[0,-0.22,0], h:[0.07,0.22,0.07]}, q:-0.20 },
          { id:4, name:'前右膝(转)', parent:3, type:'rev', axis:[0,0,1], off:[ 0.00,-0.44, 0.00], box:{c:[0,-0.22,0], h:[0.06,0.22,0.06]}, q:-0.45 },
          { id:5, name:'后左髋(转)', parent:0, type:'rev', axis:[0,0,1], off:[-0.42,-0.10, 0.28], box:{c:[0,-0.22,0], h:[0.07,0.22,0.07]}, q:-0.25 },
          { id:6, name:'后左膝(转)', parent:5, type:'rev', axis:[0,0,1], off:[ 0.00,-0.44, 0.00], box:{c:[0,-0.22,0], h:[0.06,0.22,0.06]}, q:-0.50 },
          { id:7, name:'后右髋(转)', parent:0, type:'rev', axis:[0,0,1], off:[-0.42,-0.10,-0.28], box:{c:[0,-0.22,0], h:[0.07,0.22,0.07]}, q: 0.30 },
          { id:8, name:'后右膝(转)', parent:7, type:'rev', axis:[0,0,1], off:[ 0.00,-0.44, 0.00], box:{c:[0,-0.22,0], h:[0.06,0.22,0.06]}, q:-0.60 },
        ],
        quick: [0, 1, 2, 5, 7],
      },
      human: {
        title: '双臂人形上半身 (1固定基座 + 6转动副 = 6维)',
        totalDof: 6,
        nodes: [
          { id:0, name:'躯干(固定副)', parent:-1, type:'fixed', axis:[0,1,0], off:[0,-0.1,0], box:{c:[0,0,0], h:[0.32,0.44,0.16]}, q:0 },
          // Left arm branch
          { id:1, name:'左肩抬(转)', parent:0, type:'rev', axis:[0,0,1], off:[-0.38,0.34,0], box:{c:[-0.24,0,0], h:[0.24,0.08,0.08]}, q: 0.35 },
          { id:2, name:'左肘弯(转)', parent:1, type:'rev', axis:[0,1,0], off:[-0.48,0,0],    box:{c:[-0.22,0,0], h:[0.22,0.07,0.07]}, q: 0.70 },
          { id:3, name:'左腕转(转)', parent:2, type:'rev', axis:[1,0,0], off:[-0.44,0,0],    box:{c:[-0.12,0,0], h:[0.12,0.05,0.10]}, q: 0.40 },
          // Right arm branch (sibling!)
          { id:4, name:'右肩抬(转)', parent:0, type:'rev', axis:[0,0,1], off:[ 0.38,0.34,0], box:{c:[ 0.24,0,0], h:[0.24,0.08,0.08]}, q:-0.45 },
          { id:5, name:'右肘弯(转)', parent:4, type:'rev', axis:[0,1,0], off:[ 0.48,0,0],    box:{c:[ 0.22,0,0], h:[0.22,0.07,0.07]}, q:-0.65 },
          { id:6, name:'右腕转(转)', parent:5, type:'rev', axis:[1,0,0], off:[ 0.44,0,0],    box:{c:[ 0.12,0,0], h:[0.12,0.05,0.10]}, q:-0.30 },
        ],
        quick: [1, 2, 4, 5],
      },
      gantry: {
        title: '三维龙门吊抓手 (3移动副 + 1转动副 = 4维)',
        totalDof: 4,
        nodes: [
          { id:0, name:'横梁滑移X(移)', parent:-1, type:'pris', axis:[1,0,0], off:[0,0.85,0],  box:{c:[0,0,0], h:[0.14,0.10,0.95]}, q: 0.25 },
          { id:1, name:'小车滑移Z(移)', parent:0,  type:'pris', axis:[0,0,1], off:[0,-0.12,0], box:{c:[0,0,0], h:[0.20,0.10,0.20]}, q: 0.20 },
          { id:2, name:'升降杆Y(移)',   parent:1,  type:'pris', axis:[0,1,0], off:[0,-0.15,0], box:{c:[0,-0.32,0], h:[0.06,0.32,0.06]}, q:-0.25 },
          { id:3, name:'抓手旋转(转)',  parent:2,  type:'rev',  axis:[0,1,0], off:[0,-0.64,0], box:{c:[0,-0.08,0], h:[0.28,0.08,0.10]}, q: 0.60 },
        ],
        quick: [0, 1, 2, 3],
      },
      arm: {
        title: '串联机械臂 (4转动副 = 4维)',
        totalDof: 4,
        nodes: [
          { id:0, name:'底座转Y(转)', parent:-1, type:'rev', axis:[0,1,0], off:[0,-0.75,0], box:{c:[0,0.18,0], h:[0.16,0.18,0.16]}, q: 0.40 },
          { id:1, name:'大臂抬Z(转)', parent:0,  type:'rev', axis:[0,0,1], off:[0,0.36,0],  box:{c:[0,0.30,0], h:[0.09,0.30,0.09]}, q: 0.55 },
          { id:2, name:'小臂折Z(转)', parent:1,  type:'rev', axis:[0,0,1], off:[0,0.60,0],  box:{c:[0,0.28,0], h:[0.08,0.28,0.08]}, q: 0.75 },
          { id:3, name:'末端腕Y(转)', parent:2,  type:'rev', axis:[0,1,0], off:[0,0.56,0],  box:{c:[0,0.14,0], h:[0.18,0.14,0.07]}, q: 0.50 },
        ],
        quick: [0, 1, 2, 3],
      }
    };
  }

  let templates = buildTemplates();
  let curName = 'quad';
  let selJointId = 1;

  function isAncestor(nodes, ancId, nodeId) {
    let cur = nodeId;
    while (cur >= 0) {
      if (cur === ancId) return true;
      cur = nodes[cur].parent;
    }
    return false;
  }

  function rebuildJointButtons() {
    const tpl = templates[curName];
    jBtnsBox.innerHTML = '';
    tpl.quick.forEach(jid => {
      const n = tpl.nodes[jid];
      const b = document.createElement('button');
      b.className = 'btn' + (jid === selJointId ? ' active' : '');
      b.textContent = n.name;
      b.addEventListener('click', () => { selJointId = jid; syncSlider(); rebuildJointButtons(); render(); });
      jBtnsBox.appendChild(b);
    });
  }

  function syncSlider() {
    const n = templates[curName].nodes[selJointId];
    slLbl.textContent = `调节：${n.name}`;
    if (n.type === 'pris') { sl.min = -0.65; sl.max = 0.65; }
    else if (n.type === 'free') { sl.min = -1.2; sl.max = 1.2; }
    else { sl.min = -1.5; sl.max = 1.5; }
    sl.value = n.q;
    slVal.textContent = n.q.toFixed(2);
  }

  function setRobot(name) {
    curName = name;
    Object.entries(robotBtns).forEach(([k, b]) => b.classList.toggle('active', k === name));
    selJointId = templates[name].quick[0];
    rebuildJointButtons();
    syncSlider();
    render();
  }

  Object.entries(robotBtns).forEach(([k, b]) => b.addEventListener('click', () => setRobot(k)));
  sl.addEventListener('input', () => {
    const v = parseFloat(sl.value);
    templates[curName].nodes[selJointId].q = v;
    slVal.textContent = v.toFixed(2);
    render();
  });
  attachOrbit(canvas, cam, render);

  function render() {
    const tpl = templates[curName];
    const nodes = tpl.nodes;

    // 1) Generic tree forward kinematics: T_k = T_{p(k)} * T_fixed * T_joint(q_k)
    const worldT = [], jointOrigins = [], jointAxes = [];
    for (let k = 0; k < nodes.length; k++) {
      const n = nodes[k];
      const parentT = n.parent >= 0 ? worldT[n.parent] : tfIdentity();
      const baseT = tfMul(parentT, { R: I3(), t: n.off });
      jointOrigins.push(baseT.t);
      jointAxes.push(matVec(baseT.R, n.axis));
      let jT = tfIdentity();
      if (n.type === 'rev') jT = { R: rotAxis(n.axis, n.q), t: [0,0,0] };
      else if (n.type === 'pris') jT = { R: I3(), t: vScale(n.axis, n.q) };
      else if (n.type === 'free') jT = { R: rotAxis([0.3, 1, 0.2], n.q), t: [0.35*n.q, 0.15*Math.sin(n.q), 0] };
      worldT.push(tfMul(baseT, jT));
    }

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.34, 0.56);
    drawFloor3D(ctx, proj, -0.85, 1.5, 0.75);

    const selNode = nodes[selJointId];
    const oJ = jointOrigins[selJointId], uJ = jointAxes[selJointId];
    let affectedCount = 0;

    for (let k = 0; k < nodes.length; k++) {
      const n = nodes[k];
      const aff = isAncestor(nodes, selJointId, k);
      if (aff) affectedCount++;
      const fill = aff ? 'rgba(37,99,235,0.18)' : 'rgba(148,163,184,0.10)';
      const stroke = aff ? C_Q : '#94a3b8';
      const center = tfPoint(worldT[k], n.box.c);
      drawBox3D(ctx, proj, center, worldT[k].R, n.box.h, fill, stroke);

      // Draw exact Jacobian column vector J_{x, selJointId} at affected link centers!
      if (aff && selNode.type !== 'fixed') {
        let jCol = [0,0,0];
        if (selNode.type === 'pris') jCol = uJ;
        else if (selNode.type === 'rev') jCol = vCross(uJ, vSub(center, oJ));
        else if (selNode.type === 'free') jCol = vAdd([0.35, 0.15, 0], vCross(vUnit([0.3,1,0.2]), vSub(center, oJ)));
        if (vNorm(jCol) > 0.03) drawArrow3D(ctx, proj, center, vAdd(center, vScale(jCol, 0.45)), C_X, 2.3, false, 7);
      }
    }

    // Highlight selected joint origin & axis
    const sj = proj(oJ);
    ctx.fillStyle = C_ERR; ctx.beginPath(); ctx.arc(sj[0], sj[1], 7, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
    if (selNode.type !== 'fixed') {
      drawArrow3D(ctx, proj, vSub(oJ, vScale(uJ, 0.35)), vAdd(oJ, vScale(uJ, 0.55)), C_ERR, 2.2, true, 7);
    }

    const typeMap = { free:'自由副(6维)', fixed:'固定副(0维)', rev:'转动副(1维)', pris:'移动副(1维)' };
    readout.textContent = [
      `${tpl.title}`,
      `选中关节: ${selNode.name} [${typeMap[selNode.type]}]`,
      `J 非零子树: ${affectedCount} / ${nodes.length} 个连杆 (其余分支 J = 0!)`
    ].join('\n');
  }

  window.addEventListener('resize', render);
  setRobot('quad');
}

// ============================================================
// AD4: Live 8-DOF Floating-Base Space Robot Dynamics
//   1 Free Joint (6 DOF) + 2 Revolute Shoulder Joints (2 DOF) = 8 DOF!
// ============================================================
function initAD4() {
  const canvas = document.getElementById('ad4');
  const readout = document.getElementById('ad4-readout');
  const cam = { yaw: 0.45, pitch: 0.34, dist: 5.0 };
  const btnSame = document.getElementById('ad4-same');
  const btnOpp  = document.getElementById('ad4-opp');
  const btnOff  = document.getElementById('ad4-off');
  const btnToggle = document.getElementById('ad4-toggle');
  const btnReset  = document.getElementById('ad4-reset');

  let motorMode = 'same';
  let running = true;
  let simT = 0;
  let st = null; // { p, q, th1, th2, v:[vp(3), w0(3), dth1, dth2] }
  let com0 = [0, 0, 0];

  const oL = [-0.52, 0, 0], oR = [0.52, 0, 0];
  const uL = [0, 0, 1], uR = [0, 0, 1];
  const torsoPts = [
    { X:[ 0.42, 0.22, 0.14], m:0.6 }, { X:[-0.42, 0.22, 0.14], m:0.6 },
    { X:[ 0.42,-0.22,-0.14], m:0.6 }, { X:[-0.42,-0.22,-0.14], m:0.6 },
    { X:[ 0.00, 0.00, 0.25], m:0.8 }, { X:[ 0.00, 0.00,-0.25], m:0.8 },
  ];
  const armLPts = [
    { X:[-0.35, 0, 0], m:0.7 }, { X:[-0.75, 0, 0], m:1.2 },
    { X:[-0.50, 0.10, 0], m:0.3 }, { X:[-0.50, 0, 0.10], m:0.3 },
  ];
  const armRPts = [
    { X:[ 0.35, 0, 0], m:0.7 }, { X:[ 0.75, 0, 0], m:1.2 },
    { X:[ 0.50, 0.10, 0], m:0.3 }, { X:[ 0.50, 0, 0.10], m:0.3 },
  ];

  attachOrbit(canvas, cam);

  function computeCom(s) {
    const R0 = quatToMat(s.q);
    const RL = matMul(R0, rotAxis(uL, s.th1));
    const RR = matMul(R0, rotAxis(uR, s.th2));
    const sL = vAdd(s.p, matVec(R0, oL)), sR = vAdd(s.p, matVec(R0, oR));
    let mTot = 0, cm = [0,0,0];
    torsoPts.forEach(pt => { const x = vAdd(s.p, matVec(R0, pt.X)); mTot += pt.m; cm = vAdd(cm, vScale(x, pt.m)); });
    armLPts.forEach(pt =>  { const x = vAdd(sL, matVec(RL, pt.X));  mTot += pt.m; cm = vAdd(cm, vScale(x, pt.m)); });
    armRPts.forEach(pt =>  { const x = vAdd(sR, matVec(RR, pt.X));  mTot += pt.m; cm = vAdd(cm, vScale(x, pt.m)); });
    return vScale(cm, 1 / mTot);
  }

  function resetSpace() {
    simT = 0;
    st = { p: [0, 0, 0], q: [1, 0, 0, 0], th1: 0, th2: 0, v: [0,0,0, 0,0,0, 0, 0] };
    com0 = computeCom(st);
  }

  function derivSpace(s, tNow) {
    const R0 = quatToMat(s.q);
    const RL = matMul(R0, rotAxis(uL, s.th1));
    const RR = matMul(R0, rotAxis(uR, s.th2));
    const w0 = s.v.slice(3, 6), dth1 = s.v[6], dth2 = s.v[7];

    const rSL = matVec(R0, oL), rSR = matVec(R0, oR);
    const uLw = matVec(R0, uL), uRw = matVec(R0, uR);
    const wL = vAdd(w0, vScale(uLw, dth1));
    const wR = vAdd(w0, vScale(uRw, dth2));

    const M = Array.from({ length: 8 }, () => Array(8).fill(0));
    const rhs = Array(8).fill(0);

    function accParticle(m, J, dJv) {
      for (let a=0;a<8;a++) {
        rhs[a] -= m * (J[0][a]*dJv[0] + J[1][a]*dJv[1] + J[2][a]*dJv[2]);
        for (let b=0;b<8;b++) {
          M[a][b] += m * (J[0][a]*J[0][b] + J[1][a]*J[1][b] + J[2][a]*J[2][b]);
        }
      }
    }

    // Torso particles
    for (const pt of torsoPts) {
      const r = matVec(R0, pt.X), sk = negSkew(r);
      const J = [[1,0,0,...sk[0],0,0], [0,1,0,...sk[1],0,0], [0,0,1,...sk[2],0,0]];
      accParticle(pt.m, J, vCross(w0, vCross(w0, r)));
    }
    // Left arm particles
    const dJ_sL = vCross(w0, vCross(w0, rSL));
    const w0xuL = vCross(w0, uLw);
    for (const pt of armLPts) {
      const aL = matVec(RL, pt.X), r = vAdd(rSL, aL), sk = negSkew(r), col6 = vCross(uLw, aL);
      const J = [[1,0,0,...sk[0],col6[0],0], [0,1,0,...sk[1],col6[1],0], [0,0,1,...sk[2],col6[2],0]];
      const dJv = vAdd(vAdd(dJ_sL, vCross(wL, vCross(wL, aL))), vCross(vScale(w0xuL, dth1), aL));
      accParticle(pt.m, J, dJv);
    }
    // Right arm particles
    const dJ_sR = vCross(w0, vCross(w0, rSR));
    const w0xuR = vCross(w0, uRw);
    for (const pt of armRPts) {
      const aR = matVec(RR, pt.X), r = vAdd(rSR, aR), sk = negSkew(r), col7 = vCross(uRw, aR);
      const J = [[1,0,0,...sk[0],0,col7[0]], [0,1,0,...sk[1],0,col7[1]], [0,0,1,...sk[2],0,col7[2]]];
      const dJv = vAdd(vAdd(dJ_sR, vCross(wR, vCross(wR, aR))), vCross(vScale(w0xuR, dth2), aR));
      accParticle(pt.m, J, dJv);
    }

    // Purely internal motor PD torques ONLY on the 2 revolute joints (indices 6, 7)! Zero external force on base!
    if (motorMode !== 'off') {
      const target1 = 0.85 * Math.sin(tNow * 2.6);
      const target2 = motorMode === 'same' ? target1 : -target1;
      rhs[6] += 18.0 * (target1 - s.th1) - 3.0 * dth1;
      rhs[7] += 18.0 * (target2 - s.th2) - 3.0 * dth2;
    }

    const dv = solveLinear(M, rhs);
    return { dp: s.v.slice(0, 3), dq: quatDeriv(s.q, w0), dth1, dth2, dv };
  }

  function rk4Space(dt) {
    const comb = (s, k, h) => ({
      p: s.p.map((c, i) => c + k.dp[i]*h),
      q: s.q.map((c, i) => c + k.dq[i]*h),
      th1: s.th1 + k.dth1*h,
      th2: s.th2 + k.dth2*h,
      v: s.v.map((c, i) => c + k.dv[i]*h),
    });
    const k1 = derivSpace(st, simT);
    const k2 = derivSpace(comb(st, k1, dt/2), simT + dt/2);
    const k3 = derivSpace(comb(st, k2, dt/2), simT + dt/2);
    const k4 = derivSpace(comb(st, k3, dt),   simT + dt);
    for (let i=0;i<3;i++) st.p[i] += (dt/6)*(k1.dp[i]+2*k2.dp[i]+2*k3.dp[i]+k4.dp[i]);
    for (let i=0;i<4;i++) st.q[i] += (dt/6)*(k1.dq[i]+2*k2.dq[i]+2*k3.dq[i]+k4.dq[i]);
    st.q = quatNormalize(st.q);
    st.th1 += (dt/6)*(k1.dth1+2*k2.dth1+2*k3.dth1+k4.dth1);
    st.th2 += (dt/6)*(k1.dth2+2*k2.dth2+2*k3.dth2+k4.dth2);
    for (let i=0;i<8;i++) st.v[i] += (dt/6)*(k1.dv[i]+2*k2.dv[i]+2*k3.dv[i]+k4.dv[i]);
    simT += dt;
  }

  function setMotor(m) {
    motorMode = m;
    btnSame.classList.toggle('active', m === 'same');
    btnOpp.classList.toggle('active', m === 'opp');
    btnOff.classList.toggle('active', m === 'off');
  }
  btnSame.addEventListener('click', () => setMotor('same'));
  btnOpp.addEventListener('click', () => setMotor('opp'));
  btnOff.addEventListener('click', () => setMotor('off'));
  btnReset.addEventListener('click', resetSpace);
  btnToggle.addEventListener('click', () => { running = !running; btnToggle.textContent = running ? '暂停' : '继续'; });

  resetSpace();

  return function step(dt) {
    if (running) {
      for (let i=0; i<4; i++) rk4Space(0.016 / 4);
    }

    const R0 = quatToMat(st.q);
    const RL = matMul(R0, rotAxis(uL, st.th1));
    const RR = matMul(R0, rotAxis(uR, st.th2));
    const sL = vAdd(st.p, matVec(R0, oL));
    const sR = vAdd(st.p, matVec(R0, oR));
    const com = computeCom(st);
    const comDrift = vNorm(vSub(com, com0));

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.34, 0.52);
    drawFloor3D(ctx, proj, -1.0, 1.4, 0.7);

    // Draw floating torso + 2 revolute arms
    drawBox3D(ctx, proj, st.p, R0, [0.46, 0.24, 0.16], 'rgba(124,58,237,0.16)', C_LOOP);
    drawBox3D(ctx, proj, vAdd(sL, matVec(RL, [-0.42, 0, 0])), RL, [0.40, 0.08, 0.08], 'rgba(37,99,235,0.18)', C_Q);
    drawBox3D(ctx, proj, vAdd(sR, matVec(RR, [ 0.42, 0, 0])), RR, [0.40, 0.08, 0.08], 'rgba(13,148,136,0.18)', C_X);

    // Shoulder revolute markers
    [sL, sR].forEach(pt => {
      const s = proj(pt);
      ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(s[0], s[1], 5.5, 0, Math.PI*2); ctx.fill();
    });
    // System CoM marker (stays rock-still in zero-g!)
    const sc = proj(com);
    ctx.fillStyle = C_ERR; ctx.beginPath(); ctx.arc(sc[0], sc[1], 6, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
    drawLabel(ctx, '整机总质心 (纹丝不动!)', sc[0] + 10, sc[1] - 12, C_ERR);

    readout.textContent = [
      `积木组成   : 1自由副(6) + 2转动副(2) = 8 维`,
      `躯干角速度 : (${fmt(st.v[3])},${fmt(st.v[4])},${fmt(st.v[5])})`,
      `左/右臂角  : θ₁=${fmt(st.th1)}  θ₂=${fmt(st.th2)}`,
      `总质心漂移 : ${comDrift.toExponential(1)}  (零外力守恒!)`
    ].join('\n');
  };
}

// ============================================================
// AD-PR (Detail 03): Worked Example — Prismatic(s) + Revolute(θ)
//   Mode 'chain': Forward Pushforward (JVP) & Reverse Pullback (VJP) visualizer
//   Mode 'sim'  : Live RK4 coupled dynamics showing M12 = -m2 * r_cy recoil!
// ============================================================
function initADPR() {
  const canvas = document.getElementById('ad-pr');
  const readout = document.getElementById('adpr-readout');
  const btnChain = document.getElementById('adpr-m-chain');
  const btnSim   = document.getElementById('adpr-m-sim');
  const uiChain  = document.getElementById('adpr-chain-ui');
  const uiSim    = document.getElementById('adpr-sim-ui');
  const slS = document.getElementById('adpr-s'), slTh = document.getElementById('adpr-th'), slF = document.getElementById('adpr-f');
  const vS = document.getElementById('adpr-vs'), vTh = document.getElementById('adpr-vth'), vF = document.getElementById('adpr-vf');
  const btnPushS = document.getElementById('adpr-push-s'), btnPushTh = document.getElementById('adpr-push-th'), btnReset = document.getElementById('adpr-reset');
  const cam = { yaw: 0.35, pitch: 0.24, dist: 5.0 };

  const RAIL_Y = 0.55;
  const m1 = 1.6;
  const link2Pts = [
    { X: [0, -0.45, 0], m: 0.5 },
    { X: [0, -0.90, 0], m: 0.9 },
  ];
  const m2 = 1.4;
  const G_ACC = -5.5;

  let mode = 'chain';
  let simSt = { s: 0, th: 0.35, ds: 0, dth: 0 };

  attachOrbit(canvas, cam);

  function assembleM(th) {
    const R = rotAxis([0, 0, 1], th);
    let M11 = m1, M12 = 0, M22 = 0;
    for (const pt of link2Pts) {
      const r = matVec(R, pt.X);
      const col2 = vCross([0, 0, 1], r); // [-ry, rx, 0]
      M11 += pt.m;
      M12 += pt.m * col2[0];             // e_x^T (e_z x r) = -r_y
      M22 += pt.m * vDot(col2, col2);
    }
    return [[M11, M12], [M12, M22]];
  }

  function derivPR(st) {
    const R = rotAxis([0, 0, 1], st.th);
    const M = [[m1, 0], [0, 0]];
    const rhs = [-1.4 * st.s - 0.15 * st.ds, -0.08 * st.dth]; // gentle rail centering + light damping
    for (const pt of link2Pts) {
      const r = matVec(R, pt.X);
      const col2 = vCross([0, 0, 1], r);
      const dJv = vScale(r, -(st.dth * st.dth)); // (dth e_z) x ((dth e_z) x r) = -dth^2 r (since r_z = 0)
      M[0][0] += pt.m;
      M[0][1] += pt.m * col2[0];
      M[1][0] += pt.m * col2[0];
      M[1][1] += pt.m * vDot(col2, col2);
      const fx = -pt.m * dJv[0], fy = pt.m * (G_ACC - dJv[1]);
      rhs[0] += fx;
      rhs[1] += col2[0] * fx + col2[1] * fy;
    }
    const ddq = solveLinear(M, rhs);
    return { ds: st.ds, dth: st.dth, dds: ddq[0], ddth: ddq[1] };
  }

  function rk4PR(dt) {
    const add = (a, k, h) => ({ s: a.s + k.ds*h, th: a.th + k.dth*h, ds: a.ds + k.dds*h, dth: a.dth + k.ddth*h });
    const k1 = derivPR(simSt);
    const k2 = derivPR(add(simSt, k1, dt/2));
    const k3 = derivPR(add(simSt, k2, dt/2));
    const k4 = derivPR(add(simSt, k3, dt));
    simSt.s   += (dt/6)*(k1.ds  + 2*k2.ds  + 2*k3.ds  + k4.ds);
    simSt.th  += (dt/6)*(k1.dth + 2*k2.dth + 2*k3.dth + k4.dth);
    simSt.ds  += (dt/6)*(k1.dds + 2*k2.dds + 2*k3.dds + k4.dds);
    simSt.dth += (dt/6)*(k1.ddth+ 2*k2.ddth+ 2*k3.ddth+ k4.ddth);
  }

  function setMode(m) {
    mode = m;
    btnChain.classList.toggle('active', m === 'chain');
    btnSim.classList.toggle('active', m === 'sim');
    uiChain.style.display = m === 'chain' ? '' : 'none';
    uiSim.style.display   = m === 'sim'   ? '' : 'none';
    if (m === 'sim') simSt = { s: 0, th: 0.0, ds: 0, dth: 0 };
  }

  btnChain.addEventListener('click', () => setMode('chain'));
  btnSim.addEventListener('click', () => setMode('sim'));
  btnReset.addEventListener('click', () => { simSt = { s: 0, th: 0.0, ds: 0, dth: 0 }; });
  btnPushS.addEventListener('click', () => {
    // Pure impulse on Prismatic joint ONLY: M * dv = [3.6, 0]^T
    const M = assembleM(simSt.th);
    const dv = solveLinear(M, [3.6, 0]);
    simSt.ds += dv[0]; simSt.dth += dv[1];
  });
  btnPushTh.addEventListener('click', () => {
    // Pure internal motor impulse on Revolute joint ONLY: M * dv = [0, 2.2]^T
    const M = assembleM(simSt.th);
    const dv = solveLinear(M, [0, 2.2]);
    simSt.ds += dv[0]; simSt.dth += dv[1];
  });

  setMode('chain');

  return function step(dt) {
    if (mode === 'sim') {
      for (let i=0; i<4; i++) rk4PR(0.016 / 4);
    }

    const sCur  = mode === 'chain' ? parseFloat(slS.value)  : simSt.s;
    const thCur = mode === 'chain' ? parseFloat(slTh.value) : simSt.th;
    const fAng  = parseFloat(slF.value);
    vS.textContent = sCur.toFixed(2); vTh.textContent = thCur.toFixed(2); vF.textContent = fAng.toFixed(2);

    const R = rotAxis([0, 0, 1], thCur);
    const sliderPos = [sCur, RAIL_Y, 0];
    const rTip = matVec(R, [0, -0.90, 0]);
    const tipPos = vAdd(sliderPos, rTip);
    const midPos = vAdd(sliderPos, matVec(R, [0, -0.45, 0]));
    const M = assembleM(thCur);

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.36, 0.54);
    drawFloor3D(ctx, proj, -0.85, 1.4, 0.7);

    // Horizontal rail along X
    const rA = proj([-1.25, RAIL_Y, 0]), rB = proj([1.25, RAIL_Y, 0]);
    ctx.save(); ctx.strokeStyle = '#cbd5e1'; ctx.lineWidth = 5; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(rA[0], rA[1]); ctx.lineTo(rB[0], rB[1]); ctx.stroke(); ctx.restore();

    // Link 1: Prismatic Slider Box
    drawBox3D(ctx, proj, sliderPos, I3(), [0.22, 0.13, 0.15], 'rgba(217,119,6,0.18)', C_C);
    // Link 2: Revolute Pendulum Rod
    drawBox3D(ctx, proj, midPos, R, [0.065, 0.45, 0.065], 'rgba(13,148,136,0.18)', C_X);
    // Revolute joint pin
    const sj = proj(sliderPos);
    ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(sj[0], sj[1], 5.5, 0, Math.PI*2); ctx.fill();
    // Tip mass
    const stp = proj(tipPos);
    ctx.fillStyle = C_X; ctx.beginPath(); ctx.arc(stp[0], stp[1], 7, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();

    if (mode === 'chain') {
      // Forward JVP columns at tip: e_x (blue) and e_z x r_tip (teal)
      const col1 = [1, 0, 0];
      const col2 = vCross([0, 0, 1], rTip);
      const pC1 = drawArrow3D(ctx, proj, tipPos, vAdd(tipPos, vScale(col1, 0.45)), C_Q, 2.3);
      const pC2 = drawArrow3D(ctx, proj, tipPos, vAdd(tipPos, vScale(col2, 0.45)), C_X, 2.3);
      drawLabel(ctx, 'J[:,1]=e_x', pC1[0]+6, pC1[1]-8, C_Q);
      drawLabel(ctx, 'J[:,2]=e_z×r', pC2[0]+6, pC2[1]+8, C_X);

      // External force f_tip (red) & Reverse Pullback (VJP) onto both joints!
      const fTip = [Math.cos(fAng), Math.sin(fAng), 0];
      const pF = drawArrow3D(ctx, proj, tipPos, vAdd(tipPos, vScale(fTip, 0.58)), C_ERR, 2.7);
      drawLabel(ctx, '外力 f', pF[0]+6, pF[1], C_ERR);

      const tauS  = vDot(col1, fTip);
      const tauTh = vDot(col2, fTip);
      // Show VJP flowing back to slider (amber arrow along rail)
      if (Math.abs(tauS) > 0.06) {
        const pTs = drawArrow3D(ctx, proj, sliderPos, vAdd(sliderPos, [tauS*0.55, 0, 0]), C_C, 2.8);
        drawLabel(ctx, `拉回 τ_s=${tauS.toFixed(2)}`, pTs[0], pTs[1]-14, C_C, 'center');
      }

      readout.textContent = [
        `末端拉回 (J⁽²⁾)ᵀ f = [τ_s=${fmt(tauS)}, τ_θ=${fmt(tauTh)}]ᵀ`,
        `质量矩阵 M(s,θ) = M_滑块 + M_摆臂:`,
        `[ ${fmt(M[0][0])}  ${fmt(M[0][1])} ]  ← 非对角 M₁₂ = -m₂ r_cy`,
        `[ ${fmt(M[1][0])}  ${fmt(M[1][1])} ]`
      ].join('\n');
    } else {
      // Live velocities at slider and tip
      const vTip = vAdd([simSt.ds, 0, 0], vScale(vCross([0,0,1], rTip), simSt.dth));
      if (Math.abs(simSt.ds) > 0.05) drawArrow3D(ctx, proj, sliderPos, vAdd(sliderPos, [simSt.ds*0.25, 0, 0]), C_C, 2.5);
      if (vNorm(vTip) > 0.05) drawArrow3D(ctx, proj, tipPos, vAdd(tipPos, vScale(vTip, 0.22)), C_X, 2.4);

      readout.textContent = [
        `实时状态: s=${fmt(simSt.s)} (ṡ=${fmt(simSt.ds)}) | θ=${fmt(simSt.th)} (θ̇=${fmt(simSt.dth)})`,
        `质量矩阵 M(s,θ) = Jᵀ W J:`,
        `[ ${fmt(M[0][0])}  ${fmt(M[0][1])} ]  ← 正因 M₁₂ ≠ 0,`,
        `[ ${fmt(M[1][0])}  ${fmt(M[1][1])} ]     动一个副必带动另一个!`
      ].join('\n');
    }
  };
}

// ============================================================
// AD-MOUNT: 3D Diagram of Each Nesting Layer
//   pf  : Prismatic + Fixed
//   fr  : Fixed + Revolute
//   pfr : Prismatic + Fixed + Revolute
//   rfp : Revolute + Fixed + Prismatic
// ============================================================
function initADMount() {
  const canvas = document.getElementById('ad-mount');
  if (!canvas) return;
  const btns = {
    pf:  document.getElementById('adm-pf'),
    fr:  document.getElementById('adm-fr'),
    pfr: document.getElementById('adm-pfr'),
    rfp: document.getElementById('adm-rfp'),
  };
  const rq1 = document.getElementById('adm-rq1'), rq2 = document.getElementById('adm-rq2');
  const sq1 = document.getElementById('adm-q1'), vq1 = document.getElementById('adm-vq1'), lq1 = document.getElementById('adm-lq1');
  const st  = document.getElementById('adm-t'),  vt  = document.getElementById('adm-vt');
  const sr  = document.getElementById('adm-r'),  vr  = document.getElementById('adm-vr');
  const sq2 = document.getElementById('adm-q2'), vq2 = document.getElementById('adm-vq2'), lq2 = document.getElementById('adm-lq2');
  const readout = document.getElementById('adm-readout');
  const cam = { yaw: 0.58, pitch: 0.34, dist: 5.2 };

  let mode = 'pfr';

  function setMode(m) {
    mode = m;
    Object.entries(btns).forEach(([k, b]) => b && b.classList.toggle('active', k === m));
    if (m === 'pf') {
      rq1.style.display = '';
      rq2.style.display = 'none';
      lq1.textContent = '移动副滑移 s';
    } else if (m === 'fr') {
      rq1.style.display = 'none';
      rq2.style.display = '';
      lq2.textContent = '转动副转角 θ (rad)';
    } else if (m === 'pfr') {
      rq1.style.display = '';
      rq2.style.display = '';
      lq1.textContent = '移动副滑移 s';
      lq2.textContent = '转动副转角 θ (rad)';
    } else {
      rq1.style.display = '';
      rq2.style.display = '';
      lq1.textContent = '转动副转角 θ (rad)';
      lq2.textContent = '移动副滑移 s';
    }
    render();
  }

  Object.entries(btns).forEach(([k, b]) => b && b.addEventListener('click', () => setMode(k)));
  [sq1, st, sr, sq2].forEach(el => el.addEventListener('input', render));
  attachOrbit(canvas, cam, render);

  function render() {
    const q1 = parseFloat(sq1.value);
    const tLen = parseFloat(st.value);
    const tilt = parseFloat(sr.value);
    const q2 = parseFloat(sq2.value);
    vq1.textContent = q1.toFixed(2);
    vt.textContent  = tLen.toFixed(2);
    vr.textContent  = tilt.toFixed(2);
    vq2.textContent = q2.toFixed(2);

    // Fixed mounting pose: offset t12 and tilt rotation R12
    const t12 = [tLen, 0.22 * tLen, 0];
    const R12 = rotAxis([1, 0, 0], tilt);
    const T_fixed = { R: R12, t: t12 };

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.34, 0.56);
    drawFloor3D(ctx, proj, -0.82, 1.5, 0.75);
    drawFrame3D(ctx, proj, tfIdentity(), 0.28, 0.35);

    let T1, T_j2_anchor, T2, u1 = null, u2_local = null, u2_w = null, xPt, o1, o2, J1 = null, J2 = null;

    if (mode === 'pf') {
      // Stage 1: Prismatic(s) ∘ Fixed(R12, t12)
      u1 = [1, 0, 0];
      T1 = { R: I3(), t: vScale(u1, q1 * 0.75) };
      o1 = T1.t;
      T_j2_anchor = tfMul(T1, T_fixed);
      o2 = T_j2_anchor.t;
      T2 = T_j2_anchor;
      xPt = tfPoint(T_j2_anchor, [0.48, 0, 0]);
      J1 = u1;
    } else if (mode === 'fr') {
      // Stage 2: Fixed(R12, t12) ∘ Revolute(θ)
      u2_local = [0, 0, 1];
      T1 = tfIdentity();
      o1 = [0, 0, 0];
      T_j2_anchor = T_fixed;
      o2 = T_j2_anchor.t;
      u2_w = matVec(T_j2_anchor.R, u2_local);
      T2 = tfMul(T_j2_anchor, { R: rotAxis(u2_local, q2), t: [0, 0, 0] });
      xPt = tfPoint(T2, [0.68, 0, 0]);
      J2 = vCross(u2_w, vSub(xPt, o2));
    } else if (mode === 'pfr') {
      // Stage 3: Prismatic(s) ∘ Fixed(R12, t12) ∘ Revolute(θ)
      u1 = [1, 0, 0];
      u2_local = [0, 0, 1];
      T1 = { R: I3(), t: vScale(u1, q1 * 0.75) };
      o1 = T1.t;
      T_j2_anchor = tfMul(T1, T_fixed);
      o2 = T_j2_anchor.t;
      u2_w = matVec(T_j2_anchor.R, u2_local);
      T2 = tfMul(T_j2_anchor, { R: rotAxis(u2_local, q2), t: [0, 0, 0] });
      xPt = tfPoint(T2, [0.68, 0, 0]);
      J1 = u1;
      J2 = vCross(u2_w, vSub(xPt, o2));
    } else {
      // Stage 4: Revolute(θ) ∘ Fixed(R12, t12) ∘ Prismatic(s)
      u1 = [0, 1, 0];
      u2_local = [1, 0, 0];
      T1 = { R: rotAxis(u1, q1), t: [0, 0, 0] };
      o1 = [0, 0, 0];
      T_j2_anchor = tfMul(T1, T_fixed);
      o2 = T_j2_anchor.t;
      u2_w = matVec(T_j2_anchor.R, u2_local);
      T2 = tfMul(T_j2_anchor, { R: I3(), t: vScale(u2_local, q2 * 0.45) });
      xPt = tfPoint(T2, [0.32, 0, 0]);
      J1 = vCross(u1, vSub(xPt, o1));
      J2 = u2_w;
    }

    // Joint 1 axis u1 (if active)
    if (u1) {
      const a1A = vSub(o1, vScale(u1, 0.65)), a1B = vAdd(o1, vScale(u1, 0.85));
      drawArrow3D(ctx, proj, a1A, a1B, 'rgba(37,99,235,0.55)', 1.7, true, 6.5);
      const pu1 = proj(a1B);
      drawLabel(ctx, 'u₁', pu1[0] + 6, pu1[1], C_Q);
    }

    // Link 1 body (from o1 to mounting socket o2)
    const link1Mid = vScale(vAdd(o1, o2), 0.5);
    const link1Len = vNorm(vSub(o2, o1));
    const link1Fill = mode === 'fr' ? 'rgba(130,140,161,0.14)' : 'rgba(37,99,235,0.14)';
    const link1Stroke = mode === 'fr' ? C_MUTE : C_Q;
    if (link1Len > 0.04) {
      const link1Rot = matMul(T1.R, rotAxis([0, 0, 1], Math.atan2(0.22, 1)));
      drawBox3D(ctx, proj, link1Mid, link1Rot, [link1Len * 0.5, 0.08, 0.11], link1Fill, link1Stroke);
    } else {
      drawBox3D(ctx, proj, o1, T1.R, [0.14, 0.10, 0.14], link1Fill, link1Stroke);
    }

    // Base / Joint 1 anchor dot o1
    const po1 = proj(o1);
    ctx.beginPath(); ctx.arc(po1[0], po1[1], 5.5, 0, Math.PI * 2);
    ctx.fillStyle = mode === 'fr' ? C_MUTE : C_Q; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
    drawLabel(ctx, mode === 'fr' ? 'O (固定基座)' : 'o₁', po1[0] - 10, po1[1] + 13, mode === 'fr' ? C_MUTE : C_Q, 'right');

    // Fixed joint offset vector t12 (amber arrow from o1 to o2) & tilted mounting frame R12 at o2
    if (link1Len > 0.04) {
      drawArrow3D(ctx, proj, o1, o2, C_C, 2.7, false, 8);
      const pMid = proj(vAdd(link1Mid, [0, 0.16, 0]));
      drawLabel(ctx, 't₁₂ (固定副)', pMid[0], pMid[1], C_C, 'center');
    }
    drawFrame3D(ctx, proj, T_j2_anchor, 0.36, 0.90);

    // Mounting anchor dot o2
    const po2 = proj(o2);
    ctx.beginPath(); ctx.arc(po2[0], po2[1], 5.5, 0, Math.PI * 2);
    ctx.fillStyle = C_C; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
    drawLabel(ctx, 'o₂ (R₁₂)', po2[0] + 8, po2[1] - 12, C_C);

    // Joint 2 world axis u2^w (if active)
    if (u2_w) {
      const a2A = vSub(o2, vScale(u2_w, 0.55)), a2B = vAdd(o2, vScale(u2_w, 0.82));
      drawArrow3D(ctx, proj, a2A, a2B, 'rgba(13,148,136,0.65)', 1.8, true, 6.5);
      const pu2 = proj(a2B);
      drawLabel(ctx, 'u₂ʷ', pu2[0] + 6, pu2[1], C_X);
    }

    // Child link body (amber-tinted bracket in 'pf', teal Link 2 in 'fr'/'pfr'/'rfp')
    const link2Mid = vScale(vAdd(o2, xPt), 0.5);
    const link2Len = Math.max(0.18, vNorm(vSub(xPt, o2)));
    const l2Fill = mode === 'pf' ? 'rgba(217,119,6,0.16)' : 'rgba(13,148,136,0.18)';
    const l2Stroke = mode === 'pf' ? C_C : C_X;
    drawBox3D(ctx, proj, link2Mid, T2.R, [link2Len * 0.48, 0.06, 0.08], l2Fill, l2Stroke);

    // Upstream lever arm r^(2) = R1 z in 'rfp'
    if (mode === 'rfp') {
      const p1 = proj(o1), p2 = proj(xPt);
      ctx.save(); ctx.strokeStyle = 'rgba(124,58,237,0.65)'; ctx.lineWidth = 1.7; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke(); ctx.restore();
      const prm = proj(vScale(vAdd(o1, xPt), 0.5));
      drawLabel(ctx, 'r⁽²⁾ = R₁z', prm[0], prm[1] + 12, C_LOOP, 'center');
    }

    // Material point x
    const px = proj(xPt);
    ctx.beginPath(); ctx.arc(px[0], px[1], 6, 0, Math.PI * 2);
    ctx.fillStyle = C_ERR; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
    drawLabel(ctx, mode === 'pf' ? 'x (固连点)' : 'x⁽²⁾', px[0] + 9, px[1] - 11, C_ERR);

    // Jacobian column arrows at x
    const jScale = 0.52;
    if (J1) {
      const pj1 = drawArrow3D(ctx, proj, xPt, vAdd(xPt, vScale(J1, jScale)), C_Q, 2.8, false, 8);
      drawLabel(ctx, mode === 'pf' ? 'J = u₁' : 'J₁', pj1[0] + 6, pj1[1], C_Q);
    }
    if (J2) {
      const pj2 = drawArrow3D(ctx, proj, xPt, vAdd(xPt, vScale(J2, jScale)), C_X, 2.8, false, 8);
      drawLabel(ctx, mode === 'fr' ? 'J = u₂ʷ×r' : 'J₂', pj2[0] + 6, pj2[1], C_X);
    }

    const lines = [];
    if (mode === 'pf') {
      lines.push('嵌套①: φ_pris(s) ∘ φ_fixed(R₁₂, t₁₂)  [1 自由度]');
      lines.push(`安装锚点 o₂ = s·u₁ + t₁₂ = [${fmt(o2[0])}, ${fmt(o2[1])}, ${fmt(o2[2])}]`);
      lines.push(`固连点 x = s·u₁ + R₁₂X + t₁₂ = [${fmt(xPt[0])}, ${fmt(xPt[1])}, ${fmt(xPt[2])}]`);
      lines.push(`J = ∂x/∂s = [${fmt(J1[0])}, ${fmt(J1[1])}, ${fmt(J1[2])}]  (固定副不增列)`);
    } else if (mode === 'fr') {
      lines.push('嵌套②: φ_fixed(R₁₂, t₁₂) ∘ φ_rev(θ)  [1 自由度]');
      lines.push(`安装锚点 o₂ = t₁₂ = [${fmt(o2[0])}, ${fmt(o2[1])}, ${fmt(o2[2])}]`);
      lines.push(`倾转后的世界轴 u₂ʷ = R₁₂u₂ = [${fmt(u2_w[0])}, ${fmt(u2_w[1])}, ${fmt(u2_w[2])}]`);
      lines.push(`J = ∂x/∂θ = u₂ʷ×r = [${fmt(J2[0])}, ${fmt(J2[1])}, ${fmt(J2[2])}]`);
    } else if (mode === 'pfr') {
      lines.push('嵌套③: φ_pris(s) ∘ φ_fixed(R₁₂, t₁₂) ∘ φ_rev(θ)  [2 自由度]');
      lines.push(`锚点 o₂ = [${fmt(o2[0])}, ${fmt(o2[1])}, ${fmt(o2[2])}]  轴 u₂ʷ = [${fmt(u2_w[0])}, ${fmt(u2_w[1])}, ${fmt(u2_w[2])}]`);
      lines.push(`J₁ (∂x⁽²⁾/∂s) = [${fmt(J1[0])}, ${fmt(J1[1])}, ${fmt(J1[2])}]`);
      lines.push(`J₂ (∂x⁽²⁾/∂θ) = [${fmt(J2[0])}, ${fmt(J2[1])}, ${fmt(J2[2])}]`);
    } else {
      lines.push('嵌套④: φ_rev(θ) ∘ φ_fixed(R₁₂, t₁₂) ∘ φ_pris(s)  [2 自由度]');
      lines.push(`锚点 o₂ = [${fmt(o2[0])}, ${fmt(o2[1])}, ${fmt(o2[2])}]  轴 u₂ʷ = [${fmt(u2_w[0])}, ${fmt(u2_w[1])}, ${fmt(u2_w[2])}]`);
      lines.push(`J₁ (∂x⁽²⁾/∂θ) = [${fmt(J1[0])}, ${fmt(J1[1])}, ${fmt(J1[2])}]`);
      lines.push(`J₂ (∂x⁽²⁾/∂s) = [${fmt(J2[0])}, ${fmt(J2[1])}, ${fmt(J2[2])}]`);
    }
    readout.textContent = lines.join('\n');
  }

  window.addEventListener('resize', render);
  setMode('pfr');
}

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
  initAD1();
  initAD2();
  initADMount();
  const stepPR = initADPR();
  initAD3();
  const step4 = initAD4();

  let last = performance.now();
  function loop(now) {
    const dt = Math.min(0.032, (now - last) / 1000);
    last = now;
    stepPR(dt);
    step4(dt);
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
