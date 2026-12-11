'use strict';

const C_Q    = '#2563eb';
const C_X    = '#0d9488';
const C_C    = '#d97706';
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
function rotEulerXYZ(a, b, g) {
  const ca=Math.cos(a), sa=Math.sin(a), cb=Math.cos(b), sb=Math.sin(b), cg=Math.cos(g), sg=Math.sin(g);
  return matMul([[cg,-sg,0],[sg,cg,0],[0,0,1]], matMul([[cb,0,sb],[0,1,0],[-sb,0,cb]], [[1,0,0],[0,ca,-sa],[0,sa,ca]]));
}
function negSkew(r) { return [[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]]; }
function quatNormalize(q) { const n = Math.hypot(...q) || 1; return q.map(c => c/n); }
function quatFromRotVec(dth) {
  const ang = vNorm(dth);
  if (ang < 1e-12) return [1,0,0,0];
  const s = Math.sin(0.5*ang)/ang;
  return [Math.cos(0.5*ang), dth[0]*s, dth[1]*s, dth[2]*s];
}
function quatMul(a, b) {
  return [
    a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],
    a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
    a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1],
    a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0],
  ];
}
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
function makeProjector(w, h, cam, scaleMul = 0.36, cyRatio = 0.54) {
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const scale = Math.min(w, h) * scaleMul, dist = cam.dist || 5.0;
  return function proj(p) {
    const x1 = cy*p[0] + sy*p[2], z1 = -sy*p[0] + cy*p[2];
    const y2 = cp*p[1] - sp*z1,   z2 =  sp*p[1] + cp*z1;
    const persp = dist / Math.max(0.8, dist - z2);
    return [w*0.5 + x1*scale*persp, h*cyRatio - y2*scale*persp, z2];
  };
}
function drawArrow2D(ctx, x1, y1, x2, y2, color, width = 2.2, dashed = false, headLen = 8.5) {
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
  ctx.strokeText(text, x, y); ctx.fillStyle = color; ctx.fillText(text, x, y); ctx.restore();
}
function drawAxes3D(ctx, proj, len = 1.3) {
  const o = proj([0,0,0]);
  [[[len,0,0],'X'], [[0,len,0],'Y'], [[0,0,len],'Z']].forEach(([end, lbl]) => {
    const pe = proj(end);
    drawArrow2D(ctx, o[0], o[1], pe[0], pe[1], '#cbd5e1', 1.3, true, 6);
    drawLabel(ctx, lbl, pe[0]+6, pe[1], C_MUTE);
  });
}
function drawTetra3D(ctx, proj, pts, fillCol, strokeCol, dashed = false) {
  const p2 = pts.map(proj);
  const faces = [[0,1,2],[0,1,3],[0,2,3],[1,2,3]]
    .map(f => ({ f, z: (p2[f[0]][2]+p2[f[1]][2]+p2[f[2]][2])/3 })).sort((a,b) => a.z - b.z);
  ctx.save();
  if (dashed) ctx.setLineDash([4, 4]);
  faces.forEach(({ f }) => {
    ctx.beginPath();
    ctx.moveTo(p2[f[0]][0], p2[f[0]][1]); ctx.lineTo(p2[f[1]][0], p2[f[1]][1]); ctx.lineTo(p2[f[2]][0], p2[f[2]][1]);
    ctx.closePath();
    if (fillCol) { ctx.fillStyle = fillCol; ctx.fill(); }
    ctx.strokeStyle = strokeCol; ctx.lineWidth = dashed ? 1.2 : 1.8; ctx.stroke();
  });
  ctx.restore();
}

// ============================================================
// SD1: x_i = p + R X_i & Orthogonality R^T R = I_3
// ============================================================
function initSD1() {
  const canvas = document.getElementById('sd1');
  const readout = document.getElementById('sd1-readout');
  const cam = { yaw: 0.56, pitch: 0.32, dist: 5.0 };
  const keys = ['px','py','pz','a','b','g'];
  const sl = {}, vl = {};
  keys.forEach(k => {
    sl[k] = document.getElementById('sd1-' + k);
    vl[k] = document.getElementById('sd1-v' + k);
    sl[k].addEventListener('input', render);
  });
  attachOrbit(canvas, cam, render);

  const localPts = [
    { X: [ 0.72, -0.32, -0.25], name: 'x₁', col: C_X },
    { X: [-0.62, -0.32, -0.25], name: 'x₂', col: C_Q },
    { X: [-0.10,  0.64, -0.20], name: 'x₃', col: C_C },
    { X: [ 0.00,  0.00,  0.70], name: 'x₄', col: C_ERR },
  ];

  function render() {
    const p = [parseFloat(sl.px.value), parseFloat(sl.py.value), parseFloat(sl.pz.value)];
    const a = parseFloat(sl.a.value), b = parseFloat(sl.b.value), g = parseFloat(sl.g.value);
    keys.forEach((k, i) => { vl[k].textContent = (i < 3 ? p[i] : [a,b,g][i-3]).toFixed(2); });
    const R = rotEulerXYZ(a, b, g);
    const wPts = localPts.map(pt => vAdd(p, matVec(R, pt.X)));

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.34, 0.54);
    drawAxes3D(ctx, proj, 1.35);
    drawTetra3D(ctx, proj, localPts.map(pt => pt.X), 'rgba(148,163,184,0.06)', '#cbd5e1', true);
    drawTetra3D(ctx, proj, wPts, 'rgba(13,148,136,0.14)', C_X, false);
    if (vNorm(p) > 0.04) {
      const pp = drawArrow3D(ctx, proj, [0,0,0], p, C_Q, 2.4);
      drawLabel(ctx, 'p', pp[0]+8, pp[1]+10, C_Q);
    }
    drawArrow3D(ctx, proj, p, vAdd(p, matVec(R, [0.55,0,0])), '#ef4444', 1.8, false, 6);
    drawArrow3D(ctx, proj, p, vAdd(p, matVec(R, [0,0.55,0])), '#16a34a', 1.8, false, 6);
    drawArrow3D(ctx, proj, p, vAdd(p, matVec(R, [0,0,0.55])), '#2563eb', 1.8, false, 6);

    wPts.map((wp, i) => ({ s: proj(wp), info: localPts[i] }))
      .sort((u,v) => u.s[2] - v.s[2])
      .forEach(({ s, info }) => {
        ctx.fillStyle = info.col; ctx.beginPath(); ctx.arc(s[0], s[1], 6, 0, Math.PI*2); ctx.fill();
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
        drawLabel(ctx, info.name, s[0]+8, s[1]-8, C_INK);
      });

    let err = 0;
    for (let i=0;i<3;i++) for (let j=0;j<3;j++) {
      const d = R[0][i]*R[0][j] + R[1][i]*R[1][j] + R[2][i]*R[2][j];
      err = Math.max(err, Math.abs(d - (i===j?1:0)));
    }
    readout.textContent = [
      `旋转矩阵 R (‖RᵀR - I‖ = ${err.toExponential(0)}):`,
      `[${fmt(R[0][0])} ${fmt(R[0][1])} ${fmt(R[0][2])}]`,
      `[${fmt(R[1][0])} ${fmt(R[1][1])} ${fmt(R[1][2])}]`,
      `[${fmt(R[2][0])} ${fmt(R[2][1])} ${fmt(R[2][2])}]`,
      `x₁ = (${fmt(wPts[0][0])},${fmt(wPts[0][1])},${fmt(wPts[0][2])})`
    ].join('\n');
  }
  window.addEventListener('resize', render);
  render();
}

// ============================================================
// SD2: First Derivative J_i = [I_3, -[r_i]_x]
// ============================================================
function initSD2() {
  const canvas = document.getElementById('sd2');
  const readout = document.getElementById('sd2-readout');
  const cam = { yaw: 0.62, pitch: 0.30, dist: 5.0 };
  const keys = ['px','py','pz','wx','wy','wz'];
  const sl = {}, vl = {};
  keys.forEach(k => {
    sl[k] = document.getElementById('sd2-' + k);
    vl[k] = document.getElementById('sd2-v' + k);
    sl[k].addEventListener('input', () => {
      ['sd2-trans','sd2-rot','sd2-mix'].forEach(id => document.getElementById(id).classList.remove('active'));
      render();
    });
  });
  const presets = {
    'sd2-trans': [0.85, 0.45, -0.20, 0, 0, 0],
    'sd2-rot':   [0, 0, 0, 0.45, 1.25, 0.55],
    'sd2-mix':   [0.40, 0.35, 0.00, 0.40, 1.10, 0.50],
  };
  Object.entries(presets).forEach(([id, arr]) => {
    document.getElementById(id).addEventListener('click', () => {
      Object.keys(presets).forEach(k => document.getElementById(k).classList.toggle('active', k === id));
      keys.forEach((k, i) => { sl[k].value = arr[i]; });
      render();
    });
  });
  attachOrbit(canvas, cam, render);

  const R0 = rotEulerXYZ(0.35, 0.45, -0.2);
  const rPts = [
    { X: [ 0.72,-0.32,-0.25], name:'x₁' },
    { X: [-0.62,-0.32,-0.25], name:'x₂' },
    { X: [-0.10, 0.64,-0.20], name:'x₃' },
    { X: [ 0.00, 0.00, 0.70], name:'x₄' },
  ].map(pt => ({ name: pt.name, r: matVec(R0, pt.X) }));

  function render() {
    const dp = [parseFloat(sl.px.value), parseFloat(sl.py.value), parseFloat(sl.pz.value)];
    const wv = [parseFloat(sl.wx.value), parseFloat(sl.wy.value), parseFloat(sl.wz.value)];
    keys.forEach((k, i) => { vl[k].textContent = (i < 3 ? dp[i] : wv[i-3]).toFixed(2); });

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.35, 0.52);
    drawAxes3D(ctx, proj, 1.3);
    drawTetra3D(ctx, proj, rPts.map(p => p.r), 'rgba(37,99,235,0.06)', '#94a3b8', false);

    if (vNorm(wv) > 0.05) {
      const pw = drawArrow3D(ctx, proj, vScale(wv, -0.4), vScale(wv, 0.75), C_Q, 2.4);
      drawLabel(ctx, 'ω 轴', pw[0]+7, pw[1]-4, C_Q);
    }
    const vs = 0.55;
    rPts.forEach(pt => {
      const rv = vCross(wv, pt.r), tv = vAdd(dp, rv);
      if (vNorm(dp) > 0.04) drawArrow3D(ctx, proj, pt.r, vAdd(pt.r, vScale(dp, vs)), 'rgba(37,99,235,0.45)', 1.4, true, 6);
      if (vNorm(rv) > 0.04) drawArrow3D(ctx, proj, pt.r, vAdd(pt.r, vScale(rv, vs)), 'rgba(37,99,235,0.65)', 1.5, true, 6);
      drawArrow3D(ctx, proj, pt.r, vAdd(pt.r, vScale(tv, vs)), C_X, 2.6, false, 8);
      const s = proj(pt.r);
      ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(s[0], s[1], 5, 0, Math.PI*2); ctx.fill();
      drawLabel(ctx, pt.name, s[0]-13, s[1]+10, C_INK);
    });

    const r1 = rPts[0].r, v1 = vAdd(dp, vCross(wv, r1));
    readout.textContent = [
      `J₁ = [ I₃  |  -[r₁]× ] (3×6):`,
      `[1 0 0 |  0.00 ${fmt( r1[2])} ${fmt(-r1[1])}]`,
      `[0 1 0 | ${fmt(-r1[2])}  0.00 ${fmt( r1[0])}]`,
      `[0 0 1 | ${fmt( r1[1])} ${fmt(-r1[0])}  0.00]`,
      `ẋ₁ = J₁q̇ = (${fmt(v1[0])},${fmt(v1[1])},${fmt(v1[2])})`
    ].join('\n');
  }
  window.addEventListener('resize', render);
  render();
}

// ============================================================
// SD3: Second Derivative Product Rule (dJ v points to axis, not origin)
// ============================================================
function initSD3() {
  const canvas = document.getElementById('sd3');
  const readout = document.getElementById('sd3-readout');
  const cam = { yaw: 0.55, pitch: 0.34, dist: 4.8 };
  const sw = document.getElementById('sd3-sw'), sdw = document.getElementById('sd3-sdw'), sh = document.getElementById('sd3-sh');
  const vw = document.getElementById('sd3-vw'), vdw = document.getElementById('sd3-vdw'), vh = document.getElementById('sd3-vh');
  const btnToggle = document.getElementById('sd3-toggle');

  let running = true, phi = 0.6;
  const axisU = vUnit([0.28, 0.92, 0.25]);
  const e1 = vUnit(vCross([0, 0, 1], axisU));
  const e2 = vCross(axisU, e1);

  btnToggle.addEventListener('click', () => { running = !running; btnToggle.textContent = running ? '暂停' : '继续'; });
  document.getElementById('sd3-zero-dw').addEventListener('click', () => { sdw.value = 0; });
  document.getElementById('sd3-flat').addEventListener('click', () => { sh.value = 0; });
  document.getElementById('sd3-reset').addEventListener('click', () => { sw.value = 1.35; sdw.value = 0.7; sh.value = 0.75; });
  attachOrbit(canvas, cam);

  return function step(dt) {
    const wMag = parseFloat(sw.value), dwMag = parseFloat(sdw.value), hAlong = parseFloat(sh.value);
    vw.textContent = wMag.toFixed(2); vdw.textContent = dwMag.toFixed(2); vh.textContent = hAlong.toFixed(2);
    if (running) phi += wMag * dt;

    const Rperp = 0.95;
    const cAxis = vScale(axisU, hAlong);
    const rad = vAdd(vScale(e1, Rperp*Math.cos(phi)), vScale(e2, Rperp*Math.sin(phi)));
    const r = vAdd(cAxis, rad);
    const wVec = vScale(axisU, wMag), dwVec = vScale(axisU, dwMag);
    const tanAcc = vCross(dwVec, r), curvAcc = vCross(wVec, vCross(wVec, r)), totAcc = vAdd(tanAcc, curvAcc);
    const rCrossCurv = vCross(r, curvAcc);

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.36, 0.56);
    drawAxes3D(ctx, proj, 1.25);

    const axA = proj(vScale(axisU, -1.0)), axB = proj(vScale(axisU, 1.4));
    ctx.save(); ctx.strokeStyle = 'rgba(37,99,235,0.45)'; ctx.lineWidth = 2; ctx.setLineDash([6,4]);
    ctx.beginPath(); ctx.moveTo(axA[0], axA[1]); ctx.lineTo(axB[0], axB[1]); ctx.stroke(); ctx.restore();
    if (wMag > 0.05) {
      const pw = drawArrow3D(ctx, proj, [0,0,0], vScale(axisU, 0.55 + wMag*0.32), C_Q, 2.3);
      drawLabel(ctx, 'ω 轴', pw[0]+7, pw[1], C_Q);
    }

    ctx.save(); ctx.strokeStyle = '#cbd5e1'; ctx.lineWidth = 1.8; ctx.setLineDash([5,4]);
    ctx.beginPath();
    for (let i=0;i<=60;i++) {
      const ang = (i/60)*Math.PI*2;
      const sp = proj(vAdd(cAxis, vAdd(vScale(e1, Rperp*Math.cos(ang)), vScale(e2, Rperp*Math.sin(ang)))));
      i === 0 ? ctx.moveTo(sp[0], sp[1]) : ctx.lineTo(sp[0], sp[1]);
    }
    ctx.stroke(); ctx.restore();

    const sc = proj(cAxis), sr = proj(r), so = proj([0,0,0]);
    ctx.save(); ctx.strokeStyle = C_C; ctx.globalAlpha = 0.35; ctx.setLineDash([3,3]); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(sc[0], sc[1]); ctx.lineTo(sr[0], sr[1]); ctx.stroke(); ctx.restore();
    ctx.fillStyle = C_C; ctx.beginPath(); ctx.arc(sc[0], sc[1], 3.5, 0, Math.PI*2); ctx.fill();

    ctx.save(); ctx.strokeStyle = '#475569'; ctx.lineWidth = 2.6;
    ctx.beginPath(); ctx.moveTo(so[0], so[1]); ctx.lineTo(sr[0], sr[1]); ctx.stroke();
    ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(so[0], so[1], 4.5, 0, Math.PI*2); ctx.fill(); ctx.restore();

    const as = 0.28;
    const pT = drawArrow3D(ctx, proj, r, vAdd(r, vScale(tanAcc, as)), C_Q, 2.4);
    const pC = drawArrow3D(ctx, proj, r, vAdd(r, vScale(curvAcc, as)), C_C, 2.6);
    const pTot = drawArrow3D(ctx, proj, r, vAdd(r, vScale(totAcc, as)), C_X, 2.8);
    if (vNorm(tanAcc) > 0.1) drawLabel(ctx, 'Jq̈', pT[0]+6, pT[1]-6, C_Q);
    if (vNorm(curvAcc) > 0.1) drawLabel(ctx, 'J̇q̇ (指转轴)', pC[0]+6, pC[1]+10, C_C);
    if (vNorm(totAcc) > 0.1) drawLabel(ctx, 'ẍ', pTot[0]+8, pTot[1], C_X);

    ctx.fillStyle = C_INK; ctx.beginPath(); ctx.arc(sr[0], sr[1], 6, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();

    readout.textContent = [
      `点积 ω·r        = ${fmt(vDot(wVec, r))}`,
      `‖J̇q̇‖ (指转轴)   = ${vNorm(curvAcc).toFixed(2)}`,
      `‖r × (J̇q̇)‖      = ${vNorm(rCrossCurv).toFixed(2)} ${vNorm(rCrossCurv)>0.05?'← 3D 非零!':'← 平面退化为 0'}`
    ].join('\n');
  };
}

// ============================================================
// SD4: 3D Zero-Force T-Handle Flip — Continuous RK4 vs Discrete BDF2 (NO dJ*v!)
// ============================================================
function initSD4() {
  const canvas = document.getElementById('sd4');
  const readout = document.getElementById('sd4-readout');
  const cam = { yaw: 0.55, pitch: 0.30, dist: 4.6 };
  const btnRK4 = document.getElementById('sd4-rk4'), btnBDF2 = document.getElementById('sd4-bdf2');
  const btnX = document.getElementById('sd4-ax-x'), btnY = document.getElementById('sd4-ax-y'), btnZ = document.getElementById('sd4-ax-z');
  const btnToggle = document.getElementById('sd4-toggle'), btnReset = document.getElementById('sd4-reset');

  const particles = [
    { m: 1.6, X: [ 0.00, -0.55, 0.00], col: C_ERR },
    { m: 0.8, X: [-1.15,  0.55, 0.00], col: C_Q   },
    { m: 0.8, X: [ 1.15,  0.55, 0.00], col: C_X   },
  ];

  let solver = 'rk4', axis = 'y', running = true;
  let quat = [1,0,0,0], omega = [0.15, 5.2, 0.08];
  let xCur = [], xPrev = [], vCur = [], vPrev = [], bdfIters = 0;
  let trail = [];

  attachOrbit(canvas, cam);

  function derivRK4(q, w) {
    const R = quatToMat(q);
    const Iw = [[0,0,0],[0,0,0],[0,0,0]], b = [0,0,0];
    for (const p of particles) {
      const r = matVec(R, p.X), r2 = vDot(r, r);
      for (let i=0;i<3;i++) for (let j=0;j<3;j++) Iw[i][j] += p.m*((i===j?r2:0)-r[i]*r[j]);
      const bi = vCross(r, vCross(w, vCross(w, r)));
      b[0] += p.m*bi[0]; b[1] += p.m*bi[1]; b[2] += p.m*bi[2];
    }
    return { dq: quatDeriv(q, w), dw: solveLinear(Iw, [-b[0],-b[1],-b[2]]), b };
  }

  function stepRK4(dt) {
    const add = (a, b, s) => a.map((v, i) => v + b[i]*s);
    const k1 = derivRK4(quat, omega);
    const k2 = derivRK4(add(quat, k1.dq, dt/2), add(omega, k1.dw, dt/2));
    const k3 = derivRK4(add(quat, k2.dq, dt/2), add(omega, k2.dw, dt/2));
    const k4 = derivRK4(add(quat, k3.dq, dt),   add(omega, k3.dw, dt));
    for (let i=0;i<4;i++) quat[i] += (dt/6)*(k1.dq[i]+2*k2.dq[i]+2*k3.dq[i]+k4.dq[i]);
    quat = quatNormalize(quat);
    for (let i=0;i<3;i++) omega[i] += (dt/6)*(k1.dw[i]+2*k2.dw[i]+2*k3.dw[i]+k4.dw[i]);
  }

  function stepBDF2(dt) {
    const hEff = (2/3)*dt, invH2 = 1/(hEff*hEff);
    const xHat = xCur.map((x, i) => vSub(vScale(x, 4/3), vScale(xPrev[i], 1/3)));
    const vHat = vCur.map((v, i) => vSub(vScale(v, 4/3), vScale(vPrev[i], 1/3)));
    const xTilde = xHat.map((xh, i) => vAdd(xh, vScale(vHat[i], hEff)));

    let q = quatNormalize(quatMul(quatFromRotVec(vScale(omega, dt)), quat));
    for (let it=0; it<12; it++) {
      bdfIters = it;
      const R = quatToMat(q);
      const grad = [0,0,0], H = [[0,0,0],[0,0,0],[0,0,0]], Hgn = [[0,0,0],[0,0,0],[0,0,0]];
      let E = 0;
      particles.forEach((p, idx) => {
        const r = matVec(R, p.X), dx = vSub(r, xTilde[idx]);
        E += 0.5*p.m*invH2*vDot(dx, dx);
        const gx = vScale(dx, p.m*invH2);
        const J = negSkew(r);
        for (let a=0;a<3;a++) {
          grad[a] += J[0][a]*gx[0] + J[1][a]*gx[1] + J[2][a]*gx[2];
          for (let b=0;b<3;b++) {
            const v = p.m*invH2*(J[0][a]*J[0][b] + J[1][a]*J[1][b] + J[2][a]*J[2][b]);
            Hgn[a][b] += v;
            H[a][b] += v + 0.5*(gx[a]*r[b] + r[a]*gx[b]) - (a===b?vDot(gx,r):0);
          }
        }
      });
      if (vNorm(grad) < 1e-10) break;
      let du = solveLinear(H, vScale(grad, -1));
      if (!Number.isFinite(vDot(grad, du)) || vDot(grad, du) >= 0) du = solveLinear(Hgn, vScale(grad, -1));
      q = quatNormalize(quatMul(quatFromRotVec(du), q));
    }
    const R = quatToMat(q);
    const xNew = particles.map(p => matVec(R, p.X));
    const vNew = xNew.map((x, i) => vScale(vSub(x, xHat[i]), 1/hEff));
    // Project omega purely for readout/warmstart
    const Iw = [[0,0,0],[0,0,0],[0,0,0]], rhsW = [0,0,0];
    particles.forEach((p, i) => {
      const r = xNew[i], r2 = vDot(r, r), rxv = vCross(r, vNew[i]);
      for (let a=0;a<3;a++) {
        rhsW[a] += p.m * rxv[a];
        for (let b=0;b<3;b++) Iw[a][b] += p.m*((a===b?r2:0)-r[a]*r[b]);
      }
    });
    omega = solveLinear(Iw, rhsW);
    quat = q;
    xPrev = xCur; xCur = xNew; vPrev = vCur; vCur = vNew;
  }

  function resetAll() {
    quat = [1,0,0,0];
    omega = axis === 'x' ? [5.2, 0.16, 0.12] : (axis === 'y' ? [0.15, 5.2, 0.08] : [0.14, 0.16, 5.2]);
    const R0 = quatToMat(quat);
    xCur = particles.map(p => matVec(R0, p.X));
    vCur = particles.map((p, i) => vCross(omega, xCur[i]));
    // 1 tiny backward step (-0.015s) to initialize BDF2 history cleanly
    let qb = [...quat], wb = [...omega];
    for (let s=0;s<4;s++) {
      const k1 = derivRK4(qb, wb);
      qb = quatNormalize(qb.map((c,i) => c - k1.dq[i]*0.015/4));
      wb = wb.map((c,i) => c - k1.dw[i]*0.015/4);
    }
    const Rb = quatToMat(qb);
    xPrev = particles.map(p => matVec(Rb, p.X));
    vPrev = particles.map((p, i) => vCross(wb, xPrev[i]));
    trail = [];
  }

  btnRK4.addEventListener('click', () => { solver = 'rk4'; btnRK4.classList.add('active'); btnBDF2.classList.remove('active'); resetAll(); });
  btnBDF2.addEventListener('click', () => { solver = 'bdf2'; btnBDF2.classList.add('active'); btnRK4.classList.remove('active'); resetAll(); });
  btnX.addEventListener('click', () => { axis='x'; btnX.classList.add('active'); btnY.classList.remove('active'); btnZ.classList.remove('active'); resetAll(); });
  btnY.addEventListener('click', () => { axis='y'; btnY.classList.add('active'); btnX.classList.remove('active'); btnZ.classList.remove('active'); resetAll(); });
  btnZ.addEventListener('click', () => { axis='z'; btnZ.classList.add('active'); btnX.classList.remove('active'); btnY.classList.remove('active'); resetAll(); });
  btnReset.addEventListener('click', resetAll);
  btnToggle.addEventListener('click', () => { running = !running; btnToggle.textContent = running ? '暂停' : '继续'; });

  resetAll();

  return function step(dt) {
    if (running) {
      if (solver === 'rk4') { for (let i=0;i<5;i++) stepRK4(0.015/5); }
      else { stepBDF2(0.015); }
    }
    const R = quatToMat(quat);
    const pts = particles.map(p => ({ ...p, r: matVec(R, p.X) }));
    const tip = pts[0].r;
    if (running) { trail.push([...tip]); if (trail.length > 130) trail.shift(); }

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.38, 0.52);
    drawAxes3D(ctx, proj, 1.3);

    if (trail.length > 2) {
      ctx.save();
      for (let i=1;i<trail.length;i++) {
        const a = proj(trail[i-1]), b = proj(trail[i]);
        ctx.strokeStyle = `rgba(225,29,72,${(i/trail.length)*0.45})`; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }
      ctx.restore();
    }

    const joint = matVec(R, [0, 0.55, 0]);
    const s0 = proj(pts[0].r), s1 = proj(pts[1].r), s2 = proj(pts[2].r), sj = proj(joint);
    ctx.save(); ctx.strokeStyle = '#334155'; ctx.lineWidth = 5; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(s0[0], s0[1]); ctx.lineTo(sj[0], sj[1]); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(s1[0], s1[1]); ctx.lineTo(s2[0], s2[1]); ctx.stroke(); ctx.restore();

    const pw = drawArrow3D(ctx, proj, [0,0,0], vScale(omega, 0.22), C_X, 2.4);
    drawLabel(ctx, 'ω', pw[0]+6, pw[1], C_X);

    pts.map(p => ({ p, s: proj(p.r) })).sort((a,b) => a.s[2] - b.s[2]).forEach(({ p, s }) => {
      ctx.fillStyle = p.col; ctx.beginPath(); ctx.arc(s[0], s[1], p.m>1?9:7.5, 0, Math.PI*2); ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.8; ctx.stroke();
    });

    const E = particles.reduce((acc, p, i) => {
      const v = solver === 'rk4' ? vCross(omega, pts[i].r) : vCur[i];
      return acc + 0.5*p.m*vDot(v, v);
    }, 0);
    readout.textContent = [
      `求解器   : ${solver === 'rk4' ? '连续 RK4 (显式算 ω×Iω)' : `离散 BDF2 (直接优化 q, 牛顿 ${bdfIters} 步)`}`,
      `角速度 ω : (${fmt(omega[0])},${fmt(omega[1])},${fmt(omega[2])})`,
      `动能 T   : ${E.toFixed(2)}   柄端 y = ${fmt(tip[1])} ${tip[1]>0.25?'↑ 翻转!':''}`
    ].join('\n');
  };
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
  initSD1();
  initSD2();
  const step3 = initSD3();
  const step4 = initSD4();

  let last = performance.now();
  function loop(now) {
    const dt = Math.min(0.032, (now - last) / 1000);
    last = now;
    step3(dt);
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
