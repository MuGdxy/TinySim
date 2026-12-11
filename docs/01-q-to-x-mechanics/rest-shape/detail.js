'use strict';

const C_Q    = '#2563eb';
const C_X    = '#0d9488';
const C_C    = '#d97706';
const C_LOOP = '#7c3aed';
const C_ERR  = '#e11d48';
const C_INK  = '#141824';
const C_MUTE = '#828ca1';

const vAdd   = (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const vScale = (a, s) => [a[0]*s, a[1]*s, a[2]*s];
const matVec = (R, v) => [
  R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2],
  R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2],
  R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2],
];
const I3 = () => [[1,0,0],[0,1,0],[0,0,1]];

function setupCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.parentElement.getBoundingClientRect();
  const w = Math.max(200, Math.floor(rect.width));
  const h = Math.max(180, Math.floor(rect.height));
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
  const scale = Math.min(w, h) * scaleMul, dist = cam.dist || 5.4;
  return function proj(p) {
    const x1 = cy*p[0] + sy*p[2], z1 = -sy*p[0] + cy*p[2];
    const y2 = cp*p[1] - sp*z1,   z2 =  sp*p[1] + cp*z1;
    const persp = dist / Math.max(0.8, dist - z2);
    return [w*0.5 + x1*scale*persp, h*cyRatio - y2*scale*persp, z2];
  };
}

function drawArrow2D(ctx, x1, y1, x2, y2, color, width = 2.4, dashed = false, headLen = 8.5) {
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

function drawLabel(ctx, text, x, y, color = C_INK, align = 'left') {
  ctx.save();
  ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.textAlign = align; ctx.textBaseline = 'middle';
  ctx.lineWidth = 3.5; ctx.strokeStyle = 'rgba(251,252,254,0.92)';
  ctx.strokeText(text, x, y); ctx.fillStyle = color; ctx.fillText(text, x, y); ctx.restore();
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
    ctx.strokeStyle = strokeCol; ctx.lineWidth = 1.5; ctx.stroke();
  });
  ctx.restore();
}

// ============================================================
// RD1: Overlapping Assembled Arm <-> Disjoint Rest Shape Ω₀ = ⊔ Ω₀,k
// ============================================================
function initRD1() {
  const canvas = document.getElementById('rd1');
  const sl = document.getElementById('rd1-s');
  const vEl = document.getElementById('rd1-v');
  const readout = document.getElementById('rd1-readout');
  const btnAsm = document.getElementById('rd1-asm');
  const btnRest = document.getElementById('rd1-rest');
  const cam = { yaw: 0.42, pitch: 0.28, dist: 5.4 };

  let targetAlpha = 0, curAlpha = 0;

  btnAsm.addEventListener('click', () => {
    targetAlpha = 0; btnAsm.classList.add('active'); btnRest.classList.remove('active');
  });
  btnRest.addEventListener('click', () => {
    targetAlpha = 1; btnRest.classList.add('active'); btnAsm.classList.remove('active');
  });
  sl.addEventListener('input', () => {
    targetAlpha = parseFloat(sl.value);
    curAlpha = targetAlpha;
    btnAsm.classList.toggle('active', targetAlpha < 0.05);
    btnRest.classList.toggle('active', targetAlpha > 0.95);
  });
  attachOrbit(canvas, cam);

  // 3 links whose assembled housings deliberately overlap at x = -0.35 and x = +0.35!
  const links = [
    { name: 'Ω₀,₁', asmCenter: [-0.70, 0, 0], half: [0.46, 0.17, 0.17], offset: [-0.62, 0,  0.30], col: C_Q },
    { name: 'Ω₀,₂', asmCenter: [ 0.00, 0, 0], half: [0.46, 0.15, 0.15], offset: [ 0.00, 0, -0.30], col: C_X },
    { name: 'Ω₀,₃', asmCenter: [ 0.70, 0, 0], half: [0.46, 0.13, 0.13], offset: [ 0.62, 0,  0.30], col: C_C },
  ];

  // Two distinct material points X_A (in link 1) and X_B (in link 2) that sit at the EXACT same Euclidean point (-0.35, 0, 0) when assembled!
  const xOverlap = [-0.35, 0, 0];

  return function step(dt) {
    if (Math.abs(targetAlpha - curAlpha) > 1e-3) {
      curAlpha += (targetAlpha - curAlpha) * Math.min(1, dt * 7);
      sl.value = curAlpha.toFixed(2);
    }
    vEl.textContent = curAlpha.toFixed(2);

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const proj = makeProjector(w, h, cam, 0.34, 0.54);

    // Subtle floor
    ctx.save(); ctx.strokeStyle = '#e5e9f2'; ctx.lineWidth = 1;
    for (let v=-1.6; v<=1.61; v+=0.8) {
      const a1=proj([v,-0.75,-1.2]), b1=proj([v,-0.75,1.2]), a2=proj([-1.6,-0.75,v*0.75]), b2=proj([1.6,-0.75,v*0.75]);
      ctx.beginPath(); ctx.moveTo(a1[0],a1[1]); ctx.lineTo(b1[0],b1[1]); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(a2[0],a2[1]); ctx.lineTo(b2[0],b2[1]); ctx.stroke();
    }
    ctx.restore();

    links.forEach(lk => {
      const c = vAdd(lk.asmCenter, vScale(lk.offset, curAlpha));
      drawBox3D(ctx, proj, c, I3(), lk.half, lk.col + '26', lk.col);
      const st = proj(vAdd(c, [0, lk.half[1] + 0.16, 0]));
      drawLabel(ctx, lk.name, st[0], st[1], lk.col, 'center');
    });

    // Track the two overlapping points X_A and X_B
    const pA = vAdd(xOverlap, vScale(links[0].offset, curAlpha));
    const pB = vAdd(xOverlap, vScale(links[1].offset, curAlpha));
    const sA = proj(pA), sB = proj(pB);
    const distAB = Math.hypot(pA[0]-pB[0], pA[1]-pB[1], pA[2]-pB[2]);

    if (curAlpha > 0.04) {
      ctx.save(); ctx.strokeStyle = C_LOOP; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(sA[0], sA[1]); ctx.lineTo(sB[0], sB[1]); ctx.stroke(); ctx.restore();
    }

    ctx.fillStyle = C_ERR;
    ctx.beginPath(); ctx.arc(sA[0], sA[1], 6, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();
    ctx.fillStyle = C_LOOP;
    ctx.beginPath(); ctx.arc(sB[0], sB[1], 6, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.6; ctx.stroke();

    if (curAlpha < 0.08) {
      drawLabel(ctx, '装配态重合: x(0;X_A) = x(0;X_B)', sA[0], sA[1] + 24, C_ERR, 'center');
    } else {
      drawLabel(ctx, 'X_A ∈ Ω₀,₁', sA[0] - 8, sA[1] + 16, C_ERR, 'right');
      drawLabel(ctx, 'X_B ∈ Ω₀,₂', sB[0] + 8, sB[1] + 16, C_LOOP, 'left');
    }

    readout.textContent = curAlpha < 0.08
      ? [
          `状态: 装配态 x(0; X) — 相邻轴承设计重叠`,
          `‖x(0; X_A) - x(0; X_B)‖ = 0.000 (欧式重合)`,
          `提示: 点击“摊开成 Rest Shape”看它们的唯一标识!`
        ].join('\n')
      : [
          `状态: 参考空间 Ω₀ = Ω₀,₁ ⊔ Ω₀,₂ ⊔ Ω₀,₃`,
          `标识间距 ‖X_A - X_B‖ = ${distAB.toFixed(3)} > 0 (严格不重叠!)`,
          `任意连杆只要加上平移 c_k，总能得到全局唯一 X。`
        ].join('\n');
  };
}

// ============================================================
// RD2: Strict Bijection (d > 0) vs Penetration Normal Ambiguity (d < 0)
// ============================================================
function initRD2() {
  const canvas = document.getElementById('rd2');
  const sx = document.getElementById('rd2-sx'), sy = document.getElementById('rd2-sy');
  const vx = document.getElementById('rd2-vx'), vy = document.getElementById('rd2-vy');
  const readout = document.getElementById('rd2-readout');

  document.getElementById('rd2-sep').addEventListener('click', () => { sx.value = -0.95; sy.value = 0.08; render(); });
  document.getElementById('rd2-pen').addEventListener('click', () => { sx.value = -0.35; sy.value = 0.05; render(); });
  document.getElementById('rd2-deep').addEventListener('click', () => { sx.value =  0.32; sy.value = 0.05; render(); });
  [sx, sy].forEach(el => el.addEventListener('input', render));

  // Fixed orange box centered at (0, 0), half-extents (0.45, 0.35)
  const A = { cx: 0, cy: 0, hx: 0.45, hy: 0.35 };
  // Movable blue box half-extents (0.30, 0.25)
  const Bhx = 0.30, Bhy = 0.25;

  function render() {
    const bx = parseFloat(sx.value), by = parseFloat(sy.value);
    vx.textContent = bx.toFixed(2); vy.textContent = by.toFixed(2);

    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const scale = Math.min(w, h) * 0.36;
    const ox = w * 0.5, oy = h * 0.52;
    const toS = (x, y) => [ox + x*scale, oy - y*scale];

    // Subtle grid
    ctx.save(); ctx.strokeStyle = '#eef1f6'; ctx.lineWidth = 1;
    for (let x = -2; x <= 2; x += 0.5) {
      const a = toS(x, -1.5), b = toS(x, 1.5);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    for (let y = -1.5; y <= 1.5; y += 0.5) {
      const a = toS(-2, y), b = toS(2, y);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    ctx.restore();

    // Draw Box A (amber)
    const [ax1, ay1] = toS(A.cx - A.hx, A.cy + A.hy);
    const [ax2, ay2] = toS(A.cx + A.hx, A.cy - A.hy);
    ctx.fillStyle = 'rgba(217,119,6,0.16)'; ctx.strokeStyle = C_C; ctx.lineWidth = 2.2;
    ctx.fillRect(ax1, ay1, ax2 - ax1, ay2 - ay1);
    ctx.strokeRect(ax1, ay1, ax2 - ax1, ay2 - ay1);

    // Draw medial axis of Box A (dashed)
    const [mx1, my1] = toS(0, A.hy), [mx2, my2] = toS(0, -A.hy);
    ctx.save(); ctx.strokeStyle = 'rgba(217,119,6,0.35)'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(mx1, my1); ctx.lineTo(mx2, my2); ctx.stroke(); ctx.restore();

    // Draw Box B (blue)
    const [bx1, by1] = toS(bx - Bhx, by + Bhy);
    const [bx2, by2] = toS(bx + Bhx, by - Bhy);
    ctx.fillStyle = 'rgba(37,99,235,0.16)'; ctx.strokeStyle = C_Q; ctx.lineWidth = 2.2;
    ctx.fillRect(bx1, by1, bx2 - bx1, by2 - by1);
    ctx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);

    // Compute overlap along X and Y
    const ovX = (A.hx + Bhx) - Math.abs(bx - A.cx);
    const ovY = (A.hy + Bhy) - Math.abs(by - A.cy);

    if (ovX <= 0 || ovY <= 0) {
      // Strictly separated: unique shortest distance & unique exit normal!
      const cAx = Math.max(-A.hx, Math.min(A.hx, bx));
      const cAy = Math.max(-A.hy, Math.min(A.hy, by));
      const cBx = Math.max(bx - Bhx, Math.min(bx + Bhx, cAx));
      const cBy = Math.max(by - Bhy, Math.min(by + Bhy, cAy));
      const d = Math.hypot(cBx - cAx, cBy - cAy);
      const sA = toS(cAx, cAy), sB = toS(cBx, cBy);
      drawArrow2D(ctx, sA[0], sA[1], sB[0], sB[1], C_X, 2.6);
      drawLabel(ctx, `唯一最短距 d = ${d.toFixed(2)} > 0`, (sA[0]+sB[0])/2, Math.min(sA[1],sB[1]) - 14, C_X, 'center');

      readout.textContent = [
        `双射状态 : ✓ 严格双射 (X ↔ x 一一对应)`,
        `最短距离 : d = ${d.toFixed(3)} > 0`,
        `排斥法向 : 唯一且光滑良定义！`
      ].join('\n');
    } else {
      // Overlapping region: multiple X map to the same x!
      const ix1 = Math.max(-A.hx, bx - Bhx), ix2 = Math.min(A.hx, bx + Bhx);
      const iy1 = Math.max(-A.hy, by - Bhy), iy2 = Math.min(A.hy, by + Bhy);
      const [rx1, ry1] = toS(ix1, iy2), [rx2, ry2] = toS(ix2, iy1);
      ctx.fillStyle = 'rgba(225,29,72,0.34)'; ctx.strokeStyle = C_ERR; ctx.lineWidth = 2;
      ctx.fillRect(rx1, ry1, rx2 - rx1, ry2 - ry1);
      ctx.strokeRect(rx1, ry1, rx2 - rx1, ry2 - ry1);

      // Competing exit directions (horizontal vs vertical)
      const [bcx, bcy] = toS(bx, by);
      const dirX = bx >= 0 ? 1 : -1;
      const dirY = by >= 0 ? 1 : -1;
      const pickX = ovX <= ovY;
      const [exX, eyX] = toS(bx + dirX * Math.max(0.28, ovX), by);
      const [exY, eyY] = toS(bx, by + dirY * Math.max(0.28, ovY));

      drawArrow2D(ctx, bcx, bcy, exX, eyX, pickX ? C_ERR : 'rgba(225,29,72,0.38)', pickX ? 3.0 : 1.7, !pickX);
      drawArrow2D(ctx, bcx, bcy, exY, eyY, !pickX ? C_ERR : 'rgba(225,29,72,0.38)', !pickX ? 3.0 : 1.7, pickX);
      drawLabel(ctx, '红区: 多个 X 映射到同一 x！', ox, oy + A.hy*scale + 22, C_ERR, 'center');

      const flipped = bx > 0;
      readout.textContent = [
        `双射状态 : ✗ 穿透！多个 X 落到同一 x`,
        `竞争退出 : 水平穿透=${ovX.toFixed(2)} vs 垂直穿透=${ovY.toFixed(2)}`,
        `局部法向 : ${pickX ? (dirX>0 ? '向右(+X) ← 已越过中轴反转!' : '向左(-X)') : (dirY>0 ? '向上(+Y)' : '向下(-Y)')}`
      ].join('\n');
    }
  }

  window.addEventListener('resize', render);
  render();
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
  const step1 = initRD1();
  initRD2();

  let last = performance.now();
  function loop(now) {
    const dt = Math.min(0.032, (now - last) / 1000);
    last = now;
    step1(dt);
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
