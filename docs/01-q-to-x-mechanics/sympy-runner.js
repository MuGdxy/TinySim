/* ==========================================================================
   TinySim — Lazy-Loaded In-Browser SymPy Runner (via Pyodide)
   - Collapsed by default so the tutorial stays clean & abstraction-first.
   - Zero-dependency offline Python syntax highlighting over editable code.
   - Zero network cost on page load: Pyodide + SymPy are only fetched on
     demand when the reader clicks "在浏览器运行 SymPy".
   ========================================================================== */
(function () {
  const PYODIDE_INDEX_URL = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';
  const PYODIDE_SCRIPT_URL = PYODIDE_INDEX_URL + 'pyodide.js';

  let pyodidePromise = null;
  let sympyVersion = '';

  /* ---------- Zero-dependency Python syntax highlighter ---------- */
  const PY_KEYWORDS = new Set([
    'import', 'from', 'as', 'def', 'return', 'for', 'in', 'if', 'elif', 'else',
    'while', 'try', 'except', 'finally', 'with', 'lambda', 'pass', 'break',
    'continue', 'and', 'or', 'not', 'is', 'True', 'False', 'None', 'assert', 'class',
  ]);

  const PY_BUILTINS = new Set([
    'sp', 'sympy', 'Matrix', 'symbols', 'Symbol', 'simplify', 'jacobian', 'hessian',
    'subs', 'eye', 'zeros', 'ones', 'Rational', 'vstack', 'hstack', 'cross', 'dot',
    'sin', 'cos', 'tan', 'diff', 'expand', 'factor', 'latex', 'pretty', 'pprint',
    'print', 'len', 'range', 'dict', 'list', 'tuple', 'sum', 'abs',
  ]);

  function escHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  // Single-pass tokenizer so comments/strings never get corrupted by later regexes
  const TOKEN_RE = /(#[^\n]*)|(\b[rRbBuUfF]{0,2}(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))|(\bdef\s+)([A-Za-z_]\w*)|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_]\w*\b)/g;

  function highlightPython(code) {
    let out = '';
    let last = 0;
    TOKEN_RE.lastIndex = 0;
    let m;
    while ((m = TOKEN_RE.exec(code)) !== null) {
      if (m.index > last) {
        out += escHtml(code.slice(last, m.index));
      }
      if (m[1]) {
        out += `<span class="tok-com">${escHtml(m[1])}</span>`;
      } else if (m[2]) {
        out += `<span class="tok-str">${escHtml(m[2])}</span>`;
      } else if (m[3] && m[4]) {
        out += `<span class="tok-kw">${escHtml(m[3].trimEnd())}</span> <span class="tok-fn">${escHtml(m[4])}</span>`;
      } else if (m[5]) {
        out += `<span class="tok-num">${escHtml(m[5])}</span>`;
      } else if (m[6]) {
        const word = m[6];
        if (PY_KEYWORDS.has(word)) {
          out += `<span class="tok-kw">${escHtml(word)}</span>`;
        } else if (PY_BUILTINS.has(word)) {
          out += `<span class="tok-bi">${escHtml(word)}</span>`;
        } else {
          out += escHtml(word);
        }
      }
      last = TOKEN_RE.lastIndex;
    }
    if (last < code.length) {
      out += escHtml(code.slice(last));
    }
    // Trailing space ensures the <pre> matches textarea height when ending with \n
    return out + (code.endsWith('\n') ? ' ' : '\n');
  }

  /* ---------- Lazy Pyodide loader ---------- */
  function loadScript(src, timeoutMs) {
    return new Promise((resolve, reject) => {
      if (typeof window.loadPyodide === 'function') {
        resolve();
        return;
      }
      const existing = document.querySelector('script[data-pyodide="1"]');
      if (existing) {
        existing.addEventListener('load', () => resolve(), { once: true });
        existing.addEventListener('error', () => reject(new Error('无法连接 Pyodide CDN')), { once: true });
        return;
      }
      const script = document.createElement('script');
      script.src = src;
      script.async = true;
      script.dataset.pyodide = '1';
      const timer = setTimeout(() => {
        reject(new Error('加载 Pyodide 超时（请检查网络或直接复制代码在本地 Python 运行）'));
      }, timeoutMs || 30000);
      script.onload = () => { clearTimeout(timer); resolve(); };
      script.onerror = () => {
        clearTimeout(timer);
        reject(new Error('无法访问 CDN 下载 Pyodide（离线或网络受限时，可点击“复制代码”在本地 Python 运行）'));
      };
      document.head.appendChild(script);
    });
  }

  async function getPyodide(onProgress) {
    if (pyodidePromise) return pyodidePromise;
    pyodidePromise = (async () => {
      if (onProgress) onProgress('首次运行：正在按需加载 Pyodide 运行时 (WebAssembly)...');
      await loadScript(PYODIDE_SCRIPT_URL, 35000);
      const pyodide = await window.loadPyodide({ indexURL: PYODIDE_INDEX_URL });
      if (onProgress) onProgress('首次运行：正在加载 SymPy 符号求导库（仅首次约 3–8 秒，之后瞬时）...');
      await pyodide.loadPackage('sympy');
      sympyVersion = await pyodide.runPythonAsync('import sympy; sympy.__version__');
      return pyodide;
    })();
    try {
      return await pyodidePromise;
    } catch (err) {
      pyodidePromise = null;
      throw err;
    }
  }

  const EXEC_WRAPPER = `
import io, json, contextlib, traceback
import sympy as sp

def _tinysim_exec(code_str):
    ns = {}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code_str, "<tinysim-sympy>", "exec"), ns, ns)
    except Exception:
        return json.dumps({"ok": False, "error": traceback.format_exc(), "stdout": buf.getvalue()})

    items = []
    out_obj = ns.get("OUT", None)
    if isinstance(out_obj, (list, tuple)):
        for entry in out_obj:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                lbl, val = entry
                try:
                    tex = sp.latex(val)
                except Exception:
                    tex = str(val)
                items.append({"label": str(lbl), "tex": tex})
    return json.dumps({"ok": True, "items": items, "stdout": buf.getvalue()})
`;

  let wrapperInstalled = false;

  function renderLatexEl(el, tex) {
    if (window.katex && typeof window.katex.render === 'function') {
      try {
        window.katex.render(tex, el, { displayMode: true, throwOnError: false });
        return;
      } catch (_) {}
    }
    el.textContent = tex;
  }

  function setupHighlightedEditor(ta) {
    const wrap = document.createElement('div');
    wrap.className = 'sympy-editor-wrap';
    const pre = document.createElement('pre');
    pre.className = 'sympy-highlight';
    pre.setAttribute('aria-hidden', 'true');
    const codeEl = document.createElement('code');
    pre.appendChild(codeEl);

    ta.parentNode.insertBefore(wrap, ta);
    wrap.appendChild(pre);
    wrap.appendChild(ta);

    function sync() {
      codeEl.innerHTML = highlightPython(ta.value);
      pre.scrollLeft = ta.scrollLeft;
      pre.scrollTop = ta.scrollTop;
    }

    ta.addEventListener('input', sync);
    ta.addEventListener('scroll', () => {
      pre.scrollLeft = ta.scrollLeft;
      pre.scrollTop = ta.scrollTop;
    });
    ta.addEventListener('keydown', (e) => {
      if (e.key === 'Tab') {
        e.preventDefault();
        const start = ta.selectionStart;
        const end = ta.selectionEnd;
        ta.value = ta.value.slice(0, start) + '    ' + ta.value.slice(end);
        ta.selectionStart = ta.selectionEnd = start + 4;
        sync();
      }
    });

    sync();
    return { sync };
  }

  function initCard(card) {
    const header = card.querySelector('.sympy-header');
    const ta = card.querySelector('.sympy-code');
    const toggleBtn = card.querySelector('.sympy-toggle');
    const runBtn = card.querySelector('.sympy-run');
    const resetBtn = card.querySelector('.sympy-reset');
    const copyBtn = card.querySelector('.sympy-copy');
    const statusEl = card.querySelector('.sympy-status');
    const outBox = card.querySelector('.sympy-output');
    if (!ta || !runBtn || !outBox) return;

    const initialCode = ta.value;
    const initialOutHTML = outBox.innerHTML;
    const editor = setupHighlightedEditor(ta);

    function setCollapsed(isCollapsed) {
      card.classList.toggle('collapsed', isCollapsed);
      if (toggleBtn) {
        toggleBtn.textContent = isCollapsed ? '▸ 展开代码' : '▾ 收起代码';
        toggleBtn.setAttribute('aria-expanded', String(!isCollapsed));
      }
    }

    // Default to collapsed (also present in HTML to avoid flash)
    setCollapsed(card.classList.contains('collapsed') || true);

    if (toggleBtn) {
      toggleBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        setCollapsed(!card.classList.contains('collapsed'));
      });
    }

    if (header) {
      header.addEventListener('click', (e) => {
        if (e.target.closest('button')) return;
        setCollapsed(!card.classList.contains('collapsed'));
      });
    }

    if (resetBtn) {
      resetBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        ta.value = initialCode;
        editor.sync();
        outBox.innerHTML = initialOutHTML;
        if (window.renderMathInElement) {
          window.renderMathInElement(outBox, {
            delimiters: [
              { left: '$$', right: '$$', display: true },
              { left: '$', right: '$', display: false },
            ],
            throwOnError: false,
          });
        }
        if (statusEl) {
          statusEl.className = 'sympy-status';
          statusEl.textContent = '已恢复默认代码与预验证输出';
        }
      });
    }

    if (copyBtn) {
      copyBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const orig = copyBtn.textContent;
        try {
          await navigator.clipboard.writeText(ta.value);
          copyBtn.textContent = '✓ 已复制';
        } catch (_) {
          setCollapsed(false);
          ta.select();
          document.execCommand('copy');
          copyBtn.textContent = '✓ 已复制';
        }
        setTimeout(() => { copyBtn.textContent = orig; }, 1600);
      });
    }

    runBtn.addEventListener('click', async (e) => {
      e.stopPropagation();
      // Auto-expand so reader sees progress and live KaTeX result
      setCollapsed(false);

      const origLabel = runBtn.textContent;
      runBtn.disabled = true;
      runBtn.textContent = '⏳ 运行中...';
      if (statusEl) {
        statusEl.className = 'sympy-status loading';
        statusEl.textContent = sympyVersion
          ? '正在调用浏览器 SymPy 计算...'
          : '首次运行：准备按需加载 Pyodide + SymPy...';
      }

      try {
        const pyodide = await getPyodide((msg) => {
          if (statusEl) {
            statusEl.className = 'sympy-status loading';
            statusEl.textContent = msg;
          }
        });

        if (!wrapperInstalled) {
          await pyodide.runPythonAsync(EXEC_WRAPPER);
          wrapperInstalled = true;
        }

        const t0 = performance.now();
        pyodide.globals.set('_tinysim_user_code', ta.value);
        const rawJson = await pyodide.runPythonAsync('_tinysim_exec(_tinysim_user_code)');
        const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
        const res = JSON.parse(rawJson);

        if (!res.ok) {
          if (statusEl) {
            statusEl.className = 'sympy-status error';
            statusEl.textContent = 'Python 执行报错（可修改代码重试或点击重置）';
          }
          outBox.innerHTML = '';
          const pre = document.createElement('pre');
          pre.className = 'sympy-err-log';
          pre.textContent = res.error || 'Unknown error';
          outBox.appendChild(pre);
          return;
        }

        outBox.innerHTML = '';
        const badge = document.createElement('div');
        badge.className = 'sympy-out-badge live';
        badge.textContent = `✓ 浏览器实时 SymPy ${sympyVersion} 计算结果（耗时 ${elapsed}s）`;
        outBox.appendChild(badge);

        if (res.items && res.items.length > 0) {
          for (const item of res.items) {
            const row = document.createElement('div');
            row.className = 'sympy-eq-row';
            const tex = item.label ? `${item.label} = ${item.tex}` : item.tex;
            renderLatexEl(row, tex);
            outBox.appendChild(row);
          }
        }

        if (res.stdout && res.stdout.trim()) {
          const details = document.createElement('details');
          details.className = 'sympy-stdout';
          if (!res.items || res.items.length === 0) details.open = true;
          const summary = document.createElement('summary');
          summary.textContent = '查看终端文本输出 (stdout)';
          const pre = document.createElement('pre');
          pre.textContent = res.stdout.trimEnd();
          details.appendChild(summary);
          details.appendChild(pre);
          outBox.appendChild(details);
        }

        if (statusEl) {
          statusEl.className = 'sympy-status ok';
          statusEl.textContent = `SymPy ${sympyVersion} 实时运行成功 (${elapsed}s) — 试试改写上面的 x(q) 再点一次！`;
        }
      } catch (err) {
        if (statusEl) {
          statusEl.className = 'sympy-status error';
          statusEl.textContent = err && err.message ? err.message : String(err);
        }
      } finally {
        runBtn.disabled = false;
        runBtn.textContent = origLabel;
      }
    });
  }

  function boot() {
    document.querySelectorAll('.sympy-card').forEach(initCard);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
