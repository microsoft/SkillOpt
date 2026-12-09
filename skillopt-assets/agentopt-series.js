/* AgentOpt series switcher — one shared file for every AgentOpt project page.
 * Usage: <script src="assets/agentopt-series.js" data-current="EnvOpt" defer></script>
 * Optional: data-mount="<css selector>" (container to append to), data-before="<css selector>" (insert before).
 * To add a project, edit PROJECTS and copy this file to every site.
 */
(function () {
  var PROJECTS = [  // chronological (arXiv submission order)
    { name: 'SkillLens', mark: 'SL', what: 'Studies what makes model-generated skills useful, from experience to extraction to use', url: 'https://microsoft.github.io/SkillLens/', code: 'https://github.com/microsoft/SkillLens', paper: 'https://arxiv.org/abs/2605.23899', color: '#0284c7' },
    { name: 'SkillOpt', what: 'Trains reusable natural-language skills for frozen agents', url: 'https://microsoft.github.io/SkillOpt/', code: 'https://github.com/microsoft/SkillOpt', paper: 'https://arxiv.org/abs/2605.23904', color: '#7c3aed' },
    { name: 'Resource2Skill', mark: 'R2', what: 'Distills human tutorials and resources into executable agent skills', url: 'https://microsoft.github.io/Resource2Skill/', code: 'https://github.com/microsoft/Resource2Skill', paper: 'https://arxiv.org/abs/2606.29538', color: '#db2777' },
    { name: 'EnvOpt', what: 'Builds the training environments an agent needs', url: 'https://microsoft.github.io/EnvOpt/', code: 'https://github.com/microsoft/EnvOpt', paper: 'https://arxiv.org/abs/2611.41901', color: '#2563eb' },
    { name: 'EvalOpt', what: 'Evolves evaluators for open-ended tasks from human feedback', url: 'https://microsoft.github.io/EvalOpt/', code: 'https://github.com/microsoft/EvalOpt', paper: 'https://arxiv.org/abs/2612.02431', color: '#1e9f74' },
    { name: 'Freehand', what: 'An agent harness that leaves the decisions to the model', url: 'https://microsoft.github.io/FreeHand/', code: 'https://github.com/microsoft/FreeHand', paper: 'https://arxiv.org/abs/2612.02442', color: '#f2641f' }
  ];
  var MORE = 'More AgentOpt projects are on the way.';
  var HOME = 'https://microsoft.github.io/SkillOpt/agentopt/';

  var me = document.currentScript || document.querySelector('script[data-agentopt-series]') ||
    document.querySelector('script[src*="agentopt-series"]');
  var cfg = me ? me.dataset : {};
  var current = cfg.current || '';

  var CSS = '' +
    '.aos{position:relative;display:inline-flex;align-items:center;font:inherit;z-index:60;flex:none}' +
    '.aos-btn{display:inline-flex;align-items:center;gap:7px;height:34px;padding:0 12px 0 10px;border:1px solid rgba(100,116,139,.32);border-radius:999px;background:rgba(255,255,255,.72);color:inherit;font:inherit;font-size:14px;font-weight:600;letter-spacing:0;line-height:1;cursor:pointer;white-space:nowrap;-webkit-backdrop-filter:blur(6px);backdrop-filter:blur(6px);transition:border-color .15s,background .15s}' +
    '.aos-btn:hover,.aos.open .aos-btn{border-color:rgba(100,116,139,.6);background:#fff}' +
    '.aos-btn:focus-visible{outline:2px solid #2563eb;outline-offset:2px}' +
    '.aos-dots{display:inline-grid;grid-template-columns:repeat(3,6px);gap:3px}' +
    '.aos-dots i{width:6px;height:6px;border-radius:50%;display:block}' +
    '.aos-chev{width:10px;height:10px;transition:transform .18s;opacity:.7}' +
    '.aos.open .aos-chev{transform:rotate(180deg)}' +
    '.aos-panel{position:fixed;overflow-y:auto;overscroll-behavior:contain;z-index:2147483000;width:380px;max-width:calc(100vw - 24px);box-sizing:border-box;padding:8px 10px;border:1px solid rgba(148,163,184,.35);border-radius:16px;background:#fff;color:#0f172a;box-shadow:0 18px 48px rgba(15,23,42,.16),0 2px 6px rgba(15,23,42,.06);opacity:0;visibility:hidden;transform:translateY(-6px);transition:opacity .16s,transform .16s,visibility 0s .16s;text-align:left;font-family:system-ui,-apple-system,"Segoe UI",Roboto,Inter,sans-serif}' +
    '.aos-panel.aos-scroll{-webkit-mask-image:linear-gradient(#000 calc(100% - 28px),transparent);mask-image:linear-gradient(#000 calc(100% - 28px),transparent)}.aos-panel.aos-scroll.aos-end{-webkit-mask-image:none;mask-image:none}' +
    '.aos-panel.open{opacity:1;visibility:visible;transform:none;transition:opacity .16s,transform .16s}' +
    '.aos-panel:before{content:"";position:absolute;left:0;right:0;top:-18px;height:18px}' +
        '.aos-head{padding:4px 10px 8px;border-bottom:1px solid #f1f5f9;margin-bottom:4px}' +
    '.aos-head b{display:block;font-size:15px;font-weight:700;color:#0f172a;white-space:nowrap}' +
    '.aos-home{display:flex;align-items:baseline;justify-content:space-between;gap:10px;text-decoration:none!important;color:inherit!important}.aos-home span{font-size:12.5px;font-weight:650;color:#4f46e5}.aos-home:hover span{text-decoration:underline}' +
    '.aos-head small{display:block;margin-top:2px;font-size:12.5px;line-height:1.45;color:#64748b}' +
    '.aos-item{display:flex;gap:12px;align-items:flex-start;padding:6px 10px;border-radius:11px;border:1px solid transparent;text-decoration:none!important;color:inherit!important;transition:background .12s}' +
    '.aos-item:not(.cur):hover{background:#f8fafc}' +
    '.aos-title{color:inherit!important;text-decoration:none!important}.aos-title:hover b{text-decoration:underline}' +
    '.aos-links{display:flex;flex-wrap:wrap;gap:4px 14px;margin-top:4px;font-size:12.5px;font-weight:600}' +
    '.aos-links a{color:var(--aos-c,#334155)!important;text-decoration:none!important}.aos-links a:hover{text-decoration:underline!important}' +
    '.aos-soon{color:#94a3b8;font-weight:500}' +
    '.aos-item.cur{background:var(--aos-tint);border-color:var(--aos-line)}' +
    '.aos-mark{flex:none;width:32px;height:32px;border-radius:9px;display:grid;place-items:center;color:#fff;font-size:12px;font-weight:800;letter-spacing:-.02em}' +
    '.aos-txt{min-width:0}' +
    '.aos-name{display:flex;align-items:center;flex-wrap:wrap;gap:4px 8px;font-size:15px;font-weight:700;line-height:1.25}' +
    '.aos-name b{font-weight:700}' +
    '.aos-tag{font-size:11px;font-weight:600;padding:2px 8px;border-radius:999px;background:#fff;border:1px solid var(--aos-line);color:var(--aos-c)}' +
    '.aos-what{margin-top:2px;font-size:13px;line-height:1.4;color:#475569;text-wrap:pretty}' +
        '.aos-more{margin-top:4px;padding:8px 10px 2px;border-top:1px solid #f1f5f9;font-size:13px;color:#475569;font-style:italic;text-align:center}' +
    '@media (max-width:640px){.aos-btn{height:32px;padding:0 10px;font-size:13px}.aos-btn .aos-label-long{display:none}}';

  function initials(p) { return p.mark || p.name.replace(/Opt$/, '').slice(0, 2); }

  function build() {
    var root = document.createElement('div');
    root.className = 'aos';
    root.setAttribute('data-agentopt-series', '');
    var dots = PROJECTS.map(function (p) { return '<i style="background:' + p.color + '"></i>'; }).join('');
    var items = PROJECTS.map(function (p) {
      var cur = p.name === current;
      var vars = '--aos-c:' + p.color + ';--aos-tint:' + p.color + '12;--aos-line:' + p.color + '40';
      var links = '<span class="aos-links">' +
        (cur ? '' : '<a href="' + p.url + '">Project page</a>') +
        (p.paper ? '<a href="' + p.paper + '">arXiv</a>' : '<span class="aos-soon">Paper coming soon</span>') +
        '<a href="' + p.code + '">Code</a></span>';
      var inner = '<span class="aos-mark" style="background:' + p.color + '">' + initials(p) + '</span>' +
        '<span class="aos-txt"><span class="aos-name">' +
        (cur ? '<b>' + p.name + '</b><span class="aos-tag">You are here</span>' : '<a class="aos-title" href="' + p.url + '"><b>' + p.name + '</b></a>') +
        '</span><span class="aos-what" style="display:block">' + p.what + '</span>' + links + '</span>';
      return '<div class="aos-item' + (cur ? ' cur" aria-current="page"' : '"') + ' style="' + vars + '">' + inner + '</div>';
    }).join('');
    root.innerHTML =
      '<button type="button" class="aos-btn" aria-haspopup="true" aria-expanded="false">' +
      '<span class="aos-dots" aria-hidden="true">' + dots + '</span>' +
      '<span>AgentOpt<span class="aos-label-long"> series</span></span>' +
      '<svg class="aos-chev" viewBox="0 0 10 10" aria-hidden="true"><path d="M1.5 3.5 5 7l3.5-3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>' +
      '</button>';
    var panel = document.createElement('div');
    panel.className = 'aos-panel';
    panel.setAttribute('role', 'menu');
    panel.setAttribute('aria-label', 'AgentOpt series');
    panel.innerHTML = '<div class="aos-head"><a class="aos-home" href="' + HOME + '"><b>The AgentOpt series</b><span>Overview →</span></a><small>Optimizing every part of an agent system: skills, environments, evaluators and harnesses.</small></div>' +
      items + '<div class="aos-more">' + MORE + '</div>';
    document.body.appendChild(panel);
    root._panel = panel;

    var btn = root.querySelector('.aos-btn');
    var timer;
    function place() {
      var r = btn.getBoundingClientRect(), vw = document.documentElement.clientWidth, pad = 12;
      var w = Math.min(380, vw - 2 * pad);
      var left = (r.left + r.width / 2 < vw / 2) ? r.left : r.right - w;
      left = Math.max(pad, Math.min(left, vw - w - pad));
      panel.style.width = w + 'px';
      panel.style.left = Math.round(left) + 'px';
      panel.style.top = Math.round(r.bottom + 14) + 'px';
      panel.style.maxHeight = Math.max(240, window.innerHeight - r.bottom - 26) + 'px';
      requestAnimationFrame(edge);
    }
    function edge() {
      panel.classList.toggle('aos-scroll', panel.scrollHeight > panel.clientHeight + 2);
      panel.classList.toggle('aos-end', panel.scrollTop + panel.clientHeight >= panel.scrollHeight - 2);
    }
    panel.addEventListener('scroll', edge, { passive: true });
    function set(open) {
      clearTimeout(timer);
      if (open) place();
      root.classList.toggle('open', open);
      panel.classList.toggle('open', open);
      btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    }
    function later() { timer = setTimeout(function () { set(false); }, 200); }
    var hoverable = window.matchMedia && window.matchMedia('(hover: hover) and (pointer: fine)').matches;
    if (hoverable) {
      root.addEventListener('mouseenter', function () { set(true); });
      root.addEventListener('mouseleave', later);
      panel.addEventListener('mouseenter', function () { clearTimeout(timer); });
      panel.addEventListener('mouseleave', later);
    }
    btn.addEventListener('click', function (e) { e.preventDefault(); e.stopPropagation(); set(!root.classList.contains('open')); });
    document.addEventListener('click', function (e) { if (!root.contains(e.target) && !panel.contains(e.target)) set(false); });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && root.classList.contains('open')) { set(false); btn.focus(); } });
    window.addEventListener('resize', function () { if (root.classList.contains('open')) place(); });
    window.addEventListener('scroll', function () { if (root.classList.contains('open')) place(); }, { passive: true });
    return root;
  }

  function mountPoint() {
    if (cfg.mount) { var m = document.querySelector(cfg.mount); if (m) return { parent: m, before: cfg.before ? m.querySelector(cfg.before) : null }; }
    var h = document.querySelector('header');
    if (!h) return null;
    var nav = h.querySelector('nav') || h;
    return { parent: nav, before: null };
  }

  function ensure() {
    if (document.querySelector('[data-agentopt-series]')) return true;
    var stale = document.querySelectorAll('.aos-panel'); for (var i = 0; i < stale.length; i++) stale[i].remove();
    var mp = mountPoint();
    if (!mp) return false;
    var el = build();
    if (mp.before && mp.before.parentNode === mp.parent) mp.parent.insertBefore(el, mp.before); else mp.parent.appendChild(el);
    return true;
  }

  function start() {
    if (!document.getElementById('aos-style')) {
      var s = document.createElement('style'); s.id = 'aos-style'; s.textContent = CSS; document.head.appendChild(s);
    }
    ensure();
    // Single-page apps may re-render the header; put the switcher back if it disappears.
    new MutationObserver(function () { ensure(); }).observe(document.body, { childList: true, subtree: true });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
