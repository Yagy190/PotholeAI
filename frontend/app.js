/* PotholeAI — Interactive Client Application */
(() => {
  'use strict';

  const state = {
    currentInspection: null,
    currentImageView: 'interactive',
    activeDetId: null,
    currentVideoInspection: null,
    activeDialogInspectionId: null,
    videoPollTimer: null,
    camStream: null,
    camAutoScan: false,
    camLoopTimer: null,
    camBusy: false,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, duration = 3200) {
    const el = $('toast');
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { el.hidden = true; }, duration);
  }

  function escapeHtml(str) {
    const d = document.createElement('div');
    d.textContent = str == null ? '' : String(str);
    return d.innerHTML;
  }

  function formatCost(cost) {
    if (!Array.isArray(cost) || cost.length !== 2 || cost[1] <= 0) return '$0';
    return `$${cost[0].toLocaleString()}–$${cost[1].toLocaleString()}`;
  }

  /* -------------------------------------------------------------
     Dialog light-dismiss fallback (per modern-web-guidance)
  ------------------------------------------------------------- */
  function initDialogFallbacks() {
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
        let pressedOutside = false;
        const outside = (e) => {
          const r = dialog.getBoundingClientRect();
          return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
        };
        dialog.addEventListener('pointerdown', (e) => { pressedOutside = outside(e); });
        dialog.addEventListener('pointerup', (e) => {
          if (pressedOutside && outside(e)) dialog.close();
          pressedOutside = false;
        });
      }
    }
    for (const dialog of document.querySelectorAll('dialog')) {
      dialog.addEventListener('close', () => {
        if (dialog.id === 'report-dialog' && dialog.returnValue === 'save') {
          saveCivicReportFromDialog();
        }
        // Always reset returnValue so Esc/cancel never leaks a stale value
        dialog.returnValue = '';
      });
    }
  }

  /* -------------------------------------------------------------
     Range slider dynamic fill fallback (when accent-color missing)
  ------------------------------------------------------------- */
  function syncRangeFallback(input) {
    const min = Number(input.min || 0);
    const max = Number(input.max || 100);
    const pct = ((Number(input.value) - min) / Math.max(1e-6, max - min)) * 100;
    input.style.setProperty('--progress', `${pct}%`);
  }

  /* -------------------------------------------------------------
     Accessible Tabbed Interface (per modern-web-guidance)
  ------------------------------------------------------------- */
  function initTabs() {
    const tabs = Array.from(document.querySelectorAll('.tablist [role="tab"]'));
    const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

    function selectTab(tab, focusTab = false) {
      const targetPanelId = 'panel-' + tab.id.replace('tab-', '');
      tabs.forEach((t) => {
        const selected = t === tab;
        t.setAttribute('aria-selected', String(selected));
        t.toggleAttribute('focusgroupstart', selected);
        if (selected) t.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      });
      panels.forEach((p) => {
        if (p.id === targetPanelId) {
          p.hidden = false;
          p.setAttribute('tabindex', '0');
        } else {
          p.hidden = 'until-found';
          p.removeAttribute('tabindex');
        }
      });
      if (focusTab) tab.focus();
      if (tab.id === 'tab-history') loadHistory();
    }

    tabs.forEach((tab, idx) => {
      tab.addEventListener('click', () => selectTab(tab));
      // Fallback arrow-key navigation where native focusgroup isn't supported
      tab.addEventListener('keydown', (e) => {
        if (Object.hasOwn(HTMLElement.prototype, 'focusGroup')) return;
        let next = null;
        if (e.key === 'ArrowRight') next = tabs[(idx + 1) % tabs.length];
        if (e.key === 'ArrowLeft') next = tabs[(idx - 1 + tabs.length) % tabs.length];
        if (e.key === 'Home') next = tabs[0];
        if (e.key === 'End') next = tabs[tabs.length - 1];
        if (next) {
          e.preventDefault();
          selectTab(next, true);
        }
      });
    });

    // Keep tab selection synced with find-in-page beforematch
    panels.forEach((panel) => {
      panel.addEventListener('beforematch', () => {
        const tabId = 'tab-' + panel.id.replace('panel-', '');
        const tab = $(tabId);
        if (tab) selectTab(tab);
      });
    });

    window._selectTabById = (id) => {
      const t = $(id);
      if (t) selectTab(t);
    };
  }

  /* -------------------------------------------------------------
     Health, Stats, and Samples
  ------------------------------------------------------------- */
  async function loadHealth() {
    try {
      const res = await fetch('/api/health');
      const data = await res.json();
      const badge = $('health-badge');
      const txt = $('health-text');
      const m = data.models_available || {};
      const readyCount = [m.pothole, m.rdd2022].filter(Boolean).length;
      if (readyCount === 2) {
        badge.classList.add('online');
        txt.textContent = 'Dual YOLO Ready (v8s + 11n)';
      } else if (readyCount === 1) {
        badge.classList.add('online');
        txt.textContent = '1 YOLO Model Ready';
      } else {
        txt.textContent = 'Weights Missing';
      }
    } catch {
      $('health-text').textContent = 'Backend Offline';
    }
  }

  async function loadStats() {
    try {
      const res = await fetch('/api/stats');
      const s = await res.json();
      $('stat-inspections').textContent = s.total_inspections.toLocaleString();
      $('stat-detections').textContent = s.total_detections.toLocaleString();
      $('stat-critical').textContent = s.critical_inspections.toLocaleString();
      $('stat-pci').textContent = Number(s.avg_pci).toFixed(0);
      $('stat-backlog').textContent = `Est. backlog: ${formatCost(s.estimated_backlog_usd)}`;
      $('history-count-badge').textContent = String(s.total_inspections);
    } catch {
      /* ignore transient error */
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch('/api/samples');
      const data = await res.json();
      const imgList = $('image-samples-list');
      const vidList = $('video-samples-list');
      imgList.innerHTML = '';
      vidList.innerHTML = '';

      for (const s of data.samples || []) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'sample-card';
        const thumbHtml = s.media_type === 'image'
          ? `<img class="sample-thumb" src="${escapeHtml(s.url)}" alt="${escapeHtml(s.title)}" loading="lazy" />`
          : `<div class="sample-thumb sample-thumb-vid" aria-hidden="true">▶</div>`;
        btn.innerHTML = `
          ${thumbHtml}
          <div class="sample-info">
            <div class="sample-title">${escapeHtml(s.title)}</div>
            <div class="sample-desc">${escapeHtml(s.description)}</div>
          </div>
          <span class="sample-go">Run</span>
        `;
        btn.addEventListener('click', () => runSample(s));
        (s.media_type === 'image' ? imgList : vidList).appendChild(btn);
      }
      if (!imgList.children.length) imgList.innerHTML = '<p class="empty-msg">No sample images found.</p>';
      if (!vidList.children.length) vidList.innerHTML = '<p class="empty-msg">No sample video found.</p>';
    } catch {
      /* ignore */
    }
  }

  async function runSample(sample) {
    if (sample.media_type === 'image') {
      setImageBusy(true, `Running ${$('img-model-select').selectedOptions[0].textContent} on ${sample.title}…`);
      try {
        const res = await fetch('/api/detect/sample', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            filename: sample.filename,
            model_key: $('img-model-select').value,
            conf: Number($('img-conf-slider').value),
          }),
        });
        if (!res.ok) throw new Error((await res.json()).detail || 'Sample detection failed');
        const data = await res.json();
        renderImageResult(data);
        loadStats();
        showToast(`Detected ${data.summary.total_detections} road hazard(s) in ${data.inference_ms} ms`);
      } catch (err) {
        showToast(`Error: ${err.message}`);
      } finally {
        setImageBusy(false);
      }
    } else {
      startVideoProgressUI('Starting demo dashcam video job…');
      try {
        const res = await fetch('/api/detect/sample', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            filename: sample.filename,
            model_key: $('vid-model-select').value,
            conf: Number($('vid-conf-slider').value),
            frame_stride: Number($('vid-stride-select').value),
          }),
        });
        if (!res.ok) throw new Error((await res.json()).detail || 'Video sample failed');
        const job = await res.json();
        pollVideoJob(job.job_id);
      } catch (err) {
        hideVideoProgressUI();
        showToast(`Error: ${err.message}`);
      }
    }
  }

  /* -------------------------------------------------------------
     Image Scan Workflow
  ------------------------------------------------------------- */
  function setImageBusy(busy, msg = '') {
    const wrap = $('img-status-wrap');
    const prog = $('img-progress');
    wrap.hidden = !busy;
    if (busy) {
      prog.removeAttribute('value'); // indeterminate while YOLO runs
      $('img-status-text').textContent = msg || 'Running YOLO detection…';
    }
  }

  async function uploadImageFile(file) {
    if (!file) return;
    const chip = $('img-selected-chip');
    chip.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
    chip.hidden = false;

    const fd = new FormData();
    fd.append('file', file);
    fd.append('model_key', $('img-model-select').value);
    fd.append('conf', $('img-conf-slider').value);
    fd.append('location_text', $('img-location').value.trim());

    setImageBusy(true, `Analyzing ${file.name} with YOLO…`);
    try {
      const res = await fetch('/api/detect/image', { method: 'POST', body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Detection failed' }));
        throw new Error(err.detail || 'Detection failed');
      }
      const data = await res.json();
      renderImageResult(data);
      loadStats();
      showToast(`Found ${data.summary.total_detections} hazard(s) · PCI ${data.summary.pci_score}/100`);
    } catch (err) {
      showToast(`Error: ${err.message}`);
    } finally {
      setImageBusy(false);
    }
  }

  function renderImageResult(data) {
    state.currentInspection = data;
    state.activeDetId = null;
    $('img-results').hidden = false;

    $('res-ticket-id').textContent = data.ticket_id || data.id;
    const st = $('res-report-status');
    st.textContent = data.report_status || 'Unreported';
    st.dataset.status = data.report_status || 'Unreported';
    $('res-meta-info').textContent = `${data.architecture || data.model_key} · ${data.inference_ms} ms · conf ≥ ${Number(data.conf_threshold).toFixed(2)}`;
    $('res-filename').textContent = data.location_text || data.filename;

    $('btn-export-pdf').href = `/api/inspections/${data.id}/export/pdf`;
    $('btn-export-csv').href = `/api/inspections/${data.id}/export/csv`;
    $('btn-export-json').href = `/api/inspections/${data.id}/export/json`;

    const s = data.summary || {};
    const gradeEl = $('res-grade');
    gradeEl.textContent = s.grade || 'A';
    gradeEl.dataset.grade = s.grade || 'A';
    $('res-pci').textContent = Number(s.pci_score ?? 100).toFixed(0);
    $('res-condition').textContent = s.condition || 'Good';
    $('res-total-defects').textContent = String(s.total_detections ?? 0);
    $('res-max-sev').textContent = s.max_severity || 'None';
    $('res-area-pct').textContent = `${Number(s.total_affected_area_pct ?? 0).toFixed(1)}%`;
    $('res-cost').textContent = formatCost(s.estimated_cost_usd);
    $('res-dispatch-note').textContent = s.priority_action || '';

    applyImageView(state.currentImageView);
    renderDetectionsList('res-detections-list', data.detections || [], (det) => {
      state.activeDetId = state.activeDetId === det.id ? null : det.id;
      highlightDetection(state.activeDetId);
    });
    $('img-results').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function applyImageView(viewMode) {
    state.currentImageView = viewMode;
    document.querySelectorAll('.seg-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.view === viewMode);
    });
    const data = state.currentInspection;
    if (!data) return;
    const img = $('res-img');
    const svg = $('res-svg-overlay');

    if (viewMode === 'annotated') {
      img.src = data.annotated_url;
      svg.innerHTML = '';
    } else if (viewMode === 'heatmap') {
      img.src = data.heatmap_url || data.annotated_url;
      svg.innerHTML = '';
    } else if (viewMode === 'original') {
      img.src = data.original_url;
      svg.innerHTML = '';
    } else {
      // interactive SVG overlay on crisp original image
      img.src = data.original_url;
      renderSvgBoxes(svg, data.detections || [], data.summary.image_width, data.summary.image_height, (det) => {
        state.activeDetId = state.activeDetId === det.id ? null : det.id;
        highlightDetection(state.activeDetId);
      });
    }
  }

  function renderSvgBoxes(svgEl, detections, imgW, imgH, onSelect) {
    if (!imgW || !imgH) {
      svgEl.innerHTML = '';
      return;
    }
    svgEl.setAttribute('viewBox', `0 0 ${imgW} ${imgH}`);
    svgEl.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    const ns = 'http://www.w3.org/2000/svg';
    svgEl.innerHTML = '';
    const strokeW = Math.max(2, Math.round(Math.min(imgW, imgH) / 240));
    const fontSize = Math.max(13, Math.round(Math.min(imgW, imgH) / 38));

    for (const det of detections) {
      const [x1, y1, x2, y2] = det.bbox;
      const bw = Math.max(1, x2 - x1);
      const bh = Math.max(1, y2 - y1);
      const col = det.color || '#f59e0b';

      const g = document.createElementNS(ns, 'g');
      g.classList.add('bbox-group');
      g.dataset.detId = String(det.id);

      const rect = document.createElementNS(ns, 'rect');
      rect.setAttribute('x', x1);
      rect.setAttribute('y', y1);
      rect.setAttribute('width', bw);
      rect.setAttribute('height', bh);
      rect.setAttribute('fill', col);
      rect.setAttribute('fill-opacity', '0.14');
      rect.setAttribute('stroke', col);
      rect.setAttribute('stroke-width', strokeW);
      rect.setAttribute('rx', '4');
      g.appendChild(rect);

      // Badge label
      const labelTxt = `#${det.id} ${det.label} ${Math.round(det.confidence * 100)}% · ${det.severity} (${Math.round(det.severity_score)})`;
      const pillW = Math.min(imgW - 8, labelTxt.length * (fontSize * 0.56) + 18);
      const pillH = fontSize + 10;
      const px = Math.max(2, Math.min(imgW - pillW - 2, x1));
      const py = y1 - pillH - 4 >= 0 ? y1 - pillH - 4 : Math.min(imgH - pillH - 2, y1 + 4);

      const bg = document.createElementNS(ns, 'rect');
      bg.setAttribute('x', px);
      bg.setAttribute('y', py);
      bg.setAttribute('width', pillW);
      bg.setAttribute('height', pillH);
      bg.setAttribute('rx', '4');
      bg.setAttribute('fill', '#0b0f14');
      bg.setAttribute('fill-opacity', '0.92');
      bg.setAttribute('stroke', col);
      bg.setAttribute('stroke-width', Math.max(1, strokeW * 0.55));
      g.appendChild(bg);

      const text = document.createElementNS(ns, 'text');
      text.setAttribute('x', px + 8);
      text.setAttribute('y', py + fontSize + 2);
      text.setAttribute('fill', '#f8fafc');
      text.setAttribute('font-size', String(fontSize));
      text.setAttribute('font-family', 'Inter, Segoe UI, sans-serif');
      text.setAttribute('font-weight', '700');
      text.textContent = labelTxt;
      g.appendChild(text);

      if (onSelect) {
        g.addEventListener('click', () => onSelect(det));
        g.addEventListener('mouseenter', () => { if (state.activeDetId == null) highlightDetection(det.id, true); });
        g.addEventListener('mouseleave', () => { if (state.activeDetId == null) highlightDetection(null, true); });
      }
      svgEl.appendChild(g);
    }
  }

  function highlightDetection(detId, hoverOnly = false) {
    document.querySelectorAll('#res-svg-overlay g.bbox-group').forEach((g) => {
      if (detId == null) {
        g.style.opacity = '1';
      } else {
        g.style.opacity = g.dataset.detId === String(detId) ? '1' : '0.25';
      }
    });
    if (!hoverOnly) {
      document.querySelectorAll('#res-detections-list .hazard-item').forEach((card) => {
        const active = detId != null && card.dataset.detId === String(detId);
        card.classList.toggle('active', active);
        const factors = card.querySelector('.hazard-factors');
        if (factors) factors.hidden = !active;
      });
    }
  }

  function renderDetectionsList(containerId, items, onClick, isVideo = false) {
    const el = $(containerId);
    el.innerHTML = '';
    if (!items.length) {
      el.innerHTML = '<p class="empty-msg">No road distress detected above this confidence threshold. Try lowering confidence or switching to Dual Ensemble.</p>';
      return;
    }

    for (const det of items) {
      const card = document.createElement('div');
      card.className = 'hazard-item';
      card.dataset.detId = String(det.id);
      card.setAttribute('role', 'button');
      card.setAttribute('tabindex', '0');

      const f = det.factors || {};
      const timeStr = isVideo && det.peak_timestamp_sec != null
        ? `<span>⏱ ${det.peak_timestamp_sec.toFixed(1)}s</span><span>${det.hits || 1} frame(s)</span>`
        : `<span>Area ${Number(det.area_pct).toFixed(1)}%</span>`;

      const snapHtml = isVideo && det.snapshot_url
        ? `<img class="track-snap" src="${escapeHtml(det.snapshot_url)}" alt="Snapshot of hazard #${det.id}" loading="lazy" />`
        : '';

      card.innerHTML = `
        <div class="hazard-top">
          <span class="hazard-title">#${det.id} ${escapeHtml(det.label)} <span class="muted-xs mono">${escapeHtml(det.code)}</span></span>
          <span class="sev-pill" data-sev="${escapeHtml(det.severity)}">${escapeHtml(det.severity)} · ${Math.round(det.severity_score)}/100</span>
        </div>
        <div class="hazard-meta">
          <span>Conf ${Math.round(det.confidence * 100)}%</span>
          ${timeStr}
          <span>${escapeHtml(det.priority)}</span>
          <span>${formatCost(det.estimated_cost_usd)}</span>
        </div>
        ${snapHtml}
        <div class="hazard-factors" ${isVideo ? 'hidden' : 'hidden'}>
          <div class="factor-row"><span>Box Area (45%)</span><div class="factor-bar"><span style="width:${f.area_score || 0}%"></span></div><span class="mono">${Math.round(f.area_score || 0)}</span></div>
          <div class="factor-row"><span>Lane Prox. (25%)</span><div class="factor-bar"><span style="width:${f.position_score || 0}%;background:#38bdf8"></span></div><span class="mono">${Math.round(f.position_score || 0)}</span></div>
          <div class="factor-row"><span>Roughness (7.5%)</span><div class="factor-bar"><span style="width:${f.roughness_score || 0}%;background:#f97316"></span></div><span class="mono">${Math.round(f.roughness_score || 0)}</span></div>
          <div class="factor-row"><span>Depth Contr. (7.5%)</span><div class="factor-bar"><span style="width:${f.depth_contrast_score || 0}%;background:#ef4444"></span></div><span class="mono">${Math.round(f.depth_contrast_score || 0)}</span></div>
          <div class="repair-line"><strong>Repair:</strong> ${escapeHtml(det.repair_method)} · SLA: ${escapeHtml(det.sla)}</div>
        </div>
      `;

      const handle = () => onClick(det);
      card.addEventListener('click', handle);
      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); handle(); }
      });
      el.appendChild(card);
    }
  }

  /* -------------------------------------------------------------
     Video Scan Workflow
  ------------------------------------------------------------- */
  function startVideoProgressUI(msg) {
    $('vid-status-wrap').hidden = false;
    $('vid-status-text').textContent = msg;
    $('vid-progress').value = 0;
    $('vid-progress-pct').textContent = '0%';
  }

  function hideVideoProgressUI() {
    $('vid-status-wrap').hidden = true;
    clearInterval(state.videoPollTimer);
    state.videoPollTimer = null;
  }

  async function uploadVideoFile(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append('file', file);
    fd.append('model_key', $('vid-model-select').value);
    fd.append('conf', $('vid-conf-slider').value);
    fd.append('frame_stride', $('vid-stride-select').value);

    startVideoProgressUI(`Uploading ${file.name}…`);
    try {
      const res = await fetch('/api/detect/video', { method: 'POST', body: fd });
      if (!res.ok) throw new Error((await res.json()).detail || 'Video upload failed');
      const job = await res.json();
      pollVideoJob(job.job_id);
    } catch (err) {
      hideVideoProgressUI();
      showToast(`Error: ${err.message}`);
    }
  }

  function pollVideoJob(jobId) {
    clearInterval(state.videoPollTimer);
    const poll = async () => {
      try {
        const res = await fetch(`/api/jobs/${jobId}`);
        if (!res.ok) throw new Error('Job status unavailable');
        const job = await res.json();
        $('vid-status-text').textContent = job.message || job.status;
        const pct = Math.max(0, Math.min(100, Number(job.progress || 0)));
        if (job.status === 'queued') {
          $('vid-progress').removeAttribute('value');
          $('vid-progress-pct').textContent = '…';
        } else {
          $('vid-progress').value = pct;
          $('vid-progress-pct').textContent = `${pct.toFixed(0)}%`;
        }

        if (job.status === 'completed' && job.result) {
          hideVideoProgressUI();
          renderVideoResult(job.result);
          loadStats();
          showToast(`Video scan complete — ${job.result.summary.total_detections} unique hazard(s) tracked`);
        } else if (job.status === 'failed') {
          hideVideoProgressUI();
          showToast(`Video processing failed: ${job.error || 'Unknown error'}`);
        }
      } catch (err) {
        hideVideoProgressUI();
        showToast(`Error polling job: ${err.message}`);
      }
    };
    poll();
    state.videoPollTimer = setInterval(poll, 700);
  }

  function renderVideoResult(data) {
    state.currentVideoInspection = data;
    $('vid-results').hidden = false;

    $('vid-res-ticket-id').textContent = data.ticket_id || data.id;
    const st = $('vid-res-status');
    st.textContent = data.report_status || 'Unreported';
    st.dataset.status = data.report_status || 'Unreported';
    const s = data.summary || {};
    $('vid-res-meta').textContent = `${data.architecture} · ${s.frames_analyzed}/${s.frames_total} frames analyzed · ${(data.inference_ms / 1000).toFixed(1)}s total`;
    $('vid-res-filename').textContent = data.location_text || data.filename;

    $('vid-btn-export-pdf').href = `/api/inspections/${data.id}/export/pdf`;
    $('vid-btn-export-csv').href = `/api/inspections/${data.id}/export/csv`;
    $('vid-btn-download-mp4').href = data.annotated_url;

    const player = $('vid-player');
    player.src = data.annotated_url;
    if (data.poster_url) player.poster = data.poster_url;
    player.load();

    const g = $('vid-res-grade');
    g.textContent = s.grade || 'A';
    g.dataset.grade = s.grade || 'A';
    $('vid-res-pci').textContent = Number(s.pci_score ?? 100).toFixed(0);
    $('vid-res-condition').textContent = s.condition || 'Good';
    $('vid-res-total').textContent = String(s.total_detections ?? 0);
    $('vid-res-max-sev').textContent = s.max_severity || 'None';
    $('vid-res-duration').textContent = `${Number(data.duration_sec || 0).toFixed(1)}s`;
    $('vid-res-cost').textContent = formatCost(s.estimated_cost_usd);
    $('vid-res-dispatch').textContent = s.priority_action || '';

    // Timeline severity spikes
    const tl = $('vid-timeline');
    tl.innerHTML = '';
    const dur = Math.max(0.1, Number(data.duration_sec || 1));
    const sevColor = { Critical: '#ef4444', High: '#f97316', Moderate: '#f59e0b', Low: '#22c55e' };
    for (const pt of data.timeline || []) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'timeline-spike';
      const leftPct = Math.min(98.5, Math.max(0.5, (pt.t / dur) * 100));
      const hPct = Math.max(18, Math.min(100, pt.max_score));
      btn.style.left = `${leftPct}%`;
      btn.style.height = `${hPct}%`;
      btn.style.background = sevColor[pt.severity] || '#f59e0b';
      btn.title = `${pt.t.toFixed(1)}s — ${pt.severity} (${Math.round(pt.max_score)}/100, ${pt.count} hazard(s))`;
      btn.setAttribute('aria-label', btn.title);
      btn.addEventListener('click', () => {
        player.currentTime = pt.t;
        player.pause();
      });
      tl.appendChild(btn);
    }

    renderDetectionsList('vid-tracks-list', data.tracks || data.detections || [], (det) => {
      if (det.peak_timestamp_sec != null) {
        player.currentTime = det.peak_timestamp_sec;
        player.pause();
      }
      document.querySelectorAll('#vid-tracks-list .hazard-item').forEach((c) => {
        const match = c.dataset.detId === String(det.id);
        c.classList.toggle('active', match);
        const f = c.querySelector('.hazard-factors');
        if (f) f.hidden = !match;
      });
    }, true);

    $('vid-results').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  /* -------------------------------------------------------------
     Live Camera Mode
  ------------------------------------------------------------- */
  async function toggleCamera() {
    const startBtn = $('cam-start-btn');
    if (state.camStream) {
      stopCamera();
      return;
    }
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Camera API unavailable in this browser.');
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      });
      state.camStream = stream;
      const vid = $('cam-video');
      vid.srcObject = stream;
      $('cam-placeholder').hidden = true;
      startBtn.textContent = 'Stop Camera';
      $('cam-scan-btn').disabled = false;
      $('cam-snap-btn').disabled = false;
      $('cam-fps-meta').textContent = 'Camera ready';
    } catch (err) {
      showToast(`Camera error: ${err.message}`);
    }
  }

  function stopCamera() {
    state.camAutoScan = false;
    clearInterval(state.camLoopTimer);
    state.camLoopTimer = null;
    if (state.camStream) {
      state.camStream.getTracks().forEach((t) => t.stop());
      state.camStream = null;
    }
    $('cam-video').srcObject = null;
    $('cam-overlay').innerHTML = '';
    $('cam-placeholder').hidden = false;
    $('cam-start-btn').textContent = 'Start Camera';
    $('cam-scan-btn').textContent = 'Auto-Scan (Off)';
    $('cam-scan-btn').disabled = true;
    $('cam-snap-btn').disabled = true;
    $('cam-fps-meta').textContent = 'Idle';
  }

  function captureCameraBlob() {
    return new Promise((resolve) => {
      const vid = $('cam-video');
      if (!vid.videoWidth) return resolve(null);
      const canvas = $('cam-canvas');
      canvas.width = vid.videoWidth;
      canvas.height = vid.videoHeight;
      canvas.getContext('2d').drawImage(vid, 0, 0);
      canvas.toBlob((blob) => resolve(blob), 'image/jpeg', 0.85);
    });
  }

  async function scanCameraOnce() {
    if (state.camBusy || !state.camStream) return;
    state.camBusy = true;
    try {
      const blob = await captureCameraBlob();
      if (!blob) return;
      const fd = new FormData();
      fd.append('file', blob, 'camera_frame.jpg');
      fd.append('model_key', $('cam-model-select').value);
      fd.append('conf', $('cam-conf-slider').value);
      const res = await fetch('/api/detect/frame', { method: 'POST', body: fd });
      if (!res.ok) return;
      const data = await res.json();
      renderSvgBoxes($('cam-overlay'), data.detections || [], data.image_width, data.image_height);
      renderDetectionsList('cam-live-list', data.detections || [], () => {});
      $('cam-fps-meta').textContent = `${data.inference_ms} ms · ${data.detections.length} hazard(s)`;
    } finally {
      state.camBusy = false;
    }
  }

  /* -------------------------------------------------------------
     History & 311 Reports Table
  ------------------------------------------------------------- */
  async function loadHistory() {
    const params = new URLSearchParams();
    params.set('severity', $('flt-severity').value);
    params.set('status', $('flt-status').value);
    params.set('media_type', $('flt-type').value);
    try {
      const res = await fetch(`/api/inspections?${params.toString()}`);
      const data = await res.json();
      const tbody = $('history-tbody');
      tbody.innerHTML = '';
      const rows = data.inspections || [];
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="9" class="empty-cell">No matching inspections found.</td></tr>';
        return;
      }

      for (const r of rows) {
        const tr = document.createElement('tr');
        const thumbUrl = r.media_type === 'image' ? (r.annotated_url || r.original_url) : `/outputs/${r.id}_poster.jpg`;
        tr.innerHTML = `
          <th>${escapeHtml(r.ticket_id)}</th>
          <td><img class="hist-thumb" src="${escapeHtml(thumbUrl)}" alt="Preview" loading="lazy" onerror="this.style.visibility='hidden'" /></td>
          <td><strong>${escapeHtml(r.location_text || r.filename)}</strong><div class="muted-xs">${new Date(r.created_at).toLocaleString()}</div></td>
          <td>${escapeHtml(r.media_type.toUpperCase())}</td>
          <td class="mono">${r.detection_count}</td>
          <td><span class="sev-pill" data-sev="${escapeHtml(r.max_severity)}">${escapeHtml(r.max_severity)}</span></td>
          <td class="mono">${Math.round(r.pci_score)} (${escapeHtml(r.grade)})</td>
          <td><span class="status-tag" data-status="${escapeHtml(r.report_status)}">${escapeHtml(r.report_status)}</span></td>
          <td>
            <div class="table-actions">
              <button type="button" class="btn btn-ghost btn-xs" data-action="view">Open</button>
              <a class="btn btn-ghost btn-xs" href="/api/inspections/${r.id}/export/pdf" download>PDF</a>
              <button type="button" class="btn btn-danger-ghost btn-xs" data-action="delete">Delete</button>
            </div>
          </td>
        `;
        tr.querySelector('[data-action="view"]').addEventListener('click', () => openSavedInspection(r.id));
        tr.querySelector('[data-action="delete"]').addEventListener('click', () => deleteSavedInspection(r.id));
        tbody.appendChild(tr);
      }
    } catch {
      /* ignore */
    }
  }

  async function openSavedInspection(id) {
    try {
      const res = await fetch(`/api/inspections/${id}`);
      if (!res.ok) throw new Error('Record not found');
      const data = await res.json();
      if (data.media_type === 'video') {
        window._selectTabById('tab-video');
        renderVideoResult(data);
      } else {
        window._selectTabById('tab-image');
        renderImageResult(data);
      }
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  }

  async function deleteSavedInspection(id) {
    try {
      const res = await fetch(`/api/inspections/${id}`, { method: 'DELETE' });
      if (!res.ok) throw new Error('Could not delete record');
      showToast('Inspection deleted');
      loadHistory();
      loadStats();
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  }

  /* -------------------------------------------------------------
     Civic 311 Report Dialog
  ------------------------------------------------------------- */
  function openReportDialog(inspection) {
    if (!inspection) return;
    state.activeDialogInspectionId = inspection.id;
    $('dlg-ticket-id').textContent = inspection.ticket_id || inspection.id;
    $('dlg-location').value = inspection.location_text || '';
    $('dlg-lat').value = inspection.latitude ?? '';
    $('dlg-lon').value = inspection.longitude ?? '';
    $('dlg-status').value = inspection.report_status === 'Unreported' ? 'Reported' : inspection.report_status;
    $('dlg-notes').value = inspection.notes || '';
    $('dlg-gps-status').textContent = '';
    $('report-dialog').showModal();
  }

  async function saveCivicReportFromDialog() {
    const id = state.activeDialogInspectionId;
    if (!id) return;
    const body = {
      location_text: $('dlg-location').value.trim(),
      latitude: $('dlg-lat').value ? Number($('dlg-lat').value) : null,
      longitude: $('dlg-lon').value ? Number($('dlg-lon').value) : null,
      report_status: $('dlg-status').value,
      notes: $('dlg-notes').value.trim(),
    };
    try {
      const res = await fetch(`/api/inspections/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error('Failed to save civic report');
      const updated = await res.json();
      if (state.currentInspection?.id === id) renderImageResult(updated);
      if (state.currentVideoInspection?.id === id) renderVideoResult(updated);
      loadStats();
      showToast(`Civic report ${updated.ticket_id} saved (${updated.report_status})`);
    } catch (err) {
      showToast(`Error: ${err.message}`);
    }
  }

  /* -------------------------------------------------------------
     Event Wiring
  ------------------------------------------------------------- */
  function bindDropzone(zoneId, inputId, onFile) {
    const zone = $(zoneId);
    const input = $(inputId);
    zone.addEventListener('click', () => input.click());
    zone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); }
    });
    input.addEventListener('change', () => {
      if (input.files?.[0]) onFile(input.files[0]);
      input.value = '';
    });
    ['dragenter', 'dragover'].forEach((evt) => {
      zone.addEventListener(evt, (e) => { e.preventDefault(); zone.classList.add('dragover'); });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      zone.addEventListener(evt, (e) => { e.preventDefault(); zone.classList.remove('dragover'); });
    });
    zone.addEventListener('drop', (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) onFile(file);
    });
  }

  function init() {
    initDialogFallbacks();
    initTabs();

    // Confidence sliders
    [
      ['img-conf-slider', 'img-conf-val'],
      ['vid-conf-slider', 'vid-conf-val'],
      ['cam-conf-slider', 'cam-conf-val'],
    ].forEach(([sid, vid]) => {
      const s = $(sid);
      const v = $(vid);
      const sync = () => {
        v.textContent = Number(s.value).toFixed(2);
        syncRangeFallback(s);
      };
      s.addEventListener('input', sync);
      sync();
    });

    bindDropzone('img-dropzone', 'img-file-input', uploadImageFile);
    bindDropzone('vid-dropzone', 'vid-file-input', uploadVideoFile);

    // Clipboard image paste support
    document.addEventListener('paste', (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            window._selectTabById('tab-image');
            uploadImageFile(new File([file], `pasted_${Date.now()}.png`, { type: file.type }));
            break;
          }
        }
      }
    });

    // View mode toggle
    document.querySelectorAll('.seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => applyImageView(btn.dataset.view));
    });

    // Dialog buttons
    $('open-methodology-btn').addEventListener('click', () => $('methodology-dialog').showModal());
    $('btn-file-report').addEventListener('click', () => openReportDialog(state.currentInspection));
    $('vid-btn-file-report').addEventListener('click', () => openReportDialog(state.currentVideoInspection));
    $('btn-zoom-image').addEventListener('click', () => {
      if (!state.currentInspection) return;
      $('lightbox-img').src = state.currentInspection.annotated_url || state.currentInspection.original_url;
      $('lightbox-dialog').showModal();
    });
    $('dlg-gps-btn').addEventListener('click', () => {
      const status = $('dlg-gps-status');
      if (!navigator.geolocation) {
        status.textContent = 'Geolocation unavailable in this browser.';
        return;
      }
      status.textContent = 'Requesting GPS…';
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          $('dlg-lat').value = pos.coords.latitude.toFixed(6);
          $('dlg-lon').value = pos.coords.longitude.toFixed(6);
          status.textContent = 'GPS coordinates captured.';
        },
        () => { status.textContent = 'Location permission denied.'; }
      );
    });

    // Camera controls
    $('cam-start-btn').addEventListener('click', toggleCamera);
    $('cam-scan-btn').addEventListener('click', () => {
      state.camAutoScan = !state.camAutoScan;
      $('cam-scan-btn').textContent = state.camAutoScan ? 'Auto-Scan (On · 1 FPS)' : 'Auto-Scan (Off)';
      if (state.camAutoScan) {
        scanCameraOnce();
        state.camLoopTimer = setInterval(scanCameraOnce, 1000);
      } else {
        clearInterval(state.camLoopTimer);
        state.camLoopTimer = null;
      }
    });
    $('cam-snap-btn').addEventListener('click', async () => {
      const blob = await captureCameraBlob();
      if (!blob) return;
      window._selectTabById('tab-image');
      uploadImageFile(new File([blob], `camera_snap_${Date.now()}.jpg`, { type: 'image/jpeg' }));
    });

    // History filters
    ['flt-severity', 'flt-status', 'flt-type'].forEach((id) => $(id).addEventListener('change', loadHistory));
    $('btn-refresh-history').addEventListener('click', loadHistory);

    loadHealth();
    loadStats();
    loadSamples();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
